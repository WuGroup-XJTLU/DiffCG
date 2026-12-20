from pathlib import Path

import jax.numpy as jnp
import m3md
import numpy as np
import pytest
from test_bonded_tables import BOX, chain_system

from diffcg.io import read_lammps_data
from diffcg.observables import (
    RDF,
    AngleDistribution,
    BondDistribution,
    DihedralDistribution,
    Grid,
    bond_angles,
    bond_lengths,
    dihedral_angles,
    gaussian_histogram,
)
from diffcg.observables.structure import _pair_positions
from diffcg.topology import Topology

FIX = Path(__file__).parent / "fixtures" / "v01"


def kernel(x, grid, sigma=None):
    """Full chemtrain kernel [M, nbins] (init_rdf)."""
    s = grid.width if sigma is None else sigma
    return np.exp(-0.5 * (np.asarray(x)[:, None] - grid.centres) ** 2 / s**2) * grid.width / np.sqrt(2 * np.pi * s**2)


def chemtrain_rdf(pos, box, grid):
    """jax_md_mod.custom_quantity.init_rdf in NumPy: all ordered pairs, N^2 / V normalisation."""
    n = len(pos)
    d = pos[None, :, :] - pos[:, None, :]
    d -= box * np.round(d / box)
    dr = np.linalg.norm(d, axis=-1)
    dr = np.where(dr > 1e-7, dr, 1e7)
    mean = kernel(dr.ravel(), grid).sum(0) / n
    e = grid.edges
    return mean / (4 / 3 * np.pi * (e[1:] ** 3 - e[:-1] ** 3) * n / np.prod(box))


def random_liquid(n=120, box=2.0, n_types=2, seed=0):
    rng = np.random.default_rng(seed)
    pos = rng.uniform(0, box, (n, 3))
    types = rng.integers(0, n_types, n)
    top = Topology(type_names=tuple("ABC"[:n_types]), types=types, masses=1.0, molecules=np.arange(n))
    return top, pos, np.full(3, box)


# --- histograms ---------------------------------------------------------------


def test_windowed_histogram_equals_full_kernel():
    rng = np.random.default_rng(0)
    grid = Grid(0.0, 1.0, 50)
    x = rng.uniform(-0.1, 1.1, 400)
    rows = rng.integers(-1, 3, 400)
    w = rng.uniform(0.5, 2.0, 400)
    got = gaussian_histogram(x, grid, rows=rows, n_rows=3, weights=w)
    k = kernel(x, grid) * w[:, None]
    ref = np.stack([k[rows == r].sum(0) for r in range(3)])
    np.testing.assert_allclose(got, ref, rtol=1e-8, atol=1e-12)
    # a wider kernel needs a wider window, which the default provides
    got2 = gaussian_histogram(x, grid, sigma=0.05)
    np.testing.assert_allclose(got2[0], kernel(x, grid, 0.05).sum(0), rtol=1e-8, atol=1e-12)


def test_periodic_histogram_sums_images():
    grid = Grid(-np.pi, np.pi, 36, periodic=True)
    x = np.array([-3.1, 3.12, 0.3, 7.0])  # 7.0 wraps to 7 - 2 pi
    got = np.asarray(gaussian_histogram(x, grid))[0]
    ref = sum(kernel(x + s, grid) for s in (-2 * np.pi, 0.0, 2 * np.pi)).sum(0)
    # the window drops kernel tails below exp(-21) of the peak
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-8 * ref.max())
    np.testing.assert_allclose(got.sum(), len(x), rtol=1e-6)


# --- RDF ----------------------------------------------------------------------


def test_rdf_reproduces_chemtrain_for_one_type():
    top, pos, box = random_liquid(n_types=1)
    rdf = RDF(top, r_cut=1.0, nbins=100, chunk=1000)
    ref = chemtrain_rdf(pos, box, rdf.grid)
    # equal up to the dropped kernel tails (< exp(-21) of a peak; visible only where g ~ 0 at small r)
    np.testing.assert_allclose(rdf(pos, box)[0], ref, rtol=0, atol=1e-8 * ref.max())


def test_rdf_type_pairs_and_norms_match_brute_force():
    top, pos, box = random_liquid(n_types=2, seed=1)
    grid = Grid(0.0, 0.9, 60)
    shell = 4 / 3 * np.pi * (grid.edges[1:] ** 3 - grid.edges[:-1] ** 3)
    vol = np.prod(box)
    d = pos[None] - pos[:, None]
    d -= box * np.round(d / box)
    dr = np.linalg.norm(d, axis=-1)
    t = top.types
    n = np.bincount(t)
    for norm in ("density", "pairs"):
        g = np.asarray(RDF(top, r_cut=0.9, nbins=60, norm=norm, chunk=777)(pos, box))
        for row, (a, b) in enumerate([(0, 0), (0, 1), (1, 1)]):
            sel = (t[:, None] == a) & (t[None, :] == b) & ~np.eye(len(t), dtype=bool)  # ordered pairs
            num = kernel(dr[sel], grid).sum(0)
            den = n[a] * n[b] if norm == "density" else sel.sum()
            ref = num * vol / den / shell
            np.testing.assert_allclose(g[row], ref, rtol=0, atol=1e-8 * ref.max())


def test_rdf_selection_and_exclusions():
    top, state, _ = chain_system(n_chains=4, n_per=6)
    pos, box = np.asarray(state.particles.position), np.full(3, BOX)
    n = top.n_particles
    i, j = np.triu_indices(n, 1)
    mol = top.molecules
    excl = {tuple(p) for p in top.excluded_pairs(2)}
    for selection, exclude, expected in [
        ("inter", 0, mol[i] != mol[j]),
        ("intra", 0, mol[i] == mol[j]),
        ("all", 2, np.array([(a, b) not in excl for a, b in zip(i, j)])),
    ]:
        rdf = RDF(top, r_cut=1.2, nbins=40, pairs=["A-A", "A-B", "B-B"], selection=selection,
                  exclude_bonds=exclude, norm="pairs")
        assert rdf.n_pairs.sum() == expected.sum()
        # A-B row: kernel sum over the selected A-B pairs / (their number / V) / shell volume
        ti, tj = top.types[i], top.types[j]
        sel = expected & (ti != tj)
        d = pos[j[sel]] - pos[i[sel]]
        d -= box * np.round(d / box)
        shell = 4 / 3 * np.pi * (rdf.grid.edges[1:] ** 3 - rdf.grid.edges[:-1] ** 3)
        ref = kernel(np.linalg.norm(d, axis=1), rdf.grid).sum(0) * BOX**3 / sel.sum() / shell
        np.testing.assert_allclose(rdf(pos, box)[1], ref, rtol=0, atol=1e-8 * ref.max())
    # _pair_positions maps (i, j) pairs back to their triu index
    k = np.random.default_rng(0).integers(0, len(i), 50)
    np.testing.assert_array_equal(_pair_positions(j[k], i[k], n), k)


def test_rdf_spce_oxygen_matches_v01_target():
    data = read_lammps_data(FIX / "spce_water" / "SPCE_water_oxygen.data")
    target = np.loadtxt(FIX / "spce_water" / "water_oo_rdf.dat")
    rdf = RDF(data.topology, r_cut=1.0, nbins=300)
    g = np.asarray(rdf(data.positions, data.box))[0]
    np.testing.assert_allclose(rdf.centres, target[:, 0], atol=1e-6)  # the same 300-bin chemtrain grid
    # one frame against a 201-frame average: the first peak agrees in position and height
    assert abs(rdf.centres[np.argmax(g)] - target[np.argmax(target[:, 1]), 0]) < 0.01
    assert abs(g.max() / target[:, 1].max() - 1) < 0.25
    assert np.mean(np.abs(g - target[:, 1])[rdf.centres > 0.4]) < 0.15


def test_rdf_errors():
    top, _, _ = random_liquid()
    with pytest.raises(ValueError, match="selection"):
        RDF(top, r_cut=1.0, nbins=10, selection="cross")
    with pytest.raises(ValueError, match="not pairs"):
        RDF(top, r_cut=1.0, nbins=10, pairs=["A-C"])
    with pytest.raises(ValueError, match="no bead pairs"):
        RDF(top, r_cut=1.0, nbins=10, selection="intra")


# --- bonded distributions -------------------------------------------------------


def test_geometry_matches_m3md():
    top, state, _ = chain_system()
    pos, box = state.particles.position, jnp.full(3, BOX)
    np.testing.assert_allclose(bond_lengths(pos, box, top.bonds), m3md.bond_lengths(state, top.bonds), rtol=1e-12)
    np.testing.assert_allclose(bond_angles(pos, box, top.angles), m3md.bond_angles(state, top.angles), atol=1e-12)
    np.testing.assert_allclose(dihedral_angles(pos, box, top.dihedrals), m3md.dihedral_angles(state, top.dihedrals),
                               atol=1e-12)


@pytest.mark.parametrize(
    ("cls", "kwargs"),
    [(BondDistribution, {"r_max": 1.0, "nbins": 200}), (AngleDistribution, {"nbins": 90}),
     (DihedralDistribution, {"nbins": 72})],
)
def test_bonded_distributions(cls, kwargs):
    top, state, _ = chain_system(n_chains=6, n_per=8)
    pos, box = state.particles.position, jnp.full(3, BOX)
    dist = cls(top, **kwargs)
    p = np.asarray(dist(pos, box))
    x = np.asarray(dist.values(pos, box))
    assert p.shape == (len(dist.names), kwargs["nbins"])
    c, w = dist.centres, dist.grid.width
    for row in range(len(dist.names)):
        # unit integral: trapezoid over the centres, closed around the circle for dihedrals
        integral = p[row].sum() * w if dist.grid.periodic else np.trapezoid(p[row], c)
        assert abs(integral - 1) < 1e-10
        vals = x[np.asarray(dist._rows) == row]
        ref = kernel(vals, dist.grid).sum(0) if cls is not DihedralDistribution else sum(
            kernel(vals + s, dist.grid) for s in (-2 * np.pi, 0, 2 * np.pi)).sum(0)
        ref = ref / (ref.sum() * w if dist.grid.periodic else np.trapezoid(ref, c))
        np.testing.assert_allclose(p[row], ref, rtol=0, atol=1e-8 * ref.max())
        if cls is not DihedralDistribution:
            np.testing.assert_allclose((p[row] * c).sum() * w, vals.mean(), atol=0.02 * (c[-1] - c[0]))


def test_polystyrene_bonded_distributions_resemble_targets():
    data = read_lammps_data(FIX / "polystyrene" / "T500" / "PS.data")
    top = data.topology
    for cls, kwargs, target in [
        (BondDistribution, {"r_max": 1.0, "nbins": 200}, "bondAA_smooth.dist.tgt"),
        (AngleDistribution, {"nbins": 90}, "angleAAA.dist.tgt"),
    ]:
        dist = cls(top, **kwargs)
        p = np.asarray(dist(data.positions, data.box))[0]
        ref = np.loadtxt(FIX / "polystyrene" / "T500" / target, usecols=(0, 1))
        mean = (p * dist.centres).sum() * dist.grid.width
        ref_mean = np.trapezoid(ref[:, 0] * ref[:, 1], ref[:, 0])
        assert abs(mean - ref_mean) < 0.02 * dist.grid.stop


def test_batch_and_type_selection():
    top, state, _ = chain_system()
    pos = np.asarray(state.particles.position)
    frames = np.stack([pos, (pos + 0.3) % BOX, (pos * 0.99) % BOX])
    boxes = np.full((3, 3), BOX)
    for obs in (RDF(top, r_cut=1.0, nbins=30), AngleDistribution(top, nbins=30, types=["B"])):
        batch = np.asarray(obs.batch(frames, boxes))
        for f in range(3):
            np.testing.assert_allclose(batch[f], obs(frames[f], boxes[f]), rtol=1e-12)
    with pytest.raises(ValueError, match="not in the topology"):
        BondDistribution(top, r_max=1.0, nbins=10, types=["missing"])


def test_matmul_histogram_equals_scatter(monkeypatch):
    """The GPU path (one-hot matrix product) equals the scatter-add path, at the grid edges and with rows."""
    rng = np.random.default_rng(3)
    x = rng.uniform(-0.3, 2.3, size=4000)  # samples outside the grid on both sides
    rows = rng.integers(-1, 3, size=4000)  # row -1 is dropped
    w = rng.uniform(0.5, 2.0, size=4000)
    cases = [(Grid(0.0, 2.0, 50), {"rows": rows, "n_rows": 3, "weights": w}),
             (Grid(0.0, 2.0, 50), {"sigma": 0.1}),
             (Grid(-np.pi, np.pi, 36, periodic=True), {"rows": rows, "n_rows": 3}),
             (Grid(-np.pi, np.pi, 7, periodic=True), {"sigma": 1.0})]  # window limited to the grid
    for grid, kw in cases:
        out = {}
        for flag in ("0", "1"):
            monkeypatch.setenv("DIFFCG_DENSE_HIST", flag)
            out[flag] = np.asarray(gaussian_histogram(jnp.asarray(x), grid, **kw))
        assert out["0"].sum() > 0
        np.testing.assert_allclose(out["1"], out["0"], rtol=1e-12, atol=1e-12)
