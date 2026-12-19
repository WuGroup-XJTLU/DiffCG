import numpy as np
import pytest
from test_evaluate import liquid_frames
from test_trainer import TRUE, mixture, reference

from diffcg.methods import IBI, IBITarget
from diffcg.methods.ibi import _moving_average
from diffcg.models import AnglePrior, AngleTable, BondPrior, BondTable, Model, PairPrior, PairTable
from diffcg.observables import RDF, AngleDistribution, BondDistribution
from diffcg.sampling import M3MDSampler
from diffcg.statepoint import Configuration, Ensemble, SamplingSettings, StatePoint
from diffcg.topology import Topology


class FixedSampler:
    """Returns the same frames whatever the parameters (to test the update rule)."""

    def __init__(self, positions, boxes, kinetic):
        self.positions, self.boxes, self.kinetic = positions, boxes, kinetic

    def sample(self, params, sp, start, key):
        f = len(self.positions)
        ens = Ensemble(sp.name, self.positions, self.boxes, self.kinetic, np.zeros(f), params, {})
        return ens, Configuration(self.positions[-1], self.boxes[-1])


def test_update_rule_pressure_correction_and_errors():
    top, frames, boxes = liquid_frames(n_frames=4, seed=2)
    sp = StatePoint("liq", top, 300.0, Configuration(frames[0], boxes[0]), SamplingSettings())
    model = Model({"pair": PairTable(top.type_names, r_min=0.2, r_cut=0.9, n_knots=15)})
    rdf = RDF(top, r_cut=0.9, nbins=40)
    g = np.asarray(rdf.batch(frames, boxes)).mean(0)
    kin = np.full(4, 1.5 * top.n_particles * sp.kT)
    ibi = IBI(model, [sp], [IBITarget("liq", "pair", rdf, 0.5 * g)], FixedSampler(frames, boxes, kin), alpha=0.2,
              smooth=1, threshold=1e-6)
    params = model.init_params()
    new, report = ibi.iterate(params)
    # where both RDFs are non-zero, dV = alpha kT ln(g / (g/2)) = alpha kT ln 2 on the knots
    x = rdf.grid.centres
    r = model.terms["pair"].knots
    for row, name in enumerate(rdf.names):
        ok = g[row] > 1e-6 * g[row].max()
        inner = (r > x[ok][0] + 2 * rdf.grid.width) & (r < x[ok][-1] - 2 * rdf.grid.width)
        np.testing.assert_allclose(np.asarray(new["pair"][name])[inner], 0.2 * sp.kT * np.log(2.0), rtol=1e-10)
    assert report["nrmse"]["liq/pair/A-A"] > 0.4
    # pressure above target: A < 0, dV = A (1 - r / r_cut)
    ibi_p = IBI(model, [sp], [IBITarget("liq", "pair", rdf, g)], FixedSampler(frames, boxes, kin), smooth=1,
                pressure={"liq": -1e5}, pressure_scale=1e-3)
    new, report = ibi_p.iterate(params)
    assert report["pressure_bar"]["liq"] > -1e5
    np.testing.assert_allclose(np.asarray(new["pair"]["A-B"])[-1], 0.0, atol=1e-12)
    dv = np.asarray(new["pair"]["A-B"])
    np.testing.assert_allclose(dv, -0.1 * sp.kT * (1 - r / 0.9), atol=1e-12)  # RDF already matched: only pressure
    with pytest.raises(ValueError, match="not a table"):
        IBI(Model({"c": PairPrior(top.type_names, form="rn", r_cut=0.9, sigma=0.3, epsilon=1.0)}), [sp],
            [IBITarget("liq", "c", rdf, g)], FixedSampler(frames, boxes, kin))
    with pytest.raises(ValueError, match="shape"):
        IBI(model, [sp], [IBITarget("liq", "pair", rdf, g[:2])], FixedSampler(frames, boxes, kin))
    np.testing.assert_allclose(_moving_average(np.array([0.0, 3.0, 0.0, 0.0]), 3), [1.0, 1.0, 1.0, 0.0])


@pytest.mark.slow
def test_ibi_improves_on_boltzmann_inversion_for_a_dense_mixture():
    # 125 beads at 15.6 / nm^3; over 15 iterations the RDF NRMSE fell from 0.03-0.04 (BI) to about 0.01
    sp = mixture(n_side=5, spacing=0.40, n_frames=60)
    rdf, g_ref, _ = reference(sp, n_frames=300)
    top = sp.topology
    model = Model({"pair": PairTable(top.type_names, r_min=0.2, r_cut=0.95, r_on=0.85, n_knots=40),
                   "core": PairPrior(top.type_names, form="rn", r_cut=0.95, sigma=0.22, epsilon=1.0)})
    ibi = IBI(model, [sp], [IBITarget("mix", "pair", rdf, g_ref)], M3MDSampler(model), alpha=0.3, seed=1)
    p0 = ibi.boltzmann_init()
    p1 = ibi.run(p0, 15)
    long = StatePoint("mix", top, sp.temperature, sp.start,
                      SamplingSettings(dt=0.005, friction=2.0, n_equilibrate=1000, n_frames=300, stride=25))
    err = {}
    for label, p in (("bi", p0), ("ibi", p1)):
        ens, _ = M3MDSampler(model).sample(p, long, None, 3)
        g = np.asarray(rdf.batch(ens.positions, ens.boxes)).mean(0)
        err[label] = np.sqrt(np.mean((g - g_ref) ** 2, axis=1)) / g_ref.max(axis=1)
    assert np.all(err["ibi"] < 0.6 * err["bi"]) and np.all(err["ibi"] < 0.025), err
    assert set(TRUE["sigma"]) == set(rdf.names)


def chains(n_per=8, box=2.4):
    """Twelve zig-zag chains (bond 0.3 nm, angle 2 rad) on a 4 x 3 grid, without overlaps."""
    half = 1.0  # half the bond angle
    pos = []
    for gy in range(4):
        for gz in range(3):
            for k in range(n_per):
                pos.append([0.2 + k * 0.3 * np.sin(half), 0.3 + 0.6 * gy + (k % 2) * 0.3 * np.cos(half),
                            0.4 + 0.8 * gz])
    n_chains = 12
    bonds = [[c * n_per + k, c * n_per + k + 1] for c in range(n_chains) for k in range(n_per - 1)]
    top = Topology.from_bonds(["A"], np.zeros(n_chains * n_per, int), 50.0, bonds, dihedrals=False)
    return top, Configuration(np.mod(pos, box), np.full(3, box))


@pytest.mark.slow
def test_ibi_recovers_bond_and_angle_distributions_of_chains():
    top, start = chains()
    settings = SamplingSettings(dt=0.002, friction=5.0, n_equilibrate=2000, n_frames=60, stride=25)
    sp = StatePoint("melt", top, 300.0, start, settings)
    core = PairPrior(["A"], form="wca", r_cut=0.6, sigma=0.25, epsilon=1.0)
    true = Model({"core": core, "b": BondPrior(["A-A"], form="harmonic", k=2000.0, r0=0.3),
                  "a": AnglePrior(["A-A-A"], form="harmonic", k=30.0, theta0=2.0)}, exclude_bonds=2)
    bdf = BondDistribution(top, r_max=0.5, r_min=0.15, nbins=70)
    adf = AngleDistribution(top, nbins=60)
    long = StatePoint("melt", top, 300.0, start, SamplingSettings(dt=0.002, friction=5.0, n_equilibrate=2000,
                                                                  n_frames=300, stride=25))
    ens, _ = M3MDSampler(true).sample(true.init_params(), long, None, 7)
    b_ref = np.asarray(bdf.batch(ens.positions, ens.boxes)).mean(0)
    a_ref = np.asarray(adf.batch(ens.positions, ens.boxes)).mean(0)
    model = Model({"core": core, "bond": BondTable(["A-A"], r_min=0.15, r_max=0.5, n_knots=36),
                   "angle": AngleTable(["A-A-A"], n_knots=37)}, exclude_bonds=2)
    ibi = IBI(model, [sp], [IBITarget("melt", "bond", bdf, b_ref), IBITarget("melt", "angle", adf, a_ref)],
              M3MDSampler(model), alpha=0.5, seed=2)
    params = ibi.run(ibi.boltzmann_init(), 6)
    # NRMSE reaches the sampling noise (0.01-0.05 per iteration with 60 frames) after 2-3 iterations
    late = {k: np.mean([h["nrmse"][k] for h in ibi.history[-3:]]) for k in ibi.history[-1]["nrmse"]}
    assert late["melt/bond/A-A"] < 0.04 and late["melt/angle/A-A-A"] < 0.05, late
    # the bond table is close to the harmonic potential near its minimum (up to a constant)
    r = model.terms["bond"].knots
    sel = (r > 0.27) & (r < 0.33)
    u = np.asarray(params["bond"]["A-A"])[sel]
    h = 1000.0 * (r[sel] - 0.3) ** 2
    assert np.abs((u - u.mean()) - (h - h.mean())).max() < 0.5
