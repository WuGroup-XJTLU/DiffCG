"""Reference data of one state point (design section 6): target observables on grids, scalar targets, an optional
initial configuration, and a manifest recording where the data came from.

Stored as ``reference.npz`` (arrays) plus ``manifest.json`` (names, rows, definitions, units, provenance).
Converters read DiffCG v0.1 VOTCA-style ``.tgt`` tables and DiffCG-water ``targets/*_osite.npz`` files.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from scipy.interpolate import interp1d

from .io.trees import load_tree, save_tree

__all__ = [
    "Reference",
    "Target",
    "load_reference",
    "read_votca_table",
    "reference_from_diffcg_water",
    "reference_from_v01",
    "save_reference",
]

KG_M3_PER_G_CM3 = 1000.0


@dataclasses.dataclass(frozen=True, eq=False)
class Target:
    """A target observable on the grid ``x`` (nm or rad).

    Attributes:
        values: ``[K]`` or ``[R, K]`` (one row per pair or bonded type, named by ``rows``).
        error: standard errors with the shape of ``values``, or None.
        rows: row names (``"A-B"``, bond type names); empty for a single unnamed row.
        definition: how the target was computed (kernel, normalisation), so the matching observable can be chosen.
    """

    x: np.ndarray
    values: np.ndarray
    error: np.ndarray | None = None
    rows: tuple[str, ...] = ()
    definition: str = ""

    def __post_init__(self):
        x, v = np.asarray(self.x, float), np.asarray(self.values, float)
        if x.ndim != 1 or v.shape[-1] != x.shape[0] or v.ndim > 2:
            raise ValueError(f"values {v.shape} do not match the grid {x.shape}")
        if self.rows and (v.ndim != 2 or v.shape[0] != len(self.rows)):
            raise ValueError(f"{len(self.rows)} row names for values of shape {v.shape}")
        if self.error is not None and np.shape(self.error) != v.shape:
            raise ValueError("error must have the shape of values")
        object.__setattr__(self, "x", x)
        object.__setattr__(self, "values", v)
        object.__setattr__(self, "rows", tuple(self.rows))

    def row(self, name: str) -> np.ndarray:
        return self.values[self.rows.index(name)]

    def on(self, grid, rows=None, *, quantity: str = "values") -> np.ndarray:
        """Cubic interpolation onto ``grid`` (as chemtrain ``init_radial_distribution_target``); no extrapolation.

        ``rows`` selects and orders rows by name (e.g. an observable's ``names``); ``quantity="error"``
        interpolates the errors instead.
        """
        g = np.asarray(grid, float)
        if g.min() < self.x[0] - 1e-12 or g.max() > self.x[-1] + 1e-12:
            raise ValueError(f"grid [{g.min()}, {g.max()}] lies outside the target grid [{self.x[0]}, {self.x[-1]}]")
        data = self.values if quantity == "values" else self.error
        if data is None:
            raise ValueError("this target has no errors")
        data = np.atleast_2d(data)
        if rows is not None:
            data = np.stack([data[self.rows.index(r)] for r in rows])
        out = interp1d(self.x, data, kind="cubic", axis=-1)(np.clip(g, self.x[0], self.x[-1]))
        return out if (rows is not None or self.values.ndim == 2) else out[0]


@dataclasses.dataclass(frozen=True, eq=False)
class Reference:
    """Reference data of one state point.

    Attributes:
        name: state-point name.
        temperature: K.
        targets: observable name -> :class:`Target` (``"rdf"``, ``"bond"``, ``"angle"``, ``"dihedral"``, ...).
        scalars: name -> ``(value, error or None)``; pressures in bar, densities in g/cm^3, energies in kJ/mol.
        positions, box: an initial configuration (nm), or None.
        manifest: provenance (source files, frames used, mapping, tool versions).
    """

    name: str
    temperature: float | None = None
    targets: dict[str, Target] = dataclasses.field(default_factory=dict)
    scalars: dict[str, tuple[float, float | None]] = dataclasses.field(default_factory=dict)
    positions: np.ndarray | None = None
    box: np.ndarray | None = None
    manifest: dict = dataclasses.field(default_factory=dict)

    def scalar(self, name: str) -> float:
        return float(self.scalars[name][0])


def save_reference(directory: str | Path, ref: Reference) -> Path:
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    arrays: dict = {}
    for name, t in ref.targets.items():
        arrays.setdefault("targets", {})[name] = {"x": t.x, "values": t.values,
                                                  **({"error": t.error} if t.error is not None else {})}
    if ref.positions is not None:
        arrays["config"] = {"positions": np.asarray(ref.positions), "box": np.asarray(ref.box)}
    if arrays:
        save_tree(d / "reference.npz", arrays)
    meta = {
        "diffcg_reference": 1, "name": ref.name, "temperature": ref.temperature,
        "targets": {n: {"rows": list(t.rows), "definition": t.definition} for n, t in ref.targets.items()},
        "scalars": {n: [float(v), None if e is None else float(e)] for n, (v, e) in ref.scalars.items()},
        "units": {"length": "nm", "angle": "rad", "pressure": "bar", "density": "g/cm^3", "energy": "kJ/mol"},
        "manifest": ref.manifest,
    }
    (d / "manifest.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
    return d


def load_reference(directory: str | Path) -> Reference:
    d = Path(directory)
    meta = json.loads((d / "manifest.json").read_text())
    if meta.get("diffcg_reference") != 1:
        raise ValueError(f"{d} is not a DiffCG reference (version {meta.get('diffcg_reference')!r})")
    arrays = load_tree(d / "reference.npz") if (d / "reference.npz").exists() else {}
    targets = {
        n: Target(a["x"], a["values"], a.get("error"), tuple(meta["targets"][n]["rows"]),
                  meta["targets"][n]["definition"])
        for n, a in arrays.get("targets", {}).items()
    }
    cfg = arrays.get("config", {})
    scalars = {n: (v, e) for n, (v, e) in meta["scalars"].items()}
    return Reference(meta["name"], meta["temperature"], targets, scalars, cfg.get("positions"), cfg.get("box"),
                     meta.get("manifest", {}))


# ---------------------------------------------------------------- converters
def read_votca_table(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """``x, y`` from a VOTCA-style table (columns x, y, flag), as the DiffCG v0.1 ``.tgt`` targets."""
    data = np.loadtxt(path, usecols=(0, 1), ndmin=2)
    return data[:, 0], data[:, 1]


def reference_from_v01(directory: str | Path, name: str, files: Mapping[str, tuple[str, str]], *,
                       temperature: float | None = None, definitions: Mapping[str, str] | None = None) -> Reference:
    """Build a reference from v0.1 ``.tgt`` tables.

    ``files = {key: (file name, row name)}`` with ``key`` the observable (``"rdf"``, ``"bond"``, ...) or
    ``"observable:anything"`` to give one observable several rows, e.g. ``{"bond:1": ("bondAA.tgt", "1"),
    "bond:2": ("bondAB.tgt", "2")}``. Rows of one observable must share the grid. Units are those of the files
    (nm, rad)."""
    d = Path(directory)
    grouped: dict[str, list[tuple[str, np.ndarray, np.ndarray]]] = {}
    for obs, (fname, row) in files.items():
        x, y = read_votca_table(d / fname)
        grouped.setdefault(obs.split(":")[0], []).append((row, x, y))
    targets = {}
    for obs, items in grouped.items():
        x0 = items[0][1]
        for _, x, _ in items[1:]:
            if x.shape != x0.shape or not np.allclose(x, x0):
                raise ValueError(f"tables of {obs!r} do not share a grid")
        targets[obs] = Target(x0, np.stack([y for _, _, y in items]), None, tuple(r for r, _, _ in items),
                              (definitions or {}).get(obs, "DiffCG v0.1 .tgt table"))
    manifest = {"source": "DiffCG v0.1 .tgt", "directory": str(d), "files": {k: v[0] for k, v in files.items()}}
    return Reference(name, temperature, targets, {}, manifest=manifest)


def reference_from_diffcg_water(path: str | Path, *, name: str | None = None, rdf_row: str = "A-A",
                                adf_row: str = "A") -> Reference:
    """Read a DiffCG-water target file (``aa_reference/*/targets/<model>_<phase>_T<T>_osite.npz``).

    Keeps the trainer-kernel RDF (``rdf``, chemtrain kernel; matches :class:`diffcg.observables.RDF` with
    ``norm="density"``) and the neighbour ADF, the pressure (bar), the NPT density (converted to g/cm^3) and
    energies, and the initial configuration ``r_init`` in ``box``.
    """
    p = Path(path)
    with np.load(p, allow_pickle=False) as f:
        get = {k: f[k] for k in f.files}
    temperature = float(get["temperature"])
    targets = {}
    if "rdf" in get:
        targets["rdf"] = Target(get["rdf"][:, 0], get["rdf"][None, :, 1],
                                get["rdf_err"][None] if "rdf_err" in get else None, (rdf_row,),
                                str(get.get("rdf_definition", "")))
    if "adf" in get:
        targets["adf"] = Target(get["adf"][:, 0], get["adf"][None, :, 1],
                                get["adf_err"][None] if "adf_err" in get else None, (adf_row,),
                                str(get.get("adf_definition", "")))
    scalars = {}
    for key, out, factor in [("pressure_bar", "pressure_bar", 1.0),
                             ("density_npt_kg_m3", "density_g_cm3", 1.0 / KG_M3_PER_G_CM3),
                             ("epot_nvt_kj_mol", "epot_nvt_kj_mol", 1.0), ("epot_npt_kj_mol", "epot_npt_kj_mol", 1.0),
                             ("enthalpy_npt_kj_mol", "enthalpy_npt_kj_mol", 1.0)]:
        if key in get:
            err = get.get(key + "_err")
            scalars[out] = (float(get[key]) * factor, None if err is None else float(err) * factor)
    manifest = {"source": "DiffCG-water targets", "file": p.name}
    for key in ("model", "phase", "mapping", "role", "preps", "n_frames_per_prep", "frame_dt_ps", "discard_ps"):
        if key in get:
            v = get[key]
            manifest[key] = v.tolist() if np.ndim(v) else v.item()
    if name is None:
        name = f"{manifest.get('phase', 'state')}_T{temperature:g}"
    return Reference(name, temperature, targets, scalars,
                     get.get("r_init"), get.get("box"), manifest)
