"""Nested dicts of arrays <-> ``.npz`` files keyed by tree path (design section 13).

``{"pair": {"A-B": y}}`` is stored under the key ``"pair/A-B"``, so no serialisation library is needed and the
files open with plain NumPy.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np

__all__ = ["flatten_tree", "load_tree", "save_tree", "unflatten_tree"]

SEP = "/"


def flatten_tree(tree: Mapping, prefix: str = "") -> dict[str, np.ndarray]:
    """``{"a": {"b": x}}`` -> ``{"a/b": x}``. Leaves become NumPy arrays; keys must be non-empty strings
    without ``/``."""
    out: dict[str, np.ndarray] = {}
    for key, value in tree.items():
        if not isinstance(key, str) or not key or SEP in key:
            raise ValueError(f"tree keys must be non-empty strings without {SEP!r}, got {key!r}")
        path = f"{prefix}{SEP}{key}" if prefix else key
        if isinstance(value, Mapping):
            if not value:
                raise ValueError(f"empty subtree at {path!r} cannot be stored")
            out.update(flatten_tree(value, path))
        else:
            out[path] = np.asarray(value)
    return out


def unflatten_tree(flat: Mapping[str, np.ndarray]) -> dict:
    tree: dict = {}
    for path, value in flat.items():
        *parents, leaf = path.split(SEP)
        node = tree
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = value
    return tree


def save_tree(path: str | Path, tree: Mapping) -> None:
    """Write a nested dict of arrays to ``path`` (an uncompressed ``.npz``)."""
    np.savez(Path(path), **flatten_tree(tree))


def load_tree(path: str | Path) -> dict:
    """Read a file written by :func:`save_tree`; leaves are NumPy arrays (0-d for scalars)."""
    with np.load(Path(path), allow_pickle=False) as f:
        return unflatten_tree({k: f[k] for k in f.files})
