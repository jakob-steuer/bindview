"""An interface between two proteins, and the two of them opened like a book.

A SKETCH, not part of bindview: nothing here is tested or promised. The model of the book is bindview's now
(:mod:`bindview.openbook.model`) and is imported from there; left here is what only the sketches use: a chain cut
in two, and the residues of several models.

The book: a plane is laid through the atoms of the interface. Seen from the side, partner A is on the left
of it and partner B on the right, and the longer axis of the interface stands upright. That axis is the
spine. A is turned a quarter turn one way about it and B a quarter turn the other way, so both faces look
at the reader. Two residues that touched across the interface are then at the same height, and mirrored
left to right.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

from bindview.openbook.model import *  # noqa: E402,F401,F403  (the package's now; see the docstring)
from bindview.openbook.model import _complete, _sphere  # noqa: E402,F401
from bindview import Structure, read_structure  # noqa: E402
from bindview.distance_table import interface_contacts  # noqa: E402
from bindview.pae import IPSAE_CUTOFF, Pae, ipsae_d0  # noqa: E402

from bindview.openbook.surface import PROBE, radii  # noqa: E402


def split(st: Structure, chain: str, parts: "dict[str, tuple[int, int]]") -> Structure:
    """One chain cut into several: every residue of ``chain`` whose number is in a range of ``parts``
    (name of the new chain: first and last number) gets that name. For two domains of one chain."""
    out = []
    for a in st.atoms:
        name = next((n for n, (lo, hi) in parts.items() if a.chain == chain and lo <= a.resnum <= hi), None)
        if a.chain != chain or name is not None:
            out.append(replace(a, index=len(out), chain=name or a.chain))
    return Structure(out, st.source, dict(st.chem_comp_smiles), st.plddt_scale, st.qa_metrics)


def _near(st: Structure, chains_a, chains_b) -> "set[tuple[int, str, int, str]]":
    """The residues at the interface of a model, as (side, chain, number, insertion code), and no more."""
    sides = []
    for chains in (chains_a, chains_b):
        atoms = [a for c in chains for k in st.polymer_residues(c) for a in st.residue_atoms(k)
                 if a.element.upper() != "H"]
        sides.append((atoms, np.array([a.xyz for a in atoms], dtype=float).reshape(-1, 3)))
    (a, pa), (b, pb) = sides
    if not len(pa) or not len(pb):
        return set()
    d = np.linalg.norm(pa[:, None, :] - pb[None, :, :], axis=2)
    return ({(0, x.chain, x.resnum, x.icode) for x, close in zip(a, d.min(axis=1) <= NEAR) if close}
            | {(1, x.chain, x.resnum, x.icode) for x, close in zip(b, d.min(axis=0) <= NEAR) if close})


def ensemble(cx: Complex, models, chains_a, chains_b) -> Complex:
    """Other models of the same complex (paths or structures): every residue at the interface of ``cx``
    learns in what share of all the models, ``cx`` among them, it is at the interface."""
    count = {r.index: 1 for r in cx.residues if len(r.near)}
    n = 1
    for m in models:
        near = _near(m if isinstance(m, Structure) else read_structure(m), chains_a, chains_b)
        n += 1
        for i in count:
            r = cx.residues[i]
            count[i] += (r.side, r.chain, r.number, r.icode) in near
    cx.shared, cx.models = {i: c / n for i, c in count.items()}, n
    return cx


