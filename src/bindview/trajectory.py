"""Many frames of one complex: a trajectory, or more samples than can be drawn one by one.

An :class:`~bindview.ensemble.Ensemble` builds a diagram for every model and compares every two of them, which
is right for twenty models and not for a hundred thousand frames. A :class:`Trajectory` keeps tables instead:
for every frame which contacts it makes and how long each is, and where the ligand lies in its pocket. Figures
are drawn from the tables and from the library's diagram of one frame (:mod:`bindview.trajectory_views`).

**Where the frames come from.** No trajectory format is read here. ``frames`` is the coordinates as whatever
reads your trajectory gives them: an array of ``(frames, atoms, 3)`` in angstrom; a ``.npy`` file of one (it is
memory-mapped); a reader that has a length and gives one frame at a time, so that a long trajectory is never
held whole (a frame: ``(atoms, 3)``, or what carries it as ``.positions``, as the frames of an MDAnalysis
trajectory do); a list of those for several trajectories of one system; or structures of the same atoms
(``bindview.read_models``). The atoms are those of ``topology``, in its order. Frames must be whole: a molecule
that a periodic box has cut is put together by the reader, not here.

**What a contact is across frames** is the rule of an ensemble (:func:`bindview.ensemble.contact_key`): its kind,
its residue and the ligand's atoms up to the ligand's symmetry; a hydrophobic contact is its residue alone. Of a
ligand that is a chain, a contact is its kind and its two residues. The contacts of a frame are the plain
distance table's (:mod:`bindview.distance_table`).

**States** are not bindview's to define. A :class:`States` says for every frame which state it is in, and comes
from you (:meth:`States.read`, :meth:`States.from_labels`). :meth:`Trajectory.poses` is a first look where
there is none: the poses the ligand comes back to.
"""

from __future__ import annotations

import itertools
import math
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .diagram import Diagram, RenderResult
from .distance_table import contact_table, ligand_contacts
from .ensemble import _default_names, symmetry_classes
from .errors import EnsembleError, LigandNotFoundError
from .residues import format_residue_label
from .structure import Structure, read_structure
from .theme import Metrics, Palette

__all__ = ["Trajectory", "States", "TrajectoryContact", "VIEWS", "SHOWN", "WITHIN", "lasting_changes"]

#: The figures of a trajectory (:meth:`Trajectory.render`).
VIEWS = ("movement", "rows", "states", "played", "network", "surface")
#: A contact made in a smaller share of the frames is left out of a figure.
SHOWN = 0.10
#: Frames whose ligand lies this near a pose (RMSD, angstrom) are frames of that pose.
WITHIN = 2.0
#: Contacts are looked for among the residues within so many angstrom of the ligand.
NEAR = 12.0
#: What a contact is called, by its kind.
KIND_NAMES = {"hbond": "H-bond", "saltbridge": "salt bridge", "pi_stacking": "π-stacking",
              "pi_cation": "π-cation", "halogen": "halogen bond", "metal": "metal",
              "water_bridge": "water bridge", "hydrophobic": "hydrophobic", "covalent": "covalent"}
_KIND_RANK = {k: i for i, k in enumerate(("saltbridge", "hbond", "pi_stacking", "pi_cation", "halogen", "metal",
                                          "water_bridge", "hydrophobic", "covalent"))}
_CENTRES = ("pi_cation", "pi_stacking")         # measured between the middles of two groups
_NO_STATE = ("", "-", "none", "nan", "other", "na")


# ------------------------------------------------------------------------------------------------ states
@dataclass
class States:
    """Which state every frame is in.

    ``of_frame`` has a number for every frame: an index into ``names``, or -1 for a frame that is in no
    state. What a state is, is yours to say: clusters of your own analysis, the wells of a free-energy
    surface, bound and unbound. bindview draws what the frames of each state do.
    """

    of_frame: np.ndarray
    names: list[str]

    def __post_init__(self) -> None:
        self.of_frame = np.asarray(self.of_frame, dtype=int)
        self.names = [str(n) for n in self.names]
        if self.of_frame.ndim != 1:
            raise ValueError("states are one number for every frame")
        if len(self.of_frame) and (self.of_frame.max() >= len(self.names) or self.of_frame.min() < -1):
            raise ValueError(f"the states of the frames run from {self.of_frame.min()} to {self.of_frame.max()}, and "
                             f"there are {len(self.names)} names: each frame holds an index into them, or -1")

    @property
    def n(self) -> int:
        """How many states there are."""
        return len(self.names)

    @property
    def share(self) -> list[float]:
        """Of each state, the share of the frames that are in it."""
        return [float((self.of_frame == k).mean()) if len(self.of_frame) else 0.0 for k in range(self.n)]

    @property
    def unassigned(self) -> float:
        """The share of the frames that are in no state."""
        return float((self.of_frame < 0).mean()) if len(self.of_frame) else 0.0

    def mask(self, state: "int | str") -> np.ndarray:
        """The frames of one state, by its index or its name."""
        k = (self.names.index(state) if state in self.names else -1) if isinstance(state, str) else int(state)
        if not 0 <= k < self.n:
            raise ValueError(f"there is no state {state!r}: the states are {', '.join(self.names)}")
        return self.of_frame == k

    @classmethod
    def from_labels(cls, labels: Iterable[Any], names: "Mapping[Any, str] | None" = None) -> "States":
        """States from one label for every frame, as a clustering gives them.

        Numbers are taken in their order and called ``state 0``, ``state 1``, ...; words are the names, in the
        order of the alphabet (``pose 2`` before ``pose 10``). ``names`` gives other names, by label. A frame whose
        label is ``None``, empty, ``-``, ``other``, not a number, or a negative number is in no state.
        """
        raw = list(labels.tolist() if isinstance(labels, np.ndarray) else labels)

        def none(v: Any) -> bool:
            if v is None or (isinstance(v, float) and math.isnan(v)):
                return True
            return str(v).strip().lower() in _NO_STATE

        def number(v: Any) -> "int | None":
            try:
                f = float(v)
            except (TypeError, ValueError):
                return None
            return int(f) if f == int(f) else None

        given = [None if none(v) else v for v in raw]
        numbers = [number(v) if v is not None else None for v in given]
        if all(n is not None or v is None for n, v in zip(numbers, given)):
            keys: list[Any] = sorted({n for n in numbers if n is not None and n >= 0})
            index = {k: i for i, k in enumerate(keys)}
            of = [index.get(n, -1) if n is not None else -1 for n in numbers]
            called = [f"state {k}" for k in keys]
        else:
            keys = sorted({str(v).strip() for v in given if v is not None},
                          key=lambda s: [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", s)])
            index = {k: i for i, k in enumerate(keys)}
            of = [index[str(v).strip()] if v is not None else -1 for v in given]
            called = list(keys)
        if names:
            by_text = {str(k): str(v) for k, v in names.items()}
            called = [by_text.get(str(k), c) for k, c in zip(keys, called)]
        return cls(np.array(of, dtype=int), called)

    @classmethod
    def read(cls, path: "str | Path", frames: "int | None" = None) -> "States":
        """States from a file: which frame is in which state.

        A ``.npy`` file holds one label for every frame. A text file (``.csv``, ``.tsv``, ``.txt``) has one
        line for each frame with its state, or two columns, the frame (counted from 0) and its state; the
        columns are parted by commas, tabs or semicolons, or by blanks where a line has none of those. A first
        line that names the columns (``frame``, ``state``) is read as that, and lines that begin with ``#`` are
        left out. With a column of frames, a frame that the file does not name is in no state, and ``frames``
        says how many there are.
        """
        path = Path(path)
        if path.suffix == ".npy":
            return cls.from_labels(np.load(path, allow_pickle=False))

        def cells(line: str) -> list[str]:                # by commas, tabs or semicolons where there are any
            parted = re.split(r"[,;\t]", line) if re.search(r"[,;\t]", line) else line.split()
            return [c.strip() for c in parted]

        rows = [cells(line.strip()) for line in path.read_text(encoding="utf-8-sig").splitlines()
                if line.strip() and not line.lstrip().startswith("#")]
        if not rows:
            raise ValueError(f"{path.name} names no state")
        head = [c.lower() for c in rows[0]]
        state_at, frame_at = len(rows[0]) - 1, (0 if len(rows[0]) > 1 else None)
        if "state" in head or "frame" in head:
            state_at = head.index("state") if "state" in head else len(head) - 1
            frame_at = head.index("frame") if "frame" in head else None
            rows = rows[1:]
        try:
            labels = [r[state_at] if state_at < len(r) else "" for r in rows]
            if frame_at is None:
                return cls.from_labels(labels)
            at = [int(float(r[frame_at])) for r in rows]
        except (ValueError, IndexError):
            raise ValueError(f"{path.name}: a line does not hold a frame and its state") from None
        n = max(at) + 1 if frames is None else frames
        if at and (min(at) < 0 or max(at) >= n):
            raise ValueError(f"{path.name} names frame {max(at) if max(at) >= n else min(at)}, and there are {n} frames "
                             "(counted from 0)")
        every: list[Any] = [None] * n
        for i, label in zip(at, labels):
            every[i] = label
        return cls.from_labels(every)

    def write(self, path: "str | Path") -> None:
        """The states as a file that :meth:`read` reads: a line for every frame, with its number and its state."""
        lines = ["frame,state"] + [f"{i},{self.names[k] if k >= 0 else ''}" for i, k in enumerate(self.of_frame.tolist())]
        Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------------------------- contacts
@dataclass
class TrajectoryContact:
    """One contact of a trajectory: what it is, and in what share of the frames it is made."""

    kind: str
    chain: str
    number: int
    icode: str
    resname: str
    #: The sets of ligand atoms it was seen made with, and those of the residue.
    ligand_sets: list[tuple[str, ...]] = field(default_factory=list)
    partner_sets: list[tuple[str, ...]] = field(default_factory=list)
    #: Of a ligand that is a chain: its own residues that make it, as ``(number, name)``.
    own: tuple[tuple[str, str], ...] = ()
    share: float = 0.0
    key: tuple = ()

    @property
    def residue_id(self) -> tuple[str, int, str]:
        """Its residue: chain, number and insertion code."""
        return (self.chain, self.number, self.icode)

    def as_dict(self) -> dict[str, Any]:
        """The contact as plain data."""
        return {"type": self.kind, "chain": self.chain, "residue_number": self.number, "insertion_code": self.icode,
                "residue_name": self.resname, "ligand_atoms": [list(s) for s in self.ligand_sets],
                "ligand_residues": [list(o) for o in self.own], "share": self.share}


def _key_of(row: Mapping[str, Any], classes: "Mapping[str, int] | None") -> tuple:
    """What a row of a contact table is across frames; ``classes`` is None for a ligand that is a chain."""
    kind = str(row["interaction_type"])
    names = _names(row, "ligand")
    where = (str(row["chain"]), int(str(row["residue_number"])), str(row["insertion_code"]))
    if classes is None:
        return (kind, *where, tuple(sorted({n.split("/")[0] for n in names})))
    if kind == "hydrophobic":
        return (kind, *where)
    return (kind, *where, tuple(sorted({classes.get(n, -1) for n in names})))


def _names(row: Mapping[str, Any], side: str) -> list[str]:
    one = str(row.get(f"{side}_atom") or "")
    return [one] if one else [n for n in str(row.get(f"{side}_atoms") or "").split(",") if n]


def _frame(x: Any) -> "np.ndarray | None":
    """One frame as ``(atoms, 3)``, from an array or from what holds one as ``.positions``; None if it is neither."""
    x = getattr(x, "positions", x)
    shape = getattr(x, "shape", None)                        # (asked first: a reader is not to be read through here)
    if shape is None or len(shape) != 2 or shape[1] != 3:
        return None
    x = np.asarray(x)
    return x.astype(np.float32) if x.dtype.kind in "fiu" else None


def _with_coords(top: Structure, xyz: np.ndarray) -> Structure:
    """The topology with the coordinates of one frame."""
    atoms = [replace(a, x=r[0], y=r[1], z=r[2]) for a, r in zip(top.atoms, np.asarray(xyz, dtype=float).tolist())]
    return Structure(atoms=atoms, source=top.source, chem_comp_smiles=top.chem_comp_smiles, links=top.links)


class _Pocket:
    """One frame with only what lies about the ligand: every residue with an atom within ``near`` angstrom of
    an atom of the ligand, and the residues before and after each in its chain (a backbone atom is read with
    its neighbours). The detector then has a pocket to look through and not a whole system."""

    def __init__(self, top: Structure, ligand: np.ndarray, near: float) -> None:
        residues: dict = {}
        for a in top.atoms:
            residues.setdefault(a.residue, []).append(a.index)
        order = list(residues)
        number = {key: r for r, key in enumerate(order)}
        self.top, self.ligand, self.near = top, ligand, near
        self.residue_of = np.array([number[a.residue] for a in top.atoms])
        self.atoms_of = [residues[key] for key in order]
        self.beside = [[r + d for d in (-1, 1) if 0 <= r + d < len(order) and order[r + d].chain == key.chain]
                       for r, key in enumerate(order)]

    def __call__(self, x: np.ndarray) -> Structure:
        top = self.top
        x = np.asarray(x, dtype=float)
        lig = x[self.ligand]
        lo, hi = lig.min(axis=0) - self.near, lig.max(axis=0) + self.near
        box = np.flatnonzero(((x >= lo) & (x <= hi)).all(axis=1))
        close = box[(np.linalg.norm(x[box][:, None, :] - lig[None, :, :], axis=2) < self.near).any(axis=1)]
        keep = set(np.unique(self.residue_of[close]).tolist()) | set(np.unique(self.residue_of[self.ligand]).tolist())
        for r in list(keep):
            keep.update(self.beside[r])
        index = sorted(i for r in keep for i in self.atoms_of[r])
        atoms = [replace(top.atoms[i], index=j, x=r[0], y=r[1], z=r[2])
                 for j, (i, r) in enumerate(zip(index, x[index].tolist()))]
        have = {top.atoms[i].residue for i in index}
        return Structure(atoms=atoms, source=top.source, chem_comp_smiles=top.chem_comp_smiles,
                         links=tuple(k for k in top.links if k.a in have and k.b in have))


def _fit(mobile: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The turn and the two middles that put ``mobile`` on ``ref`` (least squares)."""
    mc, rc = mobile.mean(axis=0), ref.mean(axis=0)
    u, _, vt = np.linalg.svd((mobile - mc).T @ (ref - rc))
    sign = np.sign(np.linalg.det(vt.T @ u.T)) or 1.0
    return vt.T @ np.diag([1.0, 1.0, sign]) @ u.T, mc, rc


def _symmetries(names: Sequence[str], classes: "Mapping[str, int] | None", xyz: np.ndarray, most: int = 5000) -> np.ndarray:
    """The orders of the atoms that leave the molecule as it is: atoms of one symmetry class changed among each
    other so that every bond stays a bond (a bond: two heavy atoms within 1.9 angstrom)."""
    n = len(names)
    same = np.arange(n)[None, :]
    if classes is None:
        return same
    groups: dict = {}
    for i, name in enumerate(names):
        groups.setdefault(classes.get(name, name), []).append(i)
    several = [g for g in groups.values() if len(g) > 1]
    if not several or math.prod(math.factorial(len(g)) for g in several) > most:
        return same
    bonded = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=2) < 1.9
    out = []
    for choice in itertools.product(*(itertools.permutations(g) for g in several)):
        order = np.arange(n)
        for g, p in zip(several, choice):
            order[list(g)] = p
        if (bonded[np.ix_(order, order)] == bonded).all():
            out.append(order)
    return np.array(out) if out else same


def _rmsd_to(xyz: np.ndarray, ref: np.ndarray, orders: np.ndarray) -> np.ndarray:
    """Of every frame, the least RMSD to ``ref`` over the orders of its atoms; no fit."""
    best = np.full(len(xyz), np.inf)
    for order in orders:
        best = np.minimum(best, np.sqrt(((xyz - ref[order][None]) ** 2).sum(axis=2).mean(axis=1)))
    return best


def lasting_changes(state: np.ndarray, patience: int, runs: "np.ndarray | None" = None) -> list[tuple[int, int, int, int]]:
    """``(last frame of a stay that lasts, first frame of the next stay that lasts, from, to)`` where the two
    states differ; between the two the trajectory hesitates. A stay lasts if it is ``patience`` frames long.
    Of several trajectories, the changes within each."""
    if runs is not None and len(runs) and runs[0] != runs[-1]:
        out: list[tuple[int, int, int, int]] = []
        for r in np.unique(runs):
            w = np.flatnonzero(runs == r)
            out += [(a + int(w[0]), b + int(w[0]), s0, s1) for a, b, s0, s1 in lasting_changes(state[w], patience)]
        return out
    edges = np.r_[0, np.flatnonzero(np.diff(state) != 0) + 1, len(state)]
    stays = [(int(a), int(b), int(state[a])) for a, b in zip(edges[:-1], edges[1:]) if b - a >= patience]
    return [(b0 - 1, a1, s0, s1) for (_, b0, s0), (a1, _, s1) in zip(stays[:-1], stays[1:]) if s0 != s1]


# -------------------------------------------------------------------------------------------- trajectory
class Trajectory:
    """The frames of one complex as tables: which frame makes which contact, and where the ligand lies.

    Parameters
    ----------
    topology:
        A structure of the system (mmCIF or PDB, or a parsed :class:`~bindview.Structure`): the atoms of every
        frame, in their order.
    frames:
        The coordinates, in angstrom: an array of ``(frames, atoms, 3)``; a ``.npy`` file of one; a reader with
        a length that gives one frame at a time (``(atoms, 3)``, or what holds it as ``.positions``), read when
        a frame is needed and never held whole; a list of those for several trajectories of the one system; or
        structures of the same atoms.
    ligand, smiles:
        The ligand, as :meth:`Diagram.from_structure <bindview.diagram.Diagram.from_structure>` takes it: a
        residue, or a chain (a peptide), whose contacts are then counted residue by residue.
    partners:
        For a ligand that is a chain: the chains it lies on (left out: every other chain).
    step_ns, times:
        The time between two frames as they are given, in ns, or the time of every frame; left out, the frames
        are numbered. (The times written in a trajectory file are often not to be trusted.)
    stride:
        Take every so many frames.
    near:
        Contacts are looked for among the residues within so many angstrom of the ligand (12: wide enough for
        every rule of the distance table); ``None`` looks through the whole system in every frame.
    name:
        What the system is called in a title.
    ordered:
        ``False`` for samples that do not follow each other in time (the draws of a generative model, the models
        of an NMR entry): the figures then say models where they say frames, the surface gives no energy in kT
        (it holds how the models are spread, which need not be a population), and figures that need an order are
        refused.

    The tables: :attr:`made` (frames by contacts: is it made), :attr:`distance` (how long it is in every
    frame, made or not, in angstrom), :attr:`contacts`, :attr:`ligand_xyz` (the ligand's heavy atoms in every
    frame, after the frames are put on each other by their pocket), :attr:`runs` and :attr:`times`.
    """

    #: The figures of a trajectory (:meth:`render`).
    VIEWS = VIEWS

    def __init__(self, topology: "str | Path | Structure", frames: Any, ligand: Any, smiles: "str | None" = None, *,
                 partners: "Sequence[str] | None" = None, step_ns: "float | None" = None,
                 times: "Sequence[float] | None" = None, stride: int = 1, near: "float | None" = NEAR,
                 name: "str | None" = None, ordered: bool = True) -> None:
        self.topology = topology if isinstance(topology, Structure) else read_structure(topology)
        top = self.topology
        self.smiles = smiles
        self.name = name
        self.ordered = bool(ordered)
        #: What deviated from the clean path, in words.
        self.warnings: list[str] = []
        if stride < 1:
            raise ValueError("stride is 1 or more")
        self._sources, self._where = self._open(frames, stride)
        #: What each structure given is called, as an ensemble calls it: by the number its file gives it, or by its file.
        self._names = _default_names(frames) if isinstance(frames, (list, tuple)) and all(
            isinstance(s, Structure) for s in frames) else None
        n = len(self._where)
        if n < 2:
            raise ValueError("a trajectory needs at least two frames")
        #: Of several trajectories read as one: which of them a frame is of.
        self.runs = np.array([r for r, _ in self._where])
        self.step_ns = None if step_ns is None else float(step_ns) * stride
        if times is not None:
            given = np.asarray(times, dtype=float)
            total = sum(len(s) for s in self._sources)
            if len(given) == total:
                first = np.cumsum([0] + [len(s) for s in self._sources])
                given = np.array([given[first[r] + i] for r, i in self._where])
            if len(given) != n:
                raise ValueError(f"{len(np.asarray(times))} times for {n} frames: give one for every frame")
            self.times: "np.ndarray | None" = given
            if self.step_ns is None and n > 1:
                same = np.diff(self.runs) == 0
                self.step_ns = float(np.median(np.diff(given)[same])) if same.any() else None
        elif self.step_ns is not None:
            start = {r: next(i for i, (q, _) in enumerate(self._where) if q == r) for r in set(self.runs.tolist())}
            self.times = np.array([(i - start[r]) * self.step_ns for i, (r, _) in enumerate(self._where)])
        else:
            self.times = None

        # Which residue or chain the ligand is, and its atoms by the names the contact tables give them.
        self.partners: "list[str] | None" = list(partners) if partners is not None else None
        try:
            if self.partners is not None:
                raise LigandNotFoundError("a chain")
            self.ligand: Any = ligand
            mine = [(a.name, a) for a in top.residue_atoms(top.select_ligand(ligand))]
            self.chain_ligand = False
        except LigandNotFoundError:
            chains = {a.chain for a in top.atoms}
            if not isinstance(ligand, str) or ligand not in chains or len(top.polymer_residues(ligand)) < 2:
                raise
            self.ligand = ligand
            mine = [(f"{a.resnum}{a.icode}/{a.name}", a) for a in top.atoms if a.chain == ligand]
            self.chain_ligand = True
        self._classes = None if self.chain_ligand else symmetry_classes(
            Diagram.from_structure(top, ligand, smiles=smiles, interactions=[]).ligand)
        own = {a.index for _, a in mine}
        heavy = [(name, a) for name, a in mine if a.element not in ("H", "D")]
        #: The names of the ligand's heavy atoms, in the order of :attr:`ligand_xyz` (of a chain: ``number/atom``).
        self.ligand_names = [name for name, _ in heavy]
        lig_all = np.array(sorted(own))
        self._check_units(lig_all)

        # First reading: the contacts of every frame.
        cut = _Pocket(top, lig_all, near) if near is not None else None
        keys: dict[tuple, int] = {}
        found: list[TrajectoryContact] = []
        hits: list[tuple[int, int, float]] = []
        resname = {f"{a.resnum}{a.icode}": a.resname for _, a in mine}
        for f in range(n):
            x = self.coordinates(f)
            st = cut(x) if cut is not None else _with_coords(top, x)
            for row in self._rows(st):
                key = _key_of(row, self._classes)
                k = keys.get(key)
                if k is None:
                    k = keys[key] = len(found)
                    found.append(TrajectoryContact(str(row["interaction_type"]), str(row["chain"]), int(str(row["residue_number"])),
                                              str(row["insertion_code"]), str(row["residue_name"]), key=key,
                                              own=tuple((u, resname.get(u, "")) for u in key[-1]) if self.chain_ligand else ()))
                c = found[k]
                for sets, side in ((c.ligand_sets, "ligand"), (c.partner_sets, "protein")):
                    names = tuple(_names(row, side))
                    if names and names not in sets:
                        sets.append(names)
                hits.append((f, k, float(str(row["distance"]))))
        m = len(found)
        #: Frames by contacts: is the contact made in the frame.
        self.made = np.zeros((n, m), dtype=bool)
        for f, k, _ in hits:
            self.made[f, k] = True
        #: Every contact that any frame makes.
        self.contacts: list[TrajectoryContact] = found
        for k, c in enumerate(found):
            c.share = float(self.made[:, k].mean())

        # Second reading: the atoms that are needed, in every frame.
        index = {(a.chain, a.resnum, a.icode, a.name): a.index for a in top.atoms}
        lig_index = {name: a.index for name, a in mine}
        wanted = {c.residue_id for c in found if c.share >= SHOWN}
        pocket = [a.index for a in top.atoms if (a.chain, a.resnum, a.icode) in wanted and a.index not in own
                  and a.element not in ("H", "D")]
        if len(pocket) < 4:                               # no pocket to speak of: the protein's backbone, then
            pocket = [a.index for a in top.atoms if a.index not in own and a.name in ("CA", "P")]
        partner_index = [[[index[(*c.residue_id, a)] for a in ps if (*c.residue_id, a) in index] for ps in c.partner_sets]
                         for c in found]
        need = sorted({a.index for _, a in heavy} | set(pocket)
                      | {lig_index[a] for c in found for ls in c.ligand_sets for a in ls if a in lig_index}
                      | {i for per in partner_index for ps in per for i in ps})
        at = {i: j for j, i in enumerate(need)}
        xyz = np.empty((n, len(need), 3), dtype=np.float32)
        for f in range(n):
            xyz[f] = self.coordinates(f)[need]
        element = {a.index: a.element for a in top.atoms}
        #: Frames by contacts: how long the contact is in the frame, made or not (angstrom): the least distance
        #: between the groups it was ever seen between, or that of their middles for a contact of rings.
        self.distance = np.full((n, m), np.inf, dtype=np.float32)
        for k, c in enumerate(found):
            for ls in c.ligand_sets:
                li = [at[lig_index[a]] for a in ls if a in lig_index]
                for pi_ in partner_index[k]:
                    pi = [at[i] for i in pi_]
                    if not li or not pi:
                        continue
                    if c.kind in _CENTRES:
                        d = np.linalg.norm(xyz[:, li].mean(axis=1) - xyz[:, pi].mean(axis=1), axis=1)
                    else:
                        if c.kind == "saltbridge":
                            li = [i for i in li if element[need[i]] in ("N", "O")] or li
                            pi = [i for i in pi if element[need[i]] in ("N", "O")] or pi
                        d = np.linalg.norm(xyz[:, li][:, :, None, :] - xyz[:, pi][:, None, :, :], axis=3).min(axis=(1, 2))
                    self.distance[:, k] = np.minimum(self.distance[:, k], d)

        # The ligand in every frame, the frames put on each other by their pocket.
        lig = [at[a.index] for _, a in heavy]
        #: The ligand's heavy atoms in every frame (frames by atoms by 3), after every frame is put on one
        #: of them by its pocket: the heavy atoms of the residues with a contact in a tenth of the frames or more.
        self.ligand_xyz = xyz[:, lig].copy()
        if len(pocket) >= 3:
            pk = [at[i] for i in pocket]
            ref = xyz[self.typical(), pk].astype(float)
            for f in range(n):
                rot, mc, rc = _fit(xyz[f, pk].astype(float), ref)
                self.ligand_xyz[f] = (xyz[f, lig].astype(float) - mc) @ rot.T + rc
        else:
            self.warnings.append("the frames could not be put on each other (the ligand has no pocket of three atoms "
                                 "or more): its movement and its poses are those of the coordinates as they are given")
        self._drawn: dict[tuple, Any] = {}

    # ------------------------------------------------------------------------------------------ reading
    @staticmethod
    def _open(frames: Any, stride: int) -> tuple[list[Any], list[tuple[int, int]]]:
        """The sources of the frames, and for every frame taken which source it is of and where in it."""
        def array(x: Any) -> bool:                           # (frames, atoms, 3)
            shape = getattr(x, "shape", None)
            return shape is not None and len(shape) == 3 and shape[2] == 3

        def file(x: Any) -> bool:
            return isinstance(x, (str, Path)) and str(x).endswith(".npy")

        def reader(x: Any) -> bool:                          # a length, and one frame for a number
            if isinstance(x, (str, bytes, Path, Mapping)) or not hasattr(x, "__len__") or not hasattr(x, "__getitem__"):
                return False
            try:
                return len(x) > 0 and _frame(x[0]) is not None
            except (TypeError, ValueError, IndexError, KeyError):
                return False

        def one(x: Any) -> bool:
            return array(x) or file(x) or reader(x)

        if isinstance(frames, (str, Path)) and not file(frames):
            raise ValueError(f"{Path(frames).name}: no trajectory format is read here; give the coordinates as an "
                             "array of (frames, atoms, 3) in angstrom, as your reader has them")
        several = isinstance(frames, (list, tuple)) and len(frames) > 0
        if several and all(isinstance(s, Structure) for s in frames):
            first = [(a.chain, a.resnum, a.icode, a.name) for a in frames[0].atoms]
            for s in frames[1:]:
                if [(a.chain, a.resnum, a.icode, a.name) for a in s.atoms] != first:
                    raise EnsembleError("the structures do not hold the same atoms in the same order: they are not "
                                        "the frames of one trajectory")
            sources: list[Any] = [np.array([[(a.x, a.y, a.z) for a in s.atoms] for s in frames], dtype=np.float32)]
        elif array(frames) or file(frames):
            sources = [frames]
        elif several and all(array(s) or file(s) for s in frames):
            sources = list(frames)
        elif reader(frames):                                 # (a list of frames is one, too)
            sources = [frames]
        elif several and all(one(s) for s in frames):
            sources = list(frames)
        else:
            raise ValueError("frames are an array of (frames, atoms, 3) in angstrom, a .npy file of one, a reader "
                             "with a length that gives one frame at a time, a list of those, or structures of the "
                             "same atoms")
        sources = [np.load(s, mmap_mode="r") if file(s) else s for s in sources]
        return sources, [(r, i) for r, s in enumerate(sources) for i in range(0, len(s), stride)]

    def _check_units(self, ligand: np.ndarray) -> None:
        atoms = self.topology.atoms
        first = self.coordinates(0).astype(float)
        if first.shape != (len(atoms), 3):
            raise EnsembleError(f"a frame has {first.shape[0]} atoms and the topology has {len(atoms)}: the frames "
                                "are not those of this topology")
        ref = np.array([(a.x, a.y, a.z) for a in atoms])
        mine, theirs = float(first.std(axis=0).mean()), float(ref.std(axis=0).mean())
        if mine > 0 and 8.0 < theirs / mine < 12.5:
            raise ValueError("the coordinates of the frames are a tenth of the topology's: they look like "
                             "nanometres, and angstrom are needed (multiply by 10)")

    def coordinates(self, frame: int) -> np.ndarray:
        """The coordinates of one frame, ``(atoms, 3)`` in angstrom."""
        r, i = self._where[frame]
        x = _frame(self._sources[r][i])
        if x is None:
            raise EnsembleError(f"frame {i} of the frames given is not (atoms, 3) coordinates")
        return x

    def structure(self, frame: int) -> Structure:
        """One frame as a structure."""
        return _with_coords(self.topology, self.coordinates(frame))

    def _rows(self, st: Structure) -> list[dict[str, object]]:
        if self.chain_ligand:
            return contact_table(st, self.ligand, partners=self.partners)
        return ligand_contacts(st, self.ligand, self.smiles)

    # --------------------------------------------------------------------------------------------- data
    @property
    def n(self) -> int:
        """How many frames there are."""
        return len(self._where)

    @property
    def n_runs(self) -> int:
        """How many trajectories were read as one."""
        return len(self._sources)

    def _frames_in(self, lasting: float) -> int:
        """A length of time as a number of frames, one at least: ns where the frames have a time, else frames."""
        return max(1, int(round(lasting / self.step_ns))) if self.step_ns else max(1, int(round(lasting)))

    def label(self, k: int, kind: bool = True) -> str:
        """What a contact is called in a figure: ``Asp189 salt bridge``; of a chain, ``Phe19 · Leu54 H-bond``."""
        c = self.contacts[k]
        several = len({x.chain for x in self.contacts}) > 1
        res = format_residue_label(c.resname, c.number, c.icode, c.chain if several else None)
        if c.own:
            res = "+".join(f"{name.capitalize()}{number}" for number, name in c.own) + " · " + res
        if not kind:
            return res
        twins = [x for x in self.contacts if (x.kind, x.residue_id, x.own) == (c.kind, c.residue_id, c.own)]
        more = ""
        if len(twins) > 1 and c.ligand_sets:                   # two of a kind with one residue: by the ligand's atoms
            more = " " + "/".join(sorted({a.split("/")[-1] for s in c.ligand_sets for a in s})[:3])
        return f"{res} {KIND_NAMES.get(c.kind, c.kind)}{more}"

    def _mask(self, frames: Any = None, states: "States | None" = None) -> np.ndarray:
        """Some of the frames as a mask: ``None`` (all), a mask, a list of frames, or the name or number of a
        state of ``states``."""
        if frames is None:
            return np.ones(self.n, dtype=bool)
        if isinstance(frames, (str, int)) and not isinstance(frames, bool):
            if states is None:
                raise ValueError(f"{frames!r} names a state: say of which states (states=)")
            return self.states(states).mask(frames)
        a = np.asarray(frames)
        if a.dtype == bool:
            if len(a) != self.n:
                raise ValueError(f"a mask of {len(a)} frames for a trajectory of {self.n}")
            return a
        out = np.zeros(self.n, dtype=bool)
        out[a.astype(int)] = True
        return out

    @property
    def _word(self) -> str:
        """What a figure calls the frames: samples without an order are the models of a set, as an ensemble's are."""
        return "frames" if self.ordered else "models"

    def _called(self, frame: int) -> str:
        """What a figure calls one of them: a frame by its number, as ``frame=`` takes it; a model as an ensemble
        calls it, so counted from 1 where its file gives it no number."""
        if self.ordered:
            return f"frame {frame}"
        r, i = self._where[frame]
        k = sum(len(s) for s in self._sources[:r]) + i
        return self._names[k] if self._names is not None else f"model {k + 1}"

    def _some(self, which: np.ndarray, frames: Any = None, states: "States | None" = None) -> str:
        """What a share of some of the frames is a share of: ``8 frames of open``."""
        n = int(which.sum())
        of = f"{n:,} {self._word if n != 1 else self._word[:-1]}"
        if states is not None and isinstance(frames, (str, int)) and not isinstance(frames, bool):
            of += f" of {states.names[frames] if isinstance(frames, int) else frames}"
        return of

    def states(self, states: Any) -> States:
        """States for this trajectory from what was given: a :class:`States`, a file (:meth:`States.read`), or
        a label for every frame.

        One for every frame as the frames were given, or, with a ``stride``, one for every frame that is left.
        The frames a file numbers are the frames as they were given."""
        given = sum(len(s) for s in self._sources)
        if isinstance(states, States):
            st = states
        elif isinstance(states, (str, Path)):
            st = States.read(states, given)
        else:
            st = States.from_labels(states)
        if len(st.of_frame) == given != self.n:              # of every frame given: those of the frames taken
            first = np.cumsum([0] + [len(s) for s in self._sources])
            st = States(st.of_frame[[int(first[r]) + i for r, i in self._where]], list(st.names))
        if len(st.of_frame) != self.n:
            of = f" ({given} before the stride)" if given != self.n else ""
            raise ValueError(f"states for {len(st.of_frame)} frames, and the trajectory has {self.n}{of}: one is needed "
                             "for every frame")
        return st

    def shown(self, least: float = SHOWN, states: "States | None" = None) -> list[int]:
        """The contacts of a figure, in its order: those made in ``least`` of the frames or more, or by half the
        frames of a state that holds ``least`` of them; the chain that is contacted most first, then along it."""
        occ = self.made.mean(axis=0)
        keep = occ >= least
        if states is not None:
            for k in range(states.n):
                w = states.of_frame == k
                if w.mean() >= least:
                    keep |= self.made[w].mean(axis=0) >= 0.5
        weight: dict[str, float] = {}
        for k, c in enumerate(self.contacts):
            weight[c.chain] = weight.get(c.chain, 0.0) + float(occ[k])
        return sorted(np.flatnonzero(keep).tolist(),
                      key=lambda k: (-weight[self.contacts[k].chain], self.contacts[k].chain, self.contacts[k].number,
                                     _KIND_RANK.get(self.contacts[k].kind, 99), -occ[k]))

    def typical(self, frames: Any = None) -> int:
        """The frame to draw for some frames: it makes the contacts that most of them make and not the others."""
        which = self._mask(frames)
        occ = self.made[which].mean(axis=0)
        score = np.where(self.made, occ[None, :], 1.0 - occ[None, :]).sum(axis=1)
        score[~which] = -1.0
        best = int(np.argmax(score))
        shown = np.flatnonzero(occ >= SHOWN)
        count = self.made[:, shown].sum(axis=1)
        usual = float(np.median(count[which]))
        if count[best] >= usual / 2:
            return best
        # Where no contact is made by most of the frames, the frame above makes none at all. Then: of the frames
        # that make as many of the contacts drawn as frames usually do, the one that makes the most common ones.
        weight = (self.made[:, shown] * occ[shown][None, :]).sum(axis=1)
        weight[~which | (np.abs(count - usual) > 1)] = -1.0
        return int(np.argmax(weight))

    def _fullest(self, shown: "Sequence[int] | None" = None) -> int:
        """The frame that makes the most of the contacts of a figure: drawn where every contact should have a line."""
        cols = list(self.shown() if shown is None else shown)
        occ = self.made.mean(axis=0)
        return int(np.argmax(self.made[:, cols].sum(axis=1) + 1e-3 * np.where(self.made, occ, 1 - occ).sum(axis=1)))

    def rmsf(self, frames: Any = None) -> np.ndarray:
        """How much each heavy atom of the ligand moves in its pocket over some frames: its spread about its mean
        place (angstrom), in the order of :attr:`ligand_names`."""
        xyz = self.ligand_xyz[self._mask(frames)].astype(float)
        return np.sqrt(((xyz - xyz.mean(axis=0)) ** 2).sum(axis=2).mean(axis=0))

    def poses(self, within: float = WITHIN, least: float = 0.02, *, free: bool = True, most: int = 12,
              sample: int = 3000) -> States:
        """The poses the ligand comes back to, as states: a first look where no states are given.

        The pose with the most frames within ``within`` angstrom of it (RMSD of the ligand's heavy atoms, of a
        chain its backbone, the frames put on each other by their pocket and the ligand not fitted) is a state,
        with those frames; of the frames left, again; until a pose has under ``least`` of the frames (the
        clustering of Daura et al., 1999). Looked for among ``sample`` frames evenly through the trajectory.
        ``free``: frames of no pose in which the ligand makes no contact are a state of their own, ``free``.
        The other frames of no pose are in no state.
        """
        names = self.ligand_names
        if self.chain_ligand:
            atoms = [j for j, nm in enumerate(names) if nm.split("/")[-1] in ("N", "CA", "C", "O")] or list(range(len(names)))
            orders = np.arange(len(atoms))[None, :]
        else:
            atoms = list(range(len(names)))
            orders = _symmetries(names, self._classes, self.ligand_xyz[0].astype(float))
        body = self.ligand_xyz[:, atoms].astype(float)
        n = self.n
        pick = np.unique(np.linspace(0, n - 1, min(n, sample)).astype(int))
        x = body[pick]
        near = np.array([_rmsd_to(x, x[i], orders) < within for i in range(len(pick))])
        left = np.ones(len(pick), dtype=bool)
        centres: list[int] = []
        while left.any() and len(centres) < most:
            count = (near & left[None, :]).sum(axis=1)
            count[~left] = -1
            i = int(np.argmax(count))
            if count[i] < max(2.0, least * len(pick)):         # (one frame alone is no pose that is come back to)
                break
            centres.append(int(pick[i]))
            left &= ~near[i]
        of = np.full(n, -1)
        for c in reversed(range(len(centres))):
            of[_rmsd_to(body, body[centres[c]], orders) < within] = c
        order = sorted(range(len(centres)), key=lambda c: -int((of == c).sum()))
        place = {c: k for k, c in enumerate(order)}
        of_frame = np.array([place.get(int(c), -1) for c in of])
        called = [f"pose {k + 1}" for k in range(len(centres))]
        alone = (of_frame < 0) & ~self.made.any(axis=1) if free else np.zeros(n, dtype=bool)
        if alone.any():
            of_frame[alone] = len(called)
            called.append("free")
        return States(of_frame, called)

    # ------------------------------------------------------------------------------------------ figures
    def _frame_rows(self, frame: int, shares: "np.ndarray | None" = None,
                   only: "Sequence[int] | None" = None) -> list[tuple[dict[str, object], int]]:
        """The contact table of one frame, each row with the number of its contact among :attr:`contacts`; with
        ``shares`` (a share for every contact) each row carries its contact's as its occupancy. ``only``: of
        these contacts."""
        wanted = None if only is None else set(only)
        index = {c.key: k for k, c in enumerate(self.contacts)}
        out = []
        for row in self._rows(self.structure(frame)):
            k = index.get(_key_of(row, self._classes))
            if k is None or (wanted is not None and k not in wanted):
                continue
            out.append((dict(row, occupancy=round(float(shares[k]), 3)) if shares is not None else dict(row), k))
        return out

    def diagram(self, frames: Any = None, *, states: Any = None, frame: "int | None" = None, least: float = SHOWN,
                **options: Any) -> Diagram:
        """The library's diagram of some of the frames, to render as any diagram is.

        It is the diagram of one frame, the one typical of them (:meth:`typical`; ``frame`` names another), with
        the contacts that ``least`` of them make, each with the share that make it as its occupancy. ``frames``:
        all of them, a mask, a list, or the name or number of a state of ``states``. ``options`` go to
        :meth:`Diagram.from_structure <bindview.diagram.Diagram.from_structure>`.
        """
        st = self.states(states) if states is not None else None
        which = self._mask(frames, st)
        if not which.any():
            raise ValueError("no frame to draw")
        share = self.made[which].mean(axis=0)
        drawn = self.typical(which) if frame is None else int(frame)
        rows = [row for row, _ in self._frame_rows(drawn, share, np.flatnonzero(share >= least).tolist())]
        options.setdefault("ensemble", self._some(which, frames, st))
        return self._diagram_of(drawn, rows, **options)

    def _diagram_of(self, frame: int, rows: "Sequence[Mapping[str, object]]", **options: Any) -> Diagram:
        """The library's diagram of one frame with these contacts."""
        st = self.structure(frame)
        if self.chain_ligand:
            return Diagram.from_structure(st, self.ligand, interactions=list(rows), **options)
        return Diagram.from_structure(st, self.ligand, self.smiles, list(rows), **options)

    def render(self, view: str = "movement", theme: "str | Palette" = "light", *, metrics: "Metrics | None" = None,
               **options: Any) -> RenderResult:
        """Draw one of the figures of a trajectory: the library's diagram of one frame with something beside it.

        ``view``: ``"movement"`` (every contact with the share of the frames that make it, and a halo on every
        atom of the ligand as wide as the atom moves in its pocket), ``"rows"`` (a row for each contact: when
        it is made), ``"states"`` (every line as strong as the share of the frames that make its contact, of all
        frames or of the state pointed at), ``"played"`` (the diagram played through the trajectory),
        ``"network"`` (the states as discs and the changes between them as arrows) or ``"surface"`` (where the
        frames lie over two axes, as a free energy; of samples without an order, how they are spread). Each is one SVG file that answers the pointer with a style
        sheet and no script.

        Every view takes ``states`` (a :class:`States`, a file of them, or a label for every frame; where a view
        needs states and none are given: :meth:`poses`), ``least`` (a contact is drawn if this share of the
        frames make it, 0.1), ``frame`` (the frame that is drawn), ``style`` and ``diagram`` (the style of the
        diagram, and keywords for its own ``render``), ``title``, ``caption``, ``legend``, ``background``,
        ``colors``, ``scale``, and ``interactive`` (``False``: no style sheet, for print; of ``states`` a diagram
        for each state then, of ``played`` stills).

        Of its own: ``movement`` takes ``frames`` (some of them, or the name of a state); ``rows`` takes ``bins``
        and ``width`` (the stretches the trajectory is cut into, and how wide the rows are); ``played`` takes
        ``bins``, ``seconds`` and ``stills``; ``states`` and ``played`` take ``columns`` (for print); ``network``
        takes ``lasting`` (how long a state has to last for a change into it to count: ns where the frames have
        a time, else frames); ``surface`` takes ``cells``, ``x`` and ``y`` (two numbers for every frame in place
        of the axes), ``labels`` and ``few``. The defaults: ``bindview.trajectory_views.OPTIONS``.

        The result is a :class:`~bindview.diagram.RenderResult`: ``svg``, ``scene``, what the figure says of
        itself in ``notes``, and its numbers in ``data``.
        """
        from .trajectory_views import render

        return render(self, view, theme, metrics, options)

    def render_svg(self, path: "str | Path | None" = None, view: str = "movement", theme: "str | Palette" = "light",
                   **options: Any) -> RenderResult:
        """:meth:`render`, and the figure written to ``path`` where one is given."""
        result = self.render(view, theme, **options)
        if path is not None and result.svg is not None:
            result.path = Path(path)
            result.path.write_text(result.svg, encoding="utf-8")
        return result
