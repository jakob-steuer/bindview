"""A trajectory or an ensemble as tables: which frame makes which contact, and at what distance. A SKETCH.

    python prep.py out.npz topology trajectory LIGAND SMILES [stride]

The ligand is one residue, or a chain of residues (a peptide): ``prepare(..., partners=["A"])`` names the chains
it lies on, and its contacts are then those of ``contact_table``.

Everything runs with bindview and NumPy: the frames come from the NumPy readers of ``own_readers`` (or a .npy
file), the topology from ``read_structure``, the contacts of every frame from the plain distance table
(``bindview.distance_table.ligand_contacts``).

A contact across frames is the library's own rule for an ensemble: its kind, its residue and the ligand's
atoms up to the symmetry of the ligand; a hydrophobic contact is its residue alone. Of a chain, the residue of
the ligand stands for its atoms: a contact is its kind and its two residues.
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import own_readers  # noqa: E402

from bindview import Diagram, read_structure  # noqa: E402
from bindview.distance_table import contact_table, ligand_contacts  # noqa: E402
from bindview.ensemble import symmetry_classes  # noqa: E402
from bindview.structure import Structure  # noqa: E402

CENTRES = ("pi_cation", "pi_stacking")            # measured between the middles of two groups


def with_coords(top: Structure, xyz: np.ndarray) -> Structure:
    """The topology with the coordinates of one frame."""
    atoms = [replace(a, x=r[0], y=r[1], z=r[2]) for a, r in zip(top.atoms, np.asarray(xyz, dtype=float).tolist())]
    return Structure(atoms=atoms, source=top.source, chem_comp_smiles=top.chem_comp_smiles, links=top.links)


def key_of(row: dict, classes: "dict | None") -> tuple:
    """What a row of a contact table is across frames (the library's rule for an ensemble); ``classes`` is None
    for a ligand that is a chain, whose residues then stand for their atoms."""
    kind = str(row["interaction_type"])
    names = [str(row["ligand_atom"])] if row["ligand_atom"] else str(row["ligand_atoms"]).split(",")
    where = (str(row["chain"]), int(str(row["residue_number"])), str(row["insertion_code"]))
    if classes is None:
        return (kind, *where, tuple(sorted({n.split("/")[0] for n in names})))
    return (kind, *where) if kind == "hydrophobic" else (kind, *where, tuple(sorted({classes[n] for n in names})))


def ligand_atoms(top: Structure, ligand: str, partners: "list | None") -> list:
    """The atoms of the ligand with the names the contact tables give them: of a residue its atoms' own, of a
    chain ``number/atom``."""
    if partners:
        return [(f"{a.resnum}{a.icode}/{a.name}", a) for a in top.atoms if a.chain == ligand]
    return [(a.name, a) for a in top.residue_atoms(top.select_ligand(ligand))]


def classes_of(top: Structure, ligand: str, smiles: str, partners: "list | None") -> "dict | None":
    if partners:
        return None
    return symmetry_classes(Diagram.from_structure(top, ligand, smiles=smiles, interactions=[]).ligand)


def rows_of(st: Structure, ligand: str, smiles: str, partners: "list | None") -> list:
    """The contacts of one frame, as the library finds them."""
    return contact_table(st, ligand, partners=partners) if partners else ligand_contacts(st, ligand, smiles)


def diagram_of(st: Structure, ligand: str, smiles: str, partners: "list | None", rows: list, **more):
    """The library's diagram of one frame with these contacts."""
    if partners:
        return Diagram.from_structure(st, ligand, interactions=rows, **more)
    return Diagram.from_structure(st, ligand, smiles, rows, **more)


class _Array:
    """Frames kept as an array (.npy), read like a trajectory."""

    def __init__(self, path: str) -> None:
        self.data = np.load(path, mmap_mode="r")
        self.n_frames = len(self.data)

    def frame(self, i: int) -> np.ndarray:
        return np.asarray(self.data[i], dtype=np.float32)


class Whole:
    """Puts back together what a periodic box has cut. A trajectory may hold every atom in the box's own cell,
    so that a chain that reaches over an edge is in two pieces, and a ligand may lie beside an image of its
    protein. Here every chain is followed along its backbone (CA, or P of a nucleic acid), every atom is put
    beside the backbone atom of its residue, and every other chain or residue is put in the image that lies
    nearest the largest chain. Each step moves an atom by whole box vectors only."""

    TRACE = ("CA", "P")

    def __init__(self, top: Structure) -> None:
        residues: dict = {}
        for a in top.atoms:
            residues.setdefault(a.residue, []).append(a)
        polymer = set()                                       # the residues that are part of a chain's polymer
        for c in sorted({a.chain for a in top.atoms}):
            mine = top.polymer_residues(c)
            polymer.update(mine if len(mine) > 1 else [])
        ref_of = np.zeros(len(top.atoms), dtype=int)
        molecules: dict = {}
        for key, atoms in residues.items():
            ref = next((a.index for a in atoms if a.name in self.TRACE), atoms[0].index)
            for a in atoms:
                ref_of[a.index] = ref
            name = key.chain if key in polymer else key       # a ligand filed under its protein's chain is its own molecule
            refs, members = molecules.setdefault(name, ([], []))
            refs.append(ref)
            members.extend(a.index for a in atoms)
        self.ref_of = ref_of
        self.molecules = sorted(((np.array(r), np.array(m)) for r, m in molecules.values()), key=lambda rm: -len(rm[1]))
        self.shifts = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], dtype=float)

    def __call__(self, x: np.ndarray, box: np.ndarray) -> np.ndarray:
        x = np.array(x, dtype=float)
        inverse = np.linalg.inv(box)

        def nearest(d: np.ndarray) -> np.ndarray:             # a difference, less whole box vectors
            return d - np.round(d @ inverse) @ box

        for refs, _ in self.molecules:
            if len(refs) > 1:
                x[refs[1:]] = x[refs[0]] + np.cumsum(nearest(np.diff(x[refs], axis=0)), axis=0)
        x = x[self.ref_of] + nearest(x - x[self.ref_of])
        anchor = x[self.molecules[0][0]]
        for refs, members in self.molecules[1:]:
            mine = x[refs] if len(refs) > 1 else x[members]
            moved = mine[None, :, :] + (self.shifts @ box)[:, None, :]
            gap = np.linalg.norm(moved[:, :, None, :] - anchor[None, None, :, :], axis=3).min(axis=(1, 2))
            x[members] += self.shifts[int(np.argmin(gap))] @ box
        return x.astype(np.float32)


def fitted(top: Structure, frames: "Frames", samples: int = 12) -> float:
    """How far the largest molecule's backbone is from where the first frame has it, with no fit: the median over
    a dozen frames, in angstrom. A molecule in water turns and wanders by tens of angstrom within nanoseconds, so
    a few angstrom mean that the frames were fitted on it when the trajectory was written. Then a box vector no
    longer leads from an atom to its image, and :class:`Whole` must not be used."""
    trace = Whole(top).molecules[0][0]
    first = frames.frame(0)[trace]
    picked = sorted({int(i) for i in np.linspace(0, frames.n_frames - 1, samples + 1)[1:]})
    return float(np.median([np.sqrt(((frames.frame(i)[trace] - first) ** 2).sum(axis=1).mean()) for i in picked]))


class Frames:
    """One trajectory, or several of one topology read as one: frame ``i`` of the whole is a frame of one of them.

    ``run`` says for every frame which of them it is of, ``times`` when it is (ps, as the file has it; the number
    of the frame where the file has no time, or ``step_ns`` times it where that is given). ``whole``: a
    :class:`Whole` of the topology, for a trajectory that a periodic box has cut.
    """

    def __init__(self, trajectory: "str | Path | list | tuple", stride: int = 1, step_ns: "float | None" = None,
                 whole: "Whole | None" = None) -> None:
        self.whole = whole
        self.paths = [str(trajectory)] if isinstance(trajectory, (str, Path)) else [str(t) for t in trajectory]
        self.parts = [_Array(t) if t.endswith(".npy") else own_readers.open_trajectory(t) for t in self.paths]
        self.where: list[tuple[int, int]] = []
        times: list[float] = []
        for r, part in enumerate(self.parts):
            own = getattr(part, "times", None)
            for i in range(0, part.n_frames, stride):
                self.where.append((r, i))
                times.append(i * step_ns * 1000.0 if step_ns is not None else float(own[i]) if own is not None else float(i))
        self.n_frames = len(self.where)
        self.run = np.array([r for r, _ in self.where])
        self.times = np.array(times)

    def frame(self, i: int) -> np.ndarray:
        r, j = self.where[i]
        x = self.parts[r].frame(j)
        return x if self.whole is None else self.whole(x, self.parts[r].box(j))

    def frames(self):
        for i in range(self.n_frames):
            yield self.frame(i)


def cut_out(top: Structure, x: np.ndarray, ligand: np.ndarray, near: float, residue_of: np.ndarray, atoms_of: list,
            beside: list) -> Structure:
    """One frame with only what lies about the ligand: every residue with an atom within ``near`` angstrom of an
    atom of the ligand, and the residues before and after each in its chain (a backbone atom is read with its
    neighbours). The detector then has a pocket to look through and not a whole system."""
    x = np.asarray(x, dtype=float)
    lig = x[ligand]
    lo, hi = lig.min(axis=0) - near, lig.max(axis=0) + near
    box = np.flatnonzero(((x >= lo) & (x <= hi)).all(axis=1))
    close = box[(np.linalg.norm(x[box][:, None, :] - lig[None, :, :], axis=2) < near).any(axis=1)]
    keep = set(np.unique(residue_of[close]).tolist()) | set(np.unique(residue_of[ligand]).tolist())
    for r in list(keep):
        keep.update(beside[r])
    index = sorted(i for r in keep for i in atoms_of[r])
    rows = x[index].tolist()
    atoms = [replace(top.atoms[i], index=j, x=r[0], y=r[1], z=r[2]) for j, (i, r) in enumerate(zip(index, rows))]
    have = {top.atoms[i].residue for i in index}
    return Structure(atoms=atoms, source=top.source, chem_comp_smiles=top.chem_comp_smiles,
                     links=tuple(k for k in top.links if k.a in have and k.b in have))


def prepare(out: str, topology: str, trajectory: "str | list", ligand: str, smiles: str, stride: int = 1,
            partners: "list | None" = None, near: "float | None" = None, step_ns: "float | None" = None,
            whole: bool = False) -> None:
    """The tables of one trajectory, or of several of one system read as one. ``near``: look for contacts only among
    the residues within so many angstrom of the ligand in each frame (for a large system; 12 is wide enough for
    every rule of the detector); left out, the whole system is looked through in every frame. ``whole``: put every
    frame back together first (:class:`Whole`), for a trajectory that a periodic box has cut; refused for a
    trajectory whose frames are fitted on its molecule (:func:`fitted`), where it would do harm."""
    t0 = time.perf_counter()
    top = read_structure(topology)
    frames = Frames(trajectory, stride, step_ns, Whole(top) if whole else None)
    n = frames.n_frames
    if whole and n > 1 and fitted(top, Frames(trajectory, stride, step_ns)) < 3.0:
        raise ValueError("the frames of this trajectory are fitted on its largest molecule: a box vector no longer "
                         "leads to an image, so it cannot be put back together; read it as it is (whole=False)")
    classes = classes_of(top, ligand, smiles, partners)
    index = {(a.chain, a.resnum, a.icode, a.name): a.index for a in top.atoms}
    mine = ligand_atoms(top, ligand, partners)
    lig_index = {name: a.index for name, a in mine}
    resname = {f"{a.resnum}{a.icode}": a.resname for _, a in mine}
    element = {a.index: a.element for a in top.atoms}
    if near is not None:
        residues: dict = {}
        for a in top.atoms:
            residues.setdefault(a.residue, []).append(a.index)
        order = list(residues)
        number = {key: r for r, key in enumerate(order)}
        residue_of = np.array([number[a.residue] for a in top.atoms])
        atoms_of = [residues[key] for key in order]
        beside = [[r + d for d in (-1, 1) if 0 <= r + d < len(order) and order[r + d].chain == key.chain]
                  for r, key in enumerate(order)]                     # the residues written before and after it
        lig_all = np.array([a.index for _, a in mine])
    small = n * len(top.atoms) * 12 <= 1.5e9                  # the frames fit in memory: read them once
    kept = np.empty((n, len(top.atoms), 3), dtype=np.float32) if small else None

    keys: dict[tuple, int] = {}
    info: list[dict] = []
    made_rows: list[tuple[int, int, float]] = []
    t_read = t_detect = 0.0
    t1 = time.perf_counter()
    for f, x in enumerate(frames.frames()):
        t_read += time.perf_counter() - t1
        t1 = time.perf_counter()
        if kept is not None:
            kept[f] = x
        st = with_coords(top, x) if near is None else cut_out(top, x, lig_all, near, residue_of, atoms_of, beside)
        for r in rows_of(st, ligand, smiles, partners):
            kind = str(r["interaction_type"])
            names = [str(r["ligand_atom"])] if r["ligand_atom"] else str(r["ligand_atoms"]).split(",")
            partner = [str(r["protein_atom"])] if r["protein_atom"] else str(r["protein_atoms"]).split(",")
            where = (str(r["chain"]), int(str(r["residue_number"])), str(r["insertion_code"]))
            key = key_of(r, classes)
            k = keys.get(key)
            if k is None:
                k = keys[key] = len(info)
                info.append({"key": repr(key), "kind": kind, "chain": where[0], "number": where[1], "icode": where[2],
                             "resname": str(r["residue_name"]), "ligand_sets": [], "partner_sets": []})
                if partners:                                  # the residues of the chain that make it
                    info[k]["mine"] = [[n_, resname[n_]] for n_ in key[-1]]
            if names not in info[k]["ligand_sets"]:
                info[k]["ligand_sets"].append(names)
            if partner not in info[k]["partner_sets"]:
                info[k]["partner_sets"].append(partner)
            made_rows.append((f, k, float(str(r["distance"]))))
        t_detect += time.perf_counter() - t1
        t1 = time.perf_counter()
    m = len(info)
    made = np.zeros((n, m), dtype=bool)
    at = np.full((n, m), np.nan, dtype=np.float32)
    for f, k, d in made_rows:
        made[f, k] = True
        if not at[f, k] <= d:
            at[f, k] = d

    # The distance of every contact in every frame, made or not: between the groups it was ever seen between.
    heavy = [(name, a.index) for name, a in mine if a.element not in ("H", "D")]
    need = sorted({i for _, i in heavy} | {lig_index[a] for c in info for ls in c["ligand_sets"] for a in ls}
                  | {index[(c["chain"], c["number"], c["icode"], a)] for c in info for ps in c["partner_sets"] for a in ps
                     if (c["chain"], c["number"], c["icode"], a) in index})
    at_ = {i: j for j, i in enumerate(need)}
    if kept is not None:
        xyz = kept[:, need]
    else:                                                     # a second reading, keeping the atoms that are needed
        xyz = np.empty((n, len(need), 3), dtype=np.float32)
        for f, x in enumerate(frames.frames()):
            xyz[f] = x[need]
    every = np.full((n, m), np.inf, dtype=np.float32)
    for k, c in enumerate(info):
        where = (c["chain"], c["number"], c["icode"])
        for ls in c["ligand_sets"]:
            li = [at_[lig_index[a]] for a in ls]
            for ps in c["partner_sets"]:
                pi = [at_[index[(*where, a)]] for a in ps if (*where, a) in index]
                if not pi:
                    continue
                if c["kind"] in CENTRES:
                    d = np.linalg.norm(xyz[:, li].mean(axis=1) - xyz[:, pi].mean(axis=1), axis=1)
                else:
                    if c["kind"] == "saltbridge":
                        li2 = [i for i in li if element[need[i]] in ("N", "O")] or li
                        pi2 = [i for i in pi if element[need[i]] in ("N", "O")] or pi
                    else:
                        li2, pi2 = li, pi
                    d = np.linalg.norm(xyz[:, li2][:, :, None, :] - xyz[:, pi2][:, None, :, :], axis=3).min(axis=(1, 2))
                every[:, k] = np.minimum(every[:, k], d)
    more = {"run": frames.run} if len(frames.paths) > 1 else {}
    np.savez_compressed(out, made=made, at=at, every=every, times=frames.times, xyz_ligand=xyz[:, [at_[i] for _, i in heavy]],
                        ligand_names=np.array([name for name, _ in heavy]), **more)
    names = [Path(t).name for t in frames.paths]
    json.dump({"topology": Path(topology).name, "trajectory": names[0] if len(names) == 1 else names, "ligand": ligand,
               "smiles": smiles, "partners": partners, "near": near, "whole": whole, "step_ns": step_ns,
               "stride": stride, "frames": n, "contacts": info, "seconds": {"read": round(t_read, 2), "detect": round(t_detect, 2)}},
              open(str(out).replace(".npz", ".json"), "w"), indent=1)
    occ = made.mean(axis=0)
    what = names[0] if len(names) == 1 else f"{len(names)} trajectories"
    print(f"{what}: {n} frames, {m} different contacts, {int((occ >= 0.1).sum())} at 10 % or more; "
          f"read {t_read:.1f} s, contacts {t_detect:.1f} s ({t_detect / n * 1e3:.1f} ms a frame); "
          f"all {time.perf_counter() - t0:.1f} s")
    # check: where a contact is made, the distance found here is the detector's
    both = made & np.isfinite(every)
    print("   largest difference between the two distances where a contact is made:",
          round(float(np.nanmax(np.abs(every[both] - at[both]))), 3) if both.any() else None)


if __name__ == "__main__":
    out, topology, trajectory, ligand, smiles = sys.argv[1:6]
    prepare(out, topology, trajectory, ligand, smiles, int(sys.argv[6]) if len(sys.argv) > 6 else 1)
