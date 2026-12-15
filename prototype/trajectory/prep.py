"""A trajectory or an ensemble as tables: which frame makes which contact, and at what distance. A SKETCH.

    python prep.py out.npz topology trajectory LIGAND SMILES [stride]

Everything runs with bindview and NumPy: the frames come from the NumPy readers of ``own_readers`` (or a .npy
file), the topology from ``read_structure``, the contacts of every frame from the plain distance table
(``bindview.distance_table.ligand_contacts``).

A contact across frames is the library's own rule for an ensemble: its kind, its residue and the ligand's
atoms up to the symmetry of the ligand; a hydrophobic contact is its residue alone.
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
from bindview.distance_table import ligand_contacts  # noqa: E402
from bindview.ensemble import symmetry_classes  # noqa: E402
from bindview.structure import Structure  # noqa: E402

CENTRES = ("pi_cation", "pi_stacking")            # measured between the middles of two groups


def with_coords(top: Structure, xyz: np.ndarray) -> Structure:
    """The topology with the coordinates of one frame."""
    atoms = [replace(a, x=r[0], y=r[1], z=r[2]) for a, r in zip(top.atoms, np.asarray(xyz, dtype=float).tolist())]
    return Structure(atoms=atoms, source=top.source, chem_comp_smiles=top.chem_comp_smiles, links=top.links)


def key_of(row: dict, classes: dict) -> tuple:
    """What a row of a contact table is across frames (the library's rule for an ensemble)."""
    kind = str(row["interaction_type"])
    names = [str(row["ligand_atom"])] if row["ligand_atom"] else str(row["ligand_atoms"]).split(",")
    where = (str(row["chain"]), int(str(row["residue_number"])), str(row["insertion_code"]))
    return (kind, *where) if kind == "hydrophobic" else (kind, *where, tuple(sorted({classes[n] for n in names})))


def frames_of(path: str) -> tuple[np.ndarray, list[float]]:
    if path.endswith(".npy"):
        a = np.load(path)
        return a, [float(i) for i in range(len(a))]
    r = own_readers.open_trajectory(path)
    return np.array(list(r.frames())), [float(t) for t in getattr(r, "times", range(r.n_frames))]


def prepare(out: str, topology: str, trajectory: str, ligand: str, smiles: str, stride: int = 1) -> None:
    t0 = time.perf_counter()
    top = read_structure(topology)
    xyz, times = frames_of(trajectory)
    xyz, times = xyz[::stride], times[::stride]
    t_read = time.perf_counter() - t0
    lig = Diagram.from_structure(top, ligand, smiles=smiles, interactions=[]).ligand
    classes = symmetry_classes(lig)
    index = {(a.chain, a.resnum, a.icode, a.name): a.index for a in top.atoms}
    lig_key = top.select_ligand(ligand)
    lig_index = {a.name: a.index for a in top.residue_atoms(lig_key)}
    element = {a.index: a.element for a in top.atoms}

    keys: dict[tuple, int] = {}
    info: list[dict] = []
    made_rows: list[tuple[int, int, float]] = []
    tables = []
    t1 = time.perf_counter()
    for f, x in enumerate(xyz):
        rows = ligand_contacts(with_coords(top, x), ligand, smiles)
        tables.append(rows)
        for r in rows:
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
            if names not in info[k]["ligand_sets"]:
                info[k]["ligand_sets"].append(names)
            if partner not in info[k]["partner_sets"]:
                info[k]["partner_sets"].append(partner)
            made_rows.append((f, k, float(str(r["distance"]))))
    t_detect = time.perf_counter() - t1
    n, m = len(xyz), len(info)
    made = np.zeros((n, m), dtype=bool)
    at = np.full((n, m), np.nan, dtype=np.float32)
    for f, k, d in made_rows:
        made[f, k] = True
        if not at[f, k] <= d:
            at[f, k] = d

    # The distance of every contact in every frame, made or not: between the groups it was ever seen between.
    every = np.full((n, m), np.inf, dtype=np.float32)
    for k, c in enumerate(info):
        where = (c["chain"], c["number"], c["icode"])
        for ls in c["ligand_sets"]:
            li = [lig_index[a] for a in ls]
            for ps in c["partner_sets"]:
                pi = [index[(*where, a)] for a in ps if (*where, a) in index]
                if not pi:
                    continue
                if c["kind"] in CENTRES:
                    d = np.linalg.norm(xyz[:, li].mean(axis=1) - xyz[:, pi].mean(axis=1), axis=1)
                else:
                    if c["kind"] == "saltbridge":
                        li2 = [i for i in li if element[i] in ("N", "O")] or li
                        pi2 = [i for i in pi if element[i] in ("N", "O")] or pi
                    else:
                        li2, pi2 = li, pi
                    d = np.linalg.norm(xyz[:, li2][:, :, None, :] - xyz[:, pi2][:, None, :, :], axis=3).min(axis=(1, 2))
                every[:, k] = np.minimum(every[:, k], d)
    heavy = [a.index for a in top.residue_atoms(lig_key) if a.element not in ("H", "D")]
    np.savez_compressed(out, made=made, at=at, every=every, times=np.array(times), xyz_ligand=xyz[:, heavy],
                        ligand_names=np.array([top.atoms[i].name for i in heavy]))
    json.dump({"topology": Path(topology).name, "trajectory": Path(trajectory).name, "ligand": ligand, "smiles": smiles,
               "stride": stride, "frames": n, "contacts": info, "seconds": {"read": round(t_read, 2), "detect": round(t_detect, 2)}},
              open(str(out).replace(".npz", ".json"), "w"), indent=1)
    occ = made.mean(axis=0)
    print(f"{Path(trajectory).name}: {n} frames, {m} different contacts, {int((occ >= 0.1).sum())} at 10 % or more; "
          f"read {t_read:.1f} s, contacts {t_detect:.1f} s ({t_detect / n * 1e3:.1f} ms a frame)")
    # check: where a contact is made, the distance found here is the detector's
    both = made & np.isfinite(every)
    print("   largest difference between the two distances where a contact is made:",
          round(float(np.nanmax(np.abs(every[both] - at[both]))), 3) if both.any() else None)


if __name__ == "__main__":
    out, topology, trajectory, ligand, smiles = sys.argv[1:6]
    prepare(out, topology, trajectory, ligand, smiles, int(sys.argv[6]) if len(sys.argv) > 6 else 1)
