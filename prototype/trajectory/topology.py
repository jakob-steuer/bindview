"""A topology that bindview does not read, written as one it does. A SKETCH.

    python topology.py system.gro out.pdb [atoms]

bindview reads PDB and mmCIF. A GROMACS .gro file names residues and atoms and has no chains: a chain ends here
at a residue with the two oxygens of a C-terminus, and the atoms get the names the PDB gives them where the
force field's differ (CHARMM: ``HN``, ``OT1``/``OT2``, the ``CD`` of isoleucine). ``atoms``: only the first so
many, for a trajectory that holds the solute alone.
"""
from __future__ import annotations

import sys

ENDS = ({"OT1", "OT2"}, {"OC1", "OC2"}, {"O", "OXT"})
RENAME = {"OT1": "O", "OT2": "OXT", "OC1": "O", "OC2": "OXT", "HN": "H"}
RESIDUE = {"HSD": "HIS", "HSE": "HIS", "HSP": "HIS", "HID": "HIS", "HIE": "HIS", "HIP": "HIS", "CYX": "CYS", "CYM": "CYS",
           "ASH": "ASP", "GLH": "GLU", "LYN": "LYS"}
CHAINS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def read_gro(path: str, atoms: "int | None" = None) -> list:
    """(residue number, residue name, atom name, x, y, z in angstrom) of each atom."""
    lines = open(path).read().splitlines()
    n = int(lines[1]) if atoms is None else min(int(lines[1]), atoms)
    return [(int(l[0:5]), l[5:10].strip(), l[10:15].strip(), 10 * float(l[20:28]), 10 * float(l[28:36]), 10 * float(l[36:44]))
            for l in lines[2:2 + n]]


def gro_to_pdb(gro: str, out: str, atoms: "int | None" = None) -> list:
    """Writes the PDB file and returns, chain by chain, (chain, first residue, last residue, residues)."""
    rows = read_gro(gro, atoms)
    residues: list = []
    for r in rows:
        if not residues or residues[-1][0] != (r[0], r[1]):
            residues.append(((r[0], r[1]), []))
        residues[-1][1].append(r)
    chain, lines, serial, spans = 0, [], 0, []
    first = residues[0][0][0]
    count = 0
    for i, ((number, name), members) in enumerate(residues):
        names = {m[2] for m in members}
        count += 1
        for _, _, atom, x, y, z in members:
            serial += 1
            atom = "CD1" if (name == "ILE" and atom == "CD") else RENAME.get(atom, atom)
            element = atom.lstrip("0123456789")[:1]
            shown = atom if len(atom) == 4 else f" {atom}"
            lines.append(f"ATOM  {serial % 100000:5d} {shown:<4s} {RESIDUE.get(name, name):>3s} {CHAINS[chain % 26]}{number % 10000:4d}    "
                         f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {element:>2s}")
        if any(end <= names for end in ENDS[:2]) or ("OXT" in names) or i == len(residues) - 1:
            spans.append((CHAINS[chain % 26], first, number, count))
            lines.append("TER")
            chain += 1
            count = 0
            if i + 1 < len(residues):
                first = residues[i + 1][0][0]
    open(out, "w").write("\n".join(lines + ["END", ""]))
    return spans


if __name__ == "__main__":
    print(gro_to_pdb(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None))
