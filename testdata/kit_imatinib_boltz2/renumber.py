"""Write ``model.cif.gz``: the first sample of the prediction (``boltz/input_model_0.cif.gz``, the one Boltz-2 ranks
highest) with its residues numbered as in the crystal structure 1T46 (``../kit_imatinib/model.cif.gz``).

Boltz numbers the residues of a chain from 1. 1T46 numbers them as in c-Kit, 565 to 935, and its construct lacks
part of the kinase insert, so no one offset turns the one into the other: residue i of the sequence takes the
number that 1T46 gives residue i of the same sequence (``_pdbx_poly_seq_scheme.pdb_seq_num``). Only the author
numbers change (``_atom_site.auth_seq_id`` and the ``pdb_seq_num`` and ``auth_seq_num`` of the scheme); the
coordinates, the pLDDT and every other line are Boltz's, byte for byte.

    python testdata/kit_imatinib_boltz2/renumber.py
"""
import gzip
from pathlib import Path

HERE = Path(__file__).resolve().parent


def loop(lines: "list[str]", category: str) -> "tuple[list[str], range]":
    """The names of a loop's columns, and the lines of its rows."""
    start = next(i for i, line in enumerate(lines) if line.startswith(f"_{category}."))
    names = []
    i = start
    while lines[i].startswith(f"_{category}."):
        names.append(lines[i].strip().split(".", 1)[1])
        i += 1
    end = i
    while end < len(lines) and lines[end].strip() not in ("#", "") and not lines[end].startswith(("loop_", "_")):
        end += 1
    return names, range(i, end)


crystal = gzip.decompress((HERE.parent / "kit_imatinib" / "model.cif.gz").read_bytes()).decode().splitlines()
names, rows = loop(crystal, "pdbx_poly_seq_scheme")
number = {}
for i in rows:
    row = dict(zip(names, crystal[i].split()))
    if row["asym_id"] == "A":
        number[int(row["seq_id"])] = (row["mon_id"], row["pdb_seq_num"])

text = gzip.decompress((HERE / "boltz" / "input_model_0.cif.gz").read_bytes()).decode()
lines = text.split("\n")
changed = 0
for category, seq, renamed, asym in (("atom_site", "label_seq_id", ("auth_seq_id",), "label_asym_id"),
                                     ("pdbx_poly_seq_scheme", "seq_id", ("pdb_seq_num", "auth_seq_num"), "asym_id")):
    names, rows = loop(lines, category)
    for i in rows:
        cells = lines[i].split()
        assert " ".join(cells) == lines[i], f"line {i + 1} is not single spaced"
        row = dict(zip(names, cells))
        if row[asym] != "A":
            continue
        resname, renumbered = number[int(row[seq])]
        assert resname == row["label_comp_id" if category == "atom_site" else "mon_id"], f"line {i + 1}: not 1T46"
        for name in renamed:
            cells[names.index(name)] = renumbered
        lines[i] = " ".join(cells)
        changed += 1
assert len(number) == 313 and changed == 313 + sum(1 for line in lines if line.startswith("ATOM "))

with open(HERE / "model.cif.gz", "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0,
                                                              compresslevel=9) as packed:
    packed.write("\n".join(lines).encode())
print(f"wrote model.cif.gz: {changed} lines renumbered")
