"""Write ``pocket.pdb.gz`` from the NMR bundle 1AO8 (``structure/1ao8.cif.gz``, fetched by
``scripts/fetch_structures.py --download --only ensemble``): the heavy atoms of the residues with an atom within 10 Å
of methotrexate in any of the 21 models, and those of methotrexate. The figures of the bundle drawn from it, with the
tables of this folder, are the same as those drawn from the whole entry.

    python testdata/ensemble/dhfr_mtx/trim.py
"""
import gzip
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "src"))

from bindview import read_models  # noqa: E402

models = read_models(HERE / "structure" / "1ao8.cif.gz")
keep = set()
for st in models:
    lig = np.array([a.xyz for a in st.atoms if a.resname == "MTX"])
    for a in st.atoms:
        if a.resname != "MTX" and np.linalg.norm(lig - np.array(a.xyz), axis=1).min() <= 10.0:
            keep.add(a.residue)
lines = ["REMARK  the NMR bundle 1AO8 of the RCSB PDB, dihydrofolate reductase with methotrexate (manifest.json)",
         "REMARK  cut to the heavy atoms of the residues within 10 A of the ligand in any model, by trim.py"]
for k, st in enumerate(models, 1):
    lines.append(f"MODEL     {k:>4}")
    n = 0
    for a in st.atoms:
        if a.resname != "MTX" and a.residue not in keep or a.element.upper() in ("H", "D"):
            continue
        n += 1
        rec = "HETATM" if a.resname == "MTX" else "ATOM"
        name = a.name if len(a.name) == 4 else f" {a.name:<3}"
        x, y, z = a.xyz
        lines.append(f"{rec:<6}{n:>5} {name:<4} {a.resname:>3} {a.chain}{a.resnum:>4}    {x:8.3f}{y:8.3f}{z:8.3f}"
                     f"  1.00  0.00          {a.element.upper():>2}")
    lines.append("ENDMDL")
lines.append("END")
with open(HERE / "pocket.pdb.gz", "wb") as fh:
    fh.write(gzip.compress(("\n".join(lines) + "\n").encode(), mtime=0))
print(len(models), "models,", len(keep), "residues")
