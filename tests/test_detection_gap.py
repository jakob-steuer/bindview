"""What the plain distance table finds, measured against the tables PLIP wrote for the same models.

The numbers are those ``scripts/compare_detection.py`` prints and ``tests/data/detection-gap.json`` holds.
PLIP is not run and is not needed here: both sides are read from the repository. PLIP is the reference and
not the truth, so this is a calibration and not a verdict. A change to the plain distance table is meant to
move these numbers; the record is then written again, on purpose, with the figures looked at.
"""

from __future__ import annotations

import json
import sys

from conftest import ROOT

sys.path.insert(0, str(ROOT / "scripts"))

import compare_detection  # noqa: E402

from bindview import load_interactions  # noqa: E402
from bindview.distance_table import HBOND  # noqa: E402

RECORDED = json.loads((ROOT / "tests" / "data" / "detection-gap.json").read_text())


def test_the_comparison_is_the_recorded_one():
    """Every count, case by case and kind by kind, as the record holds it."""
    assert compare_detection.compare() == RECORDED


def test_every_case_with_a_table_of_plips_is_compared():
    """No case drops out of the comparison unnoticed."""
    folders = {case.name for case in compare_detection.cases()}
    tables = {table.parent.name for table in ROOT.glob("testdata/*/interactions.tsv")}
    assert folders == tables, "a case with a table of PLIP's is left out of the comparison"
    assert {row["case"] for row in RECORDED["cases"]} == folders


def test_the_hydrogen_bonds_only_plip_has_lie_beyond_the_tables_reach():
    """Not a misjudged angle: every one of them is further apart than the plain table looks."""
    found = []
    for case in compare_detection.cases():
        ligand = json.loads((case / "meta.json").read_text())["ligand"]
        from bindview import read_structure
        from bindview.distance_table import ligand_contacts
        from bindview.interactions import coerce_interactions

        structure = read_structure(case / "model.cif.gz")
        ours = compare_detection.pairs(coerce_interactions(
            ligand_contacts(structure, ligand["residue_name_in_cif"], ligand["smiles"])))
        for row in load_interactions(case / "interactions.tsv"):
            pair = (str(row.type), row.chain or "", int(row.residue_number))
            if pair[0] == "hbond" and pair not in ours:
                found.append(row.distance)
    assert len(found) == RECORDED["apart"]["hbond_beyond_reach"]
    assert all(distance is not None and distance > HBOND for distance in found)
    assert max(found) < 4.2, "PLIP's own cut-off is 4.1 A"


def test_the_script_checks_itself():
    """``--check`` is what a later change to the table runs into."""
    assert compare_detection.main(["--check"]) == 0
