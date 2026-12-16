"""What the plain distance table finds, measured against the tables PLIP wrote for the same models.

The numbers are those ``scripts/compare_detection.py`` prints and ``tests/data/detection-gap.json`` holds.
PLIP is not run and is not needed here: both sides are read from the repository. PLIP is the reference and
not the truth, so this is a calibration and not a verdict. A change to the plain distance table is meant to
move these numbers; the record is then written again, on purpose, with the figures looked at.
"""

from __future__ import annotations

import json
import sys

import numpy as np

from conftest import ROOT

sys.path.insert(0, str(ROOT / "scripts"))

import compare_detection  # noqa: E402

from bindview import load_interactions, read_structure  # noqa: E402
from bindview.distance_table import GEOMETRY_HBOND, HBOND, _open_to, ligand_contacts  # noqa: E402
from bindview.interactions import coerce_interactions  # noqa: E402

RECORDED = json.loads((ROOT / "tests" / "data" / "detection-gap.json").read_text())
_read: dict = {}


def _structure(case):
    """The model of a case, read once for the file."""
    if case.name not in _read:
        _read[case.name] = read_structure(case / "model.cif.gz")
    return _read[case.name]


def _rows(structure, ligand, geometry: bool = False):
    return ligand_contacts(structure, ligand["residue_name_in_cif"], ligand["smiles"], geometry=geometry)


def _three(case, ligand):
    """The plain table, the table with angles, and PLIP's, as pairs of a kind and a residue."""
    structure = _structure(case)
    return (compare_detection.pairs(coerce_interactions(_rows(structure, ligand))),
            compare_detection.pairs(coerce_interactions(_rows(structure, ligand, geometry=True))),
            compare_detection.pairs(load_interactions(case / "interactions.tsv")))


def test_the_comparison_is_the_recorded_one():
    """Every count of both tables, case by case and kind by kind, as the record holds it."""
    assert compare_detection.both() == RECORDED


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


def test_geometry_finds_every_hydrogen_bond_plip_has():
    """The angles with the wider reach: all 8 that the distance alone misses, and none of PLIP's left over."""
    geometry = RECORDED["geometry"]
    assert geometry["kinds"]["hbond"]["plip_only"] == 0
    assert geometry["kinds"]["hbond"]["both"] == 40
    assert RECORDED["kinds"]["hbond"]["both"] == 32, "the plain table as it was"
    assert geometry["apart"]["hbond_cutoff"] == GEOMETRY_HBOND


def test_geometry_loses_nothing_the_two_tables_agreed_on():
    """Nothing that PLIP and the plain table both had may fall out when the angles are asked for."""
    for case in compare_detection.cases():
        ligand = json.loads((case / "meta.json").read_text())["ligand"]
        plain, geometry, plip = _three(case, ligand)
        assert {k for k in plip & plain if k[0] == "hbond"} <= geometry


MOVED = ("hbond", "hydrophobic")


def test_geometry_moves_no_other_kind_of_contact():
    """It is a rule for hydrogen bonds and for which carbons are hydrophobic: every other row stays as it
    was, in the same order."""
    for case in compare_detection.cases():
        ligand = json.loads((case / "meta.json").read_text())["ligand"]
        structure = _structure(case)
        plain = [r for r in _rows(structure, ligand) if r["interaction_type"] not in MOVED]
        geometry = [r for r in _rows(structure, ligand, geometry=True) if r["interaction_type"] not in MOVED]
        assert plain == geometry, case.name


def test_geometry_counts_a_carbon_only_among_carbons():
    """PLIP's rule for a hydrophobic carbon: a methionine's sulfur and a cysteine's take their neighbours out."""
    case = ROOT / "testdata" / "gr_mometasone"
    ligand = json.loads((case / "meta.json").read_text())["ligand"]
    structure = _structure(case)

    def carbons(geometry: bool) -> set:
        return {(r["residue_name"], int(r["residue_number"]), r["protein_atom"])
                for r in _rows(structure, ligand, geometry=geometry) if r["interaction_type"] == "hydrophobic"}

    assert carbons(False) - carbons(True) == {("CYS", 736, "CB"), ("MET", 560, "CG"),
                                              ("MET", 601, "CE"), ("MET", 646, "CE")}
    assert not carbons(True) - carbons(False), "the rule only ever takes a carbon away"


def test_the_stricter_carbon_loses_nothing_the_two_tables_agreed_on():
    """29 of the table's own hydrophobic contacts go and 6 are left, with all 62 of the agreed ones kept."""
    assert RECORDED["geometry"]["kinds"]["hydrophobic"]["both"] == 62
    assert RECORDED["kinds"]["hydrophobic"]["both"] == 62
    assert RECORDED["kinds"]["hydrophobic"]["table_only"] == 29
    assert RECORDED["geometry"]["kinds"]["hydrophobic"]["table_only"] == 6


def test_the_default_is_the_table_as_it_was():
    """Nothing is asked for and nothing changes: the recorded plain numbers are the ones without the keyword."""
    assert compare_detection.compare() == {k: v for k, v in RECORDED.items() if k != "geometry"}


def test_a_hydrogen_bond_folded_onto_a_bond_is_refused():
    """The rule itself: an acceptor that lies along a bond of the donor cannot take a hydrogen from it."""
    donor, acceptor = np.array([0.0, 0.0, 0.0]), np.array([2.9, 0.0, 0.0])
    straight_on = np.array([[-1.4, 0.0, 0.0]])                      # the donor's bond points away: 180 degrees
    folded = np.array([[1.4, 0.2, 0.0]])                            # it points at the acceptor: about 8 degrees
    assert _open_to(donor, acceptor, straight_on, np.zeros((0, 3)))
    assert not _open_to(donor, acceptor, folded, np.zeros((0, 3)))
    assert not _open_to(donor, acceptor, np.zeros((0, 3)), folded), "the same at the acceptor"


def test_geometry_asks_nothing_of_the_smiles():
    """The bonds it measures are the heavy atoms' distances, so a ligand without bond orders is judged too."""
    case = ROOT / "testdata" / "kit_imatinib"
    structure = _structure(case)
    rows = ligand_contacts(structure, "STI", geometry=True)
    assert any(r["interaction_type"] == "hbond" for r in rows)
