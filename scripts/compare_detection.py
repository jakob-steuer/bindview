#!/usr/bin/env python
"""The plain distance table against PLIP's, on every case of the repository that has both.

    python scripts/compare_detection.py                 # the comparison, in words
    python scripts/compare_detection.py --json          # the numbers alone
    python scripts/compare_detection.py --record        # write tests/data/detection-gap.json
    python scripts/compare_detection.py --check         # exit 1 where the numbers have moved

PLIP is not run here (it is GPL-2.0 and optional): the comparison reads the ``interactions.tsv`` that
``scripts/case_tables.py`` wrote beside each model, which is the table a caller of bindview brings. The
other side is :func:`bindview.distance_table.ligand_contacts`, which needs nothing beyond bindview.

A contact counts as the triple (kind, chain, residue number), which is what a figure draws of it: two rows
of one kind on one residue are one pair. PLIP is the reference and not the truth. Where the two differ the
number says how far apart they are, not which one is right.

Two of the differences are counted apart, because they are what geometric rules would have to close:

* ``hbond_beyond_reach``: hydrogen bonds only PLIP has whose donor-acceptor distance is beyond the plain
  table's own cut-off (``distance_table.HBOND``). Those lie outside its reach rather than being misjudged
  within it.
* ``hydrophobic_on_untouched``: hydrophobic contacts only the table has, on residues PLIP reports with no
  kind at all. The others sit on residues both sources know.

The numbers are recorded in ``tests/data/detection-gap.json`` and held there by ``tests/test_detection_gap.py``:
a change to the plain table moves them, and that is the point. Nothing here changes a figure.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "tests" / "data" / "detection-gap.json"


def cases(root: Path = ROOT) -> "list[Path]":
    """Every case folder with a table of PLIP's and a ``meta.json`` that names a ligand with its SMILES."""
    found = []
    for table in sorted(root.glob("testdata/*/interactions.tsv")):
        meta = table.parent / "meta.json"
        if not meta.exists():
            continue
        ligand = json.loads(meta.read_text()).get("ligand")
        if isinstance(ligand, dict) and ligand.get("smiles") and ligand.get("residue_name_in_cif"):
            found.append(table.parent)
    return found


def pairs(rows) -> "set[tuple[str, str, int]]":
    """The contacts as a figure draws them: one pair a kind and a residue."""
    return {(str(row.type), row.chain or "", int(row.residue_number)) for row in rows}


def compare(root: Path = ROOT, geometry: bool = False) -> dict:
    """The two tables of every case, counted. ``geometry`` asks the plain table for angles as well."""
    from bindview import load_interactions, read_structure
    from bindview.distance_table import GEOMETRY_HBOND, HBOND, ligand_contacts
    from bindview.interactions import coerce_interactions

    per_case: "list[dict]" = []
    kinds: "dict[str, dict[str, int]]" = {}
    rows_of: "dict[str, dict[str, int]]" = {}
    beyond_reach = 0
    on_untouched = 0

    def count(kind: str, column: str) -> None:
        kinds.setdefault(kind, {"both": 0, "plip_only": 0, "table_only": 0})[column] += 1

    def count_row(kind: str, column: str) -> None:
        rows_of.setdefault(kind, {"plip": 0, "table": 0})[column] += 1

    for case in cases(root):
        ligand = json.loads((case / "meta.json").read_text())["ligand"]
        structure = read_structure(case / "model.cif.gz")
        plip = load_interactions(case / "interactions.tsv")
        table = coerce_interactions(ligand_contacts(structure, ligand["residue_name_in_cif"], ligand["smiles"],
                                                    geometry=geometry))
        theirs, ours = pairs(plip), pairs(table)
        for row in plip:
            count_row(str(row.type), "plip")
        for row in table:
            count_row(str(row.type), "table")
        for pair in theirs & ours:
            count(pair[0], "both")
        for pair in theirs - ours:
            count(pair[0], "plip_only")
        for pair in ours - theirs:
            count(pair[0], "table_only")
        per_case.append({"case": case.name, "plip": len(plip), "table": len(table),
                         "both": len(theirs & ours), "plip_only": len(theirs - ours),
                         "table_only": len(ours - theirs)})

        touched = {(pair[1], pair[2]) for pair in theirs}
        for row in plip:
            pair = (str(row.type), row.chain or "", int(row.residue_number))
            if pair[0] == "hbond" and pair not in ours and row.distance is not None and row.distance > HBOND:
                beyond_reach += 1
        for pair in ours - theirs:
            if pair[0] == "hydrophobic" and (pair[1], pair[2]) not in touched:
                on_untouched += 1

    totals = {column: sum(row[column] for row in per_case)
              for column in ("plip", "table", "both", "plip_only", "table_only")}
    beyond = {"hbond_cutoff": GEOMETRY_HBOND if geometry else HBOND,
              "hbond_beyond_reach": beyond_reach, "hydrophobic_on_untouched": on_untouched}
    return {"cases": per_case, "kinds": dict(sorted(kinds.items())), "rows": dict(sorted(rows_of.items())),
            "totals": totals, "apart": beyond}


def both(root: Path = ROOT) -> dict:
    """The plain table as it is, and the same with ``geometry=True`` beside it."""
    return {**compare(root), "geometry": compare(root, geometry=True)}


def text(numbers: dict) -> str:
    """The comparison as the tables it is printed in; with ``geometry`` in it, the two of them."""
    if "geometry" in numbers:
        plain = {k: v for k, v in numbers.items() if k != "geometry"}
        return (f"The plain distance table as it is ({plain['apart']['hbond_cutoff']} A, no angles)\n\n"
                + text(plain) + "\n\n"
                + f"The same with geometry=True ({numbers['geometry']['apart']['hbond_cutoff']} A and the angles)"
                  "\n\n" + text(numbers["geometry"]))
    lines = [f"{'case':<22}{'PLIP':>6}{'table':>7}{'both':>7}{'PLIP only':>11}{'table only':>12}"]
    for row in numbers["cases"]:
        lines.append(f"{row['case']:<22}{row['plip']:>6}{row['table']:>7}{row['both']:>7}"
                     f"{row['plip_only']:>11}{row['table_only']:>12}")
    totals = numbers["totals"]
    lines.append(f"{'rows in all':<22}{totals['plip']:>6}{totals['table']:>7}{totals['both']:>7}"
                 f"{totals['plip_only']:>11}{totals['table_only']:>12}")
    agreed = totals["both"] + totals["plip_only"] + totals["table_only"]
    share = 100.0 * totals["both"] / agreed if agreed else 0.0
    lines += ["", f"{totals['both']} of {agreed} pairs are in both tables ({share:.0f} %).", "",
              f"{'kind':<16}{'PLIP rows':>10}{'table rows':>11}{'both':>6}{'PLIP only':>11}{'table only':>12}"]
    for kind, counts in numbers["kinds"].items():
        rows = numbers["rows"].get(kind, {"plip": 0, "table": 0})
        lines.append(f"{kind:<16}{rows['plip']:>10}{rows['table']:>11}{counts['both']:>6}"
                     f"{counts['plip_only']:>11}{counts['table_only']:>12}")
    apart = numbers["apart"]
    lines += ["", f"Of the hydrogen bonds only PLIP has, {apart['hbond_beyond_reach']} lie beyond the plain "
                  f"table's {apart['hbond_cutoff']} A.",
              f"Of the hydrophobic contacts only the table has, {apart['hydrophobic_on_untouched']} are on "
              f"residues PLIP reports with no kind at all."]
    return "\n".join(lines)


def differences(now: dict, before: dict) -> "list[str]":
    """Where two runs of this script disagree, in words."""
    out: "list[str]" = []
    if not now or not before:
        return ["one of the two was not measured"] if now or before else out
    for column, value in now["totals"].items():
        was = before.get("totals", {}).get(column)
        if was != value:
            out.append(f"{column}: {was} before, {value} now")
    for kind in sorted(set(now["kinds"]) | set(before.get("kinds", {}))):
        for column in ("both", "plip_only", "table_only"):
            value = now["kinds"].get(kind, {}).get(column, 0)
            was = before.get("kinds", {}).get(kind, {}).get(column, 0)
            if was != value:
                out.append(f"{kind} {column}: {was} before, {value} now")
    for kind in sorted(set(now["rows"]) | set(before.get("rows", {}))):
        for column in ("plip", "table"):
            value = now["rows"].get(kind, {}).get(column, 0)
            was = before.get("rows", {}).get(kind, {}).get(column, 0)
            if was != value:
                out.append(f"{kind} rows, {column}: {was} before, {value} now")
    for name, value in now["apart"].items():
        was = before.get("apart", {}).get(name)
        if was != value:
            out.append(f"{name}: {was} before, {value} now")
    if "geometry" in now or "geometry" in before:
        out += [f"with geometry=True, {line}"
                for line in differences(now.get("geometry", {}), before.get("geometry", {}))]
    for row in now["cases"]:
        was = next((old for old in before.get("cases", []) if old["case"] == row["case"]), None)
        if was != row:
            out.append(f"{row['case']}: {was} before, {row} now")
    return out


def main(argv: "list[str] | None" = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", action="store_true", help="print the numbers alone")
    parser.add_argument("--record", action="store_true", help=f"write {RECORD.relative_to(ROOT)}")
    parser.add_argument("--check", action="store_true", help="exit 1 where the numbers have moved")
    args = parser.parse_args(argv)

    numbers = both()
    if args.record:
        RECORD.parent.mkdir(parents=True, exist_ok=True)
        RECORD.write_text(json.dumps(numbers, indent=2, sort_keys=True) + "\n")
        print(f"{RECORD.relative_to(ROOT)}: written")
        return 0
    if args.check:
        if not RECORD.exists():
            print(f"{RECORD.relative_to(ROOT)}: not there; write it with --record", file=sys.stderr)
            return 1
        moved = differences(numbers, json.loads(RECORD.read_text()))
        if moved:
            print(f"{RECORD.relative_to(ROOT)}: the numbers have moved", file=sys.stderr)
            for line in moved:
                print(f"  {line}", file=sys.stderr)
            return 1
        print(f"{RECORD.relative_to(ROOT)}: as the tables say")
        return 0
    print(json.dumps(numbers, indent=2, sort_keys=True) if args.json else text(numbers))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
