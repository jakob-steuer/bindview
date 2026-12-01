#!/usr/bin/env python
"""A ligand and the residues it is in contact with, as sticks in three dimensions, in the pose of its diagram.

A SKETCH, not part of bindview: nothing here is tested or promised. ``figure`` is bindview's now
(:meth:`bindview.Diagram.sticks`, :mod:`bindview.openbook.view3d`) and is imported from there, with what ``view``
draws; left here are ``view``, ``several`` and the page.

    python prototype/ppi_openbook/interact3d.py out.html      # a page of the figures below, where it is told to

``view(diagram)`` is the picture a structure viewer is opened for: the ligand as licorice, every residue
that makes a contact of the diagram as licorice, and the contacts as lines from atom to atom (to the
middle of a ring where the contact is made by a ring) with their distances. It is drawn as vectors, by
this file, and seen from where the library's flat diagram is drawn from: the ligand's own plane faces the
reader, turned so that its atoms lie as near as they can to where the diagram has them. A residue is
therefore at about the same place in both. What is nearer to the reader is drawn over what is farther,
and what is farther is thinner and paler.

``figure(diagram)`` is the library's diagram with that view under it, the two tied by a style sheet:
a residue pointed at in one is marked in the other.

``several(diagrams)`` is for the ligands of one pocket: the models superposed as the library's comparison
superposes them, the first ligand in full and the others thinner, each in a colour of its own, the
residues of the first model, and every contact of the first weighted by the share of the ligands that
make it.

The contacts are the diagram's own (``Diagram.interactions``, resolved to atoms by the library). A water
bridge runs through its water, which is drawn, where the table names the water and the structure has it.
A metal that the protein holds between itself and the ligand is not drawn: :func:`book.load_ligand`
leaves such a contact out. The figure does not turn; what it
hands back (``facts["camera"]``, ``facts["contacts"]``) is what a structure viewer needs to show the same
thing from the same place.
"""

from __future__ import annotations

import base64
import hashlib
import html
import json
import math
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from bindview.openbook.view3d import *  # noqa: E402,F401,F403  (the package's now; see the docstring)
from bindview.openbook.view3d import _draw  # noqa: E402,F401
import book  # noqa: E402
import openbook  # noqa: E402
import pocket  # noqa: E402
from bindview.openbook import surface  # noqa: E402
from bindview import Diagram  # noqa: E402
from bindview.align import pocket_transforms  # noqa: E402
from bindview.confidence import BAND_LABELS, PLAIN, Look, band_of, look_of, occupancy_factors  # noqa: E402
from bindview.theme import LIGHT  # noqa: E402

__all__ = ["view", "figure", "several"]


def view(diagram: Diagram, *, style: str = "detailed", plddt_colors: bool = False, labels: bool = True,
         distances: bool = True, backdrop: bool = False, lean="auto", kinds=None) -> openbook.Sketch:
    """A ligand and the residues that make a contact of its diagram, as sticks, in the pose of the diagram.

    ``diagram`` is a ``bindview.Diagram`` made from a structure. ``style`` is that of the flat diagram
    whose pose is taken. ``plddt_colors`` shows a model's pLDDT by AlphaFold's four colours, a residue
    in the colour of its band and every atom of the ligand in the colour of its own, instead of by
    weight (in grey: a residue below 70 is thinner and paler, a contact is drawn at the lower of its
    two ends). The elements are then not told apart here: the diagram has them. ``labels`` names the residues, ``distances`` writes its length
    on every contact that has a direction. ``backdrop`` lays the protein behind the middle of the
    ligand under the sticks, pale: cut on a plane that faces the reader, the cut hatched.

    ``lean``: with the ligand's plane flat on the page, a residue that lies in front of the ligand or
    behind it (one that stacks on a ring) is drawn on top of it, and a contact between them is seen
    from its end. ``"auto"`` leans the plane, back or forward and to a side, by one of a few fixed
    angles up to 35°: the one that hides the least (:func:`hidden`, :func:`best_lean`), and only where
    that uncovers enough to be worth it. Two angles in degrees (back, to the left) lean it by those;
    ``0`` leaves the plane flat, which is the pose of the diagram exactly.

    ``kinds``: only these kinds of contact (``"hbond"``, ``"water_bridge"``, ``"saltbridge"``,
    ``"pi_stacking"``, ``"pi_cation"``, ``"halogen"``, ``"metal"``, ``"hydrophobic"``) and the residues
    that make them: for a pocket with more contacts than one picture holds. A water bridge runs through
    its water, which is drawn, where the table names the water and the structure has it.

    ``facts`` holds, beside what the figure says of itself, where it is seen from (``camera``: three axes
    and a centre in the coordinates of the model) and every contact it draws with its atoms
    (``contacts``): what a structure viewer needs to show the same thing from the same place.
    """
    got = _draw(diagram, style, plddt_colors, labels, distances, backdrop, lean, kinds).sketch
    got.svg = openbook.painted(got.svg)
    return got


def several(diagrams, theme: str = "light", **options) -> openbook.Sketch:
    """Several ligands of one pocket in one view: the first in full, the others thinner.

    ``diagrams`` are bindview ``Diagram`` objects of ligands in the same pocket, as a ``Comparison`` takes
    them. Their models are superposed as the library's comparison superposes them (the backbone of the
    residues around the ligands). Drawn are the residues and the contacts of the first model, in the
    pose of the first ligand's diagram, and the other ligands where they lie in that frame, each in a
    colour of its own. A contact of the first is weighted by the share of the ligands that make a
    contact of that kind with that residue, and says so beside its length (``2/3``). What the others
    make and the first does not is counted in ``facts`` and said under the figure, not drawn. ``theme``:
    ``"dark"`` draws the view for a dark page, as the package's ``Diagram.sticks(pictures="dark")`` does. The
    other options are those of :func:`view`.
    """
    if theme not in ("light", "dark"):
        raise ValueError(f"theme={theme!r} is not 'light' or 'dark'")
    diagrams = list(diagrams)
    n = len(diagrams)
    if n < 2:
        raise ValueError("several ligands are two or more")
    if n > len(pocket.CARBONS):
        raise ValueError(f"{n} ligands: the sketch has a colour for {len(pocket.CARBONS)}")
    fits: "list[float | None]" = []
    moves = pocket_transforms(diagrams, rmsds=fits)
    apart = [d.name for d, m in zip(diagrams, moves) if m is None]
    if apart:
        raise ValueError(f"no common frame for {', '.join(apart)}: the residues around the ligands do not match "
                         f"those of {diagrams[0].name}, or do not fit them")
    each = []
    for dia, (rot, shift) in zip(diagrams, moves):
        cx = book.load_ligand(dia, ("the protein", dia.name or "the ligand"))
        cx.xyz = cx.xyz @ rot.T + shift                       # into the frame of the first model
        each.append(cx)
    made: "dict[tuple[str, int, str, str], int]" = {}
    for cx in each:
        for key in {(cx.residues[c.a].chain, cx.residues[c.a].number, cx.residues[c.a].icode, c.kind)
                    for c in cx.contacts if c.kind in pocket.KINDS}:
            made[key] = made.get(key, 0) + 1
    first = {(each[0].residues[c.a].chain, each[0].residues[c.a].number, each[0].residues[c.a].icode, c.kind)
             for c in each[0].contacts if c.kind in pocket.KINDS}
    missing = sorted((k for k in made if k not in first), key=lambda k: (-made[k], k))
    every = sum(1 for k in first if made[k] == n)
    said = (f"{len(first)} contacts of {each[0].names[1]} with a residue, by kind: {every} of them are made by all "
            f"{n} ligands. {len(missing)} contacts that another ligand makes and {each[0].names[1]} does not are not "
            f"drawn" + (": " + ", ".join(f"{pocket.KINDS[k[3]][0]} with residue {k[1]} ({made[k]}/{n})"
                                         for k in missing[:3]) + (f" and {len(missing) - 3} more" if len(missing) > 3
                                                                   else "") if missing else "") + ". "
            f"The models are fitted on the first with {', '.join(f'{f:.1f}' for f in fits[1:])} Å over the backbone "
            f"around the ligands.")
    from bindview.openbook import figure as drawn
    from bindview.theme import DARK

    grounded, palette = drawn.GROUND.set(theme), drawn.PICTURES.set(DARK if theme == "dark" else LIGHT)
    try:
        got = _draw(diagrams[0], others=list(zip(each[1:], diagrams[1:])), shares=made, footnote=said, **options)
    finally:
        drawn.GROUND.reset(grounded)
        drawn.PICTURES.reset(palette)
    svg = got.sketch.svg
    facts = dict(got.sketch.facts, ligands=[cx.names[1] for cx in each],
                 fits=[None if f is None else round(f, 2) for f in fits], contacts_of_the_first=len(first),
                 made_by_all=every, not_drawn=len(missing), said=said)
    return openbook.Sketch(openbook.painted(svg, theme), "several ligands of one pocket, in three dimensions", facts)


# ---------------------------------------------------------------------------------------- a page of them
def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        print(__doc__.split("\n\n")[2].strip(), file=sys.stderr)
        return 2
    t = time.time()
    body = []
    for case, title, what in pocket.CASES:
        one = figure(pocket.diagram_of(case))
        body.append(f'<h2 id="{case}">{html.escape(title)}</h2><p class="quiet">{what} {html.escape(one.facts["said"])}</p>'
                    f"<figure>{one.svg}</figure>")
        print(f"{case:18s} {one.facts['residues']} residues, fit {one.facts['fit']} Å   [{time.time() - t:.0f} s]",
              flush=True)
    for slug, title, what, members in pocket.SETS:
        one = several([pocket.diagram_of(m) for m in members])
        body.append(f'<h2 id="{slug}">{html.escape(title)}</h2><p class="quiet">{what}</p><figure>{one.svg}</figure>')
        print(f"{slug:18s} {one.facts['made_by_all']} of {one.facts['contacts_of_the_first']} made by all   "
              f"[{time.time() - t:.0f} s]", flush=True)
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sketches: a ligand and its contacts in three dimensions</title><style>{getattr(openbook, "CSS", "")}</style></head><body><main>
<h1>A ligand and its contacts in three dimensions, in the pose of its diagram</h1>
<p><span class="sketch">Sketches.</span> Not part of bindview, not tested, nothing here is promised.</p>
{"".join(body)}
</main><script>{getattr(openbook, "JS", "")}</script></body></html>
"""
    Path(args[0]).write_text(openbook.painted(page), encoding="utf-8")
    print(f"wrote {args[0]}: {len(page) / 1e6:.2f} MB in {time.time() - t:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
