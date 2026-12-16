#!/usr/bin/env python
"""Sketches of an interface between two proteins, opened like a book.

A SKETCH, not part of bindview: nothing here is tested or promised by the package, and it will change. It is
drawn so that it can be looked at and argued with. The four panels are bindview's now
(:meth:`bindview.Interface.book`, :mod:`bindview.openbook.figure`) and are imported from there; left here are the
other figures and the page.

Three figures, each for a complex read by :func:`book.load`:

``panels``  four panels: the complex as it stands, opened like a book, one face with the partner's atoms on
            it as licorice, and the same face as a flat map of residues
``faces``   the two opened faces close up, with names, contacts and regions
``table``   who touches whom, in full

    python prototype/ppi_openbook/openbook.py        # writes prototype/ppi_openbook/index.html
"""

from __future__ import annotations

import base64
import html
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from bindview.openbook.figure import *  # noqa: E402,F401,F403  (the package's now; see the docstring)
from bindview.openbook.figure import _KINDS, _one_of, _picture  # noqa: E402,F401
import book  # noqa: E402
from bindview.openbook import route  # noqa: E402
from bindview.openbook import surface  # noqa: E402
import unroll  # noqa: E402
from bindview.confidence import BAND_LABELS, band_of  # noqa: E402
from bindview.residues import residue_class  # noqa: E402
from bindview.theme import LIGHT  # noqa: E402

__all__ = ["Sketch", "panels", "faces", "table", "unrolled", "colours_of", "COLOURS", "MODEL_COLOURS", "NAMES",
           "LINES"]


def counted(count: "dict[int, int]", n: int, says: str) -> Categories:
    """Residues coloured by how many of ``n`` models, or ligands, they are counted in (by a residue's index)."""
    return Categories({i: str(c) for i, c in count.items()},
                      tuple((str(k), as_hex(blend(SURE, (k - 1.0) / max(1.0, n - 1.0)))) for k in range(1, n + 1)), says)


def ramp(f: float) -> np.ndarray:
    f = min(1.0, max(0.0, f)) * (len(RAMP) - 1)
    i = min(int(f), len(RAMP) - 2)
    return rgb(RAMP[i]) * (1.0 - (f - i)) + rgb(RAMP[i + 1]) * (f - i)


def pages(cx: book.Complex, mode: str = "surface", kinds=_KINDS["all"], scale: float = 11.0, margin: float = 6.5,
          colour: str = "area", regions: bool = True, names: str = "contacts") -> str:
    """The two faces close up, side by side. ``mode``: ``"surface"`` (the shaded surface carries the
    colour, the marks are names) or ``"boxes"`` (a flat outline, marks that carry the colour). ``regions``
    draws the borders between the parts of the interface and the same numeral in a part on both pages."""
    metric = metric_of(cx, colour)
    opened = cx.opened()
    ids = (cx.at_interface(0), cx.at_interface(1))
    at = {i: opened[cx.residues[i].near].mean(axis=0) for i in ids[0] + ids[1]}
    ys = [at[i][1] for i in ids[0] + ids[1]]
    y0, y1 = min(ys) - margin, max(ys) + margin
    gutter, head, foot = 64.0, 30.0, 78.0
    colours = atom_colours(cx, metric if mode == "surface" else None)
    shown = named(cx, names, kinds)
    size = 10.0 if mode == "boxes" else 9.5
    parts, placed, origin_x = [], {}, 0.0
    spans, badges = [], []
    for s in (0, 1):
        xs = [at[i][0] for i in ids[s]]
        x0, x1 = min(xs) - margin, max(xs) + margin
        src, w, h, front = picture(opened, cx, colours, (x0, x1, y0, y1), scale, which=cx.side == s,
                                   flat=0.0 if mode == "surface" else 1.0, fade=2.0, regions=regions)
        parts.append(f'<image href="{src}" x="{origin_x:.1f}" y="{head}" width="{w}" height="{h}"'
                     + (' opacity="0.55"' if mode == "boxes" else "") + "/>")
        mine = [i for i in ids[s] if i in shown]
        many = len({cx.residues[i].chain for i in ids[s]}) > 1
        sizes = np.array([mark_size(cx.residues[i], size, many, 4.0) for i in mine]).reshape(-1, 2)
        want = np.array([[origin_x + (at[i][0] - x0) * scale, head + (y1 - at[i][1]) * scale] for i in mine]
                        ).reshape(-1, 2)
        pos = spread(want, sizes[:, 0], sizes[:, 1], (origin_x + 2, head + 2, origin_x + w - 2, head + h - 2))
        for n, i in enumerate(mine):
            placed[i] = (pos[n], want[n], sizes[n, 0], sizes[n, 1], many)
        # A place to point at for a residue that has no name here.
        for i in ids[s]:
            if i not in shown:
                r = cx.residues[i]
                parts.append(f'<circle cx="{origin_x + (at[i][0] - x0) * scale:.1f}" '
                             f'cy="{head + (y1 - at[i][1]) * scale:.1f}" r="9" fill="#000" fill-opacity="0">'
                             f'<title>{r.label} (chain {r.chain}): {r.buried:.0f} Å² covered, no contact that is '
                             f'drawn</title></circle>')
        if regions and front is not None:
            middles = {}
            for g in range(cx.n_regions):
                pts = [[origin_x + (at[i][0] - x0) * scale, head + (y1 - at[i][1]) * scale]
                       for i in ids[s] if cx.residues[i].region == g]
                if pts:
                    middles[g] = np.mean(pts, axis=0)
            boxes = [(pos[n][0], pos[n][1], sizes[n, 0], sizes[n, 1]) for n in range(len(pos))]
            badges += numerals(cx, s, middles, boxes, (origin_x, head, origin_x + w, head + h), front)
        spans.append((origin_x, w, h))
        origin_x += w + gutter
    width, height = max(origin_x - gutter, 600.0), head + spans[0][2] + foot
    spine_x = spans[0][0] + spans[0][1] + gutter / 2.0
    spine = (f'<line x1="{spine_x:.1f}" y1="{head + 4}" x2="{spine_x:.1f}" y2="{head + spans[0][2] - 4:.1f}" '
             f'stroke="{FAINT}" stroke-width="0.8" stroke-dasharray="5 3"/>')

    order = {"near": 0, "hydrophobic": 1, "hbond": 2, "saltbridge": 3}
    drawn = [c for c in sorted(cx.contacts, key=lambda c: order[c.kind])
             if c.kind in kinds and c.a in placed and c.b in placed]
    lines = routed(cx, drawn, {i: (v[0], v[2], v[3]) for i, v in placed.items()}, casing=mode == "surface")
    marks = []
    for i, (q, want_i, hw, hh, many) in placed.items():
        r = cx.residues[i]
        own = metric.of(r) if mode == "boxes" else None
        fill = np.ones(3) if own is None else own
        lead = ""
        if float(np.hypot(*(q - want_i))) > hh + 4.0:      # a mark that had to give way points to its place
            lead = (f'<line x1="{q[0]:.1f}" y1="{q[1]:.1f}" x2="{want_i[0]:.1f}" y2="{want_i[1]:.1f}" stroke="{INK}" '
                    f'stroke-width="0.6"/><circle cx="{want_i[0]:.1f}" cy="{want_i[1]:.1f}" r="1.7" fill="{INK}"/>')
        where = f", region {ROMAN[r.region]}" if regions and r.region >= 0 else ""
        marks.append(mark(r, q, hw, hh, fill, size,
                          f'{r.label} (chain {r.chain}): {r.buried:.0f} Å² covered, {r.partners} partner'
                          f'{"s" if r.partners != 1 else ""}{where}',
                          opacity="1" if mode == "boxes" else "0.86", chain=many, lead=lead))
    heads = []
    for s, (ox, w, h) in enumerate(spans):
        heads.append(text(ox + w / 2.0, 16, html.escape(cx.names[s]), 11.5, INK, "middle", "600"))
    key, x = metric.key(0, height - 46)
    key += line_key(x + 16, height - 37, [k for k in ("saltbridge", "hbond", "hydrophobic", "near") if k in kinds])[0]
    key += shape_key(0, height - 4, cx)[0]
    scale_bar = (f'<line x1="{width - 10 * scale:.1f}" y1="{height - 56}" x2="{width:.1f}" y2="{height - 56}" '
                 f'stroke="{INK}" stroke-width="1.2"/>' + text(width, height - 60, "10 Å", 9.5, QUIET, "end"))
    return (f'<svg class="book" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width:.0f} {height:.0f}" '
            f'width="{width:.0f}" font-family="{FONT}">' + "".join(parts) + spine + "".join(heads)
            + '<g class="links">' + "".join(lines) + "</g>" + "".join(marks) + "".join(badges) + key + scale_bar
            + "</svg>")


def matrix(cx: book.Complex, cell: float = 14.0) -> str:
    """Who touches whom, in full: a row per residue of A, a column per residue of B, region by region and,
    inside a region, in the order along the spine. A region of the interface is a block on the diagonal."""
    top = top_of(cx)
    shut = cx.closed()
    height_of = {i: float(shut[cx.residues[i].near, 1].mean()) for i in cx.at_interface(0) + cx.at_interface(1)}
    rows = sorted(cx.at_interface(0), key=lambda i: (cx.residues[i].region, -height_of[i]))
    cols = sorted(cx.at_interface(1), key=lambda i: (cx.residues[i].region, -height_of[i]))
    left, head = 96.0, 78.0
    grid_w, grid_h = len(cols) * cell, len(rows) * cell
    w, h = left + grid_w + 34, head + grid_h + 78
    out = [f'<svg class="book" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {max(w, 600):.0f} {h:.0f}" '
           f'width="{max(w, 600):.0f}" font-family="{FONT}">']
    # The regions: a block on the diagonal each, with its numeral at the right and below.
    for g in range(cx.n_regions):
        rr = [n for n, i in enumerate(rows) if cx.residues[i].region == g]
        cc = [n for n, i in enumerate(cols) if cx.residues[i].region == g]
        if rr and cc:
            out.append(f'<rect x="{left + cc[0] * cell:.1f}" y="{head + rr[0] * cell:.1f}" '
                       f'width="{len(cc) * cell:.1f}" height="{len(rr) * cell:.1f}" fill="#eef2f6" stroke="{QUIET}" '
                       f'stroke-width="0.8" stroke-dasharray="4 3"/>')
        if rr:
            out.append(numeral(left + grid_w + 16, head + (rr[0] + len(rr) / 2.0) * cell, g))
        if cc:
            out.append(numeral(left + (cc[0] + len(cc) / 2.0) * cell, head + grid_h + 16, g))
    many = len({cx.residues[i].chain for i in rows}) > 1
    for n, i in enumerate(rows):
        r, y = cx.residues[i], head + n * cell
        out.append(f'<g class="res" data-id="{r.key}"><rect x="{left - 13}" y="{y + 2:.1f}" width="9" '
                   f'height="{cell - 4}" rx="2" fill="{as_hex(ramp(r.buried / top))}" stroke="{FAINT}" '
                   f'stroke-width="0.4"/>' + text(left - 18, y + cell * 0.72, r.label + (f" {r.chain}" if many else ""),
                                                 9.5, INK, "end") + "</g>")
    for n, i in enumerate(cols):
        r, x = cx.residues[i], left + n * cell
        out.append(f'<g class="res" data-id="{r.key}"><rect x="{x + 2:.1f}" y="{head - 13}" width="{cell - 4}" '
                   f'height="9" rx="2" fill="{as_hex(ramp(r.buried / top))}" stroke="{FAINT}" stroke-width="0.4"/>'
                   + text(0, 0, r.label, 9.5, INK, "start",
                          extra=f' transform="translate({x + cell * 0.72:.1f} {head - 18}) rotate(-55)"') + "</g>")
    for n in range(len(rows) + 1):
        out.append(f'<line x1="{left}" y1="{head + n * cell:.1f}" x2="{left + grid_w}" y2="{head + n * cell:.1f}" '
                   f'stroke="#e4e7eb" stroke-width="0.6"/>')
    for n in range(len(cols) + 1):
        out.append(f'<line x1="{left + n * cell:.1f}" y1="{head}" x2="{left + n * cell:.1f}" y2="{head + grid_h}" '
                   f'stroke="#e4e7eb" stroke-width="0.6"/>')
    row_of, col_of = {i: n for n, i in enumerate(rows)}, {i: n for n, i in enumerate(cols)}
    for c in cx.contacts:
        stroke = STROKES[c.kind][0]
        x, y = left + col_of[c.b] * cell, head + row_of[c.a] * cell
        strong = c.kind in ("saltbridge", "hbond")
        out.append(f'<rect class="link" data-a="{cx.residues[c.a].key}" data-b="{cx.residues[c.b].key}" '
                   f'x="{x + 1.5:.1f}" y="{y + 1.5:.1f}" width="{cell - 3}" height="{cell - 3}" rx="2.5" '
                   f'fill="{stroke}" fill-opacity="{1.0 if strong else 0.55}"><title>{cx.residues[c.a].label} – '
                   f'{cx.residues[c.b].label}: {KIND[c.kind]}, {c.distance:.1f} Å</title></rect>')
    out.append(text(left - 18, head - 26, html.escape(cx.names[0]) + " ↓", 10.5, INK, "end", "600"))
    out.append(text(left, 12, html.escape(cx.names[1]) + " →", 10.5, INK, "start", "600"))
    x = 0.0
    for kind in ("saltbridge", "hbond", "hydrophobic", "near"):
        out.append(f'<rect x="{x}" y="{h - 26}" width="11" height="11" rx="2.5" fill="{STROKES[kind][0]}" '
                   f'fill-opacity="{1.0 if kind in ("saltbridge", "hbond") else 0.55}"/>'
                   + text(x + 16, h - 17, KIND[kind], 9.5, QUIET))
        x += 30 + 5.3 * len(KIND[kind])
    out.append("</svg>")
    return "".join(out)


def faces(cx: book.Complex, colour: str = "area", names: str = "contacts", lines: str = "all",
          regions: bool = True, surface_: bool = True) -> Sketch:
    """The two opened faces close up. With ``surface_`` the shaded face carries the colour and the marks
    are names; without it the face is an outline and the marks carry the colour. The other options are
    those of :func:`panels`."""
    kinds = _KINDS[_one_of(lines, LINES, "lines")]
    _one_of(names, NAMES, "names")
    svg = pages(cx, "surface" if surface_ else "boxes", kinds, colour=colour, regions=regions, names=names)
    return Sketch(svg, "the opened faces", facts_of(cx, names, kinds))


def table(cx: book.Complex) -> Sketch:
    """Who touches whom, in full: every pair of residues with two atoms within 4 Å, with or without a kind."""
    return Sketch(matrix(cx), "who touches whom", facts_of(cx, "touching", _KINDS["all"]))


def unrolled(cx: book.Complex, colour: str = "area", names: str = "contacts", lines: str = "all",
             regions: bool = True) -> Sketch:
    """The wall around the second partner, slit open along that partner's own path and laid flat.

    For a peptide that lies inside its partner, or whose path bends, so that no plane shows the
    interface. Down the sheet runs the peptide from its first residue to its last, across the sheet the
    angle around it; the wall is seen from the peptide. A residue of the peptide lies where it touches
    the wall, so its partners are its neighbours on the sheet. The left and the right edge are one
    line, the slit, which is put where the wall has its widest gap; a pair that is nearer across the
    slit gets a stub from each mark to its edge. The other options are those of :func:`panels`.
    """
    kinds = _KINDS[_one_of(lines, LINES, "lines")]
    _one_of(names, NAMES, "names")
    fr = unroll.frame(cx)
    scale = min(11.0, 640.0 / (fr.bounds[1] - fr.bounds[0]))
    m = fr.wall
    xyz, elements, colours = fr.xyz[m], [e for e, k in zip(cx.elements, m) if k], atom_colours(cx, None)[m]
    for turn in (fr.width, -fr.width):               # what lies at the slit is drawn at both edges of the sheet
        at_edge = fr.xyz[m][:, 0] * np.sign(turn) < -fr.width / 2.0 + 5.0
        xyz = np.vstack([xyz, fr.xyz[m][at_edge] + np.array([turn, 0.0, 0.0])])
        elements = elements + [e for e, k in zip([e for e, k in zip(cx.elements, m) if k], at_edge) if k]
        colours = np.vstack([colours, atom_colours(cx, None)[m][at_edge]])
    src, w, h, _ = _picture(xyz, elements, colours, fr.bounds, scale, flat=1.0, fade=2.0)
    a, b = html.escape(cx.names[0]), html.escape(cx.names[1])
    svg = sheet(cx, None, fr.at, fr.bounds, scale, colour, names, kinds, regions, background=(src, w, h),
                title=f"the wall of {a} around {b}, slit open along {b} and laid flat", wrap=fr.width * scale)
    facts = facts_of(cx, names, kinds)
    facts.update(radius=round(fr.radius, 1), around=round(fr.width, 1), along=round(fr.length, 1))
    return Sketch(svg, "unrolled", facts)


# ---------------------------------------------------------------------------------------- the page of sketches
CSS = """
body { font: 15px/1.5 -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif; color: #1f2933; background: #fff;
       margin: 0; }
main { max-width: 1060px; margin: 0 auto; padding: 28px 24px 80px; }
h1 { font-size: 24px; margin: 0 0 6px; } h2 { font-size: 18px; margin: 44px 0 4px; }
p { margin: 8px 0; max-width: 78ch; } .quiet { color: #52606d; } .sketch { color: #9a3412; font-weight: 600; }
figure { margin: 14px 0 6px; padding: 16px; border: 1px solid #e4e7eb; border-radius: 8px; overflow-x: auto; }
figure svg { display: block; max-width: none; }
figcaption { font-size: 13px; color: #52606d; margin-top: 10px; max-width: 86ch; }
svg.book .res, svg.book .link { transition: opacity .12s; } svg.book .res { cursor: pointer; }
svg.book.dim .res:not(.hot) { opacity: .22; } svg.book.dim .link:not(.hot) { opacity: .05; }
svg.book .link.hot { stroke-width: 2.4; }
code { font-size: 13px; background: #f5f7fa; padding: 1px 4px; border-radius: 3px; }
"""

#: Pointing at a residue keeps it and its partners and steps the rest back, in every panel of the figure.
#: A click makes that stay; a click on the same residue, or beside the marks, lets it go.
JS = """
function linkFigures(root) {
  (root || document).querySelectorAll('svg.book').forEach(function (svg) {
    if (svg.parentNode.closest('svg')) { return; }
    var kept = null;
    function show(id) {
      svg.classList.add('dim');
      svg.querySelectorAll('.hot').forEach(function (e) { e.classList.remove('hot'); });
      svg.querySelectorAll('.res[data-id="' + id + '"]').forEach(function (e) { e.classList.add('hot'); });
      svg.querySelectorAll('.link').forEach(function (l) {
        if (l.dataset.a !== id && l.dataset.b !== id) { return; }
        l.classList.add('hot');
        var other = l.dataset.a === id ? l.dataset.b : l.dataset.a;
        svg.querySelectorAll('.res[data-id="' + other + '"]').forEach(function (e) { e.classList.add('hot'); });
      });
    }
    function clear() {
      svg.classList.remove('dim');
      svg.querySelectorAll('.hot').forEach(function (e) { e.classList.remove('hot'); });
    }
    svg.querySelectorAll('.res').forEach(function (g) {
      g.addEventListener('mouseenter', function () { if (!kept) { show(g.dataset.id); } });
      g.addEventListener('mouseleave', function () { if (!kept) { clear(); } });
      g.addEventListener('click', function (event) {
        event.stopPropagation();
        if (kept === g.dataset.id) { kept = null; clear(); return; }
        kept = g.dataset.id;
        show(kept);
      });
    });
    svg.addEventListener('click', function (event) {
      if (kept) { kept = null; clear(); event.stopPropagation(); }
    });
  });
}
linkFigures();
"""


def section(cx: book.Complex, what: str) -> str:
    four = panels(cx)
    n = four.facts
    a_name, b_name = html.escape(cx.names[0]), html.escape(cx.names[1])
    facts = (f"{n['at_the_interface'][0]} residues of {a_name} and {n['at_the_interface'][1]} of {b_name} at the "
             f"interface, {n['area']} Å² covered in all. {n['named'][0]} and {n['named'][1]} of them make a contact "
             f"of a kind and are named ({n['kinds']['saltbridge']} salt bridges, {n['kinds']['hbond']} hydrogen bonds, "
             f"{n['kinds']['hydrophobic']} hydrophobic contacts, by the plain distance table of "
             f"<code>bindview.distance_table</code>); {n['kinds']['near']} more pairs have atoms within 4 Å and no "
             f"kind, and are in the table only. {n['regions']} regions; {n['between_regions']} of the {n['pairs']} "
             f"pairs reach from one region into another.")
    rolled = ""
    if n["at_the_interface"][1] and sum(1 for r in cx.residues if r.side == 1) <= unroll.LONGEST:
        rolled = (f"<figure>{unrolled(cx).svg}<figcaption><b>6. Unrolled.</b> The wall of {a_name} around "
                  f"{b_name}, slit open along {b_name} and laid flat, seen from {b_name}: down the sheet runs the "
                  f"peptide, across it the angle around the peptide. The left and the right edge are one line."
                  f"</figcaption></figure>\n")
    return f"""
<h2>{html.escape(cx.title)}</h2>
<p class="quiet">{what} {facts}</p>
<figure>{four.svg}
<figcaption><b>1. Four panels.</b> <b>a</b> as it stands, <b>b</b> opened, <b>c</b> the face of {a_name} with the
atoms of {b_name} on it as licorice, hydrogen bonds and salt bridges from atom to atom, <b>d</b> the same face as a
flat map. Panels c and d are one frame at one scale: a residue is at the same place in both, and pointing at it in
one marks it in the other.</figcaption></figure>
<figure>{faces(cx).svg}
<figcaption><b>2. The two opened faces, close up.</b> A name only where a line ends: a residue that makes no
contact of a kind is colour on the surface, and is named to whoever points at it. A box is a residue of
{a_name}, an ellipse one of {b_name}; a line goes around every mark but the two it joins.</figcaption></figure>
<figure>{faces(cx, colour="class", lines="polar").svg}
<figcaption><b>3. The same by kind of residue, hydrogen bonds and salt bridges only.</b> Fewer lines, and so
fewer names.</figcaption></figure>
<figure>{faces(cx, colour="region").svg}
<figcaption><b>4. What lies on what.</b> A part of the interface has one colour on both faces.</figcaption></figure>
<figure>{faces(cx, surface_=False).svg}
<figcaption><b>5. The faces as outlines, the marks carry the colour.</b> No shaded surface.</figcaption></figure>
{rolled}<figure>{table(cx).svg}
<figcaption><b>Who touches whom, in full.</b> Every pair with atoms within 4 Å, region by region.</figcaption></figure>
"""


def painted(page: str, theme: str = "light") -> str:
    """A page of the sketches in the light palette, or in the dark one with its pictures drawn for a dark page
    (``theme="dark"``): bindview's figures name their colours by tokens, which its methods resolve for the theme
    asked for."""
    if theme == "dark":
        from bindview.theme import DARK

        return paint(page, DARK, DARK, page_is_dark=True, pictures_dark=True)
    return paint(page, LIGHT, LIGHT)


def main() -> int:
    t = time.time()
    fab = book.load(book.ROOT / "testdata/fab_lysozyme/model.cif.gz", ["H", "L"], ["C"],
                    ("HyHEL-10 Fab", "lysozyme"), "An antibody on its antigen (3D9A)")
    pmhc = book.load(book.ROOT / "testdata/mhc_peptide/model.cif.gz", ["A"], ["P"],
                     ("HLA-A2", "peptide GLCTLVAML"), "A peptide in a groove (3MRE)")
    body = section(pmhc, "Nine residues lying in a groove: one partner is a strand, and the interface is a "
                         "trough and not a plane.")
    body += section(fab, "Two globular partners and a flat interface: the case an open book is made for.")
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Open-book sketches</title><style>{CSS}</style></head><body><main>
<h1>An interface opened like a book</h1>
<p><span class="sketch">Sketches.</span> Not part of bindview, not tested, nothing here is promised. Made to be
looked at and argued with: <code>python prototype/ppi_openbook/openbook.py</code> writes this page.</p>
<p class="quiet">A <b>region</b> is a part of the interface: the touching pairs of residues are grouped by where
they lie on the plane of the interface (k-means on the middles of the pairs, one region for about
{book.PER_REGION:.0f} residues of each partner), and a residue belongs to the region that holds most of its
pairs. Regions are counted down the spine, I at the top.</p>
{body}
</main><script>{JS}</script></body></html>
"""
    out = HERE / "index.html"
    out.write_text(painted(page), encoding="utf-8")
    print(f"wrote {out.relative_to(book.ROOT)}: {len(page) / 1e6:.2f} MB in {time.time() - t:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
