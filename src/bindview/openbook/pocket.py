"""A small molecule in its pocket, in three panels under its diagram (:meth:`bindview.Diagram.pocket`).

**a** the pocket from its most open side, the ligand as licorice: where the protein covers a stick, the stick
shows through, pale. **b**, **c** the pocket cut along the ligand's own plane and opened like a book: each half
is seen from the cut, which is drawn flat and hatched, and the ligand lies on both, on the second as seen from its
other face. A residue is named on the half it is in, and a contact that has a direction runs from atom to atom in
the colour the diagram gives it.

The contacts are the diagram's own, so the panels and the diagram over them say the same. A residue pointed at
in the diagram is marked in the panels and the other way round: a style sheet in the figure does that, without a
script.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
from typing import TYPE_CHECKING, Any

import numpy as np

from . import model as book
from . import figure as openbook
from . import sight
from .surface import PROBE, radii

if TYPE_CHECKING:
    from ..diagram import Diagram

#: The contacts of a diagram, strongest first, with what a key calls them and how their line is dashed.
KINDS = {"metal": ("metal", ""), "saltbridge": ("salt bridge", ""), "pi_cation": ("π–cation", "7 2.2 1.6 2.2"),
         "hbond": ("hydrogen bond", "4.2 2.6"), "water_bridge": ("water bridge", "2 2.2"),
         "halogen": ("halogen bond", "6.5 2.2 1.3 2.2"), "pi_stacking": ("π–π stacking", ""),
         "hydrophobic": ("hydrophobic contact", "1.5 2.5")}


LINED = tuple(k for k in KINDS if k != "hydrophobic")          # drawn as a line from atom to atom


STYLES = ("detailed", "schematic")                              # of the diagram over the panels


COLOURS = ("area", "class", "contacts", "plddt")               # of the pocket in the panels (pLDDT: a model's)


OPEN = 0.03          # a ligand with less than this share of its surface free has no open side to look from


#: The carbons of the ligands of a comparison, a colour each.
CARBONS = ((0.93, 0.62, 0.20), (0.16, 0.60, 0.62), (0.58, 0.40, 0.78), (0.38, 0.66, 0.30), (0.85, 0.42, 0.60),
           (0.50, 0.50, 0.55))


def colour_of(kind: str) -> str:
    """The colour of a contact's line, as a token of the palette of the pictures (:func:`figure.paint`)."""
    return f"@pic:{kind}@"


#: A contact pointed at: the colour and the dashes of its line, by its kind.
LOOK = {kind: (colour_of(kind), dash) for kind, (_, dash) in KINDS.items()}


def open_side(cx: book.Complex) -> "tuple[np.ndarray | None, float]":
    """The direction the ligand is open to, and the share of its surface that is free in the pocket.

    The direction is the mean of the outward directions of what stays free of the ligand's surface (the
    points of the area calculation). ``None`` where next to nothing stays free: an enclosed ligand.
    """
    reach = radii(cx.elements) + PROBE
    alone, everything = cx.side == 1, np.ones(len(reach), dtype=bool)
    sphere = book._sphere(96)
    free_alone, free_here, towards = 0.0, 0.0, np.zeros(3)
    for i in np.where(alone)[0]:
        p = cx.xyz[i] + reach[i] * sphere
        own = sight._free(p, i, cx.xyz, reach, alone)
        here = own & sight._free(p, i, cx.xyz, reach, everything)
        share = 4.0 * np.pi * reach[i] ** 2 / len(sphere)
        free_alone += share * own.sum()
        free_here += share * here.sum()
        towards += share * sphere[here].sum(axis=0)
    exposed = free_here / max(free_alone, 1e-9)
    if exposed < OPEN or np.linalg.norm(towards) < 1e-6:
        return None, exposed
    return towards / np.linalg.norm(towards), exposed


def seen_from(cx: book.Complex, towards: np.ndarray) -> float:
    """The share of what the ligand covers on the protein that is seen from that side, uncut."""
    return sight.page(cx, 0, towards=towards).seen


def _names(cx: book.Complex, view: np.ndarray, mine, px, box, size: float = 9.5, fills=None, residues: bool = False):
    """Marks for these residues of the protein, each beside its residue and not on it: off the atoms
    of its residue and off its contacts, which appear under it when it is pointed at, off the ligand,
    and off the other marks (:func:`openbook.beside`); a hairline leads from a mark to the nearest atom
    of its residue. ``fills`` gives a residue (by its index) the colour of its mark; without it a mark
    is white. With every name go the atoms of its residue and all its contacts, drawn when it is
    pointed at (:func:`openbook.under`); with ``residues`` the atoms are there all the time, faintly."""
    half_w = np.array([len(cx.residues[i].label) * size * 0.29 + 4.0 for i in mine])
    half_h = size * 0.5 + 3.0
    want = np.array([px(view[cx.residues[i].near][:, :2].mean(axis=0)) for i in mine]).reshape(-1, 2)
    ligand = cx.side == 1
    lig_points = openbook.licorice_points(cx, ligand, view, px)
    lig_at = lig_points[:int(ligand.sum())]
    middle = lig_at.mean(axis=0) if len(lig_at) else want.mean(axis=0)
    drawn, own = zip(*[openbook.own_points(cx, i, view, px, LOOK) for i in mine]) if mine else ((), ())
    pos = openbook.beside(want, half_w, half_h, list(own), lig_points, box, middle)
    out = []
    for n, i in enumerate(mine):
        r, q = cx.residues[i], pos[n]
        lead = openbook.hairline(q, half_w[n], half_h, drawn[n] if len(drawn[n]) else want[n][None, :])
        made = sorted({KINDS[c.kind][0] for c in cx.contacts if c.a == i and c.kind in KINDS})
        out.append(openbook.mark(r, q, half_w[n], half_h, np.ones(3) if fills is None else fills.get(i, np.ones(3)),
                                 size, f"{r.label} (chain {r.chain}): {', '.join(made) or 'atoms within 4 Å'}; "
                                 f"{r.buried:.0f} Å² covered", opacity="0.86" if fills is None else "1", lead=lead,
                                 extra=openbook.under(cx, i, view, px, LOOK, residues)))
    return out


def panels(cx: book.Complex, colour: str = "area", residues: bool = False) -> openbook.Sketch:
    """The three panels for a ligand loaded with :func:`book.load_ligand`."""
    metric = openbook.metric_of(cx, openbook._one_of(colour, COLOURS, "colour"), openbook.PICTURES.get())
    colours = openbook.atom_colours(cx, metric)
    protein, ligand = cx.side == 0, cx.side == 1
    shut = cx.closed()
    lower = np.stack([-shut[:, 2], shut[:, 1], shut[:, 0]], axis=1)
    upper = np.stack([shut[:, 2], shut[:, 1], -shut[:, 0]], axis=1)
    shown = [i for i in cx.at_interface(0) if any(c.a == i and c.kind in KINDS for c in cx.contacts)]
    spots = np.array([lower[cx.residues[i].near][:, :2].mean(axis=0) for i in cx.at_interface(0)]
                     + [lower[ligand][:, :2].min(axis=0), lower[ligand][:, :2].max(axis=0)])
    margin, gap, head = 6.0, 22.0, 30.0
    x0, x1 = spots[:, 0].min() - margin, spots[:, 0].max() + margin
    y0, y1 = spots[:, 1].min() - margin, spots[:, 1].max() + margin
    scale = min(13.0, (940.0 - 2.0 * gap) / 3.0 / (x1 - x0))      # three panels side by side on the page
    elements = [e for e, k in zip(cx.elements, ligand) if k]
    below = {i: float(shut[cx.residues[i].near, 0].mean()) <= 0.0 for i in cx.at_interface(0)}
    a_name, b_name = html.escape(cx.names[0]), html.escape(cx.names[1])
    parts, origin = [], 0.0

    # a: from the open side, uncut. An enclosed ligand has none: it is then looked at along the cut's normal.
    towards, exposed = open_side(cx)
    said = "from its most open side" if towards is not None else "no side is open: seen across the plane of the cut"
    z = towards if towards is not None else cx.axes[0]
    up = cx.axes[1] - (cx.axes[1] @ z) * z
    if np.linalg.norm(up) < 0.3:
        up = cx.axes[2] - (cx.axes[2] @ z) * z
    up /= np.linalg.norm(up)
    front = (cx.xyz - cx.xyz[ligand].mean(axis=0)) @ np.stack([np.cross(up, z), up, z]).T
    half_w, half_h = (x1 - x0) / 2.0, (y1 - y0) / 2.0
    src, w, h, _ = openbook.picture(front, cx, colours, (-half_w, half_w, -half_h, half_h), scale, which=protein, fade=2.0,
                                    licorice=openbook.surface.sticks(front[ligand], elements, openbook.CARBON))
    parts.append(openbook.heading(origin, 14, "a", said))
    parts.append(f'<image href="{src}" x="{origin:.1f}" y="{head}" width="{w}" height="{h}"><title>{b_name} in '
                 f'{a_name}: {100 * exposed:.0f} % of its surface is free</title></image>')
    origin += w + gap

    for view, bounds, low, words, letter in (
            (lower, (x0, x1, y0, y1), True, "cut along the ligand's plane: one half, from the cut", "b"),
            (upper, (-x1, -x0, y0, y1), False, "the other half (the page is turned over)", "c")):
        src, w, h, _ = openbook.picture(view, cx, colours, bounds, scale, which=protein, fade=2.0,
                                        licorice=openbook.surface.sticks(view[ligand], elements, openbook.CARBON), cut=0.0)

        def px(q, bounds=bounds, origin=origin) -> np.ndarray:
            return np.array([origin + (q[0] - bounds[0]) * scale, head + (bounds[3] - q[1]) * scale])

        parts.append(openbook.heading(origin, 14, letter, words))
        parts.append(f'<image href="{src}" x="{origin:.1f}" y="{head}" width="{w}" height="{h}"/>')
        for c in cx.contacts:
            if c.kind not in KINDS or below.get(c.a) != low:
                continue
            a_key, b_key = cx.residues[c.a].key, cx.residues[c.b].key
            if c.kind not in LINED or not c.atoms_a or not c.atoms_b:
                parts.append(f'<path class="link" data-a="{a_key}" data-b="{b_key}" d="M 0 0" stroke="none"/>')
                continue
            pa, pb = px(view[list(c.atoms_a)].mean(axis=0)), px(view[list(c.atoms_b)].mean(axis=0))
            stroke, dash = colour_of(c.kind), KINDS[c.kind][1]
            parts.append(
                f'<line x1="{pa[0]:.1f}" y1="{pa[1]:.1f}" x2="{pb[0]:.1f}" y2="{pb[1]:.1f}" stroke="{openbook.PIC_GROUND}" '
                f'stroke-opacity="0.8" stroke-width="3.4" stroke-linecap="round"/>'
                f'<line class="link" data-a="{a_key}" data-b="{b_key}" x1="{pa[0]:.1f}" y1="{pa[1]:.1f}" '
                f'x2="{pb[0]:.1f}" y2="{pb[1]:.1f}" stroke="{stroke}" stroke-width="1.5" '
                f'stroke-dasharray="{dash or "none"}"><title>{cx.residues[c.a].label}: {KINDS[c.kind][0]}, '
                f'{c.distance:.1f} Å</title></line>'
                f'<circle cx="{pa[0]:.1f}" cy="{pa[1]:.1f}" r="2.4" fill="{stroke}" stroke="{openbook.PIC_GROUND}" stroke-width="0.9"/>')
        parts += _names(cx, view, [i for i in shown if below[i] == low], px,
                        (origin + 2, head + 2, origin + w - 2, head + h - 2), residues=residues)
        origin += w + gap

    width = origin - gap
    height = head + int(round((y1 - y0) * scale)) + 88.0
    key, x = metric.key(0, height - 62)
    present = [k for k in KINDS if any(c.kind == k for c in cx.contacts)]
    for kind in present:
        label, dash = KINDS[kind]
        x += 18
        d = f' stroke-dasharray="{dash}"' if dash else ""
        if kind in LINED:
            key += f'<line x1="{x}" y1="{height - 56}" x2="{x + 22}" y2="{height - 56}" stroke="{colour_of(kind)}" stroke-width="1.5"{d}/>'
            key += openbook.text(x + 28, height - 53, label, 9.5, openbook.PAGE_QUIET)
            x += 28 + 5.3 * len(label)
        else:
            key += openbook.text(x, height - 53, f"{label}: a name, no line", 9.5, openbook.PAGE_QUIET)
            x += 5.3 * (len(label) + 16)
    carbon = openbook.as_hex(np.array(openbook.CARBON))
    key += (f'<line x1="0" y1="{height - 24}" x2="22" y2="{height - 24}" stroke="{carbon}" stroke-width="4.5" '
            f'stroke-linecap="round"/>'
            + openbook.text(28, height - 21, f"atoms of {b_name} (carbon; nitrogen blue, oxygen red, sulfur yellow); pale: "
                                             f"behind the protein; hatched: where the protein is cut through", 9.5,
                            openbook.PAGE_QUIET)
            + f'<line x1="0" y1="{height - 6}" x2="22" y2="{height - 6}" stroke="{openbook.STICK}" stroke-width="2.2" '
              f'stroke-linecap="round"/>'
            + openbook.text(28, height - 3, ("atoms of a residue that makes a contact, faint; " if residues else "")
                            + "pointing at a name shows its residue's atoms and every contact it makes, from atom "
                              "to atom", 9.5, openbook.PAGE_QUIET))
    bar = (f'<line x1="{width - 10 * scale:.1f}" y1="{height - 70}" x2="{width:.1f}" y2="{height - 70}" '
           f'stroke="{openbook.PAGE_INK}" stroke-width="1.2"/>'
           + openbook.text(width, height - 74, "10 Å", 9.5, openbook.PAGE_QUIET, "end"))
    svg = (f'<svg class="book" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width:.0f} {height:.0f}" '
           f'width="{width:.0f}" font-family="{openbook.FONT}">' + "".join(parts) + key + bar + "</svg>")
    across = sight.page(cx, 0)
    facts: "dict[str, Any]" = {"names": list(cx.names), "pocket": len(cx.at_interface(0)), "named": len(shown),
             "free": round(exposed, 3), "open_side": towards is not None,
             "seen_open_side": round(seen_from(cx, towards), 2) if towards is not None else None,
             "seen_across": round(across.seen, 2), "seen_cut": round(sight.seen_cut(cx, 0), 2),
             "kinds": {k: sum(1 for c in cx.contacts if c.kind == k) for k in present}}
    where = (f"from its most open side {100 * facts['seen_open_side']:.0f} %" if towards is not None
             else "it has no open side to look from")
    facts["said"] = (f"{100 * (1 - exposed):.0f} % of the surface of {cx.names[1]} is covered. Of what it covers on "
                     f"the protein, a look across the plane shows {100 * facts['seen_across']:.0f} %, {where}, and "
                     f"the two halves of the cut together {100 * facts['seen_cut']:.0f} %. {len(shown)} of the "
                     f"{facts['pocket']} residues at the pocket make a contact of the diagram and are named.")
    return openbook.Sketch(svg, "a pocket, cut and opened", facts)


def figure(diagram: Diagram, style: str = "detailed", colour: str = "area", residues: bool = False,
           effort: str = "full", theme: Any = "light", colors: str = "standard", interactive: bool = True
           ) -> openbook.Sketch:
    """A ligand's diagram as the library draws it, and its pocket in three dimensions under it.

    ``diagram`` is a ``bindview.Diagram`` made from a structure. ``style`` is that of the diagram on top
    (``"detailed"``, ``"schematic"``). ``colour`` is what the pocket is coloured by in the panels:
    ``"area"`` (what the ligand covers of a residue), ``"class"`` (the kind of residue), ``"contacts"``,
    or ``"plddt"`` for a model that states it. ``residues`` draws the residues that make a contact
    into the two halves, faintly, as thin sticks: the side chain, and the backbone where it is the
    backbone that makes the contact. A residue pointed at in the diagram is marked in the panels and
    the other way round, by a style sheet in the figure, and whichever way it is pointed at, its
    atoms and every contact it makes are then drawn in full. The page around the figure can do the same,
    with ``data-active="712"`` on its root. ``effort`` is the diagram's (``"quick"``: one that is too
    crowded is given up early), and so are ``theme`` and ``colors``. Without ``interactive`` nothing answers
    the pointer.
    """
    openbook._one_of(style, STYLES, "style")
    cx = book.load_ligand(diagram, ("the protein", diagram.name or "the ligand"))
    under = panels(cx, colour, residues)
    flat = diagram.render(style=style, theme=theme, colors=colors, interactive=interactive, effort=effort)
    w2, h2 = openbook.size_of(under.svg)
    parts, top = [], 0.0
    if flat.svg is not None:
        m = re.match(r'<svg ([^>]*?)width="([0-9.]+)" height="([0-9.]+)"', flat.svg)
        assert m, "a figure of the library without a size"
        w1, h1 = float(m.group(2)), float(m.group(3))
        k = min(1.0, w2 / w1)                                    # never wider than the panels under it
        parts.append(flat.svg.replace(m.group(0), f'<svg x="{(w2 - w1 * k) / 2.0:.1f}" y="0" {m.group(1)}'
                                                  f'width="{w1 * k:.1f}" height="{h1 * k:.1f}"', 1))
        top = h1 * k + 14.0
    parts.append(openbook.nest(openbook.numbered(under.svg, cx.residues), 0, top))
    # The diagram and the panels answer each other: what is pointed at (or kept) in one steps the rest of
    # the other back. A rule for each residue of the pocket, in the scope of this one figure.
    names = {f"{r.chain}:{r.name}{r.number}{r.icode}": r.key for r in cx.residues if r.side == 0 and len(r.near)}
    scope = "svg.pk-" + hashlib.sha1(json.dumps([cx.names[1], sorted(names)]).encode()).hexdigest()[:8]
    rules = f"<style>{openbook.tied(scope, names, True)}</style>" if interactive else ""
    svg = (f'<svg class="book pocket {scope[4:]}" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w2:.0f} '
           f'{top + h2:.0f}" width="{w2:.0f}" font-family="{openbook.FONT}">{rules}'
           + "".join(parts) + "</svg>")
    facts = dict(under.facts, style=style, diagram=flat.status)
    return openbook.Sketch(svg, "a pocket in three dimensions", facts, warnings=list(flat.warnings))

