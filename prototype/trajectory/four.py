"""Four depictions of an ensemble, which the views of the earlier rounds come down to. To look at and to point at.

    movement(d)          the diagram of all frames, a halo on every ligand atom for how much it moves
    rows(d, st)          the diagram and, beside it, a row for each contact: its share of the frames, a strip against
                         time or against a number given for every frame, and the spread of its distance
    groups(d, st)        a diagram for each group of frames; the groups are given, or are the poses
    switch(d, st)        the same as one diagram: pointing at a group shows the shares of its frames
    played(d, st)        the diagram played through the frames; the strip under it shows the stretch pointed at

Each returns (svg, width, height) and is one file. The pointing is done as ``bindview.interactive`` does it in the
package: by rules with ``:has()``, ``:hover`` and ``:focus`` in a style sheet inside the file, and no script. A
browser that shows the file as a document or as part of a page follows them; an ``<img>``, a PDF or a drawing
program shows the figure as it is. What can be pointed at can be clicked too, and then stays until a click
elsewhere.

Nothing here says what a state is: ``st`` is any sorting of the frames into groups (``views.States``).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import more  # noqa: E402
import views  # noqa: E402
from views import CUT, GROUND, INK, QUIET, RULE, STATE_SHADES, Data, States, colour, line, rect, text  # noqa: E402

from bindview.textmetrics import text_width  # noqa: E402

FAINT = 0.12                        # what is left of a contact or a residue that steps back
PALE = 0.3                          # and of a row
AT = ":is(:hover,:focus)"
MADE = ":is(.interaction,.contact)"   # what the library draws for a contact: a line, or the strokes of a hydrophobic one
A_CONTACT = r'<g class="(?:interaction|contact) [^>]*>'


# ------------------------------------------------------------------------------------------------- the pointing
def tagged(d: Data, svg: str, residues: "dict | None" = None) -> tuple:
    """A figure of the library, its contacts and residues named for a style sheet: a contact is ``c<k>``, ``k`` its
    row of the tables, and ``q<j>`` with the residue it is with; a residue is ``q<j>`` and can take the focus.
    Returns the figure, {k: j} of the contacts it draws, and {the residue as the figure says it: j}."""
    residues = {} if residues is None else residues
    contacts: dict = {}

    def contact(m: "re.Match") -> str:
        tag = m.group(0)
        k = more._contact_of(d, tag)
        who = re.search(r'data-residue="([^"]*)"', tag)
        j = residues.setdefault(who.group(1), len(residues)) if who else None
        if k is not None:
            contacts[k] = j
        names = (f" c{k}" if k is not None else "") + (f" q{j}" if j is not None else "")
        return re.sub(r'class="(interaction|contact)', lambda c: c.group(0) + names, tag, count=1)

    def residue(m: "re.Match") -> str:
        tag = m.group(0)
        j = residues.setdefault(re.search(r'data-residue="([^"]*)"', tag).group(1), len(residues))
        return tag.replace('class="residue"', f'class="residue q{j}" tabindex="0"', 1)

    svg = re.sub(A_CONTACT, contact, svg)
    svg = re.sub(r'<g class="residue"[^>]*data-residue="[^"]*"[^>]*>', residue, svg)
    return svg, contacts, residues


def reachable(svg: str) -> str:
    """The figure with an unseen wide line over every line of a contact, drawn after the residues: a thin dashed
    line is hard to point at, and where a residue lies over it the residue would answer."""
    over = []
    for m in re.finditer(r'<g class="(?:interaction|contact) (c\d+) [^>]*>(.*?)</g>', svg, re.S):
        over += [f'<line class="reach {m.group(1)}" x1="{a}" y1="{b}" x2="{c}" y2="{e}" stroke="#000000" stroke-opacity="0" '
                 'stroke-width="7" stroke-linecap="round" pointer-events="stroke"/>'
                 for a, b, c, e in re.findall(r'<line x1="([^"]*)" y1="([^"]*)" x2="([^"]*)" y2="([^"]*)"', m.group(2))]
    at = svg.find('<g class="residues">')
    if at < 0 or not over:
        return svg
    depth, end = 0, len(svg)
    for m in re.finditer(r"<g\b|</g>", svg[at:]):
        depth += -1 if m.group(0) == "</g>" else 1
        if depth == 0:
            end = at + m.end()
            break
    return svg[:end] + '<g class="over">' + "".join(over) + "</g>" + svg[end:]


def live(svg: str, name: str, rules: list) -> str:
    """The figure with a class on its root and the rules in a style sheet of its own."""
    root, rest = svg.split(">", 1)
    return f'{root} class="{name}"><style>{"".join(rules)}</style>{rest}'


def residue_rules(root: str, residues: dict) -> list:
    """Pointing at a residue keeps it, its contacts and its rows, wherever in the figure they are drawn."""
    rules = [f"{root} .residue{{cursor:pointer;pointer-events:bounding-box}}{root} .residue:focus{{outline:none}}",
             f"{root}:has(.residue{AT}) :is(.residue,.interaction,.contact){{opacity:{FAINT}}}",
             f"{root}:has(.residue{AT}) .row{{opacity:{PALE}}}"]
    rules += [f"{root}:has(.residue.q{j}{AT}) .q{j}:is(.residue,.interaction,.contact,.row){{opacity:1}}" for j in residues.values()]
    return rules


def fullest(d: Data) -> int:
    """The frame that makes the most of the contacts of a figure: drawn where every contact should have a line."""
    shown = d.rows()
    return int(np.argmax(d.made[:, shown].sum(axis=1) + 1e-3 * np.where(d.made, d.occ, 1 - d.occ).sum(axis=1)))


def strength(share: np.ndarray) -> np.ndarray:
    """How strong a line is drawn for a share of the frames, in steps a style sheet can list."""
    return np.round((0.05 + 0.95 * share) * 20) / 20


def chosen(root: str, one: str, any_: str) -> tuple:
    """The two cases in which ``one`` is the thing chosen, as what a rule begins with: it is pointed at, or it has
    the focus while nothing of its kind (``any_``) is pointed at. So what was clicked gives way to what is under
    the pointer, and comes back after it."""
    return f"{root}:has({one}:hover)", f"{root}:not(:has({any_}:hover)):has({one}:focus)"


def by_value(under: tuple, values: dict) -> list:
    """One rule for each strength: the contacts {k: strength} that have it in any of the cases ``under``."""
    same: dict = {}
    for k, v in values.items():
        same.setdefault(float(v), []).append(k)
    return [",".join(f"{u} :is({','.join(f'.c{k}' for k in ks)})" for u in under) + f"{{opacity:{v:g}}}" for v, ks in sorted(same.items())]


# ------------------------------------------------------------------------------------ 1. the diagram, with movement
def movement(d: Data, every: int = 1, which: "np.ndarray | None" = None, of: str = "") -> tuple:
    """``views.mobility``: the library's diagram of the frames, every contact as strong as the share of them that
    make it, a halo on every ligand atom as wide as the atom moves. Pointing at a residue keeps it and its contacts."""
    svg, w, h = views.mobility(d, every, which, of)
    svg, _, residues = tagged(d, svg)
    return live(svg, "f1", residue_rules(".f1", residues)), w, h


# ----------------------------------------------------------------------------------------------- 2. contact rows
def spark(v: np.ndarray, kind: str, x: float, y: float, w: float, h: float, lo: float = 2.0, hi: float = 9.0) -> list:
    """How a contact's distance is spread over the frames, between ``lo`` and ``hi`` angstrom; the tick is the largest
    distance at which the contact counts, the bar at the right the share of the frames that are farther than ``hi``."""
    nb = 28
    hist, _ = np.histogram(np.clip(v, lo, hi - 1e-6)[v < hi], bins=nb, range=(lo, hi))
    top = max(int(hist.max()), 1)
    col = colour(kind)
    pts = [f"{x:.1f},{y + h:.1f}"]
    for b, n in enumerate(hist):
        up = h * n / top
        pts += [f"{x + b * w / nb:.1f},{y + h - up:.1f}", f"{x + (b + 1) * w / nb:.1f},{y + h - up:.1f}"]
    pts.append(f"{x + w:.1f},{y + h:.1f}")
    out = [f'<polygon points="{" ".join(pts)}" fill="{col}" fill-opacity="0.55" stroke="{col}" stroke-width="0.5"/>',
           line(x, y + h, x + w, y + h, RULE, 0.6)]
    cut = CUT.get(kind)
    if cut is not None:
        out.append(line(x + (cut - lo) / (hi - lo) * w, y - 1, x + (cut - lo) / (hi - lo) * w, y + h + 1, INK, 0.8))
    beyond = float((v >= hi).mean())
    out += [rect(x + w + 5, y + h - h * beyond, 6, h * beyond + 0.01, col, 0.55), line(x + w + 4, y + h, x + w + 12, y + h, RULE, 0.6)]
    return out


def rows(d: Data, st: "States | None" = None, bins: int = 210, order: "np.ndarray | None" = None, said: str = "",
         unit: str = "", low: "float | None" = None, high: "float | None" = None, scale: float = 0.85) -> tuple:
    """The diagram of all frames and a row for each of its contacts. A strip is as dark as the share of a stretch's
    frames that make the contact: a stretch of time, or, with ``order``, of a number that is given for every frame
    (``said``: what it is; ``unit``; ``low`` and ``high``: its ends). ``st``: groups of the frames, as rows on top.
    Pointing at a row keeps its contact in the diagram, and pointing at a contact or a residue keeps its rows."""
    shown = d.rows()
    res, _ = views.frame_diagram(d, fullest(d), None, caption=False, burial=False, legend=False, on_unreadable="render")
    body, w, h = views.inner(res.svg)
    body, contacts, residues = tagged(d, body)
    body = reachable(body)
    of_residue = {}
    for who, j in residues.items():                           # "A:A8": the chain, and the number at the end of the name
        chain, _, name = who.partition(":")
        of_residue[(chain, "".join(re.findall(r"-?\d+", name)[-1:]))] = j

    if order is None:
        which = np.minimum((np.arange(d.n) * bins) // d.n, bins - 1)
        along = (f"a cell of a strip is {d.n / bins * d.step_ns:.0f} ns" + (f", {d.n_runs} trajectories one after the other" if d.n_runs > 1 else "")) \
            if d.ordered else "a cell of a strip is some frames, in the order they were given"
    else:
        low = float(np.min(order)) if low is None else low
        high = float(np.max(order)) if high is None else high
        which = np.clip(((order - low) / (high - low) * bins).astype(int), 0, bins - 1)
        along = f"the frames are sorted by {said}, a cell of a strip is {(high - low) / bins:.2g} {unit} of it"
    per = np.bincount(which, minlength=bins)
    full = np.maximum(per, 1)

    top = 56.0
    x0 = 18.0 + w * scale + 28.0
    xs = x0 + max(text_width(d.label(k), 10.0) for k in shown) + 18.0
    cell = 2.0
    sw = cell * bins
    xo, xd, dw = xs + sw + 8.0, xs + sw + 80.0, 84.0
    out = views.head(d, "its contacts, frame by frame",
                     f"the diagram of the {d.n:,} {d.of}, drawn on the one that makes the most contacts; {along}, as dark as the share "
                     "of its frames that make the contact")
    out.append(f'<g transform="translate(18 {top}) scale({scale:g})">{body}</g>')

    def empty(y: float, tall: float) -> list:                 # stretches that no frame is in
        return [rect(xs + b * cell, y, cell + 0.3, tall, "#ffffff") for b in np.flatnonzero(per == 0)]

    y = top + 6.0
    if order is not None:
        out += [text(xs - 8, y + 8.5, "frames", 10, QUIET, "end"), rect(xs, y, sw, 10, GROUND)]
        out += views.runs(per / per.max(), xs, y, cell, 10, "#475569")
        y += 14
    if st is not None and len(st.names) > 1:
        for i, name in enumerate(st.names):
            out += [text(xs - 8, y + 8.5, name, 10, anchor="end", bold=True), rect(xs, y, sw, 10, GROUND)]
            share = np.bincount(which, weights=(st.of_frame == i).astype(float), minlength=bins) / full
            out += views.runs(share, xs, y, cell, 10, STATE_SHADES[i % len(STATE_SHADES)]) + empty(y, 10)
            out.append(text(xo, y + 8.5, f"{100 * st.share[i]:.0f} %", 9.5, QUIET))
            y += 13
        y += 6
    out += [text(xo, y + 4, "share", 9, QUIET), text(xd, y + 4, "distance", 9, QUIET)]
    y += 10
    first = y
    occ = d.occ
    for k in shown:
        c = d.contacts[k]
        j = contacts.get(k, of_residue.get((c["chain"], str(c["number"]))))
        name = views.name_cell(d, k, xs - 8, y + 9.5)
        if k not in contacts:                                 # a contact the frame drawn does not make: no line to keep
            name[0] = name[0].replace('fill="', 'fill="#ffffff" stroke-width="1.1" stroke="', 1)
        share = np.bincount(which, weights=d.made[:, k].astype(float), minlength=bins) / full
        row = [f'<rect class="hit" x="{x0 - 4:.1f}" y="{y - 1.5:.1f}" width="{xd + dw + 18 - x0:.1f}" height="14" fill="{INK}" fill-opacity="0"/>',
               *name, rect(xs, y, sw, 11, GROUND), *views.runs(share, xs, y, cell, 11, colour(c["kind"])), *empty(y, 11),
               text(xo, y + 9.5, f"{100 * occ[k]:.0f} %", 9.5, QUIET), *spark(d.every[:, k], c["kind"], xd, y + 0.5, dw, 10.0)]
        out.append(f'<g class="row r{k}' + (f" q{j}" if j is not None else "") + f'" tabindex="0">{"".join(row)}</g>')
        y += 14
    if order is None and d.n_runs > 1:                        # where one trajectory ends and the next begins
        out += [line(xs + a / d.n * sw, top + 4, xs + a / d.n * sw, y, "#ffffff", 1.4) for a in views.run_starts(d)[1:]]
    if order is None and d.ordered:
        out += views.time_axis(d, xs, y + 3, sw)
    elif order is not None:
        out.append(line(xs, y + 3, xs + sw, y + 3, RULE))
        step = next(s for s in (0.5, 1.0, 2.0, 5.0, 10.0, 20.0) if (high - low) / s <= 8)
        tick = np.ceil(low / step - 1e-9) * step
        while tick <= high + 1e-9:
            px = xs + (tick - low) / (high - low) * sw
            out += [line(px, y + 3, px, y + 7, RULE), text(px, y + 18, f"{tick + 0.0:g}", 9, QUIET, "middle")]
            tick += step
        out.append(text(xs + sw / 2, y + 31, f"{said}, {unit}" if unit else said, 9, QUIET, "middle", italic=True))
    out += [line(xd, y + 3, xd, y + 7, RULE), line(xd + dw, y + 3, xd + dw, y + 7, RULE), text(xd, y + 18, "2", 9, QUIET, "middle"),
            text(xd + dw, y + 18, "9 Å", 9, QUIET, "middle")]
    foot = max(y + (46 if order is not None else 34), top + h * scale + 8)
    notes = ["Point at a row, at a line of the diagram or at a residue: what belongs to it stays, the rest steps back. A click keeps it.",
             "Distance: how it is spread over all frames; the tick is the largest at which the contact counts, the bar the share "
             "farther than 9 Å. An open dot: no line in the frame drawn."]
    for n, s in enumerate(notes):
        out.append(text(18, foot + 12 * n, s, 9.5, QUIET))

    R = ".f2"
    rules = [f"{R} :is(.row,.residue,.reach){{cursor:pointer}}{R} :is(.row,.residue):focus{{outline:none}}",
             f"{R} .row{AT} .hit{{fill-opacity:.07}}",
             f"{R}:has(.row{AT}) :is(.interaction,.contact,.residue){{opacity:{FAINT}}}",
             f"{R}:has(.row{AT}) .row{{opacity:{PALE}}}",
             f"{R}:has(.row{AT}) .row{AT}{{opacity:1}}",
             f"{R}:has(:is(.interaction,.contact,.reach):hover) :is(.interaction,.contact,.residue){{opacity:{FAINT}}}",
             f"{R}:has(:is(.interaction,.contact,.reach):hover) .row{{opacity:{PALE}}}"]
    for k, j in contacts.items():
        rules += [f"{R}:has(.r{k}{AT}) :is(.c{k},.residue.q{j}){{opacity:1}}",
                  f"{R}:has(.c{k}:hover) :is(.c{k},.r{k},.residue.q{j}){{opacity:1}}"]
    rules += residue_rules(R, residues)
    wide = max(xd + dw + 30, 36 + max(text_width(s, 9.5) for s in notes))
    return live(views.page(wide, foot + 12 * len(notes) + 4, out)[0], "f2", rules), wide, foot + 12 * len(notes) + 4


# ------------------------------------------------------------------------------------ 3. a diagram for each group
def groups(d: Data, st: States, by: str = "") -> tuple:
    """``views.states``: a diagram for each group of frames, drawn on the frame typical of it. Pointing at a residue
    in one diagram keeps it and its contacts in all of them."""
    svg, w, h = views.states(d, st, by=by)
    svg, _, residues = tagged(d, svg)
    return live(svg, "f3", residue_rules(".f3", residues)), w, h


def switch(d: Data, st: States) -> tuple:
    """One diagram for all groups, drawn on the frame that makes the most contacts: every line as strong as the share
    of the frames that make its contact, of all frames or, while a group is pointed at, of that group's."""
    shown = d.rows()
    res = more.plain_diagram(d, fullest(d), caption=False, burial=False, legend=False, on_unreadable="render")
    body, w, h = views.inner(res.svg)
    body, contacts, _ = tagged(d, body)
    parts = [("all", f"all {d.of}", np.ones(d.n, dtype=bool), "#475569")]
    parts += [(f"{i}", name, st.of_frame == i, STATE_SHADES[i % len(STATE_SHADES)]) for i, name in enumerate(st.names)]
    occ = {key: d.made[mask].mean(axis=0) for key, _, mask, _ in parts}
    base = strength(occ["all"])
    body = re.sub(A_CONTACT, lambda m: (m.group(0)[:-1] + f' opacity="{base[k]:g}">')
                  if (k := more._contact_of(d, m.group(0))) is not None else m.group(0), body)

    out = views.head(d, "one diagram for every group of its frames",
                     "a line is as strong as the share of the frames that make its contact: of all frames, or of the group pointed at")
    x, y = 18.0, 54.0
    for key, name, mask, shade in parts:
        words = f"{name}  {100 * mask.mean():.0f} %"
        wide = text_width(words, 10.5) + 34
        out.append(f'<g class="chip g{key}" tabindex="0"><rect class="pill" x="{x:.1f}" y="{y:.1f}" width="{wide:.1f}" height="20" rx="10" '
                   f'fill="#ffffff" stroke="{RULE}"/><rect x="{x + 8:.1f}" y="{y + 5:.1f}" width="10" height="10" rx="2" fill="{shade}"/>'
                   + text(x + 24, y + 14, words, 10.5) + "</g>")
        x += wide + 8
    chips = x
    top = y + 34
    out.append(f'<g transform="translate(18 {top})">{body}</g>')
    x0 = 18.0 + w + 26.0
    xb = x0 + max(text_width(d.label(k), 10.0) for k in shown) + 18.0
    bw = 120.0
    yy = top + 16.0
    out.append(text(xb, yy - 6, "share of the frames", 9, QUIET))
    for k in shown:
        name = views.name_cell(d, k, xb - 8, yy + 9.5)
        if k not in contacts:
            name[0] = name[0].replace('fill="', 'fill="#ffffff" stroke-width="1.1" stroke="', 1)
        out += [*name, rect(xb, yy, bw, 11, GROUND)]
        for key, _, _, _ in parts:
            v = float(occ[key][k])
            out.append(f'<g class="bar b{key}">' + rect(xb, yy, bw * v, 11, colour(d.contacts[k]["kind"]))
                       + text(xb + bw + 8, yy + 9.5, f"{100 * v:.0f} %", 9.5, QUIET) + "</g>")
        yy += 14
    foot = max(yy + 10, top + h + 8)
    notes = ["Point at a group: the lines and the bars are its frames'. A click keeps it. Every group is drawn on one structure,",
             "so the ligand does not move; a diagram for each group shows each on a frame of its own."]
    for n, s in enumerate(notes):
        out.append(text(18, foot + 12 * n, s, 9.5, QUIET))

    R = ".f3s"
    rules = [f"{R} .chip{{cursor:pointer}}{R} .chip:focus{{outline:none}}{R} .chip{AT} .pill{{stroke:{INK};stroke-width:1.3}}",
             f"{R} .bar{{display:none}}{R}:not(:has(.chip{AT})) .bar.ball{{display:inline}}"]
    for key, _, _, _ in parts:
        under = chosen(R, f".chip.g{key}", ".chip")
        rules.append(",".join(f"{u} .bar.b{key}" for u in under) + "{display:inline}")
        rules += by_value(under, {k: strength(occ[key])[k] for k in contacts})
    wide = max(xb + bw + 56, chips + 10, 36 + max(text_width(s, 9.5) for s in notes))
    return live(views.page(wide, foot + 12 * len(notes) + 4, out)[0], "f3s", rules), wide, foot + 12 * len(notes) + 4


# ------------------------------------------------------------------------------- 4. the diagram, played through
def played(d: Data, st: States, bins: int = 100, seconds: float = 24.0) -> tuple:
    """The diagram with every line as strong as the share of a stretch of the frames that makes its contact, stretch
    after stretch (``more.playing``, here as an animation of the style sheet). It plays by itself, stops while
    "stop" is pointed at or after a click on it, and shows the stretch that is pointed at on the strip under it."""
    res = more.plain_diagram(d, fullest(d), caption=False, burial=False, legend=False, on_unreadable="render")
    body, w, h = views.inner(res.svg)
    body, contacts, _ = tagged(d, body)
    which = np.minimum((np.arange(d.n) * bins) // d.n, bins - 1)
    per = np.bincount(which, minlength=bins)
    shares = {k: strength(np.bincount(which, weights=d.made[:, k].astype(float), minlength=bins) / per) for k in contacts}

    out = views.head(d, "the diagram, played through its frames",
                     f"a line is as strong as the share of {d.n // bins} frames that make its contact; it plays in {seconds:g} s "
                     "and shows the stretch pointed at on the strip")
    top = 50.0
    out.append(f'<g transform="translate(18 {top})">{body}</g>')
    left = 80.0
    bw = max(w - 80.0, 420.0)
    y = top + h + 10
    out += views.ribbon(d, st, left, y, bw, bins)
    yb = y + 15 * len(st.names) + 2
    out += views.time_axis(d, left, yb, bw)
    out.append(f'<rect class="cursor" x="{left - 1:.1f}" y="{y - 3:.1f}" width="2" height="{yb - y + 6:.1f}" fill="{INK}"/>')
    starts = views.run_starts(d)
    for b in range(bins):
        f = min(d.n - 1, int((b + 0.5) * d.n / bins))
        when = f"{d.times[f] / 1e6:.2f} µs" if d.n_runs == 1 else \
            f"trajectory {int(d.runs[f]) + 1}, {(f - starts[int(d.runs[f])]) * d.step_ns / 1000:.2f} µs"
        out.append(f'<rect class="t t{b}" x="{left + b * bw / bins:.2f}" y="{y - 3:.1f}" width="{bw / bins + 0.05:.2f}" '
                   f'height="{yb - y + 6:.1f}" fill="{INK}" fill-opacity="0"/>')
        out.append(f'<text class="at a{b}" x="{left:.1f}" y="{yb + 34:.1f}" font-size="10" fill="{INK}" font-weight="bold">{when}</text>')
    out.append(f'<g class="stop" tabindex="0"><rect class="pill" x="{left + bw - 54:.1f}" y="{yb + 22:.1f}" width="54" height="18" rx="9" '
               f'fill="#ffffff" stroke="{RULE}"/><rect x="{left + bw - 44:.1f}" y="{yb + 27:.1f}" width="3" height="8" fill="{INK}"/>'
               f'<rect x="{left + bw - 39:.1f}" y="{yb + 27:.1f}" width="3" height="8" fill="{INK}"/>'
               + text(left + bw - 31, yb + 34.5, "stop", 9.5) + "</g>")
    foot = yb + 56
    out.append(text(18, foot, "Every stretch is drawn on one structure, the frame that makes the most contacts; a contact it does not "
                    "make is not in the film.", 9.5, QUIET))

    R = ".f4"
    rules = [f"@keyframes f4cursor{{to{{transform:translateX({bw:.1f}px)}}}}",
             f"{R} .cursor{{animation:f4cursor {seconds:g}s linear infinite}}",
             f"{R} .at{{display:none}}{R} .t:hover{{fill-opacity:.25}}"]
    for k, s in shares.items():
        stops = "".join(f"{100 * b / bins:.4g}%{{opacity:{v:g}}}" for b, v in enumerate([*s, s[0]]))
        rules += [f"@keyframes f4c{k}{{{stops}}}", f"{R} .c{k}{{animation:f4c{k} {seconds:g}s linear infinite}}"]
    rules += [f"{R} .stop{{cursor:pointer}}{R} .stop:focus{{outline:none}}{R} .stop{AT} .pill{{stroke:{INK};stroke-width:1.3}}",
              f"{R}:has(.stop{AT}) :is(.interaction,.contact,.cursor){{animation-play-state:paused}}",
              f"{R}:has(.t:hover) {MADE}{{animation:none}}{R}:has(.t:hover) .cursor{{visibility:hidden}}"]
    for b in range(bins):
        rules.append(f"{R}:has(.t{b}:hover) .a{b}{{display:inline}}")
        rules += by_value((f"{R}:has(.t{b}:hover)",), {k: s[b] for k, s in shares.items()})
    wide = max(w + 36, left + bw + 70, 760.0)
    return live(views.page(wide, foot + 10, out)[0], "f4", rules), wide, foot + 10
