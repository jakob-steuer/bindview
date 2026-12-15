"""Two more depictions of an ensemble, asked for after the four of four.py. To look at and to point at.

    network(d, st)               the groups of frames as discs, the changes between them as arrows; a group pointed
                                 at shows its changes and its diagram
    surface(d, st)               the frames over two axes: the two first components of the contacts' distances, or
                                 two numbers of one's own. What it is made of:
    apart(st, vx, vy)            how well two numbers that are given for every frame tell the groups apart
    best_two(st, vs)             every pair of some numbers by that, the best first
    over(d, st, vx, vy, ...)     the frames over two numbers: −ln of their share in each cell, how each group is
                                 spread along each number, and the diagram of the group pointed at
    components(vs)               the principal components of some numbers
    over_components(d, st, vs)   the frames over the two first of them, and what these are made of
    distances(d)                 the distance of each contact in every frame, as numbers: what the tables hold anyway

As in four.py each returns (svg, width, height), is one file, and answers the pointer by a style sheet alone.
``st`` is any sorting of the frames into groups (``views.States``); a number is a ``variables.Variable``, whoever
measured it. Nothing here is used by bindview.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import many  # noqa: E402
import views  # noqa: E402
from four import AT, FAINT, chosen, live  # noqa: E402
from more import DEPTH, PATIENCE  # noqa: E402
from variables import THIN, Variable, edges_of, ticks  # noqa: E402
from views import GROUND, INK, QUIET, RULE, STATE_SHADES, Data, States, esc, line, rect, span, text  # noqa: E402

from bindview.textmetrics import text_width  # noqa: E402

SHORT = {"away": "distance from its place", "rmsd": "RMSD to the pose", "buried": "buried share", "q": "the pose's contacts",
         "contacts": "contacts made", "hbonds": "H-bonds and salt bridges", "pocket": "the pocket's own RMSD",
         "rg": "radius of gyration", "helix": "helical share"}
STRONG, WEAK = "#475569", "#9aa5b1"


# ------------------------------------------------------------------------------------------- a group, chosen
def shade(i: int) -> str:
    return STATE_SHADES[i % len(STATE_SHADES)]


def short(v: Variable) -> str:
    return SHORT.get(v.key, v.name)


def when(root: str, i: int, what: str, then: str) -> str:
    """A rule for while group ``i`` is the one chosen (``four.chosen``): the one pointed at or, with none pointed
    at, the one that was clicked."""
    return ",".join(f"{case} {what}" for case in chosen(root, f".pick.g{i}", ".pick")) + f"{{{then}}}"


def chips(st: States, x: float, y: float) -> tuple:
    """The groups by name and share, each to be pointed at."""
    out = []
    for i, name in enumerate(st.names):
        words = f"{name}  {100 * st.share[i]:.0f} %"
        wide = text_width(words, 10.5) + 34
        out.append(f'<g class="pick chip g{i}" tabindex="0"><rect class="pill" x="{x:.1f}" y="{y:.1f}" width="{wide:.1f}" height="20" rx="10" '
                   f'fill="#ffffff" stroke="{RULE}"/><rect x="{x + 8:.1f}" y="{y + 5:.1f}" width="10" height="10" rx="2" fill="{shade(i)}"/>'
                   + text(x + 24, y + 14, words, 10.5) + "</g>")
        x += wide + 8
    return out, x


_DRAWN: dict = {}


def diagrams(d: Data, st: States, x: float, y: float, scale: float = 0.62) -> tuple:
    """The library's diagram of a frame typical of each group, all at one place: the style sheet shows one."""
    key = (id(d), id(st))
    if key not in _DRAWN:
        made = []
        for i, name in enumerate(st.names):
            which = st.of_frame == i
            try:
                res, _ = views.frame_diagram(d, d.typical(which), which, of=f"{int(which.sum()):,} {d.of} of {name}", caption=False,
                                             burial=False, legend=False, on_unreadable="render")
                made.append(res.svg)
            except Exception as error:                        # a group whose frames give the library nothing to draw
                print(f"    no diagram of {name}: {type(error).__name__}: {error}", flush=True)
                made.append(None)
        _DRAWN[key] = made
    out, wide, tall = [], 260.0, 0.0
    for i, (name, svg) in enumerate(zip(st.names, _DRAWN[key])):
        words = st.words[i] if i < len(st.words) else ""
        part = [rect(x, y, 260, 3, shade(i)), text(x, y + 16, f"{name}: {100 * st.share[i]:.0f} % of the {d.of}", 10, bold=True),
                text(x, y + 28, f"{words}; drawn on a frame typical of it" if words else "drawn on a frame typical of it", 9, QUIET)]
        if svg is None:
            part.append(text(x, y + 56, "no diagram of these frames", 9.5, QUIET))
        else:
            body, bw, bh = views.place(svg, x, y + 36, scale)
            part.append(body)
            wide, tall = max(wide, bw), max(tall, bh)
        out.append(f'<g class="dia d{i}">' + "".join(part) + "</g>")
    return out, wide, tall + 36


def diagram_rules(root: str, st: States, first: int = 0) -> list:
    """One diagram is shown: that of the group chosen, and of the ``first`` while none is."""
    rules = [f"{root} .dia{{display:none}}{root} .dia.d{first}{{display:inline}}",
             ",".join(f"{case} .dia.d{first}" for case in chosen(root, f".pick:not(.g{first})", ".pick")) + "{display:none}"]
    return rules + [when(root, i, f".dia.d{i}", "display:inline") for i in range(len(st.names)) if i != first]


# ---------------------------------------------------------------------------------- 5. the changes, as a network
def network(d: Data, st: States, ns: float = PATIENCE) -> tuple:
    """``many.network``, to point at: the groups as discs, the area of each its share of the frames, and an arrow
    for the changes from one to another, as wide as they are many. A change counts where the new group then lasts
    ``ns``. Pointing at a group keeps its changes and shows its diagram; pointing at an arrow keeps that change."""
    n = len(st.names)
    moves = many.changes_of(d, st, ns)
    count = np.zeros((n, n), dtype=int)
    wait: dict = {}
    for g, f, a, b in moves:
        count[a, b] += 1
        wait.setdefault((a, b), []).append((f - g - 1) * d.step_ns)
    todo, order = set(range(n)), [int(np.argmax(st.share))]   # around a circle: next the group that changes most with the last
    todo.discard(order[0])
    while todo:
        nxt = max(todo, key=lambda j: (count[order[-1], j] + count[j, order[-1]], st.share[j]))
        order.append(nxt)
        todo.discard(nxt)
    ring = 0.0 if n == 1 else 112.0 if n <= 4 else 146.0
    radius = {s: 10 + 50 * math.sqrt(st.share[s]) for s in range(n)}
    cx, cy = 76.0 + ring + 62.0, 78.0 + ring + 62.0
    pos = {s: (cx + ring * math.sin(2 * math.pi * i / n), cy - ring * math.cos(2 * math.pi * i / n)) for i, s in enumerate(order)}
    out = views.head(d, "its groups and the changes between them",
                     f"a disc's area is a group's share of the {d.n:,} {d.of}; an arrow's width is the number of changes "
                     f"after which the new group lasts {ns:g} ns or more")
    out.append('<defs><marker id="f5head" viewBox="0 0 8 8" refX="6.5" refY="4" markerUnits="userSpaceOnUse" markerWidth="11" '
               f'markerHeight="11" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="{INK}"/></marker></defs>')
    most = max(1, int(count.max()))
    pairs = sorted(((a, b) for a in range(n) for b in range(n) if a != b and count[a, b]), key=lambda ab: (-count[ab], ab))
    for a, b in pairs:
        (xa, ya), (xb, yb) = pos[a], pos[b]
        length = math.hypot(xb - xa, yb - ya) or 1.0
        ux, uy = (xb - xa) / length, (yb - ya) / length
        px, py = -uy, ux                                      # to the right of the way there: there and back apart
        sx, sy = xa + ux * (radius[a] + 3) + px * 7, ya + uy * (radius[a] + 3) + py * 7
        ex, ey = xb - ux * (radius[b] + 7) + px * 7, yb - uy * (radius[b] + 7) + py * 7
        mx, my = (sx + ex) / 2 + px * 16, (sy + ey) / 2 + py * 16
        curve = f"M{sx:.1f} {sy:.1f} Q{mx:.1f} {my:.1f} {ex:.1f} {ey:.1f}"
        said = n <= 4 or count[a, b] >= max(2, 0.1 * most)    # in a crowd only the arrows that count get a number
        part = [f'<path d="{curve}" fill="none" stroke="{INK}" stroke-opacity="{0.75 if said else 0.3}" '
                f'stroke-width="{0.9 + 5.0 * count[a, b] / most:.2f}" marker-end="url(#f5head)"/>',
                f'<path d="{curve}" fill="none" stroke="#000000" stroke-opacity="0" stroke-width="12" pointer-events="stroke"/>']
        if said:
            lx, ly = (sx + 2 * mx + ex) / 4 + px * 7, (sy + 2 * my + ey) / 4 + py * 7
            part += [f'<rect x="{lx - 10:.1f}" y="{ly - 7:.1f}" width="20" height="12" fill="#ffffff" fill-opacity="0.85"/>',
                     text(lx, ly + 3, f"{count[a, b]}", 9.5, INK, "middle", bold=True)]
        out.append(f'<g class="edge e{a}_{b} t{a} t{b}">' + "".join(part) + "</g>")
    for s in range(n):
        x, y = pos[s]
        part = [f'<circle class="disc" cx="{x:.1f}" cy="{y:.1f}" r="{radius[s]:.1f}" fill="{shade(s)}" fill-opacity="0.92"/>']
        if radius[s] >= 30:                                   # room in the disc for the name and the share
            part += [text(x, y - 2, st.names[s], 10.5, "#ffffff", "middle", bold=True),
                     text(x, y + 10, f"{100 * st.share[s]:.0f} %", 9.5, "#ffffff", "middle")]
        else:
            ox, oy = (x - cx, y - cy) if ring else (0.0, 1.0)  # the name outside the ring, away from its middle
            far = math.hypot(ox, oy) or 1.0
            ox, oy = ox / far, oy / far
            anchor = "start" if ox > 0.3 else "end" if ox < -0.3 else "middle"
            part.append(text(x + ox * (radius[s] + 8), y + oy * (radius[s] + 12) + 3, f"{st.names[s]}  {100 * st.share[s]:.0f} %",
                             10, INK, anchor, bold=True))
        out.append(f'<g class="pick node g{s}" tabindex="0">' + "".join(part) + "</g>")
    # the changes as a table, under the discs
    tx, ty = 18.0, cy + ring + 62.0 + 34.0
    cols = (0.0, 168.0, 228.0, 330.0)
    for c, h in zip(cols, ("change", "times", "of the stays that end", "hesitates, median")):
        out.append(text(tx + c, ty, h, 9.5, QUIET))
    out.append(line(tx, ty + 5, tx + 430, ty + 5, RULE))
    ty += 19
    for a, b in pairs[:12]:
        leaves = int(count[a].sum())
        row = [f'<rect x="{tx - 4:.1f}" y="{ty - 10.5:.1f}" width="438" height="14" fill="#000000" fill-opacity="0"/>',
               rect(tx, ty - 8.5, 9, 9, shade(a)), text(tx + 13, ty, f"{st.names[a]} →", 9.5), rect(tx + 78, ty - 8.5, 9, 9, shade(b)),
               text(tx + 91, ty, st.names[b], 9.5), text(tx + cols[1] + 28, ty, f"{count[a, b]}", 9.5, anchor="end"),
               text(tx + cols[2] + 62, ty, f"{100 * count[a, b] / leaves:.0f} % of {leaves}", 9.5, anchor="end"),
               text(tx + cols[3] + 62, ty, many.short(float(np.median(wait[(a, b)]))), 9.5, anchor="end")]
        out.append(f'<g class="chg e{a}_{b} t{a} t{b}">' + "".join(row) + "</g>")
        ty += 14
    if len(pairs) > 12:
        out.append(text(tx, ty, f"and {len(pairs) - 12} more pairs of groups, with {sum(int(count[ab]) for ab in pairs[12:])} changes", 9.5, QUIET))
        ty += 14
    if not pairs:
        out.append(text(tx, ty, "no change that lasts", 9.5, QUIET))
        ty += 14
    xd = max(2 * cx + 24.0, 476.0)
    dias, dw, dh = diagrams(d, st, xd, 62.0)
    out += dias
    notes = [f"{len(moves)} changes in {span(d.n * d.step_ns)} of {d.n_runs} trajector{'ies' if d.n_runs != 1 else 'y'}. Changes there and back "
             "in like numbers are what an equilibrium looks like; a one-way arrow says the trajectories are still on their way.",
             "Point at a group: its changes stay and its diagram is shown; a click keeps it. Point at an arrow or at a line of the "
             "table: that change stays."]
    yy = max(ty + 12, 62.0 + dh + 16)
    for s in notes:
        out.append(text(18, yy, s, 9.5, QUIET))
        yy += 13
    root = ".f5"
    rules = [f"{root} :is(.pick,.edge,.chg){{cursor:pointer}}{root} .pick:focus{{outline:none}}",
             f"{root} .node{AT} .disc{{stroke:{INK};stroke-width:1.8px}}"]
    rules += [when(root, i, f":is(.edge,.chg):not(.t{i})", f"opacity:{FAINT}") for i in range(n)]
    rules += [f"{root}:has(.e{a}_{b}:hover) :is(.edge,.chg):not(.e{a}_{b}){{opacity:{FAINT}}}" for a, b in pairs]
    rules += diagram_rules(root, st)
    wide = max(xd + dw + 24, 36 + max(text_width(s, 9.5) for s in notes))
    return live(views.page(wide, yy + 4, out)[0], "f5", rules), wide, yy + 4


# ------------------------------------------------------------------- 6. the frames over two numbers that tell apart
def gridded(v: Variable, most: int = 44) -> tuple:
    """The edges of a number's cells, no more than ``most`` of them, and the cell of every frame."""
    coarser = 1.0
    edges = edges_of(v, coarser)
    while len(edges) - 1 > most:
        coarser += 1.0
        edges = edges_of(v, coarser)
    return edges, np.clip(np.searchsorted(edges, v.drawn, side="right") - 1, 0, len(edges) - 2)


def apart(st: States, vx: Variable, vy: Variable, blocks: int = 20) -> float:
    """How well two numbers tell the groups apart: of a group's frames, the share that lie in a cell where that
    group has the most frames; the mean over the groups, "other" left out. The owner of a cell is taken from every
    second of ``blocks`` stretches of the frames and the share counted on the stretches between, then the other way
    round: a cell that a few frames fill by chance does not count for the pair."""
    (ex, cx), (ey, cy) = gridded(vx), gridded(vy)
    cell = cx * (len(ey) - 1) + cy
    half = (np.arange(len(cell)) * blocks // len(cell)) % 2
    scored = [i for i, name in enumerate(st.names) if name != "other"]
    both = []
    for learnt in (0, 1):
        table = np.zeros((len(st.names), (len(ex) - 1) * (len(ey) - 1)))
        np.add.at(table, (st.of_frame[half == learnt], cell[half == learnt]), 1.0)
        owner = np.where(table.sum(axis=0) > 0, table.argmax(axis=0), -1)
        said, truth = owner[cell[half != learnt]], st.of_frame[half != learnt]
        both.append(np.mean([float((said[truth == i] == i).mean()) for i in scored if (truth == i).any()]))
    return float(np.mean(both))


def best_two(st: States, vs: list) -> list:
    """(how well they tell the groups apart, one number, the other) of every pair, the best first."""
    pairs = [(apart(st, a, b), a, b) for i, a in enumerate(vs) for b in vs[i + 1:]]
    return sorted(pairs, key=lambda p: -p[0])


def ranking(ranked: list, most: int = 6):
    """The pairs of numbers by how well they tell the groups apart, as something ``over`` places beside its surface."""
    def draw(x: float, y: float) -> tuple:
        out = [text(x, y + 10, "how well two numbers tell the groups apart", 9.5, QUIET)]
        names = [f"{short(a)}, {short(b)}" for _, a, b in ranked[:most]]
        bar = x + max(text_width(s, 9.5) * (1.1 if n == 0 else 1.0) for n, s in enumerate(names)) + 14   # the first is bold
        yy = y + 27
        for n, ((score, _, _), words) in enumerate(zip(ranked, names)):
            out += [text(x, yy, words, 9.5, INK if n == 0 else QUIET, bold=n == 0), rect(bar, yy - 8.5, 90, 9, GROUND),
                    rect(bar, yy - 8.5, 90 * score, 9, STRONG if n == 0 else WEAK), text(bar + 96, yy, f"{100 * score:.0f} %", 9.5, QUIET)]
            yy += 14
        if len(ranked) > most:
            out.append(text(x, yy, f"and {len(ranked) - most} more pairs, down to {100 * ranked[-1][0]:.0f} %", 9, QUIET))
            yy += 13
        return out, bar + 130 - x, yy - y
    return draw


def over(d: Data, st: States, vx: Variable, vy: Variable, what: str = "", sub: str = "", side=None, said: "list | None" = None,
         name: str = "f6", few: int = 10) -> tuple:
    """The frames over two numbers. A cell is as dark as it is full: −ln of the share of the frames in it, in kT
    above the fullest. Along each number, how every group's frames are spread. Pointing at a group (its name above,
    or its mark where it is densest) keeps the cells where most frames are its own, its spread, and shows its
    diagram. ``side``: something to place beside the surface; ``said``: more notes."""
    (ex, cx), (ey, cy) = gridded(vx), gridded(vy)
    nx, ny, groups = len(ex) - 1, len(ey) - 1, len(st.names)
    table = np.zeros((groups, nx, ny))
    np.add.at(table, (st.of_frame, cx, cy), 1.0)
    counts = table.sum(axis=0)
    owner = table.argmax(axis=0)
    runs_in = np.zeros(counts.shape, dtype=int)
    for r in np.unique(d.runs):
        seen = np.zeros(counts.shape, dtype=bool)
        seen[cx[d.runs == r], cy[d.runs == r]] = True
        runs_in += seen
    free = np.where(counts > 0, -np.log(np.maximum(counts, 1e-12) / counts.max()), np.nan)
    thin = (counts > 0) & ((counts < few) | ((runs_in < 2) & (d.n_runs >= 5)))
    sx, sy = min(22.0, max(6.0, 420.0 / nx)), min(22.0, max(6.0, 300.0 / ny))
    left, top, tall = 78.0, 92.0, 40.0                        # the spread along the first number lies over the surface
    y0, w, h = top + tall + 6, sx * nx, sy * ny
    out = views.head(d, what or "its frames over two numbers",
                     sub or f"−ln of the share of the {d.of} in each cell; across, the {vx.name}; up, the {vy.name}")
    picks, chips_end = chips(st, 18.0, 54.0)
    out += picks
    out.append(rect(left, y0, w, h, "#fbfbfc", stroke=RULE))
    for g in range(groups):
        mine = [rect(left + i * sx, y0 + h - (j + 1) * sy, sx + 0.3, sy + 0.3, THIN if thin[i, j] else DEPTH[min(int(free[i, j]), len(DEPTH) - 1)])
                for i, j in np.argwhere((counts > 0) & (owner == g))]
        if mine:
            out.append(f'<g class="cells m{g}">' + "".join(mine) + "</g>")
    # how the frames are spread along each number: all of them as bars, each group as a line, of its own frames
    size = np.maximum(table.sum(axis=(1, 2)), 1.0)
    along = (table.sum(axis=2) / size[:, None], table.sum(axis=1) / size[:, None])
    whole = (counts.sum(axis=1) / counts.sum(), counts.sum(axis=0) / counts.sum())
    xr = left + w + 6
    for i in range(nx):
        v = tall * whole[0][i] / along[0].max()
        out.append(rect(left + i * sx, top + tall - v, sx + 0.2, v, "#dde1e6"))
    for j in range(ny):
        out.append(rect(xr, y0 + h - (j + 1) * sy, tall * whole[1][j] / along[1].max(), sy + 0.2, "#dde1e6"))
    for g in range(groups):
        hx = top + tall - tall * along[0][g] / along[0].max()
        path = f"M{left:.1f} {hx[0]:.1f}" + "".join(f"H{left + (i + 1) * sx:.1f}" + (f"V{hx[i + 1]:.1f}" if i + 1 < nx else "") for i in range(nx))
        hy = xr + tall * along[1][g] / along[1].max()
        side_path = f"M{hy[0]:.1f} {y0 + h:.1f}" + "".join(f"V{y0 + h - (j + 1) * sy:.1f}" + (f"H{hy[j + 1]:.1f}" if j + 1 < ny else "") for j in range(ny))
        out.append(f'<g class="mg g{g}"><path d="{path}" fill="none" stroke="{shade(g)}" stroke-width="1.2"/>'
                   f'<path d="{side_path}" fill="none" stroke="{shade(g)}" stroke-width="1.2"/></g>')
    # the axes
    out.append(line(left, y0 + h, left + w, y0 + h, RULE))
    for t in ticks(float(ex[0]), float(ex[-1]), vx.scale):
        px = left + (t / vx.scale - ex[0]) / (ex[-1] - ex[0]) * w
        capped = vx.cap is not None and t / vx.scale >= vx.cap - 1e-9
        out += [line(px, y0 + h, px, y0 + h + 4, RULE), text(px, y0 + h + 15, f"{t + 0.0:g}" + ("+" if capped else ""), 9, QUIET, "middle")]
    out.append(text(left + w / 2, y0 + h + 30, vx.name + (f", {vx.unit}" if vx.unit else ""), 9.5, QUIET, "middle"))
    for t in ticks(float(ey[0]), float(ey[-1]), vy.scale):
        yy = y0 + h - (t / vy.scale - ey[0]) / (ey[-1] - ey[0]) * h
        capped = vy.cap is not None and t / vy.scale >= vy.cap - 1e-9
        out += [line(left - 4, yy, left, yy, RULE), text(left - 8, yy + 3, f"{t + 0.0:g}" + ("+" if capped else ""), 9, QUIET, "end")]
    lab = vy.name + (f", {vy.unit}" if vy.unit else "")
    out.append(f'<text x="{left - 42:.1f}" y="{y0 + h / 2:.1f}" font-size="9.5" fill="{QUIET}" text-anchor="middle" '
               f'transform="rotate(-90 {left - 42:.1f} {y0 + h / 2:.1f})">{esc(lab)}</text>')
    # a mark for each group where it is densest
    for g, group in enumerate(st.names):
        if group == "other" or not table[g].any():
            continue
        i, j = np.unravel_index(int(np.argmax(table[g])), counts.shape)
        mx, my = left + (i + 0.5) * sx, y0 + h - (j + 0.5) * sy
        letter = group.replace("state ", "") if group.startswith("state ") else group[:1]
        out.append(f'<g class="pick mark g{g}" tabindex="0"><circle cx="{mx:.1f}" cy="{my:.1f}" r="7.5" fill="#ffffff" stroke="{shade(g)}" '
                   f'stroke-width="1.8"/>' + text(mx, my + 3.4, letter, 9.5, INK, "middle", bold=True) + "</g>")
    # what a shade is
    kx, ky = xr + tall + 16, y0 + 12
    out.append(text(kx, ky - 6, "kT above the fullest cell", 9, QUIET))
    deepest = min(int(np.nanmax(np.where(thin, np.nan, free))) if (~thin & (counts > 0)).any() else 0, len(DEPTH) - 1)
    for band in range(deepest + 1):
        out += [rect(kx, ky + band * 13, 16, 11, DEPTH[band], stroke="#d5dae0"),
                text(kx + 22, ky + band * 13 + 9, f"{band} to {band + 1}" if band < len(DEPTH) - 1 else f"{band} or more", 9, QUIET)]
    yk = ky + (deepest + 1) * 13
    out += [rect(kx, yk + 2, 16, 11, THIN, stroke="#d5dae0"), text(kx + 22, yk + 11, f"under {few} frames" + (", or one" if d.n_runs >= 5 else ""), 9, QUIET)]
    if d.n_runs >= 5:
        out.append(text(kx + 22, yk + 22, "trajectory alone", 9, QUIET))
    out.append(text(kx, yk + 40, "white: no frame", 9, QUIET))
    # beside it: what was given, and the diagram of the group chosen
    xs, ys = kx + 150, top - 8
    if side is not None:
        more, sw, sh = side(xs, ys)
        out += more
        ys += sh + 18
    else:
        sw = 0.0
    dias, dw, dh = diagrams(d, st, xs, ys)
    out += dias
    notes = [f"A cell that under {few} frames fill" + (", or one trajectory alone," if d.n_runs >= 5 else "") + " is grey: what it holds is no depth yet. "
             "A depth is a free energy only where the trajectories go there and back often.",
             "The lines over and beside the surface: how each group's own frames are spread along a number; the bars, all frames.",
             "Point at a group, by its name or by its mark where it is densest: the cells where most frames are its own stay, "
             "and its diagram is shown. A click keeps it."] + (said or [])
    yy = max(y0 + h + 48, ys + dh + 14)
    for s in notes:
        out.append(text(18, yy, s, 9.5, QUIET))
        yy += 13
    root = f".{name}"
    rules = [f"{root} .pick{{cursor:pointer}}{root} .pick:focus{{outline:none}}{root} .chip{AT} .pill{{stroke:{INK};stroke-width:1.3px}}"]
    for i in range(groups):
        rules += [when(root, i, f":is(.cells:not(.m{i}),.mg:not(.g{i}))", "opacity:.1"), when(root, i, f".mark:not(.g{i})", "opacity:.25")]
    rules += diagram_rules(root, st)
    wide = max(xs + max(sw, dw) + 24, chips_end + 10, 36 + max(text_width(s, 9.5) for s in notes))
    return live(views.page(wide, yy + 4, out)[0], name, rules), wide, yy + 4


# ------------------------------------------------------------------------- 7. over the components of the numbers
def components(vs: list) -> tuple:
    """The principal components of some numbers, each first brought to a mean of 0 and a spread of 1 (a number
    that never changes is left out). Returns the numbers kept, every frame on every component, the weight of each
    number in each component (its largest weight made positive), and each component's share of the variance."""
    kept = [v for v in vs if float(np.std(v.drawn)) > 1e-9]
    z = np.column_stack([(v.drawn - v.drawn.mean()) / v.drawn.std() for v in kept])
    value, vector = np.linalg.eigh(z.T @ z / len(z))
    first = np.argsort(-value)
    value, weight = value[first], vector[:, first].T
    weight = weight * np.sign(weight[np.arange(len(weight)), np.abs(weight).argmax(axis=1)])[:, None]
    return kept, z @ weight.T, weight, value / value.sum()


def weights(kept: list, weight: np.ndarray, share: np.ndarray, under: list):
    """What the two first components are made of, as something ``over`` places beside its surface."""
    def draw(x: float, y: float) -> tuple:
        half = 44.0
        col = x + max(text_width(short(v), 9.5) for v in kept) + 16
        mid = (col + half, col + 3 * half + 22)
        out = [text(x, y + 10, "what the two components are made of", 9.5, QUIET)]
        for c, word in enumerate(("first", "second")):
            out.append(text(mid[c], y + 26, f"{word}, {100 * share[c]:.0f} %", 9, QUIET, "middle"))
        yy = y + 42
        for j, v in enumerate(kept):
            out.append(text(x, yy, short(v), 9.5))
            for c in (0, 1):
                amount = half * float(weight[c, j])
                out += [rect(mid[c] - half, yy - 8.5, 2 * half, 9, GROUND), rect(min(mid[c], mid[c] + amount), yy - 8.5, abs(amount), 9, STRONG),
                        line(mid[c], yy - 10, mid[c], yy + 2, "#8a94a0")]
            yy += 14
        for c in (0, 1):
            out += [text(mid[c] - half, yy + 2, "−1", 8.5, QUIET, "middle"), text(mid[c] + half, yy + 2, "+1", 8.5, QUIET, "middle")]
        yy += 16
        for s in under:
            out.append(text(x, yy, s, 9, QUIET))
            yy += 12
        return out, max(mid[1] + half + 10 - x, max(text_width(s, 9) for s in under)), yy - y
    return draw


def distances(d: Data, far: float = 9.0) -> list:
    """The distance of each contact of a figure in every frame, as numbers; farther than ``far`` counts as ``far``.
    They need no measuring: the tables of a trajectory hold them."""
    return [Variable(f"c{k}", d.label(k), "Å", np.minimum(np.nan_to_num(d.every[:, k].astype(float), nan=far, posinf=far), far), 0.25,
                     "{} Å") for k in d.rows()]


def over_components(d: Data, st: States, vs: "list | None" = None, best: "float | None" = None,
                    of: str = "numbers measured for every frame", what: str = "what was measured") -> tuple:
    """``over`` with the two first principal components of some numbers in place of two numbers: of ``vs``, or,
    with none given, of the contacts' distances. ``best``: how well the best two of some numbers themselves tell
    the groups apart, to be said beside it."""
    if vs is None:
        vs, of, what = distances(d), "distances, one for each contact of the diagram", "the contacts' distances"
    kept, at, weight, share = components(vs)

    def as_number(c: int, word: str) -> Variable:
        x = at[:, c]
        rough = (float(x.max()) - float(x.min())) / 36.0
        step = min((s for s in (0.05, 0.1, 0.2, 0.25, 0.5, 1.0, 2.0) if s >= rough), default=2.0)
        return Variable(f"pc{c + 1}", f"{word} component", "", x, step, "{} on the " + word + " component")

    vx, vy = as_number(0, "first"), as_number(1, "second")
    score = apart(st, vx, vy)
    under = [f"Together {100 * (share[0] + share[1]):.0f} % of the variance of the {len(kept)}; the third has {100 * share[2]:.0f} %."
             if len(share) > 2 else f"Together {100 * (share[0] + share[1]):.0f} % of the variance.",
             f"They tell the groups apart: {100 * score:.0f} %" + (f" (the best two numbers alone: {100 * best:.0f} %)." if best is not None else ".")]
    return over(d, st, vx, vy, f"its frames over the two first components of {what}",
                f"−ln of the share of the {d.of} in each cell; across and up, the two first principal components of {len(kept)} {of}",
                side=weights(kept, weight, share, under),
                said=["A component: the numbers, each brought to a mean of 0 and a spread of 1, added with the weights shown. "
                      "The first is the direction in which the frames differ most; it knows nothing of the groups."],
                name="f7")


def surface(d: Data, st: States, vx: "Variable | None" = None, vy: "Variable | None" = None, **more) -> tuple:
    """The frames over two axes: one figure, whatever the axes. With none given they are the two first principal
    components of the contacts' distances: what every system has, with nothing to measure and nothing to choose.
    That is where the frames differ most; it is no promise that the groups lie apart there (they do for a small
    molecule with a few poses, they do not for a peptide: ``check_further.py``), and the figure says how far they
    do. With ``vx`` and ``vy`` given, two numbers of one's own take their place."""
    if vx is None or vy is None:
        return over_components(d, st, **more)
    return over(d, st, vx, vy, **more)
