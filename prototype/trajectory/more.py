"""A second round of sketches: free energy, changes of state, and an open book of a trajectory. To choose from.

    energies(d)          every contact as the free energy of making it, with what the frames can vouch for
    profile(runs)        the free energy along the contacts that switch together, run by run, a diagram under each well
    surface(d, st)       the same over two coordinates, with a diagram for each basin
    changes(d, st)       the states as levels, how often the trajectory moves between them and how long it stays
    switching(runs)      the frames around each change of state: which contact comes first
    playing(d, st)       the library's diagram, its lines following the trajectory: an animation inside the file
    book(d, st)          the library's open book, coloured by the share of the frames, the ligand of every state over it
    torsions(d)          the library's diagram with a dial on every rotatable bond: where it points over the frames

Each returns (svg, width, height). Free energies are in kT and come from counting frames: F = -kT ln(share).
That holds for frames that sample the equilibrium, and every figure here says how far its own frames do.
"""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import own_readers  # noqa: E402
import views  # noqa: E402
from views import (GROUND, INK, QUIET, RULE, STATE_SHADES, Data, States, colour, episodes, esc, frame_diagram, head,  # noqa: E402
                   line, name_cell, page, place, rect, span, text)

from bindview import read_structure  # noqa: E402
from bindview.textmetrics import text_width  # noqa: E402

CAP = 12.0                          # angstrom: a contact farther apart than this counts as this far
RUN_SHADES = ("#0b6e99", "#b45309", "#6d28d9", "#be123c")
DEPTH = ("#08306b", "#08519c", "#2171b5", "#4292c6", "#6baed6", "#9ecae1", "#c6dbef", "#deebf7", "#f1f6fb")
PATIENCE = 10                       # ns a new state has to last for the change to count


def frames_in(d: Data, ns: float) -> int:
    """So many ns as frames of these tables, one at least."""
    return max(1, int(round(ns / d.step_ns))) if d.ordered else 1


# --------------------------------------------------------------------------------------------- what is counted
def block_shares(d: Data, columns: np.ndarray, draws: int = 400, blocks: int = 10, seed: int = 1) -> np.ndarray:
    """The share of the frames in which each column is true, for frames drawn again: draws x columns.

    Frames that follow each other are drawn in ten blocks of consecutive frames, with replacement, since
    neighbours say nearly the same; of five trajectories or more, whole trajectories are drawn; samples without
    an order are drawn one by one.
    """
    rng = np.random.default_rng(seed)
    x = columns.astype(float)
    if not d.ordered:
        return np.array([x[rng.integers(0, len(x), len(x))].mean(axis=0) for _ in range(draws)])
    if d.n_runs >= 5:                                         # several trajectories: each is a block
        parts = [np.flatnonzero(d.runs == r) for r in np.unique(d.runs)]
        blocks = len(parts)
    else:
        parts = np.array_split(np.arange(len(x)), blocks)
    sums = np.array([x[p].sum(axis=0) for p in parts])
    sizes = np.array([len(p) for p in parts], dtype=float)
    pick = rng.integers(0, blocks, (draws, blocks))
    return sums[pick].sum(axis=1) / sizes[pick].sum(axis=1)[:, None]


def logit(p: np.ndarray, n: int) -> np.ndarray:
    """-ln(p / (1 - p)), in kT; a share of all or of none of n frames is drawn at what n frames can tell."""
    p = np.clip(p, 1.0 / (n + 1), n / (n + 1.0))
    return -np.log(p / (1.0 - p))


def settled(state: np.ndarray, patience: int = PATIENCE, run: "np.ndarray | None" = None) -> np.ndarray:
    """The states with every stay shorter than ``patience`` frames given to the stay before it (of several
    trajectories, each on its own)."""
    if run is not None and len(run) and run[0] != run[-1]:
        out = state.copy()
        for r in np.unique(run):
            out[run == r] = settled(state[run == r], patience)
        return out
    out = state.copy()
    edges = np.r_[0, np.flatnonzero(np.diff(out) != 0) + 1, len(out)]
    last = None
    for a, b in zip(edges[:-1], edges[1:]):
        if b - a < patience and last is not None:
            out[a:b] = last
        else:
            last = out[a]
    return out


def switch_coordinate(d: Data, group: list) -> np.ndarray:
    """How far the contacts of a switch are from made: the mean of their distances, each at most CAP."""
    return np.minimum(d.every[:, group], CAP).mean(axis=1)


def distances_in(d: Data, contacts: list) -> np.ndarray:
    """The distance of each of ``contacts`` (rows of another run's table) in every frame of this run's trajectory."""
    top = read_structure(d.topology)
    xyz = np.array(list(d.frames_xyz()))
    index = {(a.chain, a.resnum, a.icode, a.name): a.index for a in top.atoms}
    lig = {name: a.index for name, a in views.ligand_atoms(top, d.ligand, d.partners)}
    element = {a.index: a.element for a in top.atoms}
    out = np.full((len(xyz), len(contacts)), np.inf, dtype=np.float32)
    for k, c in enumerate(contacts):
        where = (c["chain"], c["number"], c["icode"])
        for ls in c["ligand_sets"]:
            li = [lig[a] for a in ls]
            for ps in c["partner_sets"]:
                pi = [index[(*where, a)] for a in ps if (*where, a) in index]
                if not pi:
                    continue
                if c["kind"] in ("pi_cation", "pi_stacking"):
                    dist = np.linalg.norm(xyz[:, li].mean(axis=1) - xyz[:, pi].mean(axis=1), axis=1)
                else:
                    if c["kind"] == "saltbridge":
                        li = [i for i in li if element[i] in ("N", "O")] or li
                        pi = [i for i in pi if element[i] in ("N", "O")] or pi
                    dist = np.linalg.norm(xyz[:, li][:, :, None, :] - xyz[:, pi][:, None, :, :], axis=3).min(axis=(1, 2))
                out[:, k] = np.minimum(out[:, k], dist)
    return out


def axis(x: float, y: float, w: float, lo: float, hi: float, step: float, unit: str, fmt: str = "{:g}") -> list:
    out = [line(x, y, x + w, y, RULE)]
    tick = math.ceil(lo / step - 1e-9) * step
    while tick <= hi + 1e-9:
        px = x + (tick - lo) / (hi - lo) * w
        out += [line(px, y, px, y + 4, RULE), text(px, y + 15, fmt.format(tick), 9, QUIET, "middle")]
        tick += step
    out.append(text(x + w + 8, y + 15, unit, 9, QUIET, italic=True))
    return out


# ------------------------------------------------------------------------------------- 1. contact free energies
def energies(d: Data) -> tuple:
    """A ladder: each contact at the free energy of making it, -kT ln(p / (1 - p)), with a whisker."""
    rows = d.rows()
    n, occ = d.n, d.occ
    limit = math.log(n)
    g = logit(occ, n)
    draws = logit(block_shares(d, d.made), n)
    low, high = np.percentile(draws, 5, axis=0), np.percentile(draws, 95, axis=0)
    rows.sort(key=lambda k: (round(float(g[k]), 3), d.label(k)))
    left, w = 232.0, 400.0
    lo, hi = -(limit + 0.9), 2.9

    def px(v: float) -> float:
        return left + (min(max(v, lo), hi) - lo) / (hi - lo) * w

    out = head(d, "what each contact is worth",
               f"the free energy of making a contact, from the share p of the {d.of} that make it: −kT ln(p / (1 − p))")
    y0 = 78.0
    bottom = y0 + 14 * len(rows)
    out.append(rect(left, y0 - 6, px(-limit) - left, bottom - y0 + 8, "#f6eded"))
    out.append(text(left + 3, bottom + 30, f"beyond what {n:,} {d.of} can tell", 8.5, "#9b4a4a"))
    for share in (0.999, 0.99, 0.9, 0.75, 0.5, 0.25, 0.1):
        v = -math.log(share / (1 - share))
        if v < -limit:
            continue
        out += [line(px(v), y0 - 6, px(v), bottom + 2, "#e4e7eb" if share != 0.5 else "#9aa5b1"),
                text(px(v), y0 - 10, f"{100 * share:g} %", 8.5, QUIET, "middle")]
    out.append(text(left - 8, y0 - 10, "made in", 8.5, QUIET, "end", italic=True))
    y = y0
    for k in rows:
        kind = colour(d.contacts[k]["kind"])
        times = len(episodes(d.made[:, k], d.run)) if d.ordered else None
        sure = times is None or times >= 10
        out += name_cell(d, k, left - 8, y + 9.5)
        a, b = px(float(low[k])), px(float(high[k]))
        out.append(f'<line x1="{a:.1f}" y1="{y + 6:.1f}" x2="{b:.1f}" y2="{y + 6:.1f}" stroke="{kind}" stroke-width="2.4" '
                   f'stroke-opacity="0.45" stroke-linecap="round"/>')
        at = px(float(g[k]))
        if occ[k] * n > n - 0.5:                                # made in every frame: a bound, not a value
            out.append(f'<path d="M{at - 5:.1f} {y + 6:.1f} l7 -4.2 v8.4 z" fill="{kind}"/>')
            value = f"below −{limit:.1f}"
        else:
            out.append(f'<circle cx="{at:.1f}" cy="{y + 6:.1f}" r="3.6" fill="{kind if sure else "#ffffff"}" stroke="{kind}" '
                       f'stroke-width="1.4"/>')
            value = f"{g[k]:+.1f}".replace("-", "−")
        out.append(text(left + w + 66, y + 9.5, value, 9.5, INK, "end"))
        if times is not None:
            out.append(text(left + w + 132, y + 9.5, f"{times:,}", 9.5, INK if sure else "#9b4a4a", "end"))
        y += 14
    out += [text(left + w + 66, y0 - 10, "kT", 8.5, QUIET, "end", italic=True)]
    if d.ordered:
        out.append(text(left + w + 132, y0 - 10, "times made", 8.5, QUIET, "end", italic=True))
    out += axis(left, bottom + 4, w, lo, hi, 1.0, "kT")
    yy = bottom + 46
    notes = ["Left: made more often than not. 0 kT: made in half of the " + d.of + ". At 300 K, 1 kT is 0.6 kcal/mol.",
             "It is what making the contact is worth in this ensemble, everything else included: not an interaction energy.",
             f"Whisker: 5th to 95th percentile over {d.of} drawn again" + (" in ten blocks of consecutive frames." if d.ordered else ".")]
    if d.ordered:
        notes.append("Hollow: made and broken fewer than ten times, so its share is not yet an equilibrium share.")
    for s in notes:
        out.append(text(18, yy, s, 9.5, QUIET))
        yy += 13
    return page(left + w + 150, yy + 4, out)


# --------------------------------------------------------------------------- 2. the free energy along a switch
def profile(runs: list, st: States, step: float = 0.25) -> tuple:
    """``runs``: trajectories of one system, the first one that with the states ``st``. Each run as a curve of
    -ln(share) along the switch of the first; all runs together as the thick one; a diagram under each well."""
    d = runs[0]
    group = made_when_on(st, 0) if st.signs else st.switches[0]
    info = [d.contacts[k] for k in group]
    xs = [switch_coordinate(d, group)] + [np.minimum(distances_in(r, info), CAP).mean(axis=1) for r in runs[1:]]
    edges = np.arange(2.0, CAP + 1e-9, step)
    counts = [np.histogram(x, edges)[0].astype(float) for x in xs]
    pooled = np.sum(counts, axis=0)
    mid = (edges[:-1] + edges[1:]) / 2
    # the two wells and the least visited place between them
    smooth = np.convolve(pooled, np.ones(3) / 3, mode="same")
    first = int(np.argmax(smooth))
    far = np.abs(mid - mid[first]) >= 1.5
    second = int(np.argmax(np.where(far, smooth, -1)))
    a, b = sorted((first, second))
    top = a + int(np.argmin(pooled[a:b + 1]))
    barrier = float(mid[top])

    left, w, h, y0 = 70.0, 540.0, 190.0, 66.0
    ceiling = math.ceil(math.log(pooled.max()) + 0.6)

    def px(v: float) -> float:
        return left + (v - edges[0]) / (edges[-1] - edges[0]) * w

    def py(f: float) -> float:
        return y0 + h - min(f, ceiling) / ceiling * h

    residues = ", ".join(sorted({d.label(k, kind=False) for k in group}))
    out = head(Data(d.name.split(",")[0] + f", {len(runs)} simulations" if len(runs) > 1 else d.name, *[None] * 11),
               "the free energy along what switches",
               f"−ln of the share of the frames at each distance; the distance is the mean over the {len(group)} contacts that are "
               f"made and broken together ({residues})")
    for f in range(0, ceiling + 1, 2):
        out += [line(left, py(f), left + w, py(f), "#eef0f2"), text(left - 8, py(f) + 3, f"{f}", 9, QUIET, "end")]
    out.append(f'<text x="{left - 34:.1f}" y="{y0 + h / 2:.1f}" font-size="9" fill="{QUIET}" font-style="italic" text-anchor="middle" '
               f'transform="rotate(-90 {left - 34:.1f} {y0 + h / 2:.1f})">free energy, kT</text>')
    out += axis(left, y0 + h, w, float(edges[0]), float(edges[-1]), 1.0, "Å")
    floor = math.log(pooled.max())
    out += [line(left, py(floor), left + w, py(floor), "#9b4a4a", 0.7, "3 3"),
            text(left + 4, py(floor) - 4, "one frame of all the runs", 8.5, "#9b4a4a")]

    def curve(c: np.ndarray, shade: str, width: float, dots: bool) -> list:
        f = np.where(c > 0, -np.log(np.maximum(c, 1e-12) / c.max()), np.nan)
        bits, pen = [], []
        for m, v in zip(mid, f):
            if np.isnan(v):
                if len(pen) > 1:
                    bits.append(pen)
                pen = []
            else:
                pen.append((px(float(m)), py(float(v))))
        if len(pen) > 1:
            bits.append(pen)
        made = [f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in p)}" fill="none" stroke="{shade}" '
                f'stroke-width="{width}" stroke-linejoin="round"/>' for p in bits]
        if dots:
            made += [f'<circle cx="{px(float(m)):.1f}" cy="{py(float(v)):.1f}" r="1.5" fill="{shade}"/>'
                     for m, v in zip(mid, f) if not np.isnan(v)]
        return made

    for c, shade in zip(counts, RUN_SHADES):
        out += curve(c, shade, 1.1, True)
    if len(runs) > 1:
        out += curve(pooled, INK, 2.2, False)
    out += [line(px(barrier), y0, px(barrier), y0 + h, "#9aa5b1", 0.7, "2 3")]

    # what each run says
    xx, yy = left + w + 44, y0 + 12
    for at, word in ((150, "closed"), (212, "crossings"), (296, "closed − open")):
        out.append(text(xx + at, yy, word, 8.5, QUIET, "end", italic=True))
    yy += 16
    shares = []
    for r, x, shade in zip(runs, xs, RUN_SHADES):
        closed = x < barrier
        p = float(closed.mean())
        shares.append(p)
        crossings = len(views.changes_at(settled(closed.astype(int), frames_in(d, PATIENCE), d.run), d.run))
        df = "no open frame" if p >= 1 else "no closed frame" if p <= 0 else f"{-math.log(p / (1 - p)):+.1f} kT".replace("-", "−")
        out += [line(xx, yy - 3, xx + 16, yy - 3, shade, 1.6), text(xx + 22, yy, r.name.split(",")[-1].strip(), 9.5),
                text(xx + 150, yy, f"{100 * p:.0f} %", 9.5, INK, "end"), text(xx + 212, yy, f"{crossings}", 9.5, INK, "end"),
                text(xx + 296, yy, df, 9.5, INK, "end")]
        yy += 15
    if len(runs) > 1:
        p = float(np.mean(shares))
        spread = float(np.std(shares, ddof=1) / math.sqrt(len(shares)))
        out += [line(xx, yy - 3, xx + 16, yy - 3, INK, 2.2), text(xx + 22, yy, "together", 9.5),
                text(xx + 150, yy, f"{100 * p:.0f} ± {100 * spread:.0f} %", 9.5, INK, "end")]
        yy += 15
        out.append(text(xx, yy + 6, "(mean of the runs, ± its standard error)", 8.5, QUIET))

    # a diagram under each well, of the first run
    x = xs[0]
    yd = y0 + h + 44
    tall = 0.0
    spots = [(mid[a], x < barrier, "closed"), (mid[b], x >= barrier, "open")]
    at = 18.0
    for where, which, word in spots:
        if not which.any():
            continue
        frame = d.typical(which)
        res, _ = frame_diagram(d, frame, which, of=f"{int(which.sum()):,} frames", caption=False, burial=False, legend=False,
                               on_unreadable="render")
        body, bw, bh = place(res.svg, at, yd + 18, 0.66)
        out += [line(px(float(where)), y0 + h + 22, at + bw / 2, yd + 2, "#9aa5b1", 0.7),
                text(at, yd + 12, f"{word}: {100 * which.mean():.0f} % of {d.name.split(',')[-1].strip()}, drawn on the frame at "
                     f"{d.times[frame] / 1e6:.3f} µs", 9.5, bold=True), body]
        at += bw + 24
        tall = max(tall, bh)
    yy = yd + 18 + tall + 16
    for s in ("A curve ends where a run has no frame; the height between the wells is what the crossings left behind, a lower bound.",
              f"Crossings: changes of side that then last {PATIENCE} ns or more. A share from one crossing is where the run "
              "happened to start, not a free energy."):
        out.append(text(18, yy, s, 9.5, QUIET))
        yy += 13
    return page(max(left + w + 360, at), yy + 4, out)


# ------------------------------------------------------------------------------- 3. the same over two coordinates
def second_coordinate(d: Data, group: list, x: np.ndarray) -> int:
    """Rule: among the contacts drawn that are not of the switch, the one whose distance spreads most without
    following the switch (correlation under 0.7)."""
    best, pick = -1.0, -1
    for k in d.rows():
        if k in group:
            continue
        y = np.minimum(d.every[:, k], CAP)
        if abs(float(np.corrcoef(x, y)[0, 1])) < 0.7 and float(y.std()) > best:
            best, pick = float(y.std()), k
    return pick


def basins(counts: np.ndarray, least: float) -> tuple:
    """Every cell climbs to its highest neighbour on the smoothed counts; where the climbs end are the basins.
    Returns the basin of every cell (-1: none) and the cells of the tops, the most visited basin first."""
    pad = np.pad(counts, 1)
    smooth = sum(pad[1 + i:pad.shape[0] - 1 + i, 1 + j:pad.shape[1] - 1 + j] for i in (-1, 0, 1) for j in (-1, 0, 1)) / 9.0
    nx, ny = counts.shape
    top_of: dict = {}

    def climb(i: int, j: int) -> tuple:
        path = []
        while (i, j) not in top_of:
            path.append((i, j))
            best = max(((smooth[a, b], a, b) for a in range(max(0, i - 1), min(nx, i + 2))
                        for b in range(max(0, j - 1), min(ny, j + 2))), key=lambda t: t[0])
            if (best[1], best[2]) == (i, j) or best[0] <= smooth[i, j]:
                top_of[(i, j)] = (i, j)
                break
            i, j = best[1], best[2]
        end = top_of[(i, j)]
        for p in path:
            top_of[p] = end
        return end

    cell = np.full(counts.shape, -1)
    weight: dict = {}
    for i in range(nx):
        for j in range(ny):
            if counts[i, j] > 0:
                t = climb(i, j)
                weight[t] = weight.get(t, 0.0) + counts[i, j]
    tops = [t for t in sorted(weight, key=lambda t: -weight[t]) if weight[t] / counts.sum() >= least]
    for i in range(nx):
        for j in range(ny):
            if counts[i, j] > 0 and top_of[(i, j)] in tops:
                cell[i, j] = tops.index(top_of[(i, j)])
    return cell, tops


def made_when_on(st: States, j: int) -> list:
    """The contacts of switch ``j`` that are made when it is on (all of them, unless some come instead)."""
    return [k for k, v in zip(st.switches[j], st.signs[j]) if v > 0] if st.signs else list(st.switches[j])


def surface(d: Data, st: States, step: float = 0.3, least: float = 0.02, across: int = 0, up: "int | None" = None,
            most: int = 8) -> tuple:
    """``across``: the switch along the lower edge. ``up``: a second switch for the other edge; left out, the
    contact that varies most on its own. A diagram for each of the ``most`` largest basins."""
    group = made_when_on(st, across)
    x = switch_coordinate(d, group)
    ky = second_coordinate(d, group, x) if up is None else -1
    y = np.minimum(d.every[:, ky], CAP) if up is None else switch_coordinate(d, made_when_on(st, up))
    ex = np.arange(2.0, min(CAP, float(x.max()) + step) + 1e-9, step)
    ey = np.arange(max(1.5, math.floor(float(y.min()) * 2) / 2), min(CAP, float(np.percentile(y, 99.8)) + step) + 1e-9, step)
    counts = np.histogram2d(x, y, [ex, ey])[0]
    cell, tops = basins(counts, least)
    free = np.where(counts > 0, -np.log(np.maximum(counts, 1e-12) / counts.max()), np.nan)
    size = 11.0
    left, y0 = 70.0, 70.0
    w, h = size * (len(ex) - 1), size * (len(ey) - 1)
    residues = ", ".join(sorted({d.label(k, kind=False) for k in group}))
    out = head(d, "a free-energy surface over two of its contacts" if up is None else "a free-energy surface over two of its switches",
               f"−ln of the share of the frames in each cell of {step:g} Å; across, the switch ({residues}); up, "
               + ("the contact that varies most on its own" if up is None else
                  "a second switch (" + ", ".join(sorted({d.label(k, kind=False) for k in made_when_on(st, up)})) + ")"))
    out.append(rect(left, y0, w, h, "#fbfbfc", stroke=RULE))
    for i in range(len(ex) - 1):
        for j in range(len(ey) - 1):
            if counts[i, j] > 0:
                band = min(int(free[i, j]), len(DEPTH) - 1)
                out.append(rect(left + i * size, y0 + h - (j + 1) * size, size + 0.3, size + 0.3, DEPTH[band]))
    out += axis(left, y0 + h, w, float(ex[0]), float(ex[-1]), 1.0, "Å")
    out.append(text(left + w / 2, y0 + h + 30, f"the switch: mean distance of its {len(group)} contacts", 9.5, QUIET, "middle"))
    for v in np.arange(math.ceil(ey[0]), ey[-1] + 1e-9, 1.0):
        yy = y0 + h - (v - ey[0]) / (ey[-1] - ey[0]) * h
        out += [line(left - 4, yy, left, yy, RULE), text(left - 8, yy + 3, f"{v:g}", 9, QUIET, "end")]
    lab = d.label(ky) if up is None else f"the second switch: mean distance of its {len(made_when_on(st, up))} contacts"
    out.append(f'<text x="{left - 36:.1f}" y="{y0 + h / 2:.1f}" font-size="9.5" fill="{QUIET}" text-anchor="middle" '
               f'transform="rotate(-90 {left - 36:.1f} {y0 + h / 2:.1f})">{esc(lab)}, Å</text>')
    # the key
    kx, ky0 = left + w + 26, y0 + 12
    out.append(text(kx, ky0 - 6, "kT above the lowest", 9, QUIET))
    deepest = min(int(np.nanmax(free)), len(DEPTH) - 1)
    for band in range(deepest + 1):
        out += [rect(kx, ky0 + band * 13, 16, 11, DEPTH[band], stroke="#d5dae0"),
                text(kx + 22, ky0 + band * 13 + 9, f"{band} to {band + 1}" if band < len(DEPTH) - 1 else f"{band} or more", 9, QUIET)]
    out.append(text(kx, ky0 + (deepest + 1) * 13 + 12, "white: no frame", 9, QUIET))
    out.append(text(kx, ky0 + (deepest + 1) * 13 + 25, f"one frame: {math.log(counts.max()):.1f} kT", 9, "#9b4a4a"))
    # a diagram for each basin
    letters = "ABCDEFGH"
    cx = np.minimum(np.searchsorted(ex, x, side="right") - 1, len(ex) - 2)
    cy = np.clip(np.searchsorted(ey, y, side="right") - 1, 0, len(ey) - 2)
    inside = (y < ey[-1])
    of_frame = np.where(inside, cell[cx, cy], -1)
    at, yd, tall = 18.0, y0 + h + 48, 0.0
    for b, (i, j) in enumerate(tops[:min(most, len(letters))]):
        mx, my = left + (i + 0.5) * size, y0 + h - (j + 0.5) * size
        out += [f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="7.5" fill="#ffffff" stroke="{INK}" stroke-width="1"/>',
                text(mx, my + 3.4, letters[b], 9.5, INK, "middle", bold=True)]
        which = of_frame == b
        frame = d.typical(which)
        res, _ = frame_diagram(d, frame, which, of=f"{int(which.sum()):,} frames", caption=False, burial=False, legend=False,
                               on_unreadable="render")
        body, bw, bh = place(res.svg, at, yd + 18, 0.6)
        visits = len(episodes(settled(which.astype(int), frames_in(d, PATIENCE), d.run) == 1, d.run))
        above = -math.log(which.mean() / (of_frame == 0).mean()) if b else 0.0
        out += [text(at, yd + 12, f"{letters[b]}: {100 * which.mean():.0f} % of the frames, {abs(above):.1f}"
                     f" kT {'above' if above >= 0 else 'below'} A; {visits} visit{'s' if visits != 1 else ''}" if b else
                     f"{letters[b]}: {100 * which.mean():.0f} % of the frames; {visits} visit{'s' if visits != 1 else ''}", 9.5, bold=True), body]
        at += max(bw, 250) + 20
        tall = max(tall, bh)
    yy = yd + 18 + tall + 16
    for s in ("A basin: the cells from which the steepest way up the counts ends on one top; a basin with under "
              f"{100 * least:.0f} % of the frames has no letter.",
              f"Visits: stays of {PATIENCE} ns or more. Few visits mean the depths are not yet free energies."):
        out.append(text(18, yy, s, 9.5, QUIET))
        yy += 13
    return page(max(left + w + 170, at), yy + 4, out)


# ------------------------------------------------------------------------------------- 4. the changes of state
def changes(d: Data, st: States) -> tuple:
    """The states as levels of free energy, the changes between them as arrows, and how long a stay lasts."""
    kept = [i for i, n in enumerate(st.names) if n != "other"]
    share = np.array([st.share[i] for i in kept])
    free = -np.log(share / share.max())
    columns = np.array([st.of_frame == i for i in kept]).T
    draws = block_shares(d, columns)
    with np.errstate(divide="ignore", invalid="ignore"):
        spread = -np.log(draws / draws[:, [int(np.argmax(share))]])
    spread = np.where(np.isfinite(spread), spread, math.log(d.n))
    low, high = np.percentile(spread, 5, axis=0), np.percentile(spread, 95, axis=0)
    calm = settled(st.of_frame, frames_in(d, PATIENCE), d.run)
    out = head(d, "its states as levels, and the changes between them",
               f"a level is as high as −ln of the state's share of the frames; an arrow is a change that then lasts {PATIENCE} ns or more")
    left, y0, h = 70.0, 70.0, 170.0
    ceiling = max(3.0, math.ceil(float(max(high.max(), free.max())) + 0.5))

    def py(f: float) -> float:
        return y0 + h - min(f, ceiling) / ceiling * h

    for f in range(0, int(ceiling) + 1):
        out += [line(left, py(f), left + 150 * len(kept) + 10, py(f), "#eef0f2"), text(left - 8, py(f) + 3, f"{f}", 9, QUIET, "end")]
    out.append(f'<text x="{left - 34:.1f}" y="{y0 + h / 2:.1f}" font-size="9" fill="{QUIET}" font-style="italic" text-anchor="middle" '
               f'transform="rotate(-90 {left - 34:.1f} {y0 + h / 2:.1f})">free energy, kT</text>')
    centre = {}
    for n, i in enumerate(kept):
        x = left + 24 + n * 150
        shade = STATE_SHADES[i % len(STATE_SHADES)]
        centre[i] = x + 50
        stays = episodes(calm == i, d.run)
        out += [rect(x - 6, py(float(high[n])), 3, max(1.0, py(float(low[n])) - py(float(high[n]))), shade, 0.45),
                rect(x, py(float(free[n])) - 2, 100, 4, shade),
                text(x, py(float(free[n])) + 16, f"{st.names[i]}: {100 * share[n]:.0f} %", 10, bold=True),
                text(x, py(float(free[n])) + 29, f"{len(stays)} stay{'s' if len(stays) != 1 else ''}, {span(float(stays.mean()) * d.step_ns)} on average"
                     if len(stays) else "no lasting stay", 9, QUIET)]
    moves: dict = {}
    for f in views.changes_at(calm, d.run):
        moves[(int(calm[f]), int(calm[f + 1]))] = moves.get((int(calm[f]), int(calm[f + 1])), 0) + 1
    out.append('<defs><marker id="tip" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto">'
               f'<path d="M0 0 L8 4 L0 8 z" fill="{INK}"/></marker></defs>')
    for (a, b), count in sorted(moves.items()):
        if a not in centre or b not in centre:
            continue
        fa, fb = float(free[kept.index(a)]), float(free[kept.index(b)])
        bend = -34 if a < b else 34                         # there above, back below
        xa, xb = centre[a] + (30 if a < b else -30), centre[b] + (-30 if a < b else 30)
        ya, yb = py(fa) - 4 if a < b else py(fa) + 4, py(fb) - 4 if a < b else py(fb) + 4
        mx, my = (xa + xb) / 2, min(ya, yb) + bend if a < b else max(ya, yb) + bend + 30
        out += [f'<path d="M{xa:.1f} {ya:.1f} Q{mx:.1f} {my:.1f} {xb:.1f} {yb:.1f}" fill="none" stroke="{INK}" stroke-width="{0.8 + min(count, 12) * 0.22:.2f}" '
                f'marker-end="url(#tip)"/>',
                text(mx, my + (10 if a < b else 4), f"{count} ×", 9.5, INK, "middle")]
    # how long a stay lasts, frame by frame and with patience
    gx, gw = left + 150 * len(kept) + 110, 280.0
    total = d.n * d.step_ns
    top = math.log10(total)
    out.append(text(gx, y0 - 8, "stays at least this long, of all the stays of a state", 9.5, QUIET))
    for frac in (0.0, 0.5, 1.0):
        yy = y0 + h - frac * h
        out += [line(gx, yy, gx + gw, yy, "#eef0f2"), text(gx - 6, yy + 3, f"{100 * frac:.0f} %", 9, QUIET, "end")]
    for e in range(0, int(top) + 1):
        xx = gx + e / top * gw
        out += [line(xx, y0 + h, xx, y0 + h + 4, RULE), text(xx, y0 + h + 15, span(10 ** e * 1.0), 9, QUIET, "middle")]
    out.append(line(gx, y0 + h, gx + gw, y0 + h, RULE))
    for n, i in enumerate(kept):
        stays = np.sort(episodes(st.of_frame == i, d.run) * d.step_ns)
        if not len(stays):
            continue
        pts = [(gx, y0)]
        for j, t in enumerate(stays):
            xx = gx + math.log10(max(t, 1.0)) / top * gw
            pts += [(xx, y0 + h - (1 - j / len(stays)) * h), (xx, y0 + h - (1 - (j + 1) / len(stays)) * h)]
        out.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" fill="none" '
                   f'stroke="{STATE_SHADES[i % len(STATE_SHADES)]}" stroke-width="1.6"/>')
        out.append(text(gx + gw + 8, y0 + 12 + 14 * n, f"{st.names[i]}: {len(stays)} stays", 9.5, STATE_SHADES[i % len(STATE_SHADES)]))
    yy = y0 + h + 44
    counted = ", ".join(f"{len(views.changes_at(settled(st.of_frame, frames_in(d, p), d.run), d.run))} where the new state lasts {p} ns" for p in (5, 10, 50))
    for s in (f"Changes of state: {len(views.changes_at(st.of_frame, d.run))} counted frame by frame; {counted}.",
              "Counted frame by frame, a trajectory that hesitates at the border counts many times: rates need the patient count.",
              "Bar beside a level: 5th to 95th percentile of its height over frames drawn again in ten blocks. "
              "Few changes mean the heights are not yet free energies."):
        out.append(text(18, yy, s, 9.5, QUIET))
        yy += 13
    return page(gx + gw + 120, yy + 4, out)


# -------------------------------------------------------------------------------- 5. around a change of state
LONG = 100                          # ns: a stay this long is one the trajectory has settled into


def lasting_changes(state: np.ndarray, patience: int = LONG, run: "np.ndarray | None" = None) -> list:
    """(last frame of a stay that lasts, first frame of the next stay that lasts, from, to), where the two states differ.
    Between the two the trajectory hesitates. Of several trajectories, the changes within each."""
    if run is not None and len(run) and run[0] != run[-1]:
        out = []
        for r in np.unique(run):
            w = np.flatnonzero(run == r)
            out += [(a + int(w[0]), b + int(w[0]), s0, s1) for a, b, s0, s1 in lasting_changes(state[w], patience)]
        return out
    edges = np.r_[0, np.flatnonzero(np.diff(state) != 0) + 1, len(state)]
    stays = [(int(a), int(b), int(state[a])) for a, b in zip(edges[:-1], edges[1:]) if b - a >= patience]
    return [(b0 - 1, a1, s0, s1) for (a0, b0, s0), (a1, b1, s1) in zip(stays[:-1], stays[1:]) if s0 != s1]


def switching(runs: list, before: int = 20, after: int = 20, most: int = 4, longest: int = 400, lasting: float = LONG,
              pair: "tuple | None" = None) -> tuple:
    """``runs``: (Data, States) of trajectories of one system. The frames around each lasting change of state,
    one column a frame, from where the old state stops lasting to where the new one begins to; a bar marks where a
    contact settles, and the rows are in the order in which they do. ``lasting``: how many ns a stay has to last on
    both sides of a change. ``pair``: only the changes from the first of two states to the second, for a
    trajectory with many states; then the rows are the contacts that differ between those two."""
    d0, st0 = runs[0]
    occ = [d0.made[st0.of_frame == i].mean(axis=0) for i in (range(len(st0.names)) if pair is None else pair) if st0.names[i] != "other"]
    rows = [k for k in d0.rows() if max(o[k] for o in occ) - min(o[k] for o in occ) >= 0.2]
    keys = [d0.contacts[k]["key"] for k in rows]
    events = []
    for d, st in runs:
        have = {c["key"]: k for k, c in enumerate(d.contacts)}
        found = [c for c in lasting_changes(st.of_frame, frames_in(d, lasting), d.run) if pair is None or c[2:] == tuple(pair)]
        for f0, f1, a, b in found[:2 if pair is None else most]:
            lo, hi = max(0, f0 - before), min(d.n - 1, f1 + after)
            if hi - lo <= longest and len(events) < most:
                events.append((d, st, f0, f1, lo, hi, a, b, [have.get(key) for key in keys]))

    def settles(d: Data, k: "int | None", lo: int, hi: int) -> "int | None":
        """The first frame from which the contact is as it then stays: made in 8 of 10 frames, or in 2 at most."""
        if k is None:
            return None
        m = d.made[:, k].astype(float)
        was, then = m[lo:lo + 10].mean(), m[hi - 9:hi + 1].mean()
        if abs(then - was) < 0.5:
            return None
        for g in range(lo, hi - 8):
            if (m[g:g + 10].mean() >= 0.8 and m[g]) if then > was else (m[g:g + 10].mean() <= 0.2 and not m[g]):
                return g
        return None

    marks = [[settles(d, k, lo, hi) for k in ks] for d, st, f0, f1, lo, hi, a, b, ks in events]
    offsets = [[None if g is None else g - e[2] for g in m] for m, e in zip(marks, events)]
    med = [float(np.median([o[r] for o in offsets if o[r] is not None])) if any(o[r] is not None for o in offsets) else 1e9
           for r in range(len(rows))]
    order = sorted(range(len(rows)), key=lambda r: (med[r], rows[r]))
    cell, left, y0 = 2.6, 232.0, 96.0
    out = head(d0, "what happens around a change of state",
               f"one column is one frame ({d0.step_ns:g} ns), from {before} before the old state stops lasting to {after} after the new "
               "one begins to; a bar marks where a contact settles")
    for n, r in enumerate(order):
        out += name_cell(d0, rows[r], left - 8, y0 + n * 14 + 9.5)
    x = left
    yb = y0 + len(order) * 14 + 2
    for (d, st, f0, f1, lo, hi, a, b, ks), mark in zip(events, marks):
        pw = cell * (hi - lo + 1)
        told = [d.name.split(",")[-1].strip() + f", from {d.times[f0] / 1e6:.3f} µs; it hesitates for {span((f1 - f0 - 1) * d.step_ns)}",
                f"then {st.words[b]}"]
        if pair is not None:                                  # many states: say which trajectory, and no more
            run = int(d.runs[f0])
            told = [f"trajectory {run + 1}, from {(f0 - views.run_starts(d)[run]) * d.step_ns / 1000:.3f} µs", f"{st.names[a]} to {st.names[b]}"]
        out += [text(x, y0 - 26, told[0], 9.5, bold=True), text(x, y0 - 13, told[1], 9, QUIET)]
        advance = max(pw, text_width(told[0], 9.5) * 1.08, text_width(told[1], 9.0))
        out.append(rect(x + (f0 + 1 - lo) * cell, y0 - 6, (f1 - f0 - 1) * cell, 3, "#9aa5b1"))
        for n, r in enumerate(order):
            y = y0 + n * 14
            out.append(rect(x, y, pw, 11, GROUND))
            k = ks[r]
            if k is None:
                continue
            m = d.made[lo:hi + 1, k]
            start = None
            for j in range(len(m) + 1):
                if j < len(m) and m[j]:
                    start = j if start is None else start
                elif start is not None:
                    out.append(rect(x + start * cell, y, (j - start) * cell, 11, colour(d0.contacts[rows[r]]["kind"])))
                    start = None
            if mark[r] is not None:
                out.append(rect(x + (mark[r] - lo) * cell - 0.9, y - 2, 1.8, 15, INK))
        for f in (f0 + 1, f1):
            out.append(line(x + (f - lo) * cell, y0 - 3, x + (f - lo) * cell, yb, "#9aa5b1", 0.7, "2 2"))
        step = 20 if hi - lo < 120 else 50
        for t in range(-(before // step) * step, hi - f0 + 1, step):
            xx = x + (f0 + t - lo) * cell + cell / 2
            out += [line(xx, yb, xx, yb + 4, RULE), text(xx, yb + 15, f"{t * d.step_ns:+g}".replace("-", "−") if t else "0", 9, QUIET, "middle")]
        out.append(text(x + pw + 4, yb + 15, "ns", 9, QUIET, italic=True))
        x += advance + 34
    yy = yb + 38
    first = [(med[r], d0.label(rows[r])) for r in order if med[r] < 1e9]
    told = "; ".join(f"{name} ({t:+.0f} ns)".replace("-", "−") for t, name in first[:6])
    for s in (f"Rows: the contacts whose share differs by 20 % or more between the states of {d0.name.split(',')[-1].strip()}. Grey bar on "
              f"top: the hesitation, between two stays of {lasting:g} ns or more.",
              "Settles: the first frame from which a contact is made in 8 of the next 10 frames (or in 2 at most, for one that breaks).",
              f"Median over the changes drawn, counted from where the old state stops lasting: {told}." if told else
              "No contact settles within the frames drawn."):
        out.append(text(18, yy, s, 9.5, QUIET))
        yy += 13
    return page(max(x + 10, 760), yy + 4, out)


# ---------------------------------------------------------------- 6. the diagram, following the trajectory
def _contact_of(d: Data, tag: str) -> "int | None":
    """The row of the tables that an interaction of the library's figure is."""
    get = {k: v for k, v in re.findall(r'data-([a-z-]+)="([^"]*)"', tag)}
    chain, _, name = get.get("residue", ":").partition(":")
    number = "".join(re.findall(r"-?\d+", name)[-1:])
    atoms = set(get.get("ligand-atoms", "").split(","))
    best, pick = -1, None
    for k, c in enumerate(d.contacts):
        if (c["kind"], c["chain"], str(c["number"])) != (get.get("type"), chain, number):
            continue
        share = max(len(atoms & set(s)) for s in c["ligand_sets"])
        if share > best or (share == best and pick is not None and d.occ[k] > d.occ[pick]):
            best, pick = share, k
    return pick


def plain_diagram(d: Data, frame: int, **options):
    """The library's diagram of one frame with the contacts of the figures, and no share on them."""
    top = read_structure(d.topology)
    one = views.with_coords(top, d.frame_xyz(frame))
    classes = views.classes_of(top, d.ligand, d.smiles, d.partners)
    by_key = {c["key"]: k for k, c in enumerate(d.contacts)}
    rows = [r for r in views.rows_of(one, d.ligand, d.smiles, d.partners)
            if d.occ[by_key.get(repr(views.key_of(r, classes)), 0)] >= views.SHOWN and repr(views.key_of(r, classes)) in by_key]
    return views.diagram_of(one, d.ligand, d.smiles, d.partners, rows).render(**options)


def playing(d: Data, st: States, bins: int = 100, seconds: float = 24.0, at: "int | None" = None, scale: float = 1.0,
            bar: bool = True) -> tuple:
    """The library's diagram with every line as strong as the share of a stretch of the trajectory that makes its
    contact, stretch after stretch: an animation inside the file (SMIL), nothing to install. ``at``: one stretch,
    still, as a frame of the film."""
    shown = d.rows()
    frame = int(np.argmax(d.made[:, shown].sum(axis=1) + 1e-3 * np.where(d.made, d.occ, 1 - d.occ).sum(axis=1)))
    res = plain_diagram(d, frame, caption=False, burial=False, legend=False, on_unreadable="render")
    which = np.minimum((np.arange(d.n) * bins) // d.n, bins - 1)
    per = np.bincount(which, minlength=bins)
    body, w, h = views.inner(res.svg)
    drawn = 0

    def animate(m: "re.Match") -> str:
        nonlocal drawn
        k = _contact_of(d, m.group(0))
        if k is None:
            return m.group(0)
        drawn += 1
        share = np.bincount(which, weights=d.made[:, k].astype(float), minlength=bins) / per
        strength = np.round(0.05 + 0.95 * share, 2)
        if at is not None:
            return m.group(0)[:-1] + f' opacity="{strength[at]:g}">'
        values = ";".join(f"{v:g}" for v in [*strength, strength[0]])
        return (m.group(0) + f'<animate attributeName="opacity" dur="{seconds:g}s" repeatCount="indefinite" calcMode="linear" '
                f'values="{values}"/>')

    body = re.sub(r'<g class="interaction [^>]*>', animate, body)
    out = [f'<g transform="scale({scale:g})">{body}</g>']
    y = h * scale + 8
    width = max(w * scale, 420.0 if bar and at is None else 0.0)
    if bar:
        left, bw = 62.0, width - 112.0
        out += views.ribbon(d, st, left, y, bw, bins)
        yb = y + 15 * len(st.names) + 2
        out += views.time_axis(d, left, yb, bw)
        cursor = (f'<rect x="{left + (at + 0.5) / bins * bw - 1:.1f}" y="{y - 3:.1f}" width="2" height="{yb - y + 6:.1f}" fill="{INK}"/>'
                  if at is not None else
                  f'<rect x="{left:.1f}" y="{y - 3:.1f}" width="2" height="{yb - y + 6:.1f}" fill="{INK}">'
                  f'<animate attributeName="x" dur="{seconds:g}s" repeatCount="indefinite" from="{left:.1f}" to="{left + bw:.1f}"/></rect>')
        out.append(cursor)
        y = yb + 24
    return page(width, y, out)[0], width, y, drawn, frame


def film(d: Data, st: States, moments: int = 4, bins: int = 100) -> tuple:
    """Still frames of playing(): what the animation shows at some stretches, side by side. Where a file cannot
    move, this is the figure."""
    calm = settled(st.of_frame, frames_in(d, PATIENCE), d.run)
    which = np.minimum((np.arange(d.n) * bins) // d.n, bins - 1)
    edges = sorted({int(which[f]) for f in views.changes_at(calm, d.run)})
    picks = sorted({bins // 8, *(max(0, e - 1) for e in edges), *(min(bins - 1, e + 1) for e in edges), bins - bins // 8})
    while len(picks) > moments and len(edges) <= 2:                   # keep the ends and what lies nearest a change
        picks.pop(len(picks) // 2 if not edges else int(np.argmax([min(abs(p - e) for e in edges) for p in picks])))
    of = {}
    if len(edges) > 2:                                # many changes: for each of the largest states the stretch most in it
        per = np.maximum(np.bincount(which, minlength=bins), 1)
        picks = []
        for i in sorted(range(len(st.names)), key=lambda i: -st.share[i]):
            best = int(np.argmax(np.bincount(which, weights=(st.of_frame == i).astype(float), minlength=bins) / per))
            if st.names[i] != "other" and best not in picks and len(picks) < moments:
                picks.append(best)
                of[best] = st.names[i]
    out = head(d, "the diagram, following the trajectory",
               f"still frames of an animation that runs inside the file: a line is as strong as the share of {d.n // bins} frames that "
               "make its contact")
    x, tall = 18.0, 0.0
    for p in picks:
        svg, w, h, drawn, frame = playing(d, st, bins, at=p, scale=0.8, bar=True)
        out.append(f'<g transform="translate({x:.1f} 58)">{views.inner(svg)[0]}</g>')
        f = min(d.n - 1, int((p + 0.5) * d.n / bins))
        t = d.times[f] / 1e6
        said = f"at {t:.2f} µs" if d.n_runs == 1 else f"trajectory {int(d.runs[f]) + 1}, at {(f - views.run_starts(d)[int(d.runs[f])]) * d.step_ns / 1000:.2f} µs"
        out.append(text(x, 54, said + (f": mostly {of[p]}" if p in of else ""), 10, bold=True))
        x += w + 14
        tall = max(tall, h)
    out.append(text(18, 58 + tall + 12, "Every frame is drawn on one structure, the frame that makes most of the contacts; a contact it "
                    "does not make is not in the film.", 9.5, QUIET))
    return page(x, 58 + tall + 22, out)


# ------------------------------------------------------------------------- 7. an open book of a trajectory
def touched(d: Data, within: float = 4.5) -> dict:
    """For every residue, the share of the frames in which a heavy atom of it is within 4.5 angstrom of one of
    the ligand's: the rule by which the library's book says a residue is at the pocket, frame by frame."""
    top = read_structure(d.topology)
    lig = [a.index for _, a in views.ligand_atoms(top, d.ligand, d.partners) if a.element not in ("H", "D")]
    rest = [a for a in top.atoms if a.element not in ("H", "D") and a.index not in set(lig)]
    index = np.array([a.index for a in rest])
    names = sorted({(a.chain, a.resnum, a.icode) for a in rest})
    of = np.array([names.index((a.chain, a.resnum, a.icode)) for a in rest])
    count = np.zeros(len(names))
    n = 0
    for x in d.frames_xyz():
        close = (np.linalg.norm(x[index][:, None, :] - x[lig][None, :, :], axis=2) < within).any(axis=1)
        count[np.unique(of[close])] += 1
        n += 1
    return {name: c / n for name, c in zip(names, count)}


def book(d: Data, st: States, over: str = "poses", every: int = 50, panels: str = "cd", leave: tuple = ()) -> tuple:
    """The library's open book of the frame that is typical of the trajectory, with what the other frames add:
    the pocket coloured by the share of the frames in which a residue touches the ligand, and over panel c either
    the ligand of every 50th frame, in the colour of its state (``over="poses"``), or where the ligand's atoms are
    as a free energy, -ln of the share of them in each cell (``over="energy"``). ``leave``: the names of states
    whose frames are not drawn over panel c, for a ligand that is not in the pocket in all of them.

    The book is ``Diagram.book()`` itself. Two things it cannot be told yet are told here from outside, by wrapping
    three of its functions for the one call: a colouring by numbers of our own, and something more to draw in panel c.
    """
    from bindview.openbook import ligand as lib

    frame = d.typical()
    _, dia = frame_diagram(d, frame, caption=False, burial=False, on_unreadable="render")
    share = touched(d)
    xyz = views.fitted_ligand(d)                              # on the pocket of that same frame
    ref = xyz[frame]
    bonds = [(i, j) for i in range(len(ref)) for j in range(i + 1, len(ref)) if np.linalg.norm(ref[i] - ref[j]) < 1.9]
    seen: dict = {}
    piece0, turned0, close0, colours0 = lib.piece, lib.turned, lib.close_up, lib.COLOURS

    def piece(cx):
        out = piece0(cx)
        values = {r.index: round(100 * share.get((r.chain, r.number, r.icode), 0.0)) for r in out.residues if r.side == 0}
        out.given["frames"] = (f"in contact with the ligand, % of the {d.n:,} {d.of}", {i: v for i, v in values.items() if v >= 1})
        return out

    def turned(cx, low):
        seen.update(cx=cx, low=low)
        return turned0(cx, low)

    def close_up(cx, view, bounds, scale, *rest, **more):
        svg = close0(cx, view, bounds, scale, *rest, **more)
        x0, x1, y0, y1 = bounds

        def px(points: np.ndarray) -> np.ndarray:
            shut = (points - cx.centre) @ cx.axes.T
            v = np.stack([-shut[..., 2], shut[..., 1], shut[..., 0]], axis=-1) if seen["low"] else \
                np.stack([shut[..., 2], shut[..., 1], -shut[..., 0]], axis=-1)
            return np.stack([(v[..., 0] - x0) * scale, 30.0 + (y1 - v[..., 1]) * scale], axis=-1)

        extra = []
        if over == "poses":
            for f in range(0, d.n, every):
                if st.names[int(st.of_frame[f])] in leave:
                    continue
                q = px(xyz[f])
                shade = STATE_SHADES[int(st.of_frame[f]) % len(STATE_SHADES)]
                extra.append(f'<path d="{" ".join(f"M{q[i][0]:.1f} {q[i][1]:.1f}L{q[j][0]:.1f} {q[j][1]:.1f}" for i, j in bonds)}" '
                             f'fill="none" stroke="{shade}" stroke-width="1.3" stroke-opacity="0.4" stroke-linecap="round"/>')
        else:
            q = px(xyz).reshape(-1, 2)
            size = 0.5 * scale                                # half an angstrom
            w, h = (x1 - x0) * scale, (y1 - y0) * scale
            counts = np.histogram2d(q[:, 0], q[:, 1] - 30.0, [np.arange(0, w + size, size), np.arange(0, h + size, size)])[0]
            free = -np.log(np.maximum(counts, 1e-12) / counts.max())
            for i, j in zip(*np.nonzero(counts)):
                band = int(free[i, j])
                if band < len(HEAT):
                    extra.append(f'<rect x="{i * size:.1f}" y="{30 + j * size:.1f}" width="{size + 0.2:.1f}" height="{size + 0.2:.1f}" '
                                 f'fill="{HEAT[band]}" fill-opacity="0.78"/>')
        at = svg.index('<g class="res"') if '<g class="res"' in svg else svg.rindex("</svg>")
        return svg[:at] + "".join(extra) + svg[at:]

    lib.piece, lib.turned, lib.close_up, lib.COLOURS = piece, turned, close_up, (*colours0, "frames")
    try:
        made = dia.book(colour="frames", panels=panels, interactive=False,
                        title=f"{d.name}: its pocket opened like a book, over {d.n:,} {d.of}")
    finally:
        lib.piece, lib.turned, lib.close_up, lib.COLOURS = piece0, turned0, close0, colours0
    body, w, h = views.inner(made.svg)
    top = 52.0
    sub = (f"the library's open book of the frame at {d.times[frame] / 1e6:.3f} µs; the colour of the pocket and what lies over "
           "panel c are counted over the trajectory")
    out = head(d, "its pocket opened like a book, over all its " + d.of, sub)
    out.append(f'<g transform="translate(18 {top})">{body}</g>')
    y = top + h + 4
    wide = max(w + 36, 36 + text_width(sub, 9.5), 36 + 1.08 * text_width(f"{d.name}: its pocket opened like a book, over all its {d.of}", 12.5))
    if over == "poses":
        x = 18.0
        out.append(text(x, y + 9, f"Thin lines in c: the ligand in every {every}th frame, each frame's pocket laid on that of the frame drawn.",
                        9.5, QUIET))
        y += 15
        for i, name in enumerate(st.names):
            words = f"{name}: {st.words[i]} ({100 * st.share[i]:.0f} %)" + (", not drawn" if name in leave else "")
            out += [line(x, y + 6, x + 18, y + 6, STATE_SHADES[i % len(STATE_SHADES)], 2.0), text(x + 24, y + 9, words, 9.5, QUIET)]
            x += 34 + text_width(words, 9.5)
        y += 16
        wide = max(wide, x)
    else:
        for words in ("Squares in c: where the ligand's atoms are over all frames, each frame's pocket laid on that of the",
                      "frame drawn. kT above the most visited half ångström:"):
            out.append(text(18, y + 9, words, 9.5, QUIET))
            wide = max(wide, 36 + text_width(words, 9.5))
            y += 13
        x = 18.0
        for band, shade in enumerate(HEAT):
            out += [rect(x, y + 2, 16, 11, shade, 0.78), text(x + 21, y + 11, f"{band} to {band + 1}", 9.5, QUIET)]
            x += 70
        y += 18
    return page(wide, y + 6, out)


HEAT = ("#7f2704", "#d94801", "#f16913", "#fd8d3c", "#fdbe85")        # 0 to 5 kT above the lowest, the darkest lowest


# ------------------------------------------------------------- 8. where the ligand's rotatable bonds point
def torsions(d: Data, st: States) -> tuple:
    """The library's diagram with a number on every bond the ligand can turn about, and for each a dial: how
    often the bond points where, over the frames, state by state."""
    xyz, names = d.ligand_xyz, d.ligand_names
    ref = xyz[d.typical()]
    n = len(names)
    near = {i: [j for j in range(n) if j != i and np.linalg.norm(ref[i] - ref[j]) < 1.9] for i in range(n)}

    def in_ring(a: int, b: int) -> bool:
        todo, seen = [a], {a}
        while todo:
            i = todo.pop()
            for j in near[i]:
                if (i, j) in ((a, b), (b, a)) or j in seen:
                    continue
                if j == b:
                    return True
                seen.add(j)
                todo.append(j)
        return False

    turning = [(b, c) for b in range(n) for c in near[b] if b < c and len(near[b]) > 1 and len(near[c]) > 1 and not in_ring(b, c)]

    def angle(a: int, b: int, c: int, e: int) -> np.ndarray:
        b1, b2, b3 = xyz[:, b] - xyz[:, a], xyz[:, c] - xyz[:, b], xyz[:, e] - xyz[:, c]
        n1, n2 = np.cross(b1, b2), np.cross(b2, b3)
        m1 = np.cross(n1, b2 / np.linalg.norm(b2, axis=1, keepdims=True))
        return np.degrees(np.arctan2((m1 * n2).sum(axis=1), (n1 * n2).sum(axis=1)))

    frame = d.typical()
    res, _ = frame_diagram(d, frame, caption=False, burial=False, on_unreadable="render")
    body, w, h = views.inner(res.svg)
    top = 50.0
    out = head(d, "where the ligand's bonds point",
               f"a dial for every bond the ligand can turn about: how often it points where over the {d.of}, a wedge for every 15°, "
               "state by state")
    marks, dials = [], []
    kept = [i for i, name in enumerate(st.names) if name != "other"]
    size, gap = 27.0, 92.0
    for number, (b, c) in enumerate(turning, start=1):
        a = min((j for j in near[b] if j != c), key=lambda j: names[j])
        e = min((j for j in near[c] if j != b), key=lambda j: names[j])
        phi = angle(a, b, c, e)
        if names[b] in res.atoms and names[c] in res.atoms:
            (xb, yb), (xc, yc) = res.atoms[names[b]], res.atoms[names[c]]
            mx, my = 18 + (xb + xc) / 2, top + (yb + yc) / 2
            marks += [f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="6.4" fill="#ffffff" stroke="{INK}" stroke-width="0.9"/>',
                      text(mx, my + 3.1, str(number), 8.5, INK, "middle", bold=True)]
        col, row = (number - 1) % 8, (number - 1) // 8
        cx, cy = 18 + size + 8 + col * gap, top + h + 44 + row * (2 * size + 46)
        dial = [f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{size:.1f}" fill="#fbfbfc" stroke="{RULE}" stroke-width="0.8"/>',
                line(cx, cy - size - 3, cx, cy - size + 3, QUIET, 0.8), text(cx, cy - size - 6, "0°", 8, QUIET, "middle")]
        edges = np.arange(-180, 181, 15)
        peak = max(float(np.histogram(phi[st.of_frame == i], edges)[0].max()) / max(1, int((st.of_frame == i).sum())) for i in kept)
        for i in kept:
            share = np.histogram(phi[st.of_frame == i], edges)[0] / max(1, int((st.of_frame == i).sum()))
            shade = STATE_SHADES[i % len(STATE_SHADES)]
            for lo, v in zip(edges[:-1], share):
                if v <= 0:
                    continue
                r = size * math.sqrt(v / peak)                  # the area of a wedge is the share
                a0, a1 = math.radians(lo - 90), math.radians(lo + 15 - 90)
                dial.append(f'<path d="M{cx:.1f} {cy:.1f}L{cx + r * math.cos(a0):.1f} {cy + r * math.sin(a0):.1f}A{r:.1f} {r:.1f} 0 0 1 '
                            f'{cx + r * math.cos(a1):.1f} {cy + r * math.sin(a1):.1f}Z" fill="{shade}" fill-opacity="0.55"/>')
        dial += [f'<circle cx="{cx - size + 2:.1f}" cy="{cy - size + 2:.1f}" r="6.4" fill="#ffffff" stroke="{INK}" stroke-width="0.9"/>',
                 text(cx - size + 2, cy - size + 5.1, str(number), 8.5, INK, "middle", bold=True),
                 text(cx, cy + size + 13, f"{names[a]}–{names[b]}–{names[c]}–{names[e]}", 8.5, QUIET, "middle")]
        dials += dial
    out.append(f'<g transform="translate(18 {top})">{body}</g>')
    out += marks + dials
    rows = (len(turning) + 7) // 8
    y = top + h + 44 + rows * (2 * size + 46) - size + 6
    x = 18.0
    for i in kept:
        words = f"{st.names[i]}: {st.words[i]}"
        out += [rect(x, y, 14, 10, STATE_SHADES[i % len(STATE_SHADES)], 0.55), text(x + 19, y + 9, words, 9.5, QUIET)]
        x += 34 + text_width(words, 9.5)
    out.append(text(18, y + 26, "A bond is one the ligand can turn about if it is in no ring and has another atom at both ends, hydrogens aside; "
                    "the angle is that of the four atoms named.", 9.5, QUIET))
    return page(max(w + 36, 18 + 8 * gap, x), y + 34, out)
