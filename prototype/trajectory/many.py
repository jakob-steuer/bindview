"""Views for trajectories that go between several states many times. SKETCHES, to choose from.

    runs(d, st)       every trajectory as a row: which state it is in, against time
    network(d, st)    the states as discs as large as their share, the changes between them as arrows, and the
                      table of the changes: how many, how likely from a state, how long the hesitation
    order(d, st)      over all changes between two states: which contact comes first

The tables come from prep.py (one trajectory or several read as one), the states from ``views.find_states``.
What is counted, as in more.py: a change of state counts where the new state then lasts ``PATIENCE`` ns; between
the last frame of the old stay that lasts and the first of the new one the trajectory hesitates. A stay that
touches the start or the end of its trajectory is cut short by it, and is said to be.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import views  # noqa: E402
from more import PATIENCE, frames_in, lasting_changes, settled  # noqa: E402
from views import (INK, QUIET, RULE, GROUND, STATE_SHADES, Data, States, colour, head, line, name_cell, page, rect, span,  # noqa: E402
                   text)

from bindview.textmetrics import text_width  # noqa: E402

OTHER = "#b6bcc4"


def shade(st: States, i: int) -> str:
    return OTHER if st.names[i] == "other" else STATE_SHADES[i % len(STATE_SHADES)]


def stays_of(d: Data, st: States, ns: float = PATIENCE) -> list:
    """(state, first frame, frames, cut): the stays once every stay shorter than ``ns`` is given to the one before
    it; ``cut`` where the stay touches the start or the end of its trajectory."""
    calm = settled(st.of_frame, frames_in(d, ns), d.run)
    runs_ = d.runs
    edge = np.flatnonzero((np.diff(calm) != 0) | (np.diff(runs_) != 0)) + 1
    starts, ends = np.r_[0, edge], np.r_[edge, d.n]
    first = {int(np.flatnonzero(runs_ == r)[0]) for r in np.unique(runs_)}
    last = {int(np.flatnonzero(runs_ == r)[-1]) + 1 for r in np.unique(runs_)}
    return [(int(calm[a]), int(a), int(b - a), a in first or b in last) for a, b in zip(starts, ends)]


def changes_of(d: Data, st: States, ns: float = PATIENCE) -> list:
    """(last frame of the old stay that lasts, first frame of the new one, from, to) of every change."""
    return lasting_changes(st.of_frame, frames_in(d, ns), d.run)


def short(ns: float) -> str:
    return f"{ns:.1f} ns" if ns < 10 else span(ns)


# ---------------------------------------------------------------------------------- 1. every trajectory as a row
def runs(d: Data, st: States, bins: int = 240, most: int = 60) -> tuple:
    """One row for each trajectory, as long as the trajectory: the state of each stretch of it, as dark as the share
    of the stretch's frames that are in that state."""
    ids = np.unique(d.runs)
    shown = ids[:most]
    lengths = {int(r): int((d.runs == r).sum()) for r in ids}
    longest = max(lengths.values())
    left, w, row = 76.0, 620.0, 13.0
    out = head(d, "the state of every trajectory, against time",
               f"one row a trajectory; a stretch is {longest / bins * d.step_ns:.0f} ns and has the colour of the state most of its frames are in"
               + (f"; the first {most} of {len(ids)} trajectories" if len(ids) > most else ""))
    x, y = left, 52.0
    for i, name in enumerate(st.names):
        label = f"{name}  {100 * st.share[i]:.0f} %"
        if x + 16 + text_width(label, 9.5) > left + w + 90:        # many states: the legend goes on in a new line
            x, y = left, y + 16
        out += [rect(x, y, 11, 11, shade(st, i)), text(x + 16, y + 9.5, label, 9.5, QUIET)]
        x += 16 + text_width(label, 9.5) + 18
    y += 26.0
    for r in shown:
        w_ = np.flatnonzero(d.runs == r)
        state = st.of_frame[w_]
        n = len(state)
        nb = max(1, int(round(bins * n / longest)))
        which = np.minimum((np.arange(n) * nb) // n, nb - 1)
        out += [text(left - 8, y + 9.5, f"{int(r) + 1}", 9.5, QUIET, "end"), rect(left, y, w * n / longest, 11, GROUND)]
        counts = np.array([np.bincount(which, weights=(state == i).astype(float), minlength=nb) for i in range(len(st.names))])
        top = counts.argmax(axis=0)
        part = counts.max(axis=0) / np.maximum(np.bincount(which, minlength=nb), 1)
        cell = w / bins
        start = 0
        for b in range(1, nb + 1):                                # neighbours of one state and darkness as one
            if b == nb or top[b] != top[start] or round(part[b] * 5) != round(part[start] * 5):
                out.append(rect(left + start * cell, y, (b - start) * cell + 0.3, 11, shade(st, int(top[start])),
                                0.35 + 0.65 * round(part[start] * 5) / 5))
                start = b
        moves = sum(1 for g, f, a, b in changes_of(d.one(int(r)) if d.run is not None else d,
                                                   States(st.switches, state, st.names, st.share, st.words)))
        out.append(text(left + w * n / longest + 8, y + 9.5, f"{moves} change{'s' if moves != 1 else ''}", 9, QUIET))
        y += row
    total = longest * d.step_ns
    step = 10 ** math.floor(math.log10(total)) / 2
    while total / step > 8:
        step *= 2
    out.append(line(left, y + 3, left + w, y + 3, RULE))
    t = 0.0
    while t <= total + 1e-6:
        px = left + t / total * w
        out += [line(px, y + 3, px, y + 7, RULE), text(px, y + 18, f"{t / 1000:g}" if total >= 1000 else f"{t:g}", 9, QUIET, "middle")]
        t += step
    out.append(text(left + w + 8, y + 18, "µs" if total >= 1000 else "ns", 9, QUIET, italic=True))
    out.append(text(18, y + 38, f"Changes: those after which the new state lasts {PATIENCE} ns or more. Trajectory numbers are the order they were read in.",
                    9.5, QUIET))
    return page(left + w + 96, y + 50, out)


# ------------------------------------------------------------------------------ 2. the states and their changes
def network(d: Data, st: States) -> tuple:
    """The states as discs, the area of each its share of the frames, and an arrow for the changes from one to
    another, as wide as they are many. Beside it the same as a table, with what the picture cannot hold: of the
    stays in a state that end, the share that end in each other state, and how long the trajectory hesitates."""
    n = len(st.names)
    stays = stays_of(d, st)
    moves = changes_of(d, st)
    count = np.zeros((n, n), dtype=int)
    wait: dict = {}
    for g, f, a, b in moves:
        count[a, b] += 1
        wait.setdefault((a, b), []).append((f - g - 1) * d.step_ns)
    # around a circle: the largest at the top, then each time the state that changes most with the last one placed
    todo, order = set(range(n)), [int(np.argmax(st.share))]
    todo.discard(order[0])
    while todo:
        nxt = max(todo, key=lambda j: (count[order[-1], j] + count[j, order[-1]], st.share[j]))
        order.append(nxt)
        todo.discard(nxt)
    R = 0.0 if n == 1 else 120.0 if n <= 4 else 150.0 if n <= 6 else 190.0
    cx, cy = (230.0, 250.0) if n <= 6 else (330.0, 310.0)
    pos = {s: (cx + R * math.sin(2 * math.pi * i / n), cy - R * math.cos(2 * math.pi * i / n)) for i, s in enumerate(order)}
    radius = {s: 10 + (52 if n <= 6 else 70) * math.sqrt(st.share[s]) for s in range(n)}
    out = head(d, "its states and the changes between them",
               f"a disc's area is the state's share of the {d.n:,} frames; an arrow's width is the number of changes that then last {PATIENCE} ns or more")
    out.append('<defs><marker id="head" viewBox="0 0 8 8" refX="6.5" refY="4" markerUnits="userSpaceOnUse" markerWidth="11" markerHeight="11" orient="auto">'
               f'<path d="M0 0 L8 4 L0 8 z" fill="{INK}"/></marker></defs>')
    most = max(1, int(count.max()))
    crowded = n > 6                                           # then only the arrows that count get a number
    for a in range(n):
        for b in range(n):
            if a == b or not count[a, b]:
                continue
            (xa, ya), (xb, yb) = pos[a], pos[b]
            dx, dy = xb - xa, yb - ya
            length = math.hypot(dx, dy) or 1.0
            ux, uy = dx / length, dy / length
            nx, ny = -uy, ux                                          # to the right of the way there: there and back apart
            off = 7.0 if not crowded else 4.0
            sx, sy = xa + ux * (radius[a] + 3) + nx * off, ya + uy * (radius[a] + 3) + ny * off
            ex, ey = xb - ux * (radius[b] + 7) + nx * off, yb - uy * (radius[b] + 7) + ny * off
            bow = 16.0 if not crowded else 9.0
            mx, my = (sx + ex) / 2 + nx * bow, (sy + ey) / 2 + ny * bow
            width = 0.9 + 5.0 * count[a, b] / most
            said = not crowded or count[a, b] >= max(2, 0.2 * most)
            out.append(f'<path d="M{sx:.1f} {sy:.1f} Q{mx:.1f} {my:.1f} {ex:.1f} {ey:.1f}" fill="none" stroke="{INK}" '
                       f'stroke-opacity="{0.75 if said else 0.28}" stroke-width="{width:.2f}" marker-end="url(#head)"/>')
            if said:
                lx, ly = (sx + 2 * mx + ex) / 4 + nx * 7, (sy + 2 * my + ey) / 4 + ny * 7
                out += [f'<rect x="{lx - 9:.1f}" y="{ly - 7:.1f}" width="18" height="12" fill="#ffffff" fill-opacity="0.85"/>',
                        text(lx, ly + 3, f"{count[a, b]}", 9.5, INK, "middle", bold=True)]
    for s in range(n):
        x, y = pos[s]
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius[s]:.1f}" fill="{shade(st, s)}" fill-opacity="0.9"/>')
        number = st.names[s].replace("state ", "")
        if n <= 4 and radius[s] >= 30:                        # room in the disc for the name and the share
            out += [text(x, y - 3, st.names[s], 10.5, "#ffffff", "middle", bold=True),
                    text(x, y + 9, f"{100 * st.share[s]:.0f} %", 9.5, "#ffffff", "middle")]
            continue
        if number != "other":
            out.append(text(x, y + 3.5, number, 10.5, "#ffffff", "middle", bold=True))
        ox, oy = (x - cx, y - cy) if R else (0.0, 1.0)        # the name outside the ring, away from its middle
        far = math.hypot(ox, oy) or 1.0
        ox, oy = ox / far, oy / far
        lx, ly = x + ox * (radius[s] + 8), y + oy * (radius[s] + 12) + 3
        anchor = "start" if ox > 0.3 else "end" if ox < -0.3 else "middle"
        out.append(text(lx, ly, f"{st.names[s]}  {100 * st.share[s]:.0f} %", 10, INK, anchor, bold=True))
    # the table
    tx, ty = 2 * cx + 40, 78.0
    cols = [0, 150, 205, 300, 392]
    for c, h in zip(cols, ("change", "times", "of the stays that end", "hesitates, median", "longest")):
        out.append(text(tx + c, ty, h, 9.5, QUIET))
    out.append(line(tx, ty + 5, tx + 440, ty + 5, RULE))
    ty += 19
    listed = sorted(((a, b) for a in range(n) for b in range(n) if count[a, b]), key=lambda ab: (-count[ab], ab))
    for a, b in listed[:14]:
        leaves = int(count[a].sum())
        w_ = np.array(wait[(a, b)])
        out += [rect(tx, ty - 8.5, 9, 9, shade(st, a)), text(tx + 13, ty, f"{st.names[a]} →", 9.5), rect(tx + 70, ty - 8.5, 9, 9, shade(st, b)),
                text(tx + 83, ty, st.names[b], 9.5), text(tx + cols[1] + 28, ty, f"{count[a, b]}", 9.5, anchor="end"),
                text(tx + cols[2] + 60, ty, f"{100 * count[a, b] / leaves:.0f} % of {leaves}", 9.5, anchor="end"),
                text(tx + cols[3] + 60, ty, short(float(np.median(w_))), 9.5, anchor="end"),
                text(tx + cols[4] + 40, ty, short(float(w_.max())), 9.5, anchor="end")]
        ty += 14
    if len(listed) > 14:
        out.append(text(tx, ty, f"and {len(listed) - 14} more pairs of states, with {sum(int(count[ab]) for ab in listed[14:])} changes", 9.5, QUIET))
        ty += 14
    if not listed:
        out.append(text(tx, ty, "no change of state that lasts", 9.5, QUIET))
        ty += 14
    ty += 12
    cols = [0, 100, 160, 250, 340]
    for c, h in zip(cols, ("state", "stays", "median stay", "longest", "leaves once in")):
        out.append(text(tx + c, ty, h, 9.5, QUIET))
    out.append(line(tx, ty + 5, tx + 440, ty + 5, RULE))
    ty += 19
    for s in order:
        mine = np.array([frames for state, _, frames, cut in stays if state == s], dtype=float) * d.step_ns
        cut = sum(1 for state, _, _, c in stays if state == s and c)
        time_in = float((st.of_frame == s).sum()) * d.step_ns
        leaves = int(count[s].sum())
        out += [rect(tx, ty - 8.5, 9, 9, shade(st, s)), text(tx + 13, ty, st.names[s], 9.5),
                text(tx + cols[1] + 26, ty, f"{len(mine)}", 9.5, anchor="end"),
                text(tx + cols[2] + 56, ty, short(float(np.median(mine))) if len(mine) else "", 9.5, anchor="end"),
                text(tx + cols[3] + 40, ty, short(float(mine.max())) if len(mine) else "", 9.5, anchor="end"),
                text(tx + cols[4] + 66, ty, short(time_in / leaves) if leaves else "never left", 9.5, anchor="end"),
                text(tx + cols[4] + 74, ty, f"({cut} cut)" if cut else "", 9, QUIET)]
        ty += 14
    notes = [f"{len(moves)} changes in {span(d.n * d.step_ns)} of {d.n_runs} trajector{'ies' if d.n_runs != 1 else 'y'}. "
             "Hesitates: from the last frame of the old stay that lasts to the first of the new one.",
             "Leaves once in: the time spent in a state over the changes out of it. Cut: stays that the start or the end of a trajectory cuts short.",
             "Changes there and back in like numbers are what an equilibrium looks like; a one-way arrow says the trajectories are still on their way."]
    yy = max(ty + 10, cy + R + (96 if n <= 6 else 80))
    for s in notes:
        out.append(text(18, yy, s, 9.5, QUIET))
        yy += 13
    return page(tx + 470, yy + 4, out)


# ------------------------------------------------------------- 3. which contact comes first, over all the changes
def settles(column: np.ndarray, start: int, stop: int, made: bool) -> "int | None":
    """The first frame from ``start`` on from which the contact is made (or not made) in 8 of the next 10 frames;
    none where it is so from the first frame on, for then it settled before what is looked at."""
    want = column if made else ~column
    for t in range(max(0, start), min(stop, len(want) - 10)):
        if want[t] and want[t:t + 10].sum() >= 8:
            return t if t > start else None
    return None


def order(d: Data, st: States, least: int = 5, apart: float = 0.3, pairs: int = 2) -> tuple:
    """For the changes between two states that happen ``least`` times or more: the contacts whose share differs by
    ``apart`` or more between the two states, and for each when it settles, in every change, against the frame at
    which the new state begins to last. A box holds the middle half of the changes, the tick is the median, the
    dots are the changes. Drawn for the ``pairs`` most frequent changes in which a contact settles at all."""
    moves = changes_of(d, st)
    by: dict = {}
    for g, f, a, b in moves:
        by.setdefault((a, b), []).append((g, f))
    calm = settled(st.of_frame, frames_in(d, PATIENCE), d.run)
    first_of = {int(r): int(np.flatnonzero(d.runs == r)[0]) for r in np.unique(d.runs)}
    last_of = {int(r): int(np.flatnonzero(d.runs == r)[-1]) + 1 for r in np.unique(d.runs)}
    found = []
    for a, b in sorted((ab for ab in by if len(by[ab]) >= least), key=lambda ab: -len(by[ab])):
        events = by[(a, b)]
        occ_a, occ_b = d.made[calm == a].mean(axis=0), d.made[calm == b].mean(axis=0)
        differ = [k for k in range(len(d.contacts)) if abs(occ_b[k] - occ_a[k]) >= apart]
        reach = max(frames_in(d, 20), int(np.percentile([f - g for g, f in events], 90)) + frames_in(d, 5))
        rows = []
        for k in differ:
            gained = occ_b[k] > occ_a[k]
            times = []
            for g, f in events:
                run = int(d.runs[f])
                lo, hi = max(first_of[run], g - reach), min(last_of[run], f + reach)
                t = settles(d.made[lo:hi, k], 0, hi - lo, bool(gained))
                if t is not None:
                    times.append((lo + t - f) * d.step_ns)
            if len(times) >= max(3, len(events) // 2):
                rows.append((float(np.median(times)), k, bool(gained), np.array(times)))
        if rows:
            found.append((a, b, events, sorted(rows, key=lambda r: r[0]), reach))
        if len(found) == pairs:
            break
    title = "which contact comes first at a change of state"
    out = head(d, title, "over all changes from one state to another: when each contact that differs between the two settles, "
                         "against the frame from which the new state lasts")
    wide = max(780.0, text_width(f"{d.name}: {title}", 12.5) * 1.1 + 40)
    if not found:
        often = sum(1 for ab in by if len(by[ab]) >= least)
        for n, s_ in enumerate((f"{len(moves)} changes of state, {often} kinds of change that happen {least} times or more.",
                                f"In none of them does a contact whose share differs by {100 * apart:.0f} % or more between the two states settle in "
                                "half of the changes:",
                                "the contacts that tell these states apart come and go from frame to frame, so there is no order to count.")):
            out.append(text(18, 66 + 14 * n, s_, 10, QUIET))
        return page(wide, 112, out)
    y = 62.0
    left, w = 250.0, 420.0
    for a, b, events, rows, reach in found:
        span_ns = reach * d.step_ns
        out += [rect(18, y - 1, 9, 9, shade(st, a)), text(31, y + 7, f"{st.names[a]} →", 10.5, bold=True),
                rect(31 + text_width(f"{st.names[a]} →", 10.5) * 1.08 + 6, y - 1, 9, 9, shade(st, b)),
                text(31 + text_width(f"{st.names[a]} →", 10.5) * 1.08 + 19, y + 7, f"{st.names[b]}: {len(events)} changes", 10.5, bold=True)]
        y += 22

        def px(t: float) -> float:
            return left + (max(-span_ns, min(span_ns, t)) + span_ns) / (2 * span_ns) * w

        top = y
        for r, (_, k, gained, times) in enumerate(rows):
            yy = y + r * 15
            out += name_cell(d, k, left - 34, yy + 9)
            out.append(text(left - 12, yy + 9, "+" if gained else "−", 11, INK, "middle", bold=True))
            out.append(rect(left, yy, w, 11, GROUND))
            q1, q2, q3 = np.percentile(times, [25, 50, 75])
            c = colour(d.contacts[k]["kind"])
            out += [f'<circle cx="{px(float(t)):.1f}" cy="{yy + 5.5:.1f}" r="1.6" fill="{c}" fill-opacity="0.35"/>' for t in times]
            out += [rect(px(float(q1)), yy + 1.5, max(1.0, px(float(q3)) - px(float(q1))), 8, c, 0.55),
                    line(px(float(q2)), yy - 1, px(float(q2)), yy + 12, INK, 1.6),
                    text(left + w + 8, yy + 9, f"{q2:+.1f} ns".replace("-", "−") + f"  ({len(times)})", 9, QUIET)]
        yb = y + len(rows) * 15 + 2
        out += [line(px(0.0), top - 4, px(0.0), yb, INK, 0.7, "3 2"), line(left, yb, left + w, yb, RULE)]
        tick = 10 ** math.floor(math.log10(span_ns))
        while span_ns / tick > 4:
            tick *= 2
        t = -math.floor(span_ns / tick) * tick
        while t <= span_ns + 1e-6:
            out += [line(px(t), yb, px(t), yb + 4, RULE), text(px(t), yb + 15, f"{t:+g}".replace("-", "−") if t else "0", 9, QUIET, "middle")]
            t += tick
        out.append(text(left + w + 8, yb + 15, "ns", 9, QUIET, italic=True))
        y = yb + 36
    for s_ in ("+ a contact the new state has and the old one lacks, − one it loses. In brackets: the changes in which the contact settles within the window.",
               "Settles: the first frame from which the contact is made (or broken) in 8 of the next 10 frames. 0 is where the new state begins to last;",
               "a contact left of it settles before the state as a whole does."):
        out.append(text(18, y, s_, 9.5, QUIET))
        y += 13
    return page(max(wide, left + w + 110), y + 4, out)


# -------------------------------------------------------------------- 4. every switch on its own, against time
def switches(d: Data, st: States, bins: int = 280) -> tuple:
    """With several switches the states multiply: five switches that go on and off on their own give up to 32
    states. Here each switch is a row of its own: its contacts, when it is on, how often it goes on and off, how
    long it stays, and what being on is worth (-ln of on over off, in kT)."""
    if st.on is None or not st.switches:
        return page(760, 90, head(d, "its switches, one by one", "no two contacts are made and broken together: there is no switch to draw"))
    left, w = 250.0, 520.0
    out = head(d, "its switches, one by one",
               f"a switch: contacts that are made and broken together; a cell is {d.n / bins * d.step_ns:.0f} ns and as dark as the share of its frames in which the switch is on"
               + (f"; {d.n_runs} trajectories, one after the other" if d.n_runs > 1 else ""))
    which = np.minimum((np.arange(d.n) * bins) // d.n, bins - 1)
    size = np.maximum(np.bincount(which, minlength=bins), 1)
    y = 62.0
    for c, h in zip((left + w + 14, left + w + 64, left + w + 132, left + w + 216, left + w + 300),
                    ("on", "goes on", "stays on, median", "stays off, median", "on is worth")):
        out.append(text(c, y, h, 9.5, QUIET))
    y += 10
    for j, group in enumerate(st.switches):
        sign = st.signs[j] if st.signs else [1] * len(group)
        is_on = st.on[:, j]
        calm = settled(is_on.astype(int), frames_in(d, PATIENCE), d.run)
        on_stays = views.episodes(calm == 1, d.run) * d.step_ns
        off_stays = views.episodes(calm == 0, d.run) * d.step_ns
        turns = sum(1 for f in views.changes_at(calm, d.run) if calm[f + 1] == 1)
        p = float(is_on.mean())
        shade = STATE_SHADES[(j + 1) % len(STATE_SHADES)]
        top = y
        out.append(text(18, y + 10, f"switch {j + 1}", 10.5, bold=True))
        share = np.bincount(which, weights=is_on.astype(float), minlength=bins) / size
        out.append(rect(left, y, w, 12, GROUND))
        out += views.runs(share, left, y, w / bins, 12, shade)
        worth = -math.log(p / (1 - p)) if 0 < p < 1 else float("nan")
        out += [text(left + w + 14, y + 10, f"{100 * p:.0f} %", 9.5),
                text(left + w + 64, y + 10, f"{turns} ×", 9.5),
                text(left + w + 132, y + 10, short(float(np.median(on_stays))) if len(on_stays) else "", 9.5),
                text(left + w + 216, y + 10, short(float(np.median(off_stays))) if len(off_stays) else "", 9.5),
                text(left + w + 300, y + 10, f"{worth:+.1f} kT".replace("-", "−"), 9.5)]
        y += 16
        for k, v in sorted(zip(group, sign), key=lambda kv: (-kv[1], -d.occ[kv[0]])):
            cells = np.bincount(which, weights=d.made[:, k].astype(float), minlength=bins) / size
            out += name_cell(d, k, left - 22, y + 8.5)
            out.append(text(left - 10, y + 8.5, "+" if v > 0 else "−", 10.5, INK, "middle", bold=True))
            out.append(rect(left, y, w, 9, GROUND))
            out += views.runs(cells, left, y, w / bins, 9, colour(d.contacts[k]["kind"]))
            out.append(text(left + w + 14, y + 8.5, f"{100 * d.occ[k]:.0f} %", 9, QUIET))
            y += 11
        if d.n_runs > 1:
            out += [line(left + a / d.n * w, top, left + a / d.n * w, y, "#ffffff", 1.4) for a in views.run_starts(d)[1:]]
        y += 9
    out += views.time_axis(d, left, y - 4, w)
    y += 30
    states = len([n for n in st.names if n != "other"])
    for s in (f"Together the {len(st.switches)} switches give {states} states of {100 * 0.02:.0f} % of the frames or more, of {2 ** len(st.switches)} that could be.",
              f"+ a contact made when the switch is on, − one made instead when it is off. Goes on: the times it then stays on for {PATIENCE} ns or more.",
              "On is worth: −ln of the frames with the switch on over those with it off; a number from few changes is where the trajectories began, not a free energy."):
        out.append(text(18, y, s, 9.5, QUIET))
        y += 13
    return page(left + w + 380, y + 4, out)


# ---------------------------------------------------------- 5. the changes as a table: from a state, to a state
def matrix(d: Data, st: States) -> tuple:
    """For more states than arrows can be told apart between: a row is the state a change leaves, a column the
    state it reaches, a cell how many times, as dark as the number. Beside it what a state is like on its own."""
    n = len(st.names)
    stays = stays_of(d, st)
    moves = changes_of(d, st)
    count = np.zeros((n, n), dtype=int)
    for g, f, a, b in moves:
        count[a, b] += 1
    order_ = sorted(range(n), key=lambda i: (st.names[i] == "other", -st.share[i]))
    cell, left, top = 26.0, 130.0, 112.0
    out = head(d, "the changes between its states, counted",
               f"a row is the state a change leaves, a column the state it reaches; a change counts when the new state then lasts {PATIENCE} ns or more")
    out.append(text(left + n * cell / 2, top - 34, "to", 9.5, QUIET, "middle", italic=True))
    out.append(f'<text x="{left - 96:.1f}" y="{top + n * cell / 2:.1f}" font-size="9.5" fill="{QUIET}" font-style="italic" text-anchor="middle" '
               f'transform="rotate(-90 {left - 96:.1f} {top + n * cell / 2:.1f})">from</text>')
    most = max(1, int(count.max()))
    for c, b in enumerate(order_):
        x = left + c * cell
        out += [rect(x + 4, top - 26, cell - 8, 6, shade(st, b)),
                text(x + cell / 2, top - 8, st.names[b].replace("state ", ""), 9.5, INK, "middle", bold=True)]
    heads = [(left + n * cell + 16, "share"), (left + n * cell + 64, "stays"), (left + n * cell + 110, "median stay"),
             (left + n * cell + 190, "leaves once in"), (left + n * cell + 284, "there and back")]
    for x, h in heads:
        out.append(text(x, top - 8, h, 9.5, QUIET))
    for r, a in enumerate(order_):
        y = top + r * cell
        mine = np.array([frames for state, _, frames, cut in stays if state == a], dtype=float) * d.step_ns
        leaves, comes = int(count[a].sum()), int(count[:, a].sum())
        time_in = float((st.of_frame == a).sum()) * d.step_ns
        out += [rect(left - 84, y + 8, 9, 9, shade(st, a)), text(left - 70, y + 16.5, st.names[a], 10, bold=True)]
        for c, b in enumerate(order_):
            x = left + c * cell
            if a == b:
                out.append(rect(x + 1, y + 1, cell - 2, cell - 2, GROUND))
                continue
            k = int(count[a, b])
            out.append(rect(x + 1, y + 1, cell - 2, cell - 2, INK if k else "#f6f7f8", 0.08 + 0.8 * k / most if k else 1.0))
            if k:
                out.append(text(x + cell / 2, y + cell / 2 + 3.5, f"{k}", 9.5, "#ffffff" if k / most > 0.5 else INK, "middle"))
        x = left + n * cell
        out += [text(x + 16, y + 16.5, f"{100 * st.share[a]:.0f} %", 9.5), text(x + 64, y + 16.5, f"{len(mine)}", 9.5),
                text(x + 110, y + 16.5, short(float(np.median(mine))) if len(mine) else "", 9.5),
                text(x + 190, y + 16.5, short(time_in / leaves) if leaves else "never left", 9.5),
                text(x + 284, y + 16.5, f"{leaves} out, {comes} in", 9.5, QUIET)]
    y = top + n * cell + 22
    back = sum(min(int(count[a, b]), int(count[b, a])) for a in range(n) for b in range(a + 1, n))
    for s in (f"{len(moves)} changes in {span(d.n * d.step_ns)} of {d.n_runs} trajector{'ies' if d.n_runs != 1 else 'y'}; "
              f"{2 * back} of them have a change the other way to match.",
              "The table is the same on both sides of its diagonal where the trajectories go there and back as often: what an equilibrium looks like.",
              "Leaves once in: the time spent in a state over the changes out of it."):
        out.append(text(18, y, s, 9.5, QUIET))
        y += 13
    return page(left + n * cell + 400, y + 4, out)
