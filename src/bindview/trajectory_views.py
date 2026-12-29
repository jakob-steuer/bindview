"""The figures of a trajectory: ``Trajectory.render(view, ...)``.

Each is the library's diagram of one frame with something beside it, and each is one SVG file that answers the
pointer with a style sheet and no script (``interactive=False``: the same figure for print).

``movement``  the diagram of the frames, every contact with the share of the frames that make it, and a halo on
              every atom of the ligand as wide as the atom moves in its pocket.
``rows``      a row for each contact beside the diagram: when it is made, along the trajectory. Pointing at a
              row, a contact or a residue keeps what belongs to it.
``states``    one diagram for all states: a line is as strong as the share of the frames that make its contact,
              of all frames or of the state that is pointed at. For print: a diagram for each state.
``played``    the diagram played through the trajectory, stretch after stretch. For print: stills.
``network``   the states as discs and the changes between them as arrows; a state pointed at shows in the diagram.
``surface``   where the frames lie over two axes, as a free energy (of samples without an order: how they are
              spread); a state pointed at shows on the surface and in the diagram.

What all of them take:

``states``       which frame is in which state: a :class:`~bindview.trajectory.States`, a file of them, or a label
                 for every frame. Left out where a figure needs them: the poses the ligand comes back to.
``least``        a contact is drawn if this share of the frames make it (0.1).
``frame``        the frame that is drawn; left out, the one that shows the most.
``style``, ``diagram``   the style of the library's diagram, and keywords for its ``render``.
``title``, ``caption``, ``legend``, ``background``, ``colors``, ``scale``   as for every figure; ``scale``
                 multiplies the size the file asks for.
``interactive``  ``False``: no style sheet, for print.

What one of them takes: ``frames`` (movement: some of the frames, or the name of a state); ``bins`` and ``width``
(rows: how many stretches the trajectory is cut into, and how wide the rows are); ``bins``, ``seconds``, ``stills``
(played: stretches, the length of one pass, and how many stills for print); ``columns`` (how many diagrams side by
side, for print); ``lasting`` (network: how long a state has to last for a change into it to count, in ns where the
frames have a time, else in frames); ``cells``, ``x``, ``y``, ``labels``, ``few`` (surface: cells along an axis, two
numbers for every frame in place of the axes, what they are called, and the frames a cell needs to be coloured: 3
to 10, by how many frames there are).

The axes of the surface, where none are given, are the two first principal components of the distances of the
contacts drawn. They are where the frames differ most, which need not be where the states lie apart
(``result.data["apart"]`` is how far they do). Where a surface says less than it seems to, a line under it and
``result.warnings`` say so: too few frames for its cells, states that share their cells, and states that no
trajectory links, whose depths do not compare.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field, replace
from typing import Any, Sequence

import numpy as np

from .diagram import RenderResult
from .errors import RenderError
from .interactive import Hooks
from .scene import Circle, Group, Item, Line, Paint, Path, Polygon, Polyline, Rect, Scene, Text, item_bounds, items_bounds
from .svg import svg_and_css
from .textmetrics import text_width
from .theme import Metrics, Palette, get_palette, scheme
from .trajectory import SHOWN, VIEWS, States, Trajectory, lasting_changes

__all__ = ["render", "OPTIONS", "FAINT"]

#: What is left of what steps back.
FAINT = 0.12
#: What every figure takes, and what each takes of its own, with the defaults.
OPTIONS: dict[str, dict[str, Any]] = {
    "": {"states": None, "least": SHOWN, "frame": None, "style": "detailed", "diagram": None, "title": None,
         "caption": True, "legend": True, "background": True, "colors": "standard", "interactive": True, "scale": 1.0},
    "movement": {"frames": None},
    "rows": {"bins": None, "width": 360.0},
    "states": {"columns": None},
    "played": {"bins": 100, "seconds": 24.0, "stills": 6, "columns": None},
    "network": {"lasting": 10.0},
    "surface": {"cells": 40, "x": None, "y": None, "labels": None, "few": None},
}
_R = ".tv-scope"                    # in a rule: the figure it is for (a class of its own, made from its rules)
_A = "tv-anim"                      # and what its animations are called
_STATES = 10
_LIGHT = {**{f"state_{i}": c for i, c in enumerate(("#64748b", "#0f766e", "#b45309", "#7c3aed", "#be123c", "#0369a1",
                                                    "#a16207", "#4d7c0f", "#c026d3", "#334155"))},
          "state_other": "#b6bcc4", "state_text": "#ffffff", "movement": "#3b82f6", "thin": "#e9ebee",
          **{f"depth_{i}": c for i, c in enumerate(("#08306b", "#08519c", "#2171b5", "#4292c6", "#6baed6", "#9ecae1"))}}
_DARK = {**{f"state_{i}": c for i, c in enumerate(("#94a3b8", "#2dd4bf", "#f59e0b", "#a78bfa", "#fb7185", "#38bdf8",
                                                   "#facc15", "#a3e635", "#e879f9", "#cbd5e1"))},
         "state_other": "#5b6472", "state_text": "#0b1220", "movement": "#60a5fa", "thin": "#2b303b",
         **{f"depth_{i}": c for i, c in enumerate(("#deebf7", "#9ecae1", "#6baed6", "#4292c6", "#2171b5", "#08519c"))}}


def _with_extras(p: Palette) -> Palette:
    """A palette with the colours of the states and of a surface: its own where it has them."""
    if all(k in p.extra for k in _LIGHT):
        return p
    bg = p.background.lstrip("#")
    dark = len(bg) == 6 and sum(int(bg[i:i + 2], 16) for i in (0, 2, 4)) < 3 * 128
    return p.with_(extra={**(_DARK if dark else _LIGHT), **p.extra})


def strength(share: Any) -> Any:
    """How strong a line is drawn for a share of the frames, in steps a style sheet can list."""
    return np.round((0.05 + 0.95 * np.asarray(share, dtype=float)) * 20) / 20


# ----------------------------------------------------------------------------------------------- pieces
def _t(x: float, y: float, s: str, size: float = 10.0, fill: str = "text", anchor: str = "start", bold: bool = False,
       opacity: float = 1.0) -> Text:
    return Text.plain(x, y, s, size, fill, anchor, bold, opacity=opacity)


def _chosen(one: str, any_: str = ".tv-pick") -> tuple[str, str]:
    """The two cases in which ``one`` is the thing chosen, as what a rule begins with: it is pointed at, or it has
    the focus while nothing of its kind is pointed at. What was clicked gives way to what is under the pointer,
    and comes back after it."""
    return f"{_R}:has({one}:hover)", f"{_R}:not(:has({any_}:hover)):has({one}:focus)"


def _by_value(under: Sequence[str], values: dict[int, float]) -> list[str]:
    """One rule for each strength: the contacts that have it in any of the cases ``under``."""
    same: dict[float, list[int]] = {}
    for k, v in values.items():
        same.setdefault(round(float(v), 2), []).append(k)
    return [",".join(f"{u} :is({','.join(f'.tv-k{k}' for k in ks)})" for u in under) + f"{{opacity:{v:g}}}"
            for v, ks in sorted(same.items())]


@dataclass
class _Part:
    """Some of the frames that a figure can show: all of them, a state, or those of no state."""

    key: str
    name: str
    mask: np.ndarray
    colour: str

    @property
    def share(self) -> float:
        return float(self.mask.mean())


def _parts(st: States, everything: str = "") -> list[_Part]:
    """The states, and the frames of none; ``everything``: what all of them together are called, if they are a part."""
    out = [_Part("all", everything, np.ones(len(st.of_frame), dtype=bool), "text")] if everything else []
    out += [_Part(str(i), name, st.of_frame == i, f"state_{i % _STATES}") for i, name in enumerate(st.names)]
    if (st.of_frame < 0).any():
        out.append(_Part("x", "other", st.of_frame < 0, "state_other"))
    return out


def _chips(parts: Sequence[_Part], x: float, y: float, wide: float, pick: bool = True) -> tuple[list[Group], float]:
    """A name for each part, with its colour and its share; the groups, and where the next line begins."""
    out, x0 = [], x
    for p in parts:
        words = p.name if p.key == "all" else f"{p.name}  {100 * p.share:.0f} %"
        w = text_width(words, 10.5) + 32
        if x > x0 and x + w > x0 + wide:
            x, y = x0, y + 26
        out.append(Group(f"{'tv-pick ' if pick else ''}tv-chip tv-s{p.key}", [
            Rect(x, y, w, 20, Paint(stroke="panel_border", fill="background", width=1.0), rx=10),
            Rect(x + 8, y + 5, 10, 10, Paint(fill=p.colour), rx=2), _t(x + 23, y + 14, words, 10.5)]))
        x += w + 8
    return out, y + 20


@dataclass
class _Drawn:
    """The library's diagram of one frame, as a scene to put into a figure."""

    items: list[Item]
    w: float
    h: float
    lines: dict[int, list[Group]]            # by contact: the groups that draw it
    residue_of: dict[int, str]               # by contact: its residue, as the scene names it
    residues: dict[str, list[Group]]
    atoms: dict[str, tuple[float, float]]
    result: RenderResult
    frame: int

    def body(self) -> "Group | None":
        """The group that holds the drawing itself."""
        return next((g for g in self.items if isinstance(g, Group) and g.cls == "diagram"), None)

    def legend(self) -> "Group | None":
        return next((g for g in self.items if isinstance(g, Group) and g.cls == "legend"), None)


def _draw(traj: Trajectory, frame: int, shown: Sequence[int], shares: "np.ndarray | None", o: dict[str, Any],
          metrics: "Metrics | None", legend: "bool | None" = None, of: str = "") -> _Drawn:
    """The diagram of ``frame`` with the contacts ``shown``; with ``shares`` each is drawn as the library draws a
    contact of an ensemble, ``of`` being what it is a share of, without them as a plain line."""
    options: dict[str, Any] = {"caption": False, "burial": False, "on_unreadable": "render",
                               "legend": o["legend"] if legend is None else legend}
    if shares is None:                                       # a line that stands for many frames has no one length
        options["distance_labels"] = "none"
    options.update(o["diagram"] or {})
    key = (frame, of, tuple(shown), None if shares is None else tuple(np.round(shares, 3).tolist()), o["style"],
           repr(sorted(options.items(), key=lambda kv: kv[0])), repr(metrics))
    if key not in traj._drawn:
        pairs = traj._frame_rows(frame, shares, shown)
        dia = traj._diagram_of(frame, [row for row, _ in pairs], ensemble=of or None)
        traj._drawn[key] = (dia.render(o["style"], "light", metrics=metrics, **options), pairs)
    result, pairs = traj._drawn[key]
    if result.scene is None:
        raise RenderError("the diagram of the frame could not be drawn: " + "; ".join(result.warnings[-2:]))
    scene = result.scene.copy()
    by: dict[tuple[str, str], list[tuple[set[str], int]]] = {}
    for row, k in pairs:
        chain, name = str(row["chain"]), f"{row['residue_name']}{row['residue_number']}{row['insertion_code']}"
        names = {n.split("/")[-1] for n in str(row.get("ligand_atom") or row.get("ligand_atoms") or "").split(",") if n}
        by.setdefault((str(row["interaction_type"]), f"{chain}:{name}" if chain else name), []).append((names, k))
    lines: dict[int, list[Group]] = {}
    residue_of: dict[int, str] = {}
    residues: dict[str, list[Group]] = {}

    def walk(items: Sequence[Item]) -> None:
        for g in items:
            if not isinstance(g, Group):
                continue
            kind = g.cls.split(" ", 1)[0]
            if kind in ("interaction", "contact") and "residue" in g.data:
                found = by.get((g.data.get("type", ""), g.data["residue"]), [])
                mine = {n.split("/")[-1] for n in g.data.get("ligand-atoms", "").split(",") if n}
                if found:
                    k = max(found, key=lambda nk: len(nk[0] & mine))[1]
                    lines.setdefault(k, []).append(g)
                    residue_of[k] = g.data["residue"]
            elif kind == "residue" and "residue" in g.data:
                residues.setdefault(g.data["residue"], []).append(g)
            walk(g.items)

    walk(scene.items)
    return _Drawn(scene.items, scene.width, scene.height, lines, residue_of, residues, dict(result.atoms), result, frame)


def _strong(d: _Drawn, values: Any) -> None:
    """Every contact of the diagram as strong as its value, and named for a style sheet."""
    for k, groups in d.lines.items():
        for g in groups:
            g.opacity = float(values[k])
            if f"tv-k{k}" not in g.cls:
                g.cls += f" tv-k tv-k{k}"


def _span(ns: float) -> str:
    """A length of time in words."""
    if ns >= 1000:
        return f"{ns / 1000:.3g} µs"
    return f"{ns:.3g} ns" if ns >= 1 else f"{ns * 1000:.3g} ps"


def _ticks(lo: float, hi: float, most: int = 5) -> list[float]:
    """A few round numbers between two: about ``most``, and three or more, since fewer do not give a scale."""
    if not hi > lo:
        return [lo]
    rough = (hi - lo) / most
    mag = 10.0 ** math.floor(math.log10(rough))
    steps = (0.5, 1.0, 2.0, 5.0, 10.0)
    k = next(i for i, s in enumerate(steps) if i and s * mag >= rough)
    marks: list[float] = []
    for step in (steps[k] * mag, steps[k - 1] * mag):         # the next finer one always gives three
        first = math.ceil(lo / step - 1e-9) * step
        marks = [round(first + i * step, 10) for i in range(int((hi - first) / step + 1e-9) + 1)]
        if len(marks) >= 3:
            break
    return marks


def _bins_of(traj: Trajectory, bins: int) -> np.ndarray:
    """Of every frame, the stretch of the trajectory it is in."""
    return np.minimum((np.arange(traj.n) * bins) // traj.n, bins - 1)


def _time_axis(traj: Trajectory, x: float, y: float, w: float) -> list[Item]:
    """A line under what runs along the trajectory: the time, the trajectories where there are several, or the
    number of the frame."""
    out: list[Item] = [Line(x, y, x + w, y, Paint(stroke="panel_border", width=0.8))]

    def tick(at: float, words: str, anchor: str = "middle") -> None:
        out.append(Line(at, y, at, y + 3.5, Paint(stroke="panel_border", width=0.8)))
        if words:
            out.append(_t(at, y + 14, words, 9.0, "text_muted", anchor))

    if traj.n_runs > 1:
        starts = [int(np.flatnonzero(traj.runs == r)[0]) for r in range(traj.n_runs)]
        every = max(1, math.ceil(traj.n_runs / 10))
        for r, f in enumerate(starts):
            tick(x + w * f / traj.n, str(r + 1) if r % every == 0 else "", "start" if r == 0 else "middle")
        long = f" of {_span(traj.step_ns * traj.n / traj.n_runs)}" if traj.step_ns else ""
        out.append(_t(x + w, y + 27, f"{traj.n_runs} trajectories{long}", 9.0, "text_muted", "end"))
    elif traj.times is not None and traj.ordered:
        total = float(traj.times[-1] - traj.times[0])
        unit, per = ("µs", 1000.0) if total >= 2000 else ("ns", 1.0)
        marks = _ticks(0.0, total / per)
        for v in marks:
            tick(x + w * (v * per) / total if total else x, f"{v:g}" + (f" {unit}" if v == marks[-1] else ""))
    else:
        marks = _ticks(0.0, float(traj.n))
        for v in marks:
            tick(x + w * v / traj.n, f"{v:g}" if v != marks[-1] else f"frame {v:g}")
    return out


def _band(traj: Trajectory, parts: Sequence[_Part], which: np.ndarray, bins: int, x: float, y: float, w: float,
          h: float = 7.0) -> list[Item]:
    """The state most frames of each stretch are in, as a band along the trajectory."""
    count = np.array([np.bincount(which[p.mask], minlength=bins) for p in parts])
    most = count.argmax(axis=0)
    out: list[Item] = []
    a = 0
    for b in range(1, bins + 1):
        if b == bins or most[b] != most[a]:
            out.append(Rect(x + a * w / bins, y, (b - a) * w / bins + 0.05, h, Paint(fill=parts[int(most[a])].colour)))
            a = b
    return out


def _levels(share: np.ndarray, x: float, y: float, w: float, h: float, colour: str) -> list[Item]:
    """A row of stretches, each as dark as its share: stretches of one darkness are one rectangle."""
    level = strength(share)
    level[share <= 0] = 0.0
    out: list[Item] = []
    bins, a = len(level), 0
    for b in range(1, bins + 1):
        if b == bins or level[b] != level[a]:
            if level[a] > 0:
                out.append(Rect(x + a * w / bins, y, (b - a) * w / bins + 0.05, h, Paint(fill=colour, opacity=float(level[a]))))
            a = b
    return out


# ------------------------------------------------------------------------------------------------ views
@dataclass
class _Figure:
    """What a view hands back: what is drawn, how large, and how it answers the pointer."""

    items: list[Item]
    w: float
    h: float
    rules: list[str]
    focus: list[Group]
    hidden: list[Group]
    data: dict[str, Any]
    notes: list[str]
    drawn: "_Drawn | None" = None
    care: list[str] = field(default_factory=list)            # what the figure does not show although it may look so


def _caption(o: dict[str, Any], words: str, y: float, notes: list[str]) -> tuple[list[Item], float]:
    """The one line under a figure: drawn, or kept for the result alone."""
    notes.insert(0, words)
    if not o["caption"]:
        return [], y
    return [_t(18.0, y + 12, words, 9.5, "text_muted")], y + 18


def _movement(traj: Trajectory, st: "States | None", o: dict[str, Any], m: "Metrics | None") -> _Figure:
    which = traj._mask(o["frames"], st)
    if not which.any():
        raise ValueError("no frame to draw")
    share = traj.made[which].mean(axis=0)
    shown = [k for k in traj.shown(o["least"]) if share[k] >= o["least"]] if which.all() else \
        [int(k) for k in np.flatnonzero(share >= o["least"])]
    frame = traj.typical(which) if o["frame"] is None else int(o["frame"])
    d = _draw(traj, frame, shown, share, o, m, of=traj._some(which, o["frames"], st))
    rmsf = traj.rmsf(which)
    bond = d.result.graph.bond_length if d.result.graph is not None else (m or Metrics()).bond_length
    spots: list[tuple[tuple[float, float], float, str]] = []
    if traj.chain_ligand:                                    # a halo for each residue of the chain
        units: dict[str, list[int]] = {}
        for j, name in enumerate(traj.ligand_names):
            units.setdefault(name.split("/")[0], []).append(j)
        for unit, js in units.items():
            at = [d.atoms[traj.ligand_names[j]] for j in js if traj.ligand_names[j] in d.atoms]
            if at:
                spots.append(((float(np.mean([p[0] for p in at])), float(np.mean([p[1] for p in at]))),
                              float(np.sqrt((rmsf[js] ** 2).mean())), unit))
    else:
        spots = [(d.atoms[name], float(r), name) for name, r in zip(traj.ligand_names, rmsf) if name in d.atoms]
    items = list(d.items)
    notes: list[str] = []
    h = d.h
    data: dict[str, Any] = {"frame": frame, "frames": int(which.sum()),
                            "rmsf": {name: round(float(r), 3) for name, r in zip(traj.ligand_names, rmsf)}}
    if spots:
        largest = max(r for _, r, _ in spots) or 1.0
        true = bond / 1.5                                    # a bond of the drawing is about 1.5 angstrom
        gaps = [math.dist(a[0], b[0]) for i, a in enumerate(spots) for b in spots[i + 1:]] if traj.chain_ligand else []
        per = min(true, (0.85 * min(gaps) if gaps else 1.7 * bond) / largest)
        items.insert(0, Group("movement", [Circle(x, y, r * per, Paint(fill="movement", opacity=0.16 if not traj.chain_ligand else 0.22))
                                           for (x, y), r, _ in spots]))
        mark = 1.0 if per * 1.0 >= 4.0 else float(max(1, round(largest / 2)))
        r = mark * per
        legend = d.legend()
        x0 = 18.0
        if legend is not None:
            box = item_bounds(legend)
            x0 = (box[2] + 22.0) if box is not None and box[2] + 60 + 2 * r < d.w else 18.0
            y0 = (box[3] - r - 2.0) if box is not None and x0 > 18.0 else h + r
        else:
            y0 = h + r
        h = max(h, y0 + r + 6)
        items.append(Group("movement-key", [Circle(x0 + r, y0, r, Paint(fill="movement", opacity=0.16)),
                                            _t(x0 + 2 * r + 6, y0 + 3.5, f"moves {mark:g} Å", 9.5, "text_muted")]))
        data["scale"] = {"angstrom": mark, "px": r}
        notes.append(f"A halo is as wide as the {'residue' if traj.chain_ligand else 'atom'} moves in its pocket "
                     f"(RMSF over {traj._some(which)}): between {min(r for _, r, _ in spots):.1f} and {largest:.1f} Å.")
    return _Figure(items, d.w, h, [], [], [], data, notes, d)


def _rows(traj: Trajectory, st: "States | None", o: dict[str, Any], m: "Metrics | None") -> _Figure:
    shown = traj.shown(o["least"], st)
    frame = traj._fullest(shown) if o["frame"] is None else int(o["frame"])
    d = _draw(traj, frame, shown, None, o, m)
    bins = int(o["bins"] or min(traj.n, 240))
    which = _bins_of(traj, bins)
    per = np.maximum(np.bincount(which, minlength=bins), 1)
    labels = {k: traj.label(k) for k in shown}
    x0 = d.w + 4.0
    xs = x0 + max((text_width(s, 10.0) for s in labels.values()), default=0.0) + 10.0
    w = float(o["width"])
    y = 22.0
    items: list[Item] = [Group("tv-diagram", d.items)]
    panel: list[Item] = []
    if st is not None:
        parts = _parts(st)
        chips, y = _chips(parts, x0, 10.0, xs + w + 40 - x0, pick=False)
        panel += chips
        y += 12.0
        panel += _band(traj, parts, which, bins, xs, y, w)
        y += 13.0
    residues = {ident: j for j, ident in enumerate(d.residues)}
    rules: list[str] = []
    for k in shown:
        j = residues.get(d.residue_of.get(k, ""), None)
        cls = f"tv-row tv-k tv-k{k}" + (f" tv-res{j}" if j is not None else "")
        share = np.bincount(which, weights=traj.made[:, k].astype(float), minlength=bins) / per
        row: list[Item] = [Rect(x0, y - 2, xs + w + 40 - x0, 14, Paint(fill="background", opacity=0.0)),
                           _t(xs - 8, y + 8.5, labels[k], 10.0, "text" if k in d.lines else "text_muted", "end"),
                           Rect(xs, y, w, 10, Paint(fill="panel")),
                           *_levels(share, xs, y, w, 10, traj.contacts[k].kind),
                           _t(xs + w + 6, y + 8.5, f"{100 * traj.contacts[k].share:.0f} %", 9.5, "text_muted")]
        panel.append(Group(cls, row))
        for g in d.lines.get(k, []):
            g.cls += f" tv-k tv-k{k}" + (f" tv-res{j}" if j is not None else "")
        y += 15.0
    for ident, j in residues.items():
        for g in d.residues[ident]:
            g.cls += f" tv-res tv-res{j}"
    if traj.n_runs > 1:                                       # where one trajectory ends and the next begins
        y_top = y - 15.0 * len(shown)
        for r in range(1, traj.n_runs):
            xr = xs + w * int(np.flatnonzero(traj.runs == r)[0]) / traj.n
            panel.append(Line(xr, y_top - 1, xr, y - 4, Paint(stroke="background", width=1.2)))
    panel += _time_axis(traj, xs, y + 1, w)
    y += 32.0 if traj.n_runs > 1 else 20.0
    body = d.body()
    focus: list[Group] = []
    if o["interactive"] and body is not None:                # a wide place to point at over every line
        reach = []
        for k, groups in d.lines.items():
            j = residues.get(d.residue_of.get(k, ""), None)
            wide = Paint(stroke="background", width=8.0, opacity=0.0)
            hits = [replace(it, paint=wide) for g in groups for it in g.items if isinstance(it, (Line, Polyline, Path))]
            if hits:
                reach.append(Group(f"tv-hit tv-k tv-k{k}" + (f" tv-res{j}" if j is not None else ""), list(hits)))
        body.items.append(Group("tv-reach", list(reach)))
        focus = [g for g in panel if isinstance(g, Group) and g.cls.startswith("tv-row")] + \
                [g for gs in d.residues.values() for g in gs]
        rules = [f"{_R} :is(.tv-k,.tv-res){{transition:opacity .12s;cursor:pointer}}{_R} :is(.tv-row,.tv-res):focus{{outline:none}}"]
        for k in shown:
            j = residues.get(d.residue_of.get(k, ""), None)
            keep = f".tv-k:not(.tv-k{k})" + (f",.tv-res:not(.tv-res{j})" if j is not None else ",.tv-res")
            rules.append(",".join(f"{u} :is({keep})" for u in _chosen(f".tv-k{k}", ":is(.tv-k,.tv-res)")) + f"{{opacity:{FAINT}}}")
        for j in residues.values():
            rules.append(",".join(f"{u} :is(.tv-k,.tv-res):not(.tv-res{j})"
                                  for u in _chosen(f".tv-res.tv-res{j}", ":is(.tv-k,.tv-res)")) + f"{{opacity:{FAINT}}}")
    items += panel
    data = {"frame": frame, "bins": bins, "contacts": [traj.contacts[k].as_dict() for k in shown]}
    return _Figure(items, xs + w + 44, max(d.h, y + 4), rules, focus, [], data, [], d)


def _switching(parts: Sequence[_Part], shares: dict[str, np.ndarray], d: _Drawn) -> list[str]:
    """The rules by which the diagram shows the part that is chosen: its lines as strong as that part's shares."""
    rules = [f"{_R} .tv-pick{{cursor:pointer}}{_R} .tv-pick:focus{{outline:none}}",
             f"{_R} .tv-chip:is(:hover,:focus) rect:first-of-type{{stroke-width:1.8px}}",
             f"{_R} :is(.tv-k,.tv-bar){{transition:opacity .15s}}"]
    for p in parts:
        rules += _by_value(_chosen(f".tv-pick.tv-s{p.key}"), {k: float(strength(shares[p.key][k])) for k in d.lines})
    return rules


def _panels(traj: Trajectory, parts: Sequence[_Part], shown: Sequence[int], frame: int, o: dict[str, Any],
            m: "Metrics | None") -> tuple[list[Item], float, float]:
    """A diagram for each part, side by side: every line as strong as the share of the part's frames that make
    its contact. One key for all of them, under the last row."""
    d = _draw(traj, frame, shown, None, o, m, legend=False)
    columns = int(o["columns"] or min(len(parts), 3))
    items: list[Item] = []
    for i, p in enumerate(parts):
        one = _draw(traj, frame, shown, None, o, m, legend=False)
        _strong(one, strength(traj.made[p.mask].mean(axis=0)))
        x, y = (i % columns) * d.w, (i // columns) * (d.h + 26.0)
        head: list[Item] = [Rect(x + 18, y + 10, 10, 10, Paint(fill=p.colour), rx=2), _t(x + 33, y + 19, p.name, 10.5, bold=True)]
        if p.key != "still":
            head.append(_t(x + 39 + text_width(p.name, 10.5, True), y + 19, f"{100 * p.share:.0f} %", 10.5, "text_muted"))
        items += [Group("tv-panel", [*head, Group("tv-diagram", one.items, translate=(x, y + 26.0))])]
    w = d.w * min(columns, len(parts))
    h = math.ceil(len(parts) / columns) * (d.h + 26.0)
    if o["legend"]:
        key = _draw(traj, frame, shown, None, o, m, legend=True).legend()
        if key is not None:
            box = item_bounds(key)
            if box is not None:
                key.translate = (18.0, h + 4.0 - (box[1] - (key.translate or (0.0, 0.0))[1]))
                items.append(key)
                h += box[3] - box[1] + 10.0
    return items, w, h


def _states(traj: Trajectory, st: States, o: dict[str, Any], m: "Metrics | None") -> _Figure:
    shown = traj.shown(o["least"], st)
    frame = traj._fullest(shown) if o["frame"] is None else int(o["frame"])
    notes: list[str] = []
    said = f"Line strength: the share of the {traj._word} with the contact. Structure: {traj._called(frame)}."
    if not o["interactive"]:
        # (Frames of no state are no state to draw: they are in the figure that answers the pointer, as "other".)
        still, w, h = _panels(traj, [p for p in _parts(st) if p.key != "x"], shown, frame, o, m)
        cap, h = _caption(o, said, h, notes)
        return _Figure(still + cap, w, h, [], [], [], {"frame": frame}, notes)
    parts = _parts(st, everything=f"all {traj._word}")
    shares = {p.key: traj.made[p.mask].mean(axis=0) for p in parts}
    d = _draw(traj, frame, shown, None, o, m)
    _strong(d, strength(shares["all"]))
    labels = {k: traj.label(k) for k in shown}
    xb = d.w + 4.0 + max((text_width(s, 10.0) for s in labels.values()), default=0.0) + 10.0
    bw = 110.0
    chips, bottom = _chips(parts, 18.0, 12.0, max(d.w, xb + bw + 40) - 36.0)
    top = bottom + 8.0
    items: list[Item] = [*chips, Group("tv-diagram", d.items, translate=(0.0, top))]
    hidden: list[Group] = []
    y = top + 20.0
    for k in shown:
        items += [_t(xb - 8, y + 8.5, labels[k], 10.0, "text" if k in d.lines else "text_muted", "end"),
                  Rect(xb, y, bw, 10, Paint(fill="panel"))]
        for p in parts:
            v = float(shares[p.key][k])
            bar = Group(f"tv-bar tv-b{p.key}", [Rect(xb, y, bw * v, 10, Paint(fill=traj.contacts[k].kind)),
                                              _t(xb + bw + 6, y + 8.5, f"{100 * v:.0f} %", 9.5, "text_muted")])
            items.append(bar)
            if p.key != "all":
                hidden.append(bar)
        y += 15.0
    rules = _switching(parts, shares, d) + [f"{_R}:has(.tv-pick:is(:hover,:focus)) .tv-bar.tv-ball{{display:none}}"]
    rules += [",".join(f"{u} .tv-bar.tv-b{p.key}" for u in _chosen(f".tv-pick.tv-s{p.key}")) + "{display:inline}" for p in parts]
    cap, h = _caption(o, said, max(top + d.h, y + 4), notes)
    data = {"frame": frame, "states": {p.name: {traj.label(k): round(float(shares[p.key][k]), 3) for k in shown} for p in parts}}
    return _Figure(items + cap, max(d.w, xb + bw + 44), h, rules, list(chips), hidden, data, notes, d)


def _played(traj: Trajectory, st: "States | None", o: dict[str, Any], m: "Metrics | None") -> _Figure:
    shown = traj.shown(o["least"], st)
    frame = traj._fullest(shown) if o["frame"] is None else int(o["frame"])
    notes: list[str] = []

    def when(a: int, b: int) -> str:                          # what a stretch of frames is called
        if traj.times is None or traj.n_runs > 1:
            return f"frames {a:,} to {b - 1:,}"
        return f"{_span(float(traj.times[a]))} to {_span(float(traj.times[b - 1]))}"

    if not o["interactive"]:
        n = max(2, int(o["stills"]))
        edges = np.linspace(0, traj.n, n + 1).astype(int)
        parts = [_Part("still", when(int(a), int(b)), (np.arange(traj.n) >= a) & (np.arange(traj.n) < b), "text_muted")
                 for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])) if b > a]
        still, w, h = _panels(traj, parts, shown, frame, o, m)
        cap, h = _caption(o, f"Line strength: the share of a stretch's frames with the contact. Structure: frame {frame}.",
                          h, notes)
        return _Figure(still + cap, w, h, [], [], [], {"frame": frame, "stills": [p.name for p in parts]}, notes)
    bins = max(2, min(int(o["bins"]), traj.n))
    seconds = float(o["seconds"])
    which = _bins_of(traj, bins)
    per = np.maximum(np.bincount(which, minlength=bins), 1)
    d = _draw(traj, frame, shown, None, o, m)
    _strong(d, strength(traj.made.mean(axis=0)))
    shares = {k: strength(np.bincount(which, weights=traj.made[:, k].astype(float), minlength=bins) / per) for k in d.lines}
    left = 30.0
    bw = max(d.w - 2 * left, 360.0)
    y = d.h + 6.0
    items: list[Item] = [Group("tv-diagram", d.items)]
    tall = 7.0
    if st is not None:
        items += _band(traj, _parts(st), which, bins, left, y, bw)
    else:
        items.append(Rect(left, y, bw, tall, Paint(fill="panel")))
    ya = y + tall + 3.0
    items += _time_axis(traj, left, ya, bw)
    items.append(Group("tv-cursor", [Rect(left - 1, y - 3, 2, tall + 6, Paint(fill="text"))]))
    hidden: list[Group] = []
    yl = ya + (44.0 if traj.n_runs > 1 else 32.0)
    for b in range(bins):
        fs = np.flatnonzero(which == b)
        items.append(Group(f"tv-t tv-t{b}", [Rect(left + b * bw / bins, y - 3, bw / bins + 0.05, tall + 6, Paint(fill="text", opacity=0.0))]))
        said = Group(f"tv-at tv-a{b}", [_t(left, yl, when(int(fs[0]), int(fs[-1]) + 1) if len(fs) else "", 10.0, bold=True)])
        items.append(said)
        hidden.append(said)
    stop = Group("tv-stop", [Rect(left + bw - 52, yl - 13, 52, 18, Paint(stroke="panel_border", fill="background", width=1.0), rx=9),
                             Rect(left + bw - 42, yl - 8, 3, 8, Paint(fill="text")), Rect(left + bw - 37, yl - 8, 3, 8, Paint(fill="text")),
                             _t(left + bw - 29, yl - 0.5, "stop", 9.5)])
    items.append(stop)
    rules = [f"@keyframes {_A}-c{{to{{transform:translateX({bw:.1f}px)}}}}",
             f"{_R} .tv-cursor{{animation:{_A}-c {seconds:g}s linear infinite}}",
             f"{_R} .tv-t{{cursor:crosshair}}{_R} .tv-t:hover{{opacity:.25}}",
             f"{_R} .tv-stop{{cursor:pointer}}{_R} .tv-stop:focus{{outline:none}}"
             f"{_R} .tv-stop:is(:hover,:focus) rect:first-of-type{{stroke-width:1.8px}}"]
    for k, s in shares.items():
        cycle = [*s.tolist(), float(s[0])]
        stops = "".join(f"{100 * b / bins:.4g}%{{opacity:{v:g}}}" for b, v in enumerate(cycle)
                        if b in (0, bins) or not (cycle[b - 1] == v == cycle[b + 1]))
        rules += [f"@keyframes {_A}-k{k}{{{stops}}}", f"{_R} .tv-k{k}{{animation:{_A}-k{k} {seconds:g}s linear infinite}}"]
    rules += [f"{_R}:has(.tv-stop:is(:hover,:focus)) :is(.tv-k,.tv-cursor){{animation-play-state:paused}}",
              f"{_R}:has(.tv-t:hover) .tv-k{{animation:none}}{_R}:has(.tv-t:hover) .tv-cursor{{visibility:hidden}}"]
    for b in range(bins):
        rules.append(f"{_R}:has(.tv-t{b}:hover) .tv-a{b}{{display:inline}}")
        rules += _by_value((f"{_R}:has(.tv-t{b}:hover)",), {k: float(s[b]) for k, s in shares.items()})
    cap, h = _caption(o, f"Line strength: the share of a stretch's frames with the contact. Structure: frame {frame}.",
                      yl + 10, notes)
    return _Figure(items + cap, max(d.w, left + bw + left), h, rules, [stop], hidden, {"frame": frame, "bins": bins}, notes, d)


def _arrow(a: tuple[float, float], b: tuple[float, float], ra: float, rb: float, width: float,
           opacity: float) -> tuple[list[Item], tuple[float, float], tuple[float, float]]:
    """A bent arrow from one disc to another, to the right of the straight way so that there and back lie apart;
    with it, where a number can stand and which way is outward."""
    length = math.dist(a, b) or 1.0
    ux, uy = (b[0] - a[0]) / length, (b[1] - a[1]) / length
    px, py = -uy, ux
    sx, sy = a[0] + ux * (ra + 3) + px * 7, a[1] + uy * (ra + 3) + py * 7
    head = 5.0 + 1.2 * width
    ex, ey = b[0] - ux * (rb + 4) + px * 7, b[1] - uy * (rb + 4) + py * 7
    mx, my = (sx + ex) / 2 + px * 16, (sy + ey) / 2 + py * 16
    tx, ty = ex - mx, ey - my                                  # the way the curve runs where it ends
    tl = math.hypot(tx, ty) or 1.0
    tx, ty = tx / tl, ty / tl
    bx, by = ex - tx * head, ey - ty * head
    paint = Paint(stroke="text", width=width, opacity=opacity, cap="butt")
    box = (min(sx, mx, ex), min(sy, my, ey), max(sx, mx, ex), max(sy, my, ey))
    curve = (("M", float(sx), float(sy)), ("Q", float(mx), float(my), float(bx), float(by)))
    tip = Polygon(((ex, ey), (bx - ty * head * 0.5, by + tx * head * 0.5), (bx + ty * head * 0.5, by - tx * head * 0.5)),
                  Paint(fill="text", opacity=opacity))
    hit = Path(curve, Paint(stroke="background", width=12.0, opacity=0.0), bbox=box)
    return [Path(curve, paint, bbox=box), tip, hit], ((sx + 2 * mx + ex) / 4 + px * 8, (sy + 2 * my + ey) / 4 + py * 8), (px, py)


def _network(traj: Trajectory, st: States, o: dict[str, Any], m: "Metrics | None") -> _Figure:
    if not traj.ordered:
        raise ValueError("a network of changes needs frames that follow each other in time, and this trajectory was "
                         "given as samples without an order (ordered=False)")
    shown = traj.shown(o["least"], st)
    frame = traj._fullest(shown) if o["frame"] is None else int(o["frame"])
    parts = _parts(st)
    n = len(parts)
    ids = np.where(st.of_frame >= 0, st.of_frame, st.n)
    patience = traj._frames_in(float(o["lasting"]))
    moves = lasting_changes(ids, patience, traj.runs)
    count = np.zeros((n, n), dtype=int)
    for _, _, a, b in moves:
        count[a, b] += 1
    share = [p.share for p in parts]
    todo, order = set(range(n)), [int(np.argmax(share))]      # around a ring: next the state that changes most with the last
    todo.discard(order[0])
    while todo:
        nxt = max(todo, key=lambda j: (count[order[-1], j] + count[j, order[-1]], share[j]))
        order.append(nxt)
        todo.discard(nxt)
    ring = 0.0 if n == 1 else 96.0 if n <= 4 else 130.0
    radius = [9.0 + 46.0 * math.sqrt(s) for s in share]
    cx, cy = 62.0 + ring + 56.0, 44.0 + ring + 56.0
    pos = {s: (cx + ring * math.sin(2 * math.pi * i / n), cy - ring * math.cos(2 * math.pi * i / n)) for i, s in enumerate(order)}
    most = max(1, int(count.max()))
    pairs = sorted(((a, b) for a in range(n) for b in range(n) if a != b and count[a, b]), key=lambda ab: (-count[ab], ab))
    net: list[Item] = []
    for a, b in pairs:
        said = n <= 4 or count[a, b] >= max(2, 0.1 * most)    # in a crowd only the arrows that count get a number
        drawn, (lx, ly), _ = _arrow(pos[a], pos[b], radius[a], radius[b], 0.9 + 4.5 * count[a, b] / most, 0.8 if said else 0.35)
        if said:
            words = str(int(count[a, b]))
            wide = text_width(words, 9.5, True) + 6
            drawn += [Rect(lx - wide / 2, ly - 7, wide, 12, Paint(fill="background", opacity=0.85)),
                      _t(lx, ly + 3, words, 9.5, anchor="middle", bold=True)]
        net.append(Group(f"tv-edge tv-e{parts[a].key}-{parts[b].key} tv-of{parts[a].key} tv-of{parts[b].key}", drawn))
    nodes: list[Group] = []
    for s, p in enumerate(parts):
        x, y = pos[s]
        node: list[Item] = [Circle(x, y, radius[s], Paint(fill=p.colour, stroke="background", width=1.5))]
        if radius[s] >= 26:                                   # room in the disc for the name and the share
            node += [_t(x, y - 1, p.name, 10.5, "state_text", "middle", bold=True),
                     _t(x, y + 11, f"{100 * share[s]:.0f} %", 9.5, "state_text", "middle")]
        else:
            ox, oy = (x - cx, y - cy) if ring else (0.0, 1.0)  # the name outside the ring, away from its middle
            far = math.hypot(ox, oy) or 1.0
            ox, oy = ox / far, oy / far
            anchor = "start" if ox > 0.3 else "end" if ox < -0.3 else "middle"
            node.append(_t(x + ox * (radius[s] + 7), y + oy * (radius[s] + 11) + 3.5, f"{p.name}  {100 * share[s]:.0f} %",
                           10.0, anchor=anchor, bold=True))
        nodes.append(Group(f"tv-pick tv-node tv-s{p.key}", node))
    box = [b for b in (item_bounds(g) for g in [*net, *nodes]) if b is not None]
    x_lo, x_hi = min(b[0] for b in box), max(b[2] for b in box)
    shift = 18.0 - x_lo
    wide = x_hi - x_lo + 36.0
    shares = {p.key: traj.made[p.mask].mean(axis=0) for p in parts}
    d = _draw(traj, frame, shown, None, o, m)
    _strong(d, strength(traj.made.mean(axis=0)))
    bottom = max(b[3] for b in box)
    items: list[Item] = [Group("tv-network", [*net, *nodes], translate=(shift, 0.0)), Group("tv-diagram", d.items, translate=(wide, 0.0))]
    rules = _switching(parts, shares, d) + [f"{_R} .tv-edge{{cursor:pointer;transition:opacity .15s}}",
                                            f"{_R} .tv-node:is(:hover,:focus) circle{{stroke-width:3px}}"]
    rules += [",".join(f"{u} .tv-edge:not(.tv-of{p.key})" for u in _chosen(f".tv-pick.tv-s{p.key}")) + f"{{opacity:{FAINT}}}" for p in parts]
    rules += [f"{_R}:has(.tv-e{parts[a].key}-{parts[b].key}:hover) .tv-edge:not(.tv-e{parts[a].key}-{parts[b].key}){{opacity:{FAINT}}}"
              for a, b in pairs]
    notes: list[str] = []
    long = _span(patience * traj.step_ns) if traj.step_ns else f"{patience} frame{'s' if patience != 1 else ''}"
    cap, h = _caption(o, f"{len(moves)} change{'s' if len(moves) != 1 else ''} into a state that then lasts {long}. "
                         "Disc area: the share of the frames.", max(d.h, bottom + 8), notes)
    data = {"frame": frame, "changes": {f"{parts[a].name} → {parts[b].name}": int(count[a, b]) for a, b in pairs},
            "lasting_frames": patience}
    return _Figure(items + cap, wide + d.w, h, rules, list(nodes), [], data, notes, d)


def _components(traj: Trajectory, shown: Sequence[int], far: float = 9.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """The two first principal components of the contacts' distances (each at most ``far`` angstrom, brought to a
    mean of 0 and a spread of 1): where every frame lies on them, their weights, the share of the variance each
    holds, and the contacts they are of."""
    cols = [k for k in shown if np.isfinite(traj.distance[:, k]).all()]
    x = np.minimum(traj.distance[:, cols].astype(float), far)
    keep = x.std(axis=0) > 1e-6
    cols = [k for k, ok in zip(cols, keep) if ok]
    if len(cols) < 2:
        raise ValueError("a surface over the contacts' distances needs two contacts or more whose distance changes: "
                         "give two numbers for every frame (x=, y=)")
    x = x[:, keep]
    z = (x - x.mean(axis=0)) / x.std(axis=0)
    values, vectors = np.linalg.eigh(np.cov(z, rowvar=False))
    top = np.argsort(values)[::-1][:2]
    weight = vectors[:, top].T
    for c in range(2):                                         # one sign of the two: the largest weight is positive
        if weight[c, int(np.argmax(np.abs(weight[c])))] < 0:
            weight[c] = -weight[c]
    return z @ weight.T, weight, values[top] / values.sum(), cols


def apart(of_frame: np.ndarray, cell: np.ndarray, n_states: int, blocks: int = 20) -> "float | None":
    """How well the cells of a surface tell the states apart: of a state's frames, the share in cells where that
    state has the most frames; the mean over the states. The cells' owners are learnt on every second of
    ``blocks`` stretches of the frames and counted on the stretches between, both ways."""
    n = len(of_frame)
    if n_states < 2 or n < 2 * blocks:
        return None
    ids = np.where(of_frame >= 0, of_frame, n_states)
    block = (np.arange(n) * blocks) // n
    scores = []
    for parity in (0, 1):
        train = block % 2 == parity
        counts = np.zeros((int(cell.max()) + 1, n_states + 1))
        np.add.at(counts, (cell[train], ids[train]), 1)
        owner = np.where(counts.sum(axis=1) > 0, counts.argmax(axis=1), -2)
        for s in range(n_states):
            w = ~train & (ids == s)
            if w.any():
                scores.append(float((owner[cell[w]] == s).mean()))
    return float(np.mean(scores)) if scores else None


def _number(v: float) -> str:
    """A number at an axis, with a minus sign."""
    return f"{v:g}".replace("-", "−")


def _listed(names: Sequence[str], last: str = "and") -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} {last} {names[-1]}"


def _groups(n: int, pairs: "Sequence[tuple[int, int]]") -> list[list[int]]:
    """The numbers below ``n``, those that pairs join together in one group."""
    of = list(range(n))
    for a, b in pairs:
        old, new = max(of[a], of[b]), min(of[a], of[b])
        of = [new if g == old else g for g in of]
    return [[i for i in range(n) if of[i] == g] for g in sorted(set(of))]


def in_common(a: np.ndarray, b: np.ndarray) -> float:
    """How far two states lie in the same cells of a surface, from the frames each has in every cell: 0 (in no cell
    together) to 1. A cell counts with the eight around it, so that a few frames are not told apart by their cells."""
    def spread(m: np.ndarray) -> np.ndarray:
        p = np.pad(m.astype(float), 1)
        h, w = p.shape
        out = sum((p[1 + i:h - 1 + i, 1 + j:w - 1 + j] for i in (-1, 0, 1) for j in (-1, 0, 1)), np.zeros(m.shape))
        return np.asarray(out / out.sum() if out.sum() else out)

    return float(np.minimum(spread(a), spread(b)).sum())


def _care(traj: Trajectory, st: States, per: np.ndarray, count: np.ndarray, score: "float | None") -> list[str]:
    """What a surface does not show although it may look so, a sentence for each: too few frames for its cells,
    states that lie on top of each other, depths that no trajectory ties to each other."""
    n, alone = int(count.sum()), int((count == 1).sum())
    if 3 * alone > n:                                        # (about the chance that the next frame opens a new cell)
        return [f"Too few {traj._word} for a surface: {alone:,} of {n:,} lie alone in their cell."]
    out = []
    states = [k for k in range(st.n) if per[k].any()]
    if score is not None and score < 0.5:
        out.append("These axes do not tell the states apart.")
    else:
        same = _groups(len(states), [(i, j) for i in range(len(states)) for j in range(i + 1, len(states))
                                     if in_common(per[states[i]], per[states[j]]) >= 0.5])
        for g in same:
            if len(g) > 1:
                out.append(f"These axes do not tell {_listed([st.names[states[i]] for i in g])} apart.")
    if traj.ordered and traj.n_runs > 1 and len(states) > 1:
        seen = [{int(r) for r in np.unique(traj.runs[st.of_frame == k])} for k in states]
        tied = _groups(len(states), [(i, j) for i in range(len(states)) for j in range(i + 1, len(states)) if seen[i] & seen[j]])
        if len(tied) > 1:
            names = [" + ".join(st.names[states[i]] for i in g) for g in tied]
            out.append(f"No trajectory links {_listed(names) if len(names) <= 4 else f'{len(names)} groups of the states'}: "
                       "their depths do not compare.")
    return out


def _beside(at: "list[tuple[float, float]]", gap: float, box: tuple[float, float, float, float]) -> "list[tuple[float, float]]":
    """Marks that would cover each other, moved apart by as little as keeps them ``gap`` apart inside ``box``."""
    p = [list(q) for q in at]
    for _ in range(60):
        moved = False
        for i in range(len(p)):
            for j in range(i + 1, len(p)):
                dx, dy = p[j][0] - p[i][0], p[j][1] - p[i][1]
                d = math.hypot(dx, dy)
                if d < gap - 0.01:
                    ux, uy = (dx / d, dy / d) if d > 1e-6 else (1.0, 0.0)
                    by = (gap - d) / 2.0
                    p[i], p[j] = [p[i][0] - ux * by, p[i][1] - uy * by], [p[j][0] + ux * by, p[j][1] + uy * by]
                    moved = True
        p = [[min(max(x, box[0]), box[2]), min(max(y, box[1]), box[3])] for x, y in p]
        if not moved:
            break
    return [(x, y) for x, y in p]


def _surface(traj: Trajectory, st: States, o: dict[str, Any], m: "Metrics | None") -> _Figure:
    shown = traj.shown(o["least"], st)
    frame = traj._fullest(shown) if o["frame"] is None else int(o["frame"])
    parts = _parts(st)
    weight = cols = held = None
    if o["x"] is None and o["y"] is None:
        at, weight, held, cols = _components(traj, shown)
        vx, vy = at[:, 0], at[:, 1]
        names = [f"Component {c + 1} ({100 * held[c]:.0f} % of the variance)" for c in range(2)]
    else:
        if o["x"] is None or o["y"] is None:
            raise ValueError("a surface takes two numbers for every frame: give x and y, or neither")
        vx, vy = np.asarray(o["x"], dtype=float), np.asarray(o["y"], dtype=float)
        if len(vx) != traj.n or len(vy) != traj.n:
            raise ValueError(f"x and y hold {len(vx)} and {len(vy)} numbers, and the trajectory has {traj.n} frames")
        names = list(o["labels"] or ("x", "y"))
    cells = max(4, int(o["cells"]))
    few = int(o["few"]) if o["few"] is not None else max(3, min(10, round(traj.n / 300)))
    ok = np.isfinite(vx) & np.isfinite(vy)

    def edges(v: np.ndarray) -> np.ndarray:
        lo, hi = float(v[ok].min()), float(v[ok].max())
        pad = (hi - lo) * 0.02 or 0.5
        return np.linspace(lo - pad, hi + pad, cells + 1)

    ex, ey = edges(vx), edges(vy)
    ix = np.clip(np.searchsorted(ex, vx, side="right") - 1, 0, cells - 1)
    iy = np.clip(np.searchsorted(ey, vy, side="right") - 1, 0, cells - 1)
    per = np.zeros((len(parts), cells, cells))
    for i, p in enumerate(parts):
        np.add.at(per[i], (ix[p.mask & ok], iy[p.mask & ok]), 1)
    count = per.sum(axis=0)
    owner = per.argmax(axis=0)
    energy = -np.log(np.maximum(count, 1e-12) / count.max())
    level = np.minimum(energy.astype(int), 5)
    side = 300.0
    cw = side / cells
    across, up = _ticks(float(ex[0]), float(ex[-1]), 4), _ticks(float(ey[0]), float(ey[-1]), 4)
    x0 = 18.0 + 14.0 + 8.0 + max(text_width(_number(v), 9.5) for v in up) + 8.0      # the axis' name, its numbers
    chips, bottom = _chips(parts, 18.0, 12.0, x0 + side + 60.0)
    y0 = bottom + 16.0
    surface: list[Item] = [Rect(x0, y0, side, side, Paint(fill="background", stroke="panel_border", width=0.8))]
    for i, p in enumerate(parts):
        mine: list[Item] = []
        for b in range(cells):                                # rows of cells; neighbours of one colour are one rectangle
            a = 0
            token = [("thin" if count[c, b] < few else f"depth_{level[c, b]}") if count[c, b] > 0 and owner[c, b] == i else ""
                     for c in range(cells)]
            for c in range(1, cells + 1):
                if c == cells or token[c] != token[a]:
                    if token[a]:
                        mine.append(Rect(x0 + a * cw, y0 + side - (b + 1) * cw, (c - a) * cw + 0.05, cw + 0.05, Paint(fill=token[a])))
                    a = c
        surface.append(Group(f"tv-cells tv-m{p.key}", mine))
    marks: list[Group] = []
    marked = [i for i, p in enumerate(parts) if p.key != "x" and per[i].any()]
    spots = [(int(a), int(b)) for a, b in (np.unravel_index(int(per[i].argmax()), per[i].shape) for i in marked)]
    centres = _beside([(x0 + (a + 0.5) * cw, y0 + side - (b + 0.5) * cw) for a, b in spots], 18.5,
                      (x0 + 10.0, y0 + 10.0, x0 + side - 10.0, y0 + side - 10.0))
    for i, (mx, my) in zip(marked, centres):
        p = parts[i]
        marks.append(Group(f"tv-pick tv-mark tv-s{p.key}", [Circle(mx, my, 8.0, Paint(fill="background", stroke=p.colour, width=2.2)),
                                                           _t(mx, my + 3.3, str(i + 1), 9.0, anchor="middle", bold=True)]))
    axes: list[Group] = []
    ticks: list[Item] = []
    edge = Paint(stroke="text_muted", width=1.0)
    for v in across:
        tx = x0 + side * (v - ex[0]) / (ex[-1] - ex[0])
        ticks += [Line(tx, y0 + side, tx, y0 + side + 4.0, edge), _t(tx, y0 + side + 15, _number(v), 9.5, "text_muted", "middle")]
    for v in up:
        ty = y0 + side - side * (v - ey[0]) / (ey[-1] - ey[0])
        ticks += [Line(x0 - 4.0, ty, x0, ty, edge), _t(x0 - 7, ty + 3.4, _number(v), 9.5, "text_muted", "end")]
    ticks += [Line(x0, y0, x0, y0 + side, edge), Line(x0, y0 + side, x0 + side, y0 + side, edge)]
    wide = [text_width(s, 11.0) for s in names]
    middle = (x0 + side / 2, y0 + side / 2)
    axes.append(Group("tv-axis tv-ax0", [Rect(middle[0] - wide[0] / 2 - 6, y0 + side + 21, wide[0] + 12, 18, Paint(fill="background", opacity=0.0)),
                                         _t(middle[0], y0 + side + 34, names[0], 11.0, anchor="middle")]))
    axes.append(Group("tv-axis tv-ax1", [Rect(14.0, middle[1] - wide[1] / 2 - 6, 18, wide[1] + 12, Paint(fill="background", opacity=0.0)),
                                         replace(_t(27.0, middle[1], names[1], 11.0, anchor="middle"), turn=-90.0)]))
    xl = x0 + side + 14.0
    # Of frames in time the share is a population, and its logarithm an energy; samples need not be one.
    key: list[Item] = []
    yk = y0
    if (count >= few).any():                                 # (a surface all of thin cells has no depth to read)
        key.append(_t(xl, y0 + 9, "kT" if traj.ordered else "−ln", 9.5, "text_muted"))
        for i in range(6):
            key += [Rect(xl, y0 + 16 + 13 * i, 12, 13.05, Paint(fill=f"depth_{i}")), _t(xl + 17, y0 + 19.5 + 13 * i, str(i), 9.5, "text_muted")]
        key.append(_t(xl + 17, y0 + 19.5 + 13 * 6, "6", 9.5, "text_muted"))
        yk = y0 + 112.0
    thin = f"< {few} {traj._word}"
    if (count[count > 0] < few).any():
        key += [Rect(xl, yk, 12, 12, Paint(fill="thin")), _t(xl + 17, yk + 9.5, thin, 9.5, "text_muted")]
    left = xl + 17.0 + text_width(thin, 9.5) + 16.0
    shares = {p.key: traj.made[p.mask].mean(axis=0) for p in parts}
    d = _draw(traj, frame, shown, None, o, m)
    _strong(d, strength(traj.made.mean(axis=0)))
    items: list[Item] = [*chips, Group("tv-surface", [*surface, *ticks, *key, *axes, *marks]),
                         Group("tv-diagram", d.items, translate=(left, y0 - 18.0))]
    rules = _switching(parts, shares, d) + [f"{_R} :is(.tv-cells,.tv-mark){{transition:opacity .15s}}",
                                            f"{_R} .tv-mark:is(:hover,:focus) circle{{stroke-width:3.4px}}"]
    for p in parts:
        under = _chosen(f".tv-pick.tv-s{p.key}")
        rules.append(",".join(f"{u} .tv-cells:not(.tv-m{p.key})" for u in under) + f"{{opacity:{FAINT}}}")
        rules.append(",".join(f"{u} .tv-mark:not(.tv-s{p.key})" for u in under) + "{opacity:.3}")
    score = apart(st.of_frame, ix * cells + iy, st.n)
    data: dict[str, Any] = {"frame": frame, "cells": cells, "few": few, "apart": score, "axes": names}
    notes: list[str] = []
    said = f"Cells: −ln of the share of the {traj._word}" + (", in kT" if traj.ordered else "") if (count >= few).any() else \
        f"Cells: where the {traj._word} lie"
    if weight is not None and cols is not None and held is not None:
        rules.append(f"{_R} .tv-axis{{cursor:help}}")
        for c in range(2):                                    # an axis pointed at: the contacts it is made of
            mag = np.abs(weight[c]) / np.abs(weight[c]).max()
            values = {k: FAINT for k in d.lines}
            values.update({k: float(strength(v)) for k, v in zip(cols, mag) if k in d.lines})
            rules += _by_value((f"{_R}:has(.tv-ax{c}:hover)",), values)
        data["components"] = [{"variance": round(float(held[c]), 4),
                               "weights": {traj.label(k): round(float(wt), 4) for k, wt in zip(cols, weight[c])}} for c in range(2)]
        said += f". Axes: principal components of the distances of {len(cols)} contacts"
    cap, h = _caption(o, said + ".", max(y0 + side + 42, y0 - 18 + d.h), notes)
    care = _care(traj, st, per, count, score)
    if o["caption"]:                                         # said in the figure too: it goes where the result does not
        for words in care:
            cap.append(_t(18.0, h + 10, words, 9.5, "text", bold=True))
            h += 15.0
    return _Figure(items + cap, left + d.w, h, rules, [*chips, *marks], [], data, notes, d, care)


_VIEW = {"movement": _movement, "rows": _rows, "states": _states, "played": _played, "network": _network,
         "surface": _surface}
_NEEDS_STATES = ("states", "network", "surface")


def render(traj: Trajectory, view: str, theme: "str | Palette", metrics: "Metrics | None",
           options: dict[str, Any]) -> RenderResult:
    """:meth:`Trajectory.render <bindview.trajectory.Trajectory.render>`."""
    if view not in VIEWS:
        raise ValueError(f"unknown view {view!r}; a trajectory has {', '.join(VIEWS)}")
    o = {**OPTIONS[""], **OPTIONS[view]}
    unknown = sorted(set(options) - set(o))
    if unknown:
        raise TypeError(f"the view {view!r} takes no {', '.join(unknown)}; it takes {', '.join(sorted(o))}")
    o.update(options)
    warnings = list(traj.warnings)
    st = traj.states(o["states"]) if o["states"] is not None else None
    if st is None and view in _NEEDS_STATES:
        st = traj.poses()
        warnings.append(f"no states were given: the figure shows the poses the ligand comes back to "
                        f"({st.n} of them, with {100 * (1 - st.unassigned):.0f} % of the {traj._word})")
    if st is not None and st.n == 0:                         # every frame in no state: nothing to tell apart
        if view in _NEEDS_STATES:
            raise ValueError("there are no states to draw: " + ("every frame is in no state" if o["states"] is not None else
                             "the ligand comes back to no pose, so say which frame is in which state (states=)"))
        st = None
    if view in ("rows", "played") and not traj.ordered:
        raise ValueError(f"the view {view!r} needs frames that follow each other in time, and this trajectory was given "
                         "as samples without an order (ordered=False)")
    css_vars = isinstance(theme, str) and theme.lower() == "auto"
    light, dark = scheme(o["colors"])
    palette = _with_extras(light if css_vars else get_palette(theme, o["colors"]))
    fig = _VIEW[view](traj, st, o, metrics)                   # type: ignore[arg-type]
    warnings += fig.care
    items, w, h = fig.items, fig.w, fig.h
    box = items_bounds(items)
    if box is not None:                                       # nothing is cut off at the right or at the bottom
        w, h = max(w, box[2] + 18.0), max(h, box[3] + 6.0)
    if o["title"]:
        size = (metrics or Metrics()).title_font
        items = [_t(18.0, 12.0 + size, str(o["title"]), size, bold=True), Group("tv-body", items, translate=(0.0, size + 14.0))]
        w, h = max(w, text_width(str(o["title"]), size, True) + 36.0), h + size + 14.0
    css = "".join(fig.rules) if o["interactive"] else ""
    scope = "tv-" + hashlib.sha256(f"{view}{css}".encode()).hexdigest()[:8]
    scene = Scene(w, h, [Group(f"tv tv-{view} {scope}", items)], title=str(o["title"] or traj.name or ""), notes=list(fig.notes))
    hooks: "Hooks | bool" = False
    if css:
        hooks = Hooks(focus={id(g): 0 for g in fig.focus}, hidden={id(g) for g in fig.hidden},
                      css=css.replace(_R, f".{scope}").replace(_A, scope))
    else:                                                     # for print: what waits to be pointed at is left out
        gone = {id(g) for g in fig.hidden}
        _drop(scene.items, gone)
    svg, _ = svg_and_css(scene, palette, background=o["background"], css_vars=css_vars,
                         dark_palette=_with_extras(dark) if css_vars else None, scale=float(o["scale"]), interactive=hooks)
    drawn = fig.drawn.result if fig.drawn is not None else None
    return RenderResult(status="ok", svg=svg, figure=view, warnings=warnings, style=str(o["style"]), scene=scene,
                        theme="auto" if css_vars else palette.name if isinstance(theme, Palette) else str(theme).lower(),
                        atoms=dict(drawn.atoms) if drawn is not None else {}, data=fig.data, notes=list(fig.notes),
                        graph=drawn.graph if drawn is not None else None)


def _drop(items: list[Item], gone: set[int]) -> None:
    items[:] = [it for it in items if id(it) not in gone]
    for it in items:
        if isinstance(it, Group):
            _drop(it.items, gone)
