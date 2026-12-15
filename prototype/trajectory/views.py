"""More ways to draw an ensemble: what a trajectory adds over one structure. SKETCHES, to choose from.

    timeline(d)      every contact against time, with the states above it
    persistence(d)   how each contact's time is made up: of long stays or of flicker
    distances(d)     the distance of each contact over all frames, made or not
    together(d)      which contacts come together and which come instead of each other
    states(d)        the frames sorted by the contacts that switch together; one library diagram per state
    mobility(d)      the library's diagram with a halo on every ligand atom as wide as the atom moves in its pocket

Each returns (svg, width, height). The tables come from prep.py; a diagram is the library's own
(``Diagram.from_structure`` with records that carry an occupancy), everything around it is drawn here.
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import own_readers  # noqa: E402
from prep import Frames, classes_of, diagram_of, key_of, ligand_atoms, rows_of, with_coords  # noqa: E402

from bindview import read_structure  # noqa: E402
from bindview.distance_table import CATION, GREASY, HBOND, SALT, STACK  # noqa: E402
from bindview.residues import format_residue_label  # noqa: E402
from bindview.textmetrics import text_width  # noqa: E402
from bindview.theme import LIGHT  # noqa: E402

FONT = "Helvetica, Arial, 'Liberation Sans', sans-serif"
INK, QUIET, RULE, GROUND = "#1f2933", "#52606d", "#cbd2d9", "#f1f3f5"
WORDS = {"hbond": "H-bond", "saltbridge": "salt bridge", "pi_cation": "π–cation", "pi_stacking": "π-stacking",
         "hydrophobic": "hydrophobic", "metal": "metal", "halogen": "halogen bond"}
CUT = {"hbond": HBOND, "saltbridge": SALT, "pi_cation": CATION, "pi_stacking": STACK, "hydrophobic": GREASY}
KINDS = ["saltbridge", "hbond", "pi_stacking", "pi_cation", "halogen", "metal", "hydrophobic"]
STATE_SHADES = ("#7c8aa5", "#0f766e", "#b08968", "#7c3aed", "#be123c")
TOGETHER, INSTEAD = "#0b6e99", "#c2255c"
SHOWN = 0.10                        # a contact made in a smaller share of the frames is left out of a figure


def colour(kind: str) -> str:
    return getattr(LIGHT, kind)


# ------------------------------------------------------------------------------------------------ the tables
@dataclass
class Data:
    name: str                       # what it is, for a title
    made: np.ndarray                # frames x contacts
    at: np.ndarray                  # the detector's distance where made
    every: np.ndarray               # the distance in every frame
    times: np.ndarray               # as the trajectory gives them (ps)
    contacts: list
    ligand_xyz: np.ndarray          # frames x heavy atoms x 3
    ligand_names: list
    topology: str
    trajectory: str
    ligand: str
    smiles: str
    ordered: bool = True            # frames follow each other in time
    of: str = "frames"
    partners: "list | None" = None  # the chains a ligand that is a chain lies on (prep.py)
    run: "np.ndarray | None" = None # of several trajectories read as one: which of them a frame is of
    stride: int = 1                 # every so many frames of the files were taken
    first: int = 0                  # of one run cut out of several: where it begins in the whole

    @property
    def n(self) -> int:
        return len(self.made)

    @property
    def occ(self) -> np.ndarray:
        return self.made.mean(axis=0)

    @property
    def step_ns(self) -> float:
        return float(np.median(np.diff(self.times)[np.diff(self.runs) == 0])) / 1000.0

    @property
    def runs(self) -> np.ndarray:
        return self.run if self.run is not None else np.zeros(self.n, dtype=int)

    @property
    def n_runs(self) -> int:
        return len(np.unique(self.runs))

    def one(self, r: int) -> "Data":
        """One of several trajectories that were read as one."""
        from dataclasses import replace as _replace
        w = np.flatnonzero(self.runs == r)
        a, b = int(w[0]), int(w[-1]) + 1
        return _replace(self, name=f"{self.name}, run {r + 1}", made=self.made[a:b], at=self.at[a:b], every=self.every[a:b],
                        times=self.times[a:b], ligand_xyz=self.ligand_xyz[a:b], run=None, first=self.first + a)

    def reader(self) -> Frames:
        key = (tuple(self.trajectory) if not isinstance(self.trajectory, str) else self.trajectory, self.stride)
        if key not in _READ:
            _READ[key] = Frames(self.trajectory, self.stride)
        return _READ[key]

    def frame_xyz(self, i: int) -> np.ndarray:
        """The coordinates of frame ``i`` of these tables."""
        return self.reader().frame(self.first + i)

    def frames_xyz(self):
        reader = self.reader()
        for i in range(self.first, self.first + self.n):
            yield reader.frame(i)

    def label(self, k: int, kind: bool = True) -> str:
        c = self.contacts[k]
        chains = {x["chain"] for x in self.contacts}
        res = format_residue_label(c["resname"], c["number"], c["icode"], c["chain"] if len(chains) > 1 else None)
        if c.get("mine"):                                     # of a chain: its own residue, then the one it meets
            res = "+".join(f"{name.capitalize()}{number}" for number, name in c["mine"]) + " · " + res
        if not kind:
            return res
        twins = [x for x in self.contacts if (x["kind"], x["chain"], x["number"]) == (c["kind"], c["chain"], c["number"])]
        more = ""
        if len(twins) > 1 and c["kind"] == "hbond":
            more = " " + "/".join(sorted({a for s in c["ligand_sets"] for a in s}))
        return f"{res} {WORDS[c['kind']]}{more}"

    def rows(self, least: float = SHOWN) -> list:
        """The contacts of a figure, in its order: the chain that is contacted most first, then along the chain."""
        occ = self.occ
        weight: dict = {}
        for k, c in enumerate(self.contacts):
            weight[c["chain"]] = weight.get(c["chain"], 0.0) + occ[k]
        keep = [k for k in range(len(self.contacts)) if occ[k] >= least]
        return sorted(keep, key=lambda k: (-weight[self.contacts[k]["chain"]], self.contacts[k]["chain"],
                                           self.contacts[k]["number"], KINDS.index(self.contacts[k]["kind"]),
                                           -occ[k]))

    def typical(self, which: "np.ndarray | None" = None) -> int:
        """The frame to draw for some frames: it makes the contacts that most of them make and not the others."""
        which = np.ones(self.n, dtype=bool) if which is None else which
        occ = self.made[which].mean(axis=0)
        score = np.where(self.made, occ[None, :], 1.0 - occ[None, :]).sum(axis=1)
        score[~which] = -1.0
        return int(np.argmax(score))


_READ: dict = {}


def load(stem: str, name: str, topology: str, trajectory: str, ordered: bool = True, of: str = "frames") -> Data:
    z, meta = np.load(f"{stem}.npz"), json.load(open(f"{stem}.json"))
    return Data(name, z["made"], z["at"], z["every"], z["times"], meta["contacts"], z["xyz_ligand"],
                [str(x) for x in z["ligand_names"]], topology, trajectory, meta["ligand"], meta["smiles"], ordered, of,
                meta.get("partners"), z["run"] if "run" in z.files else None, meta.get("stride", 1))


# ---------------------------------------------------------------------------------------------- small things
def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x: float, y: float, s: str, size: float = 10.0, fill: str = INK, anchor: str = "start", bold: bool = False,
         italic: bool = False) -> str:
    more = (' font-weight="bold"' if bold else "") + (' font-style="italic"' if italic else "")
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}"{more}>{esc(s)}</text>'


def rect(x: float, y: float, w: float, h: float, fill: str, opacity: float = 1.0, rx: float = 0.0, stroke: str = "") -> str:
    more = f' stroke="{stroke}" stroke-width="0.6"' if stroke else ""
    return (f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{fill}" fill-opacity="{opacity:.2f}"'
            f' rx="{rx}"{more}/>')


def line(x1: float, y1: float, x2: float, y2: float, stroke: str = RULE, width: float = 0.8, dash: str = "") -> str:
    more = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{width}"{more}/>'


def page(width: float, height: float, body: list) -> tuple:
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" viewBox="0 0 {width:.0f} '
           f'{height:.0f}" font-family="{FONT}"><rect width="{width:.0f}" height="{height:.0f}" fill="#ffffff"/>'
           + "".join(body) + "</svg>")
    return svg, width, height


def head(d: Data, what: str, sub: str) -> list:
    return [text(18, 24, f"{d.name}: {what}", 12.5, bold=True), text(18, 40, sub, 9.5, QUIET)]


def name_cell(d: Data, k: int, x: float, y: float) -> list:
    """A contact's name, right-aligned at x, with a dot in the colour of its kind."""
    lab = d.label(k)
    w = text_width(lab, 10.0)
    return [f'<circle cx="{x - w - 8:.1f}" cy="{y - 3.4:.1f}" r="3.2" fill="{colour(d.contacts[k]["kind"])}"/>',
            text(x, y, lab, 10.0, anchor="end")]


def span(ns: float) -> str:
    if ns >= 1000:
        return f"{ns / 1000:.2g} µs"
    return f"{ns:.0f} ns"


def episodes(column: np.ndarray, run: "np.ndarray | None" = None) -> np.ndarray:
    """The lengths, in frames, of the stays of a contact: runs of frames that make it. ``run``: which trajectory
    a frame is of, where there are several; a stay ends where its trajectory does."""
    if run is not None and len(run) and run[0] != run[-1]:
        return np.concatenate([episodes(column[run == r]) for r in np.unique(run)])
    m = np.r_[0, column.astype(np.int8), 0]
    return np.flatnonzero(np.diff(m) == -1) - np.flatnonzero(np.diff(m) == 1)


def changes_at(state: np.ndarray, run: "np.ndarray | None" = None) -> np.ndarray:
    """The frames after which the state is another, within one trajectory."""
    differ = np.diff(state) != 0
    if run is not None:
        differ &= np.diff(run) == 0
    return np.flatnonzero(differ)


# -------------------------------------------------------------------------------------------- the states
def linkage(sim: np.ndarray, least: float) -> list:
    """Groups by average linkage: the two most alike are joined while they are alike by ``least`` or more."""
    groups = [[i] for i in range(len(sim))]
    while len(groups) > 1:
        best, pair = -2.0, None
        for a in range(len(groups)):
            for b in range(a + 1, len(groups)):
                s = float(np.mean([sim[i, j] for i in groups[a] for j in groups[b]]))
                if s > best:
                    best, pair = s, (a, b)
        if best < least or pair is None:
            break
        a, b = pair
        groups[a] = groups[a] + groups[b]
        del groups[b]
    return groups


def phi(made: np.ndarray) -> np.ndarray:
    x = made.astype(float)
    x = x - x.mean(axis=0)
    sd = np.sqrt((x ** 2).mean(axis=0))
    sd[sd == 0] = 1.0
    return (x.T @ x) / len(x) / np.outer(sd, sd)


def leaf_order(sim: np.ndarray) -> list:
    """An order that puts what is alike side by side: the groups of an average linkage, joined end to end."""
    groups = [[i] for i in range(len(sim))]
    while len(groups) > 1:
        best, pair = -2.0, (0, 1)
        for a in range(len(groups)):
            for b in range(a + 1, len(groups)):
                s = float(np.mean([sim[i, j] for i in groups[a] for j in groups[b]]))
                if s > best:
                    best, pair = s, (a, b)
        a, b = pair
        ga, gb = groups[a], groups[b]
        ends = [(sim[ga[-1], gb[0]], ga + gb), (sim[ga[-1], gb[-1]], ga + gb[::-1]),
                (sim[ga[0], gb[0]], ga[::-1] + gb), (sim[ga[0], gb[-1]], gb + ga)]
        groups[a] = max(ends, key=lambda e: e[0])[1]
        del groups[b]
    return groups[0]


@dataclass
class States:
    switches: list                  # groups of contacts that are made and broken together
    of_frame: np.ndarray            # the state of every frame, as an index into names
    names: list
    share: list
    words: list


def find_states(d: Data, low: float = 0.10, high: float = 0.90, alike: float = 0.5, least: float = 0.02) -> States:
    """Rule: contacts that are neither nearly always nor nearly never made, and that are made and broken together
    (phi of 0.5 or more, average linkage), are one switch. A switch is on in a frame that makes half or more of its
    contacts. The state of a frame is which switches are on; a state of under 2 % of the frames is 'other'."""
    occ = d.occ
    var = [k for k in range(len(occ)) if low <= occ[k] <= high]
    groups = [[var[i] for i in g] for g in linkage(phi(d.made[:, var]), alike)] if len(var) > 1 else []
    switches = [g for g in groups if len(g) >= 2]
    on = np.array([d.made[:, g].mean(axis=1) >= 0.5 for g in switches]).T if switches else np.zeros((d.n, 0), dtype=bool)
    codes = [tuple(row) for row in on.tolist()]
    counts: dict = {}
    for c in codes:
        counts[c] = counts.get(c, 0) + 1
    kept = sorted((c for c in counts if counts[c] / d.n >= least), key=lambda c: -counts[c])
    index = {c: i for i, c in enumerate(kept)}
    of_frame = np.array([index.get(c, len(kept)) for c in codes])
    names = [f"state {i + 1}" for i in range(len(kept))] + (["other"] if (of_frame == len(kept)).any() else [])
    share = [float((of_frame == i).mean()) for i in range(len(names))]
    words = []
    for c in kept:
        parts = []
        for flag, g in zip(c, switches):
            residues = sorted({d.label(k, kind=False) for k in g})
            parts.append(("with " if flag else "without ") + ", ".join(residues))
        words.append("; ".join(parts) if parts else "all frames")
    return States(switches, of_frame, names, share, words + (["rare combinations"] if len(names) > len(kept) else []))


def ribbon(d: Data, st: States, x: float, y: float, w: float, bins: int = 280) -> list:
    """One row for each state: as dark as the share of a bin's frames in it."""
    out = []
    which = np.minimum((np.arange(d.n) * bins) // d.n, bins - 1)
    for i, name in enumerate(st.names):
        yy = y + i * 15
        out += [text(x - 8, yy + 9, f"{name}", 10, anchor="end", bold=True), rect(x, yy, w, 11, GROUND)]
        share = np.bincount(which, weights=(st.of_frame == i).astype(float), minlength=bins) / np.bincount(which, minlength=bins)
        out += runs(share, x, yy, w / bins, 11, STATE_SHADES[i % len(STATE_SHADES)])
        out.append(text(x + w + 8, yy + 9, f"{100 * st.share[i]:.0f} %", 9.5, QUIET))
    return out


def runs(share: np.ndarray, x: float, y: float, cell: float, h: float, fill: str) -> list:
    """Cells of one row, neighbours of one darkness drawn as one."""
    out, start = [], 0
    level = np.round(share * 20) / 20
    for b in range(1, len(level) + 1):
        if b == len(level) or level[b] != level[start]:
            if level[start] > 0:
                out.append(rect(x + start * cell, y, (b - start) * cell + 0.3, h, fill, float(level[start])))
            start = b
    return out


def time_axis(d: Data, x: float, y: float, w: float) -> list:
    t0, t1 = d.times[0] / 1e6, d.times[-1] / 1e6                         # µs
    out = [line(x, y, x + w, y, RULE)]
    step = 0.5 if t1 - t0 <= 5 else 1.0
    tick = math.ceil(t0 / step - 1e-9) * step
    while tick <= t1 + 1e-9:
        px = x + (tick - t0) / (t1 - t0) * w
        out += [line(px, y, px, y + 4, RULE), text(px, y + 15, f"{tick:g}", 9, QUIET, "middle")]
        tick += step
    out.append(text(x + w + 8, y + 15, "µs", 9, QUIET, italic=True))
    return out


# ------------------------------------------------------------------------------------------------ the views
def timeline(d: Data, st: "States | None" = None) -> tuple:
    rows = d.rows()
    left, w, bins = 222.0, 560.0, 280
    out = head(d, "its contacts against time",
               f"a cell is {d.n / bins * d.step_ns:.0f} ns and as dark as the share of its frames that make the contact; "
               f"contacts made in {100 * SHOWN:.0f} % of the frames or more")
    y = 58.0
    if st is not None and len(st.names) > 1:
        out += ribbon(d, st, left, y, w, bins)
        y += 15 * len(st.names) + 8
    which = np.minimum((np.arange(d.n) * bins) // d.n, bins - 1)
    per = np.bincount(which, minlength=bins)
    occ = d.occ
    out.append(text(left + w + 8, y - 4, "share", 9, QUIET))
    for k in rows:
        out += name_cell(d, k, left - 8, y + 9.5)
        out.append(rect(left, y, w, 11, GROUND))
        share = np.bincount(which, weights=d.made[:, k].astype(float), minlength=bins) / per
        out += runs(share, left, y, w / bins, 11, colour(d.contacts[k]["kind"]))
        out.append(text(left + w + 8, y + 9.5, f"{100 * occ[k]:.0f} %", 9.5, QUIET))
        y += 14
    out += time_axis(d, left, y + 3, w)
    return page(left + w + 60, y + 30, out)


def persistence(d: Data) -> tuple:
    """A bar as long as the share of the frames that make the contact, cut by the length of the stay a frame is in."""
    rows = d.rows()
    left, w = 222.0, 330.0
    bounds = [(1, 1), (2, 9), (10, 99), (100, 999), (1000, 10 ** 9)]            # in frames
    shade = [0.16, 0.34, 0.54, 0.76, 1.0]
    out = head(d, "how long its contacts last",
               "the bar is the share of the frames that make a contact; the darker a piece, the longer the stays it is made of")
    y = 62.0
    occ = d.occ
    for g in (0.25, 0.5, 0.75, 1.0):
        out += [line(left + g * w, y - 6, left + g * w, y + 14 * len(rows) - 2, "#e4e7eb"),
                text(left + g * w, y - 10, f"{100 * g:.0f} %", 8.5, QUIET, "middle")]
    for k in rows:
        out += name_cell(d, k, left - 8, y + 9.5)
        out.append(rect(left, y, w, 11, GROUND))
        runs_k = episodes(d.made[:, k], d.run)
        x = left
        for (lo, hi), a in zip(bounds, shade):
            frames = int(runs_k[(runs_k >= lo) & (runs_k <= hi)].sum())
            if frames:
                out.append(rect(x, y, frames / d.n * w, 11, colour(d.contacts[k]["kind"]), a))
                x += frames / d.n * w
        stays = (f"one stay of {span(runs_k.max() * d.step_ns)}" if len(runs_k) == 1
                 else f"{len(runs_k):,} stays, the longest {span(runs_k.max() * d.step_ns)}")
        out.append(text(left + w + 10, y + 9.5, stays, 9.5, QUIET))
        y += 14
    y += 12
    out.append(text(left - 8, y + 9, "a stay of", 9.5, QUIET, "end"))
    x = left
    for (lo, hi), a in zip(bounds, shade):
        words = (span(lo * d.step_ns) if lo == hi else f"{span(lo * d.step_ns)} or more" if hi > 10 ** 8
                 else f"{lo * d.step_ns:.0f} to {span(hi * d.step_ns)}")
        out += [rect(x, y, 16, 11, INK, a), text(x + 21, y + 9, words, 9.5, QUIET)]
        x += 21 + text_width(words, 9.5) + 16
    return page(left + w + 210, y + 26, out)


def distances(d: Data) -> tuple:
    """For each contact the distance between its two sides in every frame, made or not."""
    rows = d.rows()
    left, w, lo, hi, row = 222.0, 300.0, 2.0, 9.0, 24.0
    nb = int(round((hi - lo) / 0.1))
    out = head(d, "the distance of each contact, over all frames",
               "between the atoms or the middles of the groups that make it; the tick is the largest distance at which the contact counts")
    y = 60.0
    occ = d.occ
    for k in rows:
        c = d.contacts[k]
        col = colour(c["kind"])
        v = d.every[:, k]
        hist, _ = np.histogram(np.clip(v, lo, hi - 1e-6)[v < hi], bins=nb, range=(lo, hi))
        beyond = float((v >= hi).mean())
        top = max(hist.max(), 1)
        out += name_cell(d, k, left - 8, y + row - 6)
        pts = [f"{left:.1f},{y + row - 2:.1f}"]
        for b, h in enumerate(hist):
            hh = (row - 5) * h / top
            pts += [f"{left + b * w / nb:.1f},{y + row - 2 - hh:.1f}", f"{left + (b + 1) * w / nb:.1f},{y + row - 2 - hh:.1f}"]
        pts.append(f"{left + w:.1f},{y + row - 2:.1f}")
        out.append(f'<polygon points="{" ".join(pts)}" fill="{col}" fill-opacity="0.55" stroke="{col}" stroke-width="0.7"/>')
        out.append(line(left, y + row - 2, left + w, y + row - 2, RULE, 0.6))
        cut = CUT.get(c["kind"])
        if cut is not None:
            px = left + (cut - lo) / (hi - lo) * w
            out.append(line(px, y + 3, px, y + row + 1, INK, 0.9))
        out.append(rect(left + w + 14, y + row - 2 - (row - 5) * beyond, 12, (row - 5) * beyond + 0.01, col, 0.55))
        out.append(line(left + w + 12, y + row - 2, left + w + 28, y + row - 2, RULE, 0.6))
        out.append(text(left + w + 36, y + row - 6, f"made in {100 * occ[k]:.0f} %", 9.5, QUIET))
        y += row
    y += 2
    for a in range(int(lo), int(hi) + 1):
        px = left + (a - lo) / (hi - lo) * w
        out += [line(px, y, px, y + 4, RULE), text(px, y + 15, f"{a}", 9, QUIET, "middle")]
    out += [text(left + w / 2, y + 29, "Å", 9, QUIET, "middle", italic=True), text(left + w + 20, y + 15, "farther", 9, QUIET, "middle")]
    return page(left + w + 130, y + 40, out)


def together(d: Data, low: float = 0.05, high: float = 0.95, by_residue: bool = False, least: float = 0.0) -> tuple:
    """Contacts against contacts: do the frames that make one make the other (phi)?"""
    if by_residue:
        keys: dict = {}
        for k, c in enumerate(d.contacts):
            keys.setdefault((c["chain"], c["number"], c["icode"]), []).append(k)
        cols = [d.made[:, ks].any(axis=1) for ks in keys.values()]
        labels = [d.label(ks[0], kind=False) for ks in keys.values()]
        kinds = [None] * len(cols)
        made = np.array(cols).T
    else:
        made, labels, kinds = d.made, [d.label(k) for k in range(len(d.contacts))], [c["kind"] for c in d.contacts]
    occ = made.mean(axis=0)
    var = [k for k in range(made.shape[1]) if low <= occ[k] <= high]
    p = phi(made[:, var])
    if least:
        strong = [i for i in range(len(var)) if (np.abs(p[i]) >= least).sum() > 1]
        var, p = [var[i] for i in strong], p[np.ix_(strong, strong)]
    order = leaf_order(p)
    n, cell = len(order), 17.0
    left = 30.0 + max(text_width(labels[var[i]], 10.0) for i in order) + 14
    top = 62.0
    what = "residues" if by_residue else "contacts"
    out = head(d, f"which {what} come together",
               (f"residues contacted in {100 * low:.0f} to {100 * high:.0f} % of the {d.of}; a square says whether the {d.of} that contact one contact the other"
                if by_residue else
                f"contacts made in {100 * low:.0f} to {100 * high:.0f} % of the {d.of}; a square says whether the {d.of} that make one make the other"))
    for a, i in enumerate(order):
        y = top + a * cell
        lab = labels[var[i]]
        if kinds[var[i]]:
            wl = text_width(lab, 10.0)
            out.append(f'<circle cx="{left - 8 - wl - 8:.1f}" cy="{y + cell / 2:.1f}" r="3.2" fill="{colour(kinds[var[i]])}"/>')
        out.append(text(left - 8, y + cell / 2 + 3.5, lab, 10, anchor="end"))
        out.append(text(left + (a + 1) * cell + 5, y + cell / 2 + 3.5, f"{100 * occ[var[i]]:.0f} %", 9, QUIET))
        for b in range(a + 1):
            j = order[b]
            x = left + b * cell
            if a == b:
                out.append(rect(x + 1, y + 1, cell - 2, cell - 2, "#ffffff", 1, 2, RULE))
                continue
            v = float(p[i, j])
            side = (cell - 2) * (0.35 + 0.65 * min(1.0, abs(v)))
            out.append(rect(x + 1, y + 1, cell - 2, cell - 2, GROUND, 1, 2))
            if abs(v) >= 0.1:
                out.append(rect(x + cell / 2 - side / 2, y + cell / 2 - side / 2, side, side, TOGETHER if v > 0 else INSTEAD,
                                min(1.0, 0.15 + 0.85 * abs(v)), 2))
    y = top + n * cell + 16
    x = left
    for v, words in ((1.0, "always together"), (0.5, ""), (-0.5, ""), (-1.0, "never together")):
        side = (cell - 2) * (0.35 + 0.65 * abs(v))
        out.append(rect(x + cell / 2 - side / 2, y + cell / 2 - side / 2, side, side, TOGETHER if v > 0 else INSTEAD,
                        0.15 + 0.85 * abs(v), 2))
        x += cell + 3
        if words:
            out.append(text(x + 2, y + cell / 2 + 3.5, words, 9.5, QUIET))
            x += text_width(words, 9.5) + 16
    width = max(left + (n + 1) * cell + 60, x + 20, 30 + text_width(f"{d.name}: which {what} come together", 12.5, bold=True) + 30, 560)
    return page(width, y + cell + 16, out)


# ------------------------------------------------------------------------------- the library's diagram of a frame
_TOP: dict = {}


def frame_diagram(d: Data, frame: int, which: "np.ndarray | None" = None, of: str = "", **options):
    """The library's diagram of one frame, each contact with the share of ``which`` frames that make it."""
    if d.topology not in _TOP:
        _TOP[d.topology] = read_structure(d.topology)
    top = _TOP[d.topology]
    st = with_coords(top, d.frame_xyz(frame))
    classes = classes_of(top, d.ligand, d.smiles, d.partners)
    occ = d.made[which].mean(axis=0) if which is not None else d.occ
    by_key = {c["key"]: k for k, c in enumerate(d.contacts)}
    rows = []
    for r in rows_of(st, d.ligand, d.smiles, d.partners):
        k = by_key.get(repr(key_of(r, classes)))
        if k is not None and occ[k] >= SHOWN:
            rows.append(dict(r, occupancy=round(float(occ[k]), 3)))
    dia = diagram_of(st, d.ligand, d.smiles, d.partners, rows, ensemble=of or f"{d.n:,} {d.of}")
    return dia.render(**options), dia


def inner(svg: str) -> tuple:
    """A library figure as something to place: its content, width and height."""
    import re
    w, h = (float(v) for v in re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', svg).groups())
    return svg[svg.index(">", svg.index("<svg")) + 1:svg.rindex("</svg>")], w, h


def place(svg: str, x: float, y: float, scale: float = 1.0) -> tuple:
    body, w, h = inner(svg)
    return (f'<g transform="translate({x:.1f} {y:.1f}) scale({scale:.3f})" font-family="{FONT}">{body}</g>', w * scale, h * scale)


def states(d: Data, st: States) -> tuple:
    """The ribbon of the states over time, and the library's diagram of a typical frame of each."""
    out = head(d, "its states", "frames sorted by the contacts that are made and broken together; each state drawn on its most typical frame")
    left, w = 110.0, 600.0
    y = 58.0
    kept = [i for i, n in enumerate(st.names) if n != "other"]
    if d.ordered:
        out += ribbon(d, st, left, y, w)
        y += 15 * len(st.names) + 2
        out += time_axis(d, left, y, w)
        y += 30
        change = changes_at(st.of_frame, d.run)
        moves: dict = {}
        for f in change:
            moves[(st.of_frame[f], st.of_frame[f + 1])] = moves.get((st.of_frame[f], st.of_frame[f + 1]), 0) + 1
        said = ", ".join(f"{st.names[a]} to {st.names[b]} {c} time{'s' if c != 1 else ''}" for (a, b), c in sorted(moves.items()))
        out.append(text(18, y, f"Changes: {said or 'none'}.", 9.5, QUIET))
        y += 14
    x, tall = 18.0, 0.0
    for i in kept:
        which = st.of_frame == i
        frame = d.typical(which)
        res, _ = frame_diagram(d, frame, which, of=f"{int(which.sum()):,} {d.of} of {st.names[i]}", caption=False, burial=False,
                               legend=False, on_unreadable="render")
        body, bw, bh = place(res.svg, x, y + 34, 0.8)
        shade = STATE_SHADES[i % len(STATE_SHADES)]
        visits = len(episodes(which, d.run)) if d.ordered else 0
        longest = span(episodes(which, d.run).max() * d.step_ns) if d.ordered else ""
        out += [rect(x, y + 4, bw, 3, shade), text(x, y + 20, f"{st.names[i]}: {100 * st.share[i]:.0f} % of the {d.of}", 11, bold=True),
                text(x, y + 33, st.words[i] + (f"; {visits} visit{'s' if visits != 1 else ''}, the longest {longest}" if d.ordered else ""), 9.5, QUIET),
                body]
        when = f"the frame at {d.times[frame] / 1e6:.3f} µs" if d.ordered else f"sample {frame + 1}"
        out.append(text(x, y + 34 + bh + 8, f"drawn on {when}; line weight is the share of the state's {d.of}", 9, QUIET))
        x += bw + 16
        tall = max(tall, bh)
    return page(max(x, left + w + 60), y + 34 + tall + 24, out)


def fitted_ligand(d: Data) -> np.ndarray:
    """The ligand's heavy atoms in every frame, after every frame's pocket is put on that of the typical frame.

    The pocket: the heavy atoms of the residues with a contact in a tenth of the frames or more. Read frame by frame.
    """
    top = read_structure(d.topology)
    wanted = {(d.contacts[k]["chain"], d.contacts[k]["number"], d.contacts[k]["icode"]) for k in d.rows()}
    pocket = [a.index for a in top.atoms if (a.chain, a.resnum, a.icode) in wanted and a.element not in ("H", "D")]
    lig = [a.index for _, a in ligand_atoms(top, d.ligand, d.partners) if a.element not in ("H", "D")]
    ref = d.frame_xyz(d.typical())[pocket].astype(float)
    rc = ref.mean(axis=0)
    out = np.empty((d.n, len(lig), 3))
    for f, x in enumerate(d.frames_xyz()):
        mob = x[pocket].astype(float)
        mc = mob.mean(axis=0)
        u, _, vt = np.linalg.svd((mob - mc).T @ (ref - rc))
        sign = np.sign(np.linalg.det(vt.T @ u.T)) or 1.0
        rot = vt.T @ np.diag([1.0, 1.0, sign]) @ u.T
        out[f] = (x[lig].astype(float) - mc) @ rot.T + rc
    return out


def mobility(d: Data) -> tuple:
    """The library's diagram with a halo on every ligand atom: as wide as the atom moves in its pocket, to scale."""
    frame = d.typical()
    res, dia = frame_diagram(d, frame, caption=False, burial=False, on_unreadable="render")
    xyz = fitted_ligand(d)
    rmsf = np.sqrt(((xyz - xyz.mean(axis=0)) ** 2).sum(axis=2).mean(axis=0))
    true = res.graph.bond_length / 1.5                       # a bond of the drawing is about 1.5 angstrom
    per_angstrom = min(true, 1.7 * res.graph.bond_length / float(rmsf.max()))
    to_scale = per_angstrom == true
    mark = 1.0 if to_scale else float(max(1, round(rmsf.max() / 2)))
    body, w, h = inner(res.svg)
    cut = body.index("</rect>") + 7 if "</rect>" in body[:400] else body.index("/>", body.index("<rect")) + 2
    halos = []
    for name, r in zip(d.ligand_names, rmsf):
        if name in res.atoms:
            x, y = res.atoms[name]
            halos.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r * per_angstrom:.1f}" fill="#3b82f6" fill-opacity="0.16"/>')
    top = 50.0
    out = head(d, "how much each atom of the ligand moves",
               f"the wider a halo, the more the atom moves: its spread (RMSF) over the {d.of} after their pockets are superposed"
               + (", at the scale of the drawing" if to_scale else "; smaller than the drawing's scale"))
    out.append(f'<g transform="translate(18 {top})">{body[:cut]}{"".join(halos)}{body[cut:]}</g>')
    y = top + h + 6
    r = mark * per_angstrom
    out += [f'<circle cx="{30 + r:.1f}" cy="{y + r:.1f}" r="{r:.1f}" fill="#3b82f6" fill-opacity="0.16"/>',
            line(30 + r, y + r, 30 + 2 * r, y + r, INK, 0.9),
            text(38 + 2 * r, y + r + 3.5,
                 f"{mark:g} Å.  The atoms move between {rmsf.min():.1f} Å ({d.ligand_names[int(rmsf.argmin())]}) and {rmsf.max():.1f} Å "
                 f"({d.ligand_names[int(rmsf.argmax())]}).", 9.5, QUIET)]
    return page(max(w + 36, 640), y + 2 * r + 14, out)
