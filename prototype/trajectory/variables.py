"""Variables of a trajectory: one number for every frame, and what can be drawn from two of them. A SKETCH.

The states of ``views.find_states`` are made of contacts alone, and on two of three complexes they followed the
settings of the rule (``check_many.py``). Here a frame is described by numbers instead: how far the ligand is
from where it mostly is, how far from that pose, how much of it is buried, how much of that pose's contacts it
makes. A view takes any such column, from wherever it comes; the ones made here are those bindview can measure
itself, about the ligand and its site.

    measure(d, out)             one more reading of the trajectory: the ligand and its pocket in the frame of the
                                protein, and the ligand's buried fraction, kept in a file
    load(d, stem)               the variables, and the pose they are measured from
    against_time(d, vs, st)     each variable against time, and how its values are spread
    wells(d, vx, vy)            the wells of the surface over two variables, as states of the frames
    surface(d, found)           that surface, a diagram for each well
    poses(d, pose)              the poses the ligand takes, as states of the frames: no variable is chosen

Nothing here is used by bindview.
"""
from __future__ import annotations

import itertools
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent.parent / "src"), str(HERE)]
from more import DEPTH, PATIENCE, frames_in, lasting_changes, settled  # noqa: E402
from prep import classes_of, ligand_atoms  # noqa: E402
from views import (INK, QUIET, RULE, STATE_SHADES, Data, States, esc, frame_diagram, head, line, page,  # noqa: E402
                   place, rect, ribbon, run_starts, text, time_axis)

from bindview import read_structure  # noqa: E402
from bindview.exposure import WATER_NAMES, ligand_burial  # noqa: E402
from bindview.textmetrics import text_width  # noqa: E402

WITHIN = 2.0                        # angstrom: frames this near a pose are frames of that pose
THIN = "#e9ebee"                    # a cell of a surface that too few frames or one trajectory alone fill


# ------------------------------------------------------------------------------------- one more reading
def measure(d: Data, out: str, points: int = 96) -> None:
    """Every frame put on the first by its protein (the Cα atoms, or the P atoms of a nucleic acid, of what is
    not the ligand), then kept: the ligand's heavy atoms, the heavy atoms of the pocket (the residues with a
    contact in a tenth of the frames or more), and the ligand's buried fraction as bindview measures it."""
    top = read_structure(d.topology)
    named = ligand_atoms(top, d.ligand, d.partners)
    own = {a.index for _, a in named}
    heavy = [(name, a) for name, a in named if a.element not in ("H", "D")]
    assert [name for name, _ in heavy] == list(d.ligand_names), "the ligand's atoms are not those of the tables"
    lig = np.array([a.index for _, a in heavy])
    lig_el = [a.element for _, a in heavy]
    trace = np.array([a.index for a in top.atoms if a.index not in own and (a.name, a.element) in (("CA", "C"), ("P", "P"))])
    wanted = {(d.contacts[k]["chain"], d.contacts[k]["number"], d.contacts[k]["icode"]) for k in d.rows()}
    pocket = [a for a in top.atoms if (a.chain, a.resnum, a.icode) in wanted and a.index not in own and a.element not in ("H", "D")]
    around = [a for a in top.atoms if a.index not in own and a.element not in ("H", "D") and a.resname.upper() not in WATER_NAMES]
    env, env_el = np.array([a.index for a in around]), [a.element for a in around]
    where = np.array([a.index for a in pocket])
    ligand = np.empty((d.n, len(lig), 3), dtype=np.float32)
    site = np.empty((d.n, len(where), 3), dtype=np.float32)
    buried = np.empty(d.n, dtype=np.float32)
    ref = rc = None
    for f, x in enumerate(d.frames_xyz()):
        x = np.asarray(x, dtype=float)
        mob = x[trace]
        if ref is None:
            ref, rc = mob.copy(), mob.mean(axis=0)
        mc = mob.mean(axis=0)
        u, _, vt = np.linalg.svd((mob - mc).T @ (ref - rc))
        sign = np.sign(np.linalg.det(vt.T @ u.T)) or 1.0
        rot = vt.T @ np.diag([1.0, 1.0, sign]) @ u.T
        ligand[f] = (x[lig] - mc) @ rot.T + rc
        site[f] = (x[where] - mc) @ rot.T + rc
        buried[f] = ligand_burial(x[lig], lig_el, x[env], env_el, n_points=points).buried_fraction
    np.savez_compressed(out, ligand=ligand, pocket=site, buried=buried,
                        pocket_names=np.array([f"{a.chain}/{a.resnum}{a.icode}/{a.name}" for a in pocket]))


# --------------------------------------------------------------------------------------------- the variables
@dataclass
class Variable:
    key: str
    name: str                       # as an axis has it
    unit: str
    values: np.ndarray              # one for every frame
    step: float                     # the width of a cell of a surface
    phrase: str                     # a value in words: "{} Å from where it mostly is"
    cap: "float | None" = None      # a larger value is drawn at this one
    how: str = ""                   # how it is measured, for a note
    scale: float = 1.0              # written values are the values times this (a share as per cent)
    counted: bool = False           # its values are whole steps: a cell of a surface is then around a value

    @property
    def drawn(self) -> np.ndarray:
        return self.values if self.cap is None else np.minimum(self.values, self.cap)

    def say(self, v: float) -> str:
        if self.cap is not None and v >= self.cap:
            return self.phrase.format(f"{self.cap:g}").replace(f" {self.unit}", f" {self.unit} or more", 1)
        return self.phrase.format(f"{v * self.scale:.0f}" if self.scale != 1.0 or self.step >= 1 else f"{v:.1f}")


@dataclass
class Pose:
    frame: int                      # the frame whose pose is taken most often
    share: float                    # of the frames within WITHIN of it
    atoms: list                     # the ligand's atoms the RMSD is of (indices into the ligand's heavy atoms)
    of: str                         # "its heavy atoms" or "its backbone"
    contacts: list                  # the contacts half or more of those frames make
    symmetries: int
    xyz: np.ndarray                 # those atoms in every frame, in the frame of the protein
    orders: np.ndarray              # the orders of those atoms that leave the molecule as it is


def symmetries(names: list, classes: "dict | None", xyz: np.ndarray, most: int = 5000) -> np.ndarray:
    """The orders of the atoms that leave the molecule as it is: atoms of one symmetry class changed among each
    other so that every bond stays a bond (a bond: two heavy atoms within 1.9 Å)."""
    n = len(names)
    same = np.arange(n)[None, :]
    if classes is None:
        return same
    groups: dict = {}
    for i, name in enumerate(names):
        groups.setdefault(classes.get(name, name), []).append(i)
    several = [g for g in groups.values() if len(g) > 1]
    if not several or math.prod(math.factorial(len(g)) for g in several) > most:
        return same
    bonded = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=2) < 1.9
    out = []
    for choice in itertools.product(*(itertools.permutations(g) for g in several)):
        order = np.arange(n)
        for g, p in zip(several, choice):
            order[list(g)] = p
        if (bonded[np.ix_(order, order)] == bonded).all():
            out.append(order)
    return np.array(out) if out else same


def rmsd_to(xyz: np.ndarray, ref: np.ndarray, orders: np.ndarray) -> np.ndarray:
    """Of every frame, the least RMSD to ``ref`` over the orders of its atoms; no fit."""
    best = np.full(len(xyz), np.inf)
    for order in orders:
        best = np.minimum(best, np.sqrt(((xyz - ref[order][None]) ** 2).sum(axis=2).mean(axis=1)))
    return best


def most_taken(xyz: np.ndarray, orders: np.ndarray, sample: int = 3000) -> int:
    """The frame with the most others within WITHIN of it, among ``sample`` frames evenly through the trajectory."""
    pick = np.unique(np.linspace(0, len(xyz) - 1, min(len(xyz), sample)).astype(int))
    x = xyz[pick].astype(float)
    near = np.zeros(len(pick), dtype=int)
    for i in range(len(pick)):
        near[i] = int((rmsd_to(x, x[i], orders) < WITHIN).sum())
    return int(pick[int(np.argmax(near))])


def fitted_rmsd(xyz: np.ndarray, ref: np.ndarray, chunk: int = 20000) -> np.ndarray:
    """Of every frame, the RMSD of these atoms to ``ref`` after they are put on it."""
    rc = ref - ref.mean(axis=0)
    out = np.empty(len(xyz))
    for a in range(0, len(xyz), chunk):
        p = xyz[a:a + chunk].astype(float)
        p = p - p.mean(axis=1, keepdims=True)
        u, s, vt = np.linalg.svd(np.einsum("nai,aj->nij", p, rc))
        s[:, 2] *= np.sign(np.linalg.det(u @ vt))
        e = (p ** 2).sum(axis=(1, 2)) + (rc ** 2).sum() - 2.0 * s.sum(axis=1)
        out[a:a + chunk] = np.sqrt(np.maximum(e, 0.0) / len(ref))
    return out


def dihedral(a: np.ndarray, b: np.ndarray, c: np.ndarray, e: np.ndarray) -> np.ndarray:
    b1, b2, b3 = b - a, c - b, e - c
    n1, n2 = np.cross(b1, b2), np.cross(b2, b3)
    m = np.cross(n1, b2 / np.linalg.norm(b2, axis=-1, keepdims=True))
    return np.degrees(np.arctan2((m * n2).sum(axis=-1), (n1 * n2).sum(axis=-1)))


def helical(names: list, xyz: np.ndarray) -> "np.ndarray | None":
    """The share of a chain's residues whose backbone is that of a helix (phi -160 to -20, psi -120 to 50), of
    the residues with a neighbour on either side."""
    at = {name: j for j, name in enumerate(names)}
    order = list(dict.fromkeys(name.split("/")[0] for name in names))
    hits, counted = np.zeros(len(xyz)), 0
    for before, here, after in zip(order[:-2], order[1:-1], order[2:]):
        need = [f"{before}/C", f"{here}/N", f"{here}/CA", f"{here}/C", f"{after}/N"]
        if any(n not in at for n in need):
            continue
        c0, n1, ca, c1, n2 = (xyz[:, at[n]].astype(float) for n in need)
        phi, psi = dihedral(c0, n1, ca, c1), dihedral(n1, ca, c1, n2)
        hits += (phi >= -160) & (phi <= -20) & (psi >= -120) & (psi <= 50)
        counted += 1
    return hits / counted if counted else None


def load(d: Data, stem: str) -> tuple:
    """The variables of a trajectory whose frames ``measure`` has read, and the pose they are measured from."""
    z = np.load(f"{stem}.npz")
    lig = z["ligand"]
    top = read_structure(d.topology)
    names = list(d.ligand_names)
    chain = bool(d.partners)
    if chain:                                                 # a chain: its backbone, which has no symmetry
        atoms = [j for j, name in enumerate(names) if name.split("/")[-1] in ("N", "CA", "C", "O")]
        orders = np.arange(len(atoms))[None, :]
    else:
        atoms = list(range(len(names)))
        orders = symmetries(names, classes_of(top, d.ligand, d.smiles, d.partners), lig[0].astype(float))
    body = lig[:, atoms]
    ref = most_taken(body, orders)
    rmsd = rmsd_to(body.astype(float), body[ref].astype(float), orders)
    near = rmsd < WITHIN
    usual = [k for k in range(len(d.contacts)) if d.made[near, k].mean() >= 0.5] or [int(k) for k in np.flatnonzero(d.made[ref])]
    centre = lig.astype(float).mean(axis=1)
    away = np.linalg.norm(centre - centre[ref], axis=1)
    strong = [k for k, c in enumerate(d.contacts) if c["kind"] in ("hbond", "saltbridge")]
    pose = Pose(ref, float(near.mean()), atoms, "its backbone" if chain else "its heavy atoms", usual, len(orders), body, orders)
    out = [
        Variable("away", "distance of the ligand from where it mostly is", "Å", away, 0.5, "{} Å from where it mostly is", 20.0,
                 "between the middle of the ligand's heavy atoms and that of the pose taken most often"),
        Variable("rmsd", "distance from the pose taken most often (RMSD)", "Å", rmsd, 0.25, "{} Å from the pose taken most often", 12.0,
                 f"of {pose.of}, the frames put on each other by the protein alone"
                 + (f", the least over the {len(orders)} orders of its atoms that leave it as it is" if len(orders) > 1 else "")),
        Variable("buried", "buried share of the ligand's surface", "%", z["buried"].astype(float), 0.04, "{} % buried", None,
                 "bindview's buried fraction: the share of the ligand's surface that the rest of the model covers", 100.0),
        Variable("q", "share of that pose's contacts", "%", d.made[:, usual].mean(axis=1), max(0.05, 1.0 / len(usual)),
                 "{} % of that pose's contacts", None,
                 f"of the {len(usual)} contacts that half or more of the frames within {WITHIN:g} Å of that pose make", 100.0, True),
        Variable("contacts", "contacts made", "", d.made.sum(axis=1).astype(float), 1.0, "{} contacts", None, "of all kinds", 1.0, True),
        Variable("hbonds", "H-bonds and salt bridges made", "", d.made[:, strong].sum(axis=1).astype(float), 1.0, "{} H-bonds", None, "", 1.0, True),
        Variable("pocket", "the pocket against its own shape in that pose (RMSD)", "Å", fitted_rmsd(z["pocket"], z["pocket"][ref].astype(float)),
                 0.1, "the pocket {} Å from its shape in that pose", None,
                 f"of the {z['pocket'].shape[1]} heavy atoms of the residues drawn, put on each other first; no account of a side chain's two like ends"),
    ]
    if chain:
        x = lig.astype(float)
        out.append(Variable("rg", "radius of gyration of the peptide", "Å",
                            np.sqrt(((x - x.mean(axis=1, keepdims=True)) ** 2).sum(axis=2).mean(axis=1)), 0.1,
                            "a radius of gyration of {} Å", None, "of its heavy atoms"))
        share = helical(names, lig)
        if share is not None:
            counted = len({n.split("/")[0] for n in names}) - 2
            out.append(Variable("helix", "share of the peptide's residues in a helix", "%", share, 1.0 / counted, "{} % helical", None,
                                "by the two angles of the backbone (phi -160 to -20, psi -120 to 50)", 100.0, True))
    return out, pose


# ------------------------------------------------------------------------------------- against time
def against_time(d: Data, variables: list, st: "States | None" = None, bins: int = 280) -> tuple:
    """A row for each variable: its middle value in every stretch of time as a line, the stretch's 10th to 90th
    percentile as a band; at the right how its values are spread over all frames."""
    left, w, tall, gap, side = 300.0, 560.0, 30.0, 12.0, 74.0
    out = head(d, "its variables against time",
               f"a stretch is {d.n / bins * d.step_ns:.0f} ns: the line its median, the band its 10th to 90th percentile; "
               + (f"{d.n_runs} trajectories, one after the other; " if d.n_runs > 1 else "") + "at the right, the share of all frames at each value")
    y = 58.0
    if st is not None and len(st.names) > 1:
        out += ribbon(d, st, left, y, w, bins)
        y += 15 * len(st.names) + 10
    which = np.minimum((np.arange(d.n) * bins) // d.n, bins - 1)
    order = np.argsort(which, kind="stable")
    edges = np.searchsorted(which[order], np.arange(bins + 1))
    top = y
    for v in variables:
        x = v.drawn
        hi = float(x.max())
        lo = 0.0 if float(x.min()) < 0.5 * hi else float(x.min())    # from zero, unless the values are far from it
        if hi <= lo:
            hi = lo + 1.0

        def py(value: float) -> float:
            return y + tall - (value - lo) / (hi - lo) * tall

        out += [text(left - 44, y + tall / 2 + 3.5, v.name + (f", {v.unit}" if v.unit else ""), 10, anchor="end"),
                rect(left, y, w, tall, "#fbfbfc"), line(left, y + tall, left + w, y + tall, RULE, 0.6)]
        out += [text(left - 6, y + 8, f"{hi * v.scale:.3g}" + (" +" if v.cap is not None and hi >= v.cap else ""), 8.5, QUIET, "end"),
                text(left - 6, y + tall, f"{lo * v.scale:.3g}", 8.5, QUIET, "end")]
        q = np.array([np.percentile(x[order[a:b]], [10, 50, 90]) if b > a else [np.nan] * 3 for a, b in zip(edges[:-1], edges[1:])])
        xs = left + (np.arange(bins) + 0.5) * w / bins
        band = [f"{px:.1f},{py(val):.1f}" for px, val in zip(xs, q[:, 2])] + [f"{px:.1f},{py(val):.1f}" for px, val in zip(xs[::-1], q[::-1, 0])]
        out.append(f'<polygon points="{" ".join(band)}" fill="#3b82f6" fill-opacity="0.20"/>')
        out.append(f'<polyline points="{" ".join(f"{px:.1f},{py(val):.1f}" for px, val in zip(xs, q[:, 1]))}" fill="none" '
                   f'stroke="#1d4ed8" stroke-width="0.9"/>')
        # how the values are spread: bars to the right, a value's height that of the row
        cells = edges_of(v) if v.counted else np.linspace(lo, hi, 31)
        counts = np.histogram(x, cells)[0] / len(x)
        hx = left + w + 26
        out.append(line(hx, y, hx, y + tall, RULE, 0.6))
        for c, share in enumerate(counts):
            a, b = max(py(float(cells[c + 1])), y), min(py(float(cells[c])), y + tall)
            if share > 0 and b > a:
                out.append(rect(hx, a, share / counts.max() * side, b - a + 0.2, "#64748b", 0.85))
        out.append(text(hx + side + 6, y + tall / 2 + 3, f"most: {100 * counts.max():.0f} %", 8.5, QUIET))
        y += tall + gap
    if d.n_runs > 1:
        out += [line(left + a / d.n * w, top, left + a / d.n * w, y - gap, "#ffffff", 1.2) for a in run_starts(d)[1:]]
    out += time_axis(d, left, y - gap + 4, w)
    y += 30
    for v in variables:
        if v.how:
            out.append(text(18, y, f"{v.name[0].upper() + v.name[1:]}: {v.how}." + (f" Drawn up to {v.cap:g} {v.unit}." if v.cap is not None else ""), 9, QUIET))
            y += 12
    return page(left + w + 26 + side + 80, y + 6, out)


# ------------------------------------------------------------------------------- the wells of two variables
@dataclass
class Wells:
    vx: Variable
    vy: Variable
    ex: np.ndarray
    ey: np.ndarray
    counts: np.ndarray              # frames in each cell
    cell: np.ndarray                # the well of each cell: its place by share, -1 for none
    tops: list                      # the fullest cell of each well
    runs_in: np.ndarray             # in how many trajectories each cell is seen
    states: States


def edges_of(v: Variable, coarser: float = 1.0) -> np.ndarray:
    """The edges of a variable's cells; ``coarser``: cells so many times as wide (never narrower than a counted
    variable's own step)."""
    x = v.drawn
    step = v.step * (max(coarser, 1.0) if v.counted else coarser)
    shift = v.step / 2 if v.counted else 0.0
    lo = math.floor((float(x.min()) + shift) / step + 1e-9) * step - shift
    n = int(math.floor((float(x.max()) - lo) / step + 1e-9)) + 1
    return lo + step * np.arange(n + 1)


def find_wells(counts: np.ndarray, rise: float = 1.0, least: float = 0.02) -> tuple:
    """The wells of a table of counts. Cells are taken from the fullest down (the counts smoothed over a cell and
    its neighbours). A cell beside no cell taken before begins a well; any other joins the neighbouring well with
    the fullest top. Where two wells meet, the one with the lower top is a well of its own only if that top is
    ``rise`` kT or more above the cell where they meet (a count e^rise times as large); otherwise it is part
    of the other. A well with under ``least`` of the frames has no number. Returns the well of every cell (in the
    order of the wells' shares, -1 for none) and each well's fullest cell (of the counts as they are)."""
    pad = np.pad(counts.astype(float), 1)
    smooth = sum(pad[1 + i:pad.shape[0] - 1 + i, 1 + j:pad.shape[1] - 1 + j] for i in (-1, 0, 1) for j in (-1, 0, 1)) / 9.0
    nx, ny = counts.shape
    label = np.full(counts.shape, -1)
    parent: list = []
    peak: list = []
    top: list = []

    def find(b: int) -> int:
        while parent[b] != b:
            parent[b] = parent[parent[b]]
            b = parent[b]
        return b

    filled = np.argwhere(counts > 0)
    for i, j in filled[np.argsort(-smooth[counts > 0], kind="stable")]:
        beside = {find(int(label[a, b])) for a in range(max(0, i - 1), min(nx, i + 2)) for b in range(max(0, j - 1), min(ny, j + 2))
                  if label[a, b] >= 0}
        if not beside:
            label[i, j] = len(parent)
            parent.append(len(parent))
            peak.append(float(smooth[i, j]))
            top.append((int(i), int(j)))
            continue
        best = max(beside, key=lambda b: peak[b])
        label[i, j] = best
        for b in beside - {best}:
            if math.log(peak[b] / float(smooth[i, j])) < rise:
                parent[b] = best
    cell = np.full(counts.shape, -1)
    weight: dict = {}
    for i, j in filled:
        b = find(int(label[i, j]))
        cell[i, j] = b
        weight[b] = weight.get(b, 0.0) + float(counts[i, j])
    kept = [b for b in sorted(weight, key=lambda b: -weight[b]) if weight[b] / counts.sum() >= least]
    place_ = {b: n for n, b in enumerate(kept)}
    out = np.vectorize(lambda b: place_.get(int(b), -1))(cell) if len(filled) else cell
    fullest = [np.unravel_index(int(np.argmax(np.where(out == n, counts, -1.0))), counts.shape) for n in range(len(kept))]
    return out, [(int(i), int(j)) for i, j in fullest]


def wells(d: Data, vx: Variable, vy: Variable, rise: float = 1.0, least: float = 0.02, coarser: float = 1.0) -> Wells:
    """The wells of the surface over two variables, and with them a state for every frame: the well of its cell."""
    ex, ey = edges_of(vx, coarser), edges_of(vy, coarser)
    x, y = vx.drawn, vy.drawn
    counts = np.histogram2d(x, y, [ex, ey])[0]
    cell, tops = find_wells(counts, rise, least)
    cx = np.clip(np.searchsorted(ex, x, side="right") - 1, 0, len(ex) - 2)
    cy = np.clip(np.searchsorted(ey, y, side="right") - 1, 0, len(ey) - 2)
    runs_in = np.zeros(counts.shape, dtype=int)
    for r in np.unique(d.runs):
        mine = d.runs == r
        seen = np.zeros(counts.shape, dtype=bool)
        seen[cx[mine], cy[mine]] = True
        runs_in += seen
    of = cell[cx, cy]
    n = len(tops)
    of_frame = np.where(of >= 0, of, n)
    names = [f"state {i + 1}" for i in range(n)] + (["other"] if (of_frame == n).any() else [])
    share = [float((of_frame == i).mean()) for i in range(len(names))]
    words = [f"{vx.say((ex[i] + ex[i + 1]) / 2)}, {vy.say((ey[j] + ey[j + 1]) / 2)}" for i, j in tops]
    st = States([], of_frame, names, share, words + (["frames outside every well"] if len(names) > n else []))
    return Wells(vx, vy, ex, ey, counts, cell, tops, runs_in, st)


def ticks(lo: float, hi: float, scale: float) -> list:
    span_ = (hi - lo) * scale
    step = next(s for s in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 25, 50) if span_ / s <= 8)
    first = math.ceil(lo * scale / step - 1e-9) * step
    return [first + k * step for k in range(int((hi * scale - first) / step + 1e-9) + 1)]


def surface(d: Data, found: Wells, most: int = 4, few: int = 10) -> tuple:
    """-ln of the share of the frames in each cell over two variables; a diagram for each of the largest wells.
    A cell that fewer than ``few`` frames fill, or (of five trajectories or more) one trajectory alone, is drawn
    grey: what it holds is no depth yet."""
    vx, vy, ex, ey, counts, st = found.vx, found.vy, found.ex, found.ey, found.counts, found.states
    free = np.where(counts > 0, -np.log(np.maximum(counts, 1e-12) / counts.max()), np.nan)
    thin = (counts > 0) & ((counts < few) | ((found.runs_in < 2) & (d.n_runs >= 5)))
    sx, sy = min(22.0, max(6.0, 440.0 / (len(ex) - 1))), min(22.0, max(6.0, 300.0 / (len(ey) - 1)))
    left, y0 = 78.0, 70.0
    w, h = sx * (len(ex) - 1), sy * (len(ey) - 1)
    out = head(d, "a surface over two of its variables",
               f"−ln of the share of the frames in each cell; across, the {vx.name}; up, the {vy.name}")
    out.append(rect(left, y0, w, h, "#fbfbfc", stroke=RULE))
    for i in range(len(ex) - 1):
        for j in range(len(ey) - 1):
            if counts[i, j] > 0:
                fill = THIN if thin[i, j] else DEPTH[min(int(free[i, j]), len(DEPTH) - 1)]
                out.append(rect(left + i * sx, y0 + h - (j + 1) * sy, sx + 0.3, sy + 0.3, fill))
    out.append(line(left, y0 + h, left + w, y0 + h, RULE))
    for t in ticks(float(ex[0]), float(ex[-1]), vx.scale):
        px = left + (t / vx.scale - ex[0]) / (ex[-1] - ex[0]) * w
        capped = vx.cap is not None and t / vx.scale >= vx.cap - 1e-9
        out += [line(px, y0 + h, px, y0 + h + 4, RULE), text(px, y0 + h + 15, f"{t:g}" + ("+" if capped else ""), 9, QUIET, "middle")]
    out.append(text(left + w / 2, y0 + h + 30, vx.name + (f", {vx.unit}" if vx.unit else ""), 9.5, QUIET, "middle"))
    for t in ticks(float(ey[0]), float(ey[-1]), vy.scale):
        yy = y0 + h - (t / vy.scale - ey[0]) / (ey[-1] - ey[0]) * h
        capped = vy.cap is not None and t / vy.scale >= vy.cap - 1e-9
        out += [line(left - 4, yy, left, yy, RULE), text(left - 8, yy + 3, f"{t:g}" + ("+" if capped else ""), 9, QUIET, "end")]
    lab = vy.name + (f", {vy.unit}" if vy.unit else "")
    out.append(f'<text x="{left - 40:.1f}" y="{y0 + h / 2:.1f}" font-size="9.5" fill="{QUIET}" text-anchor="middle" '
               f'transform="rotate(-90 {left - 40:.1f} {y0 + h / 2:.1f})">{esc(lab)}</text>')
    kx, ky0 = left + w + 26, y0 + 12
    out.append(text(kx, ky0 - 6, "kT above the lowest", 9, QUIET))
    deepest = min(int(np.nanmax(np.where(thin, np.nan, free))) if (~thin & (counts > 0)).any() else 0, len(DEPTH) - 1)
    for band in range(deepest + 1):
        out += [rect(kx, ky0 + band * 13, 16, 11, DEPTH[band], stroke="#d5dae0"),
                text(kx + 22, ky0 + band * 13 + 9, f"{band} to {band + 1}" if band < len(DEPTH) - 1 else f"{band} or more", 9, QUIET)]
    yk = ky0 + (deepest + 1) * 13
    out += [rect(kx, yk + 2, 16, 11, THIN, stroke="#d5dae0"),
            text(kx + 22, yk + 11, f"under {few} frames" + (", or one trajectory alone" if d.n_runs >= 5 else ""), 9, QUIET),
            text(kx, yk + 30, "white: no frame", 9, QUIET)]
    letters = "ABCDEFGH"
    at, yd, tall = 18.0, y0 + h + 48, 0.0
    moves = lasting_changes(st.of_frame, frames_in(d, PATIENCE), d.run)
    calm = settled(st.of_frame, frames_in(d, PATIENCE), d.run)
    for b, (i, j) in enumerate(found.tops[:min(most, len(letters))]):
        mx, my = left + (i + 0.5) * sx, y0 + h - (j + 0.5) * sy
        out += [f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="7.5" fill="#ffffff" stroke="{STATE_SHADES[b % len(STATE_SHADES)]}" stroke-width="1.6"/>',
                text(mx, my + 3.4, letters[b], 9.5, INK, "middle", bold=True)]
        which = st.of_frame == b
        frame = d.typical(which)
        res, _ = frame_diagram(d, frame, which, of=f"{int(which.sum()):,} frames", caption=False, burial=False, legend=False,
                               on_unreadable="render")
        came, left_ = sum(1 for m in moves if m[3] == b), sum(1 for m in moves if m[2] == b)
        inside = len(np.unique(d.runs[calm == b]))             # the trajectories that stay in it for a while
        above = -math.log(which.mean() / (st.of_frame == 0).mean()) if b else 0.0
        one_way = d.ordered and (came == 0 or left_ == 0)       # reached and never left, or left and never reached again
        said = [f"{letters[b]}: {100 * which.mean():.0f} % of the frames" + (f", {abs(above):.1f} kT {'above' if above >= 0 else 'below'} A" if b else ""),
                st.words[b], f"reached {came} time{'s' if came != 1 else ''} and left {left_}, in {inside} of {d.n_runs} "
                             f"trajector{'ies' if d.n_runs != 1 else 'y'}" + (": its depth is no free energy" if one_way else "")]
        body, bw, bh = place(res.svg, at, yd + 44, 0.6)
        out += [rect(at, yd, max(bw, 250), 3, STATE_SHADES[b % len(STATE_SHADES)]), text(at, yd + 16, said[0], 9.5, bold=True),
                text(at, yd + 28, said[1], 9, QUIET), text(at, yd + 40, said[2], 9, "#9b4a4a" if one_way else QUIET), body]
        at += max(bw, 250, text_width(said[1], 9) + 10, text_width(said[2], 9) + 10) + 20
        tall = max(tall, bh + 26)
    yy = yd + 18 + tall + 16
    notes = ("A well: cells from the fullest down, each joining the neighbouring well with the fullest top; a top less than 1 kT above "
             "the cell where it meets a fuller well is part of that well.",
             f"Reached and left: changes after which the new state lasts {PATIENCE} ns or more; the trajectories counted are those that stay so long.",
             "A depth is a free energy only where the trajectories go there and back often, and start as an equilibrium would have them.")
    for s in notes:
        out.append(text(18, yy, s, 9.5, QUIET))
        yy += 13
    return page(max(left + w + 230, at, max(text_width(s, 9.5) for s in notes) + 40), yy + 4, out)


# ----------------------------------------------------------------------------------------- states by pose
def poses(d: Data, pose: Pose, within: float = WITHIN, least: float = 0.02, sample: int = 3000, most: int = 12,
          free: bool = False) -> States:
    """The poses the ligand takes, as states (the clustering of Daura et al. 1999, GROMACS' "gromos"): the pose with
    the most frames within ``within`` angstrom of it is a state, with those frames; of the frames left, again;
    until a pose has under ``least`` of the frames. Looked for among ``sample`` frames evenly through the
    trajectory; then every frame is of the first of these poses it is within ``within`` of, or of none.
    ``free``: of the frames of no pose, those in which the ligand makes no contact at all are a state of their
    own, "free": for a ligand that leaves."""
    n = len(pose.xyz)
    pick = np.unique(np.linspace(0, n - 1, min(n, sample)).astype(int))
    x = pose.xyz[pick].astype(float)
    near = np.array([rmsd_to(x, x[i], pose.orders) < within for i in range(len(pick))])
    left = np.ones(len(pick), dtype=bool)
    centres: list = []
    while left.any() and len(centres) < most:
        count = (near & left[None, :]).sum(axis=1)
        count[~left] = -1
        i = int(np.argmax(count))
        if count[i] / len(pick) < least:
            break
        centres.append(int(pick[i]))
        left &= ~near[i]
    everything = pose.xyz.astype(float)
    of = np.full(n, len(centres))
    for c in reversed(range(len(centres))):
        of[rmsd_to(everything, everything[centres[c]], pose.orders) < within] = c
    order = sorted(range(len(centres)), key=lambda c: -int((of == c).sum()))
    place_ = {c: k for k, c in enumerate(order)}
    of_frame = np.array([place_.get(int(c), len(centres)) for c in of])
    centres = [centres[c] for c in order]
    names = [f"state {k + 1}" for k in range(len(centres))]
    apart = [float(rmsd_to(everything[[c]], everything[centres[0]], pose.orders)[0]) for c in centres]
    words = [f"within {within:g} Å of one pose" + ("" if k == 0 else f", which is {apart[k]:.1f} Å from that of state 1") for k in range(len(centres))]
    none = of_frame == len(centres)
    alone = none & ~d.made.any(axis=1) if free else np.zeros(n, dtype=bool)
    if alone.any():
        of_frame[none & ~alone] = len(centres) + 1
        names.append("free")
        words.append("the ligand makes no contact")
    if (none & ~alone).any():
        names.append("other")
        words.append("frames within reach of none of these poses" + (", the ligand in contact" if alone.any() else ""))
    share = [float((of_frame == k).mean()) for k in range(len(names))]
    return States([], of_frame, names, share, words)


def agreement(a: np.ndarray, b: np.ndarray) -> float:
    """The adjusted Rand index of two sortings of the same frames: 1 the same sorting, 0 no more alike than by chance."""
    _, ia = np.unique(a, return_inverse=True)
    _, ib = np.unique(b, return_inverse=True)
    table = np.zeros((ia.max() + 1, ib.max() + 1))
    np.add.at(table, (ia, ib), 1)

    def pairs(x: np.ndarray) -> np.ndarray:
        return x * (x - 1) / 2.0

    s, sa, sb = pairs(table).sum(), pairs(table.sum(axis=1)).sum(), pairs(table.sum(axis=0)).sum()
    expected = sa * sb / pairs(np.array(float(len(a))))
    return float((s - expected) / ((sa + sb) / 2 - expected)) if (sa + sb) / 2 != expected else 1.0
