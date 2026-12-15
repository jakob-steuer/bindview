"""How steady the states of make_many.py are, and how far its free energies can be trusted:

    python -I check_many.py <md dir> <work dir> [system ...]

<work dir> holds the tables make_many.py made. For each system the states are found again with another window,
other thresholds, frames further apart and part of the trajectories, and compared with those of the figures
(the adjusted Rand index of the frames' states, and how alike the switches are: the Jaccard index of their
contacts). Then the free energies of the figures from two halves of the trajectories. For trypsin, where the
ligand is in each state and what the share of bound frames says of the free energy of binding.

Nothing is drawn and nothing is written. The files of the sets are data from elsewhere: run with ``python -I``.
"""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent.parent / "src"), str(HERE)]
import many  # noqa: E402
import more  # noqa: E402
import own_readers  # noqa: E402
import views  # noqa: E402
from make_many import WINDOW_NS  # noqa: E402

MD, WORK = Path(sys.argv[1]), sys.argv[2]
WHICH = sys.argv[3:] or ["sortase", "mdm2", "trypsin"]
SURFACE = {"sortase": (0, 3), "mdm2": (1, 3), "trypsin": (1, 0)}       # the two switches of the surface, as in make_many.py


def sub(d, mask):
    return replace(d, made=d.made[mask], at=d.at[mask], every=d.every[mask], times=d.times[mask],
                   ligand_xyz=d.ligand_xyz[mask], run=None if d.run is None else d.run[mask])


def ari(a, b):
    n = len(a)
    _, ia = np.unique(a, return_inverse=True)
    _, ib = np.unique(b, return_inverse=True)
    table = np.zeros((ia.max() + 1, ib.max() + 1))
    np.add.at(table, (ia, ib), 1)
    comb = lambda x: x * (x - 1) / 2.0
    s = comb(table).sum()
    sa, sb = comb(table.sum(axis=1)).sum(), comb(table.sum(axis=0)).sum()
    expected = sa * sb / comb(n)
    return float((s - expected) / ((sa + sb) / 2 - expected)) if (sa + sb) / 2 != expected else 1.0


def alike(ref, other):
    """For each switch of ref the best Jaccard with a switch of other; the mean."""
    if not ref.switches:
        return float("nan")
    best = []
    for g in ref.switches:
        g = set(g)
        best.append(max((len(g & set(h)) / len(g | set(h)) for h in other.switches), default=0.0))
    return float(np.mean(best))


def line(tag, st, ref=None, mask=None):
    shares = " ".join(f"{100 * s:.0f}" for s in st.share[:8])
    n_states = len([n for n in st.names if n != "other"])
    extra = ""
    if ref is not None:
        a = ref.of_frame if mask is None else ref.of_frame[mask]
        extra = f"  ARI {ari(a, st.of_frame):.2f}  switches alike {alike(ref, st):.2f}"
    print(f"  {tag:<34} switches {len(st.switches):>2} ({sum(len(g) for g in st.switches):>2} contacts)  states {n_states:>2}  shares % {shares}{extra}")


for name in WHICH:
    d = views.load(f"{WORK}/{name}", name, "", "")
    runs = np.unique(d.runs)
    print(f"\n=== {name}: {d.n} frames, {d.step_ns:g} ns apart, {len(runs)} trajectories, "
          f"{int((d.occ >= 0.1).sum())} contacts at 10 % or more, {int(((d.occ >= 0.1) & (d.occ <= 0.9)).sum())} between 10 and 90 %")
    ref = views.find_states(d, window_ns=WINDOW_NS, opposed=True)
    line("reference: window 10 ns", ref)
    print(" window")
    line("round-1 rule (frame by frame)", views.find_states(d), ref)
    line("frame by frame, opposed", views.find_states(d, opposed=True), ref)
    for w in (2.0, 5.0, 20.0, 50.0):
        line(f"window {w:g} ns", views.find_states(d, window_ns=w, opposed=True), ref)
    print(" thresholds (window 10 ns)")
    for a in (0.4, 0.6, 0.7):
        line(f"alike {a}", views.find_states(d, alike=a, window_ns=WINDOW_NS, opposed=True), ref)
    for lo, hi in ((0.05, 0.95), (0.2, 0.8)):
        line(f"contacts made in {lo:g} to {hi:g}", views.find_states(d, low=lo, high=hi, window_ns=WINDOW_NS, opposed=True), ref)
    print(" frames further apart (window 10 ns)")
    for k in (2, 5, 10):
        mask = np.zeros(d.n, dtype=bool)
        for r in runs:
            w = np.flatnonzero(d.runs == r)
            mask[w[::k]] = True
        dd = sub(d, mask)
        if dd.step_ns > 5.0:
            continue
        line(f"every {k}th frame ({dd.step_ns:g} ns)", views.find_states(dd, window_ns=WINDOW_NS, opposed=True), ref, mask)
    print(" part of the trajectories (window 10 ns)")
    parts = [("trajectory %d alone" % (r + 1), d.runs == r) for r in runs] if len(runs) <= 3 else \
        [("odd trajectories", np.isin(d.runs, runs[0::2])), ("even trajectories", np.isin(d.runs, runs[1::2])),
         ("first half of them", np.isin(d.runs, runs[:len(runs) // 2])), ("second half of them", np.isin(d.runs, runs[len(runs) // 2:]))]
    found = []
    for tag, mask in parts:
        st = views.find_states(sub(d, mask), window_ns=WINDOW_NS, opposed=True)
        found.append(st)
        line(tag, st, ref, mask)
    if len(found) >= 2:
        print(f"  the first two parts against each other: switches alike {alike(found[0], found[1]):.2f} / {alike(found[1], found[0]):.2f}")

    # ------------------------------------------------------------------ the free energies
    print(" free energy of the states, kT above the largest (reference states)")
    k = len(ref.names)
    onehot = np.array([ref.of_frame == i for i in range(k)]).T
    rng = np.random.default_rng(1)
    per_run = np.array([onehot[d.runs == r].mean(axis=0) for r in runs])
    sizes = np.array([(d.runs == r).sum() for r in runs], dtype=float)
    sums = per_run * sizes[:, None]
    if len(runs) >= 5:
        pick = rng.integers(0, len(runs), (2000, len(runs)))
        shares = sums[pick].sum(axis=1) / sizes[pick].sum(axis=1)[:, None]
    else:                                                     # few trajectories: ten blocks of each
        blocks = [b for r in runs for b in np.array_split(np.flatnonzero(d.runs == r), 10)]
        bs = np.array([onehot[b].sum(axis=0) for b in blocks], dtype=float)
        bn = np.array([len(b) for b in blocks], dtype=float)
        pick = rng.integers(0, len(blocks), (2000, len(blocks)))
        shares = bs[pick].sum(axis=1) / bn[pick].sum(axis=1)[:, None]
    stays = many.stays_of(d, ref)
    visits = [sum(1 for s in stays if s[0] == i) for i in range(k)]
    with np.errstate(divide="ignore"):
        g = -np.log(np.array(ref.share) / max(ref.share))
        gd = -np.log(shares / shares[:, [int(np.argmax(ref.share))]])
        for i in range(k):
            lo, hi = np.percentile(gd[:, i], [5, 95])
            pr = " ".join(f"{100 * v:.0f}" for v in per_run[:, i]) if len(runs) <= 3 else \
                f"{100 * per_run[:, i].min():.0f} to {100 * per_run[:, i].max():.0f}, in {int((per_run[:, i] > 0).sum())} of {len(runs)}"
            print(f"  {ref.names[i]:<9} {100 * ref.share[i]:5.1f} %  {g[i]:5.2f} kT  5 to 95 %: {lo:5.2f} to {hi:5.2f}  "
                  f"stays of 10 ns or more: {visits[i]:>4}  share by trajectory %: {pr}")

    # the surface of the figure, from two halves of the trajectories (or of each trajectory)
    across, up = SURFACE[name]
    x = more.switch_coordinate(d, more.made_when_on(ref, across))
    y = more.switch_coordinate(d, more.made_when_on(ref, up))
    step = 0.3
    ex = np.arange(2.0, more.CAP + step, step)
    ey = np.arange(1.5, more.CAP + step, step)
    if len(runs) >= 4:
        halves = [np.isin(d.runs, runs[0::2]), np.isin(d.runs, runs[1::2])]
        how = "odd against even trajectories"
    else:
        first = np.zeros(d.n, dtype=bool)
        for r in runs:
            w = np.flatnonzero(d.runs == r)
            first[w[:len(w) // 2]] = True
        halves = [first, ~first]
        how = "first against second half of each trajectory"
    c = [np.histogram2d(x[m], y[m], [ex, ey])[0] for m in halves]
    both = np.histogram2d(x, y, [ex, ey])[0]
    f_all = np.where(both > 0, -np.log(np.maximum(both, 1e-12) / both.max()), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = [-np.log(ci / ci.sum()) for ci in c]
    print(f" the surface (cells of {step} Å), {how}")
    for lo in range(0, 10, 2):
        cells = (f_all >= lo) & (f_all < lo + 2)
        seen = cells & (c[0] > 0) & (c[1] > 0)
        if not cells.any():
            continue
        with np.errstate(invalid="ignore"):                  # a cell one half never saw is not among those compared
            diff = (f[0] - f[1])[seen]
        rms = float(np.sqrt((diff ** 2).mean())) if seen.any() else float("nan")
        print(f"  {lo} to {lo + 2} kT: {int(cells.sum()):>4} cells, {100 * both[cells].sum() / both.sum():5.1f} % of the frames, "
              f"in both halves {int(seen.sum()):>4}, the two halves differ by {rms:.2f} kT (rms), frames a cell {np.median(both[cells]):.0f}")

    # the free energy of each contact from the two halves
    occ = [d.made[m].mean(axis=0) for m in halves]
    shown = d.occ >= 0.1
    ga, gb = more.logit(occ[0][shown], int(halves[0].sum())), more.logit(occ[1][shown], int(halves[1].sum()))
    print(f" what each contact is worth, {int(shown.sum())} contacts: the halves differ by {float(np.sqrt(((ga - gb) ** 2).mean())):.2f} kT (rms), "
          f"at most {float(np.abs(ga - gb).max()):.2f} kT")
    ch = many.changes_of(d, ref)
    pairs = {}
    for _, _, a, b in ch:
        pairs[(a, b)] = pairs.get((a, b), 0) + 1
    matched = sum(min(v, pairs.get((b, a), 0)) for (a, b), v in pairs.items())
    print(f" changes that last 10 ns: {len(ch)}, with one the other way: {matched}")

    if name != "trypsin":
        continue
    # ------------------------------------------------------------------ trypsin: where the ligand is, and binding
    st = ref
    centre = d.ligand_xyz.mean(axis=1)                        # the frames are fitted on the protein
    r = np.linalg.norm(centre - np.median(centre[st.of_frame == 1], axis=0), axis=1)
    edges = [0, 2, 5, 10, 20, 1e9]
    print(" distance of the ligand's centre from where it is in state 2, share of a state's frames")
    print("            " + "  ".join(f"{a:g}-{b:g} Å".rjust(9) if b < 1e8 else f"over {a:g}".rjust(9) for a, b in zip(edges[:-1], edges[1:]))
          + "   makes any contact")
    made_any = d.made.any(axis=1)
    for i, n in enumerate(st.names):
        m = st.of_frame == i
        h = np.histogram(r[m], edges)[0] / m.sum()
        print(f"  {n:<9} " + "  ".join(f"{100 * v:8.1f}%" for v in h) + f"   {100 * made_any[m].mean():5.1f} %")
    gone = np.array([float(np.percentile(r[a1:a1 + n1], 90)) for (s0, a0, n0, c0), (s1, a1, n1, c1) in zip(stays[:-1], stays[1:])
                     if s0 == 1 and s1 != 1 and d.runs[a0] == d.runs[a1]])
    print(f" stays of 10 ns or more that follow one in state 2: {len(gone)}; in them the ligand gets (90th percentile) under 5 Å "
          f"away in {int((gone < 5).sum())}, 5 to 10 Å in {int(((gone >= 5) & (gone < 10)).sum())}, over 10 Å in {int((gone >= 10).sum())}")
    passages = 0
    for q in runs:
        b = (r[d.runs == q] < 2).astype(int) - (r[d.runs == q] > 20).astype(int)
        seq = b[b != 0]
        passages += int(((seq[:-1] == 1) & (seq[1:] == -1)).sum())
    start = np.array([r[d.runs == q][0] for q in runs])
    print(f" passages from within 2 Å of the pocket to over 20 Å away: {passages}; the first frame of a trajectory has the ligand within "
          f"2 Å in {int((start < 2).sum())}, 2 to 10 Å in {int(((start >= 2) & (start < 10)).sum())}, further in {int((start >= 10).sum())}")
    first = sorted((MD / "trypsin_benzamidine" / "trajectory" / "long-trajs").glob("*.xtc"))[0]
    vol = abs(float(np.linalg.det(np.array(own_readers.XTC(str(first)).box(0), dtype=float).reshape(3, 3))))
    rt = 0.0019872 * 298.0                                     # kcal/mol

    def standard(p):
        """-RT ln(Ka x 1 M), the ligand that is not bound at one molecule in the box."""
        return -rt * np.log(p / (1 - p) * vol / 1660.54)

    bound = st.of_frame == 1
    sb = np.array([bound[d.runs == q].sum() for q in runs], dtype=float)
    pick = np.random.default_rng(1).integers(0, len(runs), (4000, len(runs)))
    lo, hi = np.percentile(standard(sb[pick].sum(axis=1) / sizes[pick].sum(axis=1)), [5, 95])
    odd, even = (standard(sb[h].sum() / sizes[h].sum()) for h in (np.arange(len(runs)) % 2 == 0, np.arange(len(runs)) % 2 == 1))
    print(f" box {vol:.0f} Å3 (one ligand: {1660.54 / vol * 1000:.1f} mM); state 2 in {100 * bound.mean():.1f} % of the frames: standard free energy "
          f"of binding {standard(bound.mean()):.2f} kcal/mol (5 to 95 %: {lo:.2f} to {hi:.2f}; odd and even trajectories {odd:.2f}, {even:.2f})")
