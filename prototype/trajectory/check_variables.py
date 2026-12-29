"""How steady the states of make_variables.py are, and how far their free energies can be trusted:

    python -I check_variables.py <md dir> <work dir> [system ...]

The wells of the surface over two variables are found again with wider and narrower cells, another rise between
two wells, another least share, frames further apart, part of the trajectories and another two variables, and
compared with those of the figures (the adjusted Rand index of the frames' states). Then the free energies from
two halves of the trajectories, as check_many.py has them for the states of the contacts, whose numbers are
printed beside for the same settings where there is one.

Nothing is drawn and nothing is written. The files of the sets are data from elsewhere: run with ``python -I``.
"""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent.parent / "src"), str(HERE)]
import many  # noqa: E402
import own_readers  # noqa: E402
import variables  # noqa: E402
import views  # noqa: E402
from make_many import WINDOW_NS  # noqa: E402
from make_variables import PAIR, ready  # noqa: E402

MD, WORK = Path(sys.argv[1]), Path(sys.argv[2])
WHICH = sys.argv[3:] or ["sortase", "mdm2", "trypsin"]
OTHER = {"trypsin": ("rmsd", "q"), "mdm2": ("rmsd", "helix"), "sortase": ("rmsd", "q")}      # another two variables


def part(d, vs, mask):
    dd = replace(d, made=d.made[mask], at=d.at[mask], every=d.every[mask], times=d.times[mask],
                 ligand_xyz=d.ligand_xyz[mask], run=None if d.run is None else d.run[mask])
    return dd, {k: replace(v, values=v.values[mask]) for k, v in vs.items()}


def said(tag, found, ref=None, mask=None):
    st = found if isinstance(found, views.States) else found.states
    shares = " ".join(f"{100 * s:.0f}" for s in st.share[:8])
    extra = ""
    if ref is not None:
        extra = f"  agreement {variables.agreement(ref.of_frame if mask is None else ref.of_frame[mask], st.of_frame):.2f}"
    print(f"  {tag:<34} states {sum(n != 'other' for n in st.names):>2}  shares % {shares}{extra}")


np.seterr(invalid="ignore", divide="ignore")
for name in WHICH:
    d, listed, pose = ready(name, MD, WORK)
    vs = {v.key: v for v in listed}
    a, b = PAIR[name]
    runs = np.unique(d.runs)
    print(f"\n=== {name}: {d.n} frames, {d.step_ns:g} ns apart, {len(runs)} trajectories; the wells over {a} and {b}")
    found = variables.wells(d, vs[a], vs[b])
    ref = found.states
    said("as drawn", found)
    for n_, w_ in zip(ref.names, ref.words):
        print(f"      {n_}: {w_}")
    old = views.find_states(d, window_ns=WINDOW_NS, opposed=True)
    print(f"  the {sum(n != 'other' for n in old.names)} states of the contacts sort the frames alike by {variables.agreement(old.of_frame, ref.of_frame):.2f}")
    print(" settings")
    for c in (0.5, 2.0):
        said(f"cells {c:g} times as wide", variables.wells(d, vs[a], vs[b], coarser=c), ref)
    for r in (0.5, 2.0):
        said(f"a rise of {r:g} kT between wells", variables.wells(d, vs[a], vs[b], rise=r), ref)
    for least in (0.01, 0.05):
        said(f"a well of {100 * least:g} % or more", variables.wells(d, vs[a], vs[b], least=least), ref)
    print(" frames further apart")
    for k in (2, 5, 10):
        mask = np.zeros(d.n, dtype=bool)
        for r in runs:
            mask[np.flatnonzero(d.runs == r)[::k]] = True
        dd, vv = part(d, vs, mask)
        if dd.step_ns > 5.0:
            continue
        said(f"every {k}th frame ({dd.step_ns:g} ns)", variables.wells(dd, vv[a], vv[b]), ref, mask)
    print(" part of the trajectories")
    parts = [("trajectory %d alone" % (r + 1), d.runs == r) for r in runs] if len(runs) <= 3 else \
        [("odd trajectories", np.isin(d.runs, runs[0::2])), ("even trajectories", np.isin(d.runs, runs[1::2])),
         ("first half of them", np.isin(d.runs, runs[:len(runs) // 2])), ("second half of them", np.isin(d.runs, runs[len(runs) // 2:]))]
    for tag, mask in parts:
        dd, vv = part(d, vs, mask)
        said(tag, variables.wells(dd, vv[a], vv[b]), ref, mask)
    print(" how much of each variable's spread lies between these states")
    for v in listed:
        x = v.drawn
        between = sum((ref.of_frame == i).sum() * (x[ref.of_frame == i].mean() - x.mean()) ** 2 for i in np.unique(ref.of_frame))
        print(f"  {v.key:<9} {between / ((x - x.mean()) ** 2).sum():.2f}")
    middle = [float(np.median(vs["pocket"].values[d.runs == r])) for r in runs]
    print("  the pocket against its shape in the pose, median of each trajectory, Å: " + " ".join(f"{m:.1f}" for m in middle))
    print(" another two variables")
    oa, ob = OTHER[name]
    said(f"over {oa} and {ob}", variables.wells(d, vs[oa], vs[ob]), ref)

    print(f" states by pose ({pose.of}); the last share is that of the frames of no pose")
    by_pose = variables.poses(d, pose)
    said(f"as drawn: within {variables.WITHIN:g} Å", by_pose)
    print(f"  they sort the frames like the wells by {variables.agreement(by_pose.of_frame, ref.of_frame):.2f}, "
          f"like the states of the contacts by {variables.agreement(by_pose.of_frame, old.of_frame):.2f}")
    for within in (1.5, 3.0, 4.0):
        said(f"within {within:g} Å", variables.poses(d, pose, within=within), by_pose)
    for sample in (1500, 6000):
        said(f"looked for among {sample} frames", variables.poses(d, pose, sample=sample), by_pose)
    for tag, mask in parts:
        said(tag, variables.poses(d, replace(pose, xyz=pose.xyz[mask])), by_pose, mask)
    moves = many.changes_of(d, by_pose)
    count: dict = {}
    for _, _, s0, s1 in moves:
        count[(s0, s1)] = count.get((s0, s1), 0) + 1
    print(f"  changes that last 10 ns: {len(moves)}, with one the other way: {sum(min(v, count.get((s1, s0), 0)) for (s0, s1), v in count.items())}")

    # ------------------------------------------------------------------ the free energies
    print(" free energy of the states, kT above the largest")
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
        blocks = [blk for r in runs for blk in np.array_split(np.flatnonzero(d.runs == r), 10)]
        bs = np.array([onehot[blk].sum(axis=0) for blk in blocks], dtype=float)
        bn = np.array([len(blk) for blk in blocks], dtype=float)
        pick = rng.integers(0, len(blocks), (2000, len(blocks)))
        shares = bs[pick].sum(axis=1) / bn[pick].sum(axis=1)[:, None]
    stays = many.stays_of(d, ref)
    g = -np.log(np.array(ref.share) / max(ref.share))
    gd = -np.log(shares / shares[:, [int(np.argmax(ref.share))]])
    for i in range(k):
        lo, hi = np.percentile(gd[:, i], [5, 95])
        visits = sum(1 for s in stays if s[0] == i)
        pr = " ".join(f"{100 * v:.0f}" for v in per_run[:, i]) if len(runs) <= 3 else \
            f"{100 * per_run[:, i].min():.0f} to {100 * per_run[:, i].max():.0f}, in {int((per_run[:, i] > 0).sum())} of {len(runs)}"
        print(f"  {ref.names[i]:<9} {100 * ref.share[i]:5.1f} %  {g[i]:5.2f} kT  5 to 95 %: {lo:5.2f} to {hi:5.2f}  "
              f"stays of 10 ns or more: {visits:>4}  share by trajectory %: {pr}")
    if len(runs) >= 4:
        halves, how = [np.isin(d.runs, runs[0::2]), np.isin(d.runs, runs[1::2])], "odd against even trajectories"
    else:
        first = np.zeros(d.n, dtype=bool)
        for r in runs:
            w = np.flatnonzero(d.runs == r)
            first[w[:len(w) // 2]] = True
        halves, how = [first, ~first], "first against second half of each trajectory"
    x, y = found.vx.drawn, found.vy.drawn
    c = [np.histogram2d(x[m], y[m], [found.ex, found.ey])[0] for m in halves]
    both = found.counts
    f_all = np.where(both > 0, -np.log(np.maximum(both, 1e-12) / both.max()), np.nan)
    f = [-np.log(ci / ci.sum()) for ci in c]
    print(f" the surface, {how}")
    for lo in range(0, 10, 2):
        cells = (f_all >= lo) & (f_all < lo + 2)
        seen = cells & (c[0] > 0) & (c[1] > 0)
        if not cells.any():
            continue
        diff = (f[0] - f[1])[seen]
        rms = float(np.sqrt((diff ** 2).mean())) if seen.any() else float("nan")
        print(f"  {lo} to {lo + 2} kT: {int(cells.sum()):>4} cells, {100 * both[cells].sum() / both.sum():5.1f} % of the frames, "
              f"in both halves {int(seen.sum()):>4}, the two halves differ by {rms:.2f} kT (rms), frames a cell {np.median(both[cells]):.0f}")
    ch = many.changes_of(d, ref)
    pairs: dict = {}
    for _, _, s0, s1 in ch:
        pairs[(s0, s1)] = pairs.get((s0, s1), 0) + 1
    matched = sum(min(v, pairs.get((s1, s0), 0)) for (s0, s1), v in pairs.items())
    print(f" changes that last 10 ns: {len(ch)}, with one the other way: {matched}")

    if name != "trypsin":
        continue
    away, rmsd = vs["away"].values, vs["rmsd"].values
    home = int(np.argmin([found.ex[i] for i, j in found.tops]))            # the well nearest where the ligand mostly is
    for tag, inside in ((f"within {variables.WITHIN:g} Å of the pose taken most often (RMSD)", rmsd < variables.WITHIN), (ref.names[home], ref.of_frame == home)):
        there = back = 0
        for q in runs:
            w = d.runs == q
            b = inside[w].astype(int) - (away[w] >= 20.0).astype(int)
            seq = b[b != 0]
            there += int(((seq[:-1] == -1) & (seq[1:] == 1)).sum())
            back += int(((seq[:-1] == 1) & (seq[1:] == -1)).sum())
        print(f" {tag}: reached {there} times from 20 Å or more away, and the ligand is 20 Å or more away again {back} times")
    bound = ref.of_frame == home
    first = sorted((MD / "trypsin_benzamidine" / "trajectory" / "long-trajs").glob("*.xtc"))[0]
    vol = abs(float(np.linalg.det(np.array(own_readers.XTC(str(first)).box(0), dtype=float).reshape(3, 3))))
    rt = 0.0019872 * 298.0

    def standard(p):
        return -rt * np.log(p / (1 - p) * vol / 1660.54)

    for tag, mine in ((f"{ref.names[home]}, the well at the pocket", bound), ("the ligand within 5 Å of the pocket", away < 5.0)):
        sb = np.array([mine[d.runs == q].sum() for q in runs], dtype=float)
        pick = np.random.default_rng(1).integers(0, len(runs), (4000, len(runs)))
        lo, hi = np.percentile(standard(sb[pick].sum(axis=1) / sizes[pick].sum(axis=1)), [5, 95])
        print(f" {tag}: {100 * mine.mean():.1f} % of the frames, standard free energy of binding {standard(mine.mean()):.2f} kcal/mol "
              f"(5 to 95 %: {lo:.2f} to {hi:.2f})")
    gone = np.array([float(np.percentile(away[a1:a1 + n1], 90)) for (s0, a0, n0, c0), (s1, a1, n1, c1) in zip(stays[:-1], stays[1:])
                     if s0 == home and s1 != home and d.runs[a0] == d.runs[a1]])
    print(f" stays of 10 ns or more that follow one in {ref.names[home]}: {len(gone)}; in them the ligand gets (90th percentile) under 5 Å "
          f"away in {int((gone < 5).sum())}, 5 to 10 Å in {int(((gone >= 5) & (gone < 10)).sum())}, over 10 Å in {int((gone >= 10).sum())}")
