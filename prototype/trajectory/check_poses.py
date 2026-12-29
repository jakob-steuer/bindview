"""How steady the states by pose are, for a small molecule:

    python -I check_poses.py [trypsin=<md dir>,<work dir>] [ribo=<data dir>,<tables dir>]

The systems of make_poses.py, their tables made already. Printed for each: the states as drawn; with another
distance within which a frame is of a pose, another least share of the frames for a pose, another number of
frames looked through; from a part of the frames (the halves of one trajectory; of several trajectories every
other one, and each alone where they are few); and how the states of the contacts sort the same frames.
"Alike" is the adjusted Rand index of two sortings of the same frames: 1 the same, 0 what chance gives.

The files of the sets are data from elsewhere: run this with ``python -I``.
"""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent.parent / "src"), str(HERE)]
import many  # noqa: E402
import variables  # noqa: E402
from make_poses import systems  # noqa: E402


def said(tag: str, st, ref=None, mask=None) -> None:
    shares = " ".join(f"{100 * s:.0f}" for s in st.share)
    alike = "" if ref is None else f"  alike {variables.agreement(ref.of_frame if mask is None else ref.of_frame[mask], st.of_frame):.2f}"
    print(f"  {tag:<44} poses {sum(n.startswith('state') for n in st.names):>2}  shares % {shares:<22}{alike}")


def part(d, pose, mask):
    return (replace(d, made=d.made[mask], at=d.at[mask], every=d.every[mask], times=d.times[mask],
                    ligand_xyz=d.ligand_xyz[mask], run=None if d.run is None else d.run[mask]), replace(pose, xyz=pose.xyz[mask]))


np.seterr(invalid="ignore", divide="ignore")
for key, d, pose, old, _ in systems(sys.argv[1:]):
    runs = np.unique(d.runs)
    ref = variables.poses(d, pose, free=True)
    print(f"\n=== {key}: {d.n:,} frames, {d.step_ns:g} ns apart, {len(runs)} trajector{'y' if len(runs) == 1 else 'ies'}; {pose.of}")
    said(f"as drawn: within {variables.WITHIN:g} Å, 2 % or more", ref)
    print("      " + ", ".join(ref.names))
    print(f"  the {sum(n != 'other' for n in old.names)} states of the contacts sort the frames alike by "
          f"{variables.agreement(old.of_frame, ref.of_frame):.2f}")
    for within in (1.5, 3.0, 4.0):
        said(f"within {within:g} Å", variables.poses(d, pose, within=within, free=True), ref)
    for least in (0.01, 0.05):
        said(f"a pose of {100 * least:g} % of the frames or more", variables.poses(d, pose, least=least, free=True), ref)
    for sample in (1500, 6000):
        said(f"looked for among {sample} frames", variables.poses(d, pose, sample=sample, free=True), ref)
    parts = []
    if len(runs) == 1:
        half = np.arange(d.n) < d.n // 2
        parts = [("the first half of the time", half), ("the second half", ~half)]
    else:
        parts = [("every other trajectory, the odd ones", np.isin(d.runs, runs[::2])), ("the even ones", np.isin(d.runs, runs[1::2]))]
        if len(runs) <= 5:
            parts += [(f"trajectory {int(r) + 1} alone", d.runs == r) for r in runs]
    for tag, mask in parts:
        dd, pp = part(d, pose, mask)
        said(tag, variables.poses(dd, pp, free=True), ref, mask)
    moves = many.changes_of(d, ref)
    count: dict = {}
    for _, _, a, b in moves:
        count[(a, b)] = count.get((a, b), 0) + 1
    back = sum(min(v, count.get((b, a), 0)) for (a, b), v in count.items())
    print(f"  changes that last 10 ns: {len(moves)}, with one the other way: {back}")
    for k, name in enumerate(ref.names):
        if name.startswith("state"):
            print(f"      {name}: reached {sum(v for (a, b), v in count.items() if b == k)} times, left {sum(v for (a, b), v in count.items() if a == k)}")
