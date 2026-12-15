"""The views of states with states by pose, for a small molecule:

    python -I make_poses.py <out dir> [trypsin=<md dir>,<work dir>] [ribo=<data dir>,<tables dir>] [views=a,b,...]

``trypsin``: the set and the tables of make_many.py. ``ribo``: the three riboswitch trajectories and the tables
of make.py; each is drawn alone, and the three as one system (``ribo3``), whose poses are then the same in all
three. A state is a pose the ligand takes often (``variables.poses``); the frames of no pose in which the
ligand makes no contact are the state "free". Each trajectory is read once more for the ligand in the frame of
its receptor, unless make_variables.py has done so.

Drawn: a diagram for each state, the contacts against time under the states, the changes counted and as a
network, every trajectory against time, the frames around the changes into the first pose and which contact
comes first at the most frequent changes, stills and the animation of the diagram following the trajectory, how
much the ligand moves in its first pose; with ``views=book`` the open book, the frames of its poses in the
colours of the states (eight minutes for the 100,000 frames of trypsin).

The files of the sets are data from elsewhere: run this with ``python -I``.
"""
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent.parent / "src"), str(HERE)]
import make_many  # noqa: E402
import make_variables  # noqa: E402
import many  # noqa: E402
import more  # noqa: E402
import prep  # noqa: E402
import variables  # noqa: E402
import views  # noqa: E402

BGD = "NC(=[NH2+])NCCCCNC(N)=[NH2+]"
RIBO = {"sim7": ("simulation 7", "traj.simulation_7.3mus-7mus.dt1ns.xtc"),
        "sim4": ("simulation 4", "traj.simulation_4.6mus-10mus.dt1ns.xtc"),
        "sim1": ("simulation 1", "traj.simulation_1.0mus-4mus.dt1ns.xtc")}
VIEWS = ["states", "timeline", "matrix", "network", "runs", "switching", "order", "film", "playing", "mobility"]


def systems(args: list) -> list:
    """(key, tables, the pose, the states of the contacts, every so many frames for a spread) of each system named."""
    out = []
    for a in args:
        if a.startswith("trypsin="):
            md, work = (Path(x) for x in a[8:].split(","))
            d, _, pose = make_variables.ready("trypsin", md, work)
            out.append(("trypsin", d, pose, views.find_states(d, window_ns=make_many.WINDOW_NS, opposed=True), 20))
        elif a.startswith("ribo="):
            data, tables = (Path(x) for x in a[5:].split(","))
            for key, (name, traj) in RIBO.items():
                d = views.load(str(tables / key), f"Riboswitch with a bis-guanidine, {name}", str(data / "md" / "model.pdb"),
                               str(data / "md" / traj))
                stem = str(tables / f"{key}_variables")
                if not Path(stem + ".npz").exists():
                    variables.measure(d, stem)
                out.append((key, d, variables.load(d, stem)[1], views.find_states(d), 1))
            top, trajs = str(data / "md" / "model.pdb"), [str(data / "md" / RIBO[k][1]) for k in ("sim1", "sim4", "sim7")]
            if not (tables / "ribo3.npz").exists():
                prep.prepare(str(tables / "ribo3.npz"), top, trajs, "BGD", BGD)
            d = views.load(str(tables / "ribo3"), "Riboswitch with a bis-guanidine, 3 simulations of 4 µs", top, trajs)
            if not (tables / "ribo3_variables.npz").exists():
                variables.measure(d, str(tables / "ribo3_variables"))
            out.append(("ribo3", d, variables.load(d, str(tables / "ribo3_variables"))[1], views.find_states(d), 3))
    return out


def into_first(count: dict) -> "tuple | None":
    """The most frequent change into the first pose; where there is none, the most frequent change."""
    into = {k: v for k, v in count.items() if k[1] == 0}
    return max(into or count, key=(into or count).get) if count else None


def draw(key: str, d, pose, old, every: int, out: Path, wanted: "list | None") -> None:
    st = variables.poses(d, pose, free=True)
    moves = many.changes_of(d, st)
    count: dict = {}
    for _, _, a, b in moves:
        count[(a, b)] = count.get((a, b), 0) + 1
    print(f"{key}: {d.n:,} frames; by pose " + "; ".join(f"{n} {100 * s:.0f} %" for n, s in zip(st.names, st.share))
          + f"; {len(moves)} changes that last; the {sum(n != 'other' for n in old.names)} states of the contacts sort the frames alike by "
          f"{variables.agreement(old.of_frame, st.of_frame):.2f}")
    by = f"the pose they are within {variables.WITHIN:g} Å of ({pose.of}, the frames put on each other by the receptor)"
    first = st.of_frame == 0
    todo = {
        "states": lambda: views.states(d, st, by=by),
        "timeline": lambda: views.timeline(d, st),
        "matrix": lambda: many.matrix(d, st),
        "network": lambda: many.network(d, st),
        "runs": lambda: many.runs(d, st),
        "switching": lambda: more.switching([(d, st)], lasting=more.PATIENCE, pair=into_first(count), most=5),
        "order": lambda: many.order(d, st),
        "film": lambda: more.film(d, st),
        "playing": lambda: more.playing(d, st),
        "mobility": lambda: views.mobility(d, every, first, f"{int(first.sum()):,} frames of {st.names[0]}"),
        "book": lambda: more.book(d, st, leave=("free", "other")),
    }
    for view in wanted or VIEWS:
        if view == "runs" and d.n_runs == 1:
            continue
        t = time.perf_counter()
        try:
            svg, w, h = todo[view]()[:3]
            (out / f"{key}_by_pose_{view}.svg").write_text(svg)
            print(f"  {key}_by_pose_{view}.svg  {w:.0f} x {h:.0f}  {time.perf_counter() - t:.1f} s", flush=True)
        except Exception:
            print(f"  {key}_by_pose_{view}: failed")
            traceback.print_exc()


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    np.seterr(invalid="ignore")
    wanted = next((a[6:].split(",") for a in sys.argv[2:] if a.startswith("views=")), None)
    for key, d, pose, old, every in systems(sys.argv[2:]):
        draw(key, d, pose, old, every, out, wanted)
