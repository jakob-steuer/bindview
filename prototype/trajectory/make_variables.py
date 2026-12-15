"""Draw the sketches over variables: python -I make_variables.py <md dir> <work dir> <out dir> [system ...] [views=a,b,...]

<work dir> holds the tables make_many.py made. Each trajectory is read once more for its variables (10 to 20
minutes a system; kept as <work dir>/<system>_variables.npz), then drawn: the variables against time, a surface
over two of them, and the wells of that surface as states in the views of states (a diagram each, the changes
counted, every trajectory against time, the contacts against time). And the poses the ligand takes as states,
for which no variable is chosen.

The two variables of a surface are named here for each system: which two describe a system is for its user to
say. The files of the sets are data from elsewhere: run this with ``python -I``.
"""
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent.parent / "src"), str(HERE)]
import make_many  # noqa: E402
import many  # noqa: E402
import variables  # noqa: E402
import views  # noqa: E402

PAIR = {"trypsin": ("away", "buried"), "mdm2": ("rmsd", "buried"), "sortase": ("rmsd", "buried")}
VIEWS = ["variables", "wells", "wells_states", "wells_matrix", "wells_runs", "wells_timeline", "poses_states", "poses_matrix", "poses_runs"]


def ready(key: str, md: Path, work: Path) -> tuple:
    """The tables, the variables and the pose of one system."""
    s = make_many.SYSTEMS[key](md, work)
    d = views.load(str(work / key), s["name"], s["topology"], s["trajectories"])
    stem = str(work / f"{key}_variables")
    if not Path(stem + ".npz").exists():
        variables.measure(d, stem)
    vs, pose = variables.load(d, stem)
    return d, vs, pose


def draw(key: str, md: Path, work: Path, out: Path, wanted: "list | None") -> None:
    d, vs, pose = ready(key, md, work)
    by = {v.key: v for v in vs}
    found = variables.wells(d, by[PAIR[key][0]], by[PAIR[key][1]])
    st = found.states
    old = views.find_states(d, window_ns=make_many.WINDOW_NS, opposed=True)
    print(f"{key}: the pose taken most often is that of frame {pose.frame + 1} (trajectory {int(d.runs[pose.frame]) + 1}); "
          f"{100 * pose.share:.0f} % of the frames are within {variables.WITHIN:g} Å of it ({pose.of}, {pose.symmetries} order"
          f"{'s' if pose.symmetries != 1 else ''} of its atoms); it makes {', '.join(d.label(k) for k in pose.contacts)}")
    print(f"  wells over {found.vx.key} and {found.vy.key}: {len(found.tops)} states, " + "; ".join(
        f"{n} {100 * sh:.0f} % ({w})" for n, sh, w in zip(st.names, st.share, st.words)))
    print(f"  {len(many.changes_of(d, st))} changes that last; against the {sum(n != 'other' for n in old.names)} states of the contacts: "
          f"agreement {variables.agreement(old.of_frame, st.of_frame):.2f}")
    by_pose = variables.poses(d, pose)
    print(f"  by pose: {sum(n != 'other' for n in by_pose.names)} states, " + "; ".join(
        f"{n} {100 * sh:.0f} % ({w})" for n, sh, w in zip(by_pose.names, by_pose.share, by_pose.words)))
    print(f"  {len(many.changes_of(d, by_pose))} changes that last; agreement with the wells {variables.agreement(by_pose.of_frame, st.of_frame):.2f}, "
          f"with the states of the contacts {variables.agreement(by_pose.of_frame, old.of_frame):.2f}")
    over = f"the wells of the surface over the {found.vx.name} and the {found.vy.name}"
    near = f"the pose they are within {variables.WITHIN:g} Å of ({pose.of}, the frames put on each other by the protein)"
    todo = {
        "variables": lambda: variables.against_time(d, vs, st),
        "wells": lambda: variables.surface(d, found),
        "wells_states": lambda: views.states(d, st, by=over),
        "wells_matrix": lambda: many.matrix(d, st),
        "wells_runs": lambda: many.runs(d, st),
        "wells_timeline": lambda: views.timeline(d, st),
        "poses_states": lambda: views.states(d, by_pose, by=near),
        "poses_matrix": lambda: many.matrix(d, by_pose),
        "poses_runs": lambda: many.runs(d, by_pose),
    }
    for view in wanted or VIEWS:
        t = time.perf_counter()
        try:
            svg, w, h = todo[view]()[:3]
            (out / f"{key}_{view}.svg").write_text(svg)
            print(f"  {key}_{view}.svg  {w:.0f} x {h:.0f}  {time.perf_counter() - t:.1f} s", flush=True)
        except Exception:
            print(f"  {key}_{view}: failed")
            traceback.print_exc()


if __name__ == "__main__":
    md, work, out = (Path(a) for a in sys.argv[1:4])
    rest = sys.argv[4:]
    wanted = next((a[6:].split(",") for a in rest if a.startswith("views=")), None)
    out.mkdir(parents=True, exist_ok=True)
    np.seterr(invalid="ignore")
    for key in [a for a in rest if a in make_many.SYSTEMS] or list(make_many.SYSTEMS):
        draw(key, md, work, out, wanted)
