"""The depictions of further.py on the examples of make_four.py, to look at and to point at:

    python -I make_further.py <out dir> [ribo=<data dir>,<tables dir>] [trypsin=<md dir>,<work dir>]
                                        [sortase=<md dir>,<work dir>] [mdm2=<md dir>,<work dir>]

The groups of frames are the poses the ligand takes (``variables.poses``), the numbers those of
``variables.load``; any other sorting of the frames and any other numbers would do. For each system the figures
are written one a file and all into one page, ``<key>_further.html``. Of the two peptides (sortase, mdm2) only
the surfaces are drawn, and of Mdm2, whose peptide has no pose it comes back to, one more with the states of
the contacts as groups (``views.find_states``).

The files of the sets are data from elsewhere: run this with ``python -I``.
"""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent.parent / "src"), str(HERE)]
import further  # noqa: E402
import make_many  # noqa: E402
import make_variables  # noqa: E402
import variables  # noqa: E402
import views  # noqa: E402
from make_four import PAGE  # noqa: E402
from make_poses import systems  # noqa: E402


def stems(args: list) -> dict:
    """Where the measured frames of each system lie, as make_poses.py has them."""
    out = {}
    for a in args:
        if a.startswith("trypsin="):
            out["trypsin"] = str(Path(a[8:].split(",")[1]) / "trypsin_variables")
        elif a.startswith("ribo="):
            out["ribo3"] = str(Path(a[5:].split(",")[1]) / "ribo3_variables")
    return out


def draw(key: str, d, pose, vs: list, out: Path, st=None, only: "tuple | None" = None, tag: str = "",
         by: str = "the poses the ligand takes") -> None:
    """The figures of one system; ``st``: groups other than the poses, ``only``: some of the figures, ``tag``: what
    the files of these groups are called."""
    st = variables.poses(d, pose, free=True) if st is None else st
    print(f"  groups, {by}: " + "; ".join(f"{n} {100 * sh:.0f} %" for n, sh in zip(st.names, st.share)), flush=True)
    ranked = further.best_two(st, vs)
    score, vx, vy = ranked[0]
    print("  pairs: " + "; ".join(f"{a.key}+{b.key} {100 * s:.0f}" for s, a, b in ranked[:6]) + f" ... {100 * ranked[-1][0]:.0f}", flush=True)
    kept, _, weight, share = further.components(vs)
    print("  components: " + ", ".join(f"{100 * s:.0f} %" for s in share[:4]) + "; first: "
          + ", ".join(f"{v.key} {w:+.2f}" for v, w in zip(kept, weight[0])), flush=True)
    todo = [
        ("5_network", "5. The changes between the groups, as a network",
         "The groups as discs, as large as their share of the frames, and an arrow for the changes from one to another. "
         "It needs frames in the order of time, and a rule for when a change counts: here, the new group lasts 10 ns.",
         "point at a group to see its changes and its diagram, click to keep it; point at an arrow or at a line of the table.",
         lambda: further.network(d, st)),
        ("6_surface", "6. The frames over two axes",
         "A table of how many frames lie where, as −ln of the share: where the trajectories are in equilibrium, a free "
         "energy. With no axes given they are the two first principal components of the contacts' distances, which every "
         "system has, with nothing to measure and nothing to choose. They are where the frames differ most; whether the "
         "groups lie apart there is another matter, and the figure says how far they do.",
         "point at a group, by its name above or its mark on the surface; click to keep it.",
         lambda: further.surface(d, st, best=score)),
        ("6_surface_of_two_numbers", "6, over two numbers of one's own",
         "The same figure with two numbers in place of the components: here, of the numbers the sketch measures, the two "
         "that tell the groups apart best. The list beside the surface says how much better they are than the other pairs.",
         "as above.",
         lambda: further.surface(d, st, vx, vy, what="its frames over the two numbers that tell its groups apart best",
                                 side=further.ranking(ranked),
                                 said=["Tell apart: of a group's frames, the share in cells where that group has the most frames; the "
                                       "mean over the groups, counted on stretches of the frames that the cells were not made from."])),
        ("6_surface_of_other_components", "6, over the components of other numbers",
         "The same again with the components of the numbers the sketch measures, in place of those of the contacts' distances.",
         "as above.",
         lambda: further.surface(d, st, vs=vs, best=score)),
    ]
    body = []
    for name, title, words, hint, make in todo:
        if only is not None and name not in only:
            continue
        t = time.perf_counter()
        svg, w, h = make()[:3]
        (out / f"{key}_{name}{tag}.svg").write_text(svg)
        print(f"  {key}_{name}{tag}.svg  {w:.0f} x {h:.0f}  {len(svg) // 1024} kB  {time.perf_counter() - t:.1f} s", flush=True)
        body.append(f"<h2>{title}</h2>\n<p>{words}</p>\n" + f'<p class="try">Try: {hint}</p>\n' + f'<div class="figure">{svg}</div>')
    lead = ("Sketches, not yet in the package, after the four of the first page. Each figure is one SVG file with a style sheet "
            f"and no script. The groups are {by}; the numbers are the ones the sketches measure themselves.")
    (out / f"{key}_further{tag}.html").write_text(PAGE.format(title=f"{d.name}: two more depictions of an ensemble", lead=lead, body="\n".join(body)))
    print(f"  {key}_further{tag}.html")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    np.seterr(invalid="ignore")
    where = stems(sys.argv[2:])
    for key, d, pose, _, _ in systems(sys.argv[2:]):
        if key in where:
            print(f"{key}: {d.n:,} frames")
            draw(key, d, pose, variables.load(d, where[key])[0], out)
    surfaces = ("6_surface", "6_surface_of_two_numbers", "6_surface_of_other_components")
    for a in sys.argv[2:]:
        key, _, places = a.partition("=")
        if key in ("sortase", "mdm2"):
            d, vs, pose = make_variables.ready(key, *(Path(p) for p in places.split(",")))
            print(f"{key}: {d.n:,} frames")
            draw(key, d, pose, vs, out, only=surfaces)
            if key == "mdm2":
                draw(key, d, pose, vs, out, st=views.find_states(d, window_ns=make_many.WINDOW_NS, opposed=True),
                     only=surfaces[:1], tag="_by_contacts", by="the states of the contacts")
