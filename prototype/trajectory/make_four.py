"""The four depictions of four.py on an example, to look at and to point at:

    python -I make_four.py <out dir> [ribo=<data dir>,<tables dir>] [trypsin=<md dir>,<work dir>]

The systems and tables of make_poses.py; of the riboswitch the three simulations read as one system. The groups
of frames are the poses the ligand takes (``variables.poses``); any other sorting of the frames would do. For
each system the figures are written one a file, and all of them into one page, ``<key>_four.html``: a figure
answers the pointer where a browser shows it as a document or as part of a page.

The files of the sets are data from elsewhere: run this with ``python -I``.
"""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent.parent / "src"), str(HERE)]
import four  # noqa: E402
import more  # noqa: E402
import variables  # noqa: E402
from make_poses import systems  # noqa: E402

PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{title}</title>
<style>
body {{ font-family: Helvetica, Arial, sans-serif; color: #1f2933; margin: 28px; max-width: 1500px; }}
h1 {{ font-size: 20px; }} h2 {{ font-size: 16px; margin: 36px 0 4px; }}
p {{ font-size: 13px; line-height: 1.45; max-width: 900px; margin: 4px 0 10px; }}
p.try {{ color: #0b6e99; }}
div.figure {{ border: 1px solid #e4e7eb; padding: 6px; overflow-x: auto; }}
</style></head><body>
<h1>{title}</h1>
<p>{lead}</p>
{body}
</body></html>
"""


def draw(key: str, d, pose, every: int, out: Path) -> None:
    st = variables.poses(d, pose, free=True)
    leaves = "free" in st.names                               # then "all frames" is not one place
    first = st.of_frame == 0
    rmsd = variables.rmsd_to(pose.xyz.astype(float), pose.xyz[pose.frame].astype(float), pose.orders)
    by = f"the pose they are within {variables.WITHIN:g} Å of"
    todo = [
        ("1_movement", "1. The diagram of the frames, with how much the ligand moves",
         "The library's diagram of an ensemble as it is: a line is as strong as the share of the frames that make its contact. "
         "New is the halo on every atom of the ligand, as wide as the atom moves." +
         (" Over the frames of the first pose, since this ligand is not always in its pocket." if leaves else ""),
         "point at a residue.",
         lambda: four.movement(d, every, first if leaves else None, f"{int(first.sum()):,} frames of {st.names[0]}" if leaves else "")),
        ("2_rows", "2. Contact rows beside the diagram",
         "A row for each contact of the diagram: the share of the frames that make it, a strip against time, and how its "
         "distance is spread. The rows on top are the groups of frames, where there are any.",
         "point at a row, at a residue of the diagram or at one of its lines; click to keep it.",
         lambda: four.rows(d, st)),
        ("2_rows_by_number", "2, with a number in place of time",
         "The same rows against a number that is given for every frame, here the ligand's RMSD to the pose it takes most. "
         "Any number of the user's own would do; frames without an order have this or no strip at all.",
         "as above.",
         lambda: four.rows(d, st, order=rmsd, said="RMSD to the pose taken most", unit="Å", low=0.0,
                           high=float(np.ceil(np.percentile(rmsd, 99.5))))),
        ("3_groups", "3. A diagram for each group of frames",
         "The groups are whatever the frames were sorted into (clusters, states of a model, replicas); here the poses the "
         "ligand takes, the one sorting the sketch finds itself. Each group is drawn on a frame typical of it.",
         "point at a residue: it is kept in every diagram.",
         lambda: four.groups(d, st, by=by)),
        ("3_switch", "3, as one diagram",
         "The same groups in one figure: the diagram shows one group at a time.",
         "point at a group above the diagram; click to keep it.",
         lambda: four.switch(d, st)),
        ("4_played", "4. The diagram, played through the frames",
         "An animation inside the file. It needs frames in an order, of time or of a number.",
         "move the pointer along the strip to see any stretch; point at the word stop, or click it, to hold the film.",
         lambda: four.played(d, st)),
        ("4_stills", "4, for print",
         "Stills of the same, where a file cannot move.", "", lambda: more.film(d, st)),
    ]
    body = []
    for name, title, words, hint, make in todo:
        t = time.perf_counter()
        svg, w, h = make()[:3]
        (out / f"{key}_{name}.svg").write_text(svg)
        print(f"  {key}_{name}.svg  {w:.0f} x {h:.0f}  {len(svg) // 1024} kB  {time.perf_counter() - t:.1f} s", flush=True)
        body.append(f"<h2>{title}</h2>\n<p>{words}</p>\n" + (f'<p class="try">Try: {hint}</p>\n' if hint else "")
                    + f'<div class="figure">{svg}</div>')
    lead = ("Sketches, not yet in the package. Each figure is one SVG file with a style sheet and no script; what it does under "
            "the pointer it does in any browser, and as a picture in a document it is the figure as drawn.")
    (out / f"{key}_four.html").write_text(PAGE.format(title=f"{d.name}: four depictions of an ensemble", lead=lead, body="\n".join(body)))
    print(f"  {key}_four.html")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    np.seterr(invalid="ignore")
    for key, d, pose, _, every in systems(sys.argv[2:]):
        if key in ("ribo3", "trypsin"):
            print(f"{key}: {d.n:,} frames")
            draw(key, d, pose, every, out)
