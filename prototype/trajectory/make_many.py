"""Draw the third round of sketches: python make_many.py <md dir> <work dir> <out dir> [system ...] [views=a,b,...]

<md dir> holds the three fetched sets as their manifests name them (``testdata/md`` of this repository). The
tables of prep.py are made once in <work dir> (13 to 17 minutes a system), the figures go to <out dir>. Nothing
is written beside this file. Systems: sortase, mdm2, trypsin (all three when none is named).

The files of the sets are data from elsewhere: run this with ``python -I``.
"""
import json
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent.parent / "src"), str(HERE)]
import many  # noqa: E402
import more  # noqa: E402
import own_readers  # noqa: E402
import prep  # noqa: E402
import topology  # noqa: E402
import views  # noqa: E402

WINDOW_NS = 10.0                 # the states: contacts compared over the 10 ns around a frame
VIEWS = ["timeline", "persistence", "distances", "states", "mobility", "energies", "surface", "changes", "switching",
         "playing", "film", "runs", "network", "order", "switches", "matrix"]


def sortase(md: Path, work: Path) -> dict:
    """Sortase A with a macrocyclic peptide of 12 residues, three runs of 2 µs: cut by the periodic box."""
    d = md / "sortase_smp01" / "trajectory"
    trajectories = [str(d / f"SMP01_replica{r}_2us_protein_100ps.xtc") for r in (1, 2, 3)]
    top = work / "sortase.pdb"                                 # the .gro holds the water too; the trajectories do not
    if not top.exists():
        topology.gro_to_pdb(str(d / "SMP01_replica1_final.gro"), str(top), own_readers.XTC(trajectories[0]).n_atoms)
    return dict(name="Sortase A with the macrocyclic peptide SMP01, 3 simulations of 2 µs", topology=str(top),
                trajectories=trajectories, every=10, surface=dict(across=0, up=3),
                tables=dict(ligand="B", smiles="", stride=2, partners=["A"], near=12.0, whole=True))


def mdm2(md: Path, work: Path) -> dict:
    """Mdm2 with the peptide PMI, the 20 trajectories the manifest names: fitted, and every frame's time is 0."""
    d = md / "mdm2_pmi"
    files = [f["file"] for f in json.load(open(d / "manifest.json"))["files"] if f["file"].endswith(".md.xtc")]
    return dict(name="Mdm2 with the peptide PMI, 20 simulations of 1 µs", topology=str(d / "trajectory" / "crystal.pdb"),
                trajectories=[str(d / f) for f in files], every=10, surface=dict(across=1, up=3),
                tables=dict(ligand="B", smiles="", stride=5, partners=["A"], near=12.0, step_ns=0.1))


def trypsin(md: Path, work: Path) -> dict:
    """Trypsin with benzamidine, 52 runs: fitted, the times count frames, and the ligand leaves and returns."""
    d = md / "trypsin_benzamidine" / "trajectory" / "long-trajs"
    return dict(name="Trypsin with benzamidine, 52 simulations, 100 µs", topology=str(d / "nowat_noCa.pdb"),
                trajectories=sorted(str(p) for p in d.glob("*.xtc")), every=20, surface=dict(across=1, up=0),
                mobility_of=1, more=["torsions", "book"],
                tables=dict(ligand="BEN", smiles="NC(=[NH2+])c1ccccc1", stride=10, near=12.0, step_ns=0.1))


SYSTEMS = {"sortase": sortase, "mdm2": mdm2, "trypsin": trypsin}


def draw(key: str, md: Path, work: Path, out: Path, wanted: "list | None") -> None:
    s = SYSTEMS[key](md, work)
    stem = str(work / key)
    if not Path(stem + ".npz").exists():
        prep.prepare(stem + ".npz", s["topology"], s["trajectories"], **s["tables"])
    d = views.load(stem, s["name"], s["topology"], s["trajectories"])
    st = views.find_states(d, window_ns=WINDOW_NS, opposed=True)
    print(f"{key}: {d.n:,} frames of {d.n_runs} trajectories, {len(d.rows())} contacts in a tenth of them or more; "
          f"{len(st.switches)} switches, {sum(n != 'other' for n in st.names)} states, {len(many.changes_of(d, st))} changes that last")

    def one_state() -> tuple:
        """The frames of one state, for a ligand that is not in its pocket in all of them."""
        if "mobility_of" not in s:
            return None, ""
        which = st.of_frame == s["mobility_of"]
        return which, f"{int(which.sum()):,} frames of {st.names[s['mobility_of']]}"

    def most_frequent() -> "tuple | None":
        count: dict = {}
        for _, _, a, b in many.changes_of(d, st):
            count[(a, b)] = count.get((a, b), 0) + 1
        return max(count, key=count.get) if count else None

    todo = {
        "timeline": lambda: views.timeline(d, st),
        "persistence": lambda: views.persistence(d),
        "distances": lambda: views.distances(d),
        "states": lambda: views.states(d, st),
        "mobility": lambda: views.mobility(d, s["every"], *one_state()),
        "energies": lambda: more.energies(d),
        "surface": lambda: more.surface(d, st, most=4, **s["surface"]),
        "changes": lambda: more.changes(d, st),
        "switching": lambda: more.switching([(d, st)], lasting=more.PATIENCE, pair=most_frequent(), most=5),
        "playing": lambda: more.playing(d, st),
        "film": lambda: more.film(d, st),
        "runs": lambda: many.runs(d, st),
        "network": lambda: many.network(d, st),
        "order": lambda: many.order(d, st),
        "switches": lambda: many.switches(d, st),
        "matrix": lambda: many.matrix(d, st),
        "torsions": lambda: more.torsions(d, st),
        "book": lambda: more.book(d, st),                      # goes through every frame once more
    }
    for view in wanted or VIEWS + s.get("more", []):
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
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    for key in [a for a in rest if a in SYSTEMS] or list(SYSTEMS):
        draw(key, md, work, out, wanted)
