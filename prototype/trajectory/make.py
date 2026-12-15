"""Draw the sketches for the test systems: python make.py <data dir> <out dir> [sim7] [sim4] [ake]

<data dir> holds md/model.pdb with the three riboswitch trajectories beside it, and bioemu/ake_1ake/ with
topology.cif and samples.xtc (README.md says where they come from). The tables of prep.py and the figures
go to <out dir>; nothing is written beside this file.
"""
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prep  # noqa: E402
import views  # noqa: E402

BGD = "NC(=[NH2+])NCCCCNC(N)=[NH2+]"
AP5A = ("Nc1ncnc2n(cnc12)[C@@H]3O[C@H](COP(O)(=O)OP(O)(=O)OP(O)(=O)OP(O)(=O)OP(O)(=O)OC[C@H]4O[C@H]([C@H](O)"
        "[C@@H]4O)n5cnc6c(N)ncnc56)[C@@H](O)[C@H]3O")

data, out = Path(sys.argv[1]), Path(sys.argv[2])
wanted = set(sys.argv[3:])
out.mkdir(parents=True, exist_ok=True)


def save(name: str, made: tuple) -> None:
    svg, w, h = made
    (out / f"{name}.svg").write_text(svg)
    print(f"  {name}.svg  {w:.0f} x {h:.0f}")


def want(name: str) -> bool:
    return not wanted or name in wanted


def table(stem: str, topology: Path, trajectory: Path, ligand: str, smiles: str) -> str:
    """The tables of one system, made once."""
    if not (out / f"{stem}.npz").exists():
        prep.prepare(str(out / f"{stem}.npz"), str(topology), str(trajectory), ligand, smiles)
    return str(out / stem)


SIMS = {"sim7": ("Riboswitch with a bis-guanidine, MD 3 to 7 µs", "traj.simulation_7.3mus-7mus.dt1ns.xtc"),
        "sim4": ("Riboswitch with a bis-guanidine, MD 6 to 10 µs", "traj.simulation_4.6mus-10mus.dt1ns.xtc")}
for stem, (name, traj) in SIMS.items():
    if not want(stem):
        continue
    t = time.perf_counter()
    d = views.load(table(stem, data / "md" / "model.pdb", data / "md" / traj, "BGD", BGD), name,
                   str(data / "md" / "model.pdb"), str(data / "md" / traj))
    st = views.find_states(d)
    print(stem, d.made.shape, "switches", [[d.label(k) for k in g] for g in st.switches], [f"{s:.3f}" for s in st.share])
    save(f"{stem}_timeline", views.timeline(d, st))
    save(f"{stem}_persistence", views.persistence(d))
    save(f"{stem}_distances", views.distances(d))
    save(f"{stem}_together", views.together(d))
    save(f"{stem}_states", views.states(d, st))
    save(f"{stem}_mobility", views.mobility(d))
    print(f"  {time.perf_counter() - t:.1f} s")

if want("ake"):
    ake = data / "bioemu" / "ake_1ake"
    d = views.load(table("ake", ake / "topology.cif", ake / "samples.xtc", "AP5", AP5A),
                   "Adenylate kinase with AP5A, 20 samples of BioEmu 2", str(ake / "topology.cif"), str(ake / "samples.xtc"),
                   ordered=False, of="samples")
    st = views.find_states(d)
    print("ake", d.made.shape, "switches", [[d.label(k) for k in g] for g in st.switches], [f"{s:.3f}" for s in st.share])
    save("ake_together", views.together(d, low=0.2, high=0.8, by_residue=True))
    save("ake_mobility", views.mobility(d))
