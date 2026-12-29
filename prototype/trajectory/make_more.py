"""Draw the second round of sketches: python make_more.py <data dir> <out dir> [energy] [dynamics] [book] [torsions]

<data dir> and <out dir> are those of make.py: the three riboswitch trajectories beside md/model.pdb, the tables
of prep.py and the figures in <out dir>. Nothing is written beside this file.
"""
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import more  # noqa: E402
import prep  # noqa: E402
import views  # noqa: E402

BGD = "NC(=[NH2+])NCCCCNC(N)=[NH2+]"
SIMS = {"sim7": ("simulation 7", "traj.simulation_7.3mus-7mus.dt1ns.xtc"),
        "sim4": ("simulation 4", "traj.simulation_4.6mus-10mus.dt1ns.xtc"),
        "sim1": ("simulation 1", "traj.simulation_1.0mus-4mus.dt1ns.xtc")}

data, out = Path(sys.argv[1]), Path(sys.argv[2])
wanted = set(sys.argv[3:])
out.mkdir(parents=True, exist_ok=True)


def save(name: str, made: tuple) -> None:
    (out / f"{name}.svg").write_text(made[0])
    print(f"  {name}.svg  {made[1]:.0f} x {made[2]:.0f}")


def want(name: str) -> bool:
    return not wanted or name in wanted


d, st = {}, {}
for stem, (name, traj) in SIMS.items():
    if not (out / f"{stem}.npz").exists():
        prep.prepare(str(out / f"{stem}.npz"), str(data / "md" / "model.pdb"), str(data / "md" / traj), "BGD", BGD)
    d[stem] = views.load(str(out / stem), f"Riboswitch with a bis-guanidine, {name}", str(data / "md" / "model.pdb"),
                         str(data / "md" / traj))
    st[stem] = views.find_states(d[stem])

t = time.perf_counter()
if want("energy"):
    save("sim7_energies", more.energies(d["sim7"]))
    save("ribo_profile", more.profile([d["sim7"], d["sim4"], d["sim1"]], st["sim7"]))
    save("sim4_surface", more.surface(d["sim4"], st["sim4"]))
    save("sim7_surface", more.surface(d["sim7"], st["sim7"]))
if want("dynamics"):
    save("sim4_changes", more.changes(d["sim4"], st["sim4"]))
    save("ribo_switching", more.switching([(d["sim4"], st["sim4"]), (d["sim7"], st["sim7"])]))
    save("sim4_playing", more.playing(d["sim4"], st["sim4"]))             # the one that moves
    save("sim4_film", more.film(d["sim4"], st["sim4"]))
if want("book"):
    save("sim7_book", more.book(d["sim7"], st["sim7"]))
    save("sim7_book_energy", more.book(d["sim7"], st["sim7"], over="energy", panels="c"))
if want("torsions"):
    save("sim7_torsions", more.torsions(d["sim7"], st["sim7"]))
print(f"{time.perf_counter() - t:.1f} s")
