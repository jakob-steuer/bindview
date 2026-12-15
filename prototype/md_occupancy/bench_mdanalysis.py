"""One measurement of MDAnalysis as a reader of trajectories, in one fresh process:

    python bench_mdanalysis.py <mda_universe|mda_reader> <test> <trajectory> [topology]

The same measurement as prototype/trajectory/bench.py makes of the other readers, and its JSON line; it is here
because this folder is the one sketch that may import MDAnalysis (tests/test_licence_boundary.py).
Tests: iter (every frame), stride10, frame3000 (that frame alone), sel (60 atoms of every frame), load (all in memory).
"""
import json, resource, sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np

route, test, traj = sys.argv[1:4]
top = sys.argv[4] if len(sys.argv) > 4 else None
SEL = np.arange(1100, 1160)                      # 60 atoms: stands for a ligand and its pocket


def peak() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6      # MB on macOS (bytes there)


t_import = time.perf_counter()
import MDAnalysis as mda
from MDAnalysis.coordinates.core import reader as mda_reader
t_import = time.perf_counter() - t_import
base = peak()
n, total = 0, 0.0
t0 = time.perf_counter()


def see(x) -> None:
    global n, total
    n += 1
    total += float(np.asarray(x, dtype=np.float64).sum())


if route in ("mda_universe", "mda_reader"):
    if route == "mda_universe":
        r = mda.Universe(top, traj).trajectory
    else:
        r = mda_reader(traj)
    if test == "iter":
        for ts in r:
            see(ts.positions)
    elif test == "stride10":
        for ts in r[::10]:
            see(ts.positions)
    elif test == "frame3000":
        see(r[3000].positions)
    elif test == "sel":
        for ts in r:
            see(ts.positions[SEL])
    elif test == "load":
        allxyz = np.array([ts.positions.copy() for ts in r])
        n, total = len(allxyz), float(allxyz.astype(np.float64).sum())
seconds = time.perf_counter() - t0
print(json.dumps({"route": route, "test": test, "file": traj.rsplit("/", 1)[-1], "seconds": round(seconds, 4),
                  "import_s": round(t_import, 3), "mb_after_import": round(base, 1), "mb_peak": round(peak(), 1),
                  "frames": n, "checksum": round(total, 1)}))
