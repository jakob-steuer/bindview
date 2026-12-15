"""One measurement in one fresh process: python bench.py <route> <test> <trajectory> [topology]

Prints one JSON line: seconds for the test (after the imports), the peak memory of the process after the
imports and at the end, the number of frames seen and a checksum of the coordinates (in angstrom).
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
if route.startswith("mda"):
    import MDAnalysis as mda
    from MDAnalysis.coordinates.core import reader as mda_reader
elif route.startswith("mdtraj"):
    import mdtraj as md
elif route.startswith("chemfiles"):
    import chemfiles
elif route.startswith("own"):
    sys.path.insert(0, sys.argv[0].rsplit("/", 1)[0])
    import own_readers
elif route == "bindview":
    from bindview import read_models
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
elif route == "mdtraj_file":                      # the format's own file class, 100 frames at a time
    scale = 10.0 if traj.rsplit(".", 1)[-1] in ("xtc", "trr") else 1.0
    with md.open(traj) as f:
        if test == "frame3000":
            f.seek(3000)
            see(f.read(n_frames=1)[0][0] * scale)
        elif test == "load":
            xyz = f.read()[0] * scale
            n, total = len(xyz), float(xyz.astype(np.float64).sum())
        else:
            kw = {"stride": 10} if test == "stride10" else {}
            if test == "sel":
                kw["atom_indices"] = SEL
            while True:
                xyz = f.read(n_frames=100, **kw)[0]
                if not len(xyz):
                    break
                for x in xyz:
                    see(x * scale)
elif route == "mdtraj_iterload":
    kw = {"stride": 10} if test == "stride10" else {}
    if test == "sel":
        kw["atom_indices"] = SEL
    if test == "load":
        t = md.load(traj, top=top)
        n, total = t.n_frames, float(t.xyz.astype(np.float64).sum()) * 10
    elif test == "frame3000":
        see(md.load_frame(traj, 3000, top=top).xyz[0] * 10)
    else:
        for chunk in md.iterload(traj, top=top, chunk=100, **kw):
            for x in chunk.xyz:
                see(x * 10)
elif route == "chemfiles":
    t = chemfiles.Trajectory(traj)
    if top:
        t.set_topology(top)
    steps = range(t.nsteps)
    if test == "stride10":
        steps = range(0, t.nsteps, 10)
    if test == "frame3000":
        steps = [3000]
    if test == "load":
        allxyz = np.array([t.read_step(i).positions.copy() for i in steps])
        n, total = len(allxyz), float(allxyz.astype(np.float64).sum())
    else:
        for i in steps:
            x = t.read_step(i).positions
            see(x[SEL] if test == "sel" else x)
elif route == "own":
    r = own_readers.open_trajectory(traj)
    if test == "iter":
        for x in r.frames():
            see(x)
    elif test == "stride10":
        for x in r.frames(stride=10):
            see(x)
    elif test == "frame3000":
        see(r.frame(3000))
    elif test == "sel":
        for x in r.frames(atoms=SEL):
            see(x)
    elif test == "load":
        allxyz = np.array(list(r.frames()))
        n, total = len(allxyz), float(allxyz.astype(np.float64).sum())
elif route == "npy":
    a = np.load(traj, mmap_mode="r")
    which = {"iter": slice(None), "stride10": slice(None, None, 10), "frame3000": slice(3000, 3001), "sel": slice(None),
             "load": slice(None)}[test]
    if test == "load":
        allxyz = np.array(a)
        n, total = len(allxyz), float(allxyz.astype(np.float64).sum())
    else:
        for x in a[which]:
            see(x[SEL] if test == "sel" else x)
elif route == "bindview":
    models = read_models(traj)
    for m in models:
        see(m.coords)
seconds = time.perf_counter() - t0
print(json.dumps({"route": route, "test": test, "file": traj.rsplit("/", 1)[-1], "seconds": round(seconds, 4),
                  "import_s": round(t_import, 3), "mb_after_import": round(base, 1), "mb_peak": round(peak(), 1),
                  "frames": n, "checksum": round(total, 1)}))
