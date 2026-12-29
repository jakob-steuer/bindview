"""Write the first riboswitch trajectory in the other formats (scratch only), and the frames as .npy."""
import sys, warnings, time
warnings.filterwarnings("ignore")
import numpy as np
import MDAnalysis as mda
d = sys.argv[1]
u = mda.Universe(f"{d}/model.pdb", f"{d}/traj.simulation_1.0mus-4mus.dt1ns.xtc")
print("atoms", u.atoms.n_atoms, "frames", u.trajectory.n_frames, "dt", u.trajectory.dt, "box", u.trajectory.ts.dimensions)
for ext in ("dcd", "trr", "ncdf"):
    t = time.time()
    try:
        with mda.Writer(f"{d}/sim1.{ext}", u.atoms.n_atoms) as w:
            for ts in u.trajectory:
                w.write(u.atoms)
        print(ext, "written", round(time.time() - t, 1), "s")
    except Exception as e:
        print(ext, "FAILED", type(e).__name__, e)
t = time.time()
u.atoms.write(f"{d}/sim1_stride10.pdb", frames=u.trajectory[::10])
print("pdb (401 models) written", round(time.time() - t, 1), "s")
xyz = np.empty((u.trajectory.n_frames, u.atoms.n_atoms, 3), dtype=np.float32)
for i, ts in enumerate(u.trajectory):
    xyz[i] = ts.positions
np.save(f"{d}/sim1.npy", xyz)
print("npy", xyz.shape, xyz.dtype)
