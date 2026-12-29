"""What bindview itself spends per frame today, on the riboswitch trajectory: python stages.py <folder>

The folder holds model.pdb and sim1.npy (the frames as one array, which prototype/md_occupancy/convert_formats.py writes). The last step shows
that ``Ensemble`` refuses this complex: it superposes pockets by the protein backbone, and this pocket is RNA.
"""
import cProfile, pstats, resource, sys, time
from dataclasses import replace
import numpy as np
from bindview import Ensemble, read_structure
from bindview.structure import Atom, Structure
from bindview.distance_table import ligand_contacts

d = sys.argv[1]
SMILES = "NC(=[NH2+])NCCCCNC(N)=[NH2+]"
peak = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
t = time.perf_counter(); top = read_structure(f"{d}/model.pdb"); t_top = time.perf_counter() - t
xyz = np.load(f"{d}/sim1.npy", mmap_mode="r")
print(f"topology: {len(top.atoms)} atoms read in {t_top*1e3:.1f} ms; frames {xyz.shape}")

def with_coords(st: Structure, x: np.ndarray) -> Structure:
    rows = x.tolist()
    atoms = [replace(a, x=r[0], y=r[1], z=r[2]) for a, r in zip(st.atoms, rows)]
    return Structure(atoms=atoms, source=st.source, chem_comp_smiles=st.chem_comp_smiles, links=st.links)

frames = list(range(0, 4001, 40))            # 101 frames
t = time.perf_counter(); sts = [with_coords(top, np.asarray(xyz[i], dtype=float)) for i in frames]; t_st = (time.perf_counter() - t) / len(frames)
print(f"a Structure per frame (dataclasses.replace per atom): {t_st*1e3:.2f} ms/frame")
t = time.perf_counter(); tables = [ligand_contacts(s, "BGD", SMILES) for s in sts]; t_c = (time.perf_counter() - t) / len(frames)
print(f"ligand_contacts per frame: {t_c*1e3:.1f} ms/frame; rows per frame {np.mean([len(x) for x in tables]):.1f}")
pr = cProfile.Profile(); pr.enable(); [ligand_contacts(s, "BGD", SMILES) for s in sts[:20]]; pr.disable()
st = pstats.Stats(pr); st.sort_stats("cumulative")
import io; buf = io.StringIO(); pstats.Stats(pr, stream=buf).sort_stats("cumulative").print_stats(14); print("\n".join(l for l in buf.getvalue().splitlines() if "/" in l or "ncalls" in l)[:2600])
base = peak(); t = time.perf_counter()
ens = Ensemble.from_structures(sts, "BGD", SMILES, "distances", ensemble="101 frames")
t_e = time.perf_counter() - t
print(f"Ensemble.from_structures on {len(sts)} frames: {t_e:.1f} s ({t_e/len(sts)*1e3:.0f} ms/frame), +{peak()-base:.0f} MB; contacts {len(ens.contacts)}")
t = time.perf_counter(); svg = ens.consensus().render_svg(); print(f"consensus(): {time.perf_counter()-t:.2f} s")
