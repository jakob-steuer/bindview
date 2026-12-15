# Trajectories: reading them, and more ways to draw an ensemble

SKETCHES, not part of bindview: nothing here is tested or promised, and nothing in the package uses it.
Two questions were asked of them in December 2026: how bindview could read a trajectory frame by frame, and
what a figure can show of a trajectory that one structure does not.

## Reading

| file | what it is |
|---|---|
| `own_readers.py` | XTC, TRR, DCD and AMBER NetCDF (classic form) with NumPy alone: an index of the frames, then one frame at a time as an `(atoms, 3)` array in ångström |
| `bench.py`, `run.py` | one measurement in one fresh process (seconds, peak memory, a checksum of the coordinates), and three runs of each |
| `convert.py` | writes one XTC trajectory as DCD, TRR, NetCDF, a PDB file of every tenth frame and a `.npy` array (needs MDAnalysis) |
| `stages.py` | what bindview itself spends per frame today: a `Structure` per frame, the plain distance table, `Ensemble` |

`bench.py` runs in whichever environment has the library it measures (`mda_reader`, `mda_universe`,
`mdtraj_file`, `mdtraj_iterload`, `chemfiles`, `own`, `npy`, `bindview`); MDAnalysis, mdtraj and chemfiles are
not dependencies of bindview and are not installed with it.

    python run.py <python of an environment> results.jsonl own md.xtc
    python run.py <python of an environment> results.jsonl mda_reader md.xtc -- iter stride10

## Drawing

| file | what it is |
|---|---|
| `prep.py` | a trajectory as tables: which frame makes which contact (the plain distance table of every frame), and the distance of every contact in every frame |
| `views.py` | six figures from those tables: `timeline`, `persistence`, `distances`, `together`, `states`, `mobility` |
| `make.py` | draws them for the test systems |

    python make.py <data dir> <out dir>

`prep.prepare` takes three more things, each asked for: a ligand that is a chain (a peptide; `partners=["A"]`
names the chains it lies on, its contacts are those of `contact_table`, and a contact is then its kind and its two
residues), several trajectories of one system read as one (a list of files; a stay or a change of state ends where
its trajectory does), and `near=12.0`, which looks for contacts only among the residues within 12 Å of the ligand
in each frame (for a large system; on the riboswitch the tables are the same with and without it).

A diagram in a figure is the library's own (`Diagram.from_structure` with records that carry an occupancy);
what is around it is drawn here. The rules, as `views.py` states them where they are applied:

* a contact across frames is the library's rule for an ensemble (kind, residue, the ligand's atoms up to its symmetry);
* a figure holds the contacts made in a tenth of the frames or more;
* the frame that is drawn makes the contacts that most frames make and not the others (the rule of `prototype/md_occupancy`);
* contacts that are made and broken together (phi of 0.5 or more) are one switch, and the state of a frame is which
  switches are on. This needs many frames: 20 samples of a generative model gave 18 switches and no state;
* a ligand atom's halo is its spread over the frames after every frame's pocket is put on that of the drawn frame.

## A second round: free energy, changes of state, an open book

| file | what it is |
|---|---|
| `more.py` | eight more figures from the same tables: `energies`, `profile`, `surface`, `changes`, `switching`, `playing` (with `film`), `book`, `torsions` |
| `make_more.py` | draws them for the riboswitch trajectories |

    python make_more.py <data dir> <out dir>

Their rules, as `more.py` states them where they are applied:

* a free energy is counted: -kT ln of a share of the frames, in kT. It is one only where the frames sample the
  equilibrium, so every figure says how often its trajectory went there and back;
* a whisker is the 5th to 95th percentile over frames drawn again in ten blocks of consecutive frames;
* a change of state counts where the new state then lasts 10 frames (`changes`), and the frames around a change run
  from the last stay of 100 frames in the old state to the first in the new one (`switching`);
* a contact settles at the first frame from which it is made in 8 of the next 10 frames;
* `surface` takes the switch as one coordinate and, as the other, the contact outside it whose distance spreads most
  without following it; a basin is the cells whose steepest way up the counts ends on one top;
* `playing` is an animation inside the SVG file (SMIL, no script): the opacity of every line of the library's diagram
  follows the share of each hundredth of the trajectory that makes its contact. `film` is the same as still frames;
* `book` is `Diagram.book()` itself. Two things it cannot be told yet are told from outside, by wrapping three
  functions of `bindview.openbook.ligand` for the one call: a colouring by numbers of our own (the share of the
  frames in which a residue is within 4.5 Å of the ligand), and something more to draw in panel c (the ligand of
  every 50th frame, or where its atoms are as a free energy);
* `torsions` takes a bond as one the ligand can turn about if it is in no ring and has a heavy atom at both ends.

## Data

Neither is in the repository.

* The riboswitch trajectories: `testdata/md/riboswitch_bisguanidine/manifest.json` names them, with their source
  (MIT), sizes and checksums; the topology is `testdata/nucleic/riboswitch_bisguanidine/model.pdb`. `make.py`
  expects them as `<data dir>/md/model.pdb` and `<data dir>/md/traj.simulation_N....xtc`.
* 20 samples of BioEmu 2 for adenylate kinase with AP5A, as BioEmu 2 writes them (`topology.cif`, `samples.xtc`),
  in `<data dir>/bioemu/ake_1ake/`. A trimmed copy of the same samples as models of one PDB file is
  `testdata/ensemble_bioemu2`.
