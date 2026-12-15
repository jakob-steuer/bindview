# Trajectories: reading them, and more ways to draw an ensemble

SKETCHES, not part of bindview: nothing here is tested or promised, and nothing in the package uses it.
Two questions were asked of them in December 2026: how bindview could read a trajectory frame by frame, and
what a figure can show of a trajectory that one structure does not.

## Reading

| file | what it is |
|---|---|
| `own_readers.py` | XTC, TRR, DCD and AMBER NetCDF (classic form) with NumPy alone: an index of the frames, then one frame at a time as an `(atoms, 3)` array in ångström |
| `bench.py`, `run.py` | one measurement in one fresh process (seconds, peak memory, a checksum of the coordinates), and three runs of each |
| `topology.py` | a GROMACS `.gro` file written as a PDB file that bindview reads: chains from the ends of the chains, the PDB's names for the atoms |
| `stages.py` | what bindview itself spends per frame today: a `Structure` per frame, the plain distance table, `Ensemble` |

Two files that need MDAnalysis are in `prototype/md_occupancy`, the one sketch that may import it
(`tests/test_licence_boundary.py`): `bench_mdanalysis.py`, the same measurement of MDAnalysis as a reader, and
`convert_formats.py`, which writes one XTC trajectory as DCD, TRR, NetCDF, a PDB file of every tenth frame and a
`.npy` array.

`run.py` runs in whichever environment has the library it measures (`mda_reader`, `mda_universe`,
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
* a change of state counts where the new state then lasts 10 ns (`changes`), and the frames around a change run
  from the last stay of 100 ns in the old state to the first in the new one (`switching`);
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

## A third round: other complexes, many states

The views above were made on one RNA with one ligand that binds once. Here they are tried on a peptide on a
protein and on a small ligand that leaves and returns, in several trajectories read as one.

| file | what it is |
|---|---|
| `many.py` | five figures for trajectories that go between several states many times: `runs`, `network`, `matrix`, `order`, `switches` |
| `make_many.py` | makes the tables of the three sets below and draws every view on them |

    python -I make_many.py <testdata/md> <work dir> <out dir> [sortase] [mdm2] [trypsin] [views=states,switches]

What had to change for them, each asked for and none the default:

* **a trajectory that a periodic box has cut** (`prepare(whole=True)`, `prep.Whole`): every chain is followed along
  its backbone, every atom put beside its residue's backbone atom, every other molecule put in the image that lies
  nearest the largest chain. A trajectory whose frames were fitted on the protein when it was written must be read
  as it is, since a box vector no longer leads to an image there: `prep.fitted` tells the two apart, and `prepare`
  refuses the one. Of the three sets below one is cut and two are fitted;
* **a frame every 100 or 500 ps**: contacts then come and go from frame to frame, and no two are alike frame by
  frame, so the rule for states finds none. `find_states(window_ns=10)` compares the share of the 10 ns around a
  frame that makes each contact, and a switch is on where that share is nearer its upper than its lower level.
  The number of switches depends on the window (4 at 5 and 10 ns, 7 at 20 ns on one set);
* **a contact that comes instead of another** (`find_states(opposed=True)`): it belongs to the other's switch;
* **several switches**: the states multiply (five switches, eleven states). `switches` draws each switch on its
  own, which is the figure that still reads; `matrix` counts the changes from state to state, `network` draws
  them as arrows (readable to about six states), `runs` shows the state of every trajectory against time, and
  `order` tells over all changes from one state to another which contact settles first;
* **a ligand that is a chain**: `mobility` draws one halo for each of its residues; `states` wraps its diagrams
  into rows and draws the eight largest states; `surface(across=, up=)` takes two switches as its two edges;
* **no contact that most frames make**: the frame "that makes the contacts most frames make" then makes none. It
  is replaced by a frame that makes as many of the contacts drawn as frames usually do, and the most common ones.

### How steady the states are, how far the energies go

`check_many.py` finds the states of the three sets again with another window, other thresholds, frames further
apart and part of the trajectories, and takes the free energies of the figures from two halves of the
trajectories. Nothing is drawn.

    python -I check_many.py <testdata/md> <work dir> [sortase] [mdm2] [trypsin]

| | trypsin | Mdm2 | sortase |
|---|---|---|---|
| states of the figures (window of 10 ns) | 3 | 6 | 11 |
| window of 2, 5, 20, 50 ns | 3, 3, 3, 3 | 6, 6, 15, 16 | 5, 8, 11, 11 |
| contacts alike by 0.4, 0.6, 0.7 instead of 0.5 | 3, 3, 3 | 16, 6, 4 | 11, 5, 2 |
| contacts made in 5 to 95 %, in 20 to 80 % of the frames instead of 10 to 90 % | 6, 2 | 18, 2 | 14, 4 |
| half of the trajectories (sortase: each alone) | 3 and 2 | 11 and 10, of other switches | 4, 12, 15 |
| a state's free energy, 5 to 95 % of trajectories drawn again | within 0.4 kT | 1 kT and more | a state entered once |
| the surface from two halves, cells up to 4 kT | 0.3 to 0.6 kT apart | 0.5 to 2.7 kT | 1.4 to 1.7 kT |
| a contact's free energy from two halves (rms) | 0.4 kT | 1.0 kT | 1.9 kT |

The states hold where they are few, far apart and entered often (trypsin), and follow the settings elsewhere:
on the two peptides a figure of states shows the rule as much as the simulation. An error from the frames says
nothing of a bias in them: the share of trypsin's frames with the ligand in the pocket gives a standard free
energy of binding of -3.1 kcal/mol within 0.2, the same from either half of the trajectories, where the
experiment gives -6.2 (Buch et al. 2011, who got -5.2 from a Markov model of short trajectories). 44 of the 52
trajectories begin with the ligand more than 10 Å from the pocket. The ligand passes from within 2 Å of the
middle of that state to more than 20 Å away 11 times in 100 µs; from the pose in the pocket itself it never
leaves (the next section). And the state without any of the switching contacts is not the free ligand alone: in
22 % of its frames the ligand is within 20 Å of the pocket.

## A fourth round: variables, and states from them

A variable is one number for every frame. `variables.py` measures those that bindview can measure itself, about
the ligand and its site, in one more reading of the trajectory (4.5 to 11 minutes for the three sets), and
draws from them; a view takes any such column, wherever it comes from.

| variable | how |
|---|---|
| distance of the ligand from where it mostly is | between the middle of its heavy atoms and that of the pose taken most often; drawn up to 20 Å |
| distance from that pose (RMSD) | the frames put on each other by the protein alone (Cα); a small molecule's heavy atoms, the least over the orders of its atoms that leave it as it is; a peptide's backbone |
| buried share of the ligand's surface | `bindview.exposure.ligand_burial`, as the library has it for one structure |
| share of that pose's contacts | of the contacts that half or more of the frames within 2 Å of the pose make |
| contacts made; H-bonds and salt bridges made | counted in the tables |
| the pocket against its own shape in that pose (RMSD) | the heavy atoms of the residues drawn, put on each other first |
| a peptide's radius of gyration and helical share | from its own atoms |

The pose taken most often is the frame with the most others within 2 Å of it; a structure given from outside
(a crystal structure) would take its place.

| view | what it is |
|---|---|
| `against_time` | a row for each variable: the median of every stretch of time as a line, its 10th to 90th percentile as a band, and how the values are spread over all frames |
| `surface` | −ln of the share of the frames over two variables, a diagram for each well. A cell that under ten frames fill, or one trajectory alone, is grey; each well says how many times it is reached and left, and that its depth is no free energy where one of the two is never |
| `wells` | the wells of that surface as states: cells from the fullest down, a well of its own where its top is 1 kT or more above the cell at which it meets a fuller one |
| `poses` | states by pose, with no variable chosen: the pose with the most frames within 2 Å, then of the frames left again (Daura et al. 1999) |

The states of either kind go into the views of states as they are (`views.states`, `many.matrix`, `many.runs`,
the ribbon of `views.timeline`).

    python -I make_variables.py <testdata/md> <work dir> <out dir> [sortase] [mdm2] [trypsin]
    python -I check_variables.py <testdata/md> <work dir> [sortase] [mdm2] [trypsin]

Number of states (the states of the contacts: `check_many.py`, above):

| | trypsin | Mdm2 | sortase |
|---|---|---|---|
| contacts, as drawn; over all settings tried | 3; 2 to 6 | 6; 2 to 18 | 11; 1 to 15 |
| wells, as drawn (trypsin: distance × buried share; the peptides: RMSD × buried share) | 3 | 2 | 2 |
| cells half, twice as wide | 4, 2 | 3, 2 | 2, 2 |
| a rise of 0.5, 2 kT between wells | 5, 3 | 3, 1 | 2, 2 |
| half of the trajectories (sortase: each alone) | 4 and 4 | 3 and 2 | 2, 1, 1 |
| another two variables | 4 | 2 | 2 |
| poses within 2 Å, and the share of the frames in them | 4, 46 % | 4, 9 % | 7, 82 % |
| within 1.5, 3, 4 Å | 4, 4, 3 | 0, 10, 12 | 8, 5, 2 |
| half of the trajectories: the frames sorted alike by | 0.97, 0.95 | 0.47, 0.51 | 0.56, 0.64, 0.51 |

What the three sets say:

- Trypsin. The surface has the free ligand, a place half in the pocket (3.8 Å from the pose, 90 % buried) and
  the pose itself. The pose is reached 19 times from 20 Å or more away and never left: binding goes one way in
  these trajectories, which is why counting bound frames gives no free energy of binding. The states of the
  contacts had the pose and the place beside it as one state, and 330 of its 368 changes had one the other way.
  The states by pose are the steadiest of the three kinds here. The pocket's own shape differs in five
  trajectories (15, 19, 29, 30, 31: a median of 2.0 to 2.7 Å from its shape in the pose, 1.1 to 1.9 Å in the
  others), which no contact of the ligand shows.
- Sortase. One pose in 88 % of the frames and one departure, in the first trajectory, that does not return. The
  eleven states of the contacts lie within that one pose (the two sort the frames alike by 0.06).
- Mdm2. No pose holds more than 3 % of the frames, so the distance from one pose is at its cap in a third of
  them and the wells say little more than "near that pose or not". A peptide that takes many poses needs a
  description that one reference pose does not give.
- The count of contacts or of H-bonds, a peptide's radius of gyration and its helical share do not tell the
  states of the wells apart on the peptides (0 to 17 % of their spread lies between the states); distance and
  RMSD do (83 to 93 % on trypsin and sortase), and the buried share on trypsin (92 %).

## A fifth round: states by pose first, for a small molecule

For a small molecule the states are its poses (`variables.poses`, with `free=True` the frames in which it makes
no contact as a state of their own), and the views of states take them as they are. `make_poses.py` draws them
for the two small molecules here, trypsin's benzamidine in 52 trajectories and the riboswitch's bis-guanidine in
three, each of the three alone and the three read as one system, so that a pose is the same pose in all of them.

    python -I make_poses.py <out dir> [trypsin=<testdata/md>,<work dir>] [ribo=<data dir>,<tables dir>] [views=book]
    python -I check_poses.py [trypsin=<testdata/md>,<work dir>] [ribo=<data dir>,<tables dir>]

| view | with states by pose |
|---|---|
| `views.states`, `views.timeline`, `many.matrix`, `many.network`, `many.runs`, `many.order`, `more.film`, `more.playing` | as they are |
| `more.switching` | the changes into the first pose: what happens when the ligand binds |
| `views.mobility` | over the frames of the first pose, not over a trajectory that holds several |
| `more.book` | the frames of the poses in the colours of the states; `leave` keeps those of no pose out of the pocket |
| `many.switches`, `more.surface`, `more.profile` | not drawn: they are about the contacts that switch. `variables.surface` is the surface |

Number of poses, and by how much the frames are sorted as in the drawing (1 the same, 0 chance):

| | trypsin | riboswitch, three as one | simulation 7 | 4 | 1 |
|---|---|---|---|---|---|
| as drawn: within 2 Å, a pose 2 % of the frames or more | 4 | 3 | 2 | 4 | 2 |
| within 1.5 Å | 4, 0.95 | 4, 0.84 | 3, 0.88 | 5, 0.77 | 5, 0.70 |
| within 3 Å | 4, 0.79 | 3, 0.66 | 2, 0.96 | 2, 0.86 | 3, 0.42 |
| within 4 Å | 3, 0.68 | 1, 0.01 | 1, 0.01 | 2, 0.27 | 1, 0.01 |
| a pose 1 %, 5 % of the frames or more | 5, 2 | 4, 2 | 2, 2 | 4, 2 | 3, 2 |
| looked for among 1500, 6000 frames | 0.99, 0.98 | 0.98, 0.99 | 0.99, 1.00 | 0.98, 0.99 | 0.92, 0.92 |
| every other trajectory (of one: its halves) | 4 and 3; 0.98, 0.98 | 3 and 4; 0.98, 0.93 | 2 and 1; 0.97, 0.60 | 2 and 4; 0.90, 0.98 | 2 and 2; 0.93, 0.90 |
| the states of the contacts sort the frames alike by | 0.54 | 0.78 | 0.96 | 0.72 | 0.00 |

- The distance within which a frame is of a pose is the one setting that matters. The poses of the bis-guanidine
  are 3 to 5 Å from each other, so at 4 Å they are one. At 1.5 Å the frames are sorted as in the drawing by 0.70
  to 0.95, at 3 Å by 0.42 to 0.96.
- Trypsin: four poses, the free ligand (33 %) and 20 % of the frames in contact with the protein in no pose. The
  first pose is reached 19 times and never left; the other three are reached and left about as often (48 and
  42, 11 and 9, 43 and 40 times). In the open book the poses lie in a row, 4.5, 7.1 and 8.8 Å from the first.
  In the five bindings drawn the salt bridge to Asp171 and the H-bonds to Ser172 and Gly196 settle together.
- The riboswitch as one system: the three simulations have their first pose in common; two of them go on to a
  second, 4.9 Å from it, with both guanidines held, and stay; simulation 1 begins in a third, for 0.3 µs.
  Simulation 1, in which the contacts that switch gave one state, has two poses of its own: the salt bridge to
  A8(A) is what tells them apart.
- Left as they are: the pose is one of the trajectory's own frames, a structure from outside cannot yet take
  its place; `views.mobility` does not know the orders of atoms that leave a molecule as it is, so the ring of
  benzamidine, which turns over, seems to move more than it does; the open book of trypsin takes eight minutes.

## A sixth round: what the views come down to

The package should offer a few general depictions and what a figure can do under the pointer, not a view for
every analysis; an analysis is the user's own, from the table of contacts. `four.py` is that selection, each
figure one SVG file with a style sheet and no script, as `bindview.interactive` does it in the package:

| | depiction | takes in | under the pointer |
|---|---|---|---|
| 1 | `movement`: the diagram of the frames, a halo on every ligand atom for how much it moves | `views.mobility` | a residue keeps itself and its contacts |
| 2 | `rows`: beside the diagram a row for each contact: its share, a strip against time or against a number given for every frame, the spread of its distance | `views.timeline`, `persistence`, `distances`, `more.energies` | a row keeps its contact, a contact or a residue its rows; a click holds it |
| 3 | `groups`: a diagram for each group of frames, the groups given or the poses; `switch`: the same as one diagram | `views.states`, the wells of a surface | a residue is kept in every diagram; a group shows its shares in the one diagram |
| 4 | `played`: the diagram played through the frames; `more.film` its stills | `more.playing`, `more.switching` for one change | the strip shows the stretch pointed at; "stop" holds the film |

    python -I make_four.py <out dir> [ribo=<data dir>,<tables dir>] [trypsin=<testdata/md>,<work dir>]

writes the figures and a page that holds them (`<key>_four.html`), to be opened in a browser. Tried in
Chromium, on the riboswitch and on trypsin with benzamidine: every rule of the table does what it says, the
hold by a click too. Not tried in Firefox or Safari. A residue answers anywhere in its box where the browser
knows `pointer-events: bounding-box`, elsewhere on its lines and its name. In `rows` every line of a contact
has an unseen wide line over it, drawn after the residues (`reachable`): a thin dashed line is hard to point
at, and a residue's box lies over many of them.

What a style sheet cannot do: remember more than the one thing that has the focus, so two rows cannot be held
at once and a held group is let go by the next click; and the film has a stop, but no step and no speed.

Not in the selection, and drawn from the table by whoever needs them: the free energies and the surface, the
changes between states counted, as a network and in their order, the switches, variables against time, the
wells, and every rule for what a state is but the poses.

## A seventh round: the word on the four, and three more

The user on the four (2026-12-15): 1 good; 2 against time good (against a number: not said); 3 as one diagram
good, a diagram for each group perhaps for print; 4 good, the film and the stills. Asked for besides: the
changes between states as a network, the histogram or free energy over the two dimensions that work best, and
perhaps a PCA of the descriptors. `further.py` has them, again one SVG each with a style sheet and no script:

| | depiction | under the pointer |
|---|---|---|
| 5 | `network`: the groups as discs, the changes between them as arrows (`many.network`), and the table of the changes | a group keeps its changes and shows its diagram; an arrow or a line of the table keeps that change |
| 6 | `over`: the frames over two numbers, −ln of their share in each cell, and how each group is spread along each number; `best_two` picks the numbers | a group, by its name or its mark, keeps the cells where most frames are its own and shows its diagram |
| 7 | `over_components`: the same over the two first principal components of some numbers, and what the components are made of | as 6 |

    python -I make_further.py <out dir> [ribo=<data dir>,<tables dir>] [trypsin=<testdata/md>,<work dir>]

writes them and a page, `<key>_further.html`. Tried in Chromium: all of them on the riboswitch, alone and in
the page, and the network on trypsin; not in Firefox or Safari.

**Which two numbers work best** is answered for the groups at hand (`apart`): of a group's frames, the share
that lie in a cell where that group has the most frames, the mean over the groups. The owner of a cell is
taken from every second of twenty stretches of the frames and the share counted on the stretches between, so a
cell that a few frames fill does not count for a pair. With the poses as groups this is in part a circle: the
RMSD to the first pose is one of the numbers, and it is what the first pose is made from.

| | best two numbers | the next pairs | PCA of the 7 numbers | PCA of the contacts' distances |
|---|---|---|---|---|
| riboswitch, 3 simulations | 96 %: RMSD to the pose, buried share | 95, 94, 94 %; the worst pair 53 % | 83 % (85 % of the variance) | 91 % (46 %) |
| trypsin, 52 trajectories | 94 %: distance from its place, H-bonds and salt bridges | 92, 91, 90 %; the worst pair 42 % | 72 % (87 %) | 94 % (91 %) |

- Several pairs are within two points of the best: which pair is drawn is not a finding.
- The components of the seven numbers tell the poses apart worse than two of the numbers do. The numbers go
  together (the first component has 66 and 73 % of the variance), and what they share is how far the ligand
  is from its place, not which pose it is in.
- The components of the contacts' distances (`distances`: one number for each contact of the diagram, which
  the tables hold anyway) do nearly as well as the best two numbers, need no choice and no further reading of
  the trajectory, and their weights name contacts.
- A depth is drawn as before: a cell with under ten frames, or of five trajectories or more with one alone,
  is grey, and the note says when a depth is a free energy.

Changed in `four.py` on the way: what is under the pointer now takes the place of what was clicked, and the
clicked comes back after it (`chosen`); in `switch` a group kept by a click and another under the pointer had
shown both their bars. Of the fourteen figures of the sixth round the two of `switch` differ, the rest are
the same files.

## An eighth round: the contacts' distances on two peptides

After the seventh round the contacts' distances looked like the descriptor for every system. Tried on the two
sets with a peptide (`make_further.py ... sortase=... mdm2=...` draws the surfaces, `check_further.py` counts):

| | groups | best two numbers | PCA of the 9 numbers | PCA of the contacts' distances |
|---|---|---|---|---|
| sortase A, macrocyclic peptide | 7 poses of the backbone, 82 % of the frames | 50 %: RMSD to the pose, buried share | 29 % | 22 % |
| Mdm2, peptide PMI | 4 poses, 9 % of the frames | 43 %: RMSD to the pose, contacts made | 34 % | 19 % |
| Mdm2, peptide PMI | 6 states of the contacts | 41 %: distance from its place, RMSD to the pose | | 65 % |

- On neither peptide do two axes of any kind tell the poses apart, and the components of the contacts'
  distances do it worst. What held on the two small molecules (91 and 94 %) does not carry over.
- It is not the columns: with every contact that 2 % of the frames make (59 and 155 in place of 27 and 22)
  the count stays where it is. It is not the principal components either: their time-lagged kin (10 ns) do no
  better on sortase and worse on Mdm2.
- On sortase it is in part the two axes: by another count (nearest group mean) the same distances give 40 %
  on two axes, 55 on four and about 60 on eight and more.
- And it is what a state is. Sortase's first component (45 % of the variance) sets the one departure apart
  from all else; the other six poses lie on each other: backbones that differ, with contacts that two
  components do not tell apart. Mdm2's peptide has no pose it comes back to, so poses are no groups to tell apart there; with
  the states of the contacts as groups the count is 65 %, but those are made of the same contacts.
- The count moves by a few points with the size of a cell (19 % in the figure, 24 % in the check, for Mdm2).

So: the contacts' distances are the descriptor every system has, and their components are a map that can
always be drawn and read by contact. That the map tells states apart is shown for a small molecule with a few
poses, and not for a peptide; there the open question is still what a state is.

## Decided: the axes of the surface

The user, 2026-12-15: the two first components of the contacts' distances are the axes of the surface where
none are given, with no claim that they tell states apart. `further.surface(d, st)` is that figure;
`surface(d, st, vx, vy)` takes two numbers of one's own in their place, and `surface(d, st, vs=...)` the
components of other numbers. The page of `make_further.py` now has two depictions, 5 (the network) and 6 (the
surface, then its two other forms); the figures are the files of the rounds before under new names
(`*_6_surface.svg` was `*_7_over_components_of_contacts.svg`).

Where the depictions stand:

| | depiction | the user's word |
|---|---|---|
| 1 | the diagram of the frames, with how much the ligand moves | good |
| 2 | contact rows beside the diagram, against time | good; against a number in place of time: not said |
| 3 | one diagram that shows a group at a time | good; a diagram for each group: perhaps for print |
| 4 | the diagram played through the frames, and its stills | good |
| 5 | the changes between the groups, as a network | asked for; shown, not yet answered |
| 6 | the frames over two axes | asked for; the default axes decided, the rest shown and not yet answered |

Not decided: what a state is for a peptide; whether the components of other numbers stay as a form of 6.
Nothing of this is in `src/bindview`.

## Data

None of it is in the repository.

* Three sets fetched for the third round, each with a manifest that names source, licence (CC BY 4.0, all three),
  files, sizes and checksums: `testdata/md/sortase_smp01` (sortase A with a macrocyclic peptide, 3 × 2 µs),
  `testdata/md/mdm2_pmi` (Mdm2 with the peptide PMI, 20 of 481 trajectories of 1 µs, and how they were chosen)
  and `testdata/md/trypsin_benzamidine` (52 trajectories, 100 µs).

* The riboswitch trajectories: `testdata/md/riboswitch_bisguanidine/manifest.json` names them, with their source
  (MIT), sizes and checksums; the topology is `testdata/nucleic/riboswitch_bisguanidine/model.pdb`. `make.py`
  expects them as `<data dir>/md/model.pdb` and `<data dir>/md/traj.simulation_N....xtc`.
* 20 samples of BioEmu 2 for adenylate kinase with AP5A, as BioEmu 2 writes them (`topology.cif`, `samples.xtc`),
  in `<data dir>/bioemu/ake_1ake/`. A trimmed copy of the same samples as models of one PDB file is
  `testdata/ensemble_bioemu2`.
