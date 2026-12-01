# Manual

How to do things with bindview, one task at a time; [Getting started](getting-started.md) comes first. Every name and
option is in [api.md](api.md), the rules, numbers and limits are in [reference.md](reference.md), the layout graph is
in [graph-schema.md](graph-schema.md).

<table>
<tr>
<td align="center" width="25%"><a href="#contacts-and-the-ligand"><picture><source media="(prefers-color-scheme: dark)" srcset="images/start_plip.dark.svg"><img src="images/start_plip.light.svg" width="190" alt="a ligand and its contacts"></picture><br>Contacts</a></td>
<td align="center" width="25%"><a href="#covalent-ligands-ions-and-waters"><picture><source media="(prefers-color-scheme: dark)" srcset="images/water.dark.svg"><img src="images/water.light.svg" width="190" alt="a predicted water"></picture><br>Covalent ligands, ions, waters</a></td>
<td align="center" width="25%"><a href="#confidence-of-a-prediction"><picture><source media="(prefers-color-scheme: dark)" srcset="images/plddt_bonds.dark.svg"><img src="images/plddt_bonds.light.svg" width="190" alt="pLDDT on the bonds"></picture><br>Predicted models</a></td>
<td align="center" width="25%"><a href="#interfaces-pae-and-ipsae"><img src="images/readme/plddt.svg" width="190" alt="an interface opened like a book"><br>Interfaces</a></td>
</tr>
<tr>
<td align="center"><a href="#isoforms-and-variants"><img src="images/variant.svg" width="190" alt="residues a variant keeps, changes and loses"><br>Isoforms and variants</a></td>
<td align="center"><a href="#base-pairs"><picture><source media="(prefers-color-scheme: dark)" srcset="images/basepairs.dark.svg"><img src="images/basepairs.light.svg" width="190" alt="two RNA strands and their base pairs"></picture><br>RNA and DNA</a></td>
<td align="center"><a href="#several-ligands"><picture><source media="(prefers-color-scheme: dark)" srcset="images/readme/difference.dark.svg"><img src="images/readme/difference.light.svg" width="190" alt="two ligands compared"></picture><br>Several ligands</a></td>
<td align="center"><a href="#several-models"><picture><source media="(prefers-color-scheme: dark)" srcset="images/nmr.dark.svg"><img src="images/nmr.light.svg" width="190" alt="an NMR bundle"></picture><br>Ensembles: BioEmu, NMR, MD</a></td>
</tr>
<tr>
<td align="center"><a href="#opened-like-a-book-and-in-three-dimensions"><img src="images/readme/opened.svg" width="190" alt="a pocket opened like a book"><br>In three dimensions</a></td>
<td align="center"><a href="#styles-and-options"><picture><source media="(prefers-color-scheme: dark)" srcset="images/mixed.dark.svg"><img src="images/mixed.light.svg" width="190" alt="atoms and bubbles mixed"></picture><br>Styles and options</a></td>
<td align="center"><a href="#colours-and-themes"><picture><source media="(prefers-color-scheme: dark)" srcset="images/start_page.dark.svg"><img src="images/start_page.light.svg" width="190" alt="a figure for a column"></picture><br>Colours and themes</a></td>
<td align="center"><a href="#arranging-by-hand"><picture><source media="(prefers-color-scheme: dark)" srcset="images/arranged.dark.svg"><img src="images/arranged.light.svg" width="190" alt="arranged by hand"></picture><br>Arranging by hand</a></td>
</tr>
</table>

The examples run in order in a clone of the repository (`git clone https://github.com/jakob-steuer/bindview`), from
its root, on the files in `testdata/`, and write into the folder they are run from. Most draw imatinib in c-Kit, the
complex of getting started, with the contacts that PLIP found:

```python
import json
from pathlib import Path
from bindview import Diagram, read_structure

meta = json.load(open("testdata/kit_imatinib/meta.json"))["ligand"]          # c-Kit with imatinib, PDB 1T46
dia = Diagram.from_structure("testdata/kit_imatinib/model.cif.gz", "STI", meta["smiles"],
                             "testdata/kit_imatinib/interactions.tsv", name="imatinib")
```

`render()` gives `result.svg`, `result.status` and `result.warnings` (what deviated from the plain path, in words),
`result.notes` (the words under the figure, for a caption of your own) and `result.burial` (how much of the ligand's
surface the rest of the model covers). A diagram is built once and drawn as often as you like.

## Contacts and the ligand

| `interactions="distances"`: nothing else installed | `interactions=None`: PLIP |
|---|---|
| <picture><source media="(prefers-color-scheme: dark)" srcset="images/start.dark.svg"><img src="images/start.light.svg" alt="contacts from distances"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="images/start_plip.dark.svg"><img src="images/start_plip.light.svg" alt="contacts from PLIP"></picture> |
| hydrogen bonds without angles, stacking, π–cation, hydrophobic contacts | hydrogens placed: angles, salt bridges, bridging waters |

### Tables of contacts

A table has a header and one contact a row. Fields are separated by tabs, commas or semicolons, whichever the header
has most of; spaces do not separate fields. `type` (or `interaction_type`), `residue_number` and `residue_name` are
required, and `chain` is needed where the number alone is not unique.

| column | what it holds |
|---|---|
| `type` | `hbond`, `saltbridge`, `hydrophobic`, `pi_stacking`, `pi_cation`, `halogen`, `metal`, `water_bridge`, `covalent` |
| `chain`, `insertion_code` | the residue as the structure file names it |
| `protein_atom`, `ligand_atom` | atom names as in the file; empty for a contact made by a ring or a charged group |
| `protein_atoms`, `ligand_atoms` | the atoms of that ring or group, with commas between them, where they are known |
| `distance`, `angle`, `ligand_is_donor`, `water` | ångström, degrees, the direction of a hydrogen bond, the bridging water (`A:1105`) |
| `occupancy`, `confidence`, `pae` | a share of an ensemble (0 to 1), a pLDDT (0 to 100), a predicted aligned error |

Where a ring or a charged group has no atom names, bindview finds the one whose distance fits. A row that cannot be
attached is not drawn, and the result is `degraded` and says which. An empty cell, `?`, `.`, `None` or `NA` is a value
that is not given. `load_interactions(path)` reads a file and `parse_interactions(text)` text; a list of dicts, such as
the rows of a database, is taken as it is:

```python
from bindview import parse_interactions

rows = parse_interactions("type;residue_number;residue_name;chain;protein_atom;ligand_atom;distance\n"
                          "hbond;640;GLU;A;OE1;N21;2.86\n"
                          "hbond;673;CYS;A;N;N3;2.85\n"
                          "pi_stacking;811;PHE;A;;;4.84\n")
print(Diagram.from_structure("testdata/kit_imatinib/model.cif.gz", "STI", meta["smiles"], rows).render().status)
```

### PLIP

[PLIP](https://github.com/pharmai/plip) detects contacts with hydrogens placed, angles and water bridges. It is
optional and under the GPL-2.0: `pip install "bindview[plip]"`. `interactions=None` asks for it; where it is not
installed the call raises `DetectionUnavailableError`, whose message says what to do instead:

```python
from bindview import DetectionUnavailableError

try:
    Diagram.from_structure("testdata/kit_imatinib/model.cif.gz", "STI", meta["smiles"])       # needs PLIP
except DetectionUnavailableError as error:
    print(error)
```

`bindview render` runs PLIP where no table is given and none lies beside the structure; `--detect` runs it even where
one does:

```bash
bindview render testdata/kit_imatinib/model.cif.gz --ligand STI --smiles-from meta.json --detect -o detected.svg
```

`--smiles-from` reads the SMILES from a JSON file, here the `meta.json` beside the structure. For a ligand in RNA or
DNA, PLIP has to be told that the nucleic acid is the receptor:
`bindview.detect.detect_interactions(structure, ligand, receptor="nucleic")`. A table written once where PLIP is
installed can be passed from then on; `scripts/case_tables.py` writes those of `testdata/`.

### The plain distance table

`interactions="distances"` (`--distances-only`) makes a table from the positions of the heavy atoms, with nothing else
installed. No hydrogen is placed, so a hydrogen bond has no angle, and there are no water bridges
([reference.md](reference.md) has the criteria). The tables are in `bindview.distance_table`: `ligand_contacts` for a
ligand of one residue, `contact_table` for a chain, `interface_contacts` between chains. `as_tsv` writes the rows of
the first as the text of a table, to keep or to read with `load_interactions`.

```python
from bindview.distance_table import as_tsv, ligand_contacts

plain = Diagram.from_structure("testdata/kit_imatinib/model.cif.gz", "STI", meta["smiles"], "distances")
print(sorted({c.type.value for c in plain.interactions}))     # hbond, hydrophobic, pi_cation, pi_stacking
kit = read_structure("testdata/kit_imatinib/model.cif.gz")
Path("imatinib.plain.tsv").write_text(as_tsv(ligand_contacts(kit, "STI", meta["smiles"])))
```

```bash
bindview render testdata/kit_imatinib/model.cif.gz --ligand STI --smiles-from meta.json --distances-only -o plain.svg
```

### SMILES

A structure file gives positions, not bond orders. The SMILES gives them, laid on the atoms of the model; acids are
drawn ionised (`ionize_acids=False`, `--no-ionize`, keeps them as written). Without a SMILES the file's own is used
where it has one (AlphaFold 3 writes it); otherwise bond orders come from hydrogens in the model, and without those
only the connectivity is drawn, every bond single, and the status is `degraded`. For an entry of the PDB, the ligand's
page at rcsb.org gives its SMILES.

A SMILES that cannot be laid on the model is refused with `LigandBuildError`, and the message says why. The PDB's
SMILES of the haem, which bonds the iron like any other atom, is one:

```python
from bindview import LigandBuildError

HAEM = "Cc1c2n3c(c1CCC(=O)O)C=C4C(=C(C5=[N]4[Fe]36[N]7=C(C=C8N6C(=C5)C(=C8C)C=C)C(=C(C7=C2)C)C=C)C)CCC(=O)O"
try:
    Diagram.from_structure("testdata/hb_carbon_monoxide/model.cif.gz", "A:HEM:142", HAEM, "distances")
except LigandBuildError as error:
    print(error)
haem = Diagram.from_structure("testdata/hb_carbon_monoxide/model.cif.gz", "A:HEM:142", interactions="distances")
print(haem.render().status)                                   # degraded: the connectivity alone
```

When a SMILES is refused, check that it is the molecule as modelled (its protonation, atoms the model lacks, a group
lost on binding), read what the message says of a metal, or draw without it and say so in the caption.

### Covalent ligands, ions and waters

| `covalent=True` | `solvent_sites=True` | `ions=True` |
|---|---|---|
| <picture><source media="(prefers-color-scheme: dark)" srcset="images/covalent.dark.svg"><img src="images/covalent.light.svg" alt="osimertinib bound to Cys797 of EGFR"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="images/water.dark.svg"><img src="images/water.light.svg" alt="a predicted water between R1881 and the androgen receptor"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="images/readme/ion.dark.svg"><img src="images/readme/ion.light.svg" alt="celecoxib on the zinc of carbonic anhydrase II"></picture> |
| osimertinib bound to Cys797 of EGFR | R1881 in the androgen receptor, its waters taken out | celecoxib on the zinc of carbonic anhydrase II |

* `covalent=True` (`--covalent`) draws a bond between ligand and residue that the file declares or the distance shows,
  and draws the ligand as bound. A table can also bring rows of the kind `covalent`.
* `ions=True` (`--ions`) draws an ion that the model has between ligand and protein as the bridge it is. An ion can be
  the ligand itself, as the zinc below.
* Waters of the model reach the figure as `water_bridge` rows of the table. `solvent_sites=True` (`--solvent-sites`)
  predicts where a water could bridge, in a model without waters of its own, and marks each site as predicted; its
  footnote gives the numbers of a test on crystal structures. A structure with waters gets no prediction, and says so.

```python
from bindview import Structure

egfr = json.load(open("testdata/egfr_osimertinib/meta.json"))["ligand"]
osimertinib = Diagram.from_structure("testdata/egfr_osimertinib/model.cif.gz", "YY3", egfr["smiles"],
                                     "testdata/egfr_osimertinib/interactions.tsv", covalent=True)
print(osimertinib.render().warnings)                          # the bond to Cys797 SG, declared by the file
ca2 = json.load(open("testdata/ca2_celecoxib/meta.json"))["ligand"]
celecoxib = Diagram.from_structure("testdata/ca2_celecoxib/model.cif.gz", "CEL", ca2["smiles"],
                                   "testdata/ca2_celecoxib/interactions.tsv", ions=True)
zinc = Diagram.from_structure("testdata/ca2_celecoxib/model.cif.gz", "ZN", interactions="distances")
crystal = read_structure("testdata/ar_r1881/model.cif.gz")
dry = Structure(atoms=[a for a in crystal.atoms if a.resname != "HOH"])        # as a predicted model has it
r1881 = json.load(open("testdata/ar_r1881/meta.json"))["ligand"]
wet = Diagram.from_structure(dry, "R18", r1881["smiles"], "distances")   # (the crystal's table has its waters)
print(wet.render(solvent_sites=True).notes[-1])
```

## Predicted models

### Confidence of a prediction

| by line weight (default) | `plddt_colors="bonds"` |
|---|---|
| <picture><source media="(prefers-color-scheme: dark)" srcset="images/plddt_lines.dark.svg"><img src="images/plddt_lines.light.svg" alt="pLDDT by line weight"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="images/plddt_bonds.dark.svg"><img src="images/plddt_bonds.light.svg" alt="pLDDT as the colours of the bonds"></picture> |

bindview draws the confidence a model states and computes none of its own.

| what | read from | not read |
|---|---|---|
| pLDDT of each atom | the B-factor column, only where the file declares it a pLDDT (`_ma_qa_metric`, as AlphaFold's mmCIF does) | B-factors, resolution or occupancy of a crystal structure; `_ma_qa_metric_local` |
| pLDDT you state | `plddt="bfactor"` (0 to 100), `"bfactor01"` (0 to 1), or `Confidence.from_values` | a scale is never guessed: values that cannot be on it are refused |
| ipTM, pTM, ranking score | AlphaFold 3's `summary_confidences.json` beside the model, or `model_confidence=` | pair ipTM |
| predicted aligned error | `pae=`: AlphaFold 3, Boltz, the AlphaFold database | Boltz's PDE, refused by name |
| your verdict | `trusted=False`, `flag="grade C"`: a banner across the figure | |

A contact is drawn at the lower pLDDT of its two ends. From 70 up nothing changes; from 50 to 70 lines and residues are
thinner and paler, below 50 more so and marked `?`. `plddt_colors=True` puts AlphaFold's four colours behind the atoms
instead, and `plddt_colors="bonds"` colours the bonds. A ligand diagram takes `pae=` too: each contact then stands on
a glow in the colour of its PAE. `render(confidence=False)` draws the plain figure.

The pictures are imatinib in c-Kit. A crystal structure has no pLDDT: their values are made up to show the drawing
(100 less each atom's temperature factor). Values of your own are given as here:

```python
from bindview import Confidence

invented = Confidence.from_values({"A:640": 92, "A:670": 88, "A:673": 64, "A:810": 41}, {"N21": 55, "N13": 80})
shown = Diagram.from_structure("testdata/kit_imatinib/model.cif.gz", "STI", meta["smiles"],
                               "testdata/kit_imatinib/interactions.tsv", plddt=invented, flag="values invented")
print(shown.render(plddt_colors="bonds").confidence["contacts_by_band"])
```

## Proteins, peptides and nucleic acids

### Interfaces, PAE and ipSAE

<p align="center"><img src="images/readme/plddt.svg" width="720" alt="two domains of an AlphaFold model opened like a book, in the colours of pLDDT"></p>

`Interface` takes two chains, or two parts of a complex, and the contacts between them: a table with both sides
(`interface_contacts` makes the plain one), or PLIP's. `book()` opens the interface like a book: the complex as it
stands, both faces opened to the reader, one face with the partner's atoms on it, and the same face as a flat map
([In three dimensions](#opened-like-a-book-and-in-three-dimensions)). `render()` draws the residues of one side as a
column of boxes and those of the other around them, each contact with its predicted aligned error, written from 5 Å,
in bold from 10 Å; `ipsae=True` adds ipSAE, a score of the interface as a whole, in both directions.

```python
from bindview import Interface
from bindview.distance_table import interface_contacts
from bindview.interface import dump_interface_contacts

afdb = "testdata/interface_pae/afdb_tectb"                    # beta-tectorin from the AlphaFold database
model = read_structure(f"{afdb}/model.cif.gz").split("A", {"N": (28, 124), "Z": (126, 269)})    # its two domains
domains = Interface(model, ["N-terminal domain=N", "ZP domain=Z"], interface_contacts(model, ["N"], ["Z"]),
                    pae=f"{afdb}/predicted_aligned_error.json.gz", ipsae=True)
domains.book(colour="plddt")                                  # the picture; or "pae", "ipsae", "region", "class"
domains.render_svg("domains.svg", style="schematic")          # the column, each contact with its PAE
fab = read_structure("testdata/fab_lysozyme/model.cif.gz")    # the antibody HyHEL-10 on lysozyme, PDB 3D9A
Path("hel.tsv").write_text(dump_interface_contacts(interface_contacts(fab, ["H", "L"], ["C"])))   # for the command
```

`bindview interface` takes a table with `--contacts`, as written above, or runs PLIP without one; `--pae` and
`--ipsae` as in Python:

```bash
bindview interface testdata/fab_lysozyme/model.cif.gz --between H+L C --contacts hel.tsv -o hel.svg
```

A chain can be named by the protein it is. `chain_of` gives the chain that an mmCIF file assigns to a UniProt accession
(`_struct_ref`, which entries of the PDB and models of the AlphaFold database have). An accession of no chain or of
several, the copies of a homodimer, is an error, never a guess; `chains_of` lists them all.

```python
hb = read_structure("testdata/hb_carbon_monoxide/model.cif.gz")
alpha, beta = hb.chain_of("P69905"), hb.chain_of("P68871")                     # "A", "B"
Interface(hb, [alpha, beta], interface_contacts(hb, [alpha], [beta])).render_svg("hb.svg")
```

A PAE file is AlphaFold 3's `confidences.json`, Boltz's `pae_*.npz` or the AlphaFold database's file, of one chain or of
a complex; several draws of one model (`--pae` repeated, or a list) give the median of each contact. `pae_colors=True`
draws the PAE as a glow behind each line. `layout="auto"` draws the boxes where their residues lie when they come in
several stretches of the chain; `detail="sidechain"` draws the atoms of residues that make a directional contact.

### Isoforms and variants

| an interface: `Interface.book(colour=kinds)` | a pocket: `absent=` |
|---|---|
| <img src="images/variant.svg" alt="lysozyme's face at the antibody, its residues kept, changed and lost in a variant"> | <picture><source media="(prefers-color-scheme: dark)" srcset="images/absent.dark.svg"><img src="images/absent.light.svg" alt="residues of c-Kit that a shorter construct lacks, marked"></picture> |

A splice isoform, a construct, an orthologue, a mutant: the same complex, with residues that the other protein changes
or does not have. bindview draws what you say of them and computes nothing for the other protein.

**At an interface**, `Interface.book()` takes a kind for each residue and a colour for each kind. Point at a residue
and it and its partners stay lit while the rest steps back, in every panel at once
([open the flat map](images/variant_map.svg?raw=true) on GitHub to try it). The kinds of the picture are made up, to
show the drawing; lysozyme is numbered from 601 in this entry.

```python
hel = Interface(fab, ["lysozyme=C", "HyHEL-10 Fab=H+L"], interface_contacts(fab, ["C"], ["H", "L"]))
kinds = {f"C:{n}": "kept" for n in (615, 621, 662, 663, 675, 693)}             # chain and number
kinds |= {"C:696": "changed", "C:697": "changed", "C:700": "lost", "C:701": "lost", "C:702": "lost", "C:703": "lost"}
hel.book(colour=kinds, categories={"kept": "#8fb9d9", "changed": "#e3a63b", "lost": "#d64545"},
         colour_label="in a variant")
```

The key names every kind of `categories=`, in its order, whether a residue is of it or not. A number that both
participants have is refused: name the residue with its chain. The colouring belongs to the one figure, so one
`Interface` draws a book for each of many isoforms; `surfaces=False` draws the flat map alone.
`result.data["book"]["categories"]` counts the residues at the interface of each kind, per participant.

**In a pocket**, `absent=` takes the numbers or names of the residues the other protein lacks (`"Leu799"`, `"A:799"`);
those that touch the ligand are marked with their contacts, and a sentence counts them. `absent_style="faint"` sets
them back instead.

```python
marked = dia.render(absent=range(788, 830), absent_label="a shorter construct")
print(marked.notes[1])            # 4 of 13 contact residues are absent from a shorter construct.
faint = dia.render(absent=range(788, 830), absent_label="a shorter construct", absent_style="faint")
```

On the command line: `--absent 788-829 --absent-label "a shorter construct"`. `result.data["absent"]` has both lists.
The figure with the mask lies on its page where the one without it does; only a drawing narrower than its key
(which wraps at 300 units) can be widened by the line the mask adds to the key.

### Peptides and nucleic acids as chains

A ligand with a chain of eight amino-acid residues or more, or of three nucleotides or more, is drawn as a chain of
boxes, one a residue; what is not a residue (a lipid, a cap) is drawn as atoms on the residue that carries it. A chain
of its own in the file is named by its chain, and `"distances"` then makes its table with `contact_table`; without a
table it goes to PLIP's peptide mode. `ligand_as="atoms"` or `"chain"` overrules the choice. A peptide in a groove can
also be opened like a book, as the README's HLA-A2 is.

```python
hirudin = Diagram.from_structure("testdata/thrombin_hirudin/model.cif.gz", "H", interactions="distances")
print(hirudin.backend.kind)                                   # chain
batch = hirudin.render(style="schematic", effort="quick", on_unreadable="none")
```

A long chain in a narrow groove may not fit the page: the result is then `unreadable`. In a batch, `effort="quick"`
gives up such a chain sooner and `on_unreadable="none"` draws nothing (`result.svg` is `None`, the reason is in
`result.warnings`). A strand of RNA as the ligand takes the protein chains as its partners, and ring stacking is in
the plain table where it is asked for:

```python
from bindview.distance_table import contact_table

u1a = read_structure("testdata/u1a_rna/model.cif.gz")                          # U1A on an RNA hairpin, PDB 1URN
hairpin = Diagram.from_structure(u1a, "P", interactions=contact_table(u1a, "P", partners=["A"], stacking=True))
riboswitch = "testdata/nucleic/riboswitch_bisguanidine"                        # a small molecule in RNA
bgd = json.load(open(f"{riboswitch}/meta.json"))["ligand"]
in_rna = Diagram.from_structure(f"{riboswitch}/model.pdb", "BGD", bgd["smiles"], f"{riboswitch}/interactions.tsv")
```

### Base pairs

| a ligand in RNA | two strands and their base pairs |
|---|---|
| <picture><source media="(prefers-color-scheme: dark)" srcset="images/rna.dark.svg"><img src="images/rna.light.svg" alt="a ligand in RNA"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="images/basepairs.dark.svg"><img src="images/basepairs.light.svg" alt="two RNA strands and their base pairs"></picture> |

`BasePairs` draws two strands of RNA or DNA as their secondary structures facing each other, the pairs across with
their Leontis–Westhof symbols. The pairs are read, not detected: the PDB's annotation in a deposited mmCIF, RNA 3D
Hub's FR3D tables, the JSON of RNApolis's annotator, or a dot-bracket; without any, a stand-in from the plain table,
without a family.

```python
from bindview import BasePairs, read_mmcif_pairs

kissing = "testdata/rna_kissing/model.cif.gz"                                  # the HIV-1 kissing complex, PDB 1XPF
BasePairs(read_structure(kissing), ["A", "B"], read_mmcif_pairs(kissing)).render_svg("kissing.svg")
```

```bash
bindview basepairs testdata/rna_kissing/model.cif.gz --chains A B -o kissing.svg
bindview basepairs testdata/nucleic/riboswitch_bisguanidine/model.pdb --chains A B --ligand BGD \
    --pairs testdata/nucleic/riboswitch_bisguanidine/basepairs.rnapolis.json \
    --ligand-contacts testdata/nucleic/riboswitch_bisguanidine/interactions.tsv -o riboswitch.svg
```

The second draws the ligand between the nucleotides it touches. Without `--pairs` the command takes the file's own
annotation, else the stand-in; `--dot-bracket` gives a strand's own pairs.

## Several ligands, several models

### Several ligands

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="images/readme/difference.dark.svg"><img src="images/readme/difference.light.svg" width="720" alt="R1881 and bicalutamide in the androgen receptor, compared residue by residue"></picture></p>

`Comparison` draws ligands of one pocket against one frame of residues: two give what differs, more what they share.
The residues do not move from panel to panel, so a difference between panels is one between ligands. Residues are
matched by chain and number, and the figure says whether the ligands share a scaffold to align on: a common
substructure that covers 60 % of the smallest ligand's heavy atoms or more (`Comparison(..., min_fraction=0.6)`,
`--min-fraction 0.6`).

```python
from bindview import Comparison

def case(slug):
    lig = json.load(open(f"testdata/{slug}/meta.json"))["ligand"]
    return Diagram.from_structure(f"testdata/{slug}/model.cif.gz", lig["residue_name_in_cif"], lig["smiles"],
                                  f"testdata/{slug}/interactions.tsv", name=lig["name"])

Comparison([case("ar_r1881"), case("ar_bicalutamide")]).render_svg("difference.svg")     # the androgen receptor
steroids = Comparison([case(s) for s in ("gr_dexamethasone", "gr_mometasone", "gr_budesonide")])   # three of the
steroids.table.to_csv("steroids.csv")                                          # glucocorticoid receptor: fingerprints
```

```bash
bindview compare testdata/ar_r1881/model.cif.gz testdata/ar_bicalutamide/model.cif.gz -o difference.svg
bindview fingerprint testdata/gr_dexamethasone/model.cif.gz testdata/gr_budesonide/model.cif.gz --form wide -o fp.csv
```

### Several models

| samples of BioEmu 2 | an NMR bundle | frames of a simulation |
|---|---|---|
| <picture><source media="(prefers-color-scheme: dark)" srcset="images/ensemble.dark.svg"><img src="images/ensemble.light.svg" alt="adenylate kinase with AP5A over 20 samples of BioEmu 2"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="images/nmr.dark.svg"><img src="images/nmr.light.svg" alt="dihydrofolate reductase with methotrexate over the 21 models of an NMR bundle"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="images/readme/trajectory.dark.svg"><img src="images/readme/trajectory.light.svg" alt="a ligand in a riboswitch with the share of 4,001 frames on every contact"></picture> |
| `consensus()`: every residue in a ring as long as the share of the models that contact it | the same, with PLIP's table for each model | one frame, the share of the frames on every contact |

`Ensemble` takes several models of one complex, with a table for each or `"distances"` for all, and counts the models
that make each contact. `read_models` gives every model of one file. In the consensus, a residue that half of the
models or more contact is drawn with atoms.

```python
from bindview import Ensemble, read_models

AP5A = ("Nc1ncnc2n(cnc12)[C@@H]3O[C@H](COP(O)(=O)OP(O)(=O)OP(O)(=O)OP(O)(=O)OP(O)(=O)OC[C@H]4O[C@H]([C@H](O)"
        "[C@@H]4O)n5cnc6c(N)ncnc56)[C@@H](O)[C@H]3O")
samples = read_models("testdata/ensemble_bioemu2/ake_ap5a.pdb.gz")             # adenylate kinase, 20 samples
ens = Ensemble.from_structures(samples, "AP5", AP5A, "distances", ensemble="20 samples of BioEmu 2")
ens.consensus().render_svg("consensus.svg")       # all models in one figure, counted by residue
ens.diagram().render_svg("one_model.svg")         # one model, the share of the models on every contact
ens.to_csv("ensemble.csv")                        # every contact, its models, its distances

nmr = "testdata/ensemble/dhfr_mtx"                # DHFR with methotrexate: the 21 models of PDB 1AO8, cut to the pocket
bundle = json.load(open(f"{nmr}/manifest.json"))
tables = [f"{nmr}/{m['table']}" for m in bundle["models"]]                     # PLIP's, one a model
Ensemble.from_structures(read_models(f"{nmr}/pocket.pdb.gz"), "MTX", bundle["smiles"], tables,
                         ensemble="21 models of an NMR bundle").consensus().render_svg("nmr.svg")
```

bindview reads no trajectory. A table of your own gives each row the share of the frames that make it (`occupancy`),
and `ensemble="1,000 frames"` (`--ensemble`) says what that is a share of. A sketch in `prototype/md_occupancy`, not
part of the package, counts the contacts of a riboswitch's simulation frame by frame:

```python
import sys

sys.path.insert(0, "prototype/md_occupancy")
import occupancy

md = occupancy.load("testdata/md/riboswitch_bisguanidine/simulation_1.json")
frames = md.state("all")
Diagram.from_structure(frames.frame, "BGD", md.smiles, frames.records, ensemble=frames.of).render_svg("md.svg")
```

## In three dimensions

### Opened like a book, and in three dimensions

| `dia.book()` | `pocket()`, on R1881 in the androgen receptor |
|---|---|
| <img src="images/readme/opened.svg" alt="c-Kit opened like a book along imatinib"> | <img src="images/readme/enclosed.svg" alt="the pocket of R1881, cut through"> |

Four figures show where the contacts lie in the structure itself, with pictures of the surfaces in the SVG. Each one
draws the contacts that the diagram or the interface already has, so the panels and the diagram say the same. Each is a
method and returns a `RenderResult`. They need a diagram made from a structure, or an interface of two participants.

```python
opened = dia.book()                     # as it stands; opened; the face that holds the ligand; a flat map
dia.pocket(residues=True)               # the diagram, and under it the pocket from its open side and cut open
sticks = dia.sticks(kinds=["hbond", "saltbridge"])        # the diagram, and its contacts as sticks
print(sticks.data["sticks"]["camera"])  # where the view is seen from, for a structure viewer to show the same
Interface(fab, ["H+L", "C"], interface_contacts(fab, ["H", "L"], ["C"])).book(colour="region")
```

`sticks()` shows the ligand from where the diagram is drawn from, so a residue is at about the same place in both. By
default (`lean="auto"`) the ligand's plane is tilted, by up to 35°, where that brings a residue in front of the ligand
or behind it into view; `lean=0` keeps the diagram's pose exactly. `labels=` and `distances=` turn the names and the
lengths on or off. `backdrop=True` adds the protein behind the ligand, cut through and pale.

| | `colour=` (default `"area"`: how much of a residue the partner or the ligand covers) |
|---|---|
| `Interface.book()` | `"area"`, `"class"`, `"region"`, `"contacts"`; on a model that has them, `"plddt"`, `"pae"`, `"ipsae"`; kinds of your own ([Isoforms and variants](#isoforms-and-variants)) |
| `Diagram.book()` | `"area"`, `"class"`; `"plddt"` on a model that states it |
| `Diagram.pocket()` | `"area"`, `"class"`, `"contacts"`; `"plddt"` on a model that states it |

**Themes.** `theme=` and `colors=` work as for `render()`, a `Palette` of your own included. The page follows them:
headings, keys, names, and the diagram over the panels. The pictures and the sticks keep the light palette in every
theme, so on a dark page they are light cards. With `theme="auto"`, the diagram inside also follows a `data-theme`
attribute on the outer figure.

**Pictures.** `surfaces="webp"` (the default) or `"png"`. With WebP an open book is a quarter to half the size (the
antibody's goes from 877 KB to 216 KB). `Interface.book(surfaces=False)` draws only the flat map, 52 KB. `sticks()`
is drawn as vectors, and has a picture only with `backdrop=True`.

**On a page.** The figures have no `id` and no script, and every residue carries `data-residue-number`. The
pointer's rules are scoped by a class unique to each figure, so many figures can share one page. They respond to the
pointer by default: pointing at a residue in one panel brings it up in the others, and so does `data-active` on the
figure. `interactive=False` leaves those rules out. `result.data` reports what each figure holds, under `"book"`,
`"pocket"` or `"sticks"`: the kinds of contact drawn, whether the protein was cut, how much of what the ligand covers
each view shows, and for `sticks()` the camera and the atoms of every contact.

A figure with pictures takes a few seconds and 150 to 250 KB; `sticks()` takes a tenth of a second
([reference](reference.md#opened-like-a-book-and-in-three-dimensions)).

## The look

### Styles and options

| `style="detailed"` (default) | `style="schematic"` | residue by residue |
|---|---|---|
| <picture><source media="(prefers-color-scheme: dark)" srcset="images/detailed.dark.svg"><img src="images/detailed.light.svg" alt="detailed style"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="images/schematic.dark.svg"><img src="images/schematic.light.svg" alt="schematic style"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="images/mixed.dark.svg"><img src="images/mixed.light.svg" alt="some residues as atoms, the others as bubbles"></picture> |
| the atoms that make each contact | residues as bubbles, the pocket lined by its contacts | `residues={"Thr670": "atoms", "Cys673": "atoms", "*": "bubbles"}` |

A style is a set of settings, and each can be set by hand in either style. `bindview.options()` prints every keyword of
`render` with its default; `bindview.options("legend")` those that mention a word.

| for | keywords of `render` |
|---|---|
| residues and lines | `residues` (`"atoms"`, `"bubbles"`, `"names"`, or by residue), `lines`, `lining`, `exposure`, `atom_labels`, `distance_labels`, `show_chain`, `break_lines`, `charge_halos`, `charge_key` |
| a web page | `interactive`, `stylesheet` |
| another protein | `absent`, `absent_label`, `absent_style` |
| colours and words | `colors`, `background`, `title`, `subtitle`, `legend`, `caption`, `notes`, `bare` |
| a predicted model | `confidence`, `plddt_colors`, `plddt_by_atom`, `pae_colors` |
| the pocket, an ensemble | `burial`, `solvent_sites`, `solvent_mark`, `occupancy_style`, `occupancy_labels` |
| size and legibility | `figure_width_mm`, `figure_height_mm`, `min_font_pt`, `on_unreadable`, `effort`, `bond_length`, `coords` |

```python
import bindview

print(bindview.options("legend"))
column = dia.render(style="schematic", distance_labels="all", bare=True, figure_width_mm=85, title="Imatinib in c-Kit")
```

A figure is legible when its smallest text prints at `min_font_pt` (5 pt) on a page of `figure_width_mm` by
`figure_height_mm` (180 by 240 mm). `bare=True` leaves the words around the drawing off; they stay in `result.notes`.
How much of a residue is drawn is chosen when the diagram is built: `detail="sidechain"` (`"box"`, `"backbone"`,
`"atoms"`).

### Colours and themes

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="images/start_page.dark.svg"><img src="images/start_page.light.svg" width="420" alt="the schematic in the contrast colours, for a column of 85 mm"></picture></p>

`theme="dark"` draws for a dark page; `theme="auto"` puts both palettes into one file, which follows the reader's
setting. `colors="contrast"` (`--colors contrast`, above) is a second scheme, whose residue classes are further apart
for every kind of colour vision. A colour of your own is a `Palette`, handed in as the theme; it is one theme, light or
dark.

```python
from bindview import DARK, LIGHT

dia.render(colors="contrast", theme="dark")
dia.render(theme=LIGHT.with_(hbond="#1f77b4", hydrophobic="#2ca02c"))
dia.render(theme=DARK.with_(hbond="#7fb8e6"), background=False)
```

A `Palette` handed in as the theme has no dark side: the figure is drawn in it alone, and `theme="auto"` is not open to
it. For colours of your own in both themes, register a scheme: a light and a dark palette in `bindview.theme.SCHEMES`,
under a name in lower case. `colors=` then takes that name as it takes `"contrast"`, with every theme, `"auto"` too.
`with_()` takes the names of the fields of `Palette` and refuses any other with a `TypeError`.

```python
from bindview.theme import SCHEMES

SCHEMES["house"] = (LIGHT.with_(name="house", hbond="#1f77b4"), DARK.with_(name="house-dark", hbond="#7fb8e6"))
dia.render(colors="house", theme="auto")
```

### Arranging by hand

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="images/arranged.dark.svg"><img src="images/arranged.light.svg" width="620" alt="imatinib in c-Kit, arranged by hand"></picture></p>

The layout is data. `dia.arrange()` opens the figure in a browser, served on 127.0.0.1: drag a residue or the key;
with a residue picked, the wheel or <kbd>r</kbd> turns it, <kbd>f</kbd> flips it, the arrow keys nudge it, a double
click puts it back. bindview draws the figure again at each drop, so lines, labels and the lining follow; *Done* hands
the layout back. `dia.arrange("arrange.html")` writes the page as one file instead. The same by words:

```python
dia.arrange("arrange.html")
graph = dia.render().graph
graph.move("Leu595", 40, -30)       # right and down, in the units of the figure
graph.rotate("Thr670", 35)          # degrees, clockwise: a residue drawn with atoms
graph.flip("Glu640")
graph.move("legend", 0, 20)
arranged = dia.render(graph=graph, on_unreadable="render")
```

On the command line: `--arrange` (the browser), `--arrange-page arrange.html`, and `--layout` to draw from a layout
([Reproducing a figure](#reproducing-a-figure)). Where two things overlap after a move, `result.quality` says so.

### Figures in a web page

A figure that is part of the page (its text in the HTML, not an `<img>`) can follow the page and the reader.
`interactive=True` makes it answer the pointer: a residue that is pointed at keeps its contacts and the rest steps back,
a bubble gives way to its atoms, an atom of the ligand says its contacts. It is a style sheet in the SVG and no script,
so as an image or in a drawing program the file is the plain figure. The page asks for the same with one attribute on
the `<svg>`: `data-active="640"` is what pointing at residue 640 is; residues and contacts carry
`data-residue-number`. With `theme="auto"` the figure follows `prefers-color-scheme`, or `data-theme="dark"` or
`"light"` on the `<svg>`.

A style sheet inside a figure speaks to the whole page. For several figures, leave it out of each and put it in the
page once (`stylesheet="scoped"` keeps it in the figure, for figures in the same colours alone):

```python
figures = [dia.render(theme="auto", interactive=True, stylesheet="external"),
           dia.render(style="schematic", theme="auto", interactive=True, stylesheet="external")]
page = f"<style>{bindview.stylesheet(figures)}</style>" + "".join(f.svg for f in figures)
Path("page.html").write_text(f"<!doctype html><meta charset='utf-8'><body>{page}</body>")
```

## Many structures, the command line

### Reports

`bindview report` looks at a model, or a folder that holds one, says what it finds (chains, peptides, small molecules,
ions, waters, models) and draws a figure for each, under the call that drew it: copy the call and change it.

```bash
bindview report testdata/kit_imatinib -o report.html
bindview report testdata/interface_pae/afdb_tectb/model.cif.gz --domain N=A:28-124 --domain ZP=A:126-269 -o tectb.html
bindview report testdata/u1a_rna/model.cif.gz --look
```

A small molecule is drawn from a table beside the model, else with PLIP where it is installed, else from the plain
table; a peptide and an interface from the plain table. `--smiles STI=...` hands in a ligand's SMILES. `--each` draws
each input of a folder of different complexes, with an index as a page and a CSV. From Python:
`bindview.report.survey(path)`, then `.draw()` and `.html()`.

### The command line

`bindview render` draws one ligand in its pocket, `interface` the contacts between two chains or parts, `basepairs` two
strands and their base pairs, `compare` ligands of one pocket; `fingerprint` writes contacts as CSV, and `report` what
an input holds as one page. Most keywords of Python are flags (`solvent_sites=True` is `--solvent-sites`,
`distance_labels` is `--distances`, `figure_width_mm` is `--width-mm`); `bindview COMMAND --help` lists them. `--json`
prints status, warnings, notes and the measures of the layout; `--notes-file` writes the notes one a line. Without
`-o`, `render`, `interface` and `basepairs` write the figure beside the structure. Exit status: 0 a figure was written,
3 it is not readable at that size, 2 an error, said in one line.

### Reproducing a figure

The same input gives the same bytes on one platform with one release of RDKit. A layout kept as JSON is drawn again
without being laid out (`render(graph=...)`, `--layout`):

```python
from bindview import Graph

kept = dia.render()
kept.graph.to_json("imatinib.graph.json")
print(dia.render(graph=Graph.from_json("imatinib.graph.json")).svg == kept.svg)      # True
```

```bash
bindview render testdata/kit_imatinib/model.cif.gz --ligand STI --smiles-from meta.json -o imatinib.svg --graph imatinib.json
bindview render testdata/kit_imatinib/model.cif.gz --ligand STI --smiles-from meta.json -o again.svg --layout imatinib.json
```

A layout belongs to one diagram, style and set of options. Write down `bindview.__version__` and `rdkit.__version__`
with a figure you will want to draw again.

## Statuses and what to do

| you see | it means | what to do |
|---|---|---|
| `ok` | the figure that was asked for | |
| `empty` | no contact: the figure says so and lists the residues within 4.5 Å | check the table and the ligand |
| `degraded` | drawn, with something left out or assumed: `result.warnings` says what | give a SMILES; mend the rows that could not be attached |
| `unreadable` | not legible at that size: a table of the contacts in its place | a wider page, `style="schematic"`, or `on_unreadable="render"` |
| `no SMILES was given and the structure file carries none` | bond orders from hydrogens, or none | pass `smiles=` |
| `DetectionUnavailableError` | PLIP was asked for and is not installed | a table, `"distances"`, or PLIP |
| `LigandNotFoundError` | the selection matches no residue, or several | name it by `"chain:number"` |
| `LigandBuildError` | the SMILES cannot be laid on the model | [SMILES](#smiles) |
| `InteractionError` | a row of the table is malformed; the message names its line | mend the table |
| `GraphError`, or a `ValueError` about the style | a layout made for another diagram, style or options | lay it out again |
| lines thin, pale and marked `?` | pLDDT below 50 at one end of the contact | nothing: it is what the model says |
| pLDDT values refused | values that cannot be on the scale stated (0 to 1 read as 0 to 100) | state the scale (`plddt="bfactor01"`) |
| a residue marked `†` | it lies outside the contact set you gave (`beyond_contact_set`) | |

Errors of bindview are `BindviewError`s, but for values refused as a `ValueError`. Nothing found is never an error.

## Environment and licence

bindview reads no environment variable and fetches nothing from the network; `arrange()` serves its page on 127.0.0.1
alone. Its core imports RDKit and NumPy (both BSD), and the open book Pillow (MIT-CMU), which RDKit's own package
requires, for its pictures; nothing else, under the MIT licence. PLIP (GPL-2.0) is imported by `bindview.detect` alone,
and only when a detection is asked for (`interactions=None`, `--detect`, a report without a table). Install the `plip`
extra and pass the combination on, and PLIP's terms apply to what you pass on; a caller that brings its own tables runs
no GPL code.
