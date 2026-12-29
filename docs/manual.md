# Manual

One task at a time, each with the figure it draws. New to bindview? Start with [Getting started](getting-started.md).

<table>
<tr>
<td align="center" width="25%"><a href="#contacts-and-the-ligand"><picture><source media="(prefers-color-scheme: dark)" srcset="images/start_plip.dark.svg"><img src="images/start_plip.light.svg" width="190" alt="a ligand and its contacts"></picture><br>Contacts</a></td>
<td align="center" width="25%"><a href="#covalent-ligands-ions-and-solvent"><picture><source media="(prefers-color-scheme: dark)" srcset="images/water.dark.svg"><img src="images/water.light.svg" width="190" alt="a predicted water"></picture><br>Covalent ligands, ions, solvent</a></td>
<td align="center" width="25%"><a href="#confidence-of-a-prediction"><picture><source media="(prefers-color-scheme: dark)" srcset="images/plddt_glow.dark.svg"><img src="images/plddt_glow.light.svg" width="190" alt="pLDDT as a glow"></picture><br>Predicted models</a></td>
<td align="center" width="25%"><a href="#interfaces-pae-and-ipsae"><picture><source media="(prefers-color-scheme: dark)" srcset="images/colour_region.dark.svg"><img src="images/colour_region.light.svg" width="190" alt="an interface opened like a book"></picture><br>Interfaces</a></td>
</tr>
<tr>
<td align="center"><a href="#isoforms-and-variants"><picture><source media="(prefers-color-scheme: dark)" srcset="images/variant.dark.svg"><img src="images/variant.light.svg" width="190" alt="residues a variant keeps, changes and loses"></picture><br>Isoforms and variants</a></td>
<td align="center"><a href="#base-pairs"><picture><source media="(prefers-color-scheme: dark)" srcset="images/basepairs.dark.svg"><img src="images/basepairs.light.svg" width="190" alt="two RNA strands and their base pairs"></picture><br>RNA and DNA</a></td>
<td align="center"><a href="#several-ligands"><picture><source media="(prefers-color-scheme: dark)" srcset="images/shared.dark.svg"><img src="images/shared.light.svg" width="190" alt="four ligands of one pocket, what they share"></picture><br>Several ligands</a></td>
<td align="center"><a href="#several-models"><picture><source media="(prefers-color-scheme: dark)" srcset="images/nmr.dark.svg"><img src="images/nmr.light.svg" width="190" alt="an NMR bundle"></picture><br>Ensembles: BioEmu, NMR, MD</a></td>
</tr>
<tr>
<td align="center"><a href="#opened-like-a-book-and-in-three-dimensions"><picture><source media="(prefers-color-scheme: dark)" srcset="images/readme/opened.dark.svg"><img src="images/readme/opened.light.svg" width="190" alt="a pocket opened like a book"></picture><br>In three dimensions</a></td>
<td align="center"><a href="#styles-and-options"><picture><source media="(prefers-color-scheme: dark)" srcset="images/mixed.dark.svg"><img src="images/mixed.light.svg" width="190" alt="atoms and bubbles mixed"></picture><br>Styles and options</a></td>
<td align="center"><a href="#colours-and-themes"><picture><source media="(prefers-color-scheme: dark)" srcset="images/start_page.dark.svg"><img src="images/start_page.light.svg" width="190" alt="a figure for a column"></picture><br>Colours and themes</a></td>
<td align="center"><a href="#arranging-by-hand"><picture><source media="(prefers-color-scheme: dark)" srcset="images/arranged.dark.svg"><img src="images/arranged.light.svg" width="190" alt="arranged by hand"></picture><br>Arranging by hand</a></td>
</tr>
</table>

The examples use the files in `testdata/`, so run them in order from the root of a clone of the repository
(`git clone https://github.com/jakob-steuer/bindview`). Most of them draw imatinib in c-Kit, with the contacts PLIP
found:

```python
import json
from pathlib import Path
from bindview import Diagram, read_structure

meta = json.load(open("testdata/kit_imatinib/meta.json"))["ligand"]          # c-Kit with imatinib, PDB 1T46
dia = Diagram.from_structure("testdata/kit_imatinib/model.cif.gz", "STI", meta["smiles"],
                             "testdata/kit_imatinib/interactions.tsv", name="imatinib")
```

`dia.render()` returns the figure (`result.svg`), how it went (`result.status`, `result.warnings`), the text under the
figure for a caption of your own (`result.notes`) and how much of the ligand is buried (`result.burial`). Every
function and option is listed in [api.md](api.md); the rules and limits are in [reference.md](reference.md).

## Contacts and the ligand

| `interactions="distances"`: nothing else to install | `interactions=None`: PLIP |
|---|---|
| <picture><source media="(prefers-color-scheme: dark)" srcset="images/start.dark.svg"><img src="images/start.light.svg" alt="contacts from distances"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="images/start_plip.dark.svg"><img src="images/start_plip.light.svg" alt="contacts from PLIP"></picture> |
| hydrogen bonds, salt bridges, stacking, π–cation, halogen bonds, metals and hydrophobic contacts | the same, with the angles of hydrogen bonds and bridging waters |

### Tables of contacts

You can give bindview the contacts yourself, from any program or database: a table with a header and one contact per
row, its columns separated by tabs, commas or semicolons. `type`, `residue_number` and `residue_name` are required;
add `chain` where the number alone is not unique.

| column | what it holds |
|---|---|
| `type` | `hbond`, `saltbridge`, `hydrophobic`, `pi_stacking`, `pi_cation`, `halogen`, `metal`, `water_bridge`, `covalent` |
| `chain`, `insertion_code` | the residue, as the structure file names it |
| `protein_atom`, `ligand_atom` | atom names as in the file; empty for a contact made by a ring or a charged group |
| `protein_atoms`, `ligand_atoms` | the atoms of that ring or group, separated by commas, where you know them |
| `distance`, `angle`, `ligand_is_donor`, `water` | ångström, degrees, the direction of a hydrogen bond, the bridging water (`A:1105`) |
| `occupancy`, `confidence`, `pae` | a share of an ensemble (0 to 1), a pLDDT (0 to 100), a predicted aligned error |

A row that cannot be placed on the structure is left out, and the result is `degraded` and says which row. Pass a
file's path, text read with `parse_interactions`, or a list of dicts:

```python
from bindview import parse_interactions

rows = parse_interactions("type;residue_number;residue_name;chain;protein_atom;ligand_atom;distance\n"
                          "hbond;640;GLU;A;OE1;N21;2.86\n"
                          "hbond;673;CYS;A;N;N3;2.85\n"
                          "pi_stacking;811;PHE;A;;;4.84\n")
print(Diagram.from_structure("testdata/kit_imatinib/model.cif.gz", "STI", meta["smiles"], rows).render().status)
```

### PLIP

[PLIP](https://github.com/pharmai/plip) finds contacts after adding hydrogens, so it also finds the angles of hydrogen
bonds and the waters that bridge. It is optional (GPL-2.0): `pip install "bindview[plip]"`. Leave out `interactions`
to use it.

```python
from bindview import DetectionUnavailableError

try:
    detected = Diagram.from_structure("testdata/kit_imatinib/model.cif.gz", "STI", meta["smiles"])   # PLIP finds them
except DetectionUnavailableError as error:
    print(error)                                              # PLIP is not installed: what to do instead
```

On the command line, `bindview render` runs PLIP when no table is given; `--detect` runs it even when one is:

```bash
bindview render testdata/kit_imatinib/model.cif.gz --ligand STI --smiles-from meta.json --detect -o detected.svg
```

For a ligand in RNA or DNA, tell PLIP that the nucleic acid is the receptor:
`bindview.detect.detect_interactions(structure, ligand, receptor="nucleic")`.

### The plain distance table

`interactions="distances"` (`--distances-only`) finds contacts from the positions of the heavy atoms and needs nothing
else. It is simpler than PLIP: no hydrogens are added, so hydrogen bonds have no angle and waters do not bridge
([reference.md](reference.md) has the criteria). A basic amine of the ligand (a nitrogen bonded to carbons only,
not an amide's) counts as protonated, as a residue in its standard state does: it can donate a hydrogen bond and
be the cation of a salt bridge, though it is drawn as the SMILES writes it. `bindview.distance_table` makes the same
tables to keep or edit:

```python
from bindview.distance_table import as_tsv, ligand_contacts

plain = Diagram.from_structure("testdata/kit_imatinib/model.cif.gz", "STI", meta["smiles"], "distances")
print(sorted({c.type.value for c in plain.interactions}))     # hbond, hydrophobic, pi_cation, pi_stacking
kit = read_structure("testdata/kit_imatinib/model.cif.gz")
Path("imatinib.plain.tsv").write_text(as_tsv(ligand_contacts(kit, "STI", meta["smiles"])))
with_angles = ligand_contacts(kit, "STI", meta["smiles"], geometry=True)      # 4.1 A and the angles
```

`geometry=True` asks the two sharper rules. A hydrogen bond is then judged by the angles as well as by the
distance and reaches 4.1 Å instead of 3.5: no hydrogen is placed even then, the test being whether the heavy atoms
leave room for one to point from the donor at the acceptor. A hydrophobic contact then needs a carbon with nothing
but carbon and hydrogen bonded to it, where the plain table bars only a carbon bonded to N or O and so counts the
ones beside a methionine's sulfur. On the thirteen cases of the repository the two together find every hydrogen
bond PLIP finds, drop 23 of the 29 hydrophobic contacts that were the table's alone, keep every contact the two
tables shared, and lift the agreement from 63 % to 78 % ([reference.md](reference.md) has the numbers). No other
kind of contact moves, and it is off by default, so nothing drawn before it is drawn differently.

```bash
bindview render testdata/kit_imatinib/model.cif.gz --ligand STI --smiles-from meta.json --distances-only -o plain.svg
```

### SMILES

A structure file has the positions of the atoms, but not reliably which bonds are double. The SMILES supplies that.
For a PDB entry, the ligand's page at rcsb.org lists its SMILES; an AlphaFold 3 model carries its own. Without a
SMILES, bindview takes the bond orders from hydrogens in the model, or else draws every bond single and reports the
figure as `degraded`. Acids are drawn ionised; `ionize_acids=False` keeps them as written.

A SMILES that does not fit the model is refused with a `LigandBuildError` that says why. The PDB's SMILES of haem is
one, because it writes the bonds to the iron like any other bond:

```python
from bindview import LigandBuildError

HAEM = "Cc1c2n3c(c1CCC(=O)O)C=C4C(=C(C5=[N]4[Fe]36[N]7=C(C=C8N6C(=C5)C(=C8C)C=C)C(=C(C7=C2)C)C=C)C)CCC(=O)O"
try:
    Diagram.from_structure("testdata/hb_carbon_monoxide/model.cif.gz", "A:HEM:142", HAEM, "distances")
except LigandBuildError as error:
    print(error)
haem = Diagram.from_structure("testdata/hb_carbon_monoxide/model.cif.gz", "A:HEM:142", interactions="distances")
print(haem.render().status)                                   # degraded: drawn from the connections alone
```

If a SMILES is refused, check that it is the molecule as it sits in the model: its protonation, atoms the model
lacks, a group lost on binding.

### Covalent ligands, ions and solvent

| `covalent=True` | `ions=True` |
|---|---|
| <picture><source media="(prefers-color-scheme: dark)" srcset="images/covalent.dark.svg"><img src="images/covalent.light.svg" alt="osimertinib bound to Cys797 of EGFR"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="images/readme/ion.dark.svg"><img src="images/readme/ion.light.svg" alt="celecoxib on the zinc of carbonic anhydrase II"></picture> |
| osimertinib bound to Cys797 of EGFR | celecoxib on the zinc of carbonic anhydrase II |
| **`solvent_sites=True`** | **`exposure=True`** |
| <picture><source media="(prefers-color-scheme: dark)" srcset="images/water.dark.svg"><img src="images/water.light.svg" alt="a predicted water between R1881 and the androgen receptor"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="images/exposure.dark.svg"><img src="images/exposure.light.svg" alt="osimertinib with grey halos on the atoms open to solvent"></picture> |
| R1881 in the androgen receptor, its waters removed | osimertinib again: its tail reaches out of the pocket |

* `covalent=True` (`--covalent`) draws the bond between ligand and residue, where the file declares it or the distance
  shows it.
* `ions=True` (`--ions`) draws an ion between ligand and protein as the bridge it is. An ion can also be the ligand.
* Waters in the model appear as water bridges. For a model without waters, such as a prediction,
  `solvent_sites=True` (`--solvent-sites`) suggests where a water could bridge and marks each site as predicted.
* `exposure=True` puts a grey halo on each atom of the ligand that is open to solvent, larger where it is more open;
  `dia.ligand_exposure()` gives the numbers, and the line above the figure says how much of the ligand is buried.

```python
from bindview import Structure

egfr = json.load(open("testdata/egfr_osimertinib/meta.json"))["ligand"]
osimertinib = Diagram.from_structure("testdata/egfr_osimertinib/model.cif.gz", "YY3", egfr["smiles"],
                                     "testdata/egfr_osimertinib/interactions.tsv", covalent=True)
print(osimertinib.render().warnings)                          # the bond to Cys797 SG, declared by the file
exposed = osimertinib.render(exposure=True)                   # its atoms open to solvent
ca2 = json.load(open("testdata/ca2_celecoxib/meta.json"))["ligand"]
celecoxib = Diagram.from_structure("testdata/ca2_celecoxib/model.cif.gz", "CEL", ca2["smiles"],
                                   "testdata/ca2_celecoxib/interactions.tsv", ions=True)
zinc = Diagram.from_structure("testdata/ca2_celecoxib/model.cif.gz", "ZN", interactions="distances")
crystal = read_structure("testdata/ar_r1881/model.cif.gz")
dry = Structure(atoms=[a for a in crystal.atoms if a.resname != "HOH"])        # as a predicted model has it
r1881 = json.load(open("testdata/ar_r1881/meta.json"))["ligand"]
wet = Diagram.from_structure(dry, "R18", r1881["smiles"], "distances")
print(wet.render(solvent_sites=True).notes[-1])               # how well the prediction did on crystal structures
```

## Predicted models

### Confidence of a prediction

bindview shows the confidence a model states about itself and computes none of its own. On a ligand diagram, pLDDT is
drawn in one of three ways:

| line weight (default) | `plddt_colors=True`: a glow | `plddt_colors="bonds"` |
|---|---|---|
| <picture><source media="(prefers-color-scheme: dark)" srcset="images/plddt_lines.dark.svg"><img src="images/plddt_lines.light.svg" alt="pLDDT by line weight"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="images/plddt_glow.dark.svg"><img src="images/plddt_glow.light.svg" alt="pLDDT as a glow behind the atoms"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="images/plddt_bonds.dark.svg"><img src="images/plddt_bonds.light.svg" alt="pLDDT as the colours of the bonds"></picture> |
| contacts thinner and paler below 70, marked `?` below 50 | AlphaFold's four colours behind the atoms | the same colours on the bonds |

A contact counts at the lower pLDDT of its two ends. Given a PAE file (`pae=`), each contact also stands on a glow in
the colour of its PAE. `render(confidence=False)` draws the plain figure. A crystal structure has no pLDDT, so the
values in these pictures are made up (100 minus each atom's temperature factor).

Between two chains or two domains, the predicted aligned error (PAE) says how sure the model is of where one sits
against the other. An open book coloured by PAE shows it at a glance:

| a confident interface: the two domains of FAH | an arrangement the model does not know: APOBEC3D |
|---|---|
| <picture><source media="(prefers-color-scheme: dark)" srcset="images/pae_sure.dark.svg"><img src="images/pae_sure.light.svg" alt="the interface of FAH's two domains, dark: low PAE"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="images/pae_unsure.dark.svg"><img src="images/pae_unsure.light.svg" alt="the interface of APOBEC3D's two domains, pale: high PAE"></picture> |

```python
from bindview import Interface
from bindview.distance_table import interface_contacts

fah = "testdata/interface_pae/afdb_fah"                       # fumarylacetoacetase, from the AlphaFold database
model = read_structure(f"{fah}/model.cif.gz").split("A", {"N": (18, 115), "C": (123, 412)})      # its two domains
two = Interface(model, ["N-terminal domain=N", "catalytic domain=C"], interface_contacts(model, ["N"], ["C"]),
                pae=f"{fah}/predicted_aligned_error.json.gz", ipsae=True)
two.book(colour="pae")                                        # or "ipsae", or "plddt"
```

ipTM is what the model says of its own interface, and for a prediction of one protein and one ligand it is the
ligand's. `Diagram.from_structure(..., pae=..., ipsae=True)` (`bindview render --ipsae`) works out **ipSAE of the
ligand** beside it, from 0 to 1: the model is aligned on one residue of the protein and every heavy atom of the
ligand is scored by the predicted aligned error between the two. It stands under the title as `ligand ipSAE`, in
`result.confidence["ligand_ipsae"]`, and the figure says in a footnote what it is. It is a rule of its own
(Dunbrack 2026), not the score between two protein chains with a ligand put in: one direction, no PAE cut-off, and
d0 fixed at 2 Å, where the length of the whole system would otherwise set it. bindview attaches no threshold to it.

```python
boltz = Diagram.from_structure("model.cif", "B:STI:1", interactions="distances",
                               pae="pae_model_0.npz", ipsae=True)
print(boltz.render().confidence["ligand_ipsae"]["value"])      # 0.927
```

`colour="ipsae"` and `colour="plddt"` colour the same figure by ipSAE or pLDDT. [Interfaces](#interfaces-pae-and-ipsae)
writes the PAE on each contact and scores the whole interface with ipSAE; [Opened like a
book](#opened-like-a-book-and-in-three-dimensions) explains the four panels.

| confidence | read from |
|---|---|
| pLDDT | the file, only where it declares it (as AlphaFold's mmCIF does); or values you give: `plddt="bfactor"`, `Confidence.from_values` |
| ipTM, pTM | AlphaFold 3's `summary_confidences.json` or `<job>_summary_confidences.json` beside the model; AlphaFold Server's numbered `<job>_summary_confidences_<n>.json` with `model_confidence=` (only the report pairs it by its number) |
| PAE | `pae=`: a file of AlphaFold 3, Boltz or the AlphaFold database |
| ipSAE | computed, where it is asked for: `Interface(..., ipsae=True)` between chains, `Diagram.from_structure(..., ipsae=True)` for a ligand |
| your own verdict | `trusted=False` or `flag="grade C"`: a banner across the figure |

```python
from bindview import Confidence

invented = Confidence.from_values({"A:640": 92, "A:670": 88, "A:673": 64, "A:810": 41}, {"N21": 55, "N13": 80})
shown = Diagram.from_structure("testdata/kit_imatinib/model.cif.gz", "STI", meta["smiles"],
                               "testdata/kit_imatinib/interactions.tsv", plddt=invented, flag="values invented")
print(shown.render(plddt_colors="bonds").confidence["contacts_by_band"])
```

## Proteins, peptides and nucleic acids

### Interfaces, PAE and ipSAE

| `book()`: the area each residue's partner covers (default) | `book(colour="class")`: the kind of residue |
|---|---|
| <picture><source media="(prefers-color-scheme: dark)" srcset="images/colour_area.dark.svg"><img src="images/colour_area.light.svg" alt="two domains of beta-tectorin opened like a book, coloured by area"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="images/colour_class.dark.svg"><img src="images/colour_class.light.svg" alt="the same, coloured by kind of residue"></picture> |
| **`colour="region"`: parts of the interface that face each other** | **`colour="contacts"`: how many partner residues each touches** |
| <picture><source media="(prefers-color-scheme: dark)" srcset="images/colour_region.dark.svg"><img src="images/colour_region.light.svg" alt="the same, coloured by region"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="images/colour_contacts.dark.svg"><img src="images/colour_contacts.light.svg" alt="the same, coloured by number of contacts"></picture> |

`Interface` takes two chains, or two parts of one chain, and the contacts between them. `book()` opens the interface
like a book: the same interface, coloured four ways above, and by pLDDT, PAE or ipSAE in
[Confidence of a prediction](#confidence-of-a-prediction). `render()` draws the residues of one side as a column of boxes with their partners around them,
and writes the PAE on each contact from 5 Å, in bold from 10 Å. `ipsae=True` adds ipSAE, a score for the interface as
a whole, in both directions, with a PAE cut-off of 10 Å; `ipsae=15.0` takes another, and so does
`book(colour="ipsae")` of the same interface: its key names the cut-off, and `data["book"]["ipsae_cutoff"]` holds it.

```python
from bindview import Interface
from bindview.distance_table import interface_contacts
from bindview.interface import dump_interface_contacts

afdb = "testdata/interface_pae/afdb_tectb"                    # beta-tectorin, from the AlphaFold database
model = read_structure(f"{afdb}/model.cif.gz").split("A", {"N": (28, 124), "Z": (126, 269)})    # its two domains
domains = Interface(model, ["N-terminal domain=N", "ZP domain=Z"], interface_contacts(model, ["N"], ["Z"]),
                    pae=f"{afdb}/predicted_aligned_error.json.gz", ipsae=True)
domains.book()                                                # the pictures: colour="class", "region", "contacts"
domains.render_svg("domains.svg", style="schematic")          # the column, each contact with its PAE
fab = read_structure("testdata/fab_lysozyme/model.cif.gz")    # the antibody HyHEL-10 on lysozyme, PDB 3D9A
Path("hel.tsv").write_text(dump_interface_contacts(interface_contacts(fab, ["H", "L"], ["C"])))   # for the command
```

`bindview interface` takes such a table with `--contacts`, makes the plain table itself with `--distances-only`
(between neighbouring participants, as `interface_contacts()` does), or runs PLIP without either. `--pae` and
`--ipsae` work as in Python, `--ipsae 15` with a cut-off of 15 Å, and `--absent` as for `bindview render`:

```bash
bindview interface testdata/fab_lysozyme/model.cif.gz --between H+L C --contacts hel.tsv -o hel.svg
bindview interface testdata/fab_lysozyme/model.cif.gz --between H+L C --distances-only -o hel.svg
```

A chain can also be named by its UniProt accession, where the mmCIF file records it (PDB entries and AlphaFold
database models do). An accession that matches no chain, or several (the copies of a homodimer), is an error, never a
guess:

```python
hb = read_structure("testdata/hb_carbon_monoxide/model.cif.gz")
alpha, beta = hb.chain_of("P69905"), hb.chain_of("P68871")                     # "A", "B"
Interface(hb, [alpha, beta], interface_contacts(hb, [alpha], [beta])).render_svg("hb.svg")
```

A PAE file can be AlphaFold 3's `confidences.json`, Boltz's `pae_*.npz` or the AlphaFold database's file. Several
draws of one model (`--pae` repeated, or a list) give the median for each contact, and an open book of them is
coloured by medians too: each number of `colour="pae"` and `colour="ipsae"` is the median over the draws, taken for
each quantity on its own (the error of a pair of residues, a residue's term of ipSAE, the score of each side), not
the numbers of one draw. The key names how many draws they are of, and `data["book"]["pae_draws"]` holds it.

### Isoforms and variants

| at an interface: `Interface.book(colour=kinds)` | in a pocket: `absent=` |
|---|---|
| <picture><source media="(prefers-color-scheme: dark)" srcset="images/variant.dark.svg"><img src="images/variant.light.svg" alt="lysozyme's face at the antibody, its residues kept, changed and lost in a variant"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="images/absent.dark.svg"><img src="images/absent.light.svg" alt="residues of c-Kit that a shorter construct lacks, marked"></picture> |

A splice isoform, a construct, an orthologue or a mutant has the same complex with some residues changed or missing.
Tell bindview which, and it marks them; it computes nothing for the other protein.

**At an interface**, give each residue a kind and each kind a colour. Point at a residue, and it and its partners
stay lit in every panel ([open the flat map](images/variant_map.svg?raw=true) on GitHub to try). The kinds in this
picture are made up; lysozyme is numbered from 601 in this entry.

```python
hel = Interface(fab, ["lysozyme=C", "HyHEL-10 Fab=H+L"], interface_contacts(fab, ["C"], ["H", "L"]))
kinds = {f"C:{n}": "kept" for n in (615, 621, 662, 663, 675, 693)}             # chain and number
kinds |= {"C:696": "changed", "C:697": "changed", "C:700": "lost", "C:701": "lost", "C:702": "lost", "C:703": "lost"}
hel.book(colour=kinds, categories={"kept": "#8fb9d9", "changed": "#e3a63b", "lost": "#d64545"},
         colour_label="in a variant")
```

Name residues with their chain where both partners have the number. One `Interface` can draw a book for each of many
isoforms; `surfaces=False` draws the flat map alone, and `result.data["book"]["categories"]` counts the residues of
each kind at the interface, for each participant (`{"kept": [6, 0], ...}`).

**In a pocket**, `absent=` takes the residues the other protein lacks, by number or name (`"Leu799"`, `"A:799"`).
Those that touch the ligand are marked, and a sentence under the figure counts them; `absent_style="faint"` greys
them out instead.

```python
marked = dia.render(absent=range(788, 830), absent_label="a shorter construct")
print(marked.notes[1])            # 4 of 13 contact residues are absent from a shorter construct.
faint = dia.render(absent=range(788, 830), absent_label="a shorter construct", absent_style="faint")
```

On the command line: `--absent 788-829 --absent-label "a shorter construct"`.

Both books take the same three keywords, `dia.book(absent=...)` and `Interface.book(absent=...)`: the marks in panel d
of the residues the other protein lacks get the marker stroke, or are set back, and the key counts them
(`result.data["book"]["absent"]`). In an interface, name a residue with its chain where both partners have the number.

### Peptides and nucleic acids as chains

A peptide of eight residues or more, or a strand of three nucleotides or more, is drawn as a chain of boxes, one per
residue. Name it by its chain; `ligand_as="atoms"` or `"chain"` overrides the choice. A peptide in a groove can also be
opened like a book, as the README's HLA-A2 is.

```python
hirudin = Diagram.from_structure("testdata/thrombin_hirudin/model.cif.gz", "H", interactions="distances")
print(hirudin.backend.kind)                                   # chain
batch = hirudin.render(style="schematic", effort="quick", on_unreadable="none")
```

A long chain in a narrow groove may not fit the page and comes back `unreadable`. For a batch, `effort="quick"` gives
up sooner and `on_unreadable="none"` returns no figure (`result.svg` is `None`). For a strand of RNA as the ligand,
name the protein chains as its partners:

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

`BasePairs` draws two strands of RNA or DNA facing each other, with the pairs between them in Leontis–Westhof symbols.
The pairs are read, not detected: from the PDB's annotation in an mmCIF file, from RNA 3D Hub (FR3D) or RNApolis, or
from a dot-bracket string. Without any of these, bindview pairs the bases by distance, without a family.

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

The second command also draws the ligand between the nucleotides it touches.

## Several ligands, several models

### Several ligands

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="images/readme/difference.dark.svg"><img src="images/readme/difference.light.svg" width="720" alt="R1881 and bicalutamide in the androgen receptor, compared residue by residue"></picture></p>

`Comparison` draws ligands of one pocket against the same residues, which stay in place from panel to panel, so any
difference between panels is a difference between ligands. Two ligands show what differs, more show what they share.
Where the ligands share a scaffold (a common part covering at least 60 % of the smallest one), they are aligned on it;
`Comparison(..., min_fraction=0.5)` (`bindview compare --min-fraction 0.5`) asks for less.

```python
from bindview import Comparison

def case(slug):
    lig = json.load(open(f"testdata/{slug}/meta.json"))["ligand"]
    return Diagram.from_structure(f"testdata/{slug}/model.cif.gz", lig["residue_name_in_cif"], lig["smiles"],
                                  f"testdata/{slug}/interactions.tsv", name=lig["name"])

Comparison([case("ar_r1881"), case("ar_bicalutamide")]).render_svg("difference.svg")     # the androgen receptor
steroids = Comparison([case(s) for s in ("gr_dexamethasone", "gr_mometasone", "gr_budesonide", "gr_desciclesonide")])
steroids.render_svg("shared.svg")                                              # the picture below
steroids.table.to_csv("steroids.csv")                                          # their contacts as a table
```

With more than two ligands, the figure shows what they share: each residue's ring is the share of the ligands that
touch it, with the kinds of contact under it, and each ligand is drawn small below, on the part they all have.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="images/shared.dark.svg"><img src="images/shared.light.svg" width="720" alt="four steroids in the glucocorticoid receptor: the share of the ligands at each residue, and each ligand on the common scaffold"></picture></p>

```bash
bindview compare testdata/ar_r1881/model.cif.gz testdata/ar_bicalutamide/model.cif.gz -o difference.svg
bindview fingerprint testdata/gr_dexamethasone/model.cif.gz testdata/gr_budesonide/model.cif.gz --form wide -o fp.csv
```

### Several models

| samples of BioEmu 2 | an NMR bundle | frames of a simulation |
|---|---|---|
| <picture><source media="(prefers-color-scheme: dark)" srcset="images/ensemble.dark.svg"><img src="images/ensemble.light.svg" alt="adenylate kinase with AP5A over 20 samples of BioEmu 2"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="images/nmr.dark.svg"><img src="images/nmr.light.svg" alt="dihydrofolate reductase with methotrexate over the 21 models of an NMR bundle"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="images/readme/trajectory.dark.svg"><img src="images/readme/trajectory.light.svg" alt="a ligand in a riboswitch with the share of 4,001 frames on every contact"></picture> |
| each residue's ring shows the share of models that touch it | the same, with PLIP's contacts for each model | one frame, with the share of all frames on each contact |

`Ensemble` takes several models of one complex and counts how many make each contact. Give a table for each model, or
`"distances"` for all. `read_models` reads every model in one file. In the consensus, residues touched by at least
half of the models are drawn with their atoms.

```python
from bindview import Ensemble, read_models

AP5A = ("Nc1ncnc2n(cnc12)[C@@H]3O[C@H](COP(O)(=O)OP(O)(=O)OP(O)(=O)OP(O)(=O)OP(O)(=O)OC[C@H]4O[C@H]([C@H](O)"
        "[C@@H]4O)n5cnc6c(N)ncnc56)[C@@H](O)[C@H]3O")
samples = read_models("testdata/ensemble_bioemu2/ake_ap5a.pdb.gz")             # adenylate kinase, 20 samples
ens = Ensemble.from_structures(samples, "AP5", AP5A, "distances", ensemble="20 samples of BioEmu 2")
ens.consensus().render_svg("consensus.svg")       # all models in one figure
ens.diagram().render_svg("one_model.svg")         # one model, with the share of models on each contact
ens.to_csv("ensemble.csv")                        # every contact, its models and its distances

nmr = "testdata/ensemble/dhfr_mtx"                # DHFR with methotrexate: the 21 models of PDB 1AO8, cut to the pocket
bundle = json.load(open(f"{nmr}/manifest.json"))
tables = [f"{nmr}/{m['table']}" for m in bundle["models"]]                     # PLIP's contacts, one table per model
Ensemble.from_structures(read_models(f"{nmr}/pocket.pdb.gz"), "MTX", bundle["smiles"], tables,
                         ensemble="21 models of an NMR bundle").consensus().render_svg("nmr.svg")
```

For the frames of a simulation there is `Trajectory`, [below](#many-frames-a-trajectory): it counts the contacts
itself. A table that was counted elsewhere is drawn as any other: give each row its share of the frames (`occupancy`),
and say what it is a share of with `ensemble="1,000 frames"` (`--ensemble`). A sketch in `prototype/md_occupancy`, not
part of the package, does such counting for a riboswitch:

```python
import sys

sys.path.insert(0, "prototype/md_occupancy")
import occupancy

md = occupancy.load("testdata/md/riboswitch_bisguanidine/simulation_1.json")
frames = md.state("all")
Diagram.from_structure(frames.frame, "BGD", md.smiles, frames.records, ensemble=frames.of).render_svg("md.svg")
```

### Many frames: a trajectory

`Trajectory` is for more frames than can be compared one by one. It finds the contacts of every frame once, keeps
them as tables (`traj.made`, `traj.distance`, `traj.contacts`), and draws from those. The samples above will do as
frames:

```python
from bindview import States, Trajectory

traj = Trajectory(samples[0], samples, "AP5", AP5A, ordered=False)       # samples follow each other in no order
traj.render_svg("movement.svg", "movement")       # each contact with its share of the frames; how far each atom moves
traj.render_svg("states.svg", "states", states=traj.poses(within=3.0))
```

**Where the frames come from.** bindview reads no trajectory file. Give the coordinates as your own reader has them:
in ångström, the atoms of the topology in its order. The lines from here on are for files of your own. With
MDAnalysis the trajectory itself is handed over, and a frame is read when it is needed:

```python
import MDAnalysis as mda

u = mda.Universe("system.pdb", "run.xtc")
traj = Trajectory("system.pdb", u.trajectory, "LIG", smiles, step_ns=0.1, stride=10)

part = u.select_atoms("protein or resname LIG")                  # or some of the atoms: without the water
part.write("part.pdb")                                           # the topology: these atoms, in this order
frames = u.trajectory.timeseries(atomgroup=part, step=10)        # an array of (frames, atoms, 3)
traj = Trajectory("part.pdb", frames, "LIG", smiles, step_ns=1.0)
```

mdtraj counts in nanometres, and bindview refuses those:

```python
import mdtraj as md

t = md.load("run.xtc", top="system.pdb", stride=10)
traj = Trajectory("system.pdb", t.xyz * 10, "LIG", smiles, step_ns=1.0)
```

| | |
|---|---|
| `frames` | an array of `(frames, atoms, 3)`, a `.npy` file of one, a reader with a length that gives one frame at a time, a list of those for several runs of one system, or structures of the same atoms |
| `step_ns` | the time between two frames as they are given, in ns (or `times`, one for each frame); left out, the frames are numbered. Say it yourself: the times written in a trajectory file are often wrong |
| `stride` | take every so many frames: finding the contacts takes about 6 ms a frame for a small ligand and 16 ms for a peptide |
| `partners` | for a ligand that is a chain, `Trajectory(top, frames, "B", partners=["A"])`: its contacts are counted residue by residue |
| `ordered=False` | for samples without an order in time, such as the models of an NMR entry or the draws of a generative model: the figures say models in place of frames, and `rows`, `played` and `network` are refused |

**Frames must be whole.** A molecule that the periodic box cuts makes contacts that are not there. Put the molecules
together before: with GROMACS `gmx trjconv -pbc mol -center`, with cpptraj `autoimage`, or in mdtraj, naming the
molecules:

```python
protein, peptide = set(t.topology.chain(0).atoms), set(t.topology.chain(1).atoms)
t = t.image_molecules(anchor_molecules=[protein], other_molecules=[peptide])
```

**States are yours to define.** Which frame is in which state comes from your own analysis: a file, or a label for
every frame. A frame without a state is in none and is drawn as "other". With a `stride`, the states may be those of
every frame as it was read. `traj.poses()` is a first look where you have none: the poses the ligand comes back to.
A view that needs states and is given none takes those, and says so in `result.warnings`.

```python
states = States.read("states.csv")                # frame,state on each line; or one state on each line; or a .npy file
states = States.from_labels(labels)               # the labels of a clustering, one for each frame
states.write("states.csv")
```

**The figures.** Each is the diagram of one frame with something beside it, in one SVG file that answers the pointer
with a style sheet and no script: pointing shows, a click keeps.

| view | shows | needs |
|---|---|---|
| `"movement"` | each contact with the share of the frames that make it, and a halo on each atom of the ligand as wide as the atom moves in its pocket | |
| `"rows"` | a row for each contact: when it is made | frames in order |
| `"states"` | every line as strong as the share of the frames that make its contact, of all frames or of the state pointed at | states |
| `"played"` | the diagram played through the trajectory | frames in order |
| `"network"` | the states as discs and the changes between them as arrows | states, frames in order |
| `"surface"` | where the frames lie over two axes, as a free energy; with `ordered=False` only how the models are spread, without kT | states |

```python
traj.render_svg("rows.svg", "rows", states=states, bins=200)
traj.render_svg("print.svg", "states", states=states, interactive=False)        # for print: a diagram for each state
traj.render_svg("surface.svg", "surface", states=states, x=rmsd, y=distance, labels=("RMSD (Å)", "distance (Å)"))
```

Without `x` and `y` the axes of the surface are the two first principal components of the contacts' distances. That
is where the frames differ most, which need not be where your states lie apart: `result.data["apart"]` says how far
they do. A surface can look like more than it is, so a line under it, and `result.warnings`, says where it is: too few
frames for its cells (`cells=` takes fewer), states these axes do not tell apart, and states that no single trajectory
links. How deep those lie against each other says how the runs were started, not which is more stable. The numbers of every figure are in `result.data`. Each view takes the options of every figure (`title`,
`caption`, `legend`, `colors`, the theme) and a few of its own: `help(Trajectory.render)`.

## In three dimensions

### Opened like a book, and in three dimensions

| `dia.book()` | `dia.sticks()` | `pocket()`, on R1881 |
|---|---|---|
| <picture><source media="(prefers-color-scheme: dark)" srcset="images/readme/opened.dark.svg"><img src="images/readme/opened.light.svg" alt="c-Kit opened like a book along imatinib"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="images/sticks.dark.svg"><img src="images/sticks.light.svg" alt="the diagram of imatinib, and under it its contacts as sticks in 3D"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="images/readme/enclosed.dark.svg"><img src="images/readme/enclosed.light.svg" alt="the pocket of R1881 in the androgen receptor, cut through"></picture> |

These figures show where the contacts lie in the structure itself, with pictures of the surfaces. They draw the
contacts the diagram or interface already has, so they agree with it. An open book has four panels: **a** the complex
as it stands, **b** opened, both faces turned to the reader, **c** one face with the partner's atoms on it, **d** the
same face as a flat map of residues.

```python
opened = dia.book()                     # the ligand's pocket, opened like a book
dia.book(theme="dark", pictures="dark")  # for a dark page, the pictures too
dia.book(resolution=3)                  # for print: the pictures with 3 by 3 pixels where they had 1
dia.book(frame_label=None)              # the frame in b without its "c, d", where a journal letters the panels
dia.book(panels="cd")                   # some of the four panels: any of "abcd", drawn in that order
dia.pocket(residues=True)               # the diagram, with the pocket seen from its open side and cut open below
sticks = dia.sticks()                   # the diagram, with its contacts as 3D sticks below; kinds= picks some
print(sticks.data["sticks"]["camera"])  # the view, for a structure viewer to show the same
Interface(fab, ["H+L", "C"], interface_contacts(fab, ["H", "L"], ["C"])).book(colour="region")
```

| | `colour=` (default `"area"`: how much of a residue the partner or the ligand covers) |
|---|---|
| `Interface.book()` | `"area"`, `"class"`, `"region"`, `"contacts"`; for a predicted model `"plddt"`, `"pae"`, `"ipsae"`; or kinds of your own ([Isoforms and variants](#isoforms-and-variants)) |
| `Diagram.book()` | `"area"`, `"class"`; `"plddt"` for a predicted model |
| `Diagram.pocket()` | `"area"`, `"class"`, `"contacts"`; `"plddt"` for a predicted model |

Pointing at a residue in one panel lights it up in the others; `interactive=False` turns that off. `theme=` and
`colors=` work as for `render()`. The surface pictures and the 3D view stay light unless you also pass
`pictures="dark"`, as the dark versions on this page do (not with `theme="auto"`). A figure with pictures takes a few
seconds and 150 to 250 KB, its pictures stored as WebP; `surfaces="png"` stores them as PNG, two to four times the
size. `Interface.book(surfaces=False)` draws the flat map alone, without pictures (panel d; `panels=` can then be
`"d"` only); the figures of a ligand always have their pictures. `panels=` keeps some of the four panels of a book,
each as it is in the whole, with a key of what they hold; `data["book"]["panels"]` says which, and is there only
where fewer than four are drawn. `Interface.book(show_chain="always")` names every residue with its chain and
`"never"` none, as `render()` does; by default (`"auto"`) a residue carries its chain where its participant has
several.

`sticks()` turns the ligand as the diagram has it. `lean=` leans its plane: by default a few degrees where that
uncovers what lies in front of or behind it, `lean=0` not at all, or two angles in degrees (back, to the side).
`kinds=["hbond", "saltbridge"]` keeps those kinds of contact and the residues that make them (`metal`, `saltbridge`,
`pi_cation`, `hbond`, `water_bridge`, `halogen`, `pi_stacking`, `hydrophobic`), and `backdrop=True` draws the
protein behind the middle of the ligand under the sticks, cut and pale.

The pictures have one pixel for each unit of the figure: about 120 to the inch when a figure fills a page 17 cm
wide. Text and lines are drawn as lines and stay sharp at any size. For a figure printed large, `resolution=2` or
`3` gives the pictures two or three times the pixels each way and changes nothing else; a book then takes about
20 seconds or a minute and 300 or 450 KB.

On the command line, `bindview book`, `bindview pocket` and `bindview sticks` draw the same figures. A book is of a
ligand with `--ligand` and of an interface with `--between`, its contacts found as `render` and `interface` find
them. Each keyword is a flag of the same name (`panels="cd"` is `--panels cd`, `frame_label=None` is
`--no-frame-label`, `interactive=False` is `--no-interactive`), and `--json` prints what the figure holds, the
camera of `sticks` too. Colours of your own, `colour={residue: kind}`, are for Python only.

```bash
bindview book testdata/kit_imatinib/model.cif.gz --ligand STI --smiles-from meta.json --resolution 3 -o book.svg
bindview book testdata/fab_lysozyme/model.cif.gz --between H+L C --distances-only --colour region -o hel_book.svg
bindview sticks testdata/kit_imatinib/model.cif.gz --ligand STI --smiles-from meta.json --backdrop --json -o sticks.svg
```

## The look

### Styles and options

| `style="detailed"` (default) | `style="schematic"` | residue by residue |
|---|---|---|
| <picture><source media="(prefers-color-scheme: dark)" srcset="images/detailed.dark.svg"><img src="images/detailed.light.svg" alt="detailed style"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="images/schematic.dark.svg"><img src="images/schematic.light.svg" alt="schematic style"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="images/mixed.dark.svg"><img src="images/mixed.light.svg" alt="some residues as atoms, the others as bubbles"></picture> |
| the atoms that make each contact | residues as bubbles, the pocket lined by its contacts | `residues={"Thr670": "atoms", "Cys673": "atoms", "*": "bubbles"}` |

A style is a set of options, and each option can be changed in either style. `bindview.options()` lists them all with
their defaults; `bindview.options("legend")` lists those that mention a word.

```python
import bindview

print(bindview.options("legend"))
column = dia.render(style="schematic", distance_labels="all", bare=True, figure_width_mm=85, title="Imatinib in c-Kit")
```

A figure is drawn only if its smallest text prints at 5 pt (`min_font_pt`) on a page of `figure_width_mm` by
`figure_height_mm` (180 by 240 mm by default). `bare=True` leaves out the text around the drawing; it stays in
`result.notes`.

### Colours and themes

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="images/start_page.dark.svg"><img src="images/start_page.light.svg" width="420" alt="the schematic in the contrast colours, for a column of 85 mm"></picture></p>

`theme="dark"` draws for a dark background; `theme="auto"` puts both into one file, which follows the reader's
setting. `colors="contrast"` (above) keeps the kinds of residue apart for every kind of colour vision. For colours of
your own, change a palette:

```python
from bindview import DARK, LIGHT

dia.render(colors="contrast", theme="dark")
dia.render(theme=LIGHT.with_(hbond="#1f77b4", hydrophobic="#2ca02c"))
dia.render(theme=DARK.with_(hbond="#7fb8e6"), background=False)
```

A palette passed as `theme=` is one theme only. To have your colours in light and dark, register both under a name,
then use it like `"contrast"`:

```python
from bindview.theme import SCHEMES

SCHEMES["house"] = (LIGHT.with_(name="house", hbond="#1f77b4"), DARK.with_(name="house-dark", hbond="#7fb8e6"))
dia.render(colors="house", theme="auto")
```

### Arranging by hand

| the page `dia.arrange()` opens | the figure after four moves |
|---|---|
| <picture><source media="(prefers-color-scheme: dark)" srcset="images/screens/arrange.dark.png"><img src="images/screens/arrange.light.png" alt="the page for arranging a figure by hand, in a browser"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="images/arranged.dark.svg"><img src="images/arranged.light.svg" alt="imatinib in c-Kit, arranged by hand"></picture> |

`dia.arrange()` opens the figure in your browser (served only on your own machine). Drag a residue or the key; with a
residue selected, the mouse wheel or <kbd>r</kbd> turns it, <kbd>f</kbd> flips it, the arrow keys nudge it and a
double click puts it back. Lines and labels follow each move; *Done* returns the new layout.
`dia.arrange("arrange.html")` writes the page to a file instead. The same moves in code:

```python
dia.arrange("arrange.html")
graph = dia.render().graph
graph.move("Leu595", 40, -30)       # right and down, in the units of the figure
graph.rotate("Thr670", 35)          # degrees, clockwise: a residue drawn with its atoms
graph.flip("Glu640")
graph.move("legend", 0, 20)
arranged = dia.render(graph=graph, on_unreadable="render")
```

On the command line: `--arrange` (the browser), `--arrange-page arrange.html`, and `--layout` to draw from a saved
layout ([Reproducing a figure](#reproducing-a-figure)). If a move makes two things overlap, `result.quality` says so.

### Figures in a web page

Put a figure's SVG into the page itself (not as an `<img>`), and with `interactive=True` it answers the pointer: the
residue under it keeps its contacts while the rest fades. It needs no script, so as a file the figure stays plain.
`data-active="640"` on the `<svg>` does the same from your own code. With `theme="auto"`, the figure follows the
reader's light or dark setting. For several figures on one page, put the style sheet in the page once:

```python
figures = [dia.render(theme="auto", interactive=True, stylesheet="external"),
           dia.render(style="schematic", theme="auto", interactive=True, stylesheet="external")]
page = f"<style>{bindview.stylesheet(figures)}</style>" + "".join(f.svg for f in figures)
Path("page.html").write_text(f"<!doctype html><meta charset='utf-8'><body>{page}</body>")
```

## Many structures, the command line

### Reports

`bindview report` looks at a model, or a folder of them, says what it finds (chains, peptides, small molecules, ions,
waters, models) and draws a figure of each, with the code that draws it: copy the code and change it.
Under each figure, the same object is drawn again: in the other style, in the colours of pLDDT where the model
states it, as a figure that answers the pointer, and opened like a book (coloured by PAE where an interface has it).
A model of AlphaFold Server brings its PAE and ipTM along: `<job>_full_data_<n>.json` and
`<job>_summary_confidences_<n>.json` beside `<job>_model_<n>.cif`, paired by the number.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="images/screens/report.dark.png"><img src="images/screens/report.light.png" width="720" alt="the report of c-Kit with imatinib: what the file holds, and the figure with its code"></picture></p>

```bash
bindview report testdata/kit_imatinib -o report.html
bindview report testdata/interface_pae/afdb_tectb/model.cif.gz --domain N=A:28-124 --domain ZP=A:126-269 -o tectb.html
bindview report testdata/u1a_rna/model.cif.gz --look
```

The page opens with its title, `Exploratory report: <input>`, and says what was found; then come the figures, each
under its code, and what was found and not drawn, with why. `--smiles STI=...` gives a ligand's SMILES, `--look`
only lists what it finds, and `--each` draws every complex in a
folder, with an index page and a CSV. From Python: `bindview.report.survey(path)`, then `.draw()` and `.html()`.

### The command line

`bindview render` draws a ligand in its pocket, `interface` two chains, `book`, `pocket` and `sticks` the figures in
[three dimensions](#opened-like-a-book-and-in-three-dimensions), `basepairs` two strands, `compare` ligands of one
pocket, `fingerprint` writes contacts as CSV, and `report` surveys a file. Most Python options are flags
(`solvent_sites=True` is `--solvent-sites`); `bindview COMMAND --help` lists them. `--json` prints the status, warnings
and notes. The exit status is 0 when a figure was written, 3 when it would not be legible at that size (never so for
a figure in three dimensions), 2 on an error.

### Reproducing a figure

The same input gives the same SVG on one platform with one RDKit release. Save a layout as JSON to draw it again
exactly, without laying it out anew:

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

A layout belongs to one diagram, style and set of options. Note `bindview.__version__` and `rdkit.__version__` with
any figure you will want to draw again; `pip install bindview==0.5.0`, say, installs that version again.

## Statuses and what to do

| you see | it means | what to do |
|---|---|---|
| `ok` | the figure you asked for | |
| `empty` | no contacts: the figure says so and lists the residues within 4.5 Å | check the table and the ligand |
| `degraded` | drawn, with something left out or assumed; `result.warnings` says what | give a SMILES; fix the rows that could not be placed |
| `unreadable` | too small to read at that size: a table of the contacts instead | a wider page, `style="schematic"`, or `on_unreadable="render"` |
| `DetectionUnavailableError` | PLIP was asked for but is not installed | give a table, use `"distances"`, or install PLIP |
| `LigandNotFoundError` | the ligand name matches no residue, or several | name it as `"chain:number"` |
| `LigandBuildError` | the SMILES does not fit the model | see [SMILES](#smiles) |
| `InteractionError` | a row of the table is malformed; the message gives its line | fix the table |
| `GraphError` | a saved layout belongs to another diagram, style or options | lay it out again |
| lines thin, pale and marked `?` | pLDDT below 50 at one end of the contact | nothing: it is what the model says |
| a residue marked `†` | it lies outside the contacts you gave | |

Nothing found is never an error. bindview reads no environment variables and fetches nothing from the network. Its
core needs only RDKit, NumPy and Pillow (all permissively licensed); PLIP (GPL-2.0) is imported only when you ask for
a detection, and a caller that brings its own tables runs no GPL code.
