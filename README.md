<h1 align="center">bindview</h1>

<p align="center">
  <img src="docs/images/badges/version.svg" alt="version"> <img src="docs/images/badges/python.svg" alt="Python">
  <img src="docs/images/badges/rdkit.svg" alt="RDKit"> <img src="docs/images/badges/numpy.svg" alt="NumPy">
  <img src="docs/images/badges/licence.svg" alt="licence">
  <a href="https://doi.org/10.5281/zenodo.24568132"><img src="docs/images/badges/doi.svg" alt="DOI 10.5281/zenodo.24568132"></a>
  <a href="https://colab.research.google.com/github/jakob-steuer/bindview/blob/main/notebooks/try_bindview.ipynb"><img src="docs/images/badges/colab.svg" alt="Open in Colab"></a>
</p>

<p align="center">
  <b>Publication-quality figures of molecular interactions:<br>small molecules, peptides, RNA, DNA and proteins, from one structure to an ensemble.</b><br>
  From experimental or predicted structures to SVG, in Python or on the command line.
</p>

<p align="center">
  <a href="#install">Install</a> · <a href="#quick-start">Quick start</a> · <a href="#figures">Figures</a> ·
  <a href="docs/getting-started.md">Getting started</a> · <a href="docs/manual.md">Manual</a> · <a href="docs/api.md">API</a> · <a href="docs/reference.md">Reference</a>
</p>

- **Every figure in one command**: `bindview report model.cif` draws all a file allows, each with its code. Or try it in Colab, with nothing to install.
- **Pockets and interfaces in 3D**: opened like a book, beside a flat map of their residues.
- **Confidence, where the file states it**: pLDDT, PAE and ipSAE of models from AlphaFold 3, Boltz or the AlphaFold database.
- **Readable in print**: nothing overlaps and no text is under 5 pt at your page width; otherwise you get a table of the contacts.
- **Yours to change**: colours, themes and layout, in code or by dragging residues in a browser.

## Install

```bash
pip install bindview
pip install -U bindview  # to upgrade
```

Needs Python 3.12 or newer, on macOS or Linux; RDKit and NumPy come with it. Detecting contacts with
[PLIP](https://github.com/pharmai/plip) is optional (GPL-2.0): `pip install "bindview[plip]"`. Without PLIP, bindview
finds contacts from distances, or draws a table of contacts you give it.

## Quick start

Fetch an entry from the PDB and draw its ligand. You need the file, the ligand's residue name and its SMILES:

```python
from urllib.request import urlretrieve
from bindview import Diagram

urlretrieve("https://files.rcsb.org/download/1T46.cif.gz", "1T46.cif.gz")      # c-Kit with imatinib
dia = Diagram.from_structure("1T46.cif.gz", ligand="STI", interactions="distances",
                             smiles="Cc1ccc(cc1Nc2nccc(n2)c3cccnc3)NC(=O)c4ccc(cc4)CN5CCN(CC5)C")
dia.render_svg("imatinib.svg")
```

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/start.dark.svg"><img src="docs/images/start.light.svg" width="560" alt="imatinib in c-Kit, the figure the quick start draws"></picture></p>

Or from the command line, on the same file:

```bash
bindview render 1T46.cif.gz --ligand STI --distances-only -o imatinib.svg \
    --smiles "Cc1ccc(cc1Nc2nccc(n2)c3cccnc3)NC(=O)c4ccc(cc4)CN5CCN(CC5)C"
```

**[Getting started](docs/getting-started.md)** continues from here in five short steps, each with its picture. For a
file of your own, `bindview report model.cif -o report.html` draws every figure it can, each with its code.

## Figures

Each picture is drawn by the code under it, run from the root of a clone of this repository
(`git clone https://github.com/jakob-steuer/bindview`), without the text around it (`bare=True`; dark:
`theme="dark", pictures="dark"`). Click one to open it; most respond to the pointer. `case()` loads a folder of
[`testdata`](testdata): a PDB entry, its ligand's SMILES and the contacts PLIP found.

<!-- runs -->
```python
import json, sys
from bindview import (BasePairs, Comparison, Diagram, Ensemble, Interface, Structure, read_models,
                      read_rnapolis_pairs, read_rnapolis_stacks, read_structure)
from bindview.distance_table import interface_contacts

def case(slug, model=None, interactions=None, **options):
    folder = f"testdata/{slug}"
    lig = json.load(open(f"{folder}/meta.json"))["ligand"]
    return Diagram.from_structure(model or f"{folder}/model.cif.gz", lig["residue_name_in_cif"], lig["smiles"],
                                  interactions or f"{folder}/interactions.tsv", name=lig["name"], **options)
```

### A ligand in its pocket

<table><tr>
<td width="50%" align="center" valign="top"><a href="docs/images/readme/detailed.live.svg?raw=true"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/detailed.dark.svg"><img src="docs/images/readme/detailed.light.svg" alt="imatinib in c-Kit, with the atoms that make the contacts"></picture></a><br><b>Detailed</b><br><sub>the atoms that make the contacts</sub></td>
<td width="50%" align="center" valign="top"><a href="docs/images/readme/schematic.live.svg?raw=true"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/schematic.dark.svg"><img src="docs/images/readme/schematic.light.svg" alt="the same with residues as bubbles"></picture></a><br><b>Schematic</b><br><sub>residues as bubbles, the pocket lined by its contacts</sub></td>
</tr></table>

<!-- draws: detailed schematic -->
```python
kit = case("kit_imatinib")                                  # imatinib in c-Kit (1T46)
kit.render()
kit.render(style="schematic")
```

### Confidence of a prediction

On the left, imatinib in c-Kit as Boltz-2 predicts it; on the right, two domains of an AlphaFold database model.
The [manual](docs/manual.md#confidence-of-a-prediction) shows the other ways to draw pLDDT and PAE.

<table><tr>
<td width="50%" align="center" valign="top"><a href="docs/images/readme/glow.live.svg?raw=true"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/glow.dark.svg"><img src="docs/images/readme/glow.light.svg" alt="imatinib in c-Kit as Boltz-2 predicts it, on a glow in the colour of its pLDDT"></picture></a><br><b>pLDDT as a glow</b><br><sub>Boltz-2's model of 1T46: every atom at 90 or more</sub></td>
<td width="50%" align="center" valign="top"><a href="docs/images/readme/ipsae.light.svg"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/ipsae.dark.svg"><img src="docs/images/readme/ipsae.light.svg" alt="two domains opened like a book, in the colours of ipSAE"></picture></a><br><b>ipSAE on the opened interface</b><br><sub>two domains the model places with confidence</sub></td>
</tr></table>

<!-- draws: glow ipsae -->
```python
boltz = case("kit_imatinib", "testdata/kit_imatinib_boltz2/model.cif.gz", "distances")      # 1T46 by Boltz-2
boltz.render(plddt_colors=True)
fah = "testdata/interface_pae/afdb_fah"                     # fumarylacetoacetase, cut between its domains
model = read_structure(f"{fah}/model.cif.gz").split("A", {"N": (18, 115), "C": (123, 412)})
domains = Interface(model, ["N-terminal domain=N", "catalytic domain=C"], interface_contacts(model, ["N"], ["C"]),
                    pae=f"{fah}/predicted_aligned_error.json.gz", ipsae=True)
domains.book(colour="ipsae")
```

### Waters and ions

<table><tr>
<td width="50%" align="center" valign="top"><a href="docs/images/readme/water.live.svg?raw=true"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/water.dark.svg"><img src="docs/images/readme/water.light.svg" alt="a steroid with a predicted water between ligand and protein"></picture></a><br><b>Predicted water</b><br><sub>marked as predicted, in a model without waters</sub></td>
<td width="50%" align="center" valign="top"><a href="docs/images/readme/ion.live.svg?raw=true"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/ion.dark.svg"><img src="docs/images/readme/ion.light.svg" alt="celecoxib held by a zinc ion and three histidines"></picture></a><br><b>An ion that bridges</b><br><sub>celecoxib on the zinc of carbonic anhydrase II</sub></td>
</tr></table>

<!-- draws: water ion -->
```python
r1881 = read_structure("testdata/ar_r1881/model.cif.gz")    # R1881 in the androgen receptor (2AO6)
dry = Structure([a for a in r1881.atoms if a.resname != "HOH"])        # its crystal waters taken out
case("ar_r1881", dry, "distances").render(solvent_sites=True)
case("ca2_celecoxib", ions=True).render()                    # 1OQ5
```

### The pocket in 3D

<table><tr>
<td width="50%" align="center" valign="top"><a href="docs/images/readme/opened.light.svg"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/opened.dark.svg"><img src="docs/images/readme/opened.light.svg" alt="c-Kit cut open along imatinib"></picture></a><br><b>Opened like a book</b><br><sub>the ligand, both halves of the pocket, and a flat map</sub></td>
<td width="50%" align="center" valign="top"><a href="docs/images/readme/enclosed.light.svg"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/enclosed.dark.svg"><img src="docs/images/readme/enclosed.light.svg" alt="the pocket of R1881, cut through"></picture></a><br><b>An enclosed ligand</b><br><sub>cut along its own plane</sub></td>
</tr></table>

<!-- draws: opened enclosed -->
```python
kit.book()                         # Interface.book() opens two proteins the same way
case("ar_r1881").pocket()          # Diagram.sticks() draws the contacts as sticks instead
```

### Several ligands

<table><tr>
<td width="50%" align="center" valign="top"><a href="docs/images/readme/difference.live.svg?raw=true"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/difference.dark.svg"><img src="docs/images/readme/difference.light.svg" alt="two ligands of the androgen receptor, compared residue by residue"></picture></a><br><b>What differs</b><br><sub>a steroid and bicalutamide on one frame of residues</sub></td>
<td width="50%" align="center" valign="top"><a href="docs/images/readme/several.light.svg?raw=true"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/several.dark.svg"><img src="docs/images/readme/several.light.svg" alt="three steroids in one pocket as sticks"></picture></a><br><b>In 3D (a sketch)</b><br><sub>three corticosteroids in one pocket, and what they share</sub></td>
</tr></table>

<!-- draws: difference several -->
```python
Comparison([case("ar_r1881"), case("ar_bicalutamide")]).render(view="difference")

sys.path.insert(0, "prototype/ppi_openbook")      # a sketch, not part of the package
import interact3d
interact3d.several([case(s) for s in ("gr_dexamethasone", "gr_mometasone", "gr_budesonide")])
```

### Ensembles

<table><tr>
<td width="50%" align="center" valign="top"><a href="docs/images/readme/samples.live.svg?raw=true"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/samples.dark.svg"><img src="docs/images/readme/samples.light.svg" alt="AP5A in adenylate kinase over 20 samples of BioEmu 2"></picture></a><br><b>Samples of a prediction</b><br><sub>20 of BioEmu 2, each ring the share that touches its residue</sub></td>
<td width="50%" align="center" valign="top"><a href="docs/images/readme/trajectory.live.svg?raw=true"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/trajectory.dark.svg"><img src="docs/images/readme/trajectory.light.svg" alt="a ligand in RNA with the share of the frames on every contact"></picture></a><br><b>One frame, with the shares of all</b><br><sub>each contact with the share of 4,001 frames that make it</sub></td>
</tr></table>

<!-- draws: samples trajectory -->
```python
ap5a = ("Nc1ncnc2n(cnc12)[C@@H]3O[C@H](COP(O)(=O)OP(O)(=O)OP(O)(=O)OP(O)(=O)OP(O)(=O)OC[C@H]4O[C@H]([C@H](O)"
        "[C@@H]4O)n5cnc6c(N)ncnc56)[C@@H](O)[C@H]3O")
samples = read_models("testdata/ensemble_bioemu2/ake_ap5a.pdb.gz")        # adenylate kinase with AP5A
Ensemble.from_structures(samples, "AP5", ap5a, "distances", ensemble="20 samples of BioEmu 2").consensus().render()

sys.path.insert(0, "prototype/md_occupancy")      # bindview reads no trajectory: a sketch counts the contacts
import occupancy

md = occupancy.load("testdata/md/riboswitch_bisguanidine/simulation_1.json")
frames = md.state("all")
Diagram.from_structure(frames.frame, "BGD", md.smiles, frames.records, ensemble=frames.of).render()
```

### RNA and DNA

<table><tr>
<td width="50%" align="center" valign="top"><a href="docs/images/readme/rna.live.svg?raw=true"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/rna.dark.svg"><img src="docs/images/readme/rna.light.svg" alt="a ligand in a riboswitch, with bases and phosphates"></picture></a><br><b>A ligand in RNA</b><br><sub>a riboswitch, down to its bases</sub></td>
<td width="50%" align="center" valign="top"><a href="docs/images/readme/basepairs.live.svg?raw=true"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/basepairs.dark.svg"><img src="docs/images/readme/basepairs.light.svg" alt="two RNA hairpins with the ligand between them"></picture></a><br><b>Base pairs</b><br><sub>two hairpins, and the ligand between their loops</sub></td>
</tr></table>

<!-- draws: rna basepairs -->
```python
folder = "testdata/nucleic/riboswitch_bisguanidine"
model = read_structure(f"{folder}/model.pdb")
smiles = json.load(open(f"{folder}/meta.json"))["ligand"]["smiles"]
Diagram.from_structure(model, "BGD", smiles, f"{folder}/interactions.tsv").render()

found = f"{folder}/basepairs.rnapolis.json"
BasePairs(model, ["A", "B"], read_rnapolis_pairs(found), stacks=read_rnapolis_stacks(found),
          contacts=interface_contacts(model, ["A"], ["B"], stacking=True),
          ligand="BGD", ligand_contacts=f"{folder}/interactions.tsv").render()
```

### Peptides and proteins

`Interface.book()` opens two chains like a book. The second picture, how an interface falls into regions, is a sketch.

<table><tr>
<td width="50%" align="center" valign="top"><a href="docs/images/readme/groove.light.svg"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/groove.dark.svg"><img src="docs/images/readme/groove.light.svg" alt="a peptide in the groove of HLA-A2, opened"></picture></a><br><b>A peptide in its groove</b><br><sub>HLA-A2 with a nonamer (3MRE), opened like a book</sub></td>
<td width="50%" align="center" valign="top"><a href="docs/images/readme/regions.svg"><img src="docs/images/readme/regions.svg" alt="an antibody on lysozyme, the interface in regions"></a><br><b>An interface in regions</b><br><sub>HyHEL-10 on lysozyme (3D9A), and how its regions are found</sub></td>
</tr></table>

<!-- draws: groove regions -->
```python
mhc = read_structure("testdata/mhc_peptide/model.cif.gz")
Interface(mhc, ["HLA-A2=A", "peptide GLCTLVAML=P"], interface_contacts(mhc, ["A"], ["P"])).book()

import book, regions                               # the sketch, in prototype/ppi_openbook
regions.figure(book.load("testdata/fab_lysozyme/model.cif.gz", ["H", "L"], ["C"], names=("HyHEL-10 Fab", "lysozyme")))
```

## Where to look

| I want to … | |
|---|---|
| draw my first figure, step by step | [Getting started](docs/getting-started.md) |
| do one task: contacts, predictions, interfaces, variants, ensembles, RNA, 3D, the look | [Manual](docs/manual.md) |
| see every option and what it does | [API](docs/api.md), or `bindview.options()` in Python |
| know the rules, the thresholds and the limits | [Reference](docs/reference.md) |
| read or write a figure's layout as JSON | [Graph schema](docs/graph-schema.md) |
| draw from the command line | `bindview --help`, `bindview render --help` |

## Good to know

- Give the **SMILES** where you can: coordinates alone do not say which bond is double.
- A figure shows **what the model has**. It cannot know of a missing cofactor, partner chain or water.
- bindview computes **no score**. Thin lines mean weak support, not weak binding.
- `result.status` says how it went (`ok`, `empty`, `degraded`, `unreadable`) and `result.warnings` why, in words.

## Licence and citation

MIT ([LICENSE](LICENSE)). The core needs only RDKit, NumPy (both BSD) and Pillow (MIT-CMU); PLIP (GPL-2.0) is imported
only when you ask for it. The test data are open, and [NOTICE](NOTICE) names their sources. Cite bindview by its DOI,
[10.5281/zenodo.24568132](https://doi.org/10.5281/zenodo.24568132), or with [CITATION.cff](CITATION.cff). Changes:
[CHANGELOG.md](CHANGELOG.md).
