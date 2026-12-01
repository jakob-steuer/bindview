# Getting started

From an entry of the PDB to a figure for a paper, in five steps. Every block runs as it stands after
`pip install bindview`, in order, in an empty folder, and the picture under it is what it draws.

## 1. A first figure

A figure needs a structure, the ligand in it, the ligand's SMILES and its contacts:

```python
from urllib.request import urlretrieve
from bindview import Diagram

urlretrieve("https://files.rcsb.org/download/1T46.cif.gz", "1T46.cif.gz")      # c-Kit with imatinib, from the PDB
imatinib = "Cc1ccc(cc1Nc2nccc(n2)c3cccnc3)NC(=O)c4ccc(cc4)CN5CCN(CC5)C"
dia = Diagram.from_structure("1T46.cif.gz", ligand="STI", smiles=imatinib, interactions="distances")
result = dia.render_svg("imatinib.svg")
print(result.status, result.warnings)                                            # ok []
```

<picture><source media="(prefers-color-scheme: dark)" srcset="images/start.dark.svg"><img src="images/start.light.svg" alt="imatinib in c-Kit, its contacts found from distances"></picture>

| what goes in | here | what else it can be |
|---|---|---|
| the structure | `1T46.cif.gz` | mmCIF or PDB, gzipped or not |
| the ligand | `"STI"`, its residue name in the file | `"chain:number"` (`"A:1"`), or the chain of a peptide or a strand |
| its SMILES | imatinib's | it gives the bond orders, which coordinates alone do not |
| the contacts | `"distances"`: from the positions of the heavy atoms | a table, or PLIP (step 3) |

The diagram is built once and drawn as often as you like. `render()` gives the same as `render_svg()` without a file
(`result.svg`). `result.status` is `ok`, `empty`, `degraded` or `unreadable`, and `result.warnings` says why, in words.
The same from the command line:

```bash
curl -O https://files.rcsb.org/download/1T46.cif.gz
bindview render 1T46.cif.gz --ligand STI --distances-only -o imatinib.svg \
    --smiles "Cc1ccc(cc1Nc2nccc(n2)c3cccnc3)NC(=O)c4ccc(cc4)CN5CCN(CC5)C"
```

## 2. Residues as bubbles

```python
dia.render_svg("schematic.svg", style="schematic")
```

<picture><source media="(prefers-color-scheme: dark)" srcset="images/start_schematic.dark.svg"><img src="images/start_schematic.light.svg" alt="the same with residues as bubbles"></picture>

`style="detailed"` (the default) draws the atoms that make each contact, `"schematic"` the residues as bubbles in the
colour of their kind, with the pocket lined by its contacts. `residues={"Thr670": "atoms", "*": "bubbles"}` mixes the two.

## 3. Contacts from PLIP, or your own

[PLIP](https://github.com/pharmai/plip) places the hydrogens, so a hydrogen bond has its angle, and it finds salt
bridges and the waters that bridge. It is optional and under the GPL-2.0: `pip install "bindview[plip]"`. Then leave
`interactions` out:

```python
detected = Diagram.from_structure("1T46.cif.gz", ligand="STI", smiles=imatinib)       # needs PLIP
detected.render_svg("imatinib_plip.svg")
```

<picture><source media="(prefers-color-scheme: dark)" srcset="images/start_plip.dark.svg"><img src="images/start_plip.light.svg" alt="the same with the contacts that PLIP finds"></picture>

Contacts of your own, from another program or a database, are a table with one contact a row: `type`,
`residue_number` and `residue_name`, and where known the `chain`, the atoms and the `distance`.
`interactions="contacts.tsv"` reads it ([Tables of contacts](manual.md#tables-of-contacts)).

## 4. Ready for the page

```python
dia.render_svg("column.svg", style="schematic", figure_width_mm=85, title="Imatinib in c-Kit", colors="contrast")
```

<picture><source media="(prefers-color-scheme: dark)" srcset="images/start_page.dark.svg"><img src="images/start_page.light.svg" alt="the schematic for a column of 85 mm, in the contrast colours"></picture>

A figure is drawn only where its smallest text prints at 5 pt (`min_font_pt`) on a page `figure_width_mm` wide (180 mm
by default); else it is `unreadable`, and a table of the contacts stands in its place. `colors="contrast"` keeps the
kinds of residue apart for every kind of colour vision, `theme="dark"` draws for a dark slide, `bare=True` leaves the
words around the drawing off. `bindview.options()` lists every keyword of `render` with its default.

## 5. Arranged by hand

`dia.arrange()` opens the figure in your browser: drag a residue or the key; with a residue picked, the wheel turns it,
<kbd>f</kbd> flips it, a double click puts it back; *Done* hands the layout back. The same in words:

```python
graph = dia.render().graph
graph.move("His790", -40, 0)              # left, in the units of the figure
graph.rotate("Thr670", 35)                # degrees, clockwise
graph.move("Leu595", 0, 20)               # down
dia.render_svg("arranged.svg", graph=graph)
graph.to_json("imatinib.graph.json")      # to draw it again: render(graph=Graph.from_json(...)), or --layout
```

<picture><source media="(prefers-color-scheme: dark)" srcset="images/start_arranged.dark.svg"><img src="images/start_arranged.light.svg" alt="the first figure with three residues moved by hand"></picture>

## Your own structure

| you have | what changes | more |
|---|---|---|
| an entry of the PDB | its four characters in the address; the ligand's code and SMILES, both on the ligand's page at rcsb.org | [SMILES](manual.md#smiles) |
| a model of AlphaFold 3 | no SMILES needed: the file has it. pLDDT is drawn by itself; `pae=` adds the PAE | [Confidence](manual.md#confidence-of-a-prediction) |
| a peptide, or a strand of RNA or DNA | `ligand=` its chain | [Chains](manual.md#peptides-and-nucleic-acids-as-chains) |
| two proteins, or two domains | `Interface` | [Interfaces](manual.md#interfaces-pae-and-ipsae) |
| two strands of RNA or DNA | `BasePairs` | [Base pairs](manual.md#base-pairs) |
| an isoform, a construct or a variant | `absent=`, or `Interface.book(colour=...)` with kinds of your own | [Isoforms and variants](manual.md#isoforms-and-variants) |
| several ligands of one pocket | `Comparison` | [Several ligands](manual.md#several-ligands) |
| samples of BioEmu, an NMR bundle, frames of a simulation | `Ensemble`, `read_models` | [Several models](manual.md#several-models) |
| a file you do not know | `bindview report model.cif -o report.html`: what it holds, a figure of each, the call under each | [Reports](manual.md#reports) |

Where next: the [manual](manual.md) does one task at a time, [api.md](api.md) lists every name and option, and
[reference.md](reference.md) has the rules, the thresholds and the limits.
