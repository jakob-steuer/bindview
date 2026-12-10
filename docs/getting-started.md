# Getting started

Five short steps take you from a PDB entry to a figure ready for a paper. Run the blocks in order, in an empty folder,
after `pip install bindview`. Each picture shows what the block above it draws.

## 1. A first figure

A figure needs four things: a structure, the ligand in it, the ligand's SMILES and its contacts.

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

| you give | here | it can also be |
|---|---|---|
| the structure | `1T46.cif.gz` | any mmCIF or PDB file, gzipped or not |
| the ligand | `"STI"`, its residue name in the file | `"chain:number"`, such as `"A:1"`, or the chain of a peptide or a strand |
| its SMILES | imatinib's | it gives the bond orders, which the coordinates alone don't |
| the contacts | `"distances"`: found from the positions of the atoms | a table of your own, or PLIP (step 3) |

Build the diagram once, then draw it as often as you like. `render()` does the same as `render_svg()`, but returns the
SVG (`result.svg`) instead of writing a file. `result.status` is `ok`, `empty`, `degraded` or `unreadable`, and
`result.warnings` explains any problem in words. The same from the command line:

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

The default style, `"detailed"`, shows the atoms that make each contact. `"schematic"` shows each residue as a bubble
in the colour of its kind (hydrophobic, polar, charged) and lines the pocket with its contacts. To mix the two, pass
`residues={"Thr670": "atoms", "*": "bubbles"}`.

## 3. Contacts from PLIP, or your own

[PLIP](https://github.com/pharmai/plip) adds hydrogens before it looks for contacts, so it also finds the angles of
hydrogen bonds, salt bridges and waters that bridge. It is optional (GPL-2.0): `pip install "bindview[plip]"`. Then
leave out `interactions`:

```python
detected = Diagram.from_structure("1T46.cif.gz", ligand="STI", smiles=imatinib)       # needs PLIP
detected.render_svg("imatinib_plip.svg")
```

<picture><source media="(prefers-color-scheme: dark)" srcset="images/start_plip.dark.svg"><img src="images/start_plip.light.svg" alt="the same with the contacts that PLIP finds"></picture>

You can also bring contacts from another program or a database: a table with one contact per row and the columns
`type`, `residue_number` and `residue_name` (and `chain`, the atoms and the `distance` where you have them). Pass it as
`interactions="contacts.tsv"` ([Tables of contacts](manual.md#tables-of-contacts)).

## 4. Ready for the page

```python
dia.render_svg("column.svg", style="schematic", figure_width_mm=85, title="Imatinib in c-Kit", colors="contrast")
```

<picture><source media="(prefers-color-scheme: dark)" srcset="images/start_page.dark.svg"><img src="images/start_page.light.svg" alt="the schematic for a column of 85 mm, in the contrast colours"></picture>

bindview checks that the smallest text still prints at 5 pt (`min_font_pt`) at the width you give (`figure_width_mm`,
180 mm by default). If it would not, the result is `unreadable` and a table of the contacts is drawn instead.
`colors="contrast"` keeps the kinds of residue apart for every kind of colour vision, `theme="dark"` draws for a dark
slide, and `bare=True` leaves out the text around the drawing. `bindview.options()` lists every option with its default.
A figure of several panels, such as the open book (`dia.book()`), can be cut down to some of them: `panels="cd"`.

## 5. Arranged by hand

`dia.arrange()` opens the figure in your browser. Drag a residue or the key; with a residue selected, the mouse wheel
turns it, <kbd>f</kbd> flips it and a double click puts it back. *Done* returns the new layout. The same moves in code:

```python
graph = dia.render().graph
graph.move("His790", -40, 0)              # left, in the units of the figure
graph.rotate("Thr670", 35)                # degrees, clockwise
graph.move("Leu595", 0, 20)               # down
dia.render_svg("arranged.svg", graph=graph)
graph.to_json("imatinib.graph.json")      # keep it: render(graph=Graph.from_json(...)) draws it again
```

<picture><source media="(prefers-color-scheme: dark)" srcset="images/start_arranged.dark.svg"><img src="images/start_arranged.light.svg" alt="the first figure with three residues moved by hand"></picture>

## Your own structure

| you have | what to change | more |
|---|---|---|
| a PDB entry | the four characters in the address; the ligand's code and SMILES, both on the ligand's page at rcsb.org | [SMILES](manual.md#smiles) |
| an AlphaFold 3 model | no SMILES needed: the file contains it. pLDDT is read from the file; add the PAE with `pae=` | [Confidence](manual.md#confidence-of-a-prediction) |
| a peptide, or a strand of RNA or DNA | `ligand=` its chain | [Chains](manual.md#peptides-and-nucleic-acids-as-chains) |
| two proteins, or two domains | `Interface` | [Interfaces](manual.md#interfaces-pae-and-ipsae) |
| two strands of RNA or DNA | `BasePairs` | [Base pairs](manual.md#base-pairs) |
| an isoform, a construct or a variant | `absent=`, or `Interface.book(colour=...)` with kinds of your own | [Isoforms and variants](manual.md#isoforms-and-variants) |
| several ligands in one pocket | `Comparison` | [Several ligands](manual.md#several-ligands) |
| BioEmu samples, an NMR bundle, simulation frames | `Ensemble`, `read_models` | [Several models](manual.md#several-models) |
| a file you don't know | `bindview report model.cif -o report.html` shows what it holds and draws each figure, with its code | [Reports](manual.md#reports) |

Next: the [manual](manual.md) covers one task at a time. [api.md](api.md) lists every function and option, and
[reference.md](reference.md) explains the rules and limits.
