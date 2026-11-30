# Changelog

## Unreleased

- `Interface.book(colour={residue: kind}, categories={kind: colour}, colour_label=...)`: the open book coloured by kinds of your own, such as what an isoform keeps of an interface and what it loses, each kind in a colour of its own and named in a key of squares. A residue is named as `residues=` names one, and a number that both participants have is refused rather than guessed. The colouring belongs to the one figure, so one `Interface` draws a book for each of many isoforms; `data["book"]["categories"]` counts the residues at the interface of each kind.
- Fixed: an interface whose spine falls into many pieces (the residues of one side, seldom all joined) could take minutes or hours to be built, or never finish. RDKit's substructure search, which lays the SMILES of those residues on their atoms, took the pieces as one graph and went back through every way of placing small pieces inside larger ones. The pieces are now placed one by one, which gives RDKit's matches in RDKit's order, so no figure changes. Of 402 complexes from the AlphaFold database that had run for more than seven minutes, every one is now drawn (a median of 38 s, most of it PLIP's detection); building the interface takes at most 0.3 s of that.

## 0.2.0 - 2026-11-29

- `Interface.book()`: the interface of two participants opened like a book, in four panels (the complex as it stands; opened, both faces to the reader; the face of the first with the atoms of the second on it; the same face as a flat map of residues), from the interface's own contacts, of every kind. Light, dark or `"auto"`, in any colour scheme (`colors=`); pointing at a residue in one panel brings it up in the others, by a style sheet in the figure. The pictures of the surfaces are WebP (about a quarter of the size of PNG), or PNG (`surfaces="png"`), or left out (`surfaces=False`: the flat map alone). Until now a sketch in `prototype/ppi_openbook`. Pillow, which RDKit's package requires, is now named as a dependency: it writes the WebP.
- Three figures of a ligand in its pocket, each of a diagram made from a structure, with the diagram's own contacts. `Diagram.book()`: the open book of a ligand, in the same four panels (the protein cut along the ligand's plane where the two halves show more of what it covers). `Diagram.pocket()`: the diagram, and under it the pocket from its most open side and cut open along the ligand. `Diagram.sticks()`: the diagram, and under it the ligand and the residues it touches as sticks in three dimensions, seen from where the diagram is drawn from, with what a structure viewer needs to show the same (`data["sticks"]["camera"]`). Themes, colour schemes, WebP or PNG pictures and the pointer as for `Interface.book()`; pointing at a residue in the diagram marks it in the panels and the other way round. Until now sketches in `prototype/ppi_openbook`; what is left there (several ligands in one pocket, the harder cases) imports them from the package.
- Fixed: where a model's atoms clash, PLIP could report a "ring" through the backbone of two residues (the C and O of one, the N, CA, C and O of the next) as a pi contact of the first, with the other's atoms as its own, and did so in some processes and not in others (the order of a set, by Python's hash seed). A ring or charged group of the atoms of two residues is now no contact, in every process; detection on such a model gives the same contacts every time.

## 0.1.1 - 2026-11-27

- `bindview compare --min-fraction`: how much of the smallest ligand the common substructure covers to be aligned on, as `Comparison(min_fraction=)` takes it (0.6).
- A colour scheme of your own, light and dark, registered in `bindview.theme.SCHEMES` and asked for by its name (`colors=`), with every theme, `"auto"` too: in the manual, and tested.
- Fixed: a contact named by two or more backbone atoms of an arginine, aspartate, glutamate, lysine or histidine (`N` and `O`, say) raised an `IndexError` in the detailed style; its line now stops at those atoms.

## 0.1.0 - 2026-11-26

bindview draws molecular interaction diagrams as SVG, from a structure file and a table of contacts ([manual](docs/manual.md)).

- A ligand in its pocket, in a detailed style (the atoms that make each contact) and a schematic one (residues as bubbles), or residue by residue in either. Every figure is checked for overlaps and for legible text on the page it is for; one that cannot be read is replaced by a table of its contacts that says why.
- Contacts from a table (tab, comma or semicolon between the fields), from PLIP where it is installed (optional, GPL-2.0, `bindview[plip]`), or from a plain table of heavy-atom distances that needs nothing else (`interactions="distances"`).
- Peptides and strands of RNA or DNA as ligands drawn as chains, ligands in RNA or DNA, covalent ligands, ions that bridge ligand and protein, and predicted water sites, marked as predicted.
- The interface of two chains (`Interface`), with the predicted aligned error of each contact (AlphaFold 3, Boltz, the AlphaFold database with its complexes) and ipSAE; a chain found by the UniProt accession its mmCIF file assigns it (`Structure.chain_of`); two strands of RNA or DNA and their base pairs (`BasePairs`).
- The confidence of a predicted model where the file declares it: pLDDT by line weight or in AlphaFold's colours, ipTM, PAE. The ligand's buried fraction.
- Several ligands of one pocket (`Comparison`: what differs, what they share, fingerprints as CSV) and several models of one complex (`Ensemble`: the share of the models that make each contact, all of them in one figure).
- The layout of a figure as a graph, written as JSON; that of a ligand diagram or of base pairs can be changed and drawn again (`render(graph=...)`, or by dragging in a browser with `Diagram.arrange()`). Figures that answer the pointer (`interactive=True`), light, dark or following the reader (`theme="auto"`), in two colour schemes (`colors="contrast"`).
- The command `bindview`: `render`, `interface`, `basepairs`, `compare`, `fingerprint` and `report`.
