"""Where a template of several pieces lies on the atoms of a model (:mod:`bindview.substruct`).

RDKit's substructure search takes a query of several pieces as one graph; on the residues of one side of an
interface it searched for hours for a match that was there, and the figure was never drawn. Found piece by piece,
the matches have to be exactly RDKit's, in RDKit's order, wherever RDKit's search finishes: of the ways a group
whose ends are alike can lie (the two oxygens of a carboxylate), the first is the one that is drawn.
"""

from __future__ import annotations

import random

import pytest
from rdkit import Chem

import conftest

import bindview.ligand as ligand
from bindview.substruct import first_match, matches

#: Templates of several pieces: a salt, residues of a chain that are not joined, pieces that fit inside others.
PIECES = (
    "CC(=O)[O-].[Na+]",
    "c1ccccc1.c1ccccc1.O.O",
    "NCC(=O)O.NC(C)C(=O)O.NC(CC(C)C)C(=O)O.NC(CC(C)C)C(=O)O",
    "OC(=O)CCC(N)C(=O)O.OC(=O)CC(N)C(=O)O.NCCCCC(N)C(=O)O.NC(CC(C)C)C(=O)O",
    "CCCC.CCCC.CCCC.CCCCCCCCCCCC",
)


def shuffled(mol: Chem.Mol, seed: int) -> Chem.Mol:
    """The same molecule with its atoms in another order, as a model's atoms are not in the template's."""
    order = list(range(mol.GetNumAtoms()))
    random.Random(seed).shuffle(order)
    return Chem.RenumberAtoms(mol, order)


def rdkit_s(target: Chem.Mol, query: Chem.Mol, most: int = 1000) -> tuple:
    return tuple(target.GetSubstructMatches(query, uniquify=False, maxMatches=most))


@pytest.mark.parametrize("smiles", PIECES)
@pytest.mark.parametrize("seed", range(4))
def test_the_matches_are_rdkit_s_in_rdkit_s_order(smiles, seed):
    query = Chem.MolFromSmiles(smiles)
    target = shuffled(query, seed)
    assert matches(target, query, 1000) == rdkit_s(target, query)
    assert matches(target, query, 7) == rdkit_s(target, query, 7)
    assert first_match(target, query) == tuple(target.GetSubstructMatch(query))


@pytest.mark.parametrize("seed", range(4))
def test_pieces_that_a_clash_joins_in_the_model(seed):
    """Atoms of two residues that lie on top of each other are bonded in the model and not in the template: two
    pieces of the template then lie in one piece of the model."""
    query = Chem.MolFromSmiles("NCC(=O)O.NC(C)C(=O)O.NC(CC(C)C)C(=O)O")
    joined = Chem.RWMol(query)
    joined.AddBond(4, 5, Chem.BondType.SINGLE)               # the hydroxyl O of glycine with the N of alanine
    model = joined.GetMol()
    Chem.SanitizeMol(model)
    target = shuffled(model, seed)
    assert len(Chem.GetMolFrags(target)) == len(Chem.GetMolFrags(query)) - 1
    assert matches(target, query, 1000) == rdkit_s(target, query)
    assert first_match(target, query) == tuple(target.GetSubstructMatch(query))


def test_a_query_rdkit_s_search_does_not_finish():
    """Six butanes, then a chain of 24 carbons; in the model the chain comes first. RDKit lays the butanes along the
    chain and goes back through every way of doing so: it found no match in 20 s, where this takes half a second. Piece by piece the chain is the
    chain, and the butanes are the butanes."""
    query = Chem.MolFromSmiles(".".join(["CCCC"] * 6 + ["C" * 24]))
    target = Chem.MolFromSmiles(".".join(["C" * 24] + ["CCCC"] * 6))
    ways = matches(target, query, 1000)
    assert len(ways) == 1000 and all(sorted(w) == list(range(48)) for w in ways)
    first = first_match(target, query)
    assert sorted(first[24:]) == list(range(24)) and first == ways[0]


def test_fewer_or_more_atoms_than_the_model():
    """A template of fewer atoms than the model is RDKit's own search; one of more has no match at all."""
    query = Chem.MolFromSmiles("CCO.N")
    larger = Chem.MolFromSmiles("CCO.N.C")
    assert matches(larger, query, 1000) == rdkit_s(larger, query)
    assert matches(query, larger, 1000) == () and first_match(query, larger) == ()


@pytest.mark.parametrize("case", [("thrombin_hirudin", "A", "B"), ("fab_lysozyme", ["H", "L"], "C")])
def test_an_interface_is_built_on_rdkit_s_matches(case, monkeypatch):
    """Every match made while an interface is built, against RDKit's own: the residues of its spine are a template
    of several pieces."""
    pieces = []

    def both(target, query, most):
        ours = matches(target, query, most)
        assert ours == rdkit_s(target, query, most)
        pieces.append(len(Chem.GetMolFrags(query)))
        return ours

    def first(target, query):
        ours = first_match(target, query)
        assert ours == tuple(target.GetSubstructMatch(query))
        return ours

    monkeypatch.setattr(ligand, "matches", both)
    monkeypatch.setattr(ligand, "first_match", first)
    conftest.chains_interface(*case)
    assert pieces and max(pieces) > 1
