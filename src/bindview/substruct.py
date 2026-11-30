"""Where a molecule of several pieces lies on the atoms of another: RDKit's matches, found piece by piece.

RDKit's substructure search takes a query of several pieces (the residues of one side of an interface, which are
seldom all joined) as one graph. Where a small piece of it also fits inside a larger piece of the target, the search
puts it there, later finds no room for the larger piece, and goes back through every placement of the pieces before
it. On the 30 residues of an interface that can take hours, or longer, though the query fits the target exactly.

:func:`matches` gives what RDKit gives, the same matches in the same order, without that search. Each piece is
placed on its own, which RDKit does quickly and in the order its search would place it; the pieces are then put
together depth first in the order RDKit's search takes them (by their first atom), and a branch is given up as
soon as it cannot be completed. That is said exactly where the query has as many atoms as the target, so that
every match covers every atom of the target: then a piece of the target is covered by pieces of the query whose
sizes add up to its own, and a branch in which some piece of the target can no longer be so covered is given up.
Every other query is RDKit's own search, as before.
"""

from __future__ import annotations

from rdkit import Chem

__all__ = ["first_match", "matches"]

#: The most places one piece of a query is looked for alone; with more, RDKit's own search is used.
PLACES = 100_000


def matches(target: Chem.Mol, query: Chem.Mol, most: int) -> tuple[tuple[int, ...], ...]:
    """``target.GetSubstructMatches(query, uniquify=False, maxMatches=most)``: found piece by piece where the
    query has several pieces and as many atoms as the target, else by that call."""
    found = _piecewise(target, query, most)
    if found is None:
        return tuple(target.GetSubstructMatches(query, uniquify=False, maxMatches=most))
    return found


def first_match(target: Chem.Mol, query: Chem.Mol) -> tuple[int, ...]:
    """``target.GetSubstructMatch(query)``, the first match or none: found piece by piece where the query has
    several pieces and as many atoms as the target, else by that call."""
    found = _piecewise(target, query, 1)
    if found is None:
        return tuple(target.GetSubstructMatch(query))
    return found[0] if found else ()


def _piecewise(target: Chem.Mol, query: Chem.Mol, most: int) -> "tuple[tuple[int, ...], ...] | None":
    """The first ``most`` matches, piece by piece; ``None`` where that is not said exactly (a query of one piece,
    or of fewer atoms than the target), and RDKit's own search is to be used."""
    pieces: list[tuple[int, ...]] = []
    mols = Chem.GetMolFrags(query, asMols=True, sanitizeFrags=False, fragsMolAtomMapping=pieces)
    if len(mols) < 2 or any(list(p) != sorted(p) for p in pieces):
        return None
    n = query.GetNumAtoms()
    if n > target.GetNumAtoms():
        return ()                                           # no atom of the target can take two of the query
    if n < target.GetNumAtoms():
        return None
    places = [target.GetSubstructMatches(m, uniquify=False, maxMatches=PLACES) for m in mols]
    if any(len(p) >= PLACES for p in places):
        return None
    if any(not p for p in places):
        return ()
    return _together(target, pieces, places, n, most)


def _together(target: Chem.Mol, pieces: list[tuple[int, ...]], places: list[tuple[tuple[int, ...], ...]], n: int,
              most: int) -> tuple[tuple[int, ...], ...]:
    """The pieces put together, depth first, in the order of their first atoms in the query."""
    part = [0] * target.GetNumAtoms()                       # the piece of the target each atom is in
    for k, atoms in enumerate(Chem.GetMolFrags(target)):
        for a in atoms:
            part[a] = k
    free = [0] * (max(part) + 1)
    for k in part:
        free[k] += 1
    order = sorted(range(len(pieces)), key=lambda k: pieces[k][0])
    rank = {k: d for d, k in enumerate(order)}
    size = [len(p) for p in pieces]
    # Every place: its piece of the query, its atoms, the piece of the target it lies in (a piece is connected).
    owner: list[int] = []
    spots: list[tuple[int, ...]] = []
    within: list[int] = []
    by_atom: list[list[int]] = [[] for _ in part]
    for k, its in enumerate(places):
        for spot in its:
            for a in spot:
                by_atom[a].append(len(spots))
            owner.append(k)
            spots.append(spot)
            within.append(part[spot[0]])
    first = [0] * (len(pieces) + 1)                         # the places of piece k are first[k]:first[k + 1]
    for k in owner:
        first[k + 1] += 1
    for k in range(len(pieces)):
        first[k + 1] += first[k]
    blocked = [0] * len(spots)                              # how many of a place's atoms are taken
    left = [len(p) for p in places]                         # of each piece, the places still open
    # Of each piece of the target, the pieces of the query with a place still open in it, and how many.
    open_in: list[dict[int, int]] = [{} for _ in free]
    for s, k in enumerate(owner):
        open_in[within[s]][k] = open_in[within[s]].get(k, 0) + 1
    way = [0] * n
    found: list[tuple[int, ...]] = []

    def take(spot: int) -> list[int]:
        """Take the atoms of a place; the pieces of the query that lost a place."""
        hit = []
        for a in spots[spot]:
            free[part[a]] -= 1
            for s in by_atom[a]:
                blocked[s] += 1
                if blocked[s] == 1:
                    k = owner[s]
                    left[k] -= 1
                    counts = open_in[within[s]]
                    counts[k] -= 1
                    if not counts[k]:
                        del counts[k]
                    hit.append(k)
        return hit

    def give_back(spot: int) -> None:
        for a in spots[spot]:
            free[part[a]] += 1
            for s in by_atom[a]:
                blocked[s] -= 1
                if blocked[s] == 0:
                    k = owner[s]
                    left[k] += 1
                    counts = open_in[within[s]]
                    counts[k] = counts.get(k, 0) + 1

    def fills(where: int, depth: int) -> bool:
        """Can the atoms still free in this piece of the target be covered by pieces of the query not yet placed,
        each on a place still open there? (Their sizes have to add up to those atoms.)"""
        want = free[where]
        if not want:
            return True
        reach = 1
        cap = (1 << (want + 1)) - 1
        for k in open_in[where]:
            if rank[k] > depth:
                reach = (reach | (reach << size[k])) & cap
        return bool(reach >> want & 1)

    def go(depth: int) -> bool:
        if depth == len(order):
            found.append(tuple(way))
            return len(found) >= most
        k = order[depth]
        were = [w for w in open_in_of(k)]
        for s in range(first[k], first[k + 1]):
            if blocked[s]:
                continue
            hit = take(s)
            if (all(left[j] for j in hit if rank[j] > depth)
                    and fills(within[s], depth) and all(fills(w, depth) for w in were)):
                for q, t in zip(pieces[k], spots[s]):
                    way[q] = t
                if go(depth + 1):
                    give_back(s)
                    return True
            give_back(s)
        return False

    def open_in_of(k: int) -> list[int]:
        """The pieces of the target in which piece k of the query has a place still open."""
        return [w for w, counts in enumerate(open_in) if k in counts]

    if all(fills(w, -1) for w in range(len(free))):
        go(0)
    return tuple(found)
