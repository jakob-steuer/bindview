"""What can be seen of a pocket: from the ligand's side of it, and in the two halves of a cut along the ligand."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import model as book
from .surface import PROBE, radii

@dataclass
class Page:
    """One partner's page of the opened book, in numbers (shares of the area its partner covers)."""

    area: float           # Å² that the partner covers
    seen: float
    behind: float
    away: float
    sides: float          # 1: covered from one side, 0: from all around


def _free(p: np.ndarray, i: int, xyz: np.ndarray, reach: np.ndarray, among: np.ndarray) -> np.ndarray:
    env = np.where(among)[0]
    d = np.linalg.norm(xyz[env] - xyz[i], axis=1)
    nb = env[(d < reach[i] + reach[env]) & (env != i)]
    if not len(nb):
        return np.ones(len(p), dtype=bool)
    return (np.linalg.norm(p[:, None, :] - xyz[nb][None, :, :], axis=2) > reach[nb][None, :]).all(axis=1)


def covered(cx: book.Complex, side: int, n: int = 96):
    """The covered points of one partner: where they are, which way they look, the area each stands for,
    and the atom each belongs to."""
    reach = radii(cx.elements) + PROBE
    own, everything = cx.side == side, np.ones(len(reach), dtype=bool)
    sphere = book._sphere(n)
    where, look, share, atom = [], [], [], []
    for i in np.concatenate([cx.residues[r].atoms for r in cx.at_interface(side)] or [np.zeros(0, dtype=int)]):
        p = cx.xyz[i] + reach[i] * sphere
        lost = _free(p, i, cx.xyz, reach, own) & ~_free(p, i, cx.xyz, reach, everything)
        if lost.any():
            where.append(p[lost])
            look.append(sphere[lost])
            share.append(np.full(int(lost.sum()), 4.0 * np.pi * reach[i] ** 2 / n))
            atom.append(np.full(int(lost.sum()), i))
    if not where:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0), np.zeros(0, dtype=int)
    return np.concatenate(where), np.concatenate(look), np.concatenate(share), np.concatenate(atom)


def in_sight(p: np.ndarray, towards: np.ndarray, xyz: np.ndarray, reach: np.ndarray, chunk: int = 400) -> np.ndarray:
    """Per point: does a ray from it in the direction ``towards`` miss every sphere (centres ``xyz``)?"""
    free = np.ones(len(p), dtype=bool)
    for k in range(0, len(p), chunk):
        w = xyz[None, :, :] - p[k:k + chunk, None, :]
        along = w @ towards
        beside = (w * w).sum(axis=2) - along * along
        free[k:k + chunk] = ~((along > 1e-6) & (beside < reach[None, :] ** 2 - 1e-6)).any(axis=1)
    return free


def page(cx: book.Complex, side: int, towards: "np.ndarray | None" = None) -> Page:
    """One partner's page in numbers. The reader of A's page stands on B's side and the other way round;
    ``towards`` is another direction to look from."""
    p, look, share, _ = covered(cx, side)
    if not len(p):
        return Page(0.0, 0.0, 0.0, 0.0, 1.0)
    if towards is None:
        towards = cx.axes[0] if side == 0 else -cx.axes[0]
    own = cx.side == side
    reach = radii(cx.elements) + PROBE
    facing = look @ towards > 0.0
    clear = in_sight(p, towards, cx.xyz[own], reach[own])
    total = float(share.sum())
    return Page(total, float(share[clear].sum()) / total, float(share[facing & ~clear].sum()) / total,
                float(share[~facing].sum()) / total, float(np.linalg.norm((share[:, None] * look).sum(axis=0))) / total)


def seen_cut(cx: book.Complex, side: int = 0) -> float:
    """The share of what is covered on one partner that is seen when that partner is cut along the plane
    and each half is looked at from the cut.

    The covered points lie a probe's radius outside the surface that is drawn, so the body they bound is
    cut that far beyond the plane (as the drawing does it: grown, cut, worn back). A point in the slab
    between the two cuts is on both halves, and counts where it is seen.
    """
    p, _, share, _ = covered(cx, side)
    if not len(p):
        return 0.0
    own = cx.side == side
    xyz, reach = cx.xyz[own], (radii(cx.elements) + PROBE)[own]
    h = (p - cx.centre) @ cx.axes[0]
    seen = np.zeros(len(p), dtype=bool)
    for sign in (-1.0, 1.0):                      # the half below the plane is seen from above, the other from below
        m = np.where(h * sign > -PROBE)[0]
        towards, limit = -sign * cx.axes[0], PROBE + sign * h[m]
        for k in range(0, len(m), 400):
            w = xyz[None, :, :] - p[m[k:k + 400], None, :]
            along = w @ towards
            beside = (w * w).sum(axis=2) - along * along
            inside = beside < reach[None, :] ** 2 - 1e-6
            root = np.sqrt(np.where(inside, reach[None, :] ** 2 - beside, 0.0))
            hit = inside & (along + root > 1e-6) & (along - root < limit[k:k + 400, None] - 1e-6)
            seen[m[k:k + 400][~hit.any(axis=1)]] = True
    return float(share[seen].sum() / share.sum())

