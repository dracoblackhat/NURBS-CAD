"""Gauss-Legendre quadrature directly in the (u, v) space of every NURBS patch,
cut into fixed-size tiles so the solver can stream the surface.

Each knot span is divided into cells no longer than ``order * spacing``
(measured in metres on the current geometry) and every cell gets an
``order x order`` Gauss-Legendre rule, so the mean node spacing is at most
``spacing``. For the solver ``spacing = lambda_min / nodes_per_wavelength``
(lambda / 6 at 12 GHz by default). Trimmed faces are masked with their exact
trim loops.

Nothing here scales with the number of surface nodes except a per-tile
integer and the trim masks of trimmed tiles: the node tables are kept per
row / column chunk of every patch and combined when a batch is requested.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

from .. import _config
from ..cad.basis import dense_basis
from ..cad.evaluate import ControlLayout, GridTable, control_layout, direction_tables
from ..cad.trim import inside_trim, trim_polygons

__all__ = ["Tiles", "build_tiles", "node_spacing"]


def node_spacing(f_max: float, nodes_per_wavelength: float = 6.0) -> float:
    """Mean node spacing [m]: lambda(f_max) / nodes_per_wavelength."""
    return _config.C0 / float(f_max) / float(nodes_per_wavelength)


@dataclass
class Tiles:
    """All quadrature tiles of a model (NumPy, constant during optimisation as
    long as knots, weights and trims do not change)."""

    layout: ControlLayout
    tile: int  # nodes per tile side (Tu = Tv)
    iu: np.ndarray  # (Cu, T, W) row chunks of every patch
    bu: np.ndarray  # (Cu, 3, T, W)
    wu: np.ndarray  # (Cu, T)
    iv: np.ndarray  # (Cv, T, W) column chunks
    bv: np.ndarray  # (Cv, 3, T, W)
    wv: np.ndarray  # (Cv, T)
    row: np.ndarray  # (n_tiles,) index into the row chunks
    col: np.ndarray  # (n_tiles,) index into the column chunks
    mask_id: np.ndarray  # (n_tiles,) index into ``masks`` (0 = untrimmed)
    masks: np.ndarray  # (M, T, T) trim masks, masks[0] = 1
    pid: np.ndarray  # (n_tiles,) patch index
    sign: np.ndarray  # (n_tiles,) +1 / -1
    spacing: float  # requested node spacing [m]
    order: int
    length_scale: float
    n_nodes: int  # real (unpadded, untrimmed-away) nodes
    un: np.ndarray = None  # (Cu, T) u parameter of every row-chunk node (padding repeats the last)
    vn: np.ndarray = None  # (Cv, T) v parameter of every column-chunk node
    prow: np.ndarray = None  # (n_patches, 2) first row chunk and number of row chunks of each patch
    pcol: np.ndarray = None  # (n_patches, 2) the same for column chunks

    @property
    def n_tiles(self) -> int:
        return int(self.row.shape[0])

    def subset(self, ids) -> "Tiles":
        ids = np.asarray(ids, dtype=np.int64)
        return Tiles(
            self.layout, self.tile, self.iu, self.bu, self.wu, self.iv, self.bv, self.wv,
            self.row[ids], self.col[ids], self.mask_id[ids], self.masks, self.pid[ids], self.sign[ids],
            self.spacing, self.order, self.length_scale, self.n_nodes, self.un, self.vn, self.prow, self.pcol,
        )

    def tile_lookup(self) -> np.ndarray:
        """(Cu, max column chunks per patch) -> position of that tile in this set, -1 if absent."""
        table = np.full((self.un.shape[0], int(self.pcol[:, 1].max())), -1, np.int64)
        table[self.row, self.col - self.pcol[self.pid, 0]] = np.arange(self.n_tiles)
        return table

    def batch(self, ids: Sequence[int], size: Optional[int] = None) -> GridTable:
        """Tables of the tiles ``ids``, padded with weightless tiles to ``size``."""
        ids = np.asarray(ids, dtype=np.int64)
        size = len(ids) if size is None else int(size)
        pad = size - len(ids)
        if pad:
            ids = np.concatenate([ids, np.repeat(ids[:1], pad)])
        r, c = self.row[ids], self.col[ids]
        wq = self.wu[r][:, :, None] * self.wv[c][:, None, :] * self.masks[self.mask_id[ids]]
        if pad:
            wq[size - pad :] = 0.0
        return GridTable(self.iu[r], self.bu[r], self.iv[c], self.bv[c], wq, self.sign[ids], self.pid[ids])


def _span_lengths(patch, scale: float, samples: int = 9):
    """Largest physical length [m] of every u span and every v span."""
    ku = np.asarray(patch.knots_u, float)
    kv = np.asarray(patch.knots_v, float)

    def grid(k):
        return np.concatenate([np.linspace(a, b, samples)[:-1] for a, b in zip(k[:-1], k[1:])] + [k[-1:]])

    gu, gv = grid(ku), grid(kv)
    Nu = dense_basis(patch.knots_u, patch.mults_u, patch.degree_u, patch.periodic_u, gu, 0)[0]
    Nv = dense_basis(patch.knots_v, patch.mults_v, patch.degree_v, patch.periodic_v, gv, 0)[0]
    w = np.asarray(patch.weights, float)
    nu, nv = w.shape
    Nu, Nv = Nu[:, :nu], Nv[:, :nv]
    A = np.einsum("ajc,bj->abc", np.tensordot(Nu, patch.ctrlpts * w[..., None], axes=(1, 0)), Nv, optimize=True)
    S = A / (Nu @ w @ Nv.T)[..., None] * scale
    du = np.linalg.norm(np.diff(S, axis=0), axis=-1)
    dv = np.linalg.norm(np.diff(S, axis=1), axis=-1)
    m = samples - 1
    Lu = du.reshape(len(ku) - 1, m, -1).sum(1).max(-1)
    Lv = dv.reshape(dv.shape[0], len(kv) - 1, m).sum(-1).max(0)
    return Lu, Lv


def _nodes_1d(knots, lengths, cell: float, order: int):
    xg, wg = np.polynomial.legendre.leggauss(order)
    xg, wg = 0.5 * (xg + 1.0), 0.5 * wg
    nodes, wts = [], []
    for a, b, L in zip(knots[:-1], knots[1:], lengths):
        if b <= a:
            continue
        m = max(1, int(np.ceil(L / cell - 1e-9)))
        e = np.linspace(a, b, m + 1)
        nodes.append((e[:-1, None] + (e[1:] - e[:-1])[:, None] * xg[None, :]).ravel())
        wts.append(((e[1:] - e[:-1])[:, None] * wg[None, :]).ravel())
    return np.concatenate(nodes), np.concatenate(wts)


def _chunks(nodes, wts, T: int):
    """Split 1-D nodes into chunks of T (last one padded with weight 0)."""
    n = len(nodes)
    c = int(np.ceil(n / T))
    pad = c * T - n
    nodes = np.concatenate([nodes, np.repeat(nodes[-1:], pad)])
    wts = np.concatenate([wts, np.zeros(pad)])
    return nodes.reshape(c, T), wts.reshape(c, T)


def build_tiles(
    model_or_patches,
    f_max: Optional[float] = None,
    length_scale: float = 1.0,
    nodes_per_wavelength: float = 6.0,
    order: int = 4,
    tile: int = 32,
    spacing: Optional[float] = None,
) -> Tiles:
    """Tabulate the quadrature of every patch.

    Give ``f_max`` (node spacing = lambda / ``nodes_per_wavelength``) or an
    explicit ``spacing`` in metres. Rebuild when control points have moved by
    a large fraction of a wavelength-sized cell *along* the surface.
    """
    patches = getattr(model_or_patches, "patches", model_or_patches)
    if spacing is None:
        if f_max is None:
            raise ValueError("give f_max or spacing")
        spacing = node_spacing(f_max, nodes_per_wavelength)
    cell = order * float(spacing)
    layout = control_layout(patches)
    T = int(tile)

    IU, BU, WU, IV, BV, WV = [], [], [], [], [], []
    row, col, mask_id, pid, sign = [], [], [], [], []
    UN, VN, prow, pcol = [], [], [], []
    masks: List[np.ndarray] = [np.ones((T, T))]
    n_nodes = 0
    ru0 = cv0 = 0
    for k, p in enumerate(patches):
        Lu, Lv = _span_lengths(p, length_scale)
        u, wu = _nodes_1d(np.asarray(p.knots_u, float), Lu, cell, order)
        v, wv = _nodes_1d(np.asarray(p.knots_v, float), Lv, cell, order)
        uc, wuc = _chunks(u, wu, T)
        vc, wvc = _chunks(v, wv, T)
        iu, bu, _, _ = direction_tables(p, layout, k, uc.ravel(), v[:1])
        _, _, iv, bv = direction_tables(p, layout, k, u[:1], vc.ravel())
        W = layout.width
        IU.append(iu.reshape(len(uc), T, W))
        BU.append(np.moveaxis(bu.reshape(3, len(uc), T, W), 0, 1))
        WU.append(wuc)
        IV.append(iv.reshape(len(vc), T, W))
        BV.append(np.moveaxis(bv.reshape(3, len(vc), T, W), 0, 1))
        WV.append(wvc)
        UN.append(uc)
        VN.append(vc)
        prow.append((ru0, len(uc)))
        pcol.append((cv0, len(vc)))
        trimmed = (not getattr(p, "natural", True)) and bool(getattr(p, "wires", None))
        polys = trim_polygons(p) if trimmed else None
        s = -1.0 if p.reversed else 1.0
        for a in range(len(uc)):
            for b in range(len(vc)):
                live = (wuc[a][:, None] * wvc[b][None, :]) > 0
                mid = 0
                if trimmed:
                    U, V = np.meshgrid(uc[a], vc[b], indexing="ij")
                    m = inside_trim(p, U, V, polys)
                    if not (m & live).any():
                        continue
                    if not m[live].all():
                        mid = len(masks)
                        masks.append(m.astype(float))
                    live = live & m
                n_nodes += int(live.sum())
                row.append(ru0 + a)
                col.append(cv0 + b)
                mask_id.append(mid)
                pid.append(k)
                sign.append(s)
        ru0 += len(uc)
        cv0 += len(vc)

    return Tiles(
        layout, T,
        np.concatenate(IU), np.concatenate(BU), np.concatenate(WU),
        np.concatenate(IV), np.concatenate(BV), np.concatenate(WV),
        np.asarray(row, np.int64), np.asarray(col, np.int64), np.asarray(mask_id, np.int64), np.stack(masks),
        np.asarray(pid, np.int64), np.asarray(sign, float),
        float(spacing), int(order), float(length_scale), n_nodes,
        np.concatenate(UN), np.concatenate(VN), np.asarray(prow, np.int64), np.asarray(pcol, np.int64),
    )
