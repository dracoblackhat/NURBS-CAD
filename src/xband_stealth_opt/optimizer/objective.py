"""The radar part of the objective: sector-averaged and peak cross section.

    J_rcs = w_mean * log10(mean sigma) + w_peak * log10(peak sigma)

``mean`` is the weighted mean over frequencies, look angles of all threat
sectors and the selected polarisations [m^2]. ``peak`` is the p-norm of sigma
over the same set (a smooth maximum). Both terms are in units of 10 dB.
"""

from __future__ import annotations

from typing import Optional, Sequence

import jax.numpy as jnp
import numpy as np

from ..em.directions import POL_INDEX, Directions
from ..em.po_ptd_solver import make_engine

__all__ = ["sector_directions", "RcsObjective"]


def sector_directions(sectors: Sequence, frame=None):
    """All look directions of the threat sectors as one :class:`Directions`
    (rotated from body axes to model axes when ``frame`` is given) and their
    weights (A,), summing to 1."""
    parts, weights = [], []
    for s in sectors:
        az, el = s.grids()
        d = (Directions.bistatic_grid(s.bistatic_tx[0], s.bistatic_tx[1], az, el) if s.bistatic_tx is not None
             else Directions.monostatic_grid(az, el))
        parts.append(d)
        w = s.weights().ravel()
        weights.append(s.weight * w / w.sum())
    cat = lambda name: np.concatenate([getattr(p, name) for p in parts])  # noqa: E731
    k, so, ei, eo = cat("k_inc"), cat("s_obs"), cat("e_inc"), cat("e_obs")
    if frame is not None:
        k, so, ei, eo = k @ frame.R, so @ frame.R, ei @ frame.R, eo @ frame.R
    mono = all(p.monostatic for p in parts)
    d = Directions(k, so, ei, eo, (k.shape[0],), mono, cat("az"), cat("el"))
    w = np.concatenate(weights)
    return d, w / w.sum()


class RcsObjective:
    """Holds the streaming engine for one aircraft and one :class:`..schemas.RunConfig`."""

    def __init__(self, model, cfg, frame=None, solver=None, edge_lines=None):
        self.cfg = cfg
        self.freqs = np.asarray(cfg.sweep.frequencies_hz, float)
        self.directions, self.weights = sector_directions(cfg.sectors, frame)
        self.pols = [POL_INDEX[p] for p in cfg.sweep.polarizations]
        self.engine = make_engine(model, self.freqs, self.directions, cfg.length_scale, solver or cfg.solver,
                                  boundary=cfg.boundary, edge_lines=edge_lines, frame=frame)
        self._k2 = jnp.asarray((2 * np.pi * self.freqs / 299792458.0) ** 2 / np.pi)
        self._wa = jnp.asarray(self.weights)
        self.p = float(cfg.peak_norm)

    def sigma(self, I):
        """sigma [m^2] for the selected polarisations: (F, A, n_pol)."""
        s = self._k2[:, None, None, None] * jnp.abs(I) ** 2
        return jnp.stack([s[:, :, i, j] for i, j in self.pols], -1)

    def stats(self, I):
        s = self.sigma(I)
        w = self._wa[None, :, None] / (s.shape[0] * s.shape[2])
        mean = jnp.sum(w * s)
        ref = jnp.max(s) + 1e-300  # scale for the p-norm, constant under differentiation up to the smooth max
        peak = ref * jnp.sum(w * (s / ref) ** self.p) ** (1.0 / self.p)
        return mean, peak

    def loss(self, I):
        mean, peak = self.stats(I)
        w = self.cfg.objective
        return w.w_mean * jnp.log10(mean + 1e-300) + w.w_peak * jnp.log10(peak + 1e-300)

    def value_and_grad(self, x):
        """J_rcs, its gradient with respect to the control points (N, 3), and a summary."""
        val, grad, I = self.engine.value_and_grad(self.loss, np.asarray(x))
        return val, np.asarray(grad), self.summary(I)

    def summary(self, I) -> dict:
        s = np.asarray(self.sigma(jnp.asarray(I)))
        mean, peak = (float(v) for v in self.stats(jnp.asarray(I)))
        return dict(mean_dbsm=10 * np.log10(max(mean, 1e-300)), peak_dbsm=10 * np.log10(max(peak, 1e-300)),
                    max_dbsm=10 * np.log10(max(float(s.max()), 1e-300)),
                    per_angle_dbsm=(10 * np.log10(np.maximum(s.mean(axis=(0, 2)), 1e-300))).tolist())

    def evaluate(self, x: Optional[np.ndarray] = None) -> dict:
        return self.summary(self.engine.amplitudes(None if x is None else np.asarray(x)))

    def close(self):
        self.engine.close()
