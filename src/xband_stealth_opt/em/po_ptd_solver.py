"""One entry point for the scattering solver: PO + PTD + shadowing (+ two-bounce),
perfect conductor or surface impedance, monostatic or bistatic.

    model = load_cad("aircraft.step")                       # millimetres
    res = solve_rcs(model, [8e9, 10e9, 12e9], Directions.monostatic_grid(np.arange(-45, 46), [0]),
                    length_scale=1e-3)
    res.dbsm("VV")            # (F, n_az, n_el)
    x, profile = range_profile(model, 8e9, 12e9, az=0.0, el=0.0, length_scale=1e-3)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .. import _config
from ..schemas import SolverConfig
from .directions import POL_INDEX, Directions
from .engine import RcsEngine, build_problem

__all__ = ["RCSResult", "make_engine", "solve_rcs", "range_profile", "problem_kwargs"]


@dataclass
class RCSResult:
    freqs: np.ndarray  # (F,)
    directions: Directions
    amplitudes: np.ndarray  # (F, A, 2, 2) complex, sigma = k^2 / pi |I|^2
    sigma: np.ndarray  # (F, A, 2, 2) m^2  [receive, transmit], 0 = H, 1 = V
    stats: Optional[dict] = None

    def pol(self, name: str) -> np.ndarray:
        """sigma [m^2] of one polarisation ("HH", "VV", "HV", "VH" = receive, transmit), shaped (F, *angle grid)."""
        i, j = POL_INDEX[name.upper()]
        return self.sigma[:, :, i, j].reshape((len(self.freqs),) + tuple(self.directions.shape))

    def dbsm(self, name: str, floor: float = 1e-30) -> np.ndarray:
        return 10.0 * np.log10(np.maximum(self.pol(name), floor))

    def mean_dbsm(self, name: str) -> float:
        """10 log10 of the frequency- and angle-averaged sigma."""
        return float(10.0 * np.log10(max(self.pol(name).mean(), 1e-30)))


def problem_kwargs(cfg: Optional[SolverConfig], n_patches: int) -> dict:
    cfg = cfg or SolverConfig()
    kw = dict(
        nodes_per_wavelength=cfg.nodes_per_wavelength, order=cfg.quadrature_order, tile=cfg.tile, ptd=cfg.ptd,
        sharp_deg=cfg.sharp_edge_deg, shadowing=cfg.shadowing, vis_res=cfg.visibility_resolution,
        bounce=dict(grid=cfg.bounce_grid) if cfg.two_bounce else False, shadow_width=cfg.shadow_width,
        max_elements=cfg.max_elements,
    )
    if cfg.ram_zones:
        specs = [cfg.material or "pec"] + list(dict.fromkeys(cfg.ram_zones.values()))
        zone = np.zeros(n_patches, int)
        for k, spec in cfg.ram_zones.items():
            zone[int(k)] = specs.index(spec, 1)
        kw.update(materials=specs, patch_material=zone)
    elif cfg.material:
        kw.update(materials=cfg.material)
    return kw


def make_engine(model, freqs, directions: Directions, length_scale: float = 1.0,
                config: Optional[SolverConfig] = None, boundary=None, **overrides) -> RcsEngine:
    """Tabulate ``model`` and return the streaming engine (reuse it across
    optimisation iterations; only the control points change)."""
    cfg = config or SolverConfig()
    patches = getattr(model, "patches", model)
    kw = problem_kwargs(cfg, len(patches))
    kw.update(overrides)
    problem = build_problem(model, freqs, directions, length_scale, boundary=boundary, **kw)
    return RcsEngine(problem, workers=cfg.workers, devices=cfg.devices)


def solve_rcs(model, freqs, directions: Directions, length_scale: float = 1.0,
              config: Optional[SolverConfig] = None, boundary=None, **overrides) -> RCSResult:
    eng = make_engine(model, freqs, directions, length_scale, config, boundary, **overrides)
    try:
        I = eng.amplitudes()
    finally:
        eng.close()
    k = eng.k_all
    sigma = (k**2 / np.pi)[:, None, None, None] * np.abs(I) ** 2
    return RCSResult(np.asarray(eng.problem.freqs), directions, I, sigma, dict(eng.stats))


def range_profile(model, f_start: float, f_stop: float, az: float = 0.0, el: float = 0.0, length_scale: float = 1.0,
                  n_freq: Optional[int] = None, config: Optional[SolverConfig] = None, oversample: int = 4, **overrides):
    """High-resolution range profile (HRRP) at one look angle.

    Sweeps ``f_start`` .. ``f_stop`` finely enough that the unambiguous range
    covers the body, applies a Hann window and transforms to down-range.
    Returns ``x`` [m] (down-range position, positive towards the radar, zero at
    the model origin) and ``profile`` (len(x), 2, 2) [m^2] per polarisation
    [receive, transmit]: the cross section resolved along range.
    """
    patches = getattr(model, "patches", model)
    pts = np.concatenate([p.ctrlpts.reshape(-1, 3) for p in patches]) * length_scale
    extent = float(np.linalg.norm(np.ptp(pts, axis=0)))
    band = float(f_stop - f_start)
    if n_freq is None:
        n_freq = int(np.ceil(1.5 * 2.0 * extent * band / _config.C0)) + 1
        n_freq = max(n_freq, 33)
    freqs = np.linspace(f_start, f_stop, int(n_freq))
    d = Directions.monostatic_grid([az], [el])
    res = solve_rcs(model, freqs, d, length_scale, config, **overrides)
    k = 2 * np.pi * freqs / _config.C0
    a = (k / np.sqrt(np.pi))[:, None, None] * res.amplitudes[:, 0]  # |a|^2 = sigma, phase exp(j 2 k x)
    win = np.hanning(len(freqs))
    win = win / win.sum()
    unambiguous = _config.C0 / (2.0 * (freqs[1] - freqs[0]))
    half = min(0.5 * unambiguous, 0.75 * extent)
    dx = _config.C0 / (2.0 * band) / oversample
    x = np.arange(-half, half + dx, dx)
    kernel = np.exp(-2j * k[None, :] * x[:, None]) * win[None, :]
    profile = np.abs(np.einsum("xf,frt->xrt", kernel, a)) ** 2
    return x, profile
