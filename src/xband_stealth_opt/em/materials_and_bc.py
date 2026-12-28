"""Electromagnetic boundary conditions from CAD face and edge tags.

Every face of the model carries one boundary operator in the physical-optics
integral, every sharp edge one factor on its PTD line integral:

=================  ==========================================================================
tag                operator
=================  ==========================================================================
PEC                n x E = 0, J = 2 n x H_i (R_TE = R_TM = -1). The default.
RAM                layer stack ``ram_material`` (reflection table R(theta, w) of the stack).
COATED_CANOPY      opaque resistive sheet, ``canopy_sheet_resistance`` ohm / square: the wave
                   reflects off the outer contour, nothing enters the cockpit.
FSS_RADOME         band-pass sheet: |T|^2 = 1 / (1 + x^(2 n)), x = (f - f0) / (bandwidth / 2),
                   R = -sqrt(1 - |T|^2). Out of band it is a conductor; in band the wave passes
                   and what lies behind the radome is NOT modelled (a note says so).
ABSORBING_CAVITY   matched impedance sheet (Z_s = Z_0) with ``cavity_loss_db`` of extra loss:
PORT_LOAD          the termination of a duct that passed the line-of-sight rule. The loss
COMPRESSOR_FACE    figure stands in for multi-bounce absorption along the duct, which the
TURBINE_FACE       solver does not trace.
ARRAY_APERTURE     structural mode only: the aperture scatters as its conducting skin.
=================  ==========================================================================

Edge treatments
---------------
``ram_edge_taper`` (RAM_EDGE_TAPER): within ``taper_distance_m`` of the sharp edges of the
chosen families the normalised surface impedance ramps from ``edge_impedance`` at the edge
(1 = matched to free space) to the face's own boundary condition inboard,

    eta_s(d) = eta_edge * s(d),   s = smoothstep(1 - d / d_taper),

and R_TE / R_TM of every Gauss-Legendre node follow :func:`sibc_reflection_coeffs`. The PTD
fringe amplitude of those edges is multiplied by |(eta_edge - 1) / (eta_edge + 1)|, not below
``edge_floor_db``. That factor is an engineering estimate, not an impedance-wedge solution.

``sealed_seams`` (SEALED_SEAM): the shared edge of the listed face pairs gets no PTD line
integral. Edges between tangent faces never had one; this is for seams that look sharp in
the CAD but are conductively sealed.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Callable, Optional, Sequence, Tuple, Union

import jax
import jax.numpy as jnp
import numpy as np

from .. import _config
from ..cad.edges import FeatureEdges, classify_edges, edge_frames
from . import materials as mat

__all__ = ["TAGS", "sibc_reflection_coeffs", "taper_profile", "fss_reflection", "tag_tables",
           "edge_taper_weights", "apply_boundary"]

ETA0 = 376.730313668
TAGS = ("PEC", "RAM", "COATED_CANOPY", "FSS_RADOME", "ABSORBING_CAVITY", "PORT_LOAD", "ARRAY_APERTURE",
        "COMPRESSOR_FACE", "TURBINE_FACE")
_CAVITY = ("ABSORBING_CAVITY", "PORT_LOAD", "COMPRESSOR_FACE", "TURBINE_FACE")


def sibc_reflection_coeffs(theta_inc, freq_hz, z_surface: Union[complex, Sequence, Callable]):
    """(Gamma_TE, Gamma_TM) of a surface-impedance boundary, each (F, T).

    ``theta_inc`` [rad] from the normal (T,), ``freq_hz`` (F,), ``z_surface`` the surface
    impedance in ohm: a number, one value per frequency, or a function of frequency.
    Tangential-E convention (a perfect conductor, Z_s = 0, gives -1 for both):

        Gamma_TE = (eta cos(theta) - 1) / (eta cos(theta) + 1)
        Gamma_TM = (eta - cos(theta)) / (eta + cos(theta)),       eta = Z_s / Z_0
    """
    f = jnp.atleast_1d(jnp.asarray(freq_hz, float))
    z = z_surface(f) if callable(z_surface) else z_surface
    eta = (jnp.broadcast_to(jnp.asarray(z, complex), f.shape) / ETA0)[:, None]
    c = jnp.cos(jnp.atleast_1d(jnp.asarray(theta_inc, float)))[None, :]
    return (eta * c - 1.0) / (eta * c + 1.0), (eta - c) / (eta + c + 1e-300)


def taper_profile(d, d_taper: float):
    """Taper weight s in [0, 1]: 1 at the edge (d = 0), 0 from ``d_taper`` inboard, C1 in between."""
    t = jnp.clip(1.0 - jnp.asarray(d) / float(d_taper), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def fss_reflection(freq_hz, passband: Tuple[float, float], order: int = 3):
    """Reflection coefficient of the band-pass radome at every frequency (real, -1 = conductor)."""
    f = np.atleast_1d(np.asarray(freq_hz, float))
    f0, half = 0.5 * (passband[0] + passband[1]), 0.5 * (passband[1] - passband[0])
    t2 = 1.0 / (1.0 + ((f - f0) / half) ** (2 * int(order)))
    return -np.sqrt(1.0 - t2)


def tag_tables(tag: str, bc, freqs, n_theta: int):
    """Reflection tables (R_TE, R_TM), each (F, n_theta) on a uniform cos(theta) grid, of one tag."""
    freqs = np.atleast_1d(np.asarray(freqs, float))
    F = len(freqs)
    c = np.linspace(0.0, 1.0, int(n_theta))

    def from_stack(stack):
        te, tm = mat.reflection_table([mat.as_stack(stack)], freqs, n_theta)
        return np.asarray(te)[0], np.asarray(tm)[0]

    if tag in ("PEC", "ARRAY_APERTURE"):
        m = -np.ones((F, n_theta), complex)
        return m, m.copy()
    if tag == "RAM":
        return from_stack(bc.ram_material)
    if tag == "COATED_CANOPY":
        return from_stack(mat.preset("resistive_sheet", rs=float(bc.canopy_sheet_resistance)))
    if tag == "FSS_RADOME":
        g = fss_reflection(freqs, bc.radome_passband_hz, bc.radome_order).astype(complex)[:, None]
        return np.repeat(g, n_theta, 1), np.repeat(g, n_theta, 1)
    if tag in _CAVITY:
        te, tm = sibc_reflection_coeffs(np.arccos(c), freqs, ETA0)
        a = 10.0 ** (-abs(float(bc.cavity_loss_db)) / 20.0)
        return a * np.asarray(te), a * np.asarray(tm)
    raise ValueError(f"unknown face tag {tag!r}; known: {', '.join(TAGS)}")


def _node_positions(prob, batch: int = 64):
    """Positions [m] of every quadrature node of ``prob.tiles`` on the original skin: (n_tiles, T, T, 3)."""
    from . import po

    tiles = prob.tiles
    w = jnp.asarray(prob.w)
    two = jnp.asarray(prob.two_sided)
    x = jnp.asarray(prob.x0)
    f = jax.jit(lambda grid: po.nodes_from_grid(x, w, grid, two, prob.length_scale)[0].r)
    T = tiles.tile
    out = np.zeros((tiles.n_tiles, T, T, 3), np.float32)
    for i in range(0, tiles.n_tiles, batch):
        ids = np.arange(i, min(tiles.n_tiles, i + batch))
        g = tiles.batch(ids, batch)
        r = np.asarray(f(type(g)(*[jnp.asarray(a) for a in g])))
        out[ids] = r.reshape(batch, T, T, 3)[: len(ids)]
    return out


def edge_taper_weights(prob, edge_points, d_taper: float) -> np.ndarray:
    """Taper weight (n_tiles, T, T) of every surface node from its distance to ``edge_points`` (n, 3) [m]."""
    from scipy.spatial import cKDTree

    r = _node_positions(prob)
    d, _ = cKDTree(np.asarray(edge_points, float)).query(r.reshape(-1, 3), distance_upper_bound=float(d_taper), workers=-1)
    d = np.where(np.isfinite(d), d, d_taper)
    return np.asarray(taper_profile(d, d_taper), np.float32).reshape(r.shape[:3])


def apply_boundary(prob, model, bc, edges: Optional[FeatureEdges] = None, n_theta: int = 257,
                   edge_lines=None, frame=None):
    """Write the boundary operators of ``bc`` (a :class:`..schemas.BoundaryConditions`) into the
    engine problem ``prob`` (in place): material zones per face, the edge taper of the surface
    nodes, and the gain of every PTD edge. ``prob.notes`` lists what was done."""
    patches = getattr(model, "patches", model)
    n_p = len(patches)
    freqs = np.asarray(prob.freqs, float)
    F = len(freqs)
    notes = prob.notes

    # ---- faces ------------------------------------------------------------
    tags = {int(k): str(v).upper() for k, v in bc.face_tags.items()}
    bad = [k for k in tags if not 0 <= k < n_p]
    if bad:
        raise ValueError(f"face_tags name faces {bad}, the model has faces 0..{n_p - 1}")
    kinds = [t for t in dict.fromkeys(tags.values()) if t != "PEC" or prob.mat_te is not None]
    need_table = bool(kinds) or bc.ram_edge_taper
    if need_table:
        if prob.mat_te is None:
            te = [-np.ones((F, n_theta), complex)]
            tm = [-np.ones((F, n_theta), complex)]
            zone = np.zeros(n_p, np.int64)
        else:
            M = prob.mat_te.shape[1] // prob.mat_n_theta
            if prob.mat_n_theta != n_theta:
                raise ValueError("boundary tables need the same n_theta as the material tables")
            te = list(np.moveaxis(prob.mat_te.reshape(F, M, n_theta), 1, 0))
            tm = list(np.moveaxis(prob.mat_tm.reshape(F, M, n_theta), 1, 0))
            zone = np.asarray(prob.mat_zone, np.int64).copy()
        for kind in kinds:
            a, b = tag_tables(kind, bc, freqs, n_theta)
            te.append(a)
            tm.append(b)
            faces = [k for k, t in tags.items() if t == kind]
            zone[faces] = len(te) - 1
            notes.append(f"{kind}: faces {sorted(faces)}")
            if kind == "FSS_RADOME":
                lo, hi = bc.radome_passband_hz
                inband = [f for f in freqs if lo <= f <= hi]
                if inband:
                    notes.append(f"FSS_RADOME: {len(inband)} of {F} frequencies are inside the pass band "
                                 f"{lo / 1e9:g}-{hi / 1e9:g} GHz; there the radome is transparent and what "
                                 "is behind it is not modelled")
        prob.mat_te = np.stack(te, 1).reshape(F, -1)
        prob.mat_tm = np.stack(tm, 1).reshape(F, -1)
        prob.mat_zone, prob.mat_n_theta = zone, int(n_theta)

    # ---- edges ------------------------------------------------------------
    L = prob.length_scale
    gain = None
    pts = []
    if edges is not None and edges.n_points:
        gain = np.ones(edges.n_points)
        if bc.ram_edge_taper:
            if frame is None:
                from ..geometry.frame import detect_frame

                frame = detect_frame(prob.x0)
            classify_edges(edges, nose=frame.nose, up=frame.up)
            fam = [e.get("family") for e in edges.info]
            chosen = np.array([f in bc.ram_edge_families for f in fam])
            mask = chosen[edges.edge_id]
            if mask.any():
                eta = abs(complex(bc.edge_impedance))
                g = max(abs((eta - 1.0) / (eta + 1.0)), 10.0 ** (-abs(bc.edge_floor_db) / 20.0))
                gain[mask] = g
                r = np.asarray(edge_frames(jnp.asarray(prob.x0), jnp.asarray(prob.w), edges)["r"])
                pts.append(r[mask])
                count = {f: int(sum(1 for q, c in zip(fam, chosen) if c and q == f)) for f in bc.ram_edge_families}
                notes.append("RAM_EDGE_TAPER: " + ", ".join(f"{v} {k} edges" for k, v in count.items() if v)
                             + f"; edge-wave amplitude x {g:.3f} ({20 * np.log10(g):.1f} dB)")
        for a, b in bc.sealed_seams:
            hit = [i for i, e in enumerate(edges.info) if set(e.get("patches", ())) == {int(a), int(b)}]
            if not hit:
                notes.append(f"SEALED_SEAM: faces {a} and {b} share no sharp edge (nothing to switch off)")
            for i in hit:
                gain[edges.edge_id == i] = 0.0
            if hit:
                notes.append(f"SEALED_SEAM: edge between faces {a} and {b} carries no PTD line integral")
    if bc.ram_edge_taper:
        if edge_lines is not None and len(edge_lines):
            pts.append(np.asarray(edge_lines, float).reshape(-1, 3) * L)
        if pts:
            prob.taper = edge_taper_weights(prob, np.concatenate(pts), float(bc.taper_distance_m))
            prob.edge_eta = np.full(F, complex(bc.edge_impedance))
            covered = float((prob.taper > 0).mean())
            notes.append(f"RAM_EDGE_TAPER: {100 * covered:.1f} % of the surface nodes lie within "
                         f"{bc.taper_distance_m * 1e3:g} mm of a treated edge")
        else:
            notes.append("RAM_EDGE_TAPER: no sharp edge of the chosen families and no edge lines given; nothing tapered")
    if gain is not None and prob.edges is not None and np.any(gain != 1.0):
        prob.edges = replace(prob.edges, gain=gain)
    return prob


_ = _config  # float64 is switched on by importing the package configuration
