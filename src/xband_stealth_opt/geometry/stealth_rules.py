"""Hard stealth shaping rules, measured on the exact NURBS skin and held as SLSQP constraints.

Every rule is a differentiable function of the packed control points that must stay >= 0:

==================  ========================================================================
rule                measure
==================  ========================================================================
planform alignment  |sweep_i - nearest target| <= tolerance for every leading and trailing
                    edge (sharp B-Rep edges; on smooth skins the leading- and trailing-edge
                    lines of the lifting surfaces). Tips and other streamwise edges are exempt.
dihedral guard      along every junction of two bodies (wing-body, tail-body, store-wing) the
                    angle psi between the two skins, cos(psi) = -n1 . n2, must stay at least
                    ``min_dihedral_deviation_deg`` away from 90 deg.
fuselage flattening at each fuselage station width / height >= ``min_fuselage_aspect`` and the
                    chine angle <= ``max_chine_angle_deg``. The chine angle is the included
                    angle of the section over the outer 5 % of the half width.
tail cant           outward tilt of every fin from the vertical inside ``tail_cant_deg``.
cavity line of      share of the rays from the threat cone that reach a face tagged
sight               COMPRESSOR_FACE (frontal cone) or TURBINE_FACE (from below) directly must
                    stay under ``los_tolerance``.
keep-in and stores  skin-to-component distance >= wall clearance (held in
                    :class:`.constraints.GeometryModel`); number of external stores = 0.
==================  ========================================================================

Two things are not shape constraints and are handled outside the vector: the store ban is
discrete (:func:`remove_external_stores` deletes the bodies, or the count is reported), and a
minimum fillet radius at junctions is not measured; the wing-root blend variable is the only
junction fillet control.

The functions named in the project brief (``planform_alignment_constraint`` ...) take a
:class:`CadState` (rule context + control points) and return the constraint values.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from .. import _config  # noqa: F401
from ..cad.evaluate import control_layout, eval_points, point_table
from ..cad.nurbs import CadModel
from .frame import body_groups, tag_bodies

__all__ = ["StealthRules", "CadState", "planform_alignment_constraint", "dihedral_corner_constraint",
           "fuselage_flattening_constraint", "tail_cant_constraint", "cavity_los_occlusion_constraint",
           "keep_in_volume_constraint", "external_stores", "remove_external_stores", "threat_directions"]


def _soft_abs(v, eps=1e-6):
    return jnp.sqrt(v * v + eps)


def _masked_max(v, mask, rho):
    """Smooth maximum of ``v`` over the samples where ``mask`` (K, M) is set, per row."""
    a = jnp.where(mask, v[None, :] * rho, -jnp.inf)
    return jax.scipy.special.logsumexp(a, axis=1) / rho


def threat_directions(az_range, el_range, step: float, frame=None) -> np.ndarray:
    """Unit vectors from the aircraft towards the radar over an azimuth / elevation grid [deg]
    (azimuth 0 = nose-on, elevation < 0 = radar below). Model axes when ``frame`` is given."""
    def axis(lo, hi):
        return np.linspace(lo, hi, max(int(round((hi - lo) / step)) + 1, 1))

    az, el = np.meshgrid(np.deg2rad(axis(*az_range)), np.deg2rad(axis(*el_range)), indexing="ij")
    d = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1).reshape(-1, 3)
    return d @ frame.R if frame is not None else d


# --------------------------------------------------------------------------
# external stores
# --------------------------------------------------------------------------


def external_stores(model: CadModel, frame) -> List[int]:
    """Face indices of bodies tagged "store" (pylons, rails, pods)."""
    tags = list(model.tags) if model.tags else tag_bodies(model, frame)
    return [i for i, t in enumerate(tags) if t == "store"]


def remove_external_stores(model: CadModel, frame):
    """The model without its external stores, and the map old face index -> new face index."""
    drop = set(external_stores(model, frame))
    keep = [i for i in range(len(model.patches)) if i not in drop]
    tags = list(model.tags) if model.tags else tag_bodies(model, frame)
    bodies = list(model.bodies) if model.bodies is not None else list(body_groups(model.patches))
    remap = {old: new for new, old in enumerate(keep)}
    order = {b: n for n, b in enumerate(dict.fromkeys(bodies[i] for i in keep))}
    out = CadModel(patches=[model.patches[i] for i in keep], source=model.source,
                   tags=[tags[i] for i in keep], bodies=[order[bodies[i]] for i in keep])
    return out, remap


# --------------------------------------------------------------------------
# the rule set of one aircraft
# --------------------------------------------------------------------------


class StealthRules:
    """Measures and constraint values of the hard rules for one aircraft.

    ``geom`` is the :class:`.constraints.GeometryModel`, ``design`` the
    :class:`..cad.parameterization.DesignSpace` (regions and body axes), ``aero`` the
    :class:`..aero.aircraft.AeroModel` (edge lines of smooth skins) and ``face_tags`` the
    boundary-condition tags (which faces are compressor / turbine faces).
    """

    def __init__(self, model, rules, geom, design, aero=None, face_tags: Optional[Dict[int, str]] = None):
        self.model, self.rules, self.geom, self.design, self.aero = model, rules, geom, design, aero
        self.frame = design.frame
        self._R, self._origin = jnp.asarray(self.frame.R), jnp.asarray(self.frame.origin)
        self.face_tags = {int(k): str(v).upper() for k, v in (face_tags or {}).items()}
        self.notes: List[str] = []
        self.n_stores = len(external_stores(model, self.frame))
        self._setup_alignment()
        self._setup_corners()
        self._setup_fuselage()
        self._setup_tails()
        self._setup_los()
        self.names = ([f"align:{n}" for n in self._align_names] + [f"corner:{n}" for n in self._corner_names]
                      + [f"aspect:st{k}" for k in range(self._n_st)] + [f"chine:st{k}" for k in range(self._n_st)]
                      + [f"{s}:{n}" for n in self._tail_names for s in ("cant_min", "cant_max")]
                      + [f"los:{n}" for n in self._los_names])
        self.n = len(self.names)

    # ---- planform alignment ------------------------------------------------
    def _setup_alignment(self):
        g, a = self.geom, self.aero
        self._align_mode, self._align_names = None, []
        if g._has_planform_edges:
            mask = np.asarray(g._edge_mask) > 0.5
            sel = [e for e in range(g.edges.n_edges) if (g.edges.edge_id == e).any() and mask[g.edges.edge_id == e].mean() > 0.5]
            self._align_w = jnp.asarray(np.stack([(g.edges.edge_id == e).astype(float) for e in sel]))
            self._align_names = [f"edge{e}" for e in sel]
            self._align_mode = "edges"
        elif a is not None and a.available:
            self._align_lines = []
            for k, (s, free) in enumerate(zip(a.surfaces, a._align_mask)):
                if s["kind"] != "wing":
                    continue
                for j, nm in enumerate(("le", "te")):
                    if float(jnp.sum(free[j])) > 0:
                        self._align_lines.append((k, j))
                        self._align_names.append(f"{s['region']}.b{s['body']}.{nm}")
            self._align_mode = "lines" if self._align_lines else None

    def edge_sweeps(self, x):
        """Length-weighted mean planform sweep [deg, 0 = spanwise] of every edge under the rule."""
        if self._align_mode == "edges":
            psi, _, dl = self.geom._edge_angles(x)
            w = self._align_w * dl[None, :]
            return (w @ psi) / jnp.sum(w, 1)
        if self._align_mode == "lines":
            lines = self.aero._edges(x)
            out = []
            for k, j in self._align_lines:
                d = lines[k][j][1:] - lines[k][j][:-1]
                psi = jnp.rad2deg(jnp.arctan2(_soft_abs(d[:, 0], 1e-12 * self.aero.sref), _soft_abs(d[:, 1], 1e-12 * self.aero.sref)))
                w = jnp.sqrt(jnp.sum(d * d, -1)) * self.aero._align_mask[k][j]
                out.append(jnp.sum(w * psi) / jnp.sum(w))
            return jnp.stack(out)
        return jnp.zeros(0)

    def alignment_error(self, x, targets=None):
        """Distance [deg] of every edge sweep from the nearest target sweep."""
        psi = self.edge_sweeps(x)
        fam = jnp.asarray(sorted({abs(float(t)) for t in (targets or self.rules.planform_alignment_deg)}))
        dist = _soft_abs(psi[:, None] - fam[None, :])
        if fam.shape[0] == 1:
            return dist[:, 0]
        return -jax.scipy.special.logsumexp(-dist / 0.5, axis=1) * 0.5

    # ---- dihedral guard ------------------------------------------------------
    def _setup_corners(self):
        from scipy.spatial import cKDTree

        g = self.geom
        bodies = np.asarray(self.model.bodies) if self.model.bodies is not None else body_groups(self.model.patches)
        sb = bodies[g.sampler.pid]
        r0, ext = np.asarray(g._r0), np.asarray(g.exterior)
        name = {}
        for q in self.design.regions:
            for i in q.patches:
                name[bodies[i]] = q.name
        delta = 1.5 * g.spacing
        self._corner_pairs, self._corner_names = [], []
        ids = np.unique(bodies)
        for ia, A in enumerate(ids):
            ja = np.where(ext & (sb == A))[0]
            for B in ids[ia + 1:]:
                jb = np.where(ext & (sb == B))[0]
                if not len(ja) or not len(jb):
                    continue
                d, k = cKDTree(r0[jb]).query(r0[ja], distance_upper_bound=delta)
                hit = np.isfinite(d)
                if hit.sum() < 4:
                    continue
                self._corner_pairs.append((jnp.asarray(ja[hit]), jnp.asarray(jb[k[hit]])))
                self._corner_names.append(f"{name.get(A, A)}.b{A}-{name.get(B, B)}.b{B}")

    def corner_deviation(self, x):
        """Per junction: how far the angle between the two skins is from 90 deg [deg] (smooth
        minimum along the junction, never below the true minimum)."""
        if not self._corner_pairs:
            return jnp.zeros(0)
        n = self.geom.sampler.points(x)[1]
        out = []
        for ia, ib in self._corner_pairs:
            dot = jnp.sum(n[ia] * n[ib], -1)
            dev = jnp.rad2deg(jnp.arcsin(jnp.clip(_soft_abs(dot, 1e-9), 0.0, 1.0 - 1e-9)))
            out.append(-3.0 * (jax.scipy.special.logsumexp(-dev / 3.0) - np.log(dev.shape[0])))
        return jnp.stack(out)

    # ---- fuselage sections ---------------------------------------------------
    def _setup_fuselage(self):
        self._n_st = 0
        fus = [q for q in self.design.regions if q.kind == "fuselage"]
        K = int(self.rules.fuselage_stations)
        if not fus or K <= 0:
            return
        r = max(fus, key=lambda q: q.weight.sum())
        patches = self.model.patches
        layout = control_layout(patches)
        pid, uu, vv = [], [], []
        for i in r.patches:
            p = patches[i]
            u = np.linspace(p.knots_u[0], p.knots_u[-1], 97)[:-1] + 0.5 * (p.knots_u[-1] - p.knots_u[0]) / 96
            v = np.linspace(p.knots_v[0], p.knots_v[-1], 97)[:-1] + 0.5 * (p.knots_v[-1] - p.knots_v[0]) / 96
            U, V = np.meshgrid(u, v, indexing="ij")
            pid.append(np.full(U.size, i))
            uu.append(U.ravel())
            vv.append(V.ravel())
        self._fus_tab = point_table(patches, layout, np.concatenate(pid), np.concatenate(uu), np.concatenate(vv))
        self._fus_w = jnp.asarray(layout.weights)
        S = self.frame.to_body(np.asarray(eval_points(jnp.asarray(self.geom.x0), self._fus_w, self._fus_tab).r))
        x0, x1 = S[:, 0].min(), S[:, 0].max()
        half = 0.02 * (x1 - x0)
        st, band = [], []
        for t in np.linspace(0.2, 0.8, K):
            m = np.abs(S[:, 0] - (x0 + t * (x1 - x0))) <= half
            if m.sum() < 24:
                continue
            ya = np.abs(S[:, 1])
            b0 = ya[m].max()
            bm = m & (ya >= 0.93 * b0) & (ya <= 0.97 * b0)
            if bm.sum() < 6:
                bm = m & (ya >= 0.88 * b0) & (ya <= 0.97 * b0)
            if bm.sum() < 2:
                continue
            st.append(m)
            band.append(bm)
        if not st:
            return
        self._st_mask, self._band = jnp.asarray(np.stack(st)), jnp.asarray(np.stack(band), float)
        self._n_st = len(st)
        self._fus_rho = 1.0 / (0.002 * float(np.abs(S[:, 1]).max()))

    def fuselage_sections(self, x):
        """(width / height, chine angle [deg]) at every fuselage station."""
        if not self._n_st:
            return jnp.zeros(0), jnp.zeros(0)
        S = (eval_points(x, self._fus_w, self._fus_tab).r - self._origin) @ self._R.T
        y, z, rho = S[:, 1], S[:, 2], self._fus_rho
        W = _masked_max(y, self._st_mask, rho) + _masked_max(-y, self._st_mask, rho)
        H = _masked_max(z, self._st_mask, rho) + _masked_max(-z, self._st_mask, rho)
        nb = jnp.sum(self._band, 1)
        zbar = (self._band @ z) / nb
        thick = jnp.sum(self._band * _soft_abs(z[None, :] - zbar[:, None], 1e-12 / rho**2), 1) / nb
        lever = 0.5 * W - (self._band @ _soft_abs(y, 1e-12 / rho**2)) / nb
        chine = 2.0 * jnp.rad2deg(jnp.arctan2(thick, jnp.maximum(lever, 1e-9 / rho)))
        return W / H, chine

    # ---- tail cant -------------------------------------------------------------
    def _setup_tails(self):
        self._tails, self._tail_names = [], []
        for q in self.design.regions:
            if q.kind != "tail":
                continue
            m = q.weight > 0
            zeta = self.design._span_coord(q)
            top = zeta[m].max()
            if top <= 0:
                continue
            root, tip = m & (zeta <= 0.25 * top), m & (zeta >= 0.75 * top)
            if not root.any() or not tip.any():
                continue
            self._tails.append((jnp.asarray(np.where(root)[0]), jnp.asarray(np.where(tip)[0])))
            self._tail_names.append(q.name)
            if np.abs(self.design.xb0[m, 1]).mean() < 0.01 * self.design.body_length:
                self.notes.append(f"{q.name}: a single fin on the centreline cannot be canted without breaking "
                                  "symmetry; the cant rule needs a twin-tail layout")

    def tail_cant(self, x):
        """Outward cant [deg from the vertical] of every fin."""
        if not self._tails:
            return jnp.zeros(0)
        b = (x - self._origin) @ self._R.T
        out = []
        for root, tip in self._tails:
            dy = jnp.mean(_soft_abs(b[tip, 1], 1e-18)) - jnp.mean(_soft_abs(b[root, 1], 1e-18))
            dz = _soft_abs(jnp.mean(b[tip, 2]) - jnp.mean(b[root, 2]), 1e-18)
            out.append(jnp.rad2deg(jnp.arctan2(dy, dz)))
        return jnp.stack(out)

    # ---- cavity line of sight ----------------------------------------------------
    def _setup_los(self):
        g, rl = self.geom, self.rules
        self._los, self._los_names = [], []
        r0, valid = np.asarray(g._r0), np.asarray(g.sampler.valid)
        sigma = 0.75 * g.spacing
        cones = {
            "COMPRESSOR_FACE": ("compressor", threat_directions(rl.los_az_deg, rl.los_el_deg, rl.los_step_deg, self.frame)),
            "TURBINE_FACE": ("turbine", np.concatenate([
                threat_directions((0.0, 360.0 - rl.exhaust_az_step_deg), (e, e), rl.exhaust_az_step_deg, self.frame)
                for e in rl.exhaust_el_deg]) if rl.exhaust_el_deg else np.zeros((0, 3))),
        }
        for tag, (label, dirs) in cones.items():
            faces = [k for k, t in self.face_tags.items() if t == tag]
            if not faces or not len(dirs):
                continue
            on = valid & np.isin(g.sampler.pid, faces)
            ti = np.where(on)[0]
            if not len(ti):
                continue
            if len(ti) > 160:
                ti = ti[np.linspace(0, len(ti) - 1, 160).astype(int)]
            c = r0[ti].mean(0)
            rt = np.linalg.norm(r0[ti] - c, axis=1).max()
            keep = np.zeros(len(r0), bool)
            cand = valid & ~on
            for d in dirs:
                t = (r0 - c) @ d
                rho = np.sqrt(np.maximum(np.sum((r0 - c) ** 2, 1) - t * t, 0.0))
                keep |= cand & (t > -rt) & (rho < rt + 4 * sigma)
            oi = np.where(keep)[0]
            self._los.append(self._make_los(jnp.asarray(ti), jnp.asarray(oi), jnp.asarray(dirs), sigma, 2.0 * g.spacing))
            self._los_names.append(label)

    @staticmethod
    def _make_los(ti, oi, dirs, sigma, t0):
        """Visible fraction of the target samples ``ti`` from the directions ``dirs``, with the
        samples ``oi`` as occluders: a ray is dimmed by exp(-sum over occluders ahead of it of
        exp(-rho^2 / (2 sigma^2))), rho = distance of the occluder sample from the ray. A closed
        wall gives a transmittance below 0.03; its edge is blurred by about one sample spacing.
        The gradient is accumulated direction by direction so memory stays at one direction."""

        def one(P, Q, d):
            diff = Q[None, :, :] - P[:, None, :]
            t = diff @ d
            rho2 = jnp.sum(diff * diff, -1) - t * t
            s = jnp.sum(jnp.where(t > t0, jnp.exp(-rho2 / (2 * sigma**2)), 0.0), 1)
            return jnp.mean(jnp.exp(-s))

        vg = jax.value_and_grad(one, argnums=(0, 1))

        @jax.custom_vjp
        def frac(P, Q):
            return jnp.mean(jax.lax.map(lambda d: one(P, Q, d), dirs))

        def fwd(P, Q):
            v, (gp, gq) = jax.lax.map(lambda d: vg(P, Q, d), dirs)
            return jnp.mean(v), (jnp.mean(gp, 0), jnp.mean(gq, 0))

        def bwd(res, ct):
            return ct * res[0], ct * res[1]

        frac.defvjp(fwd, bwd)
        return lambda r: frac(r[ti], r[oi])

    def los_visible(self, x):
        """Visible fraction of every tagged compressor / turbine face over its threat cone."""
        if not self._los:
            return jnp.zeros(0)
        r = self.geom.sampler.points(x)[0]
        return jnp.stack([f(r) for f in self._los])

    # ---- the vector ------------------------------------------------------------------
    def measures(self, x) -> dict:
        aspect, chine = self.fuselage_sections(x)
        return dict(sweep=self.edge_sweeps(x), align=self.alignment_error(x), corner=self.corner_deviation(x),
                    aspect=aspect, chine=chine, cant=self.tail_cant(x), los=self.los_visible(x))

    def constraints(self, x):
        """Vector that must stay >= 0, order one, in the order of ``names``."""
        m, rl = self.measures(x), self.rules
        lo, hi = rl.tail_cant_deg
        cant = jnp.stack([(m["cant"] - lo) / 10.0, (hi - m["cant"]) / 10.0], 1).reshape(-1)
        return jnp.concatenate([
            (rl.alignment_tolerance_deg - m["align"]) / 10.0,
            m["corner"] / rl.min_dihedral_deviation_deg - 1.0,
            m["aspect"] / rl.min_fuselage_aspect - 1.0,
            1.0 - m["chine"] / rl.max_chine_angle_deg,
            cant,
            (rl.los_tolerance - m["los"]) * 10.0,
        ])

    def report(self, x, held: Optional[Sequence[float]] = None, tol: float = 1e-3) -> List[dict]:
        """One row per rule item: measured value, limit, whether it is met. ``held`` are the
        relaxation offsets of the optimiser (non-zero = the rule could not be reached and is held
        at its best value instead)."""
        xj = jnp.asarray(x)
        m = {k: np.asarray(v) for k, v in self.measures(xj).items()}
        c = np.asarray(self.constraints(xj))
        rl = self.rules
        lo, hi = rl.tail_cant_deg
        tg = "/".join(f"{abs(t):g}" for t in rl.planform_alignment_deg)
        vals = ([(f"sweep {s:.1f} deg", f"{tg} +- {rl.alignment_tolerance_deg:g} deg") for s in m["sweep"]]
                + [(f"{v:.1f} deg from 90", f">= {rl.min_dihedral_deviation_deg:g} deg") for v in m["corner"]]
                + [(f"width/height {v:.2f}", f">= {rl.min_fuselage_aspect:g}") for v in m["aspect"]]
                + [(f"chine angle {v:.1f} deg", f"<= {rl.max_chine_angle_deg:g} deg") for v in m["chine"]]
                + [p for v in m["cant"] for p in ((f"cant {v:.1f} deg", f">= {lo:g} deg"), (f"cant {v:.1f} deg", f"<= {hi:g} deg"))]
                + [(f"{100 * v:.1f} % of rays reach the face", f"<= {100 * rl.los_tolerance:g} %") for v in m["los"]])
        rows = []
        for i, (name, (val, lim)) in enumerate(zip(self.names, vals)):
            h = float(held[i]) if held is not None else 0.0
            rows.append(dict(rule=name, value=val, limit=lim, margin=float(c[i]), met=bool(c[i] >= -tol),
                             held_at_best=bool(h < 0.0)))
        rows.append(dict(rule="external_stores", value=f"{self.n_stores} store faces", limit="0",
                         margin=float(-self.n_stores), met=self.n_stores == 0, held_at_best=False))
        return rows


# --------------------------------------------------------------------------
# the functions named in the brief
# --------------------------------------------------------------------------


@dataclass
class CadState:
    """A design point: the rule context of the aircraft and its packed control points (N, 3)."""

    rules: StealthRules
    x: jnp.ndarray


def planform_alignment_constraint(cad_state: CadState, target_angles=(45.0, -45.0), tol_deg: float = 2.0):
    """tol - |sweep - nearest target| [deg] for every leading / trailing edge; >= 0 when aligned."""
    return tol_deg - cad_state.rules.alignment_error(cad_state.x, target_angles)


def dihedral_corner_constraint(cad_state: CadState, min_deviation_from_90: float = 25.0):
    """|psi - 90 deg| - minimum [deg] for every junction; >= 0 when no corner reflector."""
    return cad_state.rules.corner_deviation(cad_state.x) - min_deviation_from_90


def fuselage_flattening_constraint(cad_state: CadState, min_aspect_ratio: float = 2.2, max_chine_angle: float = 35.0):
    """[width / height - minimum, maximum chine angle - chine angle] over the fuselage stations."""
    aspect, chine = cad_state.rules.fuselage_sections(cad_state.x)
    return jnp.concatenate([aspect - min_aspect_ratio, max_chine_angle - chine])


def tail_cant_constraint(cad_state: CadState, min_cant_deg: float = 25.0, max_cant_deg: float = 38.0):
    """[cant - minimum, maximum - cant] [deg] for every fin."""
    c = cad_state.rules.tail_cant(cad_state.x)
    return jnp.stack([c - min_cant_deg, max_cant_deg - c], 1).reshape(-1)


def cavity_los_occlusion_constraint(cad_state: CadState, threat_cone=None, tolerance: float = 0.01):
    """tolerance - visible fraction for every tagged compressor / turbine face. The threat cone is
    fixed when the rule context is built (``los_*`` and ``exhaust_*`` of the rules); passing another
    cone here is not supported."""
    if threat_cone is not None:
        raise ValueError("set the threat cone in StealthDesignRules (los_az_deg, los_el_deg, exhaust_el_deg)")
    return tolerance - cad_state.rules.los_visible(cad_state.x)


def keep_in_volume_constraint(cad_state: CadState, keep_in_meshes=None, min_clearance: float = 0.02):
    """Skin-to-component distance minus ``min_clearance`` [m] for every keep-in volume of the
    geometry model (analytic boxes, spheres, cylinders and capsules; meshes are not supported)."""
    if keep_in_meshes is not None:
        raise ValueError("keep-in volumes are analytic shapes given to the GeometryModel, not meshes")
    g = cad_state.rules.geom
    return g.keep_in_margins(cad_state.x) * g.length_scale - min_clearance
