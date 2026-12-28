"""Aerodynamics of the aircraft being shaped, straight from its NURBS control points.

The leading and trailing edges of every lifting surface are found once on the
original skin (the foremost and rearmost surface point at a row of span
stations). Those surface points are then followed in parameter space as the
control points move, which makes the vortex lattice, the drag build-up and all
aerodynamic constraints differentiable in the design variables.
"""

from __future__ import annotations

from typing import List, Optional

import jax
import jax.numpy as jnp
import numpy as np

from ..cad.evaluate import control_layout, eval_points, point_table
from . import vlm_solver as vlm
from .drag import atmosphere, body_form_factor, korn_wave_drag, skin_friction, wing_form_factor

__all__ = ["AeroModel"]


class AeroModel:
    """``geom`` is the :class:`..geometry.constraints.GeometryModel` of the same
    aircraft (its skin samples give wetted areas and volumes); ``regions`` come
    from :func:`..cad.parameterization.build_regions`; ``cfg`` is an
    :class:`..schemas.AeroConstraints`."""

    ALPHA_MAX = np.deg2rad(12.0)

    def __init__(self, model, regions, geom, cfg=None, n_span: int = 8, n_chord: int = 4):
        from ..geometry.frame import body_groups
        from ..schemas import AeroConstraints

        self.cfg = cfg or AeroConstraints()
        self.geom = geom
        self.frame = geom.frame
        self.length_scale = geom.length_scale
        self.n_chord = int(n_chord)
        patches = model.patches
        self.layout = control_layout(patches)
        self._w = jnp.asarray(self.layout.weights)
        self._R = jnp.asarray(self.frame.R)
        self._origin = jnp.asarray(self.frame.origin)
        bodies = np.asarray(model.bodies) if getattr(model, "bodies", None) is not None else body_groups(patches)
        x0 = geom.x0

        # ---- find the edges of every lifting surface on the original skin
        pid, uu, vv, self.surfaces = [], [], [], []
        for r in regions:
            if r.kind not in ("wing", "tail"):
                continue
            for body in np.unique(bodies[r.patches]):
                ids = [i for i in r.patches if bodies[i] == body]
                P, U, V = [], [], []
                for i in ids:
                    p = patches[i]
                    u = np.linspace(p.knots_u[0], p.knots_u[-1], 97)
                    v = np.linspace(p.knots_v[0], p.knots_v[-1], 97)
                    Ug, Vg = np.meshgrid(u, v, indexing="ij")
                    P.append(np.full(Ug.size, i))
                    U.append(Ug.ravel())
                    V.append(Vg.ravel())
                P, U, V = np.concatenate(P), np.concatenate(U), np.concatenate(V)
                tab = point_table(patches, self.layout, P, U, V)
                xb = self.frame.to_body(np.asarray(_eval(jnp.asarray(x0), self._w, tab).r))
                s = xb[:, 1] if r.kind == "wing" else xb[:, 2]
                both = r.kind == "wing" and s.min() < -0.05 * np.ptp(s) and s.max() > 0.05 * np.ptp(s)
                n = 2 * n_span if both else n_span
                stations = np.linspace(s.min(), s.max(), n + 1)
                band = 0.6 * np.ptp(s) / 96
                start = len(pid)
                for sj in stations:
                    m = np.abs(s - sj) <= band
                    if m.sum() < 4:
                        m = np.abs(s - sj) <= np.sort(np.abs(s - sj))[8]
                    cand = np.where(m)[0]
                    for k in (cand[np.argmax(xb[cand, 0])], cand[np.argmin(xb[cand, 0])]):
                        pid.append(P[k])
                        uu.append(U[k])
                        vv.append(V[k])
                self.surfaces.append(dict(region=r.name, kind=r.kind, body=int(body), patches=ids,
                                          slice=(start, len(pid)), closed=True))
        self.available = any(s["kind"] == "wing" for s in self.surfaces)
        if not self.available:
            return
        self._tab = point_table(patches, self.layout, np.array(pid), np.array(uu), np.array(vv))
        # per-sample bookkeeping for wetted areas and body volumes
        sp = geom.sampler.pid
        self._ext = jnp.asarray(geom.exterior, float)
        self._valid = jnp.asarray(geom.sampler.valid, float)
        for s in self.surfaces:
            s["mask"] = jnp.asarray(np.isin(sp, s["patches"]), float)
        fus = [i for r in regions if r.kind == "fuselage" for i in r.patches]
        self._fus_mask = jnp.asarray(np.isin(sp, fus), float) if fus else None

        # ---- references, frozen on the original aircraft
        atm = atmosphere(self.cfg.altitude_m)
        self.mach = float(self.cfg.mach)
        self._re_per_m = atm["rho"] * self.mach * atm["a"] / atm["mu"]
        x0j = jnp.asarray(x0)
        edges = self._edges(x0j)
        areas = [float(vlm.planform(le, te)["area"]) if s["kind"] == "wing" else 0.0
                 for s, (le, te) in zip(self.surfaces, edges)]
        self.main = int(np.argmax(areas))
        pf = vlm.planform(*edges[self.main])
        # left and right halves built as separate bodies share a region: the reference area is their sum
        same = [k for k, s in enumerate(self.surfaces) if s["region"] == self.surfaces[self.main]["region"]]
        self.sref = float(sum(areas[k] for k in same))
        self.cref, self.bref = float(pf["mac"]), float(pf["span"]) * len(same)
        if self._fus_mask is not None:
            r0 = (np.asarray(geom._r0) - self.frame.origin) @ self.frame.R.T
            m = np.asarray(self._fus_mask * self._valid) > 0
            ext = np.ptp(r0[m], axis=0)
            self._fus_len = float(ext[0])
            self._fus_ff = float(body_form_factor(ext[0] / np.sqrt(ext[1] * ext[2])))
        self._chord0 = jnp.concatenate([le[:, 0] - te[:, 0] for le, te in edges])
        # which edge strips the alignment rule applies to (not the streamwise ones), fixed on the original
        free = float(geom.rules.alignment_free_sweep_deg)
        self._align_mask = []
        for le, te in edges:
            masks = []
            for line in (np.asarray(le), np.asarray(te)):
                dd = line[1:] - line[:-1]
                masks.append(jnp.asarray(np.degrees(np.arctan2(np.abs(dd[:, 0]), np.abs(dd[:, 1]))) < free, float))
            self._align_mask.append(masks)
        self.x_cg = 0.0
        base = self._raw(x0j)
        lo, hi = self.cfg.static_margin
        if self.cfg.cg_x is not None:
            self.x_cg = float(self.cfg.cg_x)
        else:  # no centre of gravity given: put it so the original sits mid-range
            self.x_cg = float(base["x_np"]) + 0.5 * (lo + hi) * self.cref
        self.evaluate = jax.jit(self._evaluate)
        self.baseline = {k: float(v) for k, v in self.evaluate(x0j).items()}
        if self.cfg.min_lift_to_drag is not None:
            self.ld_limit = float(self.cfg.min_lift_to_drag)
        else:
            self.ld_limit = self.baseline["L_D"] * (1.0 - self.cfg.max_lift_to_drag_loss)

    # ------------------------------------------------------------------
    def _edges(self, x) -> List[tuple]:
        """Leading- and trailing-edge points (S + 1, 3) of every surface, body axes."""
        r = (eval_points(x, self._w, self._tab).r - self._origin) @ self._R.T
        out = []
        for s in self.surfaces:
            a, b = s["slice"]
            q = r[a:b].reshape(-1, 2, 3)
            out.append((q[:, 0], q[:, 1]))
        return out

    def _raw(self, x) -> dict:
        edges = self._edges(x)
        lat = vlm.merge([vlm.make_lattice(le, te, self.n_chord) for le, te in edges])
        xref = jnp.array([self.x_cg, 0.0, 0.0])
        out = vlm.polar(lat, self.mach, self.sref, self.cref, xref)
        out["lattice"] = lat
        out["edges"] = edges
        return out

    def _evaluate(self, x) -> dict:
        """Trimmed-lift aerodynamics at the configured Mach number and lift coefficient."""
        raw = self._raw(x)
        cl = self.cfg.target_cl
        alpha = (cl - raw["CL0"]) / raw["CLa"]
        xref = jnp.array([self.x_cg, 0.0, 0.0])
        sol = vlm.solve(raw["lattice"], alpha, self.mach, self.sref, self.cref, xref)
        r, n, dS = self.geom.sampler.points(x)
        L = self.length_scale
        cd0, cdw = 0.0, 0.0
        for k, (s, (le, te)) in enumerate(zip(self.surfaces, raw["edges"])):
            if s["kind"] == "tail":  # span runs along z: swap so the planform integrals see it
                le_p, te_p = le[:, jnp.array([0, 2, 1])], te[:, jnp.array([0, 2, 1])]
            else:
                le_p, te_p = le, te
            pf = vlm.planform(le_p, te_p)
            chord = le[:, 0] - te[:, 0]
            ds = jnp.sqrt(jnp.sum((le[1:, 1:] - le[:-1, 1:]) ** 2, -1))
            c2 = jnp.sum((chord[:-1] ** 2 + chord[:-1] * chord[1:] + chord[1:] ** 2) / 3.0 * ds)
            vol = jnp.abs(jnp.sum(jnp.sum(r * n, -1) * dS * s["mask"])) / 3.0
            tc = jnp.clip(vol / (0.68 * c2), 0.02, 0.25)
            xm = 0.5 * (le[:, 0] + te[:, 0])
            dxm = xm[1:] - xm[:-1]
            cos_m = jnp.sum(ds * ds / jnp.sqrt(ds**2 + dxm**2 + 1e-300) * 0.5 * (chord[:-1] + chord[1:])) / pf["area"]
            sweep = jnp.arccos(jnp.clip(cos_m, 0.2, 1.0))
            swet = jnp.sum(dS * s["mask"] * self._ext)
            cf = skin_friction(self._re_per_m * pf["mac"] * L, self.mach)
            cd0 = cd0 + cf * wing_form_factor(tc, self.mach, sweep) * swet / self.sref
            if k == self.main:
                cdw = korn_wave_drag(self.mach, cl, tc, sweep)
                main = dict(thickness_ratio=tc, sweep_mid_deg=jnp.rad2deg(sweep), wing_area=pf["area"])
        if self._fus_mask is not None:
            swet = jnp.sum(dS * self._fus_mask * self._ext)
            cd0 = cd0 + skin_friction(self._re_per_m * self._fus_len * L, self.mach) * self._fus_ff * swet / self.sref
        cd0 = 1.05 * cd0  # gaps, protuberances
        cd = cd0 + sol["CDi"] + cdw
        sm = (self.x_cg - raw["x_np"]) / self.cref
        return dict(CL=jnp.asarray(cl), alpha_deg=jnp.rad2deg(alpha), CLa=raw["CLa"], CD0=cd0, CDi=sol["CDi"],
                    CDw=cdw, CD=cd, L_D=cl / cd, Cm=sol["Cm"], x_np=raw["x_np"], static_margin=sm, **main)

    # ------------------------------------------------------------------
    def constraint_names(self) -> List[str]:
        names = ["lift_to_drag", "static_margin_min", "static_margin_max", "trim_alpha", "min_chord"]
        return names if self.available else []

    def chord_ratio(self, x):
        """Chord of every span station of every lifting surface over its original value."""
        return jnp.concatenate([le[:, 0] - te[:, 0] for le, te in self._edges(x)]) / self._chord0

    def constraints(self, x):
        """Vector that must stay >= 0."""
        if not self.available:
            return jnp.zeros(0)
        a = self._evaluate(x)
        lo, hi = self.cfg.static_margin
        ratio = self.chord_ratio(x)
        chord = -jax.scipy.special.logsumexp(-50.0 * ratio) / 50.0 - self.cfg.min_chord_ratio  # soft minimum
        return jnp.stack([a["L_D"] / self.ld_limit - 1.0, a["static_margin"] - lo, hi - a["static_margin"],
                          1.0 - jnp.deg2rad(a["alpha_deg"]) / self.ALPHA_MAX, chord])

    def planform_alignment(self, x, rules):
        """The alignment penalty of :meth:`..geometry.constraints.GeometryModel.alignment_penalty`
        measured on the leading- and trailing-edge lines of the flat lifting surfaces instead of on
        sharp B-Rep edges. Used for smooth skins, whose rounded edges are not B-Rep edges."""
        fam = jnp.asarray(rules.planform_alignment_deg, float)
        num, den = 0.0, 0.0
        for s, (le, te), free in zip(self.surfaces, self._edges(x), self._align_mask):
            if s["kind"] != "wing":
                continue
            for line, m in ((le, free[0]), (te, free[1])):
                d = line[1:] - line[:-1]
                psi = jnp.rad2deg(jnp.arctan2(jnp.sqrt(d[:, 0] ** 2 + 1e-12 * self.sref), jnp.sqrt(d[:, 1] ** 2 + 1e-12 * self.sref)))
                dist = jnp.sqrt((psi[:, None] - fam[None, :]) ** 2 + 1e-6)
                near = -jax.scipy.special.logsumexp(-dist / 0.5, axis=1) * 0.5 if fam.shape[0] > 1 else dist[:, 0]
                excess = jnp.maximum(near - rules.alignment_tolerance_deg, 0.0)
                w = jnp.sqrt(jnp.sum(d * d, -1)) * m
                num, den = num + jnp.sum(w * excess**2), den + jnp.sum(w)
        return num / jnp.maximum(den, 1e-300) / 100.0

    def edge_sweeps(self, x) -> List[dict]:
        """Length-weighted mean sweep of the leading and trailing edge of every flat lifting surface."""
        out = []
        for s, (le, te) in zip(self.surfaces, self._edges(jnp.asarray(x))):
            if s["kind"] != "wing":
                continue
            row = dict(region=s["region"], body=s["body"])
            for name, line in (("le", np.asarray(le)), ("te", np.asarray(te))):
                d = line[1:] - line[:-1]
                ln = np.linalg.norm(d, axis=1)
                row[f"{name}_sweep_deg"] = float(np.sum(np.degrees(np.arctan2(np.abs(d[:, 0]), np.abs(d[:, 1]))) * ln) / ln.sum())
            out.append(row)
        return out

    def report(self, x) -> Optional[dict]:
        if not self.available:
            return None
        out = {k: float(v) for k, v in self.evaluate(jnp.asarray(x)).items()}
        out["min_chord_ratio"] = float(jnp.min(self.chord_ratio(jnp.asarray(x))))
        return out


_eval = jax.jit(eval_points)
