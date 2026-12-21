"""One entry point for the three scattering solvers.

=========  ==========================================================
solver     model
=========  ==========================================================
po         Physical Optics, perfect conductor (:mod:`curved_cem`)
po-ibc     Physical Optics with R_TE / R_TM of a material stack
           (:mod:`po_ibc`); fast, differentiable, any electrical size
mom-ibc    Curvilinear Method of Moments, impedance boundary condition
           (:mod:`mom_ibc`); full wave, small / moderate bodies only
=========  ==========================================================
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

from . import curved_cem as cc
from . import materials as mat

SOLVERS = ("po", "po-ibc", "mom-ibc")

__all__ = ["SOLVERS", "normalize_solver", "resolve_material", "compute_rcs"]


def normalize_solver(name: Optional[str], material=None) -> str:
    """Canonical solver name; ``None`` / "auto" -> po for PEC, po-ibc otherwise."""
    if name is None or str(name).lower() == "auto":
        return "po" if _all_pec(material) else "po-ibc"
    key = str(name).lower().replace("_", "-")
    key = {"poibc": "po-ibc", "ibc": "po-ibc", "mom": "mom-ibc", "momibc": "mom-ibc", "pec": "po", "po-pec": "po"}.get(key, key)
    if key not in SOLVERS:
        raise ValueError(f"unknown solver {name!r}; choose from {SOLVERS}")
    return key


def resolve_material(material, n_patches: Optional[int] = None):
    """None / spec string / Stack / MaterialConfig / list -> Stack or list of Stacks."""
    if isinstance(material, mat.MaterialConfig):
        if n_patches is None:
            return material.stack
        return material.for_patches(n_patches)
    if isinstance(material, (list, tuple)):
        return [mat.as_stack(m) for m in material]
    return mat.as_stack(material)


def _all_pec(material) -> bool:
    if material is None:
        return True
    try:
        m = resolve_material(material)
    except Exception:
        return False
    return all(s.is_pec for s in (m if isinstance(m, list) else [m]))


def compute_rcs(
    model,
    freqs,
    az,
    el,
    solver: Optional[str] = None,
    material=None,
    bistatic: Optional[Tuple[float, float]] = None,
    length_scale: float = 1.0,
    patch_material: Optional[Sequence[int]] = None,
    log=None,
    **kw,
) -> cc.RCSResult:
    """RCS sweep with the chosen solver.

    ``material``: None (PEC), a preset spec such as ``"salisbury:f0_ghz=10"``,
    a :class:`materials.Stack`, a :class:`materials.MaterialConfig`, or a
    list with one stack per patch. ``bistatic=(inc_az, inc_el)`` fixes the
    transmitter. Extra keywords go to the solver (``order``, ``cell_size``
    for PO; ``cells_per_wavelength``, ``degree``, ``solver_kw`` for MoM).
    """
    patches = getattr(model, "patches", model)
    stack = resolve_material(material, len(patches))
    name = normalize_solver(solver, stack)
    if name == "po":
        if not _all_pec(stack):
            raise ValueError("solver 'po' is PEC only; use 'po-ibc' or 'mom-ibc' with a material")
        if bistatic is None:
            return cc.monostatic_rcs(model, freqs, az, el, length_scale=length_scale, **kw)
        return cc.bistatic_rcs(model, freqs, bistatic[0], bistatic[1], az, el, length_scale=length_scale, **kw)
    if name == "po-ibc":
        from . import po_ibc

        if bistatic is None:
            return po_ibc.monostatic_rcs(model, freqs, az, el, stack, length_scale=length_scale,
                                         patch_material=patch_material, **kw)
        return po_ibc.bistatic_rcs(model, freqs, bistatic[0], bistatic[1], az, el, stack,
                                   length_scale=length_scale, patch_material=patch_material, **kw)
    from . import mom_ibc

    if bistatic is None:
        return mom_ibc.monostatic_rcs(model, freqs, az, el, stack, length_scale=length_scale,
                                      patch_material=patch_material, log=log, **kw)
    return mom_ibc.bistatic_rcs(model, freqs, bistatic[0], bistatic[1], az, el, stack, length_scale=length_scale,
                                patch_material=patch_material, log=log, **kw)
