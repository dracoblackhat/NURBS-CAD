"""Build pipeline and solver-specific exports.

``build`` = compile -> write STEP -> read it back -> resolve faces. Every exporter works
from that re-read shape, so the face indices it writes are the ones a downstream OCP
STEP reader sees.

* ``export_rcs``         canonical STEP + ``rcs_config.json`` (cem_shape_opt, xband_stealth_opt)
* ``export_openfoam``    one STL per patch group, metres, + ``manifest.json`` (aero_structural)
* ``export_structural``  clean outer mould line STEP / BREP + metadata sidecar (structural_packaging)
* ``export_bundle``      all three, the IR, and the sidecars of imported propulsion assemblies
"""

from __future__ import annotations

import json
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepTools import BRepTools
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCP.StlAPI import StlAPI_Writer
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf
from scipy.spatial import cKDTree

from . import occ_utils as ou
from .face_resolver import Resolution, canonicalize, read_step, resolve, write_step
from .glb import build_glb, keep_in_meshes, tessellate
from .ir import AircraftDesignIR, AttachmentPartComponent
from .ocp_compiler import CompiledAircraft, compile_ir, is_closed_solid, union_bodies

XBAND_TAG = {"RAM": "RAM", "FSS_RADOME": "FSS_RADOME", "ABSORBER_CAVITY": "ABSORBING_CAVITY",
             "DIELECTRIC": "COATED_CANOPY"}
XBAND_INTERFACE = {"engine_face": "COMPRESSOR_FACE", "nozzle_exit": "TURBINE_FACE"}


@dataclass
class Build:
    ir: AircraftDesignIR
    compiled: CompiledAircraft
    shape: object  # re-read STEP shape, metres, export frame
    step_path: Path
    resolution: Resolution
    x_axis: str = "aft"

    @property
    def axes(self) -> dict:
        return {"x": self.x_axis, "y": "starboard", "z": "up",
                "forward": [-1, 0, 0] if self.x_axis == "aft" else [1, 0, 0], "up": [0, 0, 1],
                "handedness": "right" if self.x_axis == "aft" else "left"}


def _permute(resolution: Resolution, shape, to_ref) -> Resolution:
    """Re-index a resolution for another reading of the same geometry (other frame / unit):
    each face of ``shape`` takes the tags of the resolved face with the same signature."""
    all_faces = ou.faces(shape)
    props = [ou.face_props(f) for f in all_faces]
    if len(props) != len(resolution.faces):
        raise RuntimeError("face count changed between two readings of the same STEP geometry")
    ref = np.array([f.centroid for f in resolution.faces]).reshape(-1, 3)
    tree = cKDTree(ref)
    faces, used, remap = [], set(), {}
    for i, (c, _) in enumerate(props):
        c = to_ref(c)
        if i < len(ref) and np.linalg.norm(ref[i] - c) < 1e-6 and i not in used:
            j = i
        else:
            _, cand = tree.query(c, k=min(6, len(ref)))
            j = next(int(k) for k in np.atleast_1d(cand) if int(k) not in used)
        used.add(j)
        remap[j] = i
        f = resolution.faces[j]
        faces.append(type(f)(**{**f.__dict__, "face_index": i, "rule_ids": list(f.rule_ids),
                                "centroid": tuple(props[i][0]),
                                **dict(zip(("anchor", "normal"), map(tuple, ou.face_point_normal(all_faces[i]))))}))
    hits = {r: sorted(remap.get(i, i) for i in idx) for r, idx in resolution.rule_hits.items()}
    return Resolution(faces, list(resolution.warnings), hits)


def build(ir: AircraftDesignIR, workdir, assets: Optional[Path] = None, union: bool = False,
          keep_in: bool = True, x_axis: str = "aft", step_name: str = "aircraft.step") -> Build:
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    compiled = compile_ir(ir, assets, check_keep_in=keep_in)
    if union:
        compiled = union_bodies(compiled)
    path = workdir / step_name
    if compiled.face_count == 0:
        raise RuntimeError("nothing to build: " + "; ".join(e["message"] for e in compiled.errors) if compiled.errors
                           else "nothing to build: the design has no visible component")
    shape = canonicalize(compiled.shape, path)
    res = resolve(shape, compiled)
    if x_axis == "forward":  # same aircraft, X counted forward: x -> -x (Y stays starboard, Z up)
        t = gp_Trsf()
        t.SetMirror(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(1, 0, 0)))
        flipped = BRepBuilderAPI_Transform(shape, t, True).Shape()
        shape = canonicalize(flipped, path)
        res = _permute(res, shape, lambda c: c * (-1, 1, 1))
    elif x_axis != "aft":
        raise ValueError("x_axis must be 'aft' or 'forward'")
    return Build(ir, compiled, shape, path, res, x_axis)


def face_meta(b: Build) -> List[dict]:
    return [f.to_json() for f in b.resolution.faces]


def glb_bytes(b: Build, linear: Optional[float] = None) -> bytes:
    return build_glb(tessellate(b.shape, linear), face_meta(b), {"units": "m", "axes": b.axes})


def summary(b: Build) -> dict:
    """What the editor shows after a rebuild (everything except the mesh)."""
    c = b.compiled
    return dict(
        patch_count=b.resolution.patch_count,
        faces=face_meta(b),
        table=b.resolution.table(),
        rule_hits=b.resolution.rule_hits,
        warnings=b.resolution.warnings,
        errors=c.errors,
        keep_ins=[k.to_json() for k in c.keep_ins],
        keep_in_meshes=keep_in_meshes(c.keep_ins),
        bodies=[dict(body_id=x.body_id, component_id=x.component_id, body_role=x.body_role, side=x.side,
                     faces=len(x.origins), closed=x.closed) for x in c.bodies],
        timings={k: round(v, 4) for k, v in c.timings.items()},
        axes=b.axes,
    )


# --------------------------------------------------------------------- RCS


def rcs_config(b: Build) -> dict:
    fs = b.resolution.faces
    xb_tags, notes = {}, []
    for f in fs:
        if f.rcs_material in XBAND_TAG:
            xb_tags[str(f.face_index)] = XBAND_TAG[f.rcs_material]
        elif f.interface in XBAND_INTERFACE:
            xb_tags[str(f.face_index)] = XBAND_INTERFACE[f.interface]
    if any(f.rcs_material == "DIELECTRIC" for f in fs):
        notes.append("DIELECTRIC has no direct xband_stealth_opt tag; it is passed as COATED_CANOPY")
    return {
        "format": "nurbs-cad.rcs-config", "version": 1,
        "step_file": b.step_path.name, "unit": "m", "axes": b.axes,
        "face_order": "TopExp_Explorer(shape, TopAbs_FACE) over the shape read back from step_file",
        "patch_count": b.resolution.patch_count,
        "body_names": [f.body_name for f in fs],
        "body_roles": [f.body_role for f in fs],
        "component_ids": [f.component_id for f in fs],
        "face_tags": {str(f.face_index): f.rcs_material for f in fs},
        "aero_patch_types": {str(f.face_index): f.aero_patch_type for f in fs},
        "interfaces": {r: b.resolution.indices(interface=r) for r in ("engine_face", "nozzle_exit")},
        "rules": b.resolution.rule_hits,
        "warnings": b.resolution.warnings,
        "xband_stealth_opt": {
            # RunConfig fields. An OCP STEP reader returns millimetres for a metre file, hence "mm".
            "cad_file": b.step_path.name, "length_unit": "mm",
            "nose_axis": "-x" if b.x_axis == "aft" else "+x", "up_axis": "+z",
            "patch_tags": {str(f.face_index): f.body_name for f in fs},
            "boundary": {"face_tags": xb_tags},
            "notes": notes,
        },
    }


def export_rcs(b: Build, outdir) -> Dict[str, Path]:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    step = outdir / b.step_path.name
    if step.resolve() != b.step_path.resolve():
        shutil.copyfile(b.step_path, step)
    cfg = outdir / "rcs_config.json"
    cfg.write_text(json.dumps(rcs_config(b), indent=1))
    return {"step": step, "config": cfg}


# ----------------------------------------------------------------- OpenFOAM


def export_openfoam(b: Build, outdir, ascii: bool = False, linear: Optional[float] = None,
                    angular: float = 0.3) -> Dict[str, object]:
    """One STL per patch group in metres: ``wall_<body role>.stl``, ``engine_face.stl``,
    ``nozzle_exit.stl``, ``symmetry.stl``, and the aero_structural patch manifest."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    if linear is None:
        lo, hi = ou.bbox(b.shape)
        linear = max(float(np.linalg.norm(hi - lo)) * 5e-4, 1e-5)
    BRepMesh_IncrementalMesh(b.shape, linear, False, angular, True)
    all_faces = ou.faces(b.shape)
    groups: Dict[str, List[int]] = {}
    kinds: Dict[str, str] = {}
    for f in b.resolution.faces:
        name = f"wall_{f.body_role}" if f.aero_patch_type == "wall" else f.aero_patch_type
        groups.setdefault(name, []).append(f.face_index)
        kinds[name] = f.aero_patch_type
    patches, files = [], []
    for name in sorted(groups):
        path = outdir / f"{name}.stl"
        w = StlAPI_Writer()
        w.ASCIIMode = bool(ascii)
        if not w.Write(ou.compound([all_faces[i] for i in groups[name]]), str(path)):
            raise IOError(f"could not write {path}")
        files.append(path)
        patches.append({"name": name, "file": path.name, "type": kinds[name], "step_face_indices": groups[name],
                        "components": sorted({b.resolution.faces[i].component_id for i in groups[name]})})
    closed = [is_closed_solid(x.shape) for x in b.compiled.bodies if x.closed]
    manifest = {
        "format": "aero_structural.patches", "version": 1, "unit": "m",
        "frame": {"forward": b.axes["forward"], "up": b.axes["up"]},
        "patches": patches,
        "source": {"step_file": b.step_path.name, "patch_count": b.resolution.patch_count,
                   "bodies": len(b.compiled.bodies), "every_body_closed": bool(all(closed)),
                   "bodies_fused": len([x for x in b.compiled.bodies if x.closed]) == 1,
                   "tessellation": {"linear_deflection_m": linear, "angular_deflection_rad": angular}},
    }
    mpath = outdir / "manifest.json"
    mpath.write_text(json.dumps(manifest, indent=1))
    return {"manifest": mpath, "files": files, "patches": patches}


# --------------------------------------------------------------- structural


def export_structural(ir: AircraftDesignIR, outdir, assets: Optional[Path] = None, x_axis: str = "aft") -> Dict[str, object]:
    """Clean outer mould line: no zone imprints, no control-surface cuts, no keep-ins, bodies
    fused into one solid when the boolean succeeds. Writes ``oml.step``, ``oml.brep`` and
    ``oml_meta.json`` (units, axes, closure, the gmsh physical groups to create)."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    clean = ir.model_copy(deep=True)
    clean.zone_rules, clean.keep_ins = [], []
    for c in clean.components:
        if hasattr(c, "control_surfaces"):
            c.control_surfaces = []
    compiled = compile_ir(clean, assets, check_keep_in=False)
    solids = [x.shape for x in compiled.bodies if x.closed]
    fused, shape, note = False, ou.compound(solids), ""
    if len(solids) > 1:
        try:
            u = union_bodies(compiled)
            cand = next(x.shape for x in u.bodies if x.body_id == "union")
            uni = ShapeUpgrade_UnifySameDomain(cand, True, True, False)
            uni.Build()
            cand = uni.Shape()
            if len(ou.solids(cand)) >= 1 and is_closed_solid(cand):
                shape, fused = cand, True
            else:
                note = "fuse result was not a closed solid; closed bodies are written side by side"
        except Exception as exc:
            note = f"fuse failed ({exc}); closed bodies are written side by side"
    elif len(solids) == 1:
        shape, fused = solids[0], True
    if x_axis == "forward":
        t = gp_Trsf()
        t.SetMirror(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(1, 0, 0)))
        shape = BRepBuilderAPI_Transform(shape, t, True).Shape()
    step, brep = outdir / "oml.step", outdir / "oml.brep"
    write_step(shape, step)
    BRepTools.Write_s(shape, str(brep))
    lo, hi = ou.bbox(shape, tight=True)
    meta = {
        "format": "nurbs-cad.oml", "version": 1, "unit": "m",
        "axes": {"x": x_axis, "y": "starboard", "z": "up"},
        "files": {"step": step.name, "brep": brep.name},
        "watertight": bool(all(is_closed_solid(s) for s in ou.solids(shape))) and bool(ou.solids(shape)),
        "fused_single_solid": fused and len(ou.solids(shape)) == 1,
        "solids": len(ou.solids(shape)), "faces": len(ou.faces(shape)),
        "bbox_min": lo.tolist(), "bbox_max": hi.tolist(),
        "volume_m3": float(sum(abs(ou.volume(s)) for s in ou.solids(shape))),
        "area_m2": float(ou.area(shape)),
        "symmetry_plane": {"point": [0, 0, 0], "normal": [0, 1, 0]},
        "gmsh_physical_groups": {
            "OML_SKIN": "every face of the solid (shell elements, skin thickness)",
            "AERO_LOAD": "the same faces, pressure-loaded side",
            "ROOT_FIX": "skin trace of the symmetry plane y = 0 (lines, clamped)",
        },
        "components": [c.id for c in clean.components if c.visible],
        "note": note,
    }
    (outdir / "oml_meta.json").write_text(json.dumps(meta, indent=1))
    return {"step": step, "brep": brep, "meta": outdir / "oml_meta.json", "info": meta}


# ------------------------------------------------------------------- bundle


def propulsion_sidecars(b: Build, outdir, assets: Optional[Path]) -> List[dict]:
    """Copy the manifest / tags of imported propulsion assemblies next to the exports and
    list where their engine_face / nozzle_exit interfaces ended up (face indices)."""
    out = []
    for c in b.ir.components:
        if not isinstance(c, AttachmentPartComponent) or c.propulsion is None:
            continue
        d = Path(outdir) / "propulsion" / c.id
        d.mkdir(parents=True, exist_ok=True)
        if c.propulsion.manifest is not None:
            (d / "manifest.json").write_text(json.dumps(c.propulsion.manifest, indent=1))
        if c.propulsion.tags is not None:
            (d / "tags.json").write_text(json.dumps(c.propulsion.tags, indent=1))
        src = Path(assets) / c.propulsion.asset_id / c.propulsion.step_file if assets else None
        if src is not None and src.is_file():
            shutil.copyfile(src, d / c.propulsion.step_file)
        iface = {r: [f.face_index for f in b.resolution.faces if f.component_id == c.id and f.interface == r]
                 for r in ("engine_face", "nozzle_exit")}
        out.append({"component_id": c.id, "name": c.name, "mode": c.propulsion.mode, "units": c.propulsion.units,
                    "interfaces": iface, "folder": f"propulsion/{c.id}"})
    return out


def export_bundle(ir: AircraftDesignIR, outdir, assets: Optional[Path] = None, x_axis: str = "aft",
                  union: bool = False, ascii_stl: bool = False, make_zip: bool = True) -> Dict[str, object]:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    b = build(ir, outdir / "rcs", assets, union=union, x_axis=x_axis)
    rcs = export_rcs(b, outdir / "rcs")
    foam = export_openfoam(b, outdir / "openfoam", ascii=ascii_stl)
    struct = export_structural(ir, outdir / "structural", assets, x_axis)
    prop = propulsion_sidecars(b, outdir, assets)
    if prop:
        cfg = json.loads(rcs["config"].read_text())
        cfg["propulsion"] = prop
        rcs["config"].write_text(json.dumps(cfg, indent=1))
        man = json.loads(foam["manifest"].read_text())
        man["propulsion"] = prop
        foam["manifest"].write_text(json.dumps(man, indent=1))
    (outdir / "aircraft_design.json").write_text(ir.model_dump_json(indent=1))
    index = {
        "format": "nurbs-cad.aircraft-bundle", "version": 1, "name": ir.name, "axes": b.axes,
        "patch_count": b.resolution.patch_count,
        "rcs": {"step": "rcs/" + rcs["step"].name, "config": "rcs/rcs_config.json"},
        "openfoam": {"manifest": "openfoam/manifest.json", "files": ["openfoam/" + p.name for p in foam["files"]]},
        "structural": {"step": "structural/oml.step", "brep": "structural/oml.brep", "meta": "structural/oml_meta.json",
                       "watertight": struct["info"]["watertight"], "fused_single_solid": struct["info"]["fused_single_solid"]},
        "propulsion": prop, "design": "aircraft_design.json",
        "warnings": b.resolution.warnings, "errors": b.compiled.errors,
    }
    (outdir / "bundle.json").write_text(json.dumps(index, indent=1))
    result: Dict[str, object] = {"build": b, "index": index, "dir": outdir}
    if make_zip:
        z = outdir.with_suffix(".zip")
        with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(outdir.rglob("*")):
                if p.is_file():
                    zf.write(p, p.relative_to(outdir))
        result["zip"] = z
    return result
