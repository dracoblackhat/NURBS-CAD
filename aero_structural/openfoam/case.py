"""OpenFOAM case generator for external aerodynamics of an airframe.

Writes a complete steady RANS (k-omega SST) case: blockMesh background mesh,
snappyHexMesh body-fitted mesh, free-stream boundary conditions on the outer
box, force / wall-shear / y+ / surface-sampling function objects.

Solver choice: ``simpleFoam`` below Mach 0.3, ``rhoSimpleFoam`` (transonic
pressure equation above Mach 0.7) up to low supersonic.  Dictionaries follow
the OpenFOAM.com (ESI) syntax, v1912 and later.
"""
from __future__ import annotations

import json
import math
import os
import stat
from dataclasses import dataclass, asdict, field

import numpy as np

from ..conditions import FlightCondition
from ..geometry import Geometry

PRESETS = {
    #            base cells / D, surface levels, layers, iterations
    "draft":  dict(base_cells=3, surface_level=(3, 4), layers=0, iterations=300),
    "coarse": dict(base_cells=4, surface_level=(4, 5), layers=5, iterations=600),
    "medium": dict(base_cells=5, surface_level=(5, 6), layers=8, iterations=1200),
    "fine":   dict(base_cells=6, surface_level=(6, 7), layers=10, iterations=2500),
}


@dataclass
class CaseSettings:
    preset: str = "coarse"
    base_cells: int | None = None            # background cells per body size D
    surface_level: tuple | None = None       # (min, max) snappy refinement level on the body
    layers: int | None = None                # maximum number of prism layers (0 = none)
    layer_expansion: float = 1.3
    y_plus_target: float = 60.0              # layers are not made thinner than this (wall functions)
    iterations: int | None = None
    upstream: float = 10.0                   # wind-tunnel box extents in body sizes
    downstream: float = 20.0
    lateral: float = 10.0
    max_background_cells: int = 60000        # the background mesh is coarsened (and the body levels raised) to this
    symmetry: bool = False                   # half model about y = 0 (needs beta = 0)
    solver: str = "auto"                     # auto | simpleFoam | rhoSimpleFoam | sonicFoam
    edge_refinement: int = 1                 # extra refinement levels on sharp (leading / trailing) edges
    flow_throughs: float = 2.5               # sonicFoam: simulated time, in passes over two body sizes
    max_courant: float = 0.5                 # sonicFoam
    n_procs: int = 1
    write_interval: int | None = None
    feature_angle: float = 150.0
    residual_p: float = 1e-5
    reference_area: float | None = None      # default: frontal area
    reference_length: float | None = None    # default: body length (c_ref)
    reference_span: float | None = None      # default: span (b_ref), for roll and yaw moment coefficients
    cofr: tuple | None = None                # moment reference point

    def resolved(self) -> "CaseSettings":
        p = PRESETS[self.preset]
        d = asdict(self)
        for k, v in p.items():
            if d.get(k) is None:
                d[k] = v
        d["surface_level"] = tuple(d["surface_level"])
        return CaseSettings(**d)


_HEADER = """/*--------------------------------*- C++ -*----------------------------------*\\
| aero_structural generated case (OpenFOAM.com v1912+ syntax)                 |
\\*---------------------------------------------------------------------------*/
FoamFile
{{
    version     2.0;
    format      ascii;
    class       {cls};
    object      {obj};
}}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

"""


def _write(case, rel, cls, body):
    path = os.path.join(case, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(_HEADER.format(cls=cls, obj=os.path.basename(rel)))
        f.write(body.strip() + "\n")


def _v(a):
    return "(" + " ".join(f"{float(x):.9g}" for x in a) + ")"


SONIC_FROM = 1.3        # steady rhoSimpleFoam below, transient sonicFoam from here up
MACH_MAX = 5.0


def _split_procs(n: int):
    """Factor n into three near-equal factors, largest along x (the long domain axis)."""
    best = (n, 1, 1)
    for a in range(1, n + 1):
        if n % a:
            continue
        for b in range(1, n // a + 1):
            if (n // a) % b:
                continue
            f = tuple(sorted((a, b, n // a // b), reverse=True))
            if max(f) - min(f) < max(best) - min(best):
                best = f
    return best


def choose_solver(cond: FlightCondition, requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    return "simpleFoam" if cond.mach < 0.3 else "rhoSimpleFoam" if cond.mach < SONIC_FROM else "sonicFoam"


def domain(geom: Geometry, s: CaseSettings):
    """Outer box, background cell size and counts.

    The background cell is ``size / base_cells`` doubled as often as needed to keep the
    background mesh under ``max_background_cells``; :func:`level_shift` gives that number
    of doublings, which is added to every refinement level so the body resolution stays.
    """
    lo, hi = geom.bbox
    size = float((hi - lo).max())
    c = 0.5 * (lo + hi)
    dmin = np.array([lo[0] - s.upstream * size, c[1] - s.lateral * size, c[2] - s.lateral * size])
    dmax = np.array([hi[0] + s.downstream * size, c[1] + s.lateral * size, c[2] + s.lateral * size])
    if s.symmetry:
        dmin[1] = 0.0
    h = size / s.base_cells * 2 ** level_shift(geom, s)
    n = np.maximum(np.round((dmax - dmin) / h).astype(int), 1)
    # keep cells cubic: stretch the far faces to a whole number of cells
    dmax = dmin + n * h
    return dmin, dmax, n, h, size


def level_shift(geom: Geometry, s: CaseSettings) -> int:
    lo, hi = geom.bbox
    size = float((hi - lo).max())
    vol = (s.upstream + s.downstream + (hi[0] - lo[0]) / size) * (2 * s.lateral) ** 2 * (0.5 if s.symmetry else 1.0)
    cells = vol * s.base_cells ** 3
    return max(0, math.ceil(math.log(cells / s.max_background_cells, 8))) if cells > s.max_background_cells else 0


def body_levels(geom: Geometry, s: CaseSettings):
    k = level_shift(geom, s)
    return s.surface_level[0] + k, s.surface_level[1] + k


def plan_layers(geom: Geometry, cond: FlightCondition, s: CaseSettings) -> dict:
    """Number of prism layers and the wall y+ they should give (flat-plate estimate).

    Layers are relative to the local surface cell (outermost layer = half a cell)
    and grow towards the wall no thinner than ``y_plus_target``.
    """
    _, _, _, h, _ = domain(geom, s)
    hs = h / 2 ** (0.5 * sum(body_levels(geom, s)))
    ref_len = s.reference_length or geom.length
    y_unit = cond.first_cell_height(ref_len, 1.0)            # wall distance of y+ = 1
    height_target = 2.0 * s.y_plus_target * y_unit           # cell height whose centre sits at the target
    n = 0
    max_layers = min(s.layers, 3) if choose_solver(cond, s.solver) == "sonicFoam" else s.layers   # time step
    if max_layers > 0 and 0.5 * hs > height_target:
        n = min(max_layers, 1 + int(math.log(0.5 * hs / height_target) / math.log(s.layer_expansion)))
    first = 0.5 * hs / s.layer_expansion ** (n - 1) if n else hs
    return {"layers": n, "first_cell_height": first, "expected_y_plus": 0.5 * first / y_unit,
            "surface_cell": hs}


def estimate_cells(geom: Geometry, s: CaseSettings) -> int:
    """Rough cell-count estimate before meshing (within a factor of about two)."""
    s = s.resolved()
    _, _, n, h, _ = domain(geom, s)
    lvl = 0.5 * sum(body_levels(geom, s))
    hs = h / 2 ** lvl
    area = geom.wetted_area * (0.5 if s.symmetry else 1.0)
    # each refinement shell holds nCellsBetweenLevels (3) layers of cells at twice the size
    shell = sum(3 * area / (hs * 2 ** k) ** 2 for k in range(0, int(lvl) + 1))
    return int(n.prod() + shell * 1.5 + 0.7 * s.layers * area / hs ** 2)


def write_case(case_dir: str, geom: Geometry, cond: FlightCondition,
               settings: CaseSettings | None = None) -> dict:
    """Write the case directory and return its metadata (also saved as case.json)."""
    s = (settings or CaseSettings()).resolved()
    if s.symmetry and abs(cond.beta) > 1e-9:
        raise ValueError("symmetry (half model) needs beta = 0")
    solver = choose_solver(cond, s.solver)
    compressible = solver != "simpleFoam"
    if cond.mach > MACH_MAX:
        raise ValueError(f"Mach {cond.mach:g} is above the supported range (Mach {MACH_MAX:g})")
    transient = solver == "sonicFoam"
    os.makedirs(case_dir, exist_ok=True)
    dmin, dmax, n, h, size = domain(geom, s)
    lo, hi = geom.bbox
    ref = geom.reference(s.reference_area, s.reference_length, s.cofr, s.reference_span)
    aref_case = ref["area"] * (0.5 if s.symmetry else 1.0)
    patch = "airframe"
    names = list(geom.patch_names)
    walls = [n for n in names if geom.patch_type(n) == "wall"]
    flows = [n for n in names if geom.patch_type(n) != "wall"]
    if not walls:
        raise ValueError("geometry has no wall patches")
    pname = lambda n: n                                       # snappyHexMesh names patches after the regions
    if {"farfield", "symmetry"} & set(names):
        raise ValueError("patch names farfield and symmetry are reserved")
    wall_list = " ".join(pname(n) for n in walls)
    zones = [z for z in geom.zones if z.get("type", "mrf") == "mrf"]
    write_interval = s.write_interval or s.iterations

    # ---- geometry -----------------------------------------------------------
    os.makedirs(os.path.join(case_dir, "constant", "triSurface"), exist_ok=True)
    geom.write_stl(os.path.join(case_dir, "constant", "triSurface", "airframe.stl"))
    from ..geometry import _write_solid
    for z in zones:
        zv = z["vertices"][z["triangles"]]
        zn = np.cross(zv[:, 1] - zv[:, 0], zv[:, 2] - zv[:, 0])
        zn /= np.maximum(np.linalg.norm(zn, axis=1), 1e-300)[:, None]
        with open(os.path.join(case_dir, "constant", "triSurface", f"zone_{z['name']}.stl"), "w") as f:
            _write_solid(f, z["name"], zn, zv)

    # ---- blockMesh ----------------------------------------------------------
    x0, y0, z0 = dmin
    x1, y1, z1 = dmax
    sym_patch = f"""
    symmetry
    {{
        type symmetryPlane;
        faces ((0 1 5 4));
    }}""" if s.symmetry else ""
    far_faces = "(0 4 7 3) (1 2 6 5) (3 7 6 2) (0 3 2 1) (4 5 6 7)" + ("" if s.symmetry else " (0 1 5 4)")
    _write(case_dir, "system/blockMeshDict", "dictionary", f"""
scale 1;
vertices
(
    ({x0:.9g} {y0:.9g} {z0:.9g}) ({x1:.9g} {y0:.9g} {z0:.9g}) ({x1:.9g} {y1:.9g} {z0:.9g}) ({x0:.9g} {y1:.9g} {z0:.9g})
    ({x0:.9g} {y0:.9g} {z1:.9g}) ({x1:.9g} {y0:.9g} {z1:.9g}) ({x1:.9g} {y1:.9g} {z1:.9g}) ({x0:.9g} {y1:.9g} {z1:.9g})
);
blocks ( hex (0 1 2 3 4 5 6 7) ({n[0]} {n[1]} {n[2]}) simpleGrading (1 1 1) );
edges ();
boundary
(
    farfield
    {{
        type patch;
        faces ({far_faces});
    }}{sym_patch}
);
""")

    # ---- snappyHexMesh ------------------------------------------------------
    lmin, lmax = body_levels(geom, s)
    pad = 0.08 * size
    wake_lvl = max(lmin - 2, 1)
    d = cond.drag_dir
    wake_min = lo - pad
    wake_max = hi + pad + np.maximum(d, 0) * 1.5 * size
    wake_min = wake_min + np.minimum(d, 0) * 1.5 * size
    if s.symmetry:
        wake_min[1] = max(wake_min[1], 0.0)
    dist = " ".join(f"({size * f:.6g} {max(lmin - k, 1)})" for k, f in ((1, 0.03), (2, 0.12), (3, 0.4)))
    loc = np.array([x0 + 0.317 * (lo[0] - x0), y0 + 0.731 * (y1 - y0), z0 + 0.683 * (z1 - z0)])
    hs = h / 2 ** lmax
    lay = plan_layers(geom, cond, s)
    layers_on = lay["layers"] > 0
    zone_geom = " ".join(f'zone_{z["name"]}.stl {{ type triSurfaceMesh; name zone_{z["name"]}; }}' for z in zones)
    zone_surf = " ".join(f'zone_{z["name"]} {{ level ({max(lmin - 1, 1)} {max(lmin - 1, 1)}); faceZone {z["name"]}; '
                         f'cellZone {z["name"]}; cellZoneInside inside; }}' for z in zones)
    flow_regions = " ".join(f'{n} {{ level ({lmin} {lmax}); patchInfo {{ type patch; }} }}' for n in flows)
    no_layers = " ".join(f'{pname(n)} {{ nSurfaceLayers 0; }}' for n in flows)
    _write(case_dir, "system/snappyHexMeshDict", "dictionary", f"""
castellatedMesh true;
snap            true;
addLayers       {'true' if layers_on else 'false'};

geometry
{{
    airframe.stl
    {{
        type triSurfaceMesh;
        name {patch};
        regions {{ {' '.join(f'{n} {{ name {n}; }}' for n in names)} }}
    }}
    {zone_geom}
    wake {{ type searchableBox; min {_v(wake_min)}; max {_v(wake_max)}; }}
}}

castellatedMeshControls
{{
    maxLocalCells 20000000;
    maxGlobalCells 40000000;
    minRefinementCells 10;
    maxLoadUnbalance 0.10;
    nCellsBetweenLevels 3;
    features ( {{ file "airframe.eMesh"; levels ((0 {lmax + (0 if transient else s.edge_refinement)}) ({0.01 * size:.6g} {lmax})); }} );
    refinementSurfaces
    {{
        {patch}
        {{
            level ({lmin} {lmax});
            patchInfo {{ type wall; }}
            regions {{ {flow_regions} }}
        }}
        {zone_surf}
    }}
    resolveFeatureAngle 30;      // curved leading edges are taken to the maximum level
    refinementRegions
    {{
        {patch} {{ mode distance; levels ({dist}); }}
        wake {{ mode inside; levels ((1e15 {wake_lvl})); }}
    }}
    locationInMesh {_v(loc)};
    allowFreeStandingZoneFaces true;
}}

snapControls
{{
    nSmoothPatch 3;
    tolerance 2.0;
    nSolveIter 50;
    nRelaxIter 5;
    nFeatureSnapIter 10;
    implicitFeatureSnap false;
    explicitFeatureSnap true;
    multiRegionFeatureSnap false;
}}

addLayersControls
{{
    relativeSizes true;
    layers {{ {no_layers} "({'|'.join(walls)})" {{ nSurfaceLayers {max(lay['layers'], 1)}; }} }}
    expansionRatio {s.layer_expansion};
    finalLayerThickness 0.5;
    minThickness 0.1;
    nGrow 0;
    featureAngle 130;
    slipFeatureAngle 30;
    nRelaxIter 5;
    nSmoothSurfaceNormals 1;
    nSmoothNormals 3;
    nSmoothThickness 10;
    maxFaceThicknessRatio 0.5;
    maxThicknessToMedialRatio 0.3;
    minMedialAxisAngle 90;
    nBufferCellsNoExtrude 0;
    nLayerIter 50;
    nRelaxedIter 20;
}}

meshQualityControls
{{
    maxNonOrtho 65;
    maxBoundarySkewness 20;
    maxInternalSkewness 4;
    maxConcave 80;
    minVol 1e-13;
    minTetQuality 1e-15;
    minArea -1;
    minTwist 0.02;
    minDeterminant 0.001;
    minFaceWeight 0.05;
    minVolRatio 0.01;
    minTriangleTwist -1;
    nSmoothScale 4;
    errorReduction 0.75;
    relaxed {{ maxNonOrtho 75; }}
}}

mergeTolerance 1e-6;
""")
    _write(case_dir, "system/surfaceFeatureExtractDict", "dictionary", f"""
airframe.stl
{{
    extractionMethod extractFromSurface;
    includedAngle {s.feature_angle};
    extractFromSurfaceCoeffs {{ includedAngle {s.feature_angle}; }}
    writeObj no;
}}
""")
    px, py, pz = _split_procs(max(s.n_procs, 1))
    _write(case_dir, "system/decomposeParDict", "dictionary", f"""
numberOfSubdomains {max(s.n_procs, 1)};
method hierarchical;
coeffs {{ n ({px} {py} {pz}); }}
""")

    # ---- controlDict --------------------------------------------------------
    # pRef makes the pressure force of an open patch set (components, flow-through faces) gauge
    rho_entry = (f"rho rhoInf; rhoInf {cond.rho:.9g};" if not compressible
                 else f"rhoInf {cond.rho:.9g}; pRef {cond.p:.9g};")
    common_force = f"""
        libs ("libforces.so");
        patches ({wall_list});
        {rho_entry}
        CofR {_v(ref['cofr'])};
        log false;
        writeControl timeStep;
        writeInterval 1;"""
    fields = "p wallShearStress yPlus" + (" T" if compressible else "")
    if transient:
        wave = cond.velocity + cond.a
        end_time = s.flow_throughs * 2.0 * size / cond.velocity
        dt_cfl = s.max_courant * hs / wave          # hs: smallest surface cell
        steps = int(end_time / dt_cfl)
        # sonicFoam runs at a fixed time step: sized on the smallest surface cell and the fastest wave
        time_ctl = f"""endTime         {end_time:.6g};
deltaT          {dt_cfl:.6g};
writeControl    adjustable;
writeInterval   {end_time:.6g};"""
    else:
        end_time, steps = float(s.iterations), s.iterations
        time_ctl = f"""endTime         {s.iterations};
deltaT          1;
writeControl    timeStep;
writeInterval   {write_interval};"""
    patch_forces = "".join(f"""    forces_{n}
    {{
        type forces;{common_force.replace(wall_list, pname(n))}
    }}
""" for n in walls) if len(walls) > 1 else ""
    _write(case_dir, "system/controlDict", "dictionary", f"""
application     {solver};
startFrom       latestTime;
startTime       0;
stopAt          endTime;
{time_ctl}
purgeWrite      1;
writeFormat     binary;
writePrecision  8;
writeCompression off;
timeFormat      general;
timePrecision   6;
runTimeModifiable true;

functions
{{
    forceCoeffs
    {{
        type forceCoeffs;{common_force}
        liftDir {_v(cond.lift_dir)};
        dragDir {_v(cond.drag_dir)};
        pitchAxis (0 1 0);
        magUInf {cond.velocity:.9g};
        lRef {ref['length']:.9g};
        Aref {aref_case:.9g};
    }}
    forces
    {{
        type forces;{common_force}
    }}
{patch_forces}
    wallShearStress
    {{
        type wallShearStress;
        libs ("libfieldFunctionObjects.so");
        patches ({wall_list});
        log false;
        writeControl writeTime;
    }}
    yPlus
    {{
        type yPlus;
        libs ("libfieldFunctionObjects.so");
        log false;
        writeControl writeTime;
    }}
    surfaces
    {{
        type surfaces;
        libs ("libsampling.so");
        writeControl writeTime;
        surfaceFormat vtk;
        formatOptions {{ vtk {{ format ascii; legacy true; }} }}
        interpolationScheme cell;
        fields ({fields});
        surfaces
        (
            {patch}
            {{
                type patch;
                patches ({wall_list});
                interpolate false;
                triangulate false;
            }}
        );
    }}
}}
""")

    # ---- numerics -----------------------------------------------------------
    if not compressible:
        div = """
    div(phi,U)      bounded Gauss linearUpwind grad(U);
    div(phi,k)      bounded Gauss upwind;
    div(phi,omega)  bounded Gauss upwind;
    div((nuEff*dev2(T(grad(U))))) Gauss linear;"""
    else:
        div = """
    div(phi,U)      bounded Gauss linearUpwind grad(U);
    div(phi,e)      bounded Gauss linearUpwind grad(e);
    div(phi,h)      bounded Gauss linearUpwind grad(h);
    div(phi,K)      bounded Gauss linearUpwind grad(K);
    div(phi,Ekp)    bounded Gauss linearUpwind grad(Ekp);
    div(phi,k)      bounded Gauss upwind;
    div(phi,omega)  bounded Gauss upwind;
    div(phid,p)     Gauss upwind;
    div((phi|interpolate(rho)),p) bounded Gauss upwind;
    div(((rho*nuEff)*dev2(T(grad(U))))) Gauss linear;"""
    if transient:
        div = """
    div(phi,U)      Gauss vanLeerV;
    div(phi,e)      Gauss vanLeer;
    div(phi,K)      Gauss vanLeer;
    div(phid,p)     Gauss vanLeer;
    div(phiv,p)     Gauss vanLeer;
    div(phi,k)      Gauss upwind;
    div(phi,omega)  Gauss upwind;
    div(((rho*nuEff)*dev2(T(grad(U))))) Gauss linear;"""
    _write(case_dir, "system/fvSchemes", "dictionary", f"""
ddtSchemes {{ default {'Euler' if transient else 'steadyState'}; }}
gradSchemes
{{
    default cellLimited Gauss linear 1;
}}
divSchemes
{{
    default none;{div}
}}
laplacianSchemes {{ default Gauss linear limited corrected 0.33; }}
interpolationSchemes {{ default linear; }}
snGradSchemes {{ default limited corrected 0.33; }}
wallDist {{ method meshWave; }}
""")
    transonic = compressible and cond.mach >= 0.7
    if not compressible:
        p_solver = "solver GAMG; smoother GaussSeidel; tolerance 1e-8; relTol 0.05;"
        simple_extra = "consistent yes;"
        relax = "equations { U 0.9; \".*\" 0.7; }"
        energy_res = ""
    else:
        p_solver = ("solver PBiCGStab; preconditioner DILU; tolerance 1e-9; relTol 0.05;" if transonic else
                    "solver GAMG; smoother GaussSeidel; tolerance 1e-9; relTol 0.05;")
        simple_extra = f"""consistent yes;
    transonic {'yes' if transonic else 'no'};
    pMinFactor 0.1;
    pMaxFactor 3.0;"""
        relax = ("fields { p 1; } equations { p 1; U 0.9; e 0.7; \".*\" 0.7; }" if transonic else
                 "fields { rho 0.05; } equations { U 0.9; e 0.7; \".*\" 0.7; }")
        energy_res = ' e 1e-5;'
    if transient:
        _write(case_dir, "system/fvSolution", "dictionary", """
solvers
{
    "rho.*" { solver diagonal; }
    "p.*" { solver PBiCGStab; preconditioner DILU; tolerance 1e-9; relTol 0.01; }
    "(U|e|k|omega).*" { solver PBiCGStab; preconditioner DILU; tolerance 1e-9; relTol 0; }
}
PIMPLE
{
    nOuterCorrectors 1;
    nCorrectors 2;
    nNonOrthogonalCorrectors 1;
    transonic yes;
}
""")
    else:
        _write(case_dir, "system/fvSolution", "dictionary", f"""
    solvers
    {{
        p {{ {p_solver} }}
        "(U|k|omega|e|h)" {{ solver PBiCGStab; preconditioner DILU; tolerance 1e-9; relTol 0.1; }}
    }}
    SIMPLE
    {{
        nNonOrthogonalCorrectors 1;
        {simple_extra}
        residualControl {{ p {s.residual_p:g}; U {s.residual_p / 10:g}; "(k|omega)" {s.residual_p:g};{energy_res} }}
    }}
    relaxationFactors
    {{
        {relax}
    }}
    """)
    
    # ---- physical properties -------------------------------------------------
    _write(case_dir, "constant/turbulenceProperties", "dictionary", """
simulationType RAS;
RAS { RASModel kOmegaSST; turbulence on; printCoeffs off; }
""")
    if not compressible:
        _write(case_dir, "constant/transportProperties", "dictionary", f"""
transportModel Newtonian;
nu {cond.nu:.9g};
""")
    else:
        _write(case_dir, "constant/thermophysicalProperties", "dictionary", """
thermoType
{
    type hePsiThermo;
    mixture pureMixture;
    transport sutherland;
    thermo hConst;
    equationOfState perfectGas;
    specie specie;
    energy sensibleInternalEnergy;
}
mixture
{
    specie { molWeight 28.9647; }
    thermodynamics { Cp 1004.7; Hf 0; }
    transport { As 1.458e-06; Ts 110.4; }
}
""")

    # ---- fields ---------------------------------------------------------------
    sym_bc = "\n    symmetry { type symmetryPlane; }" if s.symmetry else ""
    wall = '"(' + "|".join(walls) + ')"'
    areas = geom.patch_areas()

    def flow_bc(field, n):
        """Boundary condition of a flow-through patch (engine face or nozzle exit plane)."""
        m = geom.patch_meta[n]
        kind = m["type"]
        mdot = float(m.get("mass_flow", 0.0)) * (0.5 if s.symmetry else 1.0)
        t_static = float(m.get("temperature", float(m.get("total_temperature", cond.T * 1.2)) / 1.2))
        rho_n = cond.p / (287.05 * t_static)
        if field == "U":
            rate = (f"massFlowRate {mdot:.9g}; rho rho; rhoInlet {rho_n:.6g}; rhoOutlet {cond.rho:.6g};" if compressible
                    else f"volumetricFlowRate {mdot / cond.rho:.9g};")
            bc = "flowRateOutletVelocity" if kind == "engine_face" else "flowRateInletVelocity"
            return f"type {bc}; {rate} value uniform (0 0 0);"
        if kind == "engine_face":
            return "type zeroGradient;"
        if field == "p":
            return "type zeroGradient;"
        if field == "T":
            return f"type fixedValue; value uniform {t_static:.9g};"
        if field == "k":
            v = mdot / max(rho_n * areas[n] * (0.5 if s.symmetry else 1.0), 1e-12)
            return f"type fixedValue; value uniform {1.5 * (0.05 * v) ** 2 + 1e-6:.9g};"
        if field == "omega":
            v = mdot / max(rho_n * areas[n] * (0.5 if s.symmetry else 1.0), 1e-12)
            kk = 1.5 * (0.05 * v) ** 2 + 1e-6
            return f"type fixedValue; value uniform {math.sqrt(kk) / (0.09 ** 0.25 * 0.1 * math.sqrt(areas[n])):.9g};"
        return "type calculated; value uniform 0;"

    def field_file(name, cls, dims, internal, far, wall_bc):
        flow_txt = "".join(f"\n    {pname(n)} {{ {flow_bc(name, n)} }}" for n in flows)
        _write(case_dir, f"0/{name}", cls, f"""
dimensions {dims};
internalField uniform {internal};
boundaryField
{{
    farfield {{ {far} }}{flow_txt}
    {wall} {{ {wall_bc} }}{sym_bc}
}}
""")

    u = _v(cond.u_inf)
    field_file("U", "volVectorField", "[0 1 -1 0 0 0 0]", u,
               f"type freestreamVelocity; freestreamValue uniform {u}; value uniform {u};", "type noSlip;")
    pval = f"{cond.p:.9g}" if compressible else "0"
    pdim = "[1 -1 -2 0 0 0 0]" if compressible else "[0 2 -2 0 0 0 0]"
    field_file("p", "volScalarField", pdim, pval,
               f"type freestreamPressure; freestreamValue uniform {pval}; "
               f"{'supersonic true; ' if cond.mach > 1.0 else ''}value uniform {pval};",
               "type zeroGradient;")
    k, om = cond.k_inf, cond.omega_inf
    field_file("k", "volScalarField", "[0 2 -2 0 0 0 0]", f"{k:.9g}",
               f"type inletOutlet; inletValue uniform {k:.9g}; value uniform {k:.9g};",
               f"type kqRWallFunction; value uniform {k:.9g};")
    field_file("omega", "volScalarField", "[0 0 -1 0 0 0 0]", f"{om:.9g}",
               f"type inletOutlet; inletValue uniform {om:.9g}; value uniform {om:.9g};",
               f"type omegaWallFunction; value uniform {om:.9g};")
    nut = cond.nu * cond.viscosity_ratio
    field_file("nut", "volScalarField", "[0 2 -1 0 0 0 0]", f"{nut:.9g}",
               f"type calculated; value uniform {nut:.9g};",
               "type nutUSpaldingWallFunction; value uniform 0;")
    if compressible:
        field_file("T", "volScalarField", "[0 0 0 1 0 0 0]", f"{cond.T:.9g}",
                   f"type inletOutlet; inletValue uniform {cond.T:.9g}; value uniform {cond.T:.9g};",
                   "type zeroGradient;")
        field_file("alphat", "volScalarField", "[1 -1 -1 0 0 0 0]", "0",
                   "type calculated; value uniform 0;",
                   "type compressible::alphatWallFunction; Prt 0.85; value uniform 0;")

    if zones:
        body = ""
        for z in zones:
            omega = float(z.get("omega", float(z.get("rpm", 0.0)) * math.pi / 30.0))
            body += f"""{z['name']}
{{
    cellZone {z['name']};
    active yes;
    nonRotatingPatches ();
    origin {_v(z.get('origin', (0, 0, 0)))};
    axis {_v(z.get('axis', (1, 0, 0)))};
    omega {omega:.9g};
}}
"""
        _write(case_dir, "constant/MRFProperties", "dictionary", body)

    # ---- scripts ----------------------------------------------------------------
    par = s.n_procs > 1
    run_solver = (f"decomposePar -force > log.decomposePar 2>&1\n"
                  f"mpirun -np {s.n_procs} {solver} -parallel > log.{solver} 2>&1" if par
                  else f"{solver} > log.{solver} 2>&1")
    allrun = f"""#!/bin/sh
# Generated by aero_structural.  Run inside an OpenFOAM.com (v1912+) environment.
cd "${{0%/*}}" || exit 1
set -e
surfaceFeatureExtract > log.surfaceFeatureExtract 2>&1
blockMesh > log.blockMesh 2>&1
snappyHexMesh -overwrite > log.snappyHexMesh 2>&1
checkMesh -latestTime > log.checkMesh 2>&1 || true
{run_solver}
"""
    for name, text in (("Allrun", allrun),
                       ("Allclean", "#!/bin/sh\ncd \"${0%/*}\" || exit 1\nrm -rf processor* postProcessing "
                                    "constant/polyMesh constant/extendedFeatureEdgeMesh log.* [1-9]*\n")):
        pth = os.path.join(case_dir, name)
        with open(pth, "w") as f:
            f.write(text)
        os.chmod(pth, os.stat(pth).st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    open(os.path.join(case_dir, "case.foam"), "w").close()

    meta = {
        "solver": solver, "compressible": compressible, "transonic": transonic, "patch": patch, "patches": names, "wall_patches": walls, "flow_patches": flows,
        "zones": [z["name"] for z in zones],
        "symmetry": s.symmetry, "n_procs": s.n_procs, "iterations": steps,
        "transient": transient, "end_time": end_time,
        "condition": cond.to_dict(), "reference": ref, "aref_case": aref_case,
        "settings": asdict(s),
        "domain": {"min": dmin.tolist(), "max": dmax.tolist(), "cells": n.tolist(), "base_cell": h,
                   "surface_cell": [h / 2 ** lmin, hs], "body_size": size},
        "estimated_cells": estimate_cells(geom, s),
        "layers": lay,
        "reynolds": cond.reynolds(ref["length"]),
        "geometry": geom.summary(),
    }
    with open(os.path.join(case_dir, "case.json"), "w") as f:
        json.dump(meta, f, indent=1)
    return meta
