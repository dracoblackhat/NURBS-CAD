"""Differentiable section generators (airfoils spec section 2)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import propulsion_core  # noqa: F401  (enables float64)
from propulsion_core.airfoils import design, generators as G

N = 161


def _cases():
    return dict(
        naca65=G.NACA65Generator.from_flow(50.0, 28.0, 1.2, 0.08),
        cda=G.CDAGenerator.design(48.0, 12.0, 0.07),
        dca=G.DCAGenerator(55.0, 40.0, 0.05, 1.0, 0.004, 0.003),
        mca=G.MCAGenerator(62.0, 63.5, 50.0, 0.04, 1.0, 0.55, 0.50),
        turbine=G.TurbineCascadeGenerator.design(40.0, -66.0, 0.028, 0.03, 0.07),
    )


CASES = _cases()


def _simple(p):
    """True when the closed polygon does not cross itself."""
    p = np.asarray(p)
    n = len(p)
    a, b = p, np.roll(p, -1, 0)

    def ccw(u, v, w):
        return (w[..., 1] - u[..., 1]) * (v[..., 0] - u[..., 0]) > (v[..., 1] - u[..., 1]) * (w[..., 0] - u[..., 0])
    j = np.arange(n)
    for i in range(n):
        far = (np.abs(j - i) > 1) & (np.abs(j - i) < n - 1)
        hit = (ccw(a[i], a[j], b[j]) != ccw(b[i], a[j], b[j])) & (ccw(a[i], b[i], a[j]) != ccw(a[i], b[i], b[j]))
        if (hit & far).any():
            return False
    return True


def _max_turn(p):
    d = np.diff(np.r_[np.asarray(p), np.asarray(p)[:2]], axis=0)
    a = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    return np.degrees(np.abs(np.diff(a)).max())


# ------------------------------------------------------------ all families
@pytest.mark.parametrize("name", list(CASES))
def test_outline_is_closed_watertight_and_smooth(name):
    g = CASES[name]
    up, lo = g.coordinates(N)
    assert up.dtype == jnp.float64 and up.shape == lo.shape == (N, 2)
    assert np.isfinite(np.asarray(up)).all() and np.isfinite(np.asarray(lo)).all()
    assert np.array_equal(np.asarray(up[0]), np.asarray(lo[0]))          # shared nose point
    assert np.array_equal(np.asarray(up[-1]), np.asarray(lo[-1]))        # shared tail point
    assert np.allclose(np.asarray(up[0]), 0.0)
    loop = g.loop(N)
    assert loop.shape == (2 * N - 2, 2)
    assert _simple(loop)
    assert _max_turn(loop) < 30.0                                        # round edges: no corners anywhere
    assert float(G.area(up, lo)) > 0


@pytest.mark.parametrize("name", list(CASES))
def test_jit_and_exact_gradients(name):
    g = CASES[name]
    f = jax.jit(lambda q: q.coordinates(81))
    up, lo = f(g)
    ref = g.coordinates(81)
    assert np.allclose(np.asarray(up), np.asarray(ref[0]), atol=1e-12)
    jac = jax.jacfwd(lambda q: jnp.concatenate(q.coordinates(81)))(g)
    obj = lambda q: G.area(*q.coordinates(81)) + jnp.sum(q.coordinates(81)[0][:, 1] ** 2)   # noqa: E731
    grad = jax.jit(jax.grad(obj))(g)
    checked = 0
    for fld in g._fields:
        v = getattr(g, fld)
        if v is None or fld == "n_blades" and False:
            continue
        assert np.isfinite(np.asarray(getattr(jac, fld))).all(), fld
        v = np.asarray(v, float)
        h = 1e-6 * max(1.0, float(np.abs(v).max()))
        e = np.zeros_like(v)
        e.flat[0] = h
        fd = (float(obj(g._replace(**{fld: v + e}))) - float(obj(g._replace(**{fld: v - e})))) / (2 * h)
        an = float(np.asarray(getattr(grad, fld)).flat[0])
        assert an == pytest.approx(fd, rel=2e-5, abs=1e-8), fld
        checked += 1
    assert checked >= 5


# ------------------------------------------------------------------ NACA 65
def test_naca65_thickness_mean_line_and_edges():
    g = G.NACA65Generator(50.0, 25.0, 0.10, 2.0, 0.008)
    up, lo = g.coordinates(241)
    assert float(G.max_thickness(up, lo)) == pytest.approx(0.10 * 2.0, rel=2e-3)
    assert float(g.cl0) == pytest.approx(np.tan(np.radians(25.0) / 4) / 0.1103)
    tail = np.r_[np.asarray(up[-14:]), np.asarray(lo[-14:])]
    assert float(G.fit_circle(tail)[1]) == pytest.approx(0.008 * 2.0, rel=0.05)      # finite trailing-edge radius
    nose = np.r_[np.asarray(up[:8]), np.asarray(lo[1:8])]
    assert float(G.fit_circle(nose)[1]) == pytest.approx(g.properties()["r_le"], rel=0.15)
    # tail is at chord length along the stagger line
    st = np.radians(37.5)
    assert np.allclose(np.asarray(up[-1]), 2.0 * np.array([np.cos(st), np.sin(st)]), atol=1e-12)
    # a = 1.0 mean line: maximum camber Cl0 ln2 / (4 pi) at mid chord
    mid = 0.5 * (np.asarray(up) + np.asarray(lo))[120]
    height = (-np.sin(st) * mid[0] + np.cos(st) * mid[1]) / 2.0
    assert height == pytest.approx(float(g.cl0) * np.log(2) / (4 * np.pi), rel=1e-6)


def test_lieblein_rules():
    d = {k: float(v) for k, v in G.lieblein(50.0, 28.0, 1.2, 0.10).items()}
    assert d["incidence"] == pytest.approx(d["i0"] + d["n"] * d["camber"])
    assert d["deviation"] == pytest.approx(d["d0"] + d["m"] * d["camber"])
    assert d["kappa1"] - d["kappa2"] == pytest.approx(d["camber"])       # camber closes the velocity triangle
    assert 50.0 - d["kappa1"] == pytest.approx(d["incidence"]) and 28.0 - d["kappa2"] == pytest.approx(d["deviation"])
    assert 4.0 < d["deviation"] < 10.0 and -3.0 < d["incidence"] < 3.0 and d["camber"] > 22.0
    # more solidity guides the flow better; thinner blades take less incidence
    assert float(G.lieblein(50.0, 28.0, 1.8, 0.10)["deviation"]) < d["deviation"]
    assert float(G.lieblein(50.0, 28.0, 1.2, 0.05)["i0"]) < d["i0"]
    # mirrored row (stator sign) gives the mirrored blade
    s = {k: float(v) for k, v in G.lieblein(-50.0, -28.0, 1.2, 0.10).items()}
    assert s["kappa1"] == pytest.approx(-d["kappa1"]) and s["kappa2"] == pytest.approx(-d["kappa2"])
    # DCA shape factor 0.7
    assert float(G.lieblein(50.0, 28.0, 1.2, 0.10, 0.7, "dca")["i0"]) == pytest.approx(0.7 * d["i0"])
    g = G.NACA65Generator.from_flow(50.0, 28.0, 1.2, 0.10)
    assert float(g.kappa1) == pytest.approx(d["kappa1"])
    assert np.isfinite(float(jax.grad(lambda b: G.lieblein(b, 28.0, 1.2, 0.10)["camber"])(50.0)))


# ---------------------------------------------------------------------- DCA
def test_dca_surfaces_are_exact_circular_arcs():
    g = G.DCAGenerator(55.0, 40.0, 0.05, 1.0, 0.004, 0.003)
    up, lo = g.coordinates(201)
    ne = 201 // 8
    info = g.properties()
    for side, rad in ((up, info["upper_radius"]), (lo, info["lower_radius"])):
        body = side[ne - 1:-(ne - 1)]
        c, r = G.fit_circle(body)
        assert float(jnp.abs(jnp.sqrt(((body - c) ** 2).sum(1)) - r).max()) < 1e-12
        assert float(r) == pytest.approx(rad, rel=1e-8)
        assert float(G.fit_circle(side[:ne])[1]) == pytest.approx(0.004, rel=1e-8)   # leading-edge circle
        assert float(G.fit_circle(side[-ne:])[1]) == pytest.approx(0.003, rel=1e-6)  # trailing-edge circle
    assert float(G.max_thickness(up, lo)) == pytest.approx(0.05, rel=1e-3)
    assert info["stagger"] == pytest.approx(47.5)
    # chord: nose to tail extreme along the chord line
    st = np.radians(47.5)
    ax = np.asarray(g.loop(201)) @ np.array([np.cos(st), np.sin(st)])
    assert ax.max() - ax.min() == pytest.approx(1.0, abs=2e-4)


def test_dca_handles_flat_and_straight_surfaces():
    for g in (G.DCAGenerator(0.0, 0.0, 0.06),                           # symmetric, no camber
              G.DCAGenerator(5.0, 5.0, 0.008, 1.0, 0.004, 0.004),       # slab: both surfaces straight
              G.DCAGenerator(-10.0, -45.0, 0.08)):                       # negative stagger
        up, lo = g.coordinates(121)
        assert np.isfinite(np.asarray(up)).all()
        if float(g.tc) > 0.01:                                           # (the slab's collinear points defeat the crossing test)
            assert _simple(g.loop(121))
        else:
            assert abs(1.0 / g.properties()["upper_radius"]) < 1e-9      # straight surface, zero curvature
        jac = jax.jacfwd(lambda q: jnp.concatenate(q.coordinates(121)))(g)
        assert all(np.isfinite(np.asarray(v)).all() for v in jac)
    # mirrored angles give the mirrored blade with the sides swapped
    a, b = G.DCAGenerator(55.0, 40.0, 0.05), G.DCAGenerator(-55.0, -40.0, 0.05)
    ua, la = a.coordinates(121)
    ub, lb = b.coordinates(121)
    assert np.allclose(np.asarray(ua) * [1, -1], np.asarray(lb), atol=1e-12)
    assert np.allclose(np.asarray(la) * [1, -1], np.asarray(ub), atol=1e-12)


# ---------------------------------------------------------------------- MCA
def test_mca_two_exact_arcs_per_surface():
    g = G.MCAGenerator(62.0, 63.5, 50.0, 0.04, 1.0, 0.55, 0.55, 0.003, 0.003)
    n = 201
    ne = n // 8
    nf = (n - 2 * ne + 3) // 2
    up, lo = g.coordinates(n)
    for side in (up, lo):
        front = side[ne - 1:ne - 1 + nf]
        rear = side[ne - 1 + nf - 1:-(ne - 1)]
        for seg in (front, rear):
            c, r = G.fit_circle(seg)
            assert float(jnp.abs(jnp.sqrt(((seg - c) ** 2).sum(1)) - r).max()) < 1e-10
        assert float(G.fit_circle(side[:ne])[1]) == pytest.approx(0.003, rel=1e-6)
    assert float(G.max_thickness(up, lo)) == pytest.approx(0.04, rel=2e-3)
    info = g.properties()
    assert info["front_camber"] == pytest.approx(-1.5)                  # pre-compression entrance arc
    cu = info["upper_curvatures"]
    assert abs(cu[0]) < 0.25 * abs(cu[1])                               # nearly straight entrance region
    assert _max_turn(g.loop(n)) < 8.0                                   # arcs meet tangentially
    # a single-arc centre line reproduces the DCA closely
    d = G.DCAGenerator(55.0, 40.0, 0.05, 1.0, 0.004, 0.004)
    m = G.MCAGenerator(55.0, 47.5, 40.0, 0.05, 1.0, 0.5, 0.5, 0.004, 0.004)
    dense = np.asarray(d.loop(1601))
    pts = np.asarray(m.loop(121))
    assert np.linalg.norm(pts[:, None, :] - dense[None, :, :], axis=2).min(1).max() < 1e-3


def test_mca_from_nasa_table_stations():
    from propulsion_core.airfoils import catalogue
    secs = catalogue.table_sections("nasa_rotor_37", "rotor", with_coordinates=False)["sections"]
    raw = catalogue.table_stations("nasa_rotor_37", "rotor")
    assert len(secs) >= 9
    for i, s in enumerate(secs):
        s = dict(s, kappa_tc=float(raw["kappa_tc"][i]))
        g = G.MCAGenerator.from_table_station(s)
        up, lo = g.coordinates(121)
        assert np.isfinite(np.asarray(up)).all() and _simple(g.loop(121))
        p = g.properties()
        assert p["tc"] == pytest.approx(s["tc"], rel=0.03)
        assert p["camber"] == pytest.approx(s["camber"], abs=1e-9)
        assert p["r_le"] == pytest.approx(s["le_radius_over_chord"] * s["chord"], rel=1e-9)
        assert p["stagger"] == pytest.approx(s["stagger"], abs=2.5)     # setting angle follows from the three angles


# ---------------------------------------------------------------------- CDA
def test_cda_bernstein_sides():
    g = G.CDAGenerator.design(48.0, 12.0, 0.07, x_tmax=0.36)
    up, lo = g.coordinates(241)
    assert float(G.max_thickness(up, lo)) == pytest.approx(0.07, rel=5e-3)
    i = int(np.argmax(np.linalg.norm(np.asarray(up - lo), axis=1)))
    assert 0.28 < G._cos_space(241)[i] < 0.44                           # maximum thickness forward of mid chord
    nose = np.r_[np.asarray(up[:7]), np.asarray(lo[1:7])]
    assert float(G.fit_circle(nose)[1]) == pytest.approx(float(g.r_le), rel=0.25)
    tail = np.r_[np.asarray(up[-7:]), np.asarray(lo[-7:-1])]
    assert float(G.fit_circle(tail)[1]) == pytest.approx(float(g.r_te), rel=0.25)
    # edge angles are the blade angles
    mid = 0.5 * (np.asarray(up) + np.asarray(lo))
    d0, d1 = mid[3] - mid[0], mid[-1] - mid[-4]
    assert np.degrees(np.arctan2(d0[1], d0[0])) == pytest.approx(48.0, abs=1.0)
    assert np.degrees(np.arctan2(d1[1], d1[0])) == pytest.approx(12.0, abs=1.0)
    # suction and pressure sides are independent
    g2 = g._replace(suction=g.suction.at[1].add(0.01))
    u2, l2 = g2.coordinates(241)
    assert np.allclose(np.asarray(l2), np.asarray(lo)) and np.abs(np.asarray(u2 - up)).max() > 1e-3
    # controlled diffusion: suction-side curvature is front loaded and falls steadily over the rear
    d = np.diff(np.asarray(up), axis=0)
    ang = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    s = np.cumsum(np.linalg.norm(d, axis=1))
    s /= s[-1]
    front = ang[np.searchsorted(s, 0.05)] - ang[np.searchsorted(s, 0.45)]
    rear = ang[np.searchsorted(s, 0.45)] - ang[np.searchsorted(s, 0.95)]
    assert front > 1.2 * rear > 0
    # more thickness on the suction side
    g3 = G.CDAGenerator.design(48.0, 12.0, 0.07, suction_share=0.65)
    assert float(G.max_thickness(*g3.coordinates(241))) == pytest.approx(0.07, rel=0.02)
    assert float(g3.suction[0]) > float(g3.pressure[0])


# ------------------------------------------------------------------ turbine
@pytest.mark.parametrize("r_le", [0.04, 0.065, 0.09])
@pytest.mark.parametrize("zeta", [0.0, 8.0, 15.0])
def test_turbine_throat_and_uncovered_turning(r_le, zeta):
    g = G.TurbineCascadeGenerator.design(40.0, -66.0, 0.028, 0.03, r_le, unguided_turning=zeta)
    n = 241
    up, lo = g.coordinates(n)
    assert _simple(g.loop(n))
    p = g.properties()
    assert p["r_le_over_chord"] == pytest.approx(r_le)
    assert p["wedge_out"] == pytest.approx(3.0, abs=1e-9)
    assert p["axial_extent"] == pytest.approx(0.03, rel=1e-3)
    # gap from the suction side to the next blade's trailing-edge circle is the throat
    b = g._build()
    nose = np.asarray(b["e1"] - b["r1"] * G._dir(b["k1"]))
    gap = np.linalg.norm(np.asarray(up) + nose - np.asarray(b["nb"]), axis=1) - float(b["r2"])
    assert gap.min() == pytest.approx(float(g.throat), rel=1e-9)
    # the next blade's pressure side does not narrow the passage further
    press = np.asarray(lo) + [0.0, float(g.pitch)]
    dd = np.linalg.norm(np.asarray(up)[:, None, :] - press[None, :, :], axis=2).min()
    assert dd >= float(g.throat) * 0.98
    # uncovered arc: exact circle turning through zeta
    ne, na = max(n // 8, 5), max(n // 6, 5)
    arc = np.asarray(up)[-(ne - 1) - na:-(ne - 1)]
    if zeta > 0:
        c, r = G.fit_circle(arc)
        c = np.asarray(c)
        assert np.abs(np.linalg.norm(arc - c, axis=1) - float(r)).max() < 1e-9 * float(r)
        v0, v1 = arc[0] - c, arc[-1] - c
        sub = np.degrees(np.arccos(v0 @ v1 / np.linalg.norm(v0) / np.linalg.norm(v1)))
        assert sub == pytest.approx(zeta, abs=1e-6)
    else:
        d = np.diff(arc, axis=0)
        assert np.ptp(np.arctan2(d[:, 1], d[:, 0])) < 1e-9               # straight suction back
    # leading edge is a true circle
    assert float(G.fit_circle(up[:ne])[1]) == pytest.approx(float(g.r_le), rel=1e-8)


def test_turbine_throat_matching_and_mirror():
    g = G.TurbineCascadeGenerator.design(40.0, -66.0, 0.028, 0.03, 0.07)
    # straight suction back: the gauging rule
    o = G.TurbineCascadeGenerator.throat_for_wedge(0.028, -66.0, 0.0004, 0.0, 0.0)
    assert float(o) == pytest.approx(0.028 * np.cos(np.radians(66.0)) - 0.0008)
    # choked-flow throat: mass flow recovered from the area
    mdot, pt, tt, span = 30.0, 2.0e6, 1600.0, 0.04
    o = float(G.TurbineCascadeGenerator.throat_for_choked_flow(mdot, pt, tt, span, 60.0))
    gam = np.sqrt(1.3 / 287.0) * (2 / 2.3) ** (2.3 / 0.6)
    assert o * span * 60.0 * pt * gam / np.sqrt(tt) == pytest.approx(mdot)
    g2 = g.with_throat_area(o * span * 60.0, span)
    assert float(g2.throat_area(span)) == pytest.approx(o * span * 60.0)
    assert g2.properties()["throat"] == pytest.approx(o)
    # opening the throat closes the exit wedge; differentiable
    dw = jax.grad(lambda t: g._replace(throat=t).info()["wedge_out"])(float(g.throat))
    assert float(dw) < 0
    # mirrored angles give the mirrored blade with the sides swapped
    m = G.TurbineCascadeGenerator.design(-40.0, 66.0, 0.028, 0.03, 0.07)
    ua, la = g.coordinates(121)
    ub, lb = m.coordinates(121)
    assert np.allclose(np.asarray(ua) * [1, -1], np.asarray(lb), atol=1e-12)
    assert np.allclose(np.asarray(la) * [1, -1], np.asarray(ub), atol=1e-12)
    assert len(g._fields) == 12                                          # Pritchard's eleven + handle tension


# ---------------------------------------------------------------- interface
def test_generate_from_section_and_optimise():
    assert set(G.GENERATORS) == {"naca65", "cda", "dca", "mca", "turbine"}
    g = G.generate("dca", kappa1=50.0, kappa2=35.0, tc=0.06)
    assert g.properties()["tc"] == pytest.approx(0.06, rel=1e-3)
    with pytest.raises(KeyError):
        G.generate("dca", camberr=3.0)
    with pytest.raises(KeyError):
        G.generate("wing")
    assert set(g.to_dict()) == set(g._fields)
    for fam, mach, turb in (("naca65", 0.5, False), ("cda", 0.8, False), ("dca", 1.0, False),
                            ("mca", 1.35, False), ("turbine", 0.9, True)):
        a, b = (55.0, 38.0) if not turb else (35.0, -62.0)
        sec = design.section_for(a, b, mach, 1.3, 0.5, turb, True, family=fam)
        gen = G.from_section(sec, chord=0.05)
        assert gen.family == fam
        up, lo = gen.coordinates(121)
        assert np.isfinite(np.asarray(up)).all() and _simple(gen.loop(121))
        if not turb:
            assert gen.properties()["tc"] == pytest.approx(sec["tc"], rel=0.05)
    # gradient-based use: find the camber that gives a wanted section area moment
    target = float(G.area(*G.DCAGenerator(55.0, 40.0, 0.062).coordinates(81)))
    loss = jax.jit(jax.value_and_grad(lambda tc: (G.area(*G.DCAGenerator(55.0, 40.0, tc).coordinates(81)) - target) ** 2))
    tc = 0.04
    for _ in range(40):
        v, dv = loss(tc)
        tc = tc - 0.5 * float(v) / max(float(dv) ** 2, 1e-30) * float(dv)   # Gauss-Newton step on a scalar
    assert tc == pytest.approx(0.062, rel=1e-5)


def test_generate_endpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("PROPULSION_CACHE", str(tmp_path))
    from fastapi.testclient import TestClient
    from propulsion_core import api
    c = TestClient(api.create_app())
    gens = c.get("/api/propulsion/airfoils/generators").json()["generators"]
    assert [g["id"] for g in gens] == ["naca65", "cda", "dca", "mca", "turbine"]
    assert "unguided_turning" in gens[-1]["fields"] and len(gens[-1]["fields"]) == 12
    for fam in ("naca65", "cda", "dca", "mca", "turbine"):
        r = c.post("/api/propulsion/airfoils/generate", json=dict(family=fam, n=81))
        assert r.status_code == 200, r.text
        d = r.json()
        assert len(d["upper"]) == len(d["lower"]) == 81 and d["upper"][0] == d["lower"][0] and d["upper"][-1] == d["lower"][-1]
        assert d["properties"]["r_te"] > 0 and d["properties"]["max_thickness"] > 0
    d = c.post("/api/propulsion/airfoils/generate",
               json=dict(family="naca65", flow=dict(beta1=50, beta2=28, solidity=1.2, tc=0.08), params=dict(chord=0.04))).json()
    assert d["parameters"]["chord"] == 0.04 and 49.0 < d["parameters"]["kappa1"] < 51.5
    assert d["properties"]["tc"] == pytest.approx(0.08, rel=5e-3)
    assert c.post("/api/propulsion/airfoils/generate", json=dict(family="dca", params=dict(bogus=1.0))).status_code == 422
    assert c.post("/api/propulsion/airfoils/generate", json=dict(family="turbine", flow=dict(beta1=1, beta2=2))).status_code == 422
