"""Radar visibility at distance: range equation, detection range and
stealth-goal penalties, all in ``jax.numpy`` (differentiable w.r.t. the RCS
and every radar parameter).

Monostatic (R = target range, G = G_t = G_r)::

    P_r = P_t G^2 lambda^2 sigma / ((4 pi)^3 R^4 L)

Bistatic (R_t transmitter-target, R_r target-receiver, sigma = bistatic RCS)::

    P_r = P_t G_t G_r lambda^2 sigma / ((4 pi)^3 R_t^2 R_r^2 L)

Noise N = k T_0 B F, SNR = P_r G_int / N, detection when SNR >= SNR_min::

    R_max = [P_t G_t G_r lambda^2 sigma G_int / ((4 pi)^3 k T_0 B F L SNR_min)]^(1/4)

(for the bistatic case R_max is the equivalent range sqrt(R_t R_r); with a
fixed R_t the receiver range limit is R_max^2 / R_t).

Ranges are accepted and reported in kilometres (``"km"``), nautical miles
(``"NM"``, 1 NM = 1852 m) and metres (``"m"``).

Scope: free-space single-look/integrated SNR. Not modelled: multipath and
the radar horizon, atmospheric attenuation, clutter, jamming, target
fluctuation statistics (fold a Swerling loss into ``losses_db`` or
``snr_min_db``). The built-in presets are generic textbook-order values, not
data for any fielded system; load real parameters with
:meth:`RadarProfile.from_dict` / :func:`load_radar`.

Typical use::

    radar = get_radar("surveillance")
    rep = evaluate_visibility(rcs_result, radar, [50, 100, 150, 300], unit="km")
    print(rep.table())

    goal = StealthGoal(radar, 150.0, "km")           # undetected at R >= 150 km
    loss = goal.penalty(sigma, freqs)                # differentiable, dB^2
    optimize_shape(model, sectors, visibility_goals=[goal])
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, fields, replace
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from . import curved_cem as cc  # noqa: F401  (enables x64)

import jax
import jax.numpy as jnp

C0 = 299792458.0
K_BOLTZMANN = 1.380649e-23
NAUTICAL_MILE = 1852.0
_FOUR_PI_3 = (4.0 * math.pi) ** 3

__all__ = [
    "NAUTICAL_MILE",
    "to_meters",
    "from_meters",
    "RadarProfile",
    "RADAR_PRESETS",
    "get_radar",
    "load_radar",
    "list_radars",
    "noise_power",
    "received_power",
    "received_power_dbm",
    "snr",
    "snr_db",
    "detection_margin_db",
    "max_detection_range",
    "sigma_threshold",
    "sigma_threshold_dbsm",
    "classify",
    "VisibilityReport",
    "evaluate_visibility",
    "StealthGoal",
    "visibility_loss",
    "visibility_summary_table",
]

_UNITS = {"m": 1.0, "meter": 1.0, "meters": 1.0, "metre": 1.0, "metres": 1.0,
          "km": 1e3, "kilometer": 1e3, "kilometers": 1e3, "kilometre": 1e3, "kilometres": 1e3,
          "nm": NAUTICAL_MILE, "nmi": NAUTICAL_MILE, "nautical_mile": NAUTICAL_MILE,
          "nautical_miles": NAUTICAL_MILE}


def _unit(unit: str) -> float:
    try:
        return _UNITS[str(unit).strip().lower().replace(" ", "_")]
    except KeyError:
        raise ValueError(f"unknown range unit {unit!r}; use 'km', 'NM' or 'm'") from None


def to_meters(r, unit: str = "km"):
    """Range in ``unit`` ("km", "NM", "m") -> metres."""
    return jnp.asarray(r, dtype=float) * _unit(unit)


def from_meters(r_m, unit: str = "km"):
    """Range in metres -> ``unit`` ("km", "NM", "m")."""
    return jnp.asarray(r_m, dtype=float) / _unit(unit)


def _db(x, floor=1e-300):
    return 10.0 * jnp.log10(jnp.maximum(x, floor))


def _lin(db):
    return 10.0 ** (jnp.asarray(db, dtype=float) / 10.0)


# --------------------------------------------------------------------------
# Radar / emitter profile
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class RadarProfile:
    """Radar (or illuminator + receiver) parameters.

    Any field may be a JAX tracer, so SNR / R_max are differentiable with
    respect to the profile as well as the RCS.

    ``gain_db`` is the transmit antenna gain; ``rx_gain_db`` defaults to the
    same antenna (monostatic). ``integration_gain_db`` is the processing
    gain of pulse integration / compression applied to the single-pulse SNR.
    ``marginal_db``: half-width of the MARGINAL band around SNR_min.
    """

    name: str = "custom"
    peak_power_w: float = 1.0e5  # P_t
    gain_db: float = 35.0  # G (transmit)
    freq_hz: float = 10.0e9  # f; wavelength = c / f
    losses_db: float = 6.0  # L (system + propagation)
    noise_figure_db: float = 4.0  # F
    bandwidth_hz: float = 1.0e6  # B
    snr_min_db: float = 13.0  # minimum detectable SNR
    rx_gain_db: Optional[float] = None  # G_r (default: gain_db)
    integration_gain_db: float = 0.0
    noise_temp_k: float = 290.0  # T_0
    marginal_db: float = 3.0
    description: str = ""

    @property
    def wavelength(self):
        return C0 / self.freq_hz

    @property
    def gain_product(self):
        gr = self.gain_db if self.rx_gain_db is None else self.rx_gain_db
        return _lin(self.gain_db) * _lin(gr)

    @property
    def noise_power_w(self):
        return K_BOLTZMANN * self.noise_temp_k * self.bandwidth_hz * _lin(self.noise_figure_db)

    @property
    def noise_power_dbm(self):
        return _db(self.noise_power_w) + 30.0

    def with_(self, **kw) -> "RadarProfile":
        return replace(self, **kw)

    _ALIASES = {
        "pt": "peak_power_w", "pt_w": "peak_power_w", "power_w": "peak_power_w", "p_t": "peak_power_w",
        "g": "gain_db", "gain": "gain_db", "gain_dbi": "gain_db", "g_db": "gain_db", "gt_db": "gain_db",
        "tx_gain_db": "gain_db", "gr_db": "rx_gain_db", "rx_gain": "rx_gain_db",
        "f": "freq_hz", "frequency_hz": "freq_hz", "f_hz": "freq_hz",
        "l": "losses_db", "loss_db": "losses_db", "l_db": "losses_db", "system_losses_db": "losses_db",
        "nf": "noise_figure_db", "nf_db": "noise_figure_db", "f_db": "noise_figure_db",
        "b": "bandwidth_hz", "b_hz": "bandwidth_hz", "bw_hz": "bandwidth_hz",
        "snr_min": "snr_min_db", "snrmin_db": "snr_min_db", "snr_threshold_db": "snr_min_db",
        "t0": "noise_temp_k", "temperature_k": "noise_temp_k",
        "gint_db": "integration_gain_db", "processing_gain_db": "integration_gain_db",
    }
    _SCALED = {
        "pt_kw": ("peak_power_w", 1e3), "peak_power_kw": ("peak_power_w", 1e3), "power_kw": ("peak_power_w", 1e3),
        "pt_mw": ("peak_power_w", 1e6), "peak_power_mw": ("peak_power_w", 1e6),
        "f_ghz": ("freq_hz", 1e9), "freq_ghz": ("freq_hz", 1e9), "frequency_ghz": ("freq_hz", 1e9),
        "f_mhz": ("freq_hz", 1e6), "freq_mhz": ("freq_hz", 1e6), "frequency_mhz": ("freq_hz", 1e6),
        "bandwidth_mhz": ("bandwidth_hz", 1e6), "b_mhz": ("bandwidth_hz", 1e6), "bw_mhz": ("bandwidth_hz", 1e6),
        "bandwidth_khz": ("bandwidth_hz", 1e3), "b_khz": ("bandwidth_hz", 1e3),
    }

    @classmethod
    def from_dict(cls, d: dict, base: Optional["RadarProfile"] = None) -> "RadarProfile":
        """Build from a dict; keys are the field names or common aliases
        (``pt_kw``, ``f_ghz``, ``wavelength_m``, ``nf_db``, ``bandwidth_mhz``,
        ``pt_dbm`` ...). ``preset`` / ``base`` starts from a built-in preset."""
        d = dict(d)
        pre = d.pop("preset", d.pop("base", None))
        if pre is not None:
            base = get_radar(pre)
        names = {f.name for f in fields(cls)}
        kw = {}
        for key, v in d.items():
            k = str(key).strip().lower().replace("-", "_").replace(" ", "_")
            if k in ("wavelength_m", "wavelength", "lambda_m", "lambda"):
                kw["freq_hz"] = C0 / float(v)
            elif k in ("pt_dbm", "peak_power_dbm"):
                kw["peak_power_w"] = 10.0 ** ((float(v) - 30.0) / 10.0)
            elif k in ("pt_dbw", "peak_power_dbw"):
                kw["peak_power_w"] = 10.0 ** (float(v) / 10.0)
            elif k in cls._SCALED:
                name, s = cls._SCALED[k]
                kw[name] = float(v) * s
            else:
                k = cls._ALIASES.get(k, k)
                if k not in names:
                    raise ValueError(f"unknown radar parameter {key!r}")
                kw[k] = v if k in ("name", "description") or v is None else float(v)
        return replace(base, **kw) if base is not None else cls(**kw)

    def describe(self) -> str:
        gr = "" if self.rx_gain_db is None else f", G_r {float(self.rx_gain_db):g} dB"
        return (f"{self.name}: P_t {float(self.peak_power_w) / 1e3:g} kW, G {float(self.gain_db):g} dB{gr}, "
                f"f {float(self.freq_hz) / 1e9:g} GHz, L {float(self.losses_db):g} dB, "
                f"NF {float(self.noise_figure_db):g} dB, B {float(self.bandwidth_hz) / 1e6:g} MHz, "
                f"G_int {float(self.integration_gain_db):g} dB, SNR_min {float(self.snr_min_db):g} dB")


RADAR_PRESETS: Dict[str, RadarProfile] = {
    "surveillance": RadarProfile(
        name="surveillance", peak_power_w=2.0e6, gain_db=36.0, freq_hz=1.3e9, losses_db=8.0,
        noise_figure_db=3.0, bandwidth_hz=1.0e6, snr_min_db=13.0, integration_gain_db=10.0,
        description="generic ground-based long-range L-band air surveillance radar"),
    "airborne": RadarProfile(
        name="airborne", peak_power_w=1.0e4, gain_db=35.0, freq_hz=10.0e9, losses_db=6.0,
        noise_figure_db=4.0, bandwidth_hz=1.0e6, snr_min_db=13.0, integration_gain_db=30.0,
        description="generic airborne X-band pulse-Doppler intercept radar"),
    "naval": RadarProfile(
        name="naval", peak_power_w=2.0e5, gain_db=38.0, freq_hz=3.0e9, losses_db=7.0,
        noise_figure_db=3.5, bandwidth_hz=1.0e6, snr_min_db=13.0, integration_gain_db=15.0,
        description="generic shipborne S-band 3-D air search radar"),
}
_RADAR_ALIASES = {"long_range": "surveillance", "ground": "surveillance", "air_surveillance": "surveillance",
                  "l_band": "surveillance", "fighter": "airborne", "air": "airborne", "x_band": "airborne",
                  "ship": "naval", "shipborne": "naval", "s_band": "naval"}


def get_radar(spec: Union[str, dict, RadarProfile], **overrides) -> RadarProfile:
    """Preset name (optionally ``"name:key=value,..."``), dict or profile ->
    :class:`RadarProfile`; keyword overrides use :meth:`from_dict` keys."""
    if isinstance(spec, RadarProfile):
        base = spec
    elif isinstance(spec, dict):
        base = RadarProfile.from_dict(spec)
    else:
        name, _, rest = str(spec).partition(":")
        key = name.strip().lower().replace("-", "_").replace(" ", "_")
        key = _RADAR_ALIASES.get(key, key)
        if key not in RADAR_PRESETS:
            raise ValueError(f"unknown radar preset {name!r}; have {sorted(RADAR_PRESETS)}")
        base = RADAR_PRESETS[key]
        if rest.strip():
            kv = dict(item.split("=", 1) for item in rest.split(",") if item.strip())
            base = RadarProfile.from_dict({k.strip(): v.strip() for k, v in kv.items()}, base=base)
    return RadarProfile.from_dict(overrides, base=base) if overrides else base


def load_radar(path_or_spec) -> RadarProfile:
    """Radar profile from a YAML / JSON file (a mapping of
    :meth:`RadarProfile.from_dict` keys, optionally under ``radar:``), or a
    preset spec string."""
    s = str(path_or_spec)
    if s.lower().endswith((".json", ".yaml", ".yml")):
        with open(s) as fh:
            if s.lower().endswith(".json"):
                d = json.load(fh)
            else:
                import yaml

                d = yaml.safe_load(fh)
        d = d.get("radar", d)
        d.setdefault("name", s.rsplit("/", 1)[-1].rsplit(".", 1)[0])
        return RadarProfile.from_dict(d)
    return get_radar(path_or_spec)


def list_radars() -> str:
    return "\n".join(f"  {p.describe()}\n      {p.description}" for p in RADAR_PRESETS.values())


# --------------------------------------------------------------------------
# Range equation (pure jax.numpy, broadcasting)
# --------------------------------------------------------------------------


def _wavelength(radar: RadarProfile, freqs=None, wavelength=None):
    if wavelength is not None:
        return jnp.asarray(wavelength, dtype=float)
    if freqs is not None:
        return C0 / jnp.asarray(freqs, dtype=float)
    return radar.wavelength


def _range_factor(r_m, rx_range_m=None):
    """R^4 (monostatic) or R_t^2 R_r^2 (bistatic)."""
    r = jnp.asarray(r_m, dtype=float)
    if rx_range_m is None:
        return r**4
    return r**2 * jnp.asarray(rx_range_m, dtype=float) ** 2


def noise_power(radar: RadarProfile):
    """Receiver noise power k T_0 B F [W]."""
    return radar.noise_power_w


def received_power(sigma, r_m, radar: RadarProfile, freqs=None, wavelength=None, rx_range_m=None):
    """Received echo power [W]. ``sigma`` [m^2], ``r_m`` [m] and the
    wavelength (``wavelength`` [m], else c / ``freqs``, else the radar's own
    frequency) broadcast against each other. ``rx_range_m`` switches to the
    bistatic equation with ``r_m`` the transmitter-target range."""
    lam = _wavelength(radar, freqs, wavelength)
    return (radar.peak_power_w * radar.gain_product * lam**2 * jnp.asarray(sigma)
            / (_FOUR_PI_3 * _range_factor(r_m, rx_range_m) * _lin(radar.losses_db)))


def received_power_dbm(sigma, r_m, radar, **kw):
    return _db(received_power(sigma, r_m, radar, **kw)) + 30.0


def snr(sigma, r_m, radar: RadarProfile, **kw):
    """Signal-to-noise ratio (linear) after integration gain."""
    return received_power(sigma, r_m, radar, **kw) * _lin(radar.integration_gain_db) / radar.noise_power_w


def snr_db(sigma, r_m, radar, **kw):
    return _db(snr(sigma, r_m, radar, **kw))


def detection_margin_db(sigma, r_m, radar, **kw):
    """SNR - SNR_min [dB]; >= 0 means detected."""
    return snr_db(sigma, r_m, radar, **kw) - radar.snr_min_db


def _range_constant(radar: RadarProfile, lam):
    """K with SNR = K sigma / (R_t^2 R_r^2)."""
    return (radar.peak_power_w * radar.gain_product * lam**2 * _lin(radar.integration_gain_db)
            / (_FOUR_PI_3 * radar.noise_power_w * _lin(radar.losses_db)))


def max_detection_range(sigma, radar: RadarProfile, freqs=None, wavelength=None, tx_range_m=None,
                        margin_db: float = 0.0):
    """Maximum detection range [m]: the range at which SNR = SNR_min +
    ``margin_db``. Monostatic by default. With ``tx_range_m`` (bistatic,
    transmitter-target range fixed) the receiver-target range limit is
    returned; for the bistatic equivalent range sqrt(R_t R_r) use the
    monostatic form with the bistatic RCS."""
    lam = _wavelength(radar, freqs, wavelength)
    q = _range_constant(radar, lam) * jnp.maximum(jnp.asarray(sigma), 1e-300) / _lin(radar.snr_min_db + margin_db)
    if tx_range_m is None:
        return q**0.25
    return jnp.sqrt(q) / jnp.asarray(tx_range_m, dtype=float)


def sigma_threshold(r_m, radar: RadarProfile, freqs=None, wavelength=None, rx_range_m=None,
                    margin_db: float = 0.0):
    """RCS [m^2] at which SNR = SNR_min - ``margin_db`` at range ``r_m``:
    the largest RCS that stays undetected there (with ``margin_db`` of
    safety)."""
    lam = _wavelength(radar, freqs, wavelength)
    return _lin(radar.snr_min_db - margin_db) * _range_factor(r_m, rx_range_m) / _range_constant(radar, lam)


def sigma_threshold_dbsm(r_m, radar, **kw):
    return _db(sigma_threshold(r_m, radar, **kw))


DETECTED, MARGINAL, UNDETECTED = "DETECTED", "MARGINAL", "UNDETECTED"


def classify(margin_db, marginal_db: float = 3.0) -> np.ndarray:
    """Detection margin [dB] -> "DETECTED" (margin >= +band), "MARGINAL"
    (|margin| < band) or "UNDETECTED" (margin <= -band)."""
    m = np.asarray(margin_db, float)
    out = np.full(m.shape, MARGINAL, dtype=object)
    out[m >= marginal_db] = DETECTED
    out[m <= -marginal_db] = UNDETECTED
    return out


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------

_POL = {"H": 0, "V": 1}
_STATS = ("peak", "mean", "median")


def _as_fap(sigma, freqs, pols):
    """-> sigma (F, A, P) numpy, freqs or None, az, el (A,) or None, pol labels."""
    az = el = None
    if hasattr(sigma, "sigma") and hasattr(sigma, "freqs"):  # curved_cem.RCSResult
        r = sigma
        pols = tuple(pols or ("HH", "VV"))
        s = np.stack([np.asarray(r.pol(p)) for p in pols], axis=-1)
        freqs = np.asarray(r.freqs, float)
        az, el = np.asarray(r.az, float).ravel(), np.asarray(r.el, float).ravel()
        return s.reshape(len(freqs), -1, len(pols)), freqs, az, el, list(pols)
    s = np.asarray(sigma, float)
    f = None if freqs is None else np.atleast_1d(np.asarray(freqs, float))
    if s.ndim == 0:
        s = s.reshape(1, 1, 1)
    elif s.ndim == 1:
        s = s.reshape(-1, 1, 1) if (f is not None and f.size == s.size and f.size > 1) else s.reshape(1, -1, 1)
    elif s.ndim == 2:
        s = s[..., None]
    elif s.ndim > 3:
        s = s.reshape(s.shape[0], -1, s.shape[-1])
    if f is not None:
        if f.size == 1 and s.shape[0] != 1:
            f = np.broadcast_to(f, (s.shape[0],))
        if f.size != s.shape[0]:
            raise ValueError(f"sigma has {s.shape[0]} frequencies, freqs has {f.size}")
    labels = list(pols) if pols and len(pols) == s.shape[-1] else [f"p{i}" for i in range(s.shape[-1])]
    return s, f, az, el, labels


def _stat(s, stat, axis):
    if stat == "peak":
        return s.max(axis=axis)
    if stat == "mean":
        return s.mean(axis=axis)
    if stat == "median":
        return np.median(s, axis=axis)
    raise ValueError(f"stat must be one of {_STATS}")


@dataclass
class VisibilityReport:
    """Result of :func:`evaluate_visibility`.

    Array layout: frequency x aspect x polarisation (x range). ``freqs`` are
    the frequencies used for the wavelength (the RCS frequencies, or the
    radar's own when the RCS carries none).
    """

    radar: RadarProfile
    freqs: np.ndarray  # (F,) Hz
    ranges_m: np.ndarray  # (R,)
    sigma: np.ndarray  # (F, A, P) m^2
    pr_dbm: np.ndarray  # (F, A, P, R)
    snr_db: np.ndarray  # (F, A, P, R)
    margin_db: np.ndarray  # (F, A, P, R)  SNR - SNR_min
    status: np.ndarray  # (F, A, P, R) "DETECTED" / "MARGINAL" / "UNDETECTED"
    rmax_m: np.ndarray  # (F, A, P)
    az: Optional[np.ndarray] = None  # (A,) deg
    el: Optional[np.ndarray] = None
    pols: List[str] = field(default_factory=list)
    unit: str = "km"
    rx_ranges_m: Optional[np.ndarray] = None  # bistatic: receiver-target ranges (R,)
    tx_ranges_m: Optional[np.ndarray] = None  # transmitter-target ranges (R,); monostatic: = ranges_m
    tx_range_m: Optional[float] = None  # bistatic with fixed transmitter range (ranges_m = receiver ranges)

    @property
    def bistatic(self) -> bool:
        return self.rx_ranges_m is not None

    @property
    def ranges_km(self):
        return self.ranges_m / 1e3

    @property
    def ranges_nm(self):
        return self.ranges_m / NAUTICAL_MILE

    @property
    def noise_dbm(self) -> float:
        return float(self.radar.noise_power_dbm)

    def rmax(self, unit: str = "km") -> np.ndarray:
        """R_max (F, A, P) in ``unit``."""
        return self.rmax_m / _unit(unit)

    def _mask(self, az_range=None, el_range=None):
        m = np.ones(self.sigma.shape[1], bool)
        for rng, a, what in ((az_range, self.az, "az"), (el_range, self.el, "el")):
            if rng is not None:
                if a is None:
                    raise ValueError(f"report has no {what} angles; pass az= / el= to evaluate_visibility")
                m &= (a >= min(rng) - 1e-9) & (a <= max(rng) + 1e-9)
        if not m.any():
            raise ValueError("no aspect inside the requested sector")
        return m

    def _line(self, sig, lam, fi):
        """Range rows for one representative sigma at frequency index fi."""
        r = self.radar
        kw = dict(wavelength=lam, rx_range_m=self.rx_ranges_m)
        tx = self.ranges_m if self.tx_ranges_m is None else self.tx_ranges_m
        pr = np.asarray(received_power_dbm(sig, tx, r, **kw))
        sn = np.asarray(snr_db(sig, tx, r, **kw))
        return pr, sn, sn - float(r.snr_min_db)

    def summary(self, stat: str = "peak", az_range=None, el_range=None) -> List[dict]:
        """One row per frequency x requested range for a representative RCS
        over the aspects / polarisations (``stat``: "peak" = worst aspect,
        "mean" = mean sigma, "median"), optionally restricted to an
        azimuth / elevation window. Each row also carries the fraction of
        aspect samples detected (margin >= 0) and R_max in all three units."""
        m = self._mask(az_range, el_range)
        rows = []
        for fi, f in enumerate(self.freqs):
            s = self.sigma[fi][m]
            sig = float(_stat(s.ravel(), stat, 0))
            lam = C0 / f
            pr, sn, mg = self._line(sig, lam, fi)
            rm = float(self._rmax_of(sig, lam))
            frac = (self.margin_db[fi][m] >= 0).reshape(-1, len(self.ranges_m)).mean(axis=0)
            st = classify(mg, float(self.radar.marginal_db))
            for j, R in enumerate(self.ranges_m):
                rows.append(dict(
                    freq_hz=float(f), stat=stat, sigma_dbsm=float(10 * np.log10(max(sig, 1e-300))),
                    range_m=float(R), range_km=float(R / 1e3), range_nm=float(R / NAUTICAL_MILE),
                    pr_dbm=float(pr[j]), snr_db=float(sn[j]), margin_db=float(mg[j]), status=str(st[j]),
                    detected_fraction=float(frac[j]),
                    rmax_m=rm, rmax_km=rm / 1e3, rmax_nm=rm / NAUTICAL_MILE))
        return rows

    def _rmax_of(self, sig, lam):
        return np.asarray(max_detection_range(sig, self.radar, wavelength=lam, tx_range_m=self.tx_range_m))

    def rmax_summary(self, az_sectors: Optional[Sequence[Tuple[float, float]]] = None,
                     el_sectors: Optional[Sequence[Tuple[float, float]]] = None) -> List[dict]:
        """Maximum detection range per frequency and angular sector, for the
        worst aspect (peak sigma), the mean sigma and the median aspect, in
        m, km and NM. Without sectors the whole sweep is one sector."""
        out = []
        for azr in (az_sectors or [None]):
            for elr in (el_sectors or [None]):
                m = self._mask(azr, elr)
                for fi, f in enumerate(self.freqs):
                    s = self.sigma[fi][m].ravel()
                    row = dict(freq_hz=float(f), az_range=None if azr is None else tuple(map(float, azr)),
                               el_range=None if elr is None else tuple(map(float, elr)), n_aspects=int(m.sum()))
                    for st in _STATS:
                        sig = float(_stat(s, st, 0))
                        rm = float(self._rmax_of(sig, C0 / f))
                        row[f"sigma_{st}_dbsm"] = float(10 * np.log10(max(sig, 1e-300)))
                        row[f"rmax_{st}_m"] = rm
                        row[f"rmax_{st}_km"] = rm / 1e3
                        row[f"rmax_{st}_nm"] = rm / NAUTICAL_MILE
                    out.append(row)
        return out

    def worst_rmax(self, unit: str = "km") -> float:
        """Largest R_max over all frequencies, aspects and polarisations."""
        return float(self.rmax_m.max() / _unit(unit))

    def to_dict(self, stat: str = "peak", az_sectors=None, el_sectors=None) -> dict:
        return dict(radar=self.radar.describe(), noise_dbm=self.noise_dbm, bistatic=self.bistatic,
                    ranges=self.summary(stat), rmax=self.rmax_summary(az_sectors, el_sectors))

    def table(self, stat: str = "peak", az_sectors=None, el_sectors=None, title: Optional[str] = None) -> str:
        """Text report: P_r, SNR, margin and status at every requested range
        (km / NM / m) for the ``stat`` RCS, then R_max per sector."""
        lab = {"peak": "worst aspect (peak RCS)", "mean": "mean RCS", "median": "median aspect"}[stat]
        hdr = (f"{'f (GHz)':>8} {'RCS dBsm':>9} | {'R (km)':>9} {'R (NM)':>9} {'R (m)':>11} | {'Pr (dBm)':>9} "
               f"{'SNR (dB)':>9} {'Margin':>8} {'Status':>10} {'Det. asp.':>9}")
        sep = "-" * len(hdr)
        geo = "bistatic" if self.bistatic else "monostatic"
        out = [title or f"Radar visibility ({geo}), {lab}", f"Radar {self.radar.describe()}",
               f"Noise floor {self.noise_dbm:.1f} dBm; MARGINAL = within +-{float(self.radar.marginal_db):g} dB "
               f"of SNR_min", sep, hdr, sep]
        for r in self.summary(stat):
            out.append(f"{r['freq_hz'] / 1e9:>8.3f} {r['sigma_dbsm']:>9.2f} | {r['range_km']:>9.2f} "
                       f"{r['range_nm']:>9.2f} {r['range_m']:>11.0f} | {r['pr_dbm']:>9.1f} {r['snr_db']:>9.1f} "
                       f"{r['margin_db']:>+8.1f} {r['status']:>10} {100 * r['detected_fraction']:>8.0f}%")
        what = "receiver R_max" if self.tx_range_m is not None else (
            "R_max = sqrt(R_t R_r)" if self.bistatic else "R_max")
        h2 = (f"{'f (GHz)':>8} {'Sector':>24} | {'Case':>7} {'RCS dBsm':>9} | {'km':>10} {'NM':>10} {'m':>12}")
        out += [sep, f"Maximum detection range ({what})", "-" * len(h2), h2, "-" * len(h2)]
        for r in self.rmax_summary(az_sectors, el_sectors):
            sec = "all aspects"
            if r["az_range"] or r["el_range"]:
                a = "" if r["az_range"] is None else f"az {r['az_range'][0]:g}..{r['az_range'][1]:g}"
                e = "" if r["el_range"] is None else f"el {r['el_range'][0]:g}..{r['el_range'][1]:g}"
                sec = " ".join(x for x in (a, e) if x)
            for st in _STATS:
                out.append(f"{r['freq_hz'] / 1e9:>8.3f} {sec:>24} | {st:>7} {r[f'sigma_{st}_dbsm']:>9.2f} | "
                           f"{r[f'rmax_{st}_km']:>10.2f} {r[f'rmax_{st}_nm']:>10.2f} {r[f'rmax_{st}_m']:>12.0f}")
        out.append("-" * len(h2))
        return "\n".join(out)


def evaluate_visibility(
    sigma,
    radar: Union[RadarProfile, str, dict],
    ranges: Sequence[float],
    unit: str = "km",
    freqs=None,
    az=None,
    el=None,
    pols: Optional[Sequence[str]] = None,
    rx_ranges: Optional[Sequence[float]] = None,
    tx_range: Optional[float] = None,
    use_radar_frequency: bool = False,
) -> VisibilityReport:
    """Received power, SNR, detection margin / status at every requested
    range, and the maximum detection range, for a simulated RCS.

    sigma : :class:`curved_cem.RCSResult` (any solver; ``pols`` picks the
        polarisations, default HH and VV), or an array in m^2 shaped
        (F, A), (F, A, P), (F,), (A,) or scalar, with ``freqs`` [Hz] for the
        first axis and optional ``az`` / ``el`` [deg] per aspect.
    radar : :class:`RadarProfile`, preset name or dict.
    ranges, unit : target ranges in "km", "NM" or "m".
    The wavelength follows the RCS frequencies (the RCS is only valid
    there); without frequencies, or with ``use_radar_frequency``, the
    radar's own frequency is used.

    Bistatic (pass a bistatic RCS): ``rx_ranges`` gives the receiver-target
    range for every entry of ``ranges`` (transmitter-target), or
    ``tx_range`` fixes the transmitter-target range and ``ranges`` are
    receiver-target ranges; R_max is then the receiver range limit.
    """
    radar = get_radar(radar)
    s, f, az_r, el_r, labels = _as_fap(sigma, freqs, pols)
    az = az_r if az is None else np.asarray(az, float).ravel()
    el = el_r if el is None else np.asarray(el, float).ravel()
    for a in (az, el):
        if a is not None and a.size != s.shape[1]:
            raise ValueError(f"{a.size} angles given for {s.shape[1]} aspects")
    if f is None or use_radar_frequency:
        f = np.full(s.shape[0], float(radar.freq_hz))
    R = np.atleast_1d(np.asarray(to_meters(ranges, unit), float))
    if np.any(R <= 0):
        raise ValueError("ranges must be positive")
    rx = None
    if tx_range is not None:
        if rx_ranges is not None:
            raise ValueError("give rx_ranges or tx_range, not both")
        tx_m = float(to_meters(tx_range, unit))
        rx, R_tx = R, np.full_like(R, tx_m)
    elif rx_ranges is not None:
        rx = np.broadcast_to(np.atleast_1d(np.asarray(to_meters(rx_ranges, unit), float)), R.shape)
        R_tx, tx_m = R, None
    else:
        R_tx, tx_m = R, None
    lam = (C0 / f)[:, None, None, None]
    kw = dict(wavelength=lam, rx_range_m=rx)
    pr = np.asarray(received_power_dbm(s[..., None], R_tx, radar, **kw))
    sn = np.asarray(snr_db(s[..., None], R_tx, radar, **kw))
    mg = sn - float(radar.snr_min_db)
    rmax = np.asarray(max_detection_range(s, radar, wavelength=lam[..., 0], tx_range_m=tx_m))
    return VisibilityReport(
        radar=radar, freqs=f, ranges_m=R, sigma=s, pr_dbm=pr, snr_db=sn, margin_db=mg,
        status=classify(mg, float(radar.marginal_db)), rmax_m=rmax, az=az, el=el, pols=labels, unit=unit,
        rx_ranges_m=rx, tx_ranges_m=R_tx, tx_range_m=tx_m)


# --------------------------------------------------------------------------
# Stealth goals -> differentiable loss
# --------------------------------------------------------------------------


def _soft_hinge(x, s):
    """Smooth max(x, 0): s * softplus(x / s); exact hinge for s = 0."""
    if s <= 0:
        return jnp.maximum(x, 0.0)
    return s * jax.nn.softplus(x / s)


@dataclass
class StealthGoal:
    """Visibility goal that turns into a differentiable penalty.

    Default form, "remain undetected at R >= ``range``": the RCS must stay
    below the detection threshold of ``radar`` at ``range`` (SNR <=
    SNR_min - ``margin_db``). Because the threshold grows as R^4, meeting it
    at ``range`` meets it at every larger range. Several ranges may be
    given; each contributes its own term.

    Custom curve: ``sigma_goal`` replaces the radar-derived threshold by a
    range-dependent RCS limit sigma_goal(R) in dBsm. It may be a callable of
    the range in metres (``jax.numpy``), a scalar, or a table
    ``(ranges, dbsm)`` in ``unit`` that is interpolated linearly in
    log10(R). The limit is enforced at every entry of ``range``.

    ``aggregate``: what is compared with the limit, per frequency:
    ``"each"`` every aspect / polarisation sample (default), ``"max"`` a
    soft maximum over aspects (softmax-weighted mean of the dBsm values,
    temperature ``softmax_db``; slightly below the true peak), ``"mean"``
    the mean RCS over the aspects.

    Penalty = mean over ranges x frequencies (x samples) of
    softhinge(sigma_dB - limit_dB)^2 in dB^2, zero when the goal is met
    (``softness_db`` rounds the corner so the gradient switches on smoothly
    just before the limit).

    Bistatic: ``rx_range`` (receiver-target, same unit) with ``range`` the
    transmitter-target range. ``sectors``: indices of the optimiser sectors
    the goal applies to (default all). ``use_radar_frequency``: take the
    wavelength from the radar instead of the RCS frequencies.
    """

    radar: Union[RadarProfile, str, dict, None] = "surveillance"
    range: Union[float, Sequence[float]] = 150.0
    unit: str = "km"
    margin_db: float = 0.0
    sigma_goal: object = None
    aggregate: str = "each"
    softness_db: float = 0.5
    softmax_db: float = 2.0
    weight: float = 1.0
    rx_range: Union[float, Sequence[float], None] = None
    sectors: Optional[Sequence[int]] = None
    use_radar_frequency: bool = False
    name: str = ""

    def __post_init__(self):
        if self.radar is None and self.sigma_goal is None:
            raise ValueError("StealthGoal needs a radar or a sigma_goal curve")
        if self.radar is not None:
            self.radar = get_radar(self.radar)
        if self.aggregate not in ("each", "max", "mean"):
            raise ValueError("aggregate must be 'each', 'max' or 'mean'")
        _unit(self.unit)
        if np.any(np.atleast_1d(np.asarray(self.range, float)) <= 0):
            raise ValueError("goal range must be positive")

    @property
    def ranges_m(self) -> np.ndarray:
        return np.atleast_1d(np.asarray(self.range, float)) * _unit(self.unit)

    @property
    def rx_ranges_m(self) -> Optional[np.ndarray]:
        if self.rx_range is None:
            return None
        return np.broadcast_to(np.atleast_1d(np.asarray(self.rx_range, float)) * _unit(self.unit),
                               self.ranges_m.shape)

    def applies_to(self, sector_index: int) -> bool:
        return self.sectors is None or sector_index in tuple(self.sectors)

    def limit_dbsm(self, freqs):
        """RCS limit [dBsm], shape (R, F), at the goal ranges and ``freqs``."""
        f = jnp.atleast_1d(jnp.asarray(freqs, dtype=float))
        R = jnp.asarray(self.ranges_m)
        g = self.sigma_goal
        if g is None:
            if self.use_radar_frequency:
                f = jnp.full(f.shape, self.radar.freq_hz)
            rx = None if self.rx_range is None else jnp.asarray(self.rx_ranges_m)[:, None]
            return sigma_threshold_dbsm(R[:, None], self.radar, freqs=f[None, :], rx_range_m=rx,
                                        margin_db=self.margin_db)
        if callable(g):
            lim = jnp.asarray(g(R), dtype=float)
        elif np.ndim(g) == 0:
            lim = jnp.full(R.shape, float(g))
        else:
            rt, db = (np.asarray(a, float).ravel() for a in g)
            o = np.argsort(rt)
            lim = jnp.interp(jnp.log10(R), jnp.asarray(np.log10(rt[o] * _unit(self.unit))), jnp.asarray(db[o]))
        return jnp.broadcast_to(lim.reshape(-1, 1), (R.shape[0], f.shape[0])) - self.margin_db

    def _level_db(self, sigma):
        """sigma (F, A, P) or (F, N) -> compared level in dBsm, (F, N')."""
        s = jnp.asarray(sigma)
        s = s.reshape(s.shape[0], -1)
        if self.aggregate == "mean":
            return _db(jnp.mean(s, axis=1, keepdims=True), 1e-30)
        d = _db(s, 1e-30)
        if self.aggregate == "max":
            # Boltzmann soft maximum: never above the true maximum, exact for
            # a flat pattern, -> max as softmax_db -> 0
            w = jax.nn.softmax(d / self.softmax_db, axis=1)
            return jnp.sum(w * d, axis=1, keepdims=True)
        return d

    def excess_db(self, sigma, freqs):
        """Level minus limit [dB], shape (R, F, N'); > 0 violates the goal
        (for a radar goal this is the detection margin + ``margin_db``)."""
        return self._level_db(sigma)[None] - self.limit_dbsm(freqs)[:, :, None]

    def penalty(self, sigma, freqs):
        """Differentiable scalar penalty [dB^2] for sigma (F, A, P) [m^2]
        simulated at ``freqs`` [Hz]; 0 when the goal is met."""
        return jnp.mean(_soft_hinge(self.excess_db(sigma, freqs), self.softness_db) ** 2)

    def worst_excess_db(self, sigma, freqs) -> float:
        """Hard worst-case excess [dB] over ranges, frequencies and aspects
        (<= 0: goal met). Uses the true maximum for ``aggregate="max"``."""
        s = np.asarray(sigma, float)
        s = s.reshape(s.shape[0], -1)
        lvl = (10 * np.log10(np.maximum(s.mean(1, keepdims=True), 1e-30)) if self.aggregate == "mean"
               else 10 * np.log10(np.maximum(s.max(1, keepdims=True), 1e-30)))
        return float(np.max(lvl[None] - np.asarray(self.limit_dbsm(freqs))[:, :, None]))

    def satisfied(self, sigma, freqs, tol_db: float = 0.0) -> bool:
        return self.worst_excess_db(sigma, freqs) <= tol_db

    def describe(self) -> str:
        R = np.atleast_1d(np.asarray(self.range, float))
        rs = ", ".join(f"{r:g}" for r in R) + f" {self.unit}"
        if self.sigma_goal is not None:
            what = f"RCS <= sigma_goal(R) at R = {rs}"
        else:
            m = f" with {self.margin_db:g} dB margin" if self.margin_db else ""
            bi = "" if self.rx_range is None else f" (bistatic, R_r {np.atleast_1d(self.rx_range).tolist()} {self.unit})"
            what = f"undetected by '{self.radar.name}' at R >= {rs}{m}{bi}"
        return f"{self.name + ': ' if self.name else ''}{what} [{self.aggregate}]"


def visibility_loss(sigma, freqs, goals: Sequence[StealthGoal]):
    """Weighted sum of the goal penalties for one RCS array (F, A, P)."""
    tot = 0.0
    for g in goals:
        tot = tot + g.weight * g.penalty(sigma, freqs)
    return tot


def visibility_summary_table(before: VisibilityReport, after: Optional[VisibilityReport] = None,
                             stat: str = "peak", unit: Optional[str] = None, title: Optional[str] = None) -> str:
    """Visibility-vs-distance summary: RCS, SNR, detection margin and
    status at every requested distance, before and (if given) after
    optimisation, then R_max per frequency in km / NM / m. ``stat`` picks
    the representative RCS over the aspects ("peak" = worst aspect)."""
    unit = unit or before.unit
    ulab = {"nm": "NM", "nmi": "NM"}.get(str(unit).lower(), str(unit).lower())
    u = _unit(unit)
    lab = {"peak": "worst aspect (peak RCS)", "mean": "mean RCS", "median": "median aspect"}[stat]
    r0 = before.summary(stat)
    r1 = after.summary(stat) if after is not None else None
    dist = f"R ({ulab})"
    if r1 is None:
        hdr = f"{'f (GHz)':>8} {dist:>10} | {'RCS dBsm':>9} {'SNR dB':>8} {'Margin dB':>10} {'Status':>10}"
    else:
        hdr = (f"{'f (GHz)':>8} {dist:>10} | {'RCS dBsm':>17} | {'SNR dB':>15} | {'Margin dB':>15} | "
               f"{'Status':>24}")
    sep = "-" * len(hdr)
    out = [title or "Visibility vs distance", f"Radar {before.radar.describe()}",
           f"RCS: {lab}; margin = SNR - SNR_min; MARGINAL within +-{float(before.radar.marginal_db):g} dB"
           + ("; columns: before -> after" if r1 is not None else ""), sep, hdr, sep]
    for i, a in enumerate(r0):
        d = a["range_m"] / u
        if r1 is None:
            out.append(f"{a['freq_hz'] / 1e9:>8.3f} {d:>10.2f} | {a['sigma_dbsm']:>9.2f} {a['snr_db']:>8.1f} "
                       f"{a['margin_db']:>+10.1f} {a['status']:>10}")
        else:
            b = r1[i]
            out.append(f"{a['freq_hz'] / 1e9:>8.3f} {d:>10.2f} | {a['sigma_dbsm']:>7.2f} ->{b['sigma_dbsm']:>7.2f} | "
                       f"{a['snr_db']:>6.1f} ->{b['snr_db']:>6.1f} | {a['margin_db']:>+6.1f} ->{b['margin_db']:>+6.1f} | "
                       f"{a['status']:>10} -> {b['status']:<10}")
    out.append(sep)
    what = "receiver R_max" if before.tx_range_m is not None else ("R_max = sqrt(R_t R_r)" if before.bistatic
                                                                   else "R_max")
    out.append(f"Maximum detection range ({what}, {lab})")
    nf = len(before.freqs)
    per = len(r0) // nf
    for fi in range(nf):
        a = r0[fi * per]
        line = (f"{a['freq_hz'] / 1e9:>8.3f} GHz: {a['rmax_km']:.2f} km / {a['rmax_nm']:.2f} NM / "
                f"{a['rmax_m']:.0f} m")
        if r1 is not None:
            b = r1[fi * per]
            line += (f"  ->  {b['rmax_km']:.2f} km / {b['rmax_nm']:.2f} NM / {b['rmax_m']:.0f} m "
                     f"({100 * (b['rmax_m'] / a['rmax_m'] - 1):+.0f}%)")
        out.append(line)
    out.append(sep)
    return "\n".join(out)
