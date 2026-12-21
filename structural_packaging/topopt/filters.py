"""Density filters: Helmholtz PDE smoothing, Heaviside projection, additive overhang."""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from jax.scipy import fft as jfft

jax.config.update("jax_enable_x64", True)


def helmholtz_symbol(shape: tuple[int, int], radius_cells: float) -> jnp.ndarray:
    """Inverse of (1 - r^2 lap) in the cosine basis, r = R / (2 sqrt 3) (Lazarov & Sigmund)."""
    r2 = (radius_cells / (2 * math.sqrt(3))) ** 2
    lam = [2 - 2 * jnp.cos(jnp.pi * jnp.arange(n) / n) for n in shape]
    return 1.0 / (1.0 + r2 * (lam[0][:, None] + lam[1][None, :]))


def helmholtz(rho: jnp.ndarray, symbol: jnp.ndarray) -> jnp.ndarray:
    """Solve (1 - r^2 lap) rho_f = rho with zero-flux edges, exactly, by a cosine transform."""
    return jfft.idctn(jfft.dctn(rho, type=2, norm="ortho") * symbol, type=2, norm="ortho")


def project(rho: jnp.ndarray, beta: float, eta: float = 0.5) -> jnp.ndarray:
    """Smoothed Heaviside (Wang, Lazarov & Sigmund)."""
    return (jnp.tanh(beta * eta) + jnp.tanh(beta * (rho - eta))) / \
        (jnp.tanh(beta * eta) + jnp.tanh(beta * (1 - eta)))


def overhang(rho: jnp.ndarray, solid: jnp.ndarray, exempt: jnp.ndarray, width: int = 1,
             p: float = 40.0, eps: float = 1e-4, xi0: float = 0.5) -> jnp.ndarray:
    """Printable density, layer by layer along axis 0 (Langelaar's AM filter).

    A cell keeps its density only up to the smooth maximum of the ``2 width + 1``
    printed cells beneath it; with ``width = 1`` on square cells that is the 45
    degree rule. ``solid`` cells are given (non-design) and always print;
    ``exempt`` cells rest on something outside the density field (the build
    plate, a plate edge) and pass unchanged.
    """
    n = rho.shape[1]
    q = p + math.log(2 * width + 1) / math.log(xi0)

    def layer(below, inp):
        r, s, e = inp
        pad = jnp.pad(below, (width, width))
        tot = sum(pad[k:k + n] ** p for k in range(2 * width + 1))
        ok = tot > 1e-200
        smax = jnp.where(ok, jnp.where(ok, tot, 1.0) ** (1.0 / q), 0.0)
        smin = 0.5 * (r + smax - jnp.sqrt((r - smax) ** 2 + eps) + math.sqrt(eps))
        out = jnp.where(s, 1.0, jnp.where(e, r, smin))
        return out, out

    first = jnp.where(solid[0], 1.0, rho[0])
    _, rest = jax.lax.scan(layer, first, (rho[1:], solid[1:], exempt[1:]))
    return jnp.concatenate([first[None], rest], axis=0)
