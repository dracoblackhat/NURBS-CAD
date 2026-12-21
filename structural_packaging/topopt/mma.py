"""Method of Moving Asymptotes (Svanberg 1987), dual solution of the subproblem."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


class MMA:
    """min f0(x) s.t. f_i(x) <= 0, xmin <= x <= xmax; elastic constraints with penalty ``c``."""

    def __init__(self, n: int, m: int, xmin=0.0, xmax=1.0, move: float = 0.2, c: float = 1000.0):
        self.n, self.m, self.move, self.c = n, m, move, c
        self.xmin = np.full(n, xmin) if np.isscalar(xmin) else np.asarray(xmin, float)
        self.xmax = np.full(n, xmax) if np.isscalar(xmax) else np.asarray(xmax, float)
        self.it = 0
        self.x1 = self.x2 = self.low = self.upp = None

    def update(self, x, f0, df0, f, df):
        """One step: values and gradients at ``x`` (df is (m, n)); returns the new x."""
        x = np.asarray(x, float)
        f, df = np.atleast_1d(np.asarray(f, float)), np.atleast_2d(np.asarray(df, float))
        rng = self.xmax - self.xmin
        self.it += 1
        if self.it <= 2:
            low, upp = x - 0.5 * rng, x + 0.5 * rng
        else:
            sign = (x - self.x1) * (self.x1 - self.x2)
            gamma = np.where(sign > 0, 1.2, np.where(sign < 0, 0.7, 1.0))
            low = x - gamma * (self.x1 - self.low)
            upp = x + gamma * (self.upp - self.x1)
            low = np.clip(low, x - 10 * rng, x - 0.01 * rng)
            upp = np.clip(upp, x + 0.01 * rng, x + 10 * rng)
        alpha = np.maximum.reduce([self.xmin, low + 0.1 * (x - low), x - self.move * rng])
        beta = np.minimum.reduce([self.xmax, upp - 0.1 * (upp - x), x + self.move * rng])
        ux, xl = upp - x, x - low
        raa = 1e-5

        def pq(g):
            gp, gm = np.maximum(g, 0), np.maximum(-g, 0)
            base = 0.001 * (gp + gm) + raa / rng
            return ux**2 * (gp + base), xl**2 * (gm + base)

        p0, q0 = pq(df0)
        P, Q = map(np.array, zip(*[pq(g) for g in df]))
        r = f - (P / ux + Q / xl).sum(axis=1)
        c = self.c

        def primal(lam):
            p, q = p0 + lam @ P, q0 + lam @ Q
            sp, sq = np.sqrt(p), np.sqrt(q)
            xs = np.clip((sp * low + sq * upp) / (sp + sq), alpha, beta)
            return xs, np.maximum(lam - c, 0.0)

        def dual(lam):
            xs, y = primal(lam)
            g = (P / (upp - xs) + Q / (xs - low)).sum(axis=1) + r
            w = (p0 / (upp - xs) + q0 / (xs - low)).sum() + lam @ g \
                + (c * y + 0.5 * y**2 - lam * y).sum()
            return -w, -(g - y)

        res = minimize(dual, np.ones(self.m), jac=True, method="L-BFGS-B",
                       bounds=[(0.0, None)] * self.m,
                       options={"maxiter": 500, "ftol": 1e-14, "gtol": 1e-10})
        xnew, _ = primal(res.x)
        self.x2, self.x1 = self.x1, x.copy()
        self.low, self.upp = low, upp
        self.multipliers = res.x
        return xnew
