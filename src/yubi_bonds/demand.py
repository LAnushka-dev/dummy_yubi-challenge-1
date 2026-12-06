"""Price elasticity of demand for a bond issue (our stated interpretation).

Model: fraction of the offered size that fills at price P follows a logistic curve
    q(P) = 1 / (1 + exp(-(a - k*P))),   k > 0
so logit(q) = a - k*P is *linear* and can be fitted by OLS (q in (0,1) = filled /
offered).  Then
    dq/dP = -k q (1-q)           elasticity  eps(P) = (dq/dP) P / q = -k P (1-q)
    revenue/unit-offered R(P) = P q(P);  dR/dP = q (1 + eps)  ->  optimum at eps = -1.
Linking to the pricing engine: eps_y = eps_P * (dP/dy)(y/P) = eps_P * (-D_mod * y)
(see ``yield_elasticity``; higher yield = cheaper bond = more demand, so eps_y > 0).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LogitDemand:
    a: float
    k: float
    k_stderr: float
    r2: float

    def fill(self, price):
        z = self.a - self.k * np.asarray(price, float)
        return 1.0 / (1.0 + np.exp(np.clip(-z, -700.0, 700.0)))

    def elasticity(self, price):
        p = np.asarray(price, float)
        return -self.k * p * (1.0 - self.fill(p))

    def revenue_maximising_price(self, p_max: float = 1e4, tol: float = 1e-12) -> float:
        """Unique root of k P (1-q(P)) = 1 (h is strictly increasing, h(0) = -1)."""
        h = lambda p: self.k * p * (1.0 - float(self.fill(p))) - 1.0
        lo, hi = 0.0, p_max
        if h(hi) < 0:
            raise ValueError("no interior optimum below p_max")
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if h(mid) < 0 else (lo, mid)
            if hi - lo < tol:
                break
        return 0.5 * (lo + hi)

    def volume_change(self, p_old: float, p_new: float) -> float:
        """Relative change in fill when moving the price from p_old to p_new."""
        return float(self.fill(p_new) / self.fill(p_old) - 1.0)


def fit_logit_demand(prices, fill_fractions, eps: float = 1e-6) -> LogitDemand:
    p = np.asarray(prices, dtype=float)
    q_raw = np.asarray(fill_fractions, dtype=float)
    if p.ndim != 1 or q_raw.ndim != 1 or p.size != q_raw.size:
        raise ValueError("prices and fill_fractions must be 1D arrays of equal length")
    if p.size < 3 or not (np.all(np.isfinite(p)) and np.all(np.isfinite(q_raw))):
        raise ValueError("need >= 3 finite observations")
    if np.any(p <= 0):
        raise ValueError("prices must be positive")
    if np.any((q_raw < 0) | (q_raw > 1)):
        raise ValueError("fill_fractions must lie in [0, 1]")
    p_mean = float(p.mean())
    pc = p - p_mean
    denom = float(pc @ pc)
    if denom == 0.0 or np.ptp(p) == 0.0:
        raise ValueError("need >= 3 observations with varying price")
    q = np.clip(q_raw, eps, 1.0 - eps)
    z = np.log(q / (1.0 - q))
    b0 = float(z.mean())
    zc = z - b0
    k = -float(pc @ zc) / denom
    if k <= 0.0 or not np.isfinite(k):
        raise ValueError("fitted demand is not downward sloping (k <= 0)")
    a = b0 + k * p_mean
    resid = zc + k * pc
    rss = float(resid @ resid)
    dof = max(p.size - 2, 1)
    k_stderr = float(np.sqrt((rss / dof) / denom))
    ss_tot = float(zc @ zc) or 1.0
    r2 = 1.0 - rss / ss_tot
    return LogitDemand(float(a), float(k), k_stderr, r2)


def yield_elasticity(demand: LogitDemand, price: float, modified_duration: float,
                     ytm: float) -> float:
    """d ln q / d ln y  =  eps_P * (dP/dy)(y/P) = eps_P * (-D_mod * y)  (positive)."""
    return float(demand.elasticity(price)) * (-modified_duration * ytm)
