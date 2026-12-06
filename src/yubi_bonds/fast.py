"""Vectorised float64 engine: flat (CSR-style) cash-flow arrays + NumPy kernels.

Schedule generation is shared with the reference engine (single source of truth for
conventions); this module independently re-implements discounting, the yield solver,
risk and curve pricing, which is what the parity tests compare.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np

from .pricing import Curve, ReferencePricer


@dataclass
class Batch:
    n: int
    idx: np.ndarray      # bond index of every flat cash flow
    cf: np.ndarray
    e: np.ndarray        # exponent in coupon periods
    t: np.ndarray        # ACT/365 years from settle to (adjusted) pay date
    freq: np.ndarray     # per-bond frequency (float)
    accrued: np.ndarray  # per-bond accrued interest


def compile_batch(items) -> Batch:
    """items: iterable of (TermSheet, settlement_date)."""
    idx, cf, e, t, freq, accrued = [], [], [], [], [], []
    n = 0
    for ts, settle in items:
        acc, rows = ReferencePricer(ts).cashflow_table(settle)
        accrued.append(float(acc))
        freq.append(float(ts.frequency))
        settle_ord = settle.toordinal()
        for c, ex, pay in rows:
            idx.append(n)
            cf.append(float(c))
            e.append(float(ex))
            days = pay.toordinal() - settle_ord
            t.append((days if days > 0 else 0) / 365.0)
        n += 1
    return Batch(
        n,
        np.asarray(idx, dtype=np.int64),
        np.asarray(cf, dtype=np.float64),
        np.asarray(e, dtype=np.float64),
        np.asarray(t, dtype=np.float64),
        np.asarray(freq, dtype=np.float64),
        np.asarray(accrued, dtype=np.float64),
    )


def dirty_from_yield(b: Batch, y: np.ndarray) -> np.ndarray:
    if b.n == 0:
        return np.empty(0, dtype=np.float64)
    log_base = np.log1p(y / b.freq)
    pv = b.cf * np.exp(-b.e * log_base[b.idx])
    return np.bincount(b.idx, pv, minlength=b.n)


def clean_from_yield(b: Batch, y: np.ndarray) -> np.ndarray:
    return dirty_from_yield(b, y) - b.accrued


def _price_deriv(b: Batch, y: np.ndarray):
    log_base = np.log1p(y / b.freq)
    pv = b.cf * np.exp(-b.e * log_base[b.idx])
    p = np.bincount(b.idx, pv, minlength=b.n)
    d = -np.bincount(b.idx, pv * b.e, minlength=b.n) / (b.freq + y)
    return p, d


def yield_from_clean(b: Batch, clean: np.ndarray, tol: float = 1e-13, max_iter: int = 200):
    """Vectorised safeguarded Newton. Returns (yields, iterations, ok_mask).

    ``ok`` is False (and yield NaN) where the price is unreachable in [-99%, big].
    """
    if b.n == 0:
        return np.empty(0, dtype=np.float64), 0, np.empty(0, dtype=bool)
    target = clean + b.accrued
    lo = np.full(b.n, -0.99)
    hi = np.full(b.n, 1.0)
    with np.errstate(all="ignore"):
        p_hi = dirty_from_yield(b, hi)
        for _ in range(40):  # expand the upper bracket until price(hi) <= target
            too_high = p_hi > target
            if not too_high.any():
                break
            hi = np.where(too_high, hi * 2.0, hi)
            p_hi = dirty_from_yield(b, hi)
        p_lo = dirty_from_yield(b, lo)
        ok = np.isfinite(target) & (target > 0.0) & (p_lo >= target) & (p_hi <= target)
        y = np.full(b.n, 0.08)
        done = ~ok
        iters = 0
        for iters in range(1, max_iter + 1):
            p, d = _price_deriv(b, y)
            err = p - target
            exact = err == 0.0
            lo = np.where(err > 0.0, y, lo)
            hi = np.where(err <= 0.0, y, hi)
            ynew = y - err / d
            bad = ~((ynew >= lo) & (ynew <= hi))  # non-strict: allows exact convergence
            ynew = np.where(bad, 0.5 * (lo + hi), ynew)
            ynew = np.where(exact, y, ynew)
            conv = (np.abs(ynew - y) <= tol) | exact
            y = np.where(done, y, ynew)  # converged / unreachable entries are frozen
            done = done | conv
            if done.all():
                break
    return np.where(ok, y, np.nan), iters, ok


def risk(b: Batch, y: np.ndarray):
    """Returns (macaulay, modified, convexity, dv01) arrays."""
    if b.n == 0:
        e = np.empty(0, dtype=np.float64)
        return e, e.copy(), e.copy(), e.copy()
    log_base = np.log1p(y / b.freq)
    pv = b.cf * np.exp(-b.e * log_base[b.idx])
    dirty = np.bincount(b.idx, pv, minlength=b.n)
    w1 = np.bincount(b.idx, pv * b.e, minlength=b.n)
    w2 = np.bincount(b.idx, pv * (b.e * (b.e + 1.0)), minlength=b.n)
    mac = w1 / (b.freq * dirty)
    mod = mac / (1.0 + y / b.freq)
    conv = w2 / ((b.freq + y) ** 2 * dirty)
    return mac, mod, conv, mod * dirty / 1e4


def dirty_from_curve(b: Batch, curve: Curve, spread: float = 0.0) -> np.ndarray:
    if b.n == 0:
        return np.empty(0, dtype=np.float64)
    z = np.interp(b.t, [float(x) for x in curve.tenors], [float(x) for x in curve.zeros])
    df = np.exp(-b.t * np.log1p(z + spread))
    return np.bincount(b.idx, b.cf * df, minlength=b.n)


def clean_from_curve(b: Batch, curve: Curve, spread: float = 0.0) -> np.ndarray:
    return dirty_from_curve(b, curve, spread) - b.accrued
