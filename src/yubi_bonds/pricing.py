"""Reference pricing engine: exact ``Decimal`` arithmetic, no floats anywhere.

Conventions
-----------
* Prices are per ``face`` (default 100) of original face value.
* Yield is a nominal annual rate compounded ``frequency`` times a year ("street"
  convention): dirty = sum CF_j / (1 + y/f)^(d0 + j), where d0 is the fraction of
  the current coupon period remaining at settlement (ACT days to next coupon /
  ACT days of the regular reference period) and j counts later periods.
* Clean = dirty - accrued; accrued uses the bond's own day-count convention.
* A cash flow is "remaining" when its accrual period ends after settlement.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from .day_count import dcf
from .numeric import high_precision
from .schedule import TermSheet, generate_periods


class PricingError(ValueError):
    pass


class SolverError(ArithmeticError):
    pass


@dataclass(frozen=True)
class Risk:
    macaulay: Decimal   # years
    modified: Decimal   # years
    convexity: Decimal  # years^2
    dv01: Decimal       # price change per +1bp, per face


@dataclass(frozen=True)
class SolveResult:
    value: Decimal
    iterations: int


class Curve:
    """Zero curve (annually compounded), linear in rate, flat extrapolation."""

    def __init__(self, tenors, zeros):
        if len(tenors) != len(zeros) or not tenors:
            raise ValueError("curve needs equal, non-empty tenor/zero lists")
        pairs = sorted((Decimal(str(t)), Decimal(str(z))) for t, z in zip(tenors, zeros))
        for t, z in pairs:
            if not t.is_finite() or not z.is_finite():
                raise ValueError("curve tenors and zeros must be finite")
            if t < 0:
                raise ValueError("curve tenors must be >= 0")
            if z <= -1:
                raise ValueError("zero rates must exceed -100%")
        if len({t for t, _ in pairs}) != len(pairs):
            raise ValueError("duplicate tenors")
        self.tenors = [t for t, _ in pairs]
        self.zeros = [z for _, z in pairs]

    def zero(self, t: Decimal) -> Decimal:
        ts, zs = self.tenors, self.zeros
        if t <= ts[0]:
            return zs[0]
        if t >= ts[-1]:
            return zs[-1]
        i = bisect_right(ts, t)
        w = (t - ts[i - 1]) / (ts[i] - ts[i - 1])
        return zs[i - 1] + w * (zs[i] - zs[i - 1])


class ReferencePricer:
    def __init__(self, ts: TermSheet):
        self.ts = ts
        self.periods = generate_periods(ts)
        self._f = Decimal(ts.frequency)

    # ---- schedule state -------------------------------------------------
    def _locate(self, settle: date) -> int:
        ts = self.ts
        if not (ts.issue_date <= settle < ts.maturity_date):
            raise PricingError(f"settlement {settle} outside [{ts.issue_date}, {ts.maturity_date})")
        for i, p in enumerate(self.periods):
            if p.start <= settle < p.end:
                return i
        raise AssertionError("periods must tile [issue, maturity)")

    def _accrued_at(self, settle: date, idx: int) -> Decimal:
        p = self.periods[idx]
        frac = dcf(self.ts.day_count, p.start, settle, p.ref_start, p.end, self.ts.frequency)
        return p.outstanding * p.rate * frac

    @high_precision
    def accrued_interest(self, settle: date) -> Decimal:
        return self._accrued_at(settle, self._locate(settle))

    @high_precision
    def cashflow_table(self, settle: date):
        """Return (accrued, rows) with rows = [(cashflow, exponent_in_periods, pay_date)]."""
        i = self._locate(settle)
        p0 = self.periods[i]
        d0 = Decimal((p0.end - settle).days) / Decimal((p0.end - p0.ref_start).days)
        rows = [(p.coupon + p.principal, d0 + m, p.pay_date)
                for m, p in enumerate(self.periods[i:])]
        return self._accrued_at(settle, i), rows

    # ---- yield based ----------------------------------------------------
    def _base(self, y: Decimal) -> Decimal:
        if not y.is_finite():
            raise PricingError("yield must be finite")
        base = 1 + y / self._f
        if base <= 0:
            raise PricingError("yield must exceed -frequency (discount base <= 0)")
        return base

    @high_precision
    def dirty_from_yield(self, settle: date, y: Decimal) -> Decimal:
        _, rows = self.cashflow_table(settle)
        base = self._base(y)
        return sum((cf * base ** (-e) for cf, e, _ in rows), Decimal(0))

    @high_precision
    def clean_from_yield(self, settle: date, y: Decimal) -> Decimal:
        return self.dirty_from_yield(settle, y) - self.accrued_interest(settle)

    def _price_deriv(self, rows, y):
        base = self._base(y)
        f = self._f
        p = sum((cf * base ** (-e) for cf, e, _ in rows), Decimal(0))
        d = sum((cf * (-e / f) * base ** (-e - 1) for cf, e, _ in rows), Decimal(0))
        return p, d

    @high_precision
    def yield_from_clean(self, settle: date, clean: Decimal,
                         tol: Decimal = Decimal("1e-20"), max_iter: int = 300) -> SolveResult:
        """Safeguarded Newton: bracket + bisection fallback; guaranteed convergence."""
        if not clean.is_finite():
            raise SolverError("clean price must be finite")
        accrued, rows = self.cashflow_table(settle)
        target = clean + accrued
        if target <= 0:
            raise SolverError("dirty price must be positive")
        price = lambda y: self._price_deriv(rows, y)[0]
        lo, hi = Decimal("-0.99"), Decimal(1)
        if price(lo) < target:
            raise SolverError("price unreachable: requires yield below -99%")
        grow = 0
        while price(hi) > target:
            hi *= 2
            grow += 1
            if grow > 40:
                raise SolverError("price unreachable: yield above astronomically high bound")
        y = Decimal("0.08")
        for it in range(1, max_iter + 1):
            p, d = self._price_deriv(rows, y)
            err = p - target
            if err == 0:
                return SolveResult(y, it)
            if err > 0:
                lo = y
            else:
                hi = y
            ynew = y - err / d if d != 0 else (lo + hi) / 2
            if not (lo <= ynew <= hi):
                ynew = (lo + hi) / 2
            if abs(ynew - y) <= tol:
                return SolveResult(ynew, it)
            y = ynew
        raise SolverError("yield solver did not converge")

    # ---- risk -----------------------------------------------------------
    @high_precision
    def risk(self, settle: date, y: Decimal) -> Risk:
        _, rows = self.cashflow_table(settle)
        base, f = self._base(y), self._f
        dirty = sum((cf * base ** (-e) for cf, e, _ in rows), Decimal(0))
        mac = sum((cf * base ** (-e) * e / f for cf, e, _ in rows), Decimal(0)) / dirty
        mod = mac / base
        conv = sum((cf * e * (e + 1) / (f * f) * base ** (-e - 2) for cf, e, _ in rows),
                   Decimal(0)) / dirty
        return Risk(mac, mod, conv, mod * dirty / 10000)

    # ---- curve based ----------------------------------------------------
    @high_precision
    def dirty_from_curve(self, settle: date, curve: Curve, spread: Decimal = Decimal(0)) -> Decimal:
        if not spread.is_finite():
            raise PricingError("spread must be finite")
        _, rows = self.cashflow_table(settle)
        total = Decimal(0)
        for cf, _, pay in rows:
            t = Decimal(max((pay - settle).days, 0)) / Decimal(365)
            base = 1 + curve.zero(t) + spread
            if base <= 0:
                raise PricingError("curve zero + spread must exceed -100%")
            total += cf * base ** (-t)
        return total

    @high_precision
    def clean_from_curve(self, settle: date, curve: Curve, spread: Decimal = Decimal(0)) -> Decimal:
        return self.dirty_from_curve(settle, curve, spread) - self.accrued_interest(settle)
