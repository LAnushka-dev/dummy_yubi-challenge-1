"""Seeded synthetic bond / order-flow generators (used for tests, parity and benchmarks)."""
from __future__ import annotations

import random
from datetime import date, timedelta
from decimal import Decimal

from .calendars import BDC
from .day_count import DayCount
from .schedule import TermSheet, generate_periods

_DCS = list(DayCount)
_BDCS = list(BDC)
_FREQ = (1, 2, 4, 12)


def random_termsheet(rng: random.Random, i: int = 0) -> TermSheet:
    issue = date(2018, 1, 1) + timedelta(days=rng.randrange(0, 365 * 7))
    maturity = issue + timedelta(days=rng.randrange(400, 365 * 15))
    base = dict(
        isin=f"SYN{i:07d}", issue_date=issue, maturity_date=maturity,
        coupon_rate=Decimal(rng.randrange(0, 1400)) / Decimal(10000),
        frequency=rng.choice(_FREQ), day_count=rng.choice(_DCS),
        bdc=rng.choice(_BDCS), calendar=rng.choice(["WEEKENDS", "INDIA_FIXED"]),
        eom=rng.random() < 0.3,
    )
    if rng.random() < 0.25:  # step-up coupon
        mid = issue + (maturity - issue) / 2
        base["step_ups"] = ((mid, base["coupon_rate"] + Decimal("0.005")),)
    ts = TermSheet(**base)
    if rng.random() < 0.25:  # amortising: repay 10-25% on up to 3 interior coupon dates
        interior = [p.end for p in generate_periods(ts)[:-1]]
        if len(interior) >= 3:
            picks = sorted(rng.sample(interior, 3))
            ts = TermSheet(**{**base, "amortization": tuple(
                (d, Decimal(rng.randrange(10, 25)) / Decimal(100)) for d in picks)})
    return ts


def random_settlement(rng: random.Random, ts: TermSheet) -> date:
    span = (ts.maturity_date - ts.issue_date).days
    return ts.issue_date + timedelta(days=rng.randrange(0, span))


def random_book(n: int, seed: int = 20240607):
    """n x (TermSheet, settlement, yield) with a fixed seed => bit-reproducible."""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        ts = random_termsheet(rng, i)
        out.append((ts, random_settlement(rng, ts), Decimal(rng.randrange(200, 1600)) / Decimal(10000)))
    return out


def synthetic_orders(n: int = 40, seed: int = 7, a: float = 60.0, k: float = 0.6, noise: float = 0.15):
    """Observed (price, fill-fraction) pairs drawn from a known logistic + noise."""
    import numpy as np
    rng = np.random.default_rng(seed)
    p = rng.uniform(90.0, 110.0, n)
    z = a - k * p + rng.normal(0, noise, n)
    return p, 1 / (1 + np.exp(-z))
