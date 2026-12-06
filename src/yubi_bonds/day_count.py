"""Day-count conventions. All fractions are returned as exact ``Decimal``."""
from __future__ import annotations

from datetime import date
from decimal import Decimal
from enum import Enum

from .dateutils import days_in_month, is_month_end


class DayCount(str, Enum):
    THIRTY_360_US = "30/360"
    THIRTY_E_360 = "30E/360"
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT ISDA"
    ACT_ACT_ICMA = "ACT/ACT ICMA"


def _is_last_feb(d: date) -> bool:
    return d.month == 2 and is_month_end(d)


def days_30_360_us(d1: date, d2: date) -> int:
    """NASD / ISDA "30/360 US" including the February end-of-month rules."""
    a, b = d1.day, d2.day
    if _is_last_feb(d1) and _is_last_feb(d2):
        b = 30
    if _is_last_feb(d1):
        a = 30
    if b == 31 and a >= 30:
        b = 30
    if a == 31:
        a = 30
    return 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (b - a)


def days_30e_360(d1: date, d2: date) -> int:
    a, b = min(d1.day, 30), min(d2.day, 30)
    return 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (b - a)


def _year_len(y: int) -> int:
    return 366 if days_in_month(y, 2) == 29 else 365


def _act_act_isda(d1: date, d2: date) -> Decimal:
    if d1.year == d2.year:
        return Decimal((d2 - d1).days) / Decimal(_year_len(d1.year))
    first = (date(d1.year + 1, 1, 1) - d1).days
    last = (d2 - date(d2.year, 1, 1)).days
    whole = d2.year - d1.year - 1
    return (
        Decimal(first) / Decimal(_year_len(d1.year))
        + Decimal(whole)
        + Decimal(last) / Decimal(_year_len(d2.year))
    )


def dcf(
    conv: DayCount,
    d1: date,
    d2: date,
    ref_start: date | None = None,
    ref_end: date | None = None,
    freq: int | None = None,
) -> Decimal:
    """Year fraction between ``d1`` and ``d2``.

    ``ref_start/ref_end/freq`` are only needed for ACT/ACT ICMA, where the
    fraction is measured against the (possibly notional) regular coupon period.
    """
    if d2 < d1:
        raise ValueError(f"d2 ({d2}) precedes d1 ({d1})")
    if conv is DayCount.THIRTY_360_US:
        return Decimal(days_30_360_us(d1, d2)) / Decimal(360)
    if conv is DayCount.THIRTY_E_360:
        return Decimal(days_30e_360(d1, d2)) / Decimal(360)
    if conv is DayCount.ACT_360:
        return Decimal((d2 - d1).days) / Decimal(360)
    if conv is DayCount.ACT_365F:
        return Decimal((d2 - d1).days) / Decimal(365)
    if conv is DayCount.ACT_ACT_ISDA:
        return _act_act_isda(d1, d2)
    if conv is DayCount.ACT_ACT_ICMA:
        if ref_start is None or ref_end is None or not freq:
            raise ValueError("ACT/ACT ICMA needs ref_start, ref_end and freq")
        return Decimal((d2 - d1).days) / (Decimal(freq) * Decimal((ref_end - ref_start).days))
    raise ValueError(f"unknown day count {conv}")
