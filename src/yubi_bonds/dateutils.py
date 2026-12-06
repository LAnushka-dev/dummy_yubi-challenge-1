"""Calendar-date helpers (pure functions, no wall-clock access)."""
from __future__ import annotations

from datetime import date

_MDAYS = (0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def days_in_month(year: int, month: int) -> int:
    if month == 2 and (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)):
        return 29
    return _MDAYS[month]


def is_month_end(d: date) -> bool:
    return d.day == days_in_month(d.year, d.month)


def add_months(d: date, n: int, eom: bool = False) -> date:
    """Shift ``d`` by ``n`` months.

    The day is clamped to the target month length.  With ``eom=True`` a month-end
    input stays on the month end (the "end-of-month rule").
    """
    total = d.year * 12 + (d.month - 1) + n
    year, m0 = divmod(total, 12)
    month = m0 + 1
    dim = days_in_month(year, month)
    day = dim if (eom and d.day == days_in_month(d.year, d.month)) else min(d.day, dim)
    return date(year, month, day)
