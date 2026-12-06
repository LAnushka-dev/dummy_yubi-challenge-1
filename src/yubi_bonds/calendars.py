"""Business-day calendars and date-roll conventions."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from enum import Enum


class BDC(str, Enum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"


@dataclass(frozen=True)
class Calendar:
    name: str
    fixed_holidays: frozenset = frozenset()  # {(month, day)} recurring every year
    extra_holidays: frozenset = frozenset()  # {date} one-off holidays

    def is_business_day(self, d: date) -> bool:
        if d.weekday() >= 5:
            return False
        if (d.month, d.day) in self.fixed_holidays or d in self.extra_holidays:
            return False
        return True

    def _roll(self, d: date, step: int) -> date:
        for _ in range(3660):
            if self.is_business_day(d):
                return d
            d += timedelta(days=step)
        raise ValueError(f"no business day found within 10 years of {d}")

    def adjust(self, d: date, bdc: BDC) -> date:
        if bdc is BDC.UNADJUSTED or self.is_business_day(d):
            return d
        if bdc is BDC.FOLLOWING:
            return self._roll(d, 1)
        if bdc is BDC.PRECEDING:
            return self._roll(d, -1)
        fwd = self._roll(d, 1)  # MODIFIED_FOLLOWING: never cross a month boundary
        return fwd if fwd.month == d.month else self._roll(d, -1)


# Placeholder calendar: only fixed-date Indian national holidays. Lunar holidays
# vary yearly, so production use should load an official list via ``Calendar``.
_REGISTRY = {
    "WEEKENDS": Calendar("WEEKENDS"),
    "INDIA_FIXED": Calendar("INDIA_FIXED", frozenset({(1, 26), (8, 15), (10, 2), (12, 25)})),
}


def register_calendar(cal: Calendar) -> Calendar:
    """Register a custom business-day calendar by name."""
    if not cal.name or not cal.name.strip():
        raise ValueError("calendar name must be non-empty")
    _REGISTRY[cal.name] = cal
    return cal


def get_calendar(name: str | Calendar) -> Calendar:
    if isinstance(name, Calendar):
        return name
    try:
        return _REGISTRY[name]
    except KeyError as exc:
        raise ValueError(f"unknown calendar {name!r}; known: {sorted(_REGISTRY)}") from exc
