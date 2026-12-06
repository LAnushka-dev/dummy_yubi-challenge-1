"""Term sheet model and cash-flow schedule generation."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from .calendars import BDC, Calendar, get_calendar
from .dateutils import add_months
from .day_count import DayCount, dcf

VALID_FREQ = (1, 2, 4, 12)


class TermSheetError(ValueError):
    """Raised for an invalid / inconsistent term sheet (never silently mis-priced)."""


def _parse_decimal(val, field_name: str) -> Decimal:
    if isinstance(val, bool):
        raise TermSheetError(f"{field_name} must be a number, not bool")
    try:
        dec = val if isinstance(val, Decimal) else Decimal(str(val))
    except Exception as exc:
        raise TermSheetError(f"invalid {field_name}: {val!r}") from exc
    if not dec.is_finite():
        raise TermSheetError(f"{field_name} must be finite")
    return dec


@dataclass(frozen=True)
class TermSheet:
    isin: str
    issue_date: date
    maturity_date: date
    coupon_rate: Decimal
    frequency: int
    day_count: DayCount
    face: Decimal = Decimal(100)
    bdc: BDC = BDC.MODIFIED_FOLLOWING
    calendar: str | Calendar = "WEEKENDS"
    eom: bool = False
    step_ups: tuple = ()      # ((effective_date, new_rate), ...)
    amortization: tuple = ()  # ((period_end_date, fraction_of_original_face), ...)

    def validate(self) -> None:
        if not isinstance(self.isin, str) or not self.isin.strip():
            raise TermSheetError("isin must be a non-empty string")
        if isinstance(self.frequency, bool) or not isinstance(self.frequency, int) or self.frequency not in VALID_FREQ:
            raise TermSheetError(f"frequency must be one of {VALID_FREQ}")
        if not isinstance(self.eom, bool):
            raise TermSheetError("eom must be a boolean")
        if self.maturity_date <= self.issue_date:
            raise TermSheetError("maturity must be after issue")
        if not self.coupon_rate.is_finite() or not self.face.is_finite():
            raise TermSheetError("coupon_rate and face must be finite")
        if self.coupon_rate < 0 or self.face <= 0:
            raise TermSheetError("coupon must be >= 0 and face > 0")
        seen_step_dates = set()
        for entry in self.step_ups:
            if len(entry) != 2:
                raise TermSheetError("step-up entry must be (date, rate)")
            d, r = entry
            if not r.is_finite() or r < 0 or d < self.issue_date or d >= self.maturity_date:
                raise TermSheetError(f"invalid step-up ({d}, {r})")
            if d in seen_step_dates:
                raise TermSheetError(f"duplicate step-up effective date {d}")
            seen_step_dates.add(d)
        total = Decimal(0)
        seen_amort_dates = set()
        for entry in self.amortization:
            if len(entry) != 2:
                raise TermSheetError("amortization entry must be (date, fraction)")
            d, frac = entry
            if not frac.is_finite() or frac <= 0:
                raise TermSheetError("amortization fractions must be finite and > 0")
            if d in seen_amort_dates:
                raise TermSheetError(f"duplicate amortization date {d}")
            seen_amort_dates.add(d)
            total += frac
        if total >= 1:
            raise TermSheetError("amortization before maturity must sum to < 1")
        try:
            get_calendar(self.calendar)
        except ValueError as exc:
            raise TermSheetError(str(exc)) from exc

    @classmethod
    def from_dict(cls, d: dict) -> "TermSheet":
        if not isinstance(d, dict):
            raise TermSheetError("term sheet payload must be a JSON object")
        try:
            raw_freq = d["frequency"]
            if isinstance(raw_freq, bool) or not isinstance(raw_freq, int):
                raise TermSheetError(f"frequency must be an integer in {VALID_FREQ}")
            raw_eom = d.get("eom", False)
            if not isinstance(raw_eom, bool):
                raise TermSheetError("eom must be a boolean")
            cal_spec: str | Calendar = d.get("calendar", "WEEKENDS")
            if "extra_holidays" in d and d["extra_holidays"] is not None:
                base_cal = get_calendar(cal_spec)
                extra = frozenset(date.fromisoformat(x) for x in d["extra_holidays"])
                cal_spec = Calendar(
                    name=f"{base_cal.name}+CUSTOM",
                    fixed_holidays=base_cal.fixed_holidays,
                    extra_holidays=base_cal.extra_holidays | extra,
                )
            step_ups = tuple(
                (date.fromisoformat(x[0]), _parse_decimal(x[1], "step_up rate"))
                for x in d.get("step_ups", [])
            )
            amortization = tuple(
                (date.fromisoformat(x[0]), _parse_decimal(x[1], "amortization fraction"))
                for x in d.get("amortization", [])
            )
            ts = cls(
                isin=d["isin"],
                issue_date=date.fromisoformat(d["issue_date"]),
                maturity_date=date.fromisoformat(d["maturity_date"]),
                coupon_rate=_parse_decimal(d["coupon_rate"], "coupon_rate"),
                frequency=raw_freq,
                day_count=DayCount(d["day_count"]),
                face=_parse_decimal(d.get("face", 100), "face"),
                bdc=BDC(d.get("bdc", "MODIFIED_FOLLOWING")),
                calendar=cal_spec,
                eom=raw_eom,
                step_ups=step_ups,
                amortization=amortization,
            )
        except TermSheetError:
            raise
        except (KeyError, TypeError, ValueError, ArithmeticError, IndexError) as exc:
            raise TermSheetError(f"malformed term sheet: {exc!r}") from exc
        ts.validate()
        return ts


@dataclass(frozen=True)
class Period:
    start: date
    end: date
    ref_start: date          # notional regular-period start (== start for regular periods)
    pay_date: date           # end adjusted by the business-day convention
    rate: Decimal
    outstanding: Decimal     # principal outstanding at ``start``
    coupon: Decimal
    principal: Decimal       # principal repaid at ``end``


def generate_periods(ts: TermSheet) -> tuple:
    """Build coupon periods backward from maturity (short first stub if needed)."""
    ts.validate()
    step = 12 // ts.frequency
    ends = [ts.maturity_date]
    k = 1
    while True:
        d = add_months(ts.maturity_date, -k * step, ts.eom)
        if d <= ts.issue_date:
            break
        ends.append(d)
        k += 1
    ends.reverse()
    bounds = [ts.issue_date] + ends

    amort = {}
    for d, frac in ts.amortization:
        if d not in ends[:-1]:
            raise TermSheetError(f"amortization date {d} is not a coupon date before maturity")
        amort[d] = amort.get(d, Decimal(0)) + frac

    cal = get_calendar(ts.calendar)
    steps = sorted(ts.step_ups)
    first_ref_start = add_months(ts.maturity_date, -len(ends) * step, ts.eom)
    periods = []
    repaid = Decimal(0)
    for idx, (start, end) in enumerate(zip(bounds[:-1], bounds[1:])):
        rate = ts.coupon_rate
        for eff, r in steps:
            if eff <= start:
                rate = r
        ref_start = first_ref_start if idx == 0 else start
        outstanding = ts.face * (1 - repaid)
        frac_paid = amort.get(end, Decimal(0))
        principal = outstanding if end == ts.maturity_date else ts.face * frac_paid
        accr = dcf(ts.day_count, start, end, ref_start, end, ts.frequency)
        periods.append(
            Period(start, end, ref_start, cal.adjust(end, ts.bdc), rate,
                   outstanding, outstanding * rate * accr, principal)
        )
        repaid += frac_paid
    return tuple(periods)
