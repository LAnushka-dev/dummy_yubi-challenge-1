from datetime import date
from decimal import Decimal
from fractions import Fraction

from hypothesis import given, strategies as st

from yubi_bonds.calendars import BDC, Calendar, get_calendar
from yubi_bonds.dateutils import add_months
from yubi_bonds.day_count import DayCount, dcf, days_30_360_us

dates = st.dates(min_value=date(2000, 1, 1), max_value=date(2060, 12, 31))


def test_30_360_us_known_values():
    assert days_30_360_us(date(2007, 1, 15), date(2007, 3, 31)) == 76
    assert days_30_360_us(date(2023, 2, 28), date(2023, 3, 31)) == 30  # Feb EOM -> 30, 31 -> 30
    assert days_30_360_us(date(2024, 2, 29), date(2024, 8, 31)) == 180
    assert days_30_360_us(date(2023, 1, 31), date(2023, 3, 31)) == 60


def test_30e_360_and_act_known_values():
    assert dcf(DayCount.THIRTY_E_360, date(2023, 1, 31), date(2023, 3, 31)) == Decimal(60) / 360
    assert dcf(DayCount.ACT_360, date(2024, 1, 1), date(2025, 1, 1)) == Decimal(366) / 360
    assert dcf(DayCount.ACT_365F, date(2024, 1, 1), date(2025, 1, 1)) == Decimal(366) / 365


def test_act_act_isda_spans_leap_year_exactly():
    got = dcf(DayCount.ACT_ACT_ISDA, date(2023, 7, 1), date(2024, 7, 1))
    want = Fraction(184, 365) + Fraction(182, 366)
    assert abs(Fraction(got) - want) < Fraction(1, 10**25)


def test_act_act_icma_regular_period_is_one_over_freq():
    d = dcf(DayCount.ACT_ACT_ICMA, date(2024, 1, 15), date(2024, 7, 15), date(2024, 1, 15), date(2024, 7, 15), 2)
    assert d == Decimal(1) / 2


@given(dates, st.integers(0, 400), st.integers(0, 400))
def test_actual_conventions_are_additive(d, a, b):
    from datetime import timedelta
    d2, d3 = d + timedelta(days=a), d + timedelta(days=a + b)
    for dc in (DayCount.ACT_360, DayCount.ACT_365F, DayCount.ACT_ACT_ISDA):
        s = dcf(dc, d, d2) + dcf(dc, d2, d3)
        assert abs(s - dcf(dc, d, d3)) < Decimal("1e-20")


def test_add_months_clamps_and_eom():
    assert add_months(date(2024, 1, 31), 1) == date(2024, 2, 29)
    assert add_months(date(2023, 1, 31), 1) == date(2023, 2, 28)
    assert add_months(date(2023, 2, 28), 1, eom=True) == date(2023, 3, 31)
    assert add_months(date(2023, 2, 28), 1, eom=False) == date(2023, 3, 28)
    assert add_months(date(2024, 3, 15), -15) == date(2022, 12, 15)


def test_business_day_conventions():
    cal = get_calendar("WEEKENDS")
    sat = date(2025, 3, 15)
    assert cal.adjust(sat, BDC.FOLLOWING) == date(2025, 3, 17)
    assert cal.adjust(sat, BDC.PRECEDING) == date(2025, 3, 14)
    assert cal.adjust(sat, BDC.UNADJUSTED) == sat
    # Sat 30 Aug 2025 is month end: following -> Sep 1 (crosses month) so modified-following goes back.
    assert cal.adjust(date(2025, 8, 30), BDC.MODIFIED_FOLLOWING) == date(2025, 8, 29)


def test_holiday_chain_rolls_past_consecutive_closures():
    cal = Calendar("X", extra_holidays=frozenset({date(2025, 3, 17), date(2025, 3, 18)}))
    assert cal.adjust(date(2025, 3, 15), BDC.FOLLOWING) == date(2025, 3, 19)
    assert get_calendar("INDIA_FIXED").adjust(date(2025, 8, 15), BDC.FOLLOWING) == date(2025, 8, 18)
