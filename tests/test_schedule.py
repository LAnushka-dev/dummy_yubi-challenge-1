from datetime import date, timedelta
from decimal import Decimal

import pytest
from hypothesis import given, strategies as st

from yubi_bonds.calendars import BDC, Calendar, register_calendar
from yubi_bonds.day_count import DayCount
from yubi_bonds.schedule import TermSheet, TermSheetError, generate_periods
from conftest import make


def test_regular_schedule_tiles_and_counts():
    ps = generate_periods(make(freq=2))
    assert len(ps) == 20
    assert ps[0].start == date(2020, 1, 15) and ps[-1].end == date(2030, 1, 15)
    assert all(a.end == b.start for a, b in zip(ps, ps[1:]))
    assert all(p.coupon == Decimal("3") for p in ps)  # 100 * 6% * 1/2 under 30/360


def test_short_first_stub():
    ps = generate_periods(make(freq=2, issue=date(2020, 3, 1), maturity=date(2022, 1, 15)))
    assert ps[0].start == date(2020, 3, 1) and ps[0].end == date(2020, 7, 15)
    assert ps[0].ref_start == date(2020, 1, 15)
    assert ps[0].coupon < Decimal("3")


def test_eom_rule_keeps_month_end():
    ps = generate_periods(make(freq=12, issue=date(2023, 1, 31), maturity=date(2023, 7, 31), eom=True))
    assert [p.end for p in ps] == [date(2023, m, d) for m, d in [(2, 28), (3, 31), (4, 30), (5, 31), (6, 30), (7, 31)]]


def test_principal_conserved_with_amortization():
    ts = make(freq=2, amortization=((date(2025, 1, 15), Decimal("0.3")), (date(2027, 7, 15), Decimal("0.2"))))
    ps = generate_periods(ts)
    assert sum(p.principal for p in ps) == Decimal(100)
    assert ps[0].outstanding == Decimal(100) and ps[-1].outstanding == Decimal(50)


def test_step_up_changes_rate_from_effective_date():
    ts = make(freq=2, step_ups=((date(2025, 1, 15), Decimal("0.08")),))
    ps = generate_periods(ts)
    assert ps[0].rate == Decimal("0.06") and ps[-1].rate == Decimal("0.08")


def test_payment_dates_follow_business_day_rule():
    ps = generate_periods(make(freq=4, issue=date(2024, 1, 1), maturity=date(2025, 1, 1), bdc=BDC.FOLLOWING))
    assert all(p.pay_date.weekday() < 5 for p in ps)


@pytest.mark.parametrize("kw", [
    dict(freq=3), dict(maturity=date(2019, 1, 1)), dict(coupon="-0.01"),
    dict(amortization=((date(2025, 1, 16), Decimal("0.1")),)),          # not a coupon date
    dict(amortization=((date(2025, 1, 15), Decimal("1")),)),            # repays everything early
    dict(step_ups=((date(2031, 1, 1), Decimal("0.07")),)),              # after maturity
    dict(calendar="MARS"),
])
def test_invalid_term_sheets_rejected(kw):
    with pytest.raises(TermSheetError):
        generate_periods(make(**kw))


def test_from_dict_rejects_malformed():
    with pytest.raises(TermSheetError):
        TermSheet.from_dict({"isin": "x"})
    with pytest.raises(TermSheetError):
        TermSheet.from_dict({"isin": "x", "issue_date": "nope", "maturity_date": "2030-01-01",
                             "coupon_rate": "0.05", "frequency": 2, "day_count": "30/360"})
    base = {"isin": "X1", "issue_date": "2024-01-15", "maturity_date": "2026-01-15",
            "coupon_rate": "0.05", "frequency": 2, "day_count": "30/360"}
    for bad in [
        {**base, "isin": "   "},
        {**base, "frequency": True},
        {**base, "frequency": 2.5},
        {**base, "eom": "false"},
        {**base, "coupon_rate": "NaN"},
        {**base, "step_ups": [["2025-01-15", "0.06"], ["2025-01-15", "0.07"]]},
        {**base, "amortization": [["2025-01-15", "0.2"], ["2025-01-15", "0.2"]]},
    ]:
        with pytest.raises(TermSheetError):
            TermSheet.from_dict(bad)


def test_ref_start_equals_start_on_regular_periods_without_eom():
    ps = generate_periods(make(freq=12, issue=date(2024, 1, 31), maturity=date(2024, 5, 31), eom=False))
    assert all(p.ref_start == p.start for p in ps[1:])
    ps_full = generate_periods(make(freq=12, issue=date(2024, 2, 29), maturity=date(2024, 5, 31), eom=False))
    assert all(p.ref_start == p.start for p in ps_full)


@given(
    st.dates(min_value=date(2010, 1, 1), max_value=date(2030, 12, 31)),
    st.integers(32, 3650),
    st.sampled_from([1, 2, 4, 12]),
    st.booleans(),
)
def test_schedule_invariants_property(issue, span_days, freq, eom):
    ts = make(issue=issue, maturity=issue + timedelta(days=span_days), freq=freq, eom=eom)
    ps = generate_periods(ts)
    assert ps[0].start == ts.issue_date and ps[-1].end == ts.maturity_date
    assert all(a.end == b.start for a, b in zip(ps, ps[1:]))
    assert all(p.ref_start == p.start for p in ps[1:])
    assert sum(p.principal for p in ps) == ts.face


def test_custom_calendar_and_extra_holidays():
    ts = TermSheet.from_dict({
        "isin": "CUST1", "issue_date": "2025-01-01", "maturity_date": "2025-07-01",
        "coupon_rate": "0.08", "frequency": 2, "day_count": "ACT/365F",
        "bdc": "FOLLOWING", "extra_holidays": ["2025-07-01"],
    })
    assert generate_periods(ts)[-1].pay_date == date(2025, 7, 2)
    cal = register_calendar(Calendar("TEST_CAL", extra_holidays=frozenset({date(2025, 7, 1)})))
    assert generate_periods(make(issue=date(2025, 1, 1), maturity=date(2025, 7, 1),
                                 bdc=BDC.FOLLOWING, calendar=cal.name))[-1].pay_date == date(2025, 7, 2)
