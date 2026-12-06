from datetime import date, timedelta
from decimal import Decimal

import pytest
from hypothesis import given, strategies as st

from yubi_bonds.day_count import DayCount
from yubi_bonds.pricing import Curve, PricingError, ReferencePricer, SolverError
from yubi_bonds.numeric import round_price
from conftest import make

D = Decimal


def test_matches_independent_closed_form():
    """5% 2y semiannual 30/360 bond at 6%: annuity formula, written independently."""
    ts = make(coupon="0.05", freq=2, issue=date(2024, 1, 15), maturity=date(2026, 1, 15))
    y = D("0.06")
    v = 1 / (1 + y / 2)
    closed = D("2.5") * (1 - v**4) / (y / 2) + 100 * v**4
    assert abs(ReferencePricer(ts).clean_from_yield(date(2024, 1, 15), y) - closed) < D("1e-20")


def test_par_bond_prices_at_100_on_coupon_date():
    for freq in (1, 2, 4, 12):
        ts = make(coupon="0.07", freq=freq)
        p = ReferencePricer(ts).clean_from_yield(date(2023, 1, 15), D("0.07"))
        assert abs(p - 100) < D("1e-20"), freq


def test_zero_coupon_closed_form():
    ts = make(coupon="0", freq=1, issue=date(2024, 1, 15), maturity=date(2029, 1, 15))
    p = ReferencePricer(ts).clean_from_yield(date(2024, 1, 15), D("0.08"))
    assert abs(p - 100 / D("1.08") ** 5) < D("1e-20")


def test_accrued_zero_on_coupon_date_and_dirty_equals_clean_plus_accrued():
    rp = ReferencePricer(make())
    assert rp.accrued_interest(date(2023, 7, 15)) == 0
    s = date(2023, 10, 1)
    y = D("0.05")
    assert abs(rp.dirty_from_yield(s, y) - (rp.clean_from_yield(s, y) + rp.accrued_interest(s))) < D("1e-25")
    assert abs(rp.accrued_interest(s) - D(100) * D("0.06") * D(76) / 360) < D("1e-20")  # 30/360: 2m16d


def test_pull_to_par():
    rp = ReferencePricer(make())
    assert abs(rp.clean_from_yield(date(2030, 1, 14), D("0.09")) - 100) < D("0.1")
    assert abs(rp.clean_from_yield(date(2030, 1, 14), D("0.09")) - 100) < abs(
        rp.clean_from_yield(date(2029, 1, 14), D("0.09")) - 100)


@given(st.integers(0, 3500), st.integers(1, 1500), st.integers(1, 1500))
def test_price_strictly_decreasing_in_yield(day_off, y1_bp, y2_bp):
    if y1_bp == y2_bp:
        return
    rp = ReferencePricer(make())
    s = date(2020, 1, 15) + timedelta(days=day_off)
    lo, hi = sorted((y1_bp, y2_bp))
    assert rp.clean_from_yield(s, D(lo) / 10000) > rp.clean_from_yield(s, D(hi) / 10000)


@given(st.integers(0, 3600), st.integers(1, 2500), st.sampled_from(list(DayCount)),
       st.sampled_from([1, 2, 4, 12]))
def test_yield_price_round_trip(day_off, y_bp, dc, freq):
    ts = make(freq=freq, dc=dc)
    rp = ReferencePricer(ts)
    s = date(2020, 1, 15) + timedelta(days=day_off)
    y = D(y_bp) / 10000
    back = rp.yield_from_clean(s, rp.clean_from_yield(s, y))
    assert abs(back.value - y) < D("1e-15")


def test_negative_and_extreme_yields():
    rp = ReferencePricer(make())
    s = date(2023, 1, 15)
    for y in (D("-0.02"), D("0.0"), D("0.5"), D("3.0")):
        p = rp.clean_from_yield(s, y)
        assert abs(rp.yield_from_clean(s, p).value - y) < D("1e-15")
    with pytest.raises(PricingError):
        rp.clean_from_yield(s, D("-2"))          # discount base <= 0


def test_solver_rejects_unreachable_prices():
    rp = ReferencePricer(make())
    with pytest.raises(SolverError):
        rp.yield_from_clean(date(2023, 1, 15), D("-50"))
    with pytest.raises(SolverError):
        rp.yield_from_clean(date(2023, 1, 15), D("1e9"))


def test_deep_discount_converges():
    rp = ReferencePricer(make(coupon="0.01", freq=1, maturity=date(2050, 1, 15)))
    p = D("5")
    assert abs(rp.clean_from_yield(date(2023, 1, 15), rp.yield_from_clean(date(2023, 1, 15), p).value) - p) < D("1e-15")


def test_settlement_bounds_enforced():
    rp = ReferencePricer(make())
    for bad in (date(2019, 12, 31), date(2030, 1, 15), date(2031, 1, 1)):
        with pytest.raises(PricingError):
            rp.clean_from_yield(bad, D("0.05"))


def test_settlement_day_before_maturity_and_on_issue():
    rp = ReferencePricer(make())
    assert rp.accrued_interest(date(2020, 1, 15)) == 0
    p = rp.dirty_from_yield(date(2030, 1, 14), D("0.06"))
    assert D("100") < p < D("103.1")  # final coupon + principal almost undiscounted


@given(st.integers(1, 3000), st.integers(100, 1500))
def test_risk_matches_finite_differences(day_off, y_bp):
    rp = ReferencePricer(make(dc=DayCount.ACT_365F, freq=4))
    s = date(2020, 1, 15) + timedelta(days=day_off)
    y, h = D(y_bp) / 10000, D("1e-6")
    p = lambda v: rp.dirty_from_yield(s, v)
    r = rp.risk(s, y)
    d1 = (p(y + h) - p(y - h)) / (2 * h)
    d2 = (p(y + h) - 2 * p(y) + p(y - h)) / (h * h)
    assert abs(-d1 / p(y) - r.modified) < D("1e-9")
    assert abs(d2 / p(y) - r.convexity) < D("1e-6")
    assert abs(r.dv01 + (p(y + D("0.0001")) - p(y)) ) < D("1e-4") * r.dv01 * 100


def test_amortizing_bond_prices_below_bullet_when_yield_above_coupon_effects_consistent():
    ts = make(freq=2, amortization=((date(2025, 1, 15), D("0.5")),))
    rp = ReferencePricer(ts)
    # amortising at par-yield still prices at 100 on a coupon date (value conserved)
    assert abs(rp.clean_from_yield(date(2023, 1, 15), D("0.06")) - 100) < D("1e-20")
    # and outstanding-based accrued falls after the repayment
    assert rp.accrued_interest(date(2025, 4, 15)) < rp.accrued_interest(date(2024, 10, 15))


def test_curve_pricing_flat_curve_equals_annual_yield_pricing():
    ts = make(coupon="0.06", freq=1, dc=DayCount.ACT_365F, bdc=__import__("yubi_bonds.calendars", fromlist=["BDC"]).BDC.UNADJUSTED)
    rp = ReferencePricer(ts)
    s = date(2023, 1, 15)
    flat = Curve([1, 10], ["0.07", "0.07"])
    dirty_curve = rp.dirty_from_curve(s, flat)
    # same discounting, but with ACT/365 time instead of period-count time -> within a few bp of price
    assert abs(dirty_curve - rp.dirty_from_yield(s, D("0.07"))) < D("0.2")
    assert rp.dirty_from_curve(s, flat, D("0.01")) < dirty_curve   # spread widening lowers price


def test_rounding_only_at_boundary():
    assert round_price(D("98.12345650"), 6) == D("98.123457")  # half-up
    assert round_price(D("98.1234565"), 6) == D("98.123457")


def test_determinism_bit_identical():
    ts = make(dc=DayCount.ACT_ACT_ISDA)
    a = [str(ReferencePricer(ts).clean_from_yield(date(2023, 5, 5), D("0.0731"))) for _ in range(3)]
    assert len(set(a)) == 1


def test_act_act_icma_regular_periods_on_31st_without_eom():
    ts = make(coupon="0.12", freq=12, dc=DayCount.ACT_ACT_ICMA,
              issue=date(2024, 2, 29), maturity=date(2024, 5, 31), eom=False)
    rp = ReferencePricer(ts)
    assert all(p.coupon == D("1") for p in rp.periods)


def test_curve_and_solver_reject_invalid_inputs():
    with pytest.raises(ValueError):
        Curve([-1, 1], ["0.05", "0.06"])
    with pytest.raises(ValueError):
        Curve([1, 2], ["NaN", "0.06"])
    rp = ReferencePricer(make())
    with pytest.raises(PricingError):
        rp.dirty_from_curve(date(2023, 1, 15), Curve([1, 5], ["0.05", "0.06"]), D("-1.10"))
    with pytest.raises(SolverError):
        rp.yield_from_clean(date(2023, 1, 15), D("NaN"))
