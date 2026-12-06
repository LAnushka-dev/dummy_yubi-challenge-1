"""Reference (Decimal) vs fast (float64/NumPy) engine on seeded random books."""
from datetime import date
from decimal import Decimal

import numpy as np

from yubi_bonds import fast
from yubi_bonds.pricing import Curve, ReferencePricer
from yubi_bonds.synth import random_book

BOOK = random_book(400, seed=11)
ITEMS = [(t, s) for t, s, _ in BOOK]
YS = np.array([float(y) for *_, y in BOOK])
BATCH = fast.compile_batch(ITEMS)


def test_price_parity():
    ref = np.array([float(ReferencePricer(t).clean_from_yield(s, y)) for t, s, y in BOOK])
    got = fast.clean_from_yield(BATCH, YS)
    assert np.max(np.abs(got - ref) / np.maximum(np.abs(ref), 1e-9)) < 1e-9


def test_yield_solver_parity_and_roundtrip():
    clean = fast.clean_from_yield(BATCH, YS)
    y_hat, _, ok = fast.yield_from_clean(BATCH, clean)
    assert ok.all()
    assert np.max(np.abs(y_hat - YS)) < 1e-9
    for i in range(0, 400, 40):  # exact solver agrees with fast solver
        t, s, _ = BOOK[i]
        ref = ReferencePricer(t).yield_from_clean(s, Decimal(float(clean[i])).quantize(Decimal("1e-12")))
        assert abs(float(ref.value) - y_hat[i]) < 1e-9


def test_risk_parity():
    mac, mod, conv, dv01 = fast.risk(BATCH, YS)
    for i in range(0, 400, 25):
        t, s, y = BOOK[i]
        r = ReferencePricer(t).risk(s, y)
        assert abs(float(r.modified) - mod[i]) < 1e-9 * max(1, mod[i])
        assert abs(float(r.convexity) - conv[i]) < 1e-8 * max(1, conv[i])
        assert abs(float(r.dv01) - dv01[i]) < 1e-9


def test_curve_parity():
    curve = Curve([0.5, 1, 3, 10], ["0.065", "0.067", "0.070", "0.073"])
    got_dirty = fast.dirty_from_curve(BATCH, curve, 0.0125)
    got_clean = fast.clean_from_curve(BATCH, curve, 0.0125)
    for i in range(0, 400, 20):
        t, s, _ = BOOK[i]
        rp = ReferencePricer(t)
        ref_d = float(rp.dirty_from_curve(s, curve, Decimal("0.0125")))
        ref_c = float(rp.clean_from_curve(s, curve, Decimal("0.0125")))
        assert abs(ref_d - got_dirty[i]) < 1e-9 * max(1, abs(ref_d))
        assert abs(ref_c - got_clean[i]) < 1e-9 * max(1, abs(ref_c))


def test_fast_exact_guess_nan_and_empty_batch():
    empty = fast.compile_batch([])
    assert fast.clean_from_yield(empty, np.empty(0)).size == 0
    y_e, _, ok_e = fast.yield_from_clean(empty, np.empty(0))
    assert y_e.size == 0 and ok_e.size == 0

    y_exact = np.full(BATCH.n, 0.08)
    clean_exact = fast.clean_from_yield(BATCH, y_exact)
    clean_with_nan = clean_exact.copy()
    clean_with_nan[0] = np.nan
    y_hat, _, ok = fast.yield_from_clean(BATCH, clean_with_nan)
    assert not ok[0] and np.isnan(y_hat[0])
    assert ok[1:].all()
    assert np.max(np.abs(y_hat[1:] - 0.08)) < 1e-12


def test_unreachable_prices_flagged_not_wrong():
    y, _, ok = fast.yield_from_clean(BATCH, np.full(BATCH.n, -1e6))
    assert (~ok).all() and np.isnan(y).all()


def test_fast_engine_deterministic():
    a = fast.clean_from_yield(BATCH, YS)
    b = fast.clean_from_yield(fast.compile_batch(ITEMS), YS)
    assert a.tobytes() == b.tobytes()


def test_book_generator_reproducible():
    assert [str(x[2]) for x in random_book(50, 3)] == [str(x[2]) for x in random_book(50, 3)]
    assert random_book(5, 3)[2][0] == random_book(5, 3)[2][0]
