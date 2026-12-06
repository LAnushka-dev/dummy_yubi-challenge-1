import numpy as np
import pytest

from yubi_bonds.demand import fit_logit_demand, yield_elasticity
from yubi_bonds.synth import synthetic_orders


def test_fit_recovers_known_parameters():
    p, q = synthetic_orders(n=400, seed=1, a=60.0, k=0.6, noise=0.1)
    d = fit_logit_demand(p, q)
    assert abs(d.k - 0.6) < 4 * d.k_stderr + 1e-3
    assert d.r2 > 0.95


def test_revenue_optimum_has_unit_elasticity_and_beats_grid():
    p, q = synthetic_orders()
    d = fit_logit_demand(p, q)
    p_opt = d.revenue_maximising_price()
    assert abs(float(d.elasticity(p_opt)) + 1.0) < 1e-9
    grid = np.linspace(50, 150, 20001)
    assert abs(grid[np.argmax(grid * d.fill(grid))] - p_opt) < 0.02


def test_elasticity_sign_and_yield_link():
    p, q = synthetic_orders()
    d = fit_logit_demand(p, q)
    assert float(d.elasticity(100.0)) < 0
    assert yield_elasticity(d, 100.0, 3.0, 0.09) > 0
    assert d.volume_change(100.0, 101.0) < 0


def test_rejects_degenerate_data():
    with pytest.raises(ValueError):
        fit_logit_demand([100, 100, 100], [0.5, 0.5, 0.5])
    with pytest.raises(ValueError):
        fit_logit_demand([90, 100, 110], [0.1, 0.5, 0.9])   # upward sloping
    with pytest.raises(ValueError):
        fit_logit_demand([90, 100, 110], [0.9, -0.1, 0.1])  # invalid fill fraction
    with pytest.raises(ValueError):
        fit_logit_demand([90, 100], [0.9, 0.5, 0.1])        # length mismatch
    with pytest.raises(ValueError):
        fit_logit_demand([90, np.nan, 110], [0.9, 0.5, 0.1])


def test_centered_ols_stable_at_large_price_offset():
    p = np.array([1e6 + 1.0, 1e6 + 2.0, 1e6 + 3.0, 1e6 + 4.0])
    q = 1.0 / (1.0 + np.exp(-(0.5 - 0.8 * (p - 1e6 - 2.5))))
    d = fit_logit_demand(p, q)
    assert abs(d.k - 0.8) < 1e-9
