"""Edge cases, the sample-data pipeline and the one-command runner's contract."""
import json
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from yubi_bonds import cli
from yubi_bonds.day_count import DayCount
from yubi_bonds.pricing import ReferencePricer
from yubi_bonds.schedule import TermSheet
from conftest import make

DATA = Path(__file__).resolve().parents[1] / "data"


def test_all_sample_term_sheets_parse_and_roundtrip():
    for d in json.loads((DATA / "sample_bonds.json").read_text()):
        ts = TermSheet.from_dict(d)
        rp = ReferencePricer(ts)
        s, y = date.fromisoformat(d["settlement_date"]), Decimal(d["ytm"])
        clean = rp.clean_from_yield(s, y)
        assert abs(rp.yield_from_clean(s, clean).value - y) < Decimal("1e-15")


def test_month_end_leap_day_maturity():
    ts = make(freq=12, issue=date(2023, 8, 31), maturity=date(2024, 2, 29), eom=True)
    rp = ReferencePricer(ts)
    assert rp.periods[-1].end == date(2024, 2, 29)
    assert rp.accrued_interest(date(2024, 2, 28)) > 0


def test_very_long_maturity_and_tiny_coupon():
    ts = make(coupon="0.0001", freq=1, issue=date(2020, 1, 15), maturity=date(2100, 1, 15))
    assert ReferencePricer(ts).clean_from_yield(date(2021, 3, 3), Decimal("0.07")) > 0


def test_dated_after_maturity_business_day_roll_never_creates_negative_time():
    from yubi_bonds.calendars import BDC
    ts = make(freq=12, bdc=BDC.PRECEDING, issue=date(2024, 1, 1), maturity=date(2024, 6, 1))
    from yubi_bonds import fast
    b = fast.compile_batch([(ts, date(2024, 3, 2))])
    assert (b.t >= 0).all()


def test_cli_pipeline_end_to_end(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "OUT", tmp_path)
    cli.run(n_parity=150, n_bench=300)
    out = capsys.readouterr().out
    assert "parity" in out.lower() and "elasticity" in out.lower()
    assert (tmp_path / "sample_results.csv").exists()
    assert json.loads((tmp_path / "benchmark.json").read_text(encoding="utf-8"))["parity_max_rel_price_error"] < 1e-9


def test_cross_platform_run_entrypoint(tmp_path, monkeypatch):
    import run as root_run
    orig_run = cli.run
    monkeypatch.setattr(cli, "OUT", tmp_path)
    monkeypatch.setattr(cli, "run", lambda: orig_run(n_parity=50, n_bench=100))
    assert root_run.main(["run"]) == 0
    assert (tmp_path / "sample_results.csv").exists()
