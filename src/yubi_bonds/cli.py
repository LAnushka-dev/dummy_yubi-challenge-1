"""``python -m yubi_bonds run`` : end-to-end demo on the sample data (< 1 minute)."""
from __future__ import annotations

import argparse
import csv
import json
import os
from datetime import date
from decimal import Decimal
from pathlib import Path

import numpy as np

from . import fast
from .bench import main as bench_main
from .demand import fit_logit_demand, yield_elasticity
from .numeric import round_price
from .pricing import Curve, ReferencePricer
from .schedule import TermSheet
from .synth import random_book, synthetic_orders

def _resolve_data_dir() -> Path:
    if env := os.environ.get("YUBI_DATA"):
        return Path(env)
    cwd_data = Path.cwd() / "data"
    if cwd_data.is_dir():
        return cwd_data
    return Path(__file__).resolve().parents[2] / "data"


DATA = _resolve_data_dir()
OUT = Path(os.environ.get("YUBI_OUT", "out"))


def price_sample():
    raw = json.loads((DATA / "sample_bonds.json").read_text(encoding="utf-8"))
    cj = json.loads((DATA / "curve.json").read_text(encoding="utf-8"))
    curve = Curve(cj["tenors"], cj["zeros"])
    rows = []
    for d in raw:
        ts = TermSheet.from_dict(d)
        settle, ytm = date.fromisoformat(d["settlement_date"]), Decimal(d["ytm"])
        rp = ReferencePricer(ts)
        clean = rp.clean_from_yield(settle, ytm)
        acc = rp.accrued_interest(settle)
        back = rp.yield_from_clean(settle, round_price(clean, 4))  # solve from a *quoted* price
        rk = rp.risk(settle, ytm)
        rows.append({
            "isin": ts.isin, "settle": settle.isoformat(), "ytm_%": f"{ytm * 100:.4f}",
            "clean": round_price(clean, 4), "accrued": round_price(acc, 4),
            "dirty": round_price(clean + acc, 4),
            "ytm_from_quoted_clean_%": f"{back.value * 100:.4f}",
            "mod_dur": round_price(rk.modified, 4), "convexity": round_price(rk.convexity, 3),
            "dv01": round_price(rk.dv01, 5),
            "curve_clean": round_price(rp.clean_from_curve(settle, curve), 4),
        })
    return rows


def run(n_parity: int = 2000, n_bench: int = 10000):
    rows = price_sample()
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "sample_results.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("== 1. Sample bonds (reference engine, Decimal) ==")
    cols = ["isin", "ytm_%", "clean", "accrued", "dirty", "ytm_from_quoted_clean_%", "mod_dur", "dv01", "curve_clean"]
    print(" | ".join(cols))
    for r in rows:
        print(" | ".join(str(r[c]) for c in cols))

    print(f"\n== 2. Reference vs fast engine parity on {n_parity} random bonds ==")
    book = random_book(n_parity)
    batch = fast.compile_batch([(ts, s) for ts, s, _ in book])
    ys = np.array([float(y) for *_, y in book])
    fc = fast.clean_from_yield(batch, ys)
    rc = np.array([float(ReferencePricer(ts).clean_from_yield(s, y)) for ts, s, y in book])
    rel = np.max(np.abs(fc - rc) / np.maximum(np.abs(rc), 1e-12))
    yhat, _, ok = fast.yield_from_clean(batch, fc)
    print(f"max relative price difference : {rel:.3e}")
    print(f"max |yield round-trip error|  : {np.nanmax(np.abs(yhat - ys)):.3e}  (unreachable: {(~ok).sum()})")
    assert rel < 1e-9, "parity violated"

    print(f"\n== 3. Benchmark ({n_bench} random bonds) ==")
    b = bench_main(n_bench, str(OUT / "benchmark.json"))
    print(f"fast price   : {b['fast_price']['bonds_per_sec']:,.0f} bonds/s")
    print(f"fast solve   : {b['fast_yield_solve']['bonds_per_sec']:,.0f} bonds/s")
    print(f"reference p50/p95/p99 price latency (us): "
          f"{b['reference_latency_us']['price_p50']:.0f} / {b['reference_latency_us']['price_p95']:.0f} / "
          f"{b['reference_latency_us']['price_p99']:.0f}")

    print("\n== 4. Price elasticity of demand (synthetic order book) ==")
    p, q = synthetic_orders()
    dem = fit_logit_demand(p, q)
    popt = dem.revenue_maximising_price()
    print(f"fit: k={dem.k:.4f} +/- {dem.k_stderr:.4f}  R2={dem.r2:.4f}")
    print(f"elasticity at 100.0 = {float(dem.elasticity(100.0)):.3f}; revenue-maximising price = {popt:.4f} "
          f"(elasticity there = {float(dem.elasticity(popt)):.4f})")
    r0 = rows[0]
    ye = yield_elasticity(dem, 100.0, float(r0["mod_dur"]), float(r0["ytm_%"]) / 100)
    print(f"yield elasticity of demand for {r0['isin']}: {ye:.3f}")
    print("\nDone. Artifacts in", OUT.resolve())


def main(argv=None):
    ap = argparse.ArgumentParser(prog="yubi_bonds")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("run")
    bp = sub.add_parser("bench")
    bp.add_argument("--n", type=int, default=50000)
    args = ap.parse_args(argv)
    if args.cmd == "bench":
        import pprint
        pprint.pprint(bench_main(args.n, str(OUT / "benchmark_full.json")))
    else:
        run()


if __name__ == "__main__":
    main()
