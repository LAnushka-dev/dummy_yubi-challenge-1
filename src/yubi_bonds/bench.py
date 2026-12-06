"""Benchmarks: reference-engine latency percentiles and fast-engine throughput."""
from __future__ import annotations

import json
import os
import platform
import statistics
import time
from decimal import Decimal

import numpy as np

from . import fast
from .pricing import ReferencePricer
from .synth import random_book


def _pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q / 100 * (len(xs) - 1))))]


def run_benchmark(n: int = 20000, ref_sample: int = 300, seed: int = 20240607, repeats: int = 5) -> dict:
    book = random_book(n, seed)
    items = [(ts, s) for ts, s, _ in book]
    ys = np.array([float(y) for *_, y in book])

    t0 = time.perf_counter()
    batch = fast.compile_batch(items)
    t_compile = time.perf_counter() - t0

    def best(fn):
        ts_ = []
        for _ in range(repeats):
            t = time.perf_counter()
            out = fn()
            ts_.append(time.perf_counter() - t)
        return min(ts_), out

    t_price, clean = best(lambda: fast.clean_from_yield(batch, ys))
    t_solve, (y_hat, iters, ok) = best(lambda: fast.yield_from_clean(batch, clean))
    t_risk, _ = best(lambda: fast.risk(batch, ys))
    solve_err = float(np.nanmax(np.abs(y_hat - ys)))

    lat_p, lat_s, max_rel = [], [], 0.0
    for (ts, s, y), i in zip(book[:ref_sample], range(ref_sample)):
        rp = ReferencePricer(ts)
        t = time.perf_counter()
        c = rp.clean_from_yield(s, y)
        lat_p.append((time.perf_counter() - t) * 1e6)
        t = time.perf_counter()
        rp.yield_from_clean(s, c)
        lat_s.append((time.perf_counter() - t) * 1e6)
        max_rel = max(max_rel, abs(float(c) - float(clean[i])) / max(abs(float(c)), 1e-12))
    ref_mean_us = statistics.mean(lat_p)

    return {
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "machine": platform.machine(), "cpus": os.cpu_count(),
                        "bonds": n, "seed": seed, "flat_cashflows": int(batch.cf.size)},
        "compile_total_s": t_compile,
        "compile_us_per_bond": t_compile / n * 1e6,
        "fast_price": {"seconds": t_price, "bonds_per_sec": n / t_price},
        "fast_yield_solve": {"seconds": t_solve, "bonds_per_sec": n / t_solve,
                             "iterations": iters, "unreachable": int((~ok).sum()),
                             "max_abs_yield_roundtrip_err": solve_err},
        "fast_risk": {"seconds": t_risk, "bonds_per_sec": n / t_risk},
        "reference_latency_us": {
            "price_p50": _pct(lat_p, 50), "price_p95": _pct(lat_p, 95), "price_p99": _pct(lat_p, 99),
            "solve_p50": _pct(lat_s, 50), "solve_p95": _pct(lat_s, 95), "solve_p99": _pct(lat_s, 99)},
        "speedup_price_vs_reference": ref_mean_us / (t_price / n * 1e6),
        "parity_max_rel_price_error": max_rel,
    }


def main(n: int = 20000, out: str | None = None) -> dict:
    res = run_benchmark(n)
    if out:
        out_path = os.path.abspath(out)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=2)
    return res
