"""Interactive Streamlit UI for the Yubi High-Precision Bond Pricing Engine."""
from __future__ import annotations

import json
import sys
from datetime import date
from decimal import Decimal
from pathlib import Path

import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from yubi_bonds import fast
from yubi_bonds.bench import run_benchmark
from yubi_bonds.calendars import BDC
from yubi_bonds.day_count import DayCount
from yubi_bonds.demand import fit_logit_demand, yield_elasticity
from yubi_bonds.numeric import round_price
from yubi_bonds.pricing import Curve, PricingError, ReferencePricer, SolverError
from yubi_bonds.schedule import TermSheet, TermSheetError

DATA_DIR = ROOT / "data"

st.set_page_config(
    page_title="Yubi High-Precision Bond Pricing Engine",
    page_icon="📈",
    layout="wide",
)


@st.cache_data
def load_samples() -> tuple[list[dict], dict]:
    samples = json.loads((DATA_DIR / "sample_bonds.json").read_text(encoding="utf-8"))
    curve_json = json.loads((DATA_DIR / "curve.json").read_text(encoding="utf-8"))
    return samples, curve_json


def _parse_pairs(raw_text: str, label: str) -> list[list[str]]:
    text = raw_text.strip()
    if not text:
        return []
    parsed = json.loads(text)
    if not isinstance(parsed, list):
        raise ValueError(f"{label} must be a JSON list of [date, value] pairs")
    return parsed


def main() -> None:
    samples, curve_json = load_samples()
    default_curve = Curve(curve_json["tenors"], curve_json["zeros"])

    st.title("Yubi High-Precision Bond Pricing Engine")
    st.caption(
        "Dual-engine fixed-income valuation: 50-digit Decimal reference oracle + "
        "vectorised NumPy engine with continuous parity verification."
    )

    with st.sidebar:
        st.header("Term Sheet & Market Inputs")
        preset_names = [s["isin"] for s in samples] + ["Custom"]
        choice = st.selectbox("Instrument Preset", preset_names, index=0)
        base = next((s for s in samples if s["isin"] == choice), samples[0])
        k_pfx = f"preset_{choice}"

        isin = st.text_input(
            "ISIN",
            value=base["isin"] if choice != "Custom" else "CUSTOM-BOND-01",
            key=f"{k_pfx}_isin",
        )
        issue_date = st.date_input(
            "Issue Date", value=date.fromisoformat(base["issue_date"]), key=f"{k_pfx}_issue"
        )
        maturity_date = st.date_input(
            "Maturity Date", value=date.fromisoformat(base["maturity_date"]), key=f"{k_pfx}_mat"
        )
        settle_date = st.date_input(
            "Settlement Date", value=date.fromisoformat(base["settlement_date"]), key=f"{k_pfx}_settle"
        )

        coupon_pct = st.number_input(
            "Coupon Rate (%)",
            min_value=0.0,
            max_value=50.0,
            value=float(Decimal(base["coupon_rate"]) * 100),
            step=0.05,
            format="%.4f",
            key=f"{k_pfx}_coupon",
        )
        freq_opts = [1, 2, 4, 12]
        frequency = st.selectbox(
            "Coupon Frequency (per year)",
            freq_opts,
            index=freq_opts.index(int(base["frequency"])),
            key=f"{k_pfx}_freq",
        )

        dc_opts = [dc.value for dc in DayCount]
        day_count = st.selectbox(
            "Day Count Convention",
            dc_opts,
            index=dc_opts.index(base["day_count"]),
            key=f"{k_pfx}_dc",
        )

        bdc_opts = [b.value for b in BDC]
        bdc_default = base.get("bdc", "MODIFIED_FOLLOWING")
        bdc = st.selectbox(
            "Business Day Convention",
            bdc_opts,
            index=bdc_opts.index(bdc_default),
            key=f"{k_pfx}_bdc",
        )

        cal_opts = ["WEEKENDS", "INDIA_FIXED"]
        cal_default = base.get("calendar", "WEEKENDS")
        calendar = st.selectbox(
            "Holiday Calendar",
            cal_opts,
            index=cal_opts.index(cal_default) if cal_default in cal_opts else 0,
            key=f"{k_pfx}_cal",
        )
        eom = st.checkbox(
            "End-of-Month (EOM)", value=bool(base.get("eom", False)), key=f"{k_pfx}_eom"
        )

        face = st.number_input(
            "Face Value",
            min_value=1.0,
            value=float(base.get("face", 100)),
            step=100.0,
            key=f"{k_pfx}_face",
        )
        step_ups_raw = st.text_area(
            "Step-Ups JSON [[YYYY-MM-DD, rate]]",
            value=json.dumps(base.get("step_ups", [])),
            height=68,
            key=f"{k_pfx}_stepups",
        )
        amort_raw = st.text_area(
            "Amortization JSON [[YYYY-MM-DD, frac]]",
            value=json.dumps(base.get("amortization", [])),
            height=68,
            key=f"{k_pfx}_amort",
        )

        st.divider()
        pricing_mode = st.radio(
            "Pricing Mode",
            ["From Yield (YTM)", "Solve Yield from Clean Price"],
            key="pricing_mode",
        )
        if pricing_mode == "From Yield (YTM)":
            ytm_pct = st.number_input(
                "Yield to Maturity (YTM %)",
                min_value=-90.0,
                max_value=300.0,
                value=float(Decimal(base["ytm"]) * 100),
                step=0.05,
                format="%.4f",
                key=f"{k_pfx}_ytm",
            )
            quoted_clean_in = None
        else:
            quoted_clean_in = st.number_input(
                "Quoted Clean Price",
                min_value=0.01,
                max_value=1000.0,
                value=100.0,
                step=0.1,
                format="%.4f",
                key=f"{k_pfx}_quoted_clean",
            )
            ytm_pct = None
        spread_bps = st.slider(
            "Zero-Curve Spread (bps)", min_value=-200, max_value=500, value=0, step=5
        )

    try:
        payload = {
            "isin": isin,
            "issue_date": issue_date.isoformat(),
            "maturity_date": maturity_date.isoformat(),
            "coupon_rate": f"{coupon_pct / 100:.8f}",
            "frequency": int(frequency),
            "day_count": day_count,
            "face": f"{face:.6f}",
            "bdc": bdc,
            "calendar": calendar,
            "eom": bool(eom),
            "step_ups": _parse_pairs(step_ups_raw, "step_ups"),
            "amortization": _parse_pairs(amort_raw, "amortization"),
        }
        ts = TermSheet.from_dict(payload)
        rp = ReferencePricer(ts)
        spread_dec = Decimal(spread_bps) / Decimal(10000)

        if pricing_mode == "From Yield (YTM)":
            y_dec = Decimal(f"{ytm_pct / 100:.10f}")
            clean = rp.clean_from_yield(settle_date, y_dec)
            acc = rp.accrued_interest(settle_date)
            dirty = clean + acc
            solved = rp.yield_from_clean(settle_date, round_price(clean, 4))
            ytm_used = y_dec
        else:
            clean_target = Decimal(f"{quoted_clean_in:.8f}")
            solved = rp.yield_from_clean(settle_date, clean_target)
            ytm_used = solved.value
            acc = rp.accrued_interest(settle_date)
            clean = clean_target
            dirty = clean + acc

        rk = rp.risk(settle_date, ytm_used)
        curve_clean = rp.clean_from_curve(settle_date, default_curve, spread_dec)
        curve_dirty = rp.dirty_from_curve(settle_date, default_curve, spread_dec)
    except (TermSheetError, PricingError, SolverError, ValueError, json.JSONDecodeError) as exc:
        st.error(f"Validation / Pricing Error: {exc}")
        return

    tab_val, tab_analytics, tab_bench = st.tabs(
        ["Valuation & Cash Flows", "Curve & Demand Elasticity", "Parity & Live Benchmark"]
    )

    with tab_val:
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Clean Price", f"{round_price(clean, 4)}")
        m2.metric("Dirty Price", f"{round_price(dirty, 4)}")
        m3.metric("Accrued Interest", f"{round_price(acc, 4)}")
        m4.metric("Yield (YTM %)", f"{ytm_used * 100:.4f}%")
        m5.metric("Curve Clean Price", f"{round_price(curve_clean, 4)}", f"Spread {spread_bps:+d} bps")

        r1, r2, r3, r4, r5 = st.columns(5)
        r1.metric("Modified Duration", f"{round_price(rk.modified, 4)} yr")
        r2.metric("Macaulay Duration", f"{round_price(rk.macaulay, 4)} yr")
        r3.metric("Convexity", f"{round_price(rk.convexity, 3)}")
        r4.metric("DV01 (per face)", f"{round_price(rk.dv01, 5)}")
        r5.metric("Round-Trip YTM", f"{solved.value * 100:.4f}%", f"{solved.iterations} iters")

        st.subheader("Cash-Flow Schedule")
        sched_rows = []
        for idx, p in enumerate(rp.periods, start=1):
            sched_rows.append({
                "Period": idx,
                "Start": p.start.isoformat(),
                "End": p.end.isoformat(),
                "Pay Date": p.pay_date.isoformat(),
                "Status": "Settled" if p.end <= settle_date else "Remaining",
                "Rate (%)": float(round_price(p.rate * 100, 4)),
                "Outstanding": float(round_price(p.outstanding, 4)),
                "Coupon": float(round_price(p.coupon, 4)),
                "Principal": float(round_price(p.principal, 4)),
                "Total CF": float(round_price(p.coupon + p.principal, 4)),
            })
        st.dataframe(sched_rows, width="stretch", hide_index=True)

        rem_rows = [r for r in sched_rows if r["Status"] == "Remaining"]
        if rem_rows:
            st.subheader("Remaining Cash Flows (Coupon vs Principal)")
            st.bar_chart(rem_rows, x="Pay Date", y=["Coupon", "Principal"])

    with tab_analytics:
        col_left, col_right = st.columns(2)
        with col_left:
            st.subheader("Price–Yield Convexity Profile (Fast Engine)")
            y_grid = np.linspace(0.01, 0.20, 60)
            batch_grid = fast.compile_batch([(ts, settle_date)] * y_grid.size)
            p_grid = fast.clean_from_yield(batch_grid, y_grid)
            st.line_chart(
                {"Yield (%)": (y_grid * 100).tolist(), "Clean Price": p_grid.tolist()},
                x="Yield (%)",
                y="Clean Price",
            )

            st.subheader("Zero Curve & Spread Summary")
            st.write(
                f"Curve Dirty Price: **{round_price(curve_dirty, 4)}** | "
                f"Curve Clean Price: **{round_price(curve_clean, 4)}**"
            )
            st.line_chart(
                {
                    "Tenor (Years)": [float(t) for t in default_curve.tenors],
                    "Zero Rate (%)": [float(z) * 100 for z in default_curve.zeros],
                },
                x="Tenor (Years)",
                y="Zero Rate (%)",
            )

        with col_right:
            st.subheader("Price Elasticity of Demand (Logit Order Book)")
            dc1, dc2, dc3 = st.columns(3)
            k_true = dc1.slider("Slope k", 0.10, 1.50, 0.60, 0.05)
            p_mid = dc2.slider("Midpoint Price", 60.0, 140.0, 100.0, 1.0)
            n_orders = dc3.slider("Orders", 20, 200, 40, 10)
            rng = np.random.default_rng(7)
            p_obs = rng.uniform(p_mid - 10.0, p_mid + 10.0, n_orders)
            z_obs = k_true * (p_mid - p_obs) + rng.normal(0.0, 0.15, n_orders)
            q_obs = 1.0 / (1.0 + np.exp(-z_obs))
            dem = fit_logit_demand(p_obs, q_obs)
            p_opt = dem.revenue_maximising_price()
            p_cur = float(clean)
            eps_p = float(dem.elasticity(p_cur))
            eps_y = yield_elasticity(dem, p_cur, float(rk.modified), float(ytm_used))

            e1, e2, e3 = st.columns(3)
            e1.metric("Fitted k", f"{dem.k:.4f} ± {dem.k_stderr:.4f}", f"R² = {dem.r2:.4f}")
            e2.metric("Revenue-Max Price P*", f"{p_opt:.2f}", f"ε(P*) = {float(dem.elasticity(p_opt)):.3f}")
            e3.metric("Yield Elasticity ε_y", f"{eps_y:.3f}", f"ε_P({p_cur:.2f}) = {eps_p:.3f}")

            p_curve = np.linspace(max(1.0, p_opt - 25.0), p_opt + 25.0, 80)
            q_curve = dem.fill(p_curve)
            rev_curve = p_curve * q_curve
            st.line_chart(
                {
                    "Price": p_curve.tolist(),
                    "Expected Fill (%)": (q_curve * 100).tolist(),
                    "Expected Revenue": rev_curve.tolist(),
                },
                x="Price",
                y=["Expected Fill (%)", "Expected Revenue"],
            )

    with tab_bench:
        st.subheader("Live Reference vs Fast Engine Verification")
        n_bench = st.slider(
            "Synthetic Bond Book Size", min_value=500, max_value=20000, value=2000, step=500
        )
        if st.button("Run Parity & Throughput Benchmark", type="primary"):
            with st.spinner(
                f"Compiling and benchmarking {n_bench:,} synthetic mixed-convention bonds..."
            ):
                res = run_benchmark(n=n_bench, ref_sample=min(300, n_bench), repeats=3)

            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Max Rel Price Error", f"{res['parity_max_rel_price_error']:.3e}")
            b2.metric("Fast Price Throughput", f"{res['fast_price']['bonds_per_sec']:,.0f} /s")
            b3.metric("Fast Solve Throughput", f"{res['fast_yield_solve']['bonds_per_sec']:,.0f} /s")
            b4.metric("Kernel Speed-Up vs Decimal", f"{res['speedup_price_vs_reference']:,.0f}×")
            st.json(res)


if __name__ == "__main__":
    main()
