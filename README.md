# Yubi Challenge – Problem 1: High-Precision Bond Pricing Engine

Deterministic bond pricing with an exact `Decimal` reference engine and a vectorised NumPy engine
that is continuously checked against it. See `SUBMISSION.md` for the write-up.

## One command (cross-platform)
```bash
# 1. Containerised (Windows, macOS, Linux — builds & runs end-to-end in ~30 s)
docker build -t yubi-bonds:1.0.0 . && docker run --rm yubi-bonds:1.0.0

# 2. Pure Python (Windows, macOS, Linux — no Make or PYTHONPATH needed)
python run.py           # end-to-end sample pricing, parity, benchmark, elasticity
python run.py test      # full automated test suite (pytest + Hypothesis)

# 3. Interactive Streamlit UI (local)
pip install -r requirements.txt && streamlit run streamlit_app.py

# 4. Unix Make shortcuts
make run                # docker build + run
make test               # full automated suite inside the container
make local              # same pipeline without Docker
```
Outputs go to `out/` (`sample_results.csv`, `benchmark.json`). You can also install the package locally (`pip install -e .`) and invoke `yubi-bonds run`.

## Live Streamlit Deployment
- **Live App:** `https://yubi-challenge-1-nzccg3ca4otpwsyqblmjxj.streamlit.app/` *(deploy from GitHub on [share.streamlit.io](https://share.streamlit.io) targeting `streamlit_app.py`; dependencies are pinned in `requirements.txt`)*

## Live User Interface Screen Shots
<img width="1533" height="826" alt="Screenshot 2026-12-06 121104" src="https://github.com/user-attachments/assets/f4f38db5-eb75-4128-aab0-93f7de6f8688" />
<img width="1535" height="832" alt="Screenshot 2026-12-06 121139" src="https://github.com/user-attachments/assets/526251bd-c121-49d1-b9e1-f5ed25f77a13" />
<img width="1532" height="820" alt="Screenshot 2026-12-06 121208" src="https://github.com/user-attachments/assets/998c4ada-0a93-44e7-8976-eaddd9dcb824" />

## Execution flow
```
data/sample_bonds.json ──► TermSheet.from_dict (validation)
                         └► schedule.generate_periods   (stubs, EOM, step-ups, amortisation, BDC)
                              ├► pricing.ReferencePricer  (Decimal: price, accrued, yield solver, risk, curve)
                              └► fast.compile_batch ► NumPy kernels (price, solver, risk, curve)
parity check (reference vs fast)  ► benchmark  ► demand.py (price elasticity of demand)
```

## Layout
| Path | Purpose |
|---|---|
| `src/yubi_bonds/day_count.py` | 30/360 US, 30E/360, ACT/360, ACT/365F, ACT/ACT ISDA & ICMA |
| `src/yubi_bonds/calendars.py` | Business-day calendars; Following / Modified Following / Preceding |
| `src/yubi_bonds/schedule.py` | Term sheet model + validation + cash-flow schedule |
| `src/yubi_bonds/pricing.py` | Exact reference engine |
| `src/yubi_bonds/fast.py` | Vectorised engine |
| `src/yubi_bonds/demand.py` | Logistic demand fit, elasticity, revenue-maximising price |
| `src/yubi_bonds/synth.py` | Seeded synthetic bonds / orders (no hard-coded results) |
| `streamlit_app.py` | Interactive Streamlit UI (valuation, schedule, elasticity, live parity) |
| `tests/` | Unit, edge-case, property-based (Hypothesis), invariant and parity tests |

## Term sheet JSON
Fields: `isin, issue_date, maturity_date, coupon_rate, frequency (1|2|4|12), day_count, bdc, calendar,
eom, step_ups [[date, rate]], amortization [[coupon_date, fraction_of_face]], extra_holidays [date]`,
plus `settlement_date`, `ytm` for the demo.

## Conventions and limits
Yield is nominal annual, compounded at the coupon frequency; prices are per 100 face; rounding happens only at
reporting. The built-in `INDIA_FIXED` calendar holds fixed-date national holidays only; plug in an official
list via `Calendar(extra_holidays=...)` (registered with `register_calendar` or passed directly to `TermSheet`)
or via `extra_holidays` in JSON. Call/put options and floating coupons are not modelled.
