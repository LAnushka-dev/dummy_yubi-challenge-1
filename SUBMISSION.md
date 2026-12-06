# Problem 1 – High-Precision Bond Pricing Engine
**Candidate Name:** Anushka Londhe | **Institution & Roll:** VIT | 23BAI10445 | **GitHub:** https://github.com/LAnushka-dev/yubi-challenge-1  | **Target Commit:** 682bd00652a21e392d84019f27e833ab44485ae0

## 1. Problem Definition
Price fixed-income instruments deterministically at high throughput from term sheets (coupon, frequency, day count, business-day rules, EOM, stubs, step-ups, amortisation) and market data (quoted yield or zero curve). Outputs: clean/dirty price, accrued interest, yield-from-price solver, risk metrics (duration, convexity, DV01), and price elasticity of demand.

## 2. Solution Approach with Use Case
1. Trader supplies a JSON term sheet and settlement date.
2. Engine validates and builds the schedule, then prices from yield, prices off a zero curve (+ spread), or solves yield from quoted clean price.
3. Risk and demand elasticity compute alongside pricing; invalid inputs raise `TermSheetError` / `PricingError` and are never silently mis-priced.

**Trade-offs.** Dual-engine architecture: a 50-digit `Decimal` *reference* oracle plus a vectorised NumPy *fast* engine continuously parity-checked against it. Schedule construction stays shared in Python, so compile dominates end-to-end batch time.

## 3. UI
Cross-platform CLI (`python run.py`, `docker run`, `make run`, or `yubi-bonds run`) prints pricing tables, parity verification, benchmarks, and demand elasticity, writing CSV/JSON to `out/`. An interactive Streamlit dashboard (`streamlit_app.py`) provides live term-sheet pricing, cash-flow schedules, price-yield/elasticity charts, and on-demand parity benchmarking.
Live app: https://yubi-challenge-1-nzccg3ca4otpwsyqblmjxj.streamlit.app/
Screenshots of the dashboard:
<img width="1533" height="826" alt="Screenshot 2026-12-06 121104" src="https://github.com/user-attachments/assets/f4f38db5-eb75-4128-aab0-93f7de6f8688" />
<img width="1535" height="832" alt="Screenshot 2026-12-06 121139" src="https://github.com/user-attachments/assets/526251bd-c121-49d1-b9e1-f5ed25f77a13" />
<img width="1532" height="820" alt="Screenshot 2026-12-06 121208" src="https://github.com/user-attachments/assets/998c4ada-0a93-44e7-8976-eaddd9dcb824" />

## 4. System Architecture & Technical Approach
Street-convention yield: `dirty = sum CF_j * (1 + y/f)^-(d0 + j)`, `d0 = ACT(settle, next_coupon) / ACT(ref_start, next_coupon)`; `clean = dirty - accrued` (bond day count). Curve pricing uses ACT/365 to adjusted pay dates with annually compounded zeros, linear interpolation, and flat extrapolation.
- **Schedule:** Built backward from maturity (short first stub) with `eom` and BDC (`WEEKENDS`, `INDIA_FIXED`, or custom `Calendar`/`extra_holidays`). Amortisation validates against interior coupon dates; step-ups validate in `[issue_date, maturity_date)` without duplicates.
- **Solvers:** Safeguarded Newton with bracket + bisection fallback guarantees convergence; unreachable prices raise `SolverError` (fast: `NaN`, `ok=False`).
- **Fast Engine:** Flat CSR arrays (`idx, cf, e, t`) with `np.bincount`, `np.exp(-e * np.log1p(y/f))` discounting, and factored `1/(f+y)` derivative/convexity sums.
- **Elasticity:** Fill `q(P) = sigmoid(a - kP)` via mean-centered OLS on `logit(q)`; `eps_P = -kP(1 - q)`, revenue optimum solves `eps_P = -1`, yield elasticity `eps_y = eps_P * (-D_mod * y)` uses engine duration.

## 5. Invariants, Concurrency & Edge Conditions
Verified invariants: par bond = 100 on coupon dates; price strictly decreasing in yield; yield-price round-trip `< 1e-15` (ref) / `< 1e-12` (fast); zero-coupon and annuity closed forms; `ref_start == start` for regular periods; `dirty = clean + accrued`; principal sums to face; analytic risk matches finite differences; bit-identical determinism; fast-vs-ref error `< 1e-9`.
Edge cases: leap days, EOM and 31st-without-EOM, consecutive holidays, short stubs, boundary settlements, yields `-2%..300%`, deep discounts, unreachable/NaN prices. Stateless design is thread-safe.

## 6. Empirical Benchmarks
Environment: 12-CPU AMD64 (Windows 11), Python 3.12.4, NumPy 2.5.4; 50,000 seeded bonds (`seed=20240607`, 990,204 cash flows, all conventions mixed):
| Metric | Result |
|---|---|
| Fast price | 1.55 M bonds/s (0.032 s) |
| Fast risk | 805 k bonds/s (0.062 s) |
| Fast yield solve (7 iters) | 126 k bonds/s (0.397 s) |
| Schedule compile | 438 µs/bond (21.9 s) |
| Reference price p50/p95/p99 | 1.74 / 13.4 / 20.7 ms |
| Reference solve p50/p95/p99 | 27.8 / 217 / 307 ms |
| Max relative error, fast vs ref | 4.21e-16 |
| Max yield round-trip error | 5.63e-14 |

Kernel speed-up is `5,536x`; end-to-end including compile is `~2.2 k bonds/s` on synthetic seeded data.

## 7. Trade-Off Analysis & Scalability Limits
Float64 vectorisation trades ~15th-digit precision (`4.21e-16`) for `5,536x` speedup. Shared schedules ensure single-source conventions, cross-checked via independent closed-form and property tests.Unmodelled: options, floating coupons, lunar calendars.
At 10x scale (500k bonds), Python schedule compile (~219 s) bottlenecks vs pricing (~0.32 s). Remediation: hash-cached schedules, multiprocess compile pools, or Rust/Cython schedule generation while keeping `Decimal` as a sampled audit oracle.

## 8. AI Assistance Audit Log
Tools: Claude (Anthropic) and Gemini (Google Antigravity) for scaffolding, hardening, and test expansion.
- **Newton bracket & exact-guess bug:** Strict bounds (`lo < y < hi`) caused a `0.535` yield error on exact initial guesses, plus `err == 0` overwrite risk in `fast.py`. Fixed via non-strict bounds and exact-hit preservation.
- **Regular `ref_start` drift:** Without EOM on 31st maturities, `add_months(end, -step)` shifted `2024-04-30 -> 2024-03-30` instead of `2024-03-31`, skewing `ACT/ACT ICMA`. Fixed by setting `ref_start = start` after period 0 and stepping period 0 from `maturity_date`.
- **`monthrange` overhead:** `calendar.monthrange` enums took ~45% of compile time; replaced with O(1) lookup.
