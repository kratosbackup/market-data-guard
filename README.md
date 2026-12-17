# market-data-guard

![Python](https://img.shields.io/badge/python-3.10%2B-blue?style=flat-square)
![Dependencies](https://img.shields.io/badge/dependencies-zero%20(pure%20stdlib)-brightgreen?style=flat-square)
![Tests](https://img.shields.io/badge/tests-43%20passed-success?style=flat-square)
![Throughput](https://img.shields.io/badge/OTC%20reconcile-2.8M%20fills%2Fsec-informational?style=flat-square)
![License](https://img.shields.io/badge/license-MIT-lightgrey?style=flat-square)

A high-throughput, zero-dependency Python library and CLI for **quantitative market-data integrity validation**, **multi-venue session alignment** (HKEX lunch-break splits, US equity DST transitions, 24x7 crypto feeds), **causal look-ahead bias auditing**, and **institutional OTC quote & T+0 settlement reconciliation**.

> *(Standalone clean-room engineering showcase using deterministic offline synthetic data—no proprietary trading signals, credentials, or live execution hooks.)*

---

## Why This Exists

Production trading desks, backtesters, and OTC operations rarely fail loudly—they fail silently:
- **Rolling windows** leak across overnight closes, **HKEX 12:00–13:00 HKT lunch breaks**, symbol boundaries, or missing-minute outages.
- **Forward return labels** silently bridge session gaps or DST shifts, inflating backtest Sharpe ratios.
- **Global normalization & centered transforms** introduce subtle look-ahead leakage invisible to standard unit tests.
- **Multi-venue crypto & OTC desks** face stale LP quotes, crossed books, oracle basis divergence, adverse RFQ slippage, and T+0 blotter-vs-custodian settlement breaks.

`market-data-guard` catches all of these failure modes deterministically in microseconds with pure Python stdlib and machine-readable JSON audit reports.

---

## System Architecture

```text
  Intraday OHLCV Streams (HKEX / US / Crypto 24x7)          Multi-Venue Quotes & OTC Blotter/Ledger
                      │                                                        │
                      ▼                                                        ▼
  ┌──────────────────────────────────────────┐          ┌─────────────────────────────────────────────┐
  │ [1. sessions.py] Venue Session Calendars │          │ [4. reconcile.py] Quote & Oracle Guard      │
  │  • HKEX morning/afternoon split (HKT)    │          │  • Crossed/locked book & staleness checks   │
  │  • US Equities EST/EDT DST transitions   │          │  • Median consensus mid & basis divergence  │
  │  • 24x7 Crypto UTC continuous alignment  │          │  • RFQ execution slippage & fee arithmetic  │
  └───────────────────┬──────────────────────┘          │  • T+0 blotter-vs-custodian break detection │
                      ▼                                 └──────────────────────┬──────────────────────┘
  ┌──────────────────────────────────────────┐                                 │
  │ [2. validator.py] Structural Bar Guard   │                                 │
  │  • Strict OHLC envelope & monotonicity   │                                 │
  │  • Duplicate, NaN/Inf, & gap detection   │                                 │
  │  • Contiguous segment boundary splitting │                                 │
  └───────────────────┬──────────────────────┘                                 │
                      ▼                                                        │
  ┌──────────────────────────────────────────┐                                 │
  │ [3. causal.py] Causality & Leak Auditor  │                                 │
  │  • Segment-isolated rolling z-scores     │                                 │
  │  • Gap-safe forward return labels        │                                 │
  │  • Future-perturbation & prefix-trunc    │                                 │
  │    invariance proofs across cutoffs      │                                 │
  └───────────────────┬──────────────────────┘                                 │
                      └───────────────────────────┬────────────────────────────┘
                                                  ▼
                      ┌───────────────────────────────────────────────────────┐
                      │ [5. cli.py + benchmark.py] Reproducible Audit CLI     │
                      │  `mdg demo` | `mdg otc-demo` | `mdg bench` | `check`  │
                      └───────────────────────────────────────────────────────┘
```

---

## Failure-Mode Coverage Matrix

| Domain | Fault Code | What It Catches |
|---|---|---|
| **OHLCV Integrity** | `OHLC_ENVELOPE_VIOLATION` | `high < max(open, close)`, `low > min(open, close)`, or non-positive prices |
| **OHLCV Integrity** | `DUPLICATE_TIMESTAMP` / `OUT_OF_ORDER_TIMESTAMP` | Duplicate feed packets or non-monotonic timestamps |
| **Session Alignment** | `OFF_SESSION_BAR` / `INTRADAY_GAP` | Bars inside HKEX 12:00–13:00 lunch break, off-hours, or missing minutes |
| **Causality Proof** | `LOOKAHEAD_VIOLATION` | Any custom feature whose value at `t` changes when bars `> t` are mutated or truncated |
| **Multi-Venue Quotes** | `CROSSED_BOOK` / `STALE_QUOTE` / `FUTURE_CLOCK_SKEW` | Locked/inverted top-of-book, stale LP feeds, or venue clock drift |
| **Multi-Venue Quotes** | `CROSS_VENUE_DIVERGENCE` / `WIDE_SPREAD_BPS` | Venue mid deviating beyond bps threshold from multi-venue median consensus |
| **OTC Execution** | `SLIPPAGE_BREACH_BPS` / `NOTIONAL_MISMATCH` | Adverse RFQ slippage vs reference mid, or fee/notional arithmetic drift |
| **T+0 Settlement** | `LEDGER_BREAK` / `UNMATCHED_FILL` / `ORPHAN_SETTLEMENT` | Custodian/bank settlement breaks, duplicate trade IDs, or missing confirmations |

---

## Performance Benchmarks (Pure Stdlib Python)

Measured offline via `mdg bench --bars 20000 --fills 5000` (single-threaded, zero external packages):

| Pipeline Stage | Batch Size | Elapsed | Throughput | Latency / Item |
|---|---:|---:|---:|---:|
| `validate_bars (crypto_24x7)` | 20,000 bars | 103.24 ms | **~193,700 bars/s** | 5.16 μs |
| `build_causal_features (w=20, h=5)` | 20,000 bars | 92.19 ms | **~216,900 bars/s** | 4.61 μs |
| `reconcile_otc_desk (T+0 blotter+ledger)` | 5,000 fills | 1.77 ms | **~2,823,900 fills/s** | 0.35 μs |

---

## Quickstart (Runs Offline in < 1 Second)

Requires Python 3.10+. Zero third-party runtime dependencies.

```bash
git clone https://github.com/kratosbackup/market-data-guard.git
cd market-data-guard
python -m pip install -e ".[dev]"

# Run full automated test suite (43 unit & CLI tests)
pytest -v

# 1. HKEX intraday session alignment & look-ahead audit demo (spans 12:00-13:00 HKT lunch)
mdg demo --venue hk_equity

# 2. Multi-venue crypto quote & institutional OTC T+0 settlement reconciliation demo
mdg otc-demo

# 3. Deterministic throughput & latency micro-benchmark
mdg bench --bars 20000 --fills 5000
```

### Example CLI Output

```text
=== market-data-guard demo (hk_equity) ===
[clean]  bars=90 valid=90 segments=2 ok=True
[faulty] bars=90 valid=88 segments=5 ok=False issues={'INTRADAY_GAP': 1, 'DUPLICATE_TIMESTAMP': 1, 'OHLC_ENVELOPE_VIOLATION': 1, 'OFF_SESSION_BAR': 1}
[causal] rows=90 segments=2 zscores=82 fwd_labels=84
[audit]  built-in rolling z-score causal=True (Passed asymmetric future-perturbation and prefix-truncation checks across 9 cutoffs (including cutoff 0).)
[trap]   leaky global mean caught=True (Look-ahead leak at index 0 when mutating bars > 0: baseline=-0.38132666666665216, perturbed=-227.67259065277776.)

=== market-data-guard OTC & Multi-Venue Reconciliation Demo ===
[clean]  quotes=8 fills=12 settlements=12 ok=True
[faulty] quotes=8 fills=12 settlements=11 ok=False issues={'STALE_QUOTE': 1, 'CROSS_VENUE_DIVERGENCE': 1, 'SLIPPAGE_BREACH_BPS': 1, 'LEDGER_BREAK': 1, 'UNMATCHED_FILL': 1}
  [ERROR] STALE_QUOTE (venue_alpha:BTC-USD): Quote age 19.00s exceeds max staleness 5.00s.
  [ERROR] CROSS_VENUE_DIVERGENCE (venue_beta:BTC-USD): Venue mid 99710.4582 deviates 120.01 bps from consensus 98527.9776.
  [ERROR] SLIPPAGE_BREACH_BPS (OTC-20261217-0001): Adverse execution slippage 97.13 bps exceeds limit 40.00 bps.
  [ERROR] LEDGER_BREAK (OTC-20261217-0002): Ledger settled 19893.51 vs blotter 19643.51 (break=250.00).
  [ERROR] UNMATCHED_FILL (OTC-20261217-0012): OTC blotter fill missing counterparty settlement confirmation.
```

---

## Programmatic Usage

```python
from market_data_guard import (
    audit_causal_invariance,
    build_causal_features,
    generate_synthetic_bars,
    generate_synthetic_otc_scenario,
    reconcile_otc_desk,
    validate_bars,
)

# 1. HKEX intraday validation & look-ahead audit
bars = generate_synthetic_bars("hk_equity", num_bars=90, seed=7)
report = validate_bars(bars, venue="hk_equity", bar_seconds=60)
assert report.ok and report.segment_count == 2

audit = audit_causal_invariance(
    bars,
    lambda seq: [r.rolling_zscore for r in build_causal_features(seq, "hk_equity", window=5)],
)
assert audit.passed

# 2. Multi-venue crypto quote & OTC T+0 settlement reconciliation
as_of, quotes, fills, settlements = generate_synthetic_otc_scenario(num_fills=12, seed=11)
otc_report = reconcile_otc_desk(quotes, fills, settlements, as_of=as_of)
assert otc_report.ok
```

## Validating a CSV File

```bash
mdg check path/to/intraday_bars.csv --venue us_equity --bar-seconds 60 --json
```

Expected CSV headers: `timestamp,open,high,low,close,volume` (optional `symbol`), with timezone-aware ISO-8601 timestamps (e.g. `2026-06-01T09:30:00+08:00` or `2026-06-01T13:30:00Z`).

## License

MIT
