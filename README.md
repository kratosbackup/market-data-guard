# market-data-guard

A lightweight, zero-dependency Python library and CLI for **intraday OHLCV integrity validation**, **exchange-session alignment** (including HKEX morning/afternoon lunch-break splits, US equity DST transitions, and 24x7 crypto streams), and **look-ahead bias auditing** in quantitative research pipelines.

> *(Note: this repository is a standalone, clean-room engineering showcase using deterministic offline synthetic data—no proprietary trading signals, broker credentials, or live execution code.)*

## Why This Exists

Backtests and intraday ML pipelines rarely fail loudly—they fail silently:
- **Row-count rolling windows** accidentally span overnight market closes, **HKEX 12:00–13:00 HKT lunch breaks**, symbol boundaries, or missing-minute outages.
- **Forward return labels** leak across session breaks or gaps.
- **Naive timestamps** drift across US Daylight Saving Time (EST/EDT) transitions.
- **Global normalization or centered/ratio-based future peeks** introduce subtle look-ahead leakage that inflates simulated Sharpe ratios.

`market-data-guard` catches those common failure modes deterministically before data reaches a model or backtester. *(Built-in session calendars enforce weekday and regular trading-hour boundaries including DST; exchange-specific public holidays and unscheduled halts require an external holiday calendar.)*

## Architecture

```text
OHLCV Stream (CSV / Bar sequence)
   │
   ▼
[1. sessions.py]     Timezone-aware venue calendars (hk_equity / us_equity / crypto_24x7)
   │
   ▼
[2. validator.py]    Strict OHLC envelope, symbol consistency, monotonicity, duplicate & gap checks
   │                 -> split_contiguous_segments() breaks at symbol switches, closes, lunch breaks & gaps
   ▼
[3. causal.py]       Segment-isolated rolling features & gap-safe forward return labels
   │                 -> audit_causal_invariance() runs asymmetric future-perturbation + prefix-truncation checks
   ▼
[4. cli.py]          Offline reproducible CLI (`mdg demo`, `mdg check <file.csv>`) with sanitized error reporting
```

## Quickstart (Runs Offline in < 1 Second)

Requires Python 3.10+. No third-party runtime dependencies.

```bash
git clone <repository-url> market-data-guard
cd market-data-guard
python -m pip install -e ".[dev]"

# Run the full test suite
pytest -v

# Run the offline deterministic HKEX demo (spans the 12:00-13:00 HKT lunch break)
mdg demo --venue hk_equity
```

### Example Output

```text
=== market-data-guard demo (hk_equity) ===
[clean]  bars=90 valid=90 segments=2 ok=True
[faulty] bars=90 valid=88 segments=5 ok=False issues={'INTRADAY_GAP': 1, 'DUPLICATE_TIMESTAMP': 1, 'OHLC_ENVELOPE_VIOLATION': 1, 'OFF_SESSION_BAR': 1}
[causal] rows=90 segments=2 zscores=82 fwd_labels=84
[audit]  built-in rolling z-score causal=True (Passed asymmetric future-perturbation and prefix-truncation checks across 9 cutoffs (including cutoff 0).)
[trap]   leaky global mean caught=True (Look-ahead leak at index 0 when mutating bars > 0: baseline=-0.38132666666665216, perturbed=-227.67259065277776.)
```

## Programmatic Usage

```python
from market_data_guard import (
    audit_causal_invariance,
    build_causal_features,
    generate_synthetic_bars,
    validate_bars,
)

# 1. Generate synthetic HKEX 1-minute bars spanning 11:15-13:44 HKT (across lunch break)
bars = generate_synthetic_bars("hk_equity", num_bars=90, seed=7)

# 2. Validate structural integrity & session alignment
report = validate_bars(bars, venue="hk_equity", bar_seconds=60)
assert report.ok
assert report.segment_count == 2  # morning + afternoon segments

# 3. Build strictly causal rolling features & gap-safe forward return labels
rows = build_causal_features(bars, venue="hk_equity", window=5, forward_horizon=3)

# 4. Audit a custom feature function against future-perturbation & prefix-truncation leaks
audit = audit_causal_invariance(
    bars,
    lambda seq: [r.rolling_zscore for r in build_causal_features(seq, "hk_equity", window=5)],
)
assert audit.passed
```

## Validating a CSV File

```bash
mdg check path/to/intraday_bars.csv --venue us_equity --bar-seconds 60 --json
```

Expected CSV headers: `timestamp,open,high,low,close,volume` (optional `symbol`), with timezone-aware ISO-8601 timestamps (e.g. `2026-06-01T09:30:00+08:00` or `2026-06-01T13:30:00Z`).

## License

MIT
