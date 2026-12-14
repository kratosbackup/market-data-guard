# market-data-guard

## Purpose

Standalone, clean-room Python library and CLI for intraday OHLCV integrity validation, exchange-session alignment (HKEX morning/afternoon lunch-break splits, US equity DST transitions, 24x7 crypto), and look-ahead bias auditing using deterministic synthetic data.

## Layout

- `src/market_data_guard/models.py`: Immutable `Bar`, `Issue`, and `IntegrityReport` dataclasses.
- `src/market_data_guard/sessions.py`: Timezone-aware venue session definitions (`hk_equity`, `us_equity`, `crypto_24x7`).
- `src/market_data_guard/validator.py`: OHLC envelope, timestamp monotonicity/uniqueness, off-session, gap, and extreme-jump validation plus `split_contiguous_segments`.
- `src/market_data_guard/causal.py`: Segment-isolated causal rolling features, gap-safe forward return labels, and future-perturbation causality audit (`audit_causal_invariance`).
- `src/market_data_guard/synthetic.py`: Deterministic offline synthetic OHLCV generator with optional fault injection.
- `src/market_data_guard/cli.py`: `mdg` CLI (`demo` and `check` subcommands) and CSV loader.
- `tests/`: Offline `pytest` test suite covering sessions, validation, causality, and CLI behavior.
- `README.md`: Public GitHub overview and quickstart for human readers.

## Commands

Run from the repository root (Python 3.10+, zero third-party runtime dependencies):

```sh
PYTHONPATH=src python -m pytest -v
PYTHONPATH=src python -m market_data_guard demo --venue hk_equity
PYTHONPATH=src python -m market_data_guard demo --venue hk_equity --json
```

## Scope and Maintenance

- Public standalone repository using synthetic/public-format OHLCV fixtures only.
- Keep commits, fixtures, and documentation free of credentials, personal contact details, local filesystem paths, or proprietary trading logic.
- After code changes, run `pytest` and the CLI smoke demo, and keep `README.md` and `AGENTS.md` in sync.
