from __future__ import annotations

from datetime import datetime, timedelta, timezone

from market_data_guard.benchmark import run_benchmark
from market_data_guard.cli import main
from market_data_guard.reconcile import (
    LedgerSettlement,
    OtcFill,
    VenueQuote,
    generate_synthetic_otc_scenario,
    reconcile_otc_desk,
)


def test_clean_otc_scenario_passes() -> None:
    as_of, quotes, fills, settlements = generate_synthetic_otc_scenario(num_fills=10, seed=3, inject_faults=False)
    report = reconcile_otc_desk(quotes, fills, settlements, as_of=as_of)
    assert report.ok
    assert report.quotes_checked == len(quotes)
    assert report.fills_checked == 10
    assert report.settlements_checked == 10
    assert report.issues == ()


def test_fault_injected_otc_scenario_detects_all_breaks() -> None:
    as_of, quotes, fills, settlements = generate_synthetic_otc_scenario(num_fills=10, seed=3, inject_faults=True)
    report = reconcile_otc_desk(quotes, fills, settlements, as_of=as_of)
    assert not report.ok
    codes = set(report.counts_by_code())
    assert {"STALE_QUOTE", "CROSS_VENUE_DIVERGENCE", "SLIPPAGE_BREACH_BPS", "LEDGER_BREAK", "UNMATCHED_FILL"}.issubset(
        codes
    )


def test_crossed_book_and_duplicate_trade_and_orphan_settlement() -> None:
    as_of = datetime(2026, 12, 17, 6, 0, 0, tzinfo=timezone.utc)
    quotes = [
        VenueQuote("venue_a", "BTC-USD", as_of - timedelta(seconds=1), bid=100_010.0, ask=100_000.0),
    ]
    f1 = OtcFill("T-1", "BTC-USD", "BUY", 1.0, 100_000.0, 0.0, 100_000.0, as_of - timedelta(seconds=10))
    f2 = OtcFill("T-1", "BTC-USD", "BUY", 1.0, 100_000.0, 0.0, 100_000.0, as_of - timedelta(seconds=9))
    settlements = [
        LedgerSettlement("T-1", 100_000.0, "USD", as_of - timedelta(seconds=5)),
        LedgerSettlement("T-ORPHAN", 50_000.0, "USD", as_of - timedelta(seconds=4)),
    ]
    report = reconcile_otc_desk(quotes, [f1, f2], settlements, as_of=as_of)
    codes = set(report.counts_by_code())
    assert "CROSSED_BOOK" in codes
    assert "DUPLICATE_TRADE_ID" in codes
    assert "ORPHAN_SETTLEMENT" in codes


def test_benchmark_and_cli_subcommands(capsys) -> None:
    metrics = run_benchmark(num_bars=500, num_otc_fills=100, seed=5)
    assert len(metrics) == 3
    assert all(m.throughput_per_sec > 0 for m in metrics)

    assert main(["otc-demo", "--json"]) == 0
    out_otc = capsys.readouterr().out
    assert "CROSS_VENUE_DIVERGENCE" in out_otc

    assert main(["bench", "--bars", "400", "--fills", "80"]) == 0
    out_bench = capsys.readouterr().out
    assert "validate_bars" in out_bench
