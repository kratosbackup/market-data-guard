import math
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from market_data_guard import Bar, generate_synthetic_bars, split_contiguous_segments, validate_bars


def _make_bar(ts: datetime, o=100.0, h=101.0, l=99.0, c=100.5, v=1000.0, symbol="DEMO") -> Bar:
    return Bar(timestamp=ts, open=o, high=h, low=l, close=c, volume=v, symbol=symbol)


def test_clean_synthetic_streams_pass_all_venues():
    for venue in ("hk_equity", "us_equity", "crypto_24x7"):
        bars = generate_synthetic_bars(venue, num_bars=90, seed=11, inject_faults=False)
        report = validate_bars(bars, venue)
        assert report.ok is True
        assert report.total_bars == 90
        assert report.valid_bars == 90
        assert report.issues == ()


def test_empty_input_reports_error():
    report = validate_bars([], "hk_equity")
    assert report.ok is False
    assert report.counts_by_code()["EMPTY_INPUT"] == 1


def test_hk_equity_clean_stream_splits_at_lunch_break():
    bars = generate_synthetic_bars("hk_equity", num_bars=90, seed=7, inject_faults=False)
    segments = split_contiguous_segments(bars, "hk_equity")
    assert len(segments) == 2
    assert len(segments[0]) == 45
    assert len(segments[1]) == 45


def test_fault_injected_hk_stream_flags_all_expected_codes():
    bars = generate_synthetic_bars("hk_equity", num_bars=90, seed=7, inject_faults=True)
    report = validate_bars(bars, "hk_equity")
    assert report.ok is False
    codes = report.counts_by_code()
    assert codes["DUPLICATE_TIMESTAMP"] == 1
    assert codes["OHLC_ENVELOPE_VIOLATION"] == 1
    assert codes["INTRADAY_GAP"] == 1
    assert codes["OFF_SESSION_BAR"] == 1


def test_mixed_symbol_stream_flagged_and_segments_isolated():
    tz = timezone.utc
    t0 = datetime(2026, 6, 1, 10, 0, tzinfo=tz)
    bars = [
        _make_bar(t0, c=100.0, symbol="AAA"),
        _make_bar(t0 + timedelta(minutes=1), c=101.0, symbol="AAA"),
        _make_bar(t0 + timedelta(minutes=2), o=500.0, h=501.0, l=499.0, c=500.0, symbol="BBB"),
        _make_bar(t0 + timedelta(minutes=3), o=500.0, h=502.0, l=499.0, c=501.0, symbol="BBB"),
    ]
    report = validate_bars(bars, "crypto_24x7")
    assert report.ok is False
    assert report.counts_by_code()["MIXED_SYMBOL_STREAM"] == 1
    assert "EXTREME_PRICE_JUMP" not in report.counts_by_code()

    segments = split_contiguous_segments(bars, "crypto_24x7")
    assert len(segments) == 2
    assert all(b.symbol == "AAA" for b in segments[0])
    assert all(b.symbol == "BBB" for b in segments[1])


def test_invalid_price_resets_jump_baseline():
    tz = timezone.utc
    t0 = datetime(2026, 6, 1, 10, 0, tzinfo=tz)
    bars = [
        _make_bar(t0, o=100.0, h=101.0, l=99.0, c=100.0),
        _make_bar(t0 + timedelta(minutes=1), o=0.0, h=1.0, l=0.0, c=0.0),
        _make_bar(t0 + timedelta(minutes=2), o=150.0, h=151.0, l=149.0, c=150.0),
    ]
    report = validate_bars(bars, "crypto_24x7", max_single_bar_return=0.20)
    assert report.ok is False
    assert report.counts_by_code()["INVALID_PRICE"] == 1
    assert "EXTREME_PRICE_JUMP" not in report.counts_by_code()


def test_misaligned_61s_spacing_distinguished_from_missing_bars():
    tz = timezone.utc
    t0 = datetime(2026, 6, 1, 10, 0, tzinfo=tz)
    bars = [_make_bar(t0), _make_bar(t0 + timedelta(seconds=61))]
    report = validate_bars(bars, "crypto_24x7", bar_seconds=60)
    assert report.counts_by_code()["MISALIGNED_SPACING"] == 1
    assert "INTRADAY_GAP" not in report.counts_by_code()


def test_naive_timestamp_reported_as_error():
    bars = [_make_bar(datetime(2026, 6, 1, 10, 0))]
    report = validate_bars(bars, "hk_equity")
    assert not report.ok
    assert report.counts_by_code()["NAIVE_TIMESTAMP"] == 1


def test_non_monotonic_and_duplicate_timestamps():
    tz = ZoneInfo("Asia/Hong_Kong")
    t0 = datetime(2026, 6, 1, 10, 0, tzinfo=tz)
    t1 = t0 + timedelta(minutes=1)
    t2 = t0 + timedelta(minutes=2)
    bars = [_make_bar(t0), _make_bar(t2), _make_bar(t1), _make_bar(t2)]
    report = validate_bars(bars, "hk_equity")
    assert not report.ok
    codes = report.counts_by_code()
    assert codes["NON_MONOTONIC_TIMESTAMP"] == 1
    assert codes["DUPLICATE_TIMESTAMP"] == 1


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"o": 100.0, "h": 99.5, "l": 99.0, "c": 100.2},
        {"o": 100.0, "h": 101.0, "l": 100.5, "c": 100.2},
        {"o": 100.0, "h": 98.0, "l": 99.0, "c": 98.5},
    ],
)
def test_ohlc_envelope_violations(bad_kwargs):
    tz = timezone.utc
    bars = [_make_bar(datetime(2026, 6, 1, 10, 0, tzinfo=tz), **bad_kwargs)]
    report = validate_bars(bars, "crypto_24x7")
    assert not report.ok
    assert report.counts_by_code()["OHLC_ENVELOPE_VIOLATION"] == 1


@pytest.mark.parametrize("bad_price", [0.0, -5.0, math.nan, math.inf])
def test_invalid_prices_rejected(bad_price):
    tz = timezone.utc
    bars = [_make_bar(datetime(2026, 6, 1, 10, 0, tzinfo=tz), c=bad_price)]
    report = validate_bars(bars, "crypto_24x7")
    assert not report.ok
    assert report.counts_by_code()["INVALID_PRICE"] == 1


def test_negative_or_nan_volume_rejected():
    tz = timezone.utc
    t0 = datetime(2026, 6, 1, 10, 0, tzinfo=tz)
    bars = [
        _make_bar(t0, v=-1.0),
        _make_bar(t0 + timedelta(minutes=1), v=math.nan),
    ]
    report = validate_bars(bars, "crypto_24x7")
    assert not report.ok
    assert report.counts_by_code()["INVALID_VOLUME"] == 2


def test_extreme_single_bar_jump_warning():
    tz = timezone.utc
    t0 = datetime(2026, 6, 1, 10, 0, tzinfo=tz)
    bars = [
        _make_bar(t0, o=100.0, h=100.5, l=99.5, c=100.0),
        _make_bar(t0 + timedelta(minutes=1), o=100.0, h=140.0, l=100.0, c=135.0),
    ]
    report = validate_bars(bars, "crypto_24x7", max_single_bar_return=0.20)
    assert report.ok is True
    assert report.counts_by_code()["EXTREME_PRICE_JUMP"] == 1


def test_crypto_continuous_across_utc_midnight_stays_one_segment():
    t0 = datetime(2026, 6, 1, 23, 58, tzinfo=timezone.utc)
    bars = [_make_bar(t0 + timedelta(minutes=i)) for i in range(5)]
    segments = split_contiguous_segments(bars, "crypto_24x7")
    assert len(segments) == 1
    assert len(segments[0]) == 5


def test_invalid_parameters_raise():
    with pytest.raises(ValueError):
        validate_bars([], "hk_equity", bar_seconds=0)
    with pytest.raises(ValueError):
        validate_bars([], "hk_equity", max_single_bar_return=-0.1)
    with pytest.raises(ValueError):
        split_contiguous_segments([], "hk_equity", bar_seconds=-5)
    with pytest.raises(ValueError):
        generate_synthetic_bars("hk_equity", bar_seconds=0)
    with pytest.raises(ValueError):
        generate_synthetic_bars("hk_equity", bar_seconds=-60)
    with pytest.raises(ValueError):
        generate_synthetic_bars("hk_equity", num_bars=-1)
