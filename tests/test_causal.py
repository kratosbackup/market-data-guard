from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from market_data_guard import (
    Bar,
    audit_causal_invariance,
    build_causal_features,
    generate_synthetic_bars,
)


def _bar(ts: datetime, close: float, symbol: str = "DEMO") -> Bar:
    return Bar(timestamp=ts, open=close, high=close * 1.001, low=close * 0.999, close=close, volume=1000.0, symbol=symbol)


def test_rolling_window_and_forward_labels_do_not_cross_hkex_lunch_break():
    hkt = ZoneInfo("Asia/Hong_Kong")
    morning = [_bar(datetime(2026, 6, 1, 11, 50, tzinfo=hkt) + timedelta(minutes=i), 100.0 + i) for i in range(10)]
    afternoon = [_bar(datetime(2026, 6, 1, 13, 0, tzinfo=hkt) + timedelta(minutes=i), 120.0 + i) for i in range(10)]
    rows = build_causal_features(morning + afternoon, "hk_equity", window=5, forward_horizon=3)

    assert len(rows) == 20
    seg0 = [r for r in rows if r.segment_id == 0]
    seg1 = [r for r in rows if r.segment_id == 1]
    assert len(seg0) == 10 and len(seg1) == 10
    assert all(r.forward_return is None for r in seg0[-3:])
    assert seg0[-4].forward_return is not None
    assert seg1[0].log_return is None
    assert all(r.rolling_mean is None and r.rolling_zscore is None for r in seg1[:4])
    assert seg1[4].rolling_mean == pytest.approx(122.0)


def test_cross_symbol_stream_never_mixes_returns_or_windows():
    tz = timezone.utc
    t0 = datetime(2026, 6, 1, 10, 0, tzinfo=tz)
    sym_a = [_bar(t0 + timedelta(minutes=i), 100.0 + i, symbol="AAA") for i in range(5)]
    sym_b = [_bar(t0 + timedelta(minutes=5 + i), 500.0 + i, symbol="BBB") for i in range(5)]
    rows = build_causal_features(sym_a + sym_b, "crypto_24x7", window=3, forward_horizon=2)

    seg_a = [r for r in rows if r.symbol == "AAA"]
    seg_b = [r for r in rows if r.symbol == "BBB"]
    assert seg_a[-1].forward_return is None
    assert seg_a[-2].forward_return is None
    assert seg_b[0].log_return is None
    assert seg_b[0].rolling_mean is None
    assert seg_b[1].rolling_mean is None
    assert seg_b[2].rolling_mean == pytest.approx(501.0)


def test_invalid_zero_price_bar_excluded_without_math_domain_error():
    tz = timezone.utc
    t0 = datetime(2026, 6, 1, 10, 0, tzinfo=tz)
    bars = [
        _bar(t0, 100.0),
        Bar(timestamp=t0 + timedelta(minutes=1), open=0.0, high=1.0, low=0.0, close=0.0, volume=100.0),
        _bar(t0 + timedelta(minutes=2), 102.0),
    ]
    rows = build_causal_features(bars, "crypto_24x7", window=2, forward_horizon=1)
    assert len(rows) == 2
    assert all(r.log_return is None for r in rows)


def test_missing_minute_gap_resets_rolling_window_and_blocks_forward_label():
    tz = timezone.utc
    t0 = datetime(2026, 6, 1, 10, 0, tzinfo=tz)
    part_a = [_bar(t0 + timedelta(minutes=i), 100.0 + i) for i in range(6)]
    part_b = [_bar(t0 + timedelta(minutes=9 + i), 200.0 + i) for i in range(6)]
    rows = build_causal_features(part_a + part_b, "crypto_24x7", window=4, forward_horizon=2)

    seg_a = [r for r in rows if r.segment_id == 0]
    seg_b = [r for r in rows if r.segment_id == 1]
    assert len(seg_a) == 6 and len(seg_b) == 6
    assert seg_a[-1].forward_return is None
    assert seg_a[-2].forward_return is None
    assert seg_b[0].log_return is None
    assert all(r.rolling_mean is None for r in seg_b[:3])


def test_built_in_causal_features_pass_future_perturbation_and_prefix_audit():
    for venue in ("hk_equity", "us_equity", "crypto_24x7"):
        bars = generate_synthetic_bars(venue, num_bars=60, seed=19, inject_faults=False)
        res_mean = audit_causal_invariance(
            bars,
            lambda seq: [r.rolling_mean for r in build_causal_features(seq, venue, window=5, forward_horizon=3)],
        )
        res_z = audit_causal_invariance(
            bars,
            lambda seq: [r.rolling_zscore for r in build_causal_features(seq, venue, window=5, forward_horizon=3)],
        )
        assert res_mean.passed is True
        assert res_z.passed is True


def test_audit_catches_index_0_lookahead_and_reports_exact_checked_count():
    bars = generate_synthetic_bars("crypto_24x7", num_bars=40, seed=7, inject_faults=False)

    def leak_only_at_zero(seq):
        out = [b.close for b in seq]
        if len(seq) > 1:
            out[0] = seq[1].close
        return out

    res = audit_causal_invariance(bars, leak_only_at_zero)
    assert res.passed is False
    assert res.first_violation_cutoff == 0
    assert res.first_violation_index == 0
    assert res.checked_cutoffs == 1


def test_audit_catches_scale_invariant_next_bar_close_over_open_ratio_leak():
    bars = generate_synthetic_bars("crypto_24x7", num_bars=40, seed=9, inject_faults=False)

    def leaky_next_bar_ratio(seq):
        return [
            (seq[i + 1].close / seq[i + 1].open) if i + 1 < len(seq) else None
            for i in range(len(seq))
        ]

    res = audit_causal_invariance(bars, leaky_next_bar_ratio, check_prefix_truncation=False)
    assert res.passed is False
    assert res.first_violation_cutoff == 0
    assert res.first_violation_index == 0
    assert res.checked_cutoffs == 1


def test_audit_catches_leaky_centered_window():
    bars = generate_synthetic_bars("crypto_24x7", num_bars=40, seed=3, inject_faults=False)

    def leaky_centered_mean(seq):
        closes = [b.close for b in seq]
        out = []
        for i in range(len(closes)):
            if 0 < i < len(closes) - 1:
                out.append((closes[i - 1] + closes[i] + closes[i + 1]) / 3.0)
            else:
                out.append(None)
        return out

    res = audit_causal_invariance(bars, leaky_centered_mean)
    assert res.passed is False
    assert res.first_violation_index is not None
    assert "Look-ahead leak" in res.detail


def test_audit_catches_leaky_global_normalization():
    bars = generate_synthetic_bars("us_equity", num_bars=40, seed=5, inject_faults=False)

    def leaky_global_demeaned(seq):
        closes = [b.close for b in seq]
        avg = sum(closes) / len(closes)
        return [c - avg for c in closes]

    res = audit_causal_invariance(bars, leaky_global_demeaned)
    assert res.passed is False
    assert res.first_violation_index == 0
    assert res.checked_cutoffs == 1


def test_invalid_feature_parameters_raise():
    bars = generate_synthetic_bars("crypto_24x7", num_bars=10, seed=1)
    with pytest.raises(ValueError, match="window"):
        build_causal_features(bars, "crypto_24x7", window=1)
    with pytest.raises(ValueError, match="forward_horizon"):
        build_causal_features(bars, "crypto_24x7", forward_horizon=0)
    with pytest.raises(ValueError, match="at least 3 bars"):
        audit_causal_invariance(bars[:2], lambda seq: [b.close for b in seq])
