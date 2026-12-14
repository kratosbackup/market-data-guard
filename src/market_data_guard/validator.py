from __future__ import annotations

import math
from collections.abc import Sequence

from .models import Bar, IntegrityReport, Issue
from .sessions import VenueSpec, get_venue


def _is_finite_positive(value: float) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0.0


def _is_finite_non_negative(value: float) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0.0


def _bar_prices_valid(bar: Bar) -> bool:
    if not all(_is_finite_positive(p) for p in (bar.open, bar.high, bar.low, bar.close)):
        return False
    max_oc = max(bar.open, bar.close)
    min_oc = min(bar.open, bar.close)
    return not (bar.high < max_oc or bar.low > min_oc or bar.high < bar.low)


def split_contiguous_segments(
    bars: Sequence[Bar],
    venue: VenueSpec | str,
    *,
    bar_seconds: int = 60,
) -> list[list[Bar]]:
    """Split a bar stream into contiguous, gap-free, single-symbol, single-session segments.

    A new segment begins whenever:
    - the instrument symbol changes (preventing cross-symbol contamination),
    - the exchange session changes (e.g., overnight close or HKEX lunch break),
    - consecutive bars are separated by a delta != ``bar_seconds``, or
    - timestamps are non-increasing.
    Bars with naive timestamps, invalid OHLCV prices, or outside active exchange
    sessions are excluded and split surrounding segments cleanly.
    """
    if bar_seconds <= 0:
        raise ValueError("bar_seconds must be positive")
    spec = get_venue(venue) if isinstance(venue, str) else venue

    segments: list[list[Bar]] = []
    current: list[Bar] = []
    prev_utc = None
    prev_session: tuple[str, str] | None = None
    prev_symbol: str | None = None

    def _flush() -> None:
        nonlocal current, prev_utc, prev_session, prev_symbol
        if current:
            segments.append(current)
            current = []
        prev_utc = None
        prev_session = None
        prev_symbol = None

    for bar in bars:
        if bar.timestamp.tzinfo is None or bar.timestamp.utcoffset() is None:
            _flush()
            continue
        if not _bar_prices_valid(bar) or not _is_finite_non_negative(bar.volume):
            _flush()
            continue
        session = spec.session_key(bar.timestamp)
        if session is None:
            _flush()
            continue

        utc_ts = spec.to_utc(bar.timestamp)
        if not current:
            current = [bar]
        else:
            delta = (utc_ts - prev_utc).total_seconds()
            same_session = spec.name == "crypto_24x7" or session == prev_session
            same_symbol = bar.symbol == prev_symbol
            if same_symbol and same_session and delta == bar_seconds:
                current.append(bar)
            else:
                segments.append(current)
                current = [bar]
        prev_utc = utc_ts
        prev_session = session
        prev_symbol = bar.symbol

    if current:
        segments.append(current)
    return segments


def validate_bars(
    bars: Sequence[Bar],
    venue: VenueSpec | str,
    *,
    bar_seconds: int = 60,
    max_single_bar_return: float = 0.20,
) -> IntegrityReport:
    """Validate OHLCV integrity, timezone safety, symbol consistency, session bounds, and continuity."""
    if bar_seconds <= 0:
        raise ValueError("bar_seconds must be positive")
    if max_single_bar_return <= 0:
        raise ValueError("max_single_bar_return must be positive")

    spec = get_venue(venue) if isinstance(venue, str) else venue
    if not bars:
        return IntegrityReport(
            venue=spec.name,
            bar_seconds=bar_seconds,
            total_bars=0,
            valid_bars=0,
            segment_count=0,
            issues=(
                Issue(
                    code="EMPTY_INPUT",
                    severity="error",
                    index=-1,
                    timestamp="",
                    message="Input stream contains zero bars.",
                ),
            ),
        )

    issues: list[Issue] = []
    valid_count = 0

    first_symbol = bars[0].symbol
    mixed_symbol_flagged = False

    # Track per-symbol continuity so mixed-symbol streams cannot corrupt single-symbol checks
    prev_utc_by_sym: dict[str, object] = {}
    prev_session_by_sym: dict[str, tuple[str, str] | None] = {}
    prev_close_by_sym: dict[str, float | None] = {}
    seen_utc_by_sym: dict[str, set[object]] = {}

    for idx, bar in enumerate(bars):
        bar_has_error = False
        ts_repr = bar.timestamp.isoformat()
        sym = bar.symbol

        if sym != first_symbol and not mixed_symbol_flagged:
            issues.append(
                Issue(
                    code="MIXED_SYMBOL_STREAM",
                    severity="error",
                    index=idx,
                    timestamp=ts_repr,
                    message=(
                        f"Multiple symbols detected in one stream ({first_symbol!r} and {sym!r}); "
                        "split streams by symbol before validation."
                    ),
                )
            )
            mixed_symbol_flagged = True
            bar_has_error = True

        if bar.timestamp.tzinfo is None or bar.timestamp.utcoffset() is None:
            issues.append(
                Issue(
                    code="NAIVE_TIMESTAMP",
                    severity="error",
                    index=idx,
                    timestamp=ts_repr,
                    message="Timestamp has no timezone offset; refusing implicit local-time assumptions.",
                )
            )
            prev_close_by_sym[sym] = None
            continue

        utc_ts = spec.to_utc(bar.timestamp)
        local_ts = spec.to_local(bar.timestamp)
        ts_repr = local_ts.isoformat()

        seen_utc = seen_utc_by_sym.setdefault(sym, set())
        prev_utc = prev_utc_by_sym.get(sym)
        prev_session = prev_session_by_sym.get(sym)
        prev_close = prev_close_by_sym.get(sym)

        # Timestamp ordering & uniqueness
        if utc_ts in seen_utc:
            issues.append(
                Issue(
                    code="DUPLICATE_TIMESTAMP",
                    severity="error",
                    index=idx,
                    timestamp=ts_repr,
                    message=f"Duplicate bar timestamp detected for symbol {sym!r}.",
                )
            )
            bar_has_error = True
        else:
            seen_utc.add(utc_ts)

        if prev_utc is not None and utc_ts < prev_utc:
            issues.append(
                Issue(
                    code="NON_MONOTONIC_TIMESTAMP",
                    severity="error",
                    index=idx,
                    timestamp=ts_repr,
                    message=f"Timestamp moved backwards relative to previous bar ({prev_utc.isoformat()}).",
                )
            )
            bar_has_error = True

        # OHLCV numerical & envelope checks
        prices_ok = all(_is_finite_positive(p) for p in (bar.open, bar.high, bar.low, bar.close))
        if not prices_ok:
            issues.append(
                Issue(
                    code="INVALID_PRICE",
                    severity="error",
                    index=idx,
                    timestamp=ts_repr,
                    message="OHLC prices must all be finite and strictly positive.",
                )
            )
            bar_has_error = True
        else:
            max_oc = max(bar.open, bar.close)
            min_oc = min(bar.open, bar.close)
            if bar.high < max_oc or bar.low > min_oc or bar.high < bar.low:
                issues.append(
                    Issue(
                        code="OHLC_ENVELOPE_VIOLATION",
                        severity="error",
                        index=idx,
                        timestamp=ts_repr,
                        message=(
                            f"Envelope broken: O={bar.open}, H={bar.high}, "
                            f"L={bar.low}, C={bar.close}."
                        ),
                    )
                )
                bar_has_error = True

        if not _is_finite_non_negative(bar.volume):
            issues.append(
                Issue(
                    code="INVALID_VOLUME",
                    severity="error",
                    index=idx,
                    timestamp=ts_repr,
                    message=f"Volume must be finite and non-negative (got {bar.volume!r}).",
                )
            )
            bar_has_error = True

        # Exchange session & intraday gap checks
        session = spec.session_key(bar.timestamp)
        if session is None:
            issues.append(
                Issue(
                    code="OFF_SESSION_BAR",
                    severity="warning",
                    index=idx,
                    timestamp=ts_repr,
                    message=f"Bar falls outside active {spec.name} trading hours ({spec.timezone_name}).",
                )
            )
        elif prev_utc is not None and prev_session is not None and utc_ts > prev_utc:
            same_session = spec.name == "crypto_24x7" or session == prev_session
            delta = (utc_ts - prev_utc).total_seconds()
            if same_session and delta > bar_seconds:
                missing = int(delta // bar_seconds) - 1
                if missing >= 1:
                    issues.append(
                        Issue(
                            code="INTRADAY_GAP",
                            severity="warning",
                            index=idx,
                            timestamp=ts_repr,
                            message=f"Gap of {int(delta)}s ({missing} missing bar(s)) inside active session.",
                        )
                    )
                else:
                    issues.append(
                        Issue(
                            code="MISALIGNED_SPACING",
                            severity="warning",
                            index=idx,
                            timestamp=ts_repr,
                            message=f"Bar spacing {delta:g}s does not match expected {bar_seconds}s cadence.",
                        )
                    )
            elif same_session and delta < bar_seconds:
                issues.append(
                    Issue(
                        code="SUB_INTERVAL_SPACING",
                        severity="warning",
                        index=idx,
                        timestamp=ts_repr,
                        message=f"Bar spacing {delta:g}s is smaller than expected {bar_seconds}s.",
                    )
                )

            if (
                same_session
                and delta == bar_seconds
                and prices_ok
                and prev_close is not None
                and prev_close > 0
            ):
                jump = abs(bar.close / prev_close - 1.0)
                if jump > max_single_bar_return:
                    issues.append(
                        Issue(
                            code="EXTREME_PRICE_JUMP",
                            severity="warning",
                            index=idx,
                            timestamp=ts_repr,
                            message=(
                                f"Single-bar return {jump:.2%} exceeds "
                                f"{max_single_bar_return:.2%} threshold."
                            ),
                        )
                    )

        if not bar_has_error:
            valid_count += 1

        if prev_utc is None or utc_ts > prev_utc:
            prev_utc_by_sym[sym] = utc_ts
            prev_session_by_sym[sym] = session
            # Reset comparison baseline whenever current bar has invalid price
            prev_close_by_sym[sym] = bar.close if prices_ok else None

    segments = split_contiguous_segments(bars, spec, bar_seconds=bar_seconds)
    return IntegrityReport(
        venue=spec.name,
        bar_seconds=bar_seconds,
        total_bars=len(bars),
        valid_bars=valid_count,
        segment_count=len(segments),
        issues=tuple(issues),
    )
