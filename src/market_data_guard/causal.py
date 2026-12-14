from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

from .models import Bar
from .sessions import VenueSpec, get_venue
from .validator import split_contiguous_segments


@dataclass(frozen=True, slots=True)
class CausalFeatureRow:
    """Strictly causal per-bar features and gap-safe forward return label."""

    timestamp: str
    symbol: str
    segment_id: int
    close: float
    log_return: float | None
    rolling_mean: float | None
    rolling_std: float | None
    rolling_zscore: float | None
    forward_return: float | None


def build_causal_features(
    bars: Sequence[Bar],
    venue: VenueSpec | str,
    *,
    bar_seconds: int = 60,
    window: int = 5,
    forward_horizon: int = 3,
) -> list[CausalFeatureRow]:
    """Compute strictly causal rolling features and gap-safe forward returns.

    Key guarantees:
    1. Features at bar ``i`` depend exclusively on bars ``<= i`` inside the same
       contiguous, single-symbol, gap-free trading session segment.
    2. Rolling windows reset cleanly across symbol changes, exchange closures,
       lunch breaks, and missing-minute gaps instead of bridging by row count.
    3. Forward return labels emit ``None`` whenever ``i + forward_horizon`` would
       cross a symbol boundary, session boundary, or data gap.
    4. Bars with invalid prices or naive timestamps are excluded by segmentation
       and cannot raise raw math domain errors.
    """
    if window < 2:
        raise ValueError("window must be >= 2")
    if forward_horizon < 1:
        raise ValueError("forward_horizon must be >= 1")

    spec = get_venue(venue) if isinstance(venue, str) else venue
    segments = split_contiguous_segments(bars, spec, bar_seconds=bar_seconds)
    rows: list[CausalFeatureRow] = []

    for seg_id, segment in enumerate(segments):
        closes = [b.close for b in segment]
        n = len(segment)
        for i, bar in enumerate(segment):
            local_iso = spec.to_local(bar.timestamp).isoformat()
            log_ret = math.log(closes[i] / closes[i - 1]) if i > 0 else None

            if i + 1 >= window:
                win = closes[i - window + 1 : i + 1]
                mean = sum(win) / window
                var = sum((x - mean) ** 2 for x in win) / (window - 1)
                std = math.sqrt(var)
                zscore = (closes[i] - mean) / std if std > 1e-12 else 0.0
            else:
                mean = None
                std = None
                zscore = None

            if i + forward_horizon < n:
                fwd_ret = closes[i + forward_horizon] / closes[i] - 1.0
            else:
                fwd_ret = None

            rows.append(
                CausalFeatureRow(
                    timestamp=local_iso,
                    symbol=bar.symbol,
                    segment_id=seg_id,
                    close=bar.close,
                    log_return=log_ret,
                    rolling_mean=mean,
                    rolling_std=std,
                    rolling_zscore=zscore,
                    forward_return=fwd_ret,
                )
            )
    return rows


@dataclass(frozen=True, slots=True)
class CausalityAuditResult:
    """Outcome of a future-perturbation and prefix-truncation causality audit."""

    passed: bool
    checked_cutoffs: int
    first_violation_cutoff: int | None
    first_violation_index: int | None
    detail: str


def _perturb_bar_asymmetric(bar: Bar, offset_idx: int, factor: float) -> Bar:
    """Apply an OHLC-valid, non-scale-invariant perturbation to a future bar.

    Unlike uniform scaling (which leaves close/open ratios unchanged), this
    perturbs open and close differently and injects an index-dependent shift so
    ratio-based, return-based, range-based, and volume-based look-ahead leaks
    all change deterministically while preserving valid OHLC envelopes.
    """
    open_scale = factor + 0.13 * ((offset_idx % 5) + 1)
    close_scale = factor * 1.47 + 0.29 * ((offset_idx % 3) + 1)
    new_open = bar.open * open_scale + 7.25
    new_close = bar.close * close_scale + 13.5
    base_hi = max(new_open, new_close)
    base_lo = min(new_open, new_close)
    spread = max(abs(bar.high - bar.low) * (factor + 0.5), base_hi * 0.02, 0.5)
    new_high = base_hi + spread
    new_low = max(1e-6, base_lo - min(spread * 0.4, base_lo * 0.5))
    new_vol = bar.volume * (2.5 + 0.37 * (offset_idx % 4)) + 137.0
    return replace(
        bar,
        open=new_open,
        high=new_high,
        low=new_low,
        close=new_close,
        volume=new_vol,
    )


def _values_equal(a: float | None, b: float | None, abs_tol: float) -> bool:
    if a is None and b is None:
        return True
    if (a is None) != (b is None):
        return False
    return math.isclose(a, b, rel_tol=0.0, abs_tol=abs_tol)


def audit_causal_invariance(
    bars: Sequence[Bar],
    feature_fn: Callable[[Sequence[Bar]], Sequence[float | None]],
    *,
    cutoffs: Sequence[int] | None = None,
    check_all_cutoffs: bool = False,
    check_prefix_truncation: bool = True,
    perturbation_factor: float = 1.75,
    abs_tol: float = 1e-12,
) -> CausalityAuditResult:
    """Detect look-ahead leakage via asymmetric future perturbation and prefix truncation.

    Tests two necessary conditions for strict causality at each cutoff ``c``:
    1. Modifying bars at indices ``> c`` with non-scale-invariant, OHLC-valid
       perturbations must never alter outputs at indices ``<= c``.
    2. Truncating the stream to ``bars[: c + 1]`` must yield identical outputs
       at indices ``<= c`` (when ``check_prefix_truncation=True``).

    Note: passing this audit provides strong empirical assurance against
    look-ahead leakage on the tested series and cutoffs, rather than a formal
    proof over arbitrary unseen inputs.
    """
    n = len(bars)
    if n < 3:
        raise ValueError("Need at least 3 bars to run a causality audit")

    baseline = list(feature_fn(bars))
    if len(baseline) != n:
        raise ValueError(f"feature_fn returned {len(baseline)} values for {n} input bars")

    if cutoffs is not None:
        target_cutoffs = sorted({c for c in cutoffs if 0 <= c < n - 1})
        if not target_cutoffs:
            raise ValueError("No valid cutoffs inside [0, len(bars) - 2]")
    elif check_all_cutoffs:
        target_cutoffs = list(range(0, n - 1))
    else:
        step = max(1, n // 8)
        target_cutoffs = list(range(0, n - 1, step))
        if (n - 2) not in target_cutoffs:
            target_cutoffs.append(n - 2)

    checked = 0
    for cutoff in target_cutoffs:
        checked += 1

        # 1. Asymmetric future perturbation check (breaks ratio / scale invariance)
        perturbed = list(bars)
        for j in range(cutoff + 1, n):
            perturbed[j] = _perturb_bar_asymmetric(perturbed[j], j - cutoff, perturbation_factor)

        candidate = list(feature_fn(perturbed))
        if len(candidate) != n:
            return CausalityAuditResult(
                passed=False,
                checked_cutoffs=checked,
                first_violation_cutoff=cutoff,
                first_violation_index=cutoff,
                detail=f"Output length changed from {n} to {len(candidate)} after perturbing > {cutoff}.",
            )

        for i in range(cutoff + 1):
            if not _values_equal(baseline[i], candidate[i], abs_tol):
                return CausalityAuditResult(
                    passed=False,
                    checked_cutoffs=checked,
                    first_violation_cutoff=cutoff,
                    first_violation_index=i,
                    detail=(
                        f"Look-ahead leak at index {i} when mutating bars > {cutoff}: "
                        f"baseline={baseline[i]!r}, perturbed={candidate[i]!r}."
                    ),
                )

        # 2. Prefix truncation check: feature_fn(bars[:cutoff+1]) must match baseline[:cutoff+1]
        if check_prefix_truncation:
            prefix = list(bars[: cutoff + 1])
            truncated = list(feature_fn(prefix))
            if len(truncated) != cutoff + 1:
                return CausalityAuditResult(
                    passed=False,
                    checked_cutoffs=checked,
                    first_violation_cutoff=cutoff,
                    first_violation_index=cutoff,
                    detail=(
                        f"Prefix truncation at cutoff {cutoff} returned {len(truncated)} "
                        f"values instead of {cutoff + 1}."
                    ),
                )
            for i in range(cutoff + 1):
                if not _values_equal(baseline[i], truncated[i], abs_tol):
                    return CausalityAuditResult(
                        passed=False,
                        checked_cutoffs=checked,
                        first_violation_cutoff=cutoff,
                        first_violation_index=i,
                        detail=(
                            f"Look-ahead leak at index {i} under prefix truncation at cutoff {cutoff}: "
                            f"baseline={baseline[i]!r}, truncated={truncated[i]!r}."
                        ),
                    )

    return CausalityAuditResult(
        passed=True,
        checked_cutoffs=checked,
        first_violation_cutoff=None,
        first_violation_index=None,
        detail=(
            f"Passed asymmetric future-perturbation and prefix-truncation checks "
            f"across {checked} cutoffs (including cutoff 0)."
        ),
    )
