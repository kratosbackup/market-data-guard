from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import math
import random
from statistics import median
from typing import Sequence


@dataclass(frozen=True)
class VenueQuote:
    """Top-of-book quote snapshot from a single exchange or liquidity provider."""

    venue: str
    symbol: str
    timestamp: datetime
    bid: float
    ask: float

    @property
    def mid(self) -> float:
        return 0.5 * (self.bid + self.ask)

    @property
    def spread_bps(self) -> float:
        mid = self.mid
        if mid <= 0.0:
            return math.inf
        return ((self.ask - self.bid) / mid) * 10_000.0


@dataclass(frozen=True)
class OtcFill:
    """Institutional OTC RFQ execution record."""

    trade_id: str
    symbol: str
    side: str  # "BUY" | "SELL"
    quantity: float
    exec_price: float
    fee_bps: float
    settled_notional: float
    timestamp: datetime


@dataclass(frozen=True)
class LedgerSettlement:
    """Counterparty / custodian settlement confirmation record."""

    trade_id: str
    settled_notional: float
    currency: str
    settled_at: datetime


@dataclass(frozen=True)
class ReconcileIssue:
    code: str
    severity: str  # "error" | "warning"
    reference: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {
            "code": self.code,
            "severity": self.severity,
            "reference": self.reference,
            "message": self.message,
        }


@dataclass(frozen=True)
class ReconcileReport:
    quotes_checked: int
    fills_checked: int
    settlements_checked: int
    consensus_mids: dict[str, float]
    issues: tuple[ReconcileIssue, ...]

    @property
    def ok(self) -> bool:
        return not any(i.severity == "error" for i in self.issues)

    def counts_by_code(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for item in self.issues:
            counts[item.code] = counts.get(item.code, 0) + 1
        return counts

    def to_dict(self) -> dict[str, object]:
        return {
            "ok": self.ok,
            "quotes_checked": self.quotes_checked,
            "fills_checked": self.fills_checked,
            "settlements_checked": self.settlements_checked,
            "consensus_mids": {k: round(v, 6) for k, v in self.consensus_mids.items()},
            "issue_counts": self.counts_by_code(),
            "issues": [i.to_dict() for i in self.issues],
        }


def validate_venue_quotes(
    quotes: Sequence[VenueQuote],
    *,
    as_of: datetime,
    max_staleness_seconds: float = 5.0,
    max_spread_bps: float = 25.0,
    max_divergence_bps: float = 35.0,
) -> tuple[dict[str, float], list[ReconcileIssue]]:
    """Audit multi-venue quotes for crossed books, staleness, wide spreads, and cross-venue divergence."""
    issues: list[ReconcileIssue] = []
    valid_by_symbol: dict[str, list[VenueQuote]] = {}

    for q in quotes:
        ref = f"{q.venue}:{q.symbol}"
        if q.timestamp.tzinfo is None or as_of.tzinfo is None:
            issues.append(
                ReconcileIssue("NAIVE_TIMESTAMP", "error", ref, "Quote or reference timestamp is missing timezone.")
            )
            continue
        if not (math.isfinite(q.bid) and math.isfinite(q.ask)) or q.bid <= 0.0 or q.ask <= 0.0:
            issues.append(
                ReconcileIssue("NON_POSITIVE_QUOTE", "error", ref, f"Invalid quote prices bid={q.bid}, ask={q.ask}.")
            )
            continue
        if q.bid >= q.ask:
            issues.append(
                ReconcileIssue("CROSSED_BOOK", "error", ref, f"Crossed/locked book detected: bid={q.bid} >= ask={q.ask}.")
            )
            continue

        age_s = (as_of - q.timestamp).total_seconds()
        if age_s > max_staleness_seconds:
            issues.append(
                ReconcileIssue(
                    "STALE_QUOTE",
                    "error",
                    ref,
                    f"Quote age {age_s:.2f}s exceeds max staleness {max_staleness_seconds:.2f}s.",
                )
            )
            continue
        if age_s < -1.0:
            issues.append(
                ReconcileIssue(
                    "FUTURE_CLOCK_SKEW",
                    "error",
                    ref,
                    f"Quote timestamp leads reference clock by {-age_s:.2f}s.",
                )
            )
            continue

        if q.spread_bps > max_spread_bps:
            issues.append(
                ReconcileIssue(
                    "WIDE_SPREAD_BPS",
                    "warning",
                    ref,
                    f"Quoted spread {q.spread_bps:.2f} bps exceeds threshold {max_spread_bps:.2f} bps.",
                )
            )

        valid_by_symbol.setdefault(q.symbol, []).append(q)

    consensus_mids: dict[str, float] = {}
    for symbol, sym_quotes in valid_by_symbol.items():
        mids = [q.mid for q in sym_quotes]
        med_mid = float(median(mids))
        consensus_mids[symbol] = med_mid
        if len(sym_quotes) < 2 or med_mid <= 0.0:
            continue
        for q in sym_quotes:
            div_bps = abs(q.mid - med_mid) / med_mid * 10_000.0
            if div_bps > max_divergence_bps:
                issues.append(
                    ReconcileIssue(
                        "CROSS_VENUE_DIVERGENCE",
                        "error",
                        f"{q.venue}:{symbol}",
                        f"Venue mid {q.mid:.4f} deviates {div_bps:.2f} bps from consensus {med_mid:.4f}.",
                    )
                )

    return consensus_mids, issues


def reconcile_otc_desk(
    quotes: Sequence[VenueQuote],
    fills: Sequence[OtcFill],
    settlements: Sequence[LedgerSettlement],
    *,
    as_of: datetime,
    max_staleness_seconds: float = 5.0,
    max_spread_bps: float = 25.0,
    max_divergence_bps: float = 35.0,
    max_slippage_bps: float = 40.0,
    notional_tolerance: float = 0.02,
) -> ReconcileReport:
    """End-to-end audit combining multi-venue quote checks, RFQ slippage, and T+0 ledger settlement matching."""
    consensus_mids, issues = validate_venue_quotes(
        quotes,
        as_of=as_of,
        max_staleness_seconds=max_staleness_seconds,
        max_spread_bps=max_spread_bps,
        max_divergence_bps=max_divergence_bps,
    )

    seen_fill_ids: set[str] = set()
    fill_by_id: dict[str, OtcFill] = {}

    for fill in fills:
        if fill.trade_id in seen_fill_ids:
            issues.append(
                ReconcileIssue("DUPLICATE_TRADE_ID", "error", fill.trade_id, "Duplicate OTC trade_id in blotter.")
            )
            continue
        seen_fill_ids.add(fill.trade_id)
        fill_by_id[fill.trade_id] = fill

        side = fill.side.upper()
        if side not in ("BUY", "SELL"):
            issues.append(
                ReconcileIssue("INVALID_SIDE", "error", fill.trade_id, f"Unsupported fill side {fill.side!r}.")
            )
            continue

        gross = fill.quantity * fill.exec_price
        fee_mult = (1.0 + fill.fee_bps / 10_000.0) if side == "BUY" else (1.0 - fill.fee_bps / 10_000.0)
        expected_notional = gross * fee_mult
        drift = abs(fill.settled_notional - expected_notional)
        if drift > notional_tolerance:
            issues.append(
                ReconcileIssue(
                    "NOTIONAL_MISMATCH",
                    "error",
                    fill.trade_id,
                    f"Blotter notional {fill.settled_notional:.2f} differs from expected {expected_notional:.2f} (drift={drift:.2f}).",
                )
            )

        ref_mid = consensus_mids.get(fill.symbol)
        if ref_mid and ref_mid > 0.0:
            slippage_bps = ((fill.exec_price - ref_mid) / ref_mid * 10_000.0) * (1.0 if side == "BUY" else -1.0)
            if slippage_bps > max_slippage_bps:
                issues.append(
                    ReconcileIssue(
                        "SLIPPAGE_BREACH_BPS",
                        "error",
                        fill.trade_id,
                        f"Adverse execution slippage {slippage_bps:.2f} bps exceeds limit {max_slippage_bps:.2f} bps.",
                    )
                )

    settlement_by_id: dict[str, LedgerSettlement] = {}
    for stl in settlements:
        if stl.trade_id in settlement_by_id:
            issues.append(
                ReconcileIssue("DUPLICATE_SETTLEMENT", "error", stl.trade_id, "Duplicate settlement entry in ledger.")
            )
            continue
        settlement_by_id[stl.trade_id] = stl

        matched_fill = fill_by_id.get(stl.trade_id)
        if matched_fill is None:
            issues.append(
                ReconcileIssue(
                    "ORPHAN_SETTLEMENT",
                    "error",
                    stl.trade_id,
                    "Ledger settlement has no matching OTC blotter fill.",
                )
            )
            continue
        ledger_drift = abs(stl.settled_notional - matched_fill.settled_notional)
        if ledger_drift > notional_tolerance:
            issues.append(
                ReconcileIssue(
                    "LEDGER_BREAK",
                    "error",
                    stl.trade_id,
                    f"Ledger settled {stl.settled_notional:.2f} vs blotter {matched_fill.settled_notional:.2f} (break={ledger_drift:.2f}).",
                )
            )

    for tid in fill_by_id:
        if tid not in settlement_by_id:
            issues.append(
                ReconcileIssue(
                    "UNMATCHED_FILL",
                    "error",
                    tid,
                    "OTC blotter fill missing counterparty settlement confirmation.",
                )
            )

    return ReconcileReport(
        quotes_checked=len(quotes),
        fills_checked=len(fills),
        settlements_checked=len(settlements),
        consensus_mids=consensus_mids,
        issues=tuple(issues),
    )


def generate_synthetic_otc_scenario(
    *,
    num_fills: int = 12,
    seed: int = 11,
    inject_faults: bool = False,
) -> tuple[datetime, list[VenueQuote], list[OtcFill], list[LedgerSettlement]]:
    """Generate a deterministic offline multi-venue crypto quote + OTC settlement reconciliation scenario."""
    rng = random.Random(seed)
    as_of = datetime(2026, 12, 17, 6, 0, 0, tzinfo=timezone.utc)
    venues = ("venue_alpha", "venue_beta", "venue_gamma", "otc_desk")
    base_prices = {"BTC-USD": 98_500.0, "ETH-USD": 3_450.0}

    quotes: list[VenueQuote] = []
    for symbol, mid in base_prices.items():
        for venue in venues:
            jitter = rng.uniform(-0.0004, 0.0004)
            v_mid = mid * (1.0 + jitter)
            half_spread = v_mid * 0.00025
            quotes.append(
                VenueQuote(
                    venue=venue,
                    symbol=symbol,
                    timestamp=as_of - timedelta(milliseconds=rng.randint(80, 900)),
                    bid=round(v_mid - half_spread, 4),
                    ask=round(v_mid + half_spread, 4),
                )
            )

    fills: list[OtcFill] = []
    settlements: list[LedgerSettlement] = []
    symbols = list(base_prices)
    for idx in range(num_fills):
        sym = symbols[idx % len(symbols)]
        side = "BUY" if idx % 2 == 0 else "SELL"
        qty = round(rng.uniform(0.5, 8.0), 4)
        px = round(base_prices[sym] * (1.0 + rng.uniform(-0.0008, 0.0008)), 2)
        fee_bps = 5.0
        mult = (1.0 + fee_bps / 10_000.0) if side == "BUY" else (1.0 - fee_bps / 10_000.0)
        notional = round(qty * px * mult, 2)
        tid = f"OTC-20261217-{idx + 1:04d}"
        ts = as_of - timedelta(seconds=30 + idx * 5)
        fills.append(
            OtcFill(
                trade_id=tid,
                symbol=sym,
                side=side,
                quantity=qty,
                exec_price=px,
                fee_bps=fee_bps,
                settled_notional=notional,
                timestamp=ts,
            )
        )
        settlements.append(
            LedgerSettlement(
                trade_id=tid,
                settled_notional=notional,
                currency="USD",
                settled_at=ts + timedelta(seconds=12),
            )
        )

    if inject_faults and len(quotes) >= 4 and len(fills) >= 4:
        # 1. Stale venue feed
        q0 = quotes[0]
        quotes[0] = VenueQuote(q0.venue, q0.symbol, as_of - timedelta(seconds=19), q0.bid, q0.ask)
        # 2. Cross-venue oracle divergence (+120 bps)
        q1 = quotes[1]
        quotes[1] = VenueQuote(q1.venue, q1.symbol, q1.timestamp, round(q1.bid * 1.012, 4), round(q1.ask * 1.012, 4))
        # 3. Adverse RFQ slippage breach (+95 bps on BUY)
        f0 = fills[0]
        bad_px = round(f0.exec_price * 1.0095, 2)
        bad_notional = round(f0.quantity * bad_px * (1.0 + f0.fee_bps / 10_000.0), 2)
        fills[0] = OtcFill(f0.trade_id, f0.symbol, "BUY", f0.quantity, bad_px, f0.fee_bps, bad_notional, f0.timestamp)
        settlements[0] = LedgerSettlement(f0.trade_id, bad_notional, "USD", settlements[0].settled_at)
        # 4. Custodian ledger break (+$250 drift)
        s1 = settlements[1]
        settlements[1] = LedgerSettlement(s1.trade_id, round(s1.settled_notional + 250.0, 2), s1.currency, s1.settled_at)
        # 5. Missing settlement confirmation (unmatched fill)
        settlements.pop()

    return as_of, quotes, fills, settlements
