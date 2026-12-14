from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True, slots=True)
class Bar:
    """Single OHLCV bar with a timezone-aware timestamp."""

    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    symbol: str = "DEMO"


@dataclass(frozen=True, slots=True)
class Issue:
    """Structured integrity violation detected on an OHLCV stream."""

    code: str
    severity: str  # "error" | "warning"
    index: int
    timestamp: str
    message: str


@dataclass(frozen=True, slots=True)
class IntegrityReport:
    """Summary of OHLCV validation checks across an intraday bar stream."""

    venue: str
    bar_seconds: int
    total_bars: int
    valid_bars: int
    segment_count: int
    issues: tuple[Issue, ...]

    @property
    def ok(self) -> bool:
        return not any(item.severity == "error" for item in self.issues)

    def counts_by_code(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for item in self.issues:
            counts[item.code] = counts.get(item.code, 0) + 1
        return counts

    def to_dict(self) -> dict[str, object]:
        return {
            "venue": self.venue,
            "bar_seconds": self.bar_seconds,
            "total_bars": self.total_bars,
            "valid_bars": self.valid_bars,
            "segment_count": self.segment_count,
            "ok": self.ok,
            "counts_by_code": self.counts_by_code(),
            "issues": [
                {
                    "code": item.code,
                    "severity": item.severity,
                    "index": item.index,
                    "timestamp": item.timestamp,
                    "message": item.message,
                }
                for item in self.issues
            ],
        }
