from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time, timezone
from zoneinfo import ZoneInfo


@dataclass(frozen=True, slots=True)
class SessionWindow:
    """Half-open trading session interval [start, end) in venue local time.

    When ``end`` is ``None``, the window covers the full day from ``start``
    through 23:59:59.999999 inclusive (used for 24x7 venues).
    """

    name: str
    start: time
    end: time | None = None

    def contains(self, local_time: time) -> bool:
        if self.end is None:
            return local_time >= self.start
        return self.start <= local_time < self.end


@dataclass(frozen=True, slots=True)
class VenueSpec:
    """Exchange weekday and trading-hours definition for session segmentation.

    Note: covers weekday and regular session-hour boundaries (including DST);
    exchange-specific public holidays and unscheduled halts require an external
    holiday calendar.
    """

    name: str
    timezone_name: str
    trading_weekdays: frozenset[int]  # Monday=0 .. Sunday=6
    windows: tuple[SessionWindow, ...]

    @property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.timezone_name)

    def to_local(self, ts: datetime) -> datetime:
        if ts.tzinfo is None or ts.utcoffset() is None:
            raise ValueError("Bar timestamp must be timezone-aware")
        return ts.astimezone(self.tz)

    def to_utc(self, ts: datetime) -> datetime:
        if ts.tzinfo is None or ts.utcoffset() is None:
            raise ValueError("Bar timestamp must be timezone-aware")
        return ts.astimezone(timezone.utc)

    def session_key(self, ts: datetime) -> tuple[str, str] | None:
        """Return (local_iso_date, window_name) if inside a trading session, else None."""
        local = self.to_local(ts)
        if local.weekday() not in self.trading_weekdays:
            return None
        local_t = local.time().replace(tzinfo=None)
        for window in self.windows:
            if window.contains(local_t):
                return (local.date().isoformat(), window.name)
        return None

    def is_in_session(self, ts: datetime) -> bool:
        return self.session_key(ts) is not None


US_EQUITY = VenueSpec(
    name="us_equity",
    timezone_name="America/New_York",
    trading_weekdays=frozenset({0, 1, 2, 3, 4}),
    windows=(SessionWindow("regular", time(9, 30), time(16, 0)),),
)

HK_EQUITY = VenueSpec(
    name="hk_equity",
    timezone_name="Asia/Hong_Kong",
    trading_weekdays=frozenset({0, 1, 2, 3, 4}),
    windows=(
        SessionWindow("morning", time(9, 30), time(12, 0)),
        SessionWindow("afternoon", time(13, 0), time(16, 0)),
    ),
)

CRYPTO_24X7 = VenueSpec(
    name="crypto_24x7",
    timezone_name="UTC",
    trading_weekdays=frozenset({0, 1, 2, 3, 4, 5, 6}),
    windows=(SessionWindow("continuous", time(0, 0), None),),
)

VENUES: dict[str, VenueSpec] = {
    US_EQUITY.name: US_EQUITY,
    HK_EQUITY.name: HK_EQUITY,
    CRYPTO_24X7.name: CRYPTO_24X7,
}


def get_venue(name: str) -> VenueSpec:
    key = name.strip().lower()
    if key not in VENUES:
        supported = ", ".join(sorted(VENUES))
        raise ValueError(f"Unsupported venue {name!r}; expected one of: {supported}")
    return VENUES[key]
