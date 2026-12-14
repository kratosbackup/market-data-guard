from __future__ import annotations

import math
import random
from datetime import datetime, timedelta, timezone

from .models import Bar
from .sessions import VenueSpec, get_venue


def generate_synthetic_bars(
    venue: VenueSpec | str = "hk_equity",
    *,
    num_bars: int = 120,
    bar_seconds: int = 60,
    seed: int = 42,
    inject_faults: bool = False,
    symbol: str | None = None,
) -> list[Bar]:
    """Generate deterministic synthetic intraday OHLCV bars for offline demos & tests.

    When ``venue == "hk_equity"``, timestamps span both morning (09:30-12:00 HKT)
    and afternoon (13:00-16:00 HKT) sessions across the lunch break so session
    segmentation is immediately observable.
    """
    if bar_seconds <= 0:
        raise ValueError("bar_seconds must be positive")
    if num_bars < 0:
        raise ValueError("num_bars must be non-negative")

    spec = get_venue(venue) if isinstance(venue, str) else venue
    rng = random.Random(seed)
    sym = symbol or {
        "hk_equity": "SYN.HK",
        "us_equity": "SYN.US",
        "crypto_24x7": "SYN-USD",
    }.get(spec.name, "SYN")

    if num_bars == 0:
        return []

    # Anchor on a Monday inside DST-safe trading hours
    if spec.name == "hk_equity":
        # Start 45 minutes before HKEX lunch break so bars naturally cross 12:00 -> 13:00
        start_local = datetime(2026, 6, 1, 11, 15, tzinfo=spec.tz)
    elif spec.name == "us_equity":
        start_local = datetime(2026, 6, 1, 15, 15, tzinfo=spec.tz)
    else:
        start_local = datetime(2026, 6, 1, 0, 0, tzinfo=timezone.utc)

    timestamps: list[datetime] = []
    cur = start_local
    while len(timestamps) < num_bars:
        if spec.is_in_session(cur):
            timestamps.append(cur)
        cur = cur + timedelta(seconds=bar_seconds)

    bars: list[Bar] = []
    price = 100.0
    for ts in timestamps:
        ret = rng.gauss(0.0, 0.0012)
        open_p = price
        close_p = max(1.0, round(open_p * math.exp(ret), 4))
        spread = abs(rng.gauss(0.0, 0.0008)) * max(open_p, close_p)
        high_p = round(max(open_p, close_p) + spread, 4)
        low_p = round(max(0.5, min(open_p, close_p) - spread), 4)
        vol = round(rng.uniform(500.0, 5000.0), 2)
        bars.append(
            Bar(
                timestamp=ts,
                open=round(open_p, 4),
                high=high_p,
                low=low_p,
                close=close_p,
                volume=vol,
                symbol=sym,
            )
        )
        price = close_p

    if inject_faults and len(bars) >= 30:
        # 1. Drop 2 bars inside an active session to create an intraday gap
        del bars[12:14]
        # 2. Inject a duplicate timestamp
        bars.insert(20, bars[19])
        # 3. Corrupt OHLC envelope (high < close)
        bad = bars[25]
        bars[25] = Bar(
            timestamp=bad.timestamp,
            open=bad.open,
            high=round(min(bad.open, bad.close) - 0.5, 4),
            low=bad.low,
            close=bad.close,
            volume=bad.volume,
            symbol=bad.symbol,
        )
        # 4. Inject an off-session bar for non-24x7 venues (e.g., HKEX lunch break)
        if spec.name == "hk_equity":
            lunch_ts = datetime(2026, 6, 1, 12, 30, tzinfo=spec.tz)
            bars.insert(
                0,
                Bar(
                    timestamp=lunch_ts,
                    open=100.0,
                    high=100.2,
                    low=99.8,
                    close=100.1,
                    volume=1200.0,
                    symbol=sym,
                ),
            )
            bars.sort(key=lambda b: b.timestamp)
        elif spec.name == "us_equity":
            after_hours = datetime(2026, 6, 1, 17, 5, tzinfo=spec.tz)
            bars.append(
                Bar(
                    timestamp=after_hours,
                    open=price,
                    high=price + 0.2,
                    low=price - 0.2,
                    close=price + 0.05,
                    volume=800.0,
                    symbol=sym,
                )
            )
            bars.sort(key=lambda b: b.timestamp)

    return bars
