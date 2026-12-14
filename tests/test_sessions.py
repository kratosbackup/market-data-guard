from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pytest

from market_data_guard import CRYPTO_24X7, HK_EQUITY, US_EQUITY, get_venue


def test_get_venue_case_insensitive_and_rejects_unknown():
    assert get_venue("HK_EQUITY") is HK_EQUITY
    assert get_venue("us_equity") is US_EQUITY
    assert get_venue("crypto_24x7") is CRYPTO_24X7
    with pytest.raises(ValueError, match="Unsupported venue"):
        get_venue("mars_exchange")


def test_hkex_morning_lunch_afternoon_boundaries():
    hkt = ZoneInfo("Asia/Hong_Kong")
    assert HK_EQUITY.session_key(datetime(2026, 6, 1, 9, 29, tzinfo=hkt)) is None
    assert HK_EQUITY.session_key(datetime(2026, 6, 1, 9, 30, tzinfo=hkt)) == ("2026-06-01", "morning")
    assert HK_EQUITY.session_key(datetime(2026, 6, 1, 11, 59, tzinfo=hkt)) == ("2026-06-01", "morning")
    assert HK_EQUITY.session_key(datetime(2026, 6, 1, 12, 0, tzinfo=hkt)) is None
    assert HK_EQUITY.session_key(datetime(2026, 6, 1, 12, 59, tzinfo=hkt)) is None
    assert HK_EQUITY.session_key(datetime(2026, 6, 1, 13, 0, tzinfo=hkt)) == ("2026-06-01", "afternoon")
    assert HK_EQUITY.session_key(datetime(2026, 6, 1, 15, 59, tzinfo=hkt)) == ("2026-06-01", "afternoon")
    assert HK_EQUITY.session_key(datetime(2026, 6, 1, 16, 0, tzinfo=hkt)) is None


def test_hkex_weekend_excluded():
    hkt = ZoneInfo("Asia/Hong_Kong")
    assert HK_EQUITY.session_key(datetime(2026, 6, 6, 10, 0, tzinfo=hkt)) is None
    assert HK_EQUITY.session_key(datetime(2026, 6, 7, 14, 0, tzinfo=hkt)) is None


def test_us_equity_dst_transition_utc_alignment():
    assert US_EQUITY.session_key(datetime(2026, 1, 12, 14, 30, tzinfo=timezone.utc)) == ("2026-01-12", "regular")
    assert US_EQUITY.session_key(datetime(2026, 1, 12, 14, 29, tzinfo=timezone.utc)) is None
    assert US_EQUITY.session_key(datetime(2026, 6, 1, 13, 30, tzinfo=timezone.utc)) == ("2026-06-01", "regular")
    assert US_EQUITY.session_key(datetime(2026, 6, 1, 19, 59, tzinfo=timezone.utc)) == ("2026-06-01", "regular")
    assert US_EQUITY.session_key(datetime(2026, 6, 1, 20, 0, tzinfo=timezone.utc)) is None


def test_crypto_continuous_covers_end_of_day_microsecond_and_weekend():
    sat_end = datetime(2026, 6, 6, 23, 59, 59, 999999, tzinfo=timezone.utc)
    sun_mid = datetime(2026, 6, 7, 0, 0, 0, 0, tzinfo=timezone.utc)
    assert CRYPTO_24X7.is_in_session(sat_end)
    assert CRYPTO_24X7.is_in_session(sun_mid)


def test_naive_timestamp_rejected_by_venue():
    with pytest.raises(ValueError, match="timezone-aware"):
        US_EQUITY.session_key(datetime(2026, 6, 1, 10, 0))
