"""Tests for the NYSE market-hours / holiday calendar (Eastern Time)."""
import sys
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import market_hours as M

ET = ZoneInfo("America/New_York")


def _status(y, mo, d, h, mi):
    return M.get_market_status(datetime(y, mo, d, h, mi, tzinfo=ET))


class TestSessions:
    def test_regular_hours_open(self):
        s = _status(2026, 7, 10, 9, 45)  # Friday
        assert s["session"] == "Open" and s["is_open"] is True

    def test_premarket(self):
        s = _status(2026, 7, 10, 6, 0)
        assert s["session"] == "Pre-Market" and s["is_open"] is False

    def test_afterhours(self):
        s = _status(2026, 7, 10, 17, 0)
        assert s["session"] == "After-Hours" and s["is_open"] is False

    def test_overnight_closed(self):
        s = _status(2026, 7, 10, 21, 0)
        assert s["session"] == "Closed" and s["is_open"] is False

    def test_boundaries_inclusive_open_exclusive_close(self):
        assert _status(2026, 7, 10, 9, 30)["session"] == "Open"
        assert _status(2026, 7, 10, 16, 0)["session"] == "After-Hours"


class TestWeekendAndHolidays:
    def test_weekend_closed(self):
        s = _status(2026, 7, 11, 12, 0)  # Saturday
        assert s["is_open"] is False and s["reason"] == "Weekend"

    def test_christmas_closed(self):
        s = _status(2026, 12, 25, 12, 0)
        assert s["is_open"] is False and s["holiday"] == "Christmas Day"

    def test_thanksgiving_is_fourth_thursday(self):
        # 2026: 4th Thursday of November is the 26th, NOT the 27th.
        hols = M.nyse_holidays(2026)
        assert hols[date(2026, 11, 26)] == "Thanksgiving Day"
        assert date(2026, 11, 27) not in hols

    def test_good_friday_closed(self):
        assert _status(2026, 4, 3, 12, 0)["holiday"] == "Good Friday"

    def test_new_year_observed_when_on_weekend(self):
        # Jan 1, 2022 was a Saturday -> NYSE closed Friday Dec 31, 2021.
        assert M.is_holiday(date(2021, 12, 31)) == "New Year's Day"

    def test_juneteenth_only_from_2022(self):
        assert date(2022, 6, 20) in M.nyse_holidays(2022)  # 6/19 Sun -> Mon
        assert all(v != "Juneteenth" for v in M.nyse_holidays(2019).values())


class TestEarlyClose:
    def test_day_after_thanksgiving_half_day(self):
        # Fri Nov 27, 2026: open at 12:30, closed (after-hours) by 14:00.
        assert M.is_early_close(date(2026, 11, 27)) == "Day after Thanksgiving"
        assert _status(2026, 11, 27, 12, 30)["session"] == "Open"
        assert _status(2026, 11, 27, 14, 0)["session"] == "After-Hours"

    def test_regular_close_reflects_half_day(self):
        assert _status(2026, 12, 24, 11, 0)["regular_close"] == M.EARLY_CLOSE
        assert _status(2026, 7, 10, 11, 0)["regular_close"] == M.REGULAR_CLOSE
