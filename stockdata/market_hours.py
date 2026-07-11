"""US equity market (NYSE) hours, sessions, and holiday calendar in Eastern Time.

Eastern Time (``America/New_York``) automatically resolves to EST in winter and
EDT in summer, so the wall-clock session boundaries below are always correct.

Sessions (ET):
- Pre-Market ("morning")   04:00 – 09:30
- Regular Hours            09:30 – 16:00
- After-Hours ("evening")  16:00 – 20:00
Closed on weekends and NYSE holidays. Known half-days close the regular session
at 13:00 (and after-hours is not held).
"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta

try:
    from zoneinfo import ZoneInfo
    ET = ZoneInfo("America/New_York")
except Exception:  # pragma: no cover - fallback if tz database is unavailable
    from datetime import timezone
    ET = timezone(timedelta(hours=-5))  # fixed EST (no DST) as a last resort

# Session boundaries (Eastern Time)
PREMARKET_OPEN = time(4, 0)
REGULAR_OPEN = time(9, 30)
REGULAR_CLOSE = time(16, 0)
AFTERHOURS_CLOSE = time(20, 0)
EARLY_CLOSE = time(13, 0)  # half-day regular close


# --- date helpers ------------------------------------------------------------
def _easter(year: int) -> date:
    """Anonymous Gregorian algorithm — used to place Good Friday."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    ell = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * ell) // 451
    month = (h + ell - 7 * m + 114) // 31
    day = ((h + ell - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """The n-th ``weekday`` (Mon=0 … Sun=6) of ``month``."""
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    last = (date(year, 12, 31) if month == 12
            else date(year, month + 1, 1) - timedelta(days=1))
    offset = (last.weekday() - weekday) % 7
    return last - timedelta(days=offset)


def _observed(d: date) -> date:
    """NYSE observance: Saturday holidays roll back to Friday, Sunday to Monday."""
    if d.weekday() == 5:
        return d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


def nyse_holidays(year: int) -> dict[date, str]:
    """Full-day NYSE market closures for ``year`` (observed dates)."""
    h: dict[date, str] = {}
    h[_observed(date(year, 1, 1))] = "New Year's Day"
    h[_nth_weekday(year, 1, 0, 3)] = "Martin Luther King Jr. Day"
    h[_nth_weekday(year, 2, 0, 3)] = "Washington's Birthday"
    h[_easter(year) - timedelta(days=2)] = "Good Friday"
    h[_last_weekday(year, 5, 0)] = "Memorial Day"
    if year >= 2022:
        h[_observed(date(year, 6, 19))] = "Juneteenth"
    h[_observed(date(year, 7, 4))] = "Independence Day"
    h[_nth_weekday(year, 9, 0, 1)] = "Labor Day"
    h[_nth_weekday(year, 11, 3, 4)] = "Thanksgiving Day"  # 4th Thursday
    h[_observed(date(year, 12, 25))] = "Christmas Day"
    return h


def nyse_early_closes(year: int) -> dict[date, str]:
    """Half-days: regular session closes at 13:00 ET."""
    e: dict[date, str] = {}
    # Day after Thanksgiving (4th Thursday + 1)
    thanksgiving = _nth_weekday(year, 11, 3, 4)
    e[thanksgiving + timedelta(days=1)] = "Day after Thanksgiving"
    # Christmas Eve, only when it's a weekday
    xmas_eve = date(year, 12, 24)
    if xmas_eve.weekday() < 5:
        e[xmas_eve] = "Christmas Eve"
    # July 3rd is a half-day only when July 4 is a weekday (Tue–Fri, so the 3rd
    # is a normal trading weekday and not itself the observed holiday).
    if date(year, 7, 4).weekday() in (1, 2, 3, 4):
        e[date(year, 7, 3)] = "Independence Day (early close)"
    return e


def is_holiday(d: date) -> str | None:
    hit = nyse_holidays(d.year).get(d)
    if hit:
        return hit
    # When Jan 1 lands on a Saturday it's observed on the prior Dec 31, which
    # belongs to the *next* year's calendar — check it for that rollover.
    if d.month == 12 and d.day == 31:
        return nyse_holidays(d.year + 1).get(d)
    return None


def is_early_close(d: date) -> str | None:
    return nyse_early_closes(d.year).get(d)


def get_market_status(now: datetime | None = None) -> dict:
    """Return the current market session and metadata, all in Eastern Time.

    Keys: ``now`` (aware ET datetime), ``tz`` ("EST"/"EDT"), ``session``
    (Pre-Market | Open | After-Hours | Closed), ``is_open`` (regular hours only),
    ``reason`` (why closed), ``holiday``, ``early_close``, and ``regular_close``.
    """
    now = now.astimezone(ET) if now is not None else datetime.now(ET)
    d = now.date()
    weekday = now.weekday()
    holiday = is_holiday(d)
    early = is_early_close(d)
    regular_close = EARLY_CLOSE if early else REGULAR_CLOSE

    base = {
        "now": now,
        "tz": now.strftime("%Z") or "ET",
        "is_weekend": weekday >= 5,
        "holiday": holiday,
        "early_close": early,
        "regular_close": regular_close,
    }

    if weekday >= 5 or holiday:
        base.update(session="Closed", is_open=False,
                    reason=holiday or "Weekend")
        return base

    t = now.time()
    if PREMARKET_OPEN <= t < REGULAR_OPEN:
        session = "Pre-Market"
    elif REGULAR_OPEN <= t < regular_close:
        session = "Open"
    elif regular_close <= t < AFTERHOURS_CLOSE:
        session = "After-Hours"
    else:
        session = "Closed"
    base.update(session=session, is_open=(session == "Open"),
                reason="" if session != "Closed" else "Outside trading hours")
    return base
