"""The user's hand-drawn FYERS trendlines (research/levels/my_lines.json): load, project, find setups.

A sloped line is two anchors (5m bar start IST, spot price). It is projected in 5m session bars
(09:15-15:30, 75 per trading day), so overnight gaps and weekends don't bend it.

Trendline rejection setup (the "tline" A+ type):
  PE: opens and closes below the line, the bar's high within TOL points of it (or through it), and a red
      candle or an upper wick of at least half the range. Mirror for CE.
  The line must already exist: the signal bar starts after the line's second anchor.
  Retire a line with "until": "<last session>" (keeps its history); "active": false drops it everywhere.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")
FILE = Path(__file__).resolve().parent.parent / "research/levels/my_lines.json"
BARS_PER_DAY = 75
TOL = 10.0


def load(path: Path = FILE) -> list[dict]:
    if not path.exists():
        return []
    return [x for x in json.loads(path.read_text()).get("lines", []) if x.get("active", True)]


def _t(s: str) -> dt.datetime:
    return dt.datetime.strptime(s, "%Y-%m-%d %H:%M").replace(tzinfo=IST)


class Clock:
    """Maps a time to a 5m session-bar index using the trading dates present in the DB."""

    def __init__(self, con):
        self.dates = [r[0] for r in con.execute(
            """SELECT DISTINCT CAST(timestamp AS DATE) FROM candles WHERE symbol='NSE:NIFTY50-INDEX'
               AND timeframe='1m' ORDER BY 1""").fetchall()]
        self.pos = {d: i for i, d in enumerate(self.dates)}

    def idx(self, t: dt.datetime) -> float | None:
        t = t.astimezone(IST)
        p = self.pos.get(t.date())
        if p is None:  # a date not yet in the DB (e.g. today before candles): one past the last
            if self.dates and t.date() > self.dates[-1]:
                p = len(self.dates)  # assume the next trading day
            else:
                return None
        mins = (t.hour * 60 + t.minute) - (9 * 60 + 15)
        return p * BARS_PER_DAY + mins / 5


def value(line: dict, t: dt.datetime, clock: Clock) -> float | None:
    if "price" in line:
        return float(line["price"])
    ia, ib, it = clock.idx(_t(line["a"][0])), clock.idx(_t(line["b"][0])), clock.idx(t)
    if None in (ia, ib, it) or ib == ia:
        return None
    pa, pb = line["a"][1], line["b"][1]
    return pa + (pb - pa) * (it - ia) / (ib - ia)


def slope(line: dict, clock: Clock) -> float:
    """Points per 5m bar (0 for horizontals)."""
    if "price" in line:
        return 0.0
    ia, ib = clock.idx(_t(line["a"][0])), clock.idx(_t(line["b"][0]))
    return 0.0 if None in (ia, ib) or ia == ib else (line["b"][1] - line["a"][1]) / (ib - ia)


def known_at(line: dict, bar_start: dt.datetime) -> bool:
    """No look-ahead: a sloped line exists only after its second anchor bar has closed.
    A retired line ("until": last session it applies) still counts on its old days, so grading keeps its history."""
    if "until" in line and bar_start.astimezone(IST).date() > dt.date.fromisoformat(line["until"]):
        return False
    if "price" in line:  # a horizontal drawn after the close counts from the next session
        return bar_start.astimezone(IST).date() > dt.date.fromisoformat(line["drawn"]) if "drawn" in line else True
    return _t(line["b"][0]) + dt.timedelta(minutes=5) <= bar_start


def rejection(line: dict, bar_start: dt.datetime, o: float, h: float, l: float, c: float,
              clock: Clock, tol: float = TOL) -> tuple[str, float] | None:
    """('PE'|'CE', line value) if this 5m bar rejects the line, else None. Value at the bar's mid-time."""
    v = value(line, bar_start + dt.timedelta(minutes=2, seconds=30), clock)
    if v is None:
        return None
    rng = max(h - l, 0.01)
    # The bar must open on the side it closes: a candle that opens on one side and closes on the
    # other crossed the line (a BREAK, which needs fuel like any breakout), not a rejection.
    if o <= v and c < v and h >= v - tol and (c < o or (h - max(o, c)) >= rng / 2):
        return "PE", v
    if o >= v and c > v and l <= v + tol and (c > o or (min(o, c) - l) >= rng / 2):
        return "CE", v
    return None
