"""Grade candidate trading rules on every saved session, using recorded option quotes.

Read-only research tool: it never places orders or writes to the DB. While the live
server is running, point --db at a backup copy (DuckDB allows only one writer).

For every signal a rule gives, it buys the ATM option of the next weekly expiry at the
first recorded ask at/after the decision time (the close of the signal 5m candle), then
walks the recorded bid: +TARGET first = win, -STOP first = loss, otherwise exit at the
15:15 bid. Quotes come from `ticks` when that strike was subscribed, else from the
~1-minute `option_chain_snapshots`. Results are gross (no costs).

Rules
  range_break  W1: a 5m close outside a range of >= --range-bars bars no wider than
               --range-width points (searched from --range-start).
  pullback     after a range break, the first green (red) 5m close following a
               --pb-min..--pb-max point pullback from the trend extreme.
  open_fail    W4: gap >= --gap-min -> first 5m close that fills half the gap;
               no gap -> first 5m close back through the open against the first drive.
  reject       setup bar at a level: a red (green) 5m bar with an upper (lower) wick of at
               least half its range, a lower high (higher low) than the previous bar, and its
               high (low) within --near points of a map level (PDH/PDL/PDC, the day open,
               data/levels/<day>.json levels and MEDIUM/MAJOR zones).
  tline        rejection candle at one of the user's own trendlines (research/levels/my_lines.json,
               see scripts/my_lines.py); only lines whose 2nd anchor closed before the signal bar.

A+ checklist (applied to every signal above; reported in its own section):
  1. trend     with the day: PE only when futures < VWAP and spot < day open (CE mirror)
  2. fuel      futures OI up >= --aplus-oi on the signal bar          (not for tline)
  3. volume    futures 5m volume >= --aplus-vol x the same-time average of up to 10 earlier sessions
               (not for tline: a quiet pullback into a respected line is the normal shape)
               (needs at least 3 earlier sessions; otherwise the signal fails as "nohist")
  4. no chase  signal bar range <= --aplus-maxbar points
  5. limit     only the first --aplus-max A+ signals of each day (one per bar)

Each signal is shown under three OI filters:
  any     no OI condition
  fut     near-month futures OI rose over the signal candle
  fut|sc  fut, OR near-ATM option OI on the trade side fell by >= --sc-min
          (call OI for CE = short covering; put OI for PE)

Usage:
  PYTHONPATH=src .venv/bin/python scripts/grade_rules.py
  PYTHONPATH=src .venv/bin/python scripts/grade_rules.py --db ~/Documents/market-2026-12-11.duckdb --start 2026-12-08
  ... --rules range_break --csv research/grades/range_break.csv
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
from dataclasses import dataclass, field
from pathlib import Path
from zoneinfo import ZoneInfo

import sys

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parent))
import my_lines  # noqa: E402

IST = ZoneInfo("Asia/Kolkata")
SPOT = "NSE:NIFTY50-INDEX"
MONTH_CODE = {10: "O", 11: "N", 12: "D"}
RULES = ("range_break", "pullback", "open_fail", "reject", "tline")
LEVELS_DIR = Path("data/levels")
FILTERS = ("any", "fut", "fut|sc")


@dataclass
class Bar:
    start: dt.datetime
    o: float
    h: float
    l: float
    c: float

    @property
    def end(self) -> dt.datetime:
        return self.start + dt.timedelta(minutes=5)


@dataclass
class Signal:
    rule: str
    day: dt.date
    time: dt.datetime  # decision time = close of the signal candle
    side: str  # CE / PE
    spot: float
    note: str
    fut_oi_chg: float | None = None
    opt_oi_chg: float | None = None
    vs_vwap: str = ""
    filters: dict = field(default_factory=dict)
    # A+ checklist
    rvol: float | None = None
    bar_range: float | None = None
    aplus: bool = False
    aplus_fail: str = ""
    # grading
    symbol: str = ""
    src: str = ""
    entry: float | None = None
    result: str = ""
    pnl: float | None = None
    best: float | None = None
    worst: float | None = None
    mins: int | None = None


def hm(t: dt.datetime) -> str:
    return t.astimezone(IST).strftime("%H:%M")


def at(day: dt.date, h: int, m: int) -> dt.datetime:
    return dt.datetime(day.year, day.month, day.day, h, m, tzinfo=IST)


class Day:
    def __init__(self, con, day: dt.date):
        self.con, self.day = con, day
        d = day.isoformat()
        rows = con.execute(
            f"""SELECT time_bucket(INTERVAL 5 MINUTE, timestamp) b, first(open ORDER BY timestamp),
                max(high), min(low), last(close ORDER BY timestamp)
                FROM candles WHERE symbol=? AND timeframe='1m' AND CAST(timestamp AS DATE)='{d}'
                AND strftime(timestamp,'%H:%M') BETWEEN '09:15' AND '15:29' GROUP BY 1 ORDER BY 1""",
            [SPOT]).fetchall()
        self.bars = [Bar(r[0].astimezone(IST), *r[1:]) for r in rows]
        self.fut = con.execute(
            f"""SELECT symbol FROM candles WHERE symbol LIKE 'NSE:NIFTY%FUT' AND timeframe='1m'
                AND CAST(timestamp AS DATE)='{d}' GROUP BY 1 ORDER BY sum(volume) DESC LIMIT 1""").fetchone()
        self.fut = self.fut[0] if self.fut else None
        self.fut_oi = {}
        if self.fut:
            self.fut_oi = {r[0].astimezone(IST): r[1] for r in con.execute(
                f"""SELECT time_bucket(INTERVAL 5 MINUTE, local_timestamp), last(oi ORDER BY local_timestamp)
                    FROM ticks WHERE symbol=? AND CAST(local_timestamp AS DATE)='{d}' AND oi IS NOT NULL
                    GROUP BY 1""", [self.fut]).fetchall()}
        # futures VWAP per 5m bucket end (cumulative from the open)
        self.vwap = {}
        if self.fut:
            cum_pv = cum_v = 0.0
            for b, pv, v in con.execute(
                    f"""SELECT time_bucket(INTERVAL 5 MINUTE, timestamp), sum((high+low+close)/3*volume), sum(volume)
                        FROM candles WHERE symbol=? AND timeframe='1m' AND CAST(timestamp AS DATE)='{d}'
                        AND strftime(timestamp,'%H:%M') BETWEEN '09:15' AND '15:29' GROUP BY 1 ORDER BY 1""",
                    [self.fut]).fetchall():
                cum_pv += pv or 0
                cum_v += v or 0
                self.vwap[b.astimezone(IST)] = (cum_pv / cum_v) if cum_v else None
        self.fut_close = {r[0].astimezone(IST): r[1] for r in con.execute(
            f"""SELECT time_bucket(INTERVAL 5 MINUTE, timestamp), last(close ORDER BY timestamp) FROM candles
                WHERE symbol=? AND timeframe='1m' AND CAST(timestamp AS DATE)='{d}' GROUP BY 1""",
            [self.fut]).fetchall()} if self.fut else {}
        exp = con.execute(
            f"""SELECT min(expiry) FILTER (WHERE expiry > DATE '{d}'), min(expiry) FROM option_chain_snapshots
                WHERE underlying='NIFTY' AND CAST(timestamp AS DATE)='{d}'""").fetchone()
        self.expiry = exp[0] or exp[1]
        self.snaps = con.execute(
            f"""SELECT snapshot_id, timestamp FROM option_chain_snapshots WHERE underlying='NIFTY'
                AND expiry=? AND CAST(timestamp AS DATE)='{d}' ORDER BY timestamp""",
            [self.expiry]).fetchall() if self.expiry else []
        prev = con.execute(
            f"""SELECT last(close ORDER BY timestamp) FROM candles WHERE symbol=? AND timeframe='1m'
                AND CAST(timestamp AS DATE)=(SELECT max(CAST(timestamp AS DATE)) FROM candles
                    WHERE symbol=? AND timeframe='1m' AND CAST(timestamp AS DATE) < DATE '{d}')
                AND strftime(timestamp,'%H:%M') <= '15:29'""", [SPOT, SPOT]).fetchone()
        self.pdc = prev[0] if prev else None
        # futures 5m volume, keyed by bar start
        self.fut_vol = {r[0].astimezone(IST): r[1] for r in con.execute(
            f"""SELECT time_bucket(INTERVAL 5 MINUTE, timestamp), sum(volume) FROM candles
                WHERE symbol=? AND timeframe='1m' AND CAST(timestamp AS DATE)='{d}' GROUP BY 1""",
            [self.fut]).fetchall()} if self.fut else {}
        self.levels = self._levels()

    def _levels(self) -> list[float]:
        """Map levels for the reject rule: PDH/PDL/PDC, day open, and the pre-market levels file."""
        d = self.day.isoformat()
        lv = []
        pd = self.con.execute(
            f"""SELECT max(high), min(low) FROM candles WHERE symbol=? AND timeframe='1m'
                AND CAST(timestamp AS DATE)=(SELECT max(CAST(timestamp AS DATE)) FROM candles
                    WHERE symbol=? AND timeframe='1m' AND CAST(timestamp AS DATE) < DATE '{d}')
                AND strftime(timestamp,'%H:%M') BETWEEN '09:15' AND '15:29'""", [SPOT, SPOT]).fetchone()
        lv += [x for x in (pd or ()) if x] + ([self.pdc] if self.pdc else [])
        if self.bars:
            lv.append(self.bars[0].o)
        f = LEVELS_DIR / f"{d}.json"
        if f.exists():
            m = json.loads(f.read_text())
            lv += [x["price"] for x in m.get("immediate", [])]
            for z in m.get("zones", []):
                if z.get("strength") in ("MEDIUM", "MAJOR"):
                    lv += [z["low"], z["high"]]
        return sorted(set(round(x, 2) for x in lv))

    # --- context -------------------------------------------------------------------------
    def fut_oi_change(self, bar: Bar) -> float | None:
        prev = [k for k in self.fut_oi if k < bar.start]
        if bar.start not in self.fut_oi or not prev:
            return None
        return self.fut_oi[bar.start] - self.fut_oi[max(prev)]

    def snap_at(self, t: dt.datetime):
        """Last chain snapshot at or before t."""
        best = None
        for sid, ts in self.snaps:
            if ts <= t:
                best = sid
            else:
                break
        return best

    def opt_oi_change(self, bar: Bar, side: str, spot: float) -> float | None:
        a, b = self.snap_at(bar.start), self.snap_at(bar.end)
        if not a or not b or a == b:
            return None
        atm = round(spot / 50) * 50
        col = "call_oi" if side == "CE" else "put_oi"
        q = f"SELECT sum({col}) FROM option_chain_strikes WHERE snapshot_id=? AND strike BETWEEN ? AND ?"
        oa = self.con.execute(q, [a, atm - 100, atm + 100]).fetchone()[0]
        ob = self.con.execute(q, [b, atm - 100, atm + 100]).fetchone()[0]
        return None if oa is None or ob is None else ob - oa

    # --- grading -------------------------------------------------------------------------
    def option_symbol(self, strike: int, side: str) -> str:
        e = self.expiry
        return f"NSE:NIFTY{e:%y}{MONTH_CODE.get(e.month, str(e.month))}{e:%d}{strike}{side}"

    def quotes(self, strike: int, side: str, t0: dt.datetime, t1: dt.datetime):
        sym = self.option_symbol(strike, side)
        rows = self.con.execute(
            """SELECT local_timestamp, bid, ask FROM ticks WHERE symbol=? AND local_timestamp>=? AND
               local_timestamp<=? AND bid>0 AND ask>0 ORDER BY local_timestamp""", [sym, t0, t1]).fetchall()
        if rows and (rows[0][0] - t0) <= dt.timedelta(minutes=2):
            return sym, "ticks", rows
        p = "call" if side == "CE" else "put"
        rows = self.con.execute(
            f"""SELECT s.timestamp, k.{p}_bid, k.{p}_ask FROM option_chain_snapshots s
                JOIN option_chain_strikes k USING (snapshot_id)
                WHERE s.underlying='NIFTY' AND s.expiry=? AND k.strike=? AND s.timestamp>=? AND s.timestamp<=?
                AND k.{p}_bid>0 AND k.{p}_ask>0 ORDER BY s.timestamp""",
            [self.expiry, strike, t0, t1]).fetchall()
        return sym, "chain", rows

    def grade(self, s: Signal, target: float, stop: float, exit_hm=(15, 15)):
        strike = int(round(s.spot / 50) * 50)
        sym, src, rows = self.quotes(strike, s.side, s.time, at(self.day, *exit_hm))
        s.symbol, s.src = sym.split(":")[1][-7:], src
        if not rows or (rows[0][0] - s.time) > dt.timedelta(minutes=3):
            s.result = "no quote"
            return
        t_in, _, ask = rows[0]
        s.entry = ask
        best = worst = 0.0
        for ts, bid, _ in rows[1:]:
            d = bid - ask
            best, worst = max(best, d), min(worst, d)
            if d >= target or d <= -stop:
                s.result = "TARGET" if d >= target else "STOP"
                s.pnl = target if d >= target else -stop
                s.mins = int((ts - t_in).total_seconds() // 60)
                break
        else:
            last = rows[-1][1] - ask
            s.result, s.pnl = "15:15 exit", round(last, 2)
            s.mins = int((rows[-1][0] - t_in).total_seconds() // 60)
        s.best, s.worst = round(best, 1), round(worst, 1)


# --- rules -----------------------------------------------------------------------------
def in_window(t: dt.datetime, day: dt.date, a=(9, 30), b=(14, 30)) -> bool:
    return at(day, *a) <= t <= at(day, *b)


def range_breaks(D: Day, a) -> list[Signal]:
    out, bars = [], D.bars
    rs = at(D.day, *map(int, a.range_start.split(":")))
    anchor = next((i for i, b in enumerate(bars) if b.start >= rs), len(bars))
    for i in range(anchor + 1, len(bars)):
        j = anchor
        while j < i and max(b.h for b in bars[j:i]) - min(b.l for b in bars[j:i]) > a.range_width:
            j += 1
        if i - j < a.range_bars:
            continue
        hi, lo = max(b.h for b in bars[j:i]), min(b.l for b in bars[j:i])
        b = bars[i]
        side = "CE" if b.c > hi else "PE" if b.c < lo else None
        if not side:
            continue
        if in_window(b.end, D.day):
            out.append(Signal("range_break", D.day, b.end, side, b.c,
                              f"{lo:.0f}-{hi:.0f} since {hm(bars[j].start)}, close {b.c:.0f}"))
        anchor = i + 1
    return out


def pullbacks(D: Day, a, breaks: list[Signal]) -> list[Signal]:
    out, bars = [], D.bars
    for n, brk in enumerate(breaks):
        stop_at = breaks[n + 1].time if n + 1 < len(breaks) else bars[-1].end
        up = brk.side == "CE"
        idx = [i for i, b in enumerate(bars) if brk.time <= b.start < stop_at]
        if not idx:
            continue
        ext = bars[idx[0] - 1].h if up else bars[idx[0] - 1].l
        pb, armed = None, True
        for i in idx:
            b = bars[i]
            if (b.h > ext) if up else (b.l < ext):
                ext, pb, armed = (b.h if up else b.l), None, True
                continue
            far = b.l if up else b.h
            pb = far if pb is None else (min(pb, far) if up else max(pb, far))
            depth = (ext - pb) if up else (pb - ext)
            if depth > a.pb_max:
                armed = False
            turn = (b.c > b.o and b.c > bars[i - 1].c) if up else (b.c < b.o and b.c < bars[i - 1].c)
            if armed and a.pb_min <= depth <= a.pb_max and turn and in_window(b.end, D.day):
                out.append(Signal("pullback", D.day, b.end, brk.side, b.c,
                                  f"ext {ext:.0f}, pullback {depth:.0f} to {pb:.0f}, close {b.c:.0f}"))
                armed = False
    return out


def open_fail(D: Day, a) -> list[Signal]:
    bars = D.bars
    if len(bars) < 4:
        return []
    o = bars[0].o
    gap = (o - D.pdc) if D.pdc else 0.0
    for b in bars[2:]:
        if b.end > at(D.day, 10, 15):
            break
        if b.end < at(D.day, 9, 30):
            continue
        if abs(gap) >= a.gap_min:
            half = o - gap / 2
            if (gap < 0 and b.c >= half) or (gap > 0 and b.c <= half):
                return [Signal("open_fail", D.day, b.end, "CE" if gap < 0 else "PE", b.c,
                               f"gap {gap:+.0f} (open {o:.0f}, PDC {D.pdc:.0f}), half-fill close {b.c:.0f}")]
        else:
            first = bars[:3]
            up = (max(x.h for x in first) - o) > (o - min(x.l for x in first))
            if (up and b.c < o) or (not up and b.c > o):
                return [Signal("open_fail", D.day, b.end, "PE" if up else "CE", b.c,
                               f"drive {'up' if up else 'down'} failed, close {b.c:.0f} through open {o:.0f}")]
    return []


def rejects(D: Day, a) -> list[Signal]:
    out, bars = [], D.bars
    for i in range(1, len(bars)):
        b, p = bars[i], bars[i - 1]
        rng = b.h - b.l
        if rng < 10 or not in_window(b.end, D.day):
            continue
        if b.c < b.o and (b.h - b.o) >= rng / 2 and b.h < p.h:
            side, edge = "PE", b.h
        elif b.c > b.o and (b.o - b.l) >= rng / 2 and b.l > p.l:
            side, edge = "CE", b.l
        else:
            continue
        lvl = min(D.levels, key=lambda x: abs(x - edge), default=None)
        if lvl is None or abs(lvl - edge) > a.near:
            continue
        out.append(Signal("reject", D.day, b.end, side, b.c,
                          f"{'high' if side == 'PE' else 'low'} {edge:.0f} at level {lvl:.0f}, close {b.c:.0f}"))
    return out


def tlines(D: Day, clock, lines) -> list[Signal]:
    out = []
    for b in D.bars:
        if not in_window(b.end, D.day):
            continue
        seen = set()
        for ln in lines:
            if not my_lines.known_at(ln, b.start):
                continue
            r = my_lines.rejection(ln, b.start, b.o, b.h, b.l, b.c, clock)
            if r and r[0] not in seen:
                seen.add(r[0])
                out.append(Signal("tline", D.day, b.end, r[0], b.c,
                                  f"{ln['id']} ({ln.get('name', '')}) at {r[1]:.0f}, H/L {b.h:.0f}/{b.l:.0f}, close {b.c:.0f}"))
    return out


def tod_avg(history: list[dict], start: dt.datetime) -> float | None:
    """Average futures volume of the same 5m slot over earlier sessions."""
    k = start.strftime("%H:%M")
    v = [h[k] for h in history if h.get(k)]
    return sum(v) / len(v) if len(v) >= 3 else None  # fewer than 3 sessions is too noisy


def check_aplus(D: Day, sigs: list[Signal], history: list[dict], a):
    """Mark A+ signals: with the trend, fresh futures OI, real volume, not a chase bar; cap per day."""
    taken = set()
    for s in sorted(sigs, key=lambda x: x.time):
        bar = next(b for b in D.bars if b.end == s.time)
        avg = tod_avg(history, bar.start)
        vol = D.fut_vol.get(bar.start)
        s.rvol = round(vol / avg, 1) if vol and avg else None
        s.bar_range = round(bar.h - bar.l, 1)
        fails = []
        v, fc = D.vwap.get(bar.start), D.fut_close.get(bar.start)
        below = (fc < v) if v and fc else None
        under_open = bar.c < D.bars[0].o
        if below is None or (s.side == "PE") != below or (s.side == "PE") != under_open:
            fails.append("trend")
        if s.rule != "tline":  # trendline rejections need the line + trend, not fuel
            if s.fut_oi_chg is None or s.fut_oi_chg < a.aplus_oi:
                fails.append("oi")
            if s.rvol is None:
                fails.append("nohist")
            elif s.rvol < a.aplus_vol:
                fails.append("vol")
        if s.bar_range > a.aplus_maxbar:
            fails.append("chase")
        if not fails:
            if s.time in taken:
                fails.append("dup")
            elif len(taken) >= a.aplus_max:
                fails.append("cap")
        s.aplus, s.aplus_fail = not fails, ",".join(fails)
        if s.aplus:
            taken.add(s.time)


def enrich(D: Day, s: Signal, a):
    bar = next(b for b in D.bars if b.end == s.time)
    s.fut_oi_chg = D.fut_oi_change(bar)
    s.opt_oi_chg = D.opt_oi_change(bar, s.side, s.spot)
    v, fc = D.vwap.get(bar.start), D.fut_close.get(bar.start)
    if v and fc:
        above = fc > v
        s.vs_vwap = "with" if above == (s.side == "CE") else "AGAINST"
    fut_ok = s.fut_oi_chg is not None and s.fut_oi_chg > 0
    sc_ok = s.opt_oi_chg is not None and s.opt_oi_chg <= -a.sc_min
    s.filters = {"any": True, "fut": fut_ok, "fut|sc": fut_ok or sc_ok}


# --- report ----------------------------------------------------------------------------
def fmt_k(x):
    return "-" if x is None else f"{x / 1000:+.0f}k"


def report(sigs: list[Signal], rules):
    for rule in rules:
        rs = [s for s in sigs if s.rule == rule]
        print(f"\n## {rule}  ({len(rs)} signals)\n")
        print(f"{'date':6} {'time':5} {'opt':8} {'src':5} {'entry':>7} {'result':10} {'pnl':>6} {'best':>6} "
              f"{'worst':>6} {'min':>4} {'futOI':>6} {'optOI':>7} {'vwap':7} {'fut':3} {'f|sc':4}  note")
        for s in rs:
            e = f"{s.entry:.2f}" if s.entry else "-"
            p = f"{s.pnl:+.1f}" if s.pnl is not None else "-"
            print(f"{s.day:%d %b} {hm(s.time)} {s.symbol:8} {s.src:5} {e:>7} {s.result:10} {p:>6} "
                  f"{s.best if s.best is not None else '-':>6} {s.worst if s.worst is not None else '-':>6} "
                  f"{s.mins if s.mins is not None else '-':>4} {fmt_k(s.fut_oi_chg):>6} {fmt_k(s.opt_oi_chg):>7} "
                  f"{s.vs_vwap:7} {'y' if s.filters.get('fut') else '.':3} {'y' if s.filters.get('fut|sc') else '.':4}  {s.note}")
        print(f"\n  {'filter':10} {'trades':>6} {'win':>4} {'loss':>4} {'other':>5} {'net pts':>8} {'win%':>5}")
        for f in FILTERS:
            for vw in ("", "+vwap"):
                g = [s for s in rs if s.filters.get(f) and s.pnl is not None and (not vw or s.vs_vwap == "with")]
                w = sum(s.result == "TARGET" for s in g)
                l = sum(s.result == "STOP" for s in g)
                net = sum(s.pnl for s in g)
                pct = f"{100 * w / (w + l):.0f}" if w + l else "-"
                print(f"  {f + vw:10} {len(g):>6} {w:>4} {l:>4} {len(g) - w - l:>5} {net:>+8.1f} {pct:>5}")


def report_aplus(sigs: list[Signal], a):
    rs = sorted((s for s in sigs if s.aplus), key=lambda s: s.time)
    print(f"\n## A+ checklist  ({len(rs)} of {len(sigs)} signals pass: trend, fut OI >= {a.aplus_oi / 1000:g}k, "
          f"vol >= {a.aplus_vol:g}x same-time avg, bar <= {a.aplus_maxbar:g} pts, max {a.aplus_max}/day)\n")
    print(f"{'date':6} {'time':5} {'rule':11} {'opt':8} {'entry':>7} {'result':10} {'pnl':>6} {'best':>6} "
          f"{'worst':>6} {'min':>4} {'futOI':>6} {'rvol':>5} {'bar':>4}  note")
    for s in rs:
        e = f"{s.entry:.2f}" if s.entry else "-"
        p = f"{s.pnl:+.1f}" if s.pnl is not None else "-"
        print(f"{s.day:%d %b} {hm(s.time)} {s.rule:11} {s.symbol:8} {e:>7} {s.result:10} {p:>6} "
              f"{s.best if s.best is not None else '-':>6} {s.worst if s.worst is not None else '-':>6} "
              f"{s.mins if s.mins is not None else '-':>4} {fmt_k(s.fut_oi_chg):>6} {s.rvol or '-':>5} "
              f"{s.bar_range:>4.0f}  {s.note}")
    g = [s for s in rs if s.pnl is not None]
    w = sum(s.result == "TARGET" for s in g)
    l = sum(s.result == "STOP" for s in g)
    pct = f"{100 * w / (w + l):.0f}" if w + l else "-"
    days = len({s.day for s in sigs})
    print(f"\n  A+ trades {len(g)} over {days} sessions: {w} win / {l} loss / {len(g) - w - l} other, "
          f"net {sum(s.pnl for s in g):+.1f} pts, win% {pct}")
    rest = [s for s in sigs if not s.aplus and s.pnl is not None]
    print(f"  all other signals {len(rest)}: net {sum(s.pnl for s in rest):+.1f} pts")
    why = {}
    for s in sigs:
        for f in filter(None, s.aplus_fail.split(",")):
            why[f] = why.get(f, 0) + 1
    print("  failed checks (a signal can fail several): " + ", ".join(f"{k} {v}" for k, v in sorted(why.items())))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default="data/market.duckdb")
    ap.add_argument("--start", type=dt.date.fromisoformat)
    ap.add_argument("--end", type=dt.date.fromisoformat)
    ap.add_argument("--rules", default=",".join(RULES))
    ap.add_argument("--target", type=float, default=20)
    ap.add_argument("--stop", type=float, default=20)
    ap.add_argument("--range-start", default="10:00")
    ap.add_argument("--range-width", type=float, default=100)
    ap.add_argument("--range-bars", type=int, default=9, help="min bars (5m) in the range; 9 = 45 min")
    ap.add_argument("--pb-min", type=float, default=25)
    ap.add_argument("--pb-max", type=float, default=50)
    ap.add_argument("--gap-min", type=float, default=40)
    ap.add_argument("--sc-min", type=float, default=1_000_000, help="near-ATM option OI drop that counts as covering")
    ap.add_argument("--near", type=float, default=15, help="reject rule: max points from the wick to a map level")
    ap.add_argument("--aplus-oi", type=float, default=10_000, help="A+: min futures OI rise on the signal bar")
    ap.add_argument("--aplus-vol", type=float, default=1.0, help="A+: min futures volume vs same-time average")
    ap.add_argument("--aplus-maxbar", type=float, default=40, help="A+: max signal bar range (no chasing)")
    ap.add_argument("--aplus-max", type=int, default=3, help="A+: max signals per day")
    ap.add_argument("--csv", help="also write all graded signals to this CSV")
    a = ap.parse_args()
    rules = [r for r in a.rules.split(",") if r]
    bad = set(rules) - set(RULES)
    if bad:
        ap.error(f"unknown rules {bad}; choose from {RULES}")

    con = duckdb.connect(str(Path(a.db).expanduser()), read_only=True)
    con.execute("SET TimeZone='Asia/Kolkata'")
    days = [r[0] for r in con.execute(
        """SELECT CAST(timestamp AS DATE) d FROM option_chain_snapshots WHERE underlying='NIFTY'
           AND strftime(timestamp,'%H:%M') BETWEEN '09:15' AND '15:30' GROUP BY 1 HAVING count(*) > 100
           ORDER BY 1""").fetchall()]
    days = [d for d in days if (not a.start or d >= a.start) and (not a.end or d <= a.end)]
    print(f"# Rule grades: {days[0]} .. {days[-1]} ({len(days)} sessions) | ATM option, next weekly expiry, "
          f"buy ask -> +{a.target:g}/-{a.stop:g} on bid, exit 15:15 | gross")
    sigs, history = [], []
    clock, lines = my_lines.Clock(con), my_lines.load()
    for d in days:
        D = Day(con, d)
        if len(D.bars) < 20:
            continue
        brk = range_breaks(D, a)
        day_sigs = (brk if "range_break" in rules else []) + \
                   (pullbacks(D, a, brk) if "pullback" in rules else []) + \
                   (open_fail(D, a) if "open_fail" in rules else []) + \
                   (rejects(D, a) if "reject" in rules else []) + \
                   (tlines(D, clock, lines) if "tline" in rules else [])
        for s in day_sigs:
            enrich(D, s, a)
            D.grade(s, a.target, a.stop)
        check_aplus(D, day_sigs, history[-10:], a)
        history.append({k.strftime("%H:%M"): v for k, v in D.fut_vol.items()})
        sigs += day_sigs
    report(sigs, rules)
    report_aplus(sigs, a)
    if a.csv:
        Path(a.csv).parent.mkdir(parents=True, exist_ok=True)
        with open(a.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["rule", "date", "time", "side", "spot", "option", "src", "entry", "result", "pnl", "best",
                        "worst", "mins", "fut_oi_chg", "opt_oi_chg", "vs_vwap", "fut_ok", "fut_or_sc_ok",
                        "rvol", "bar_range", "aplus", "aplus_fail", "note"])
            for s in sigs:
                w.writerow([s.rule, s.day, hm(s.time), s.side, s.spot, s.symbol, s.src, s.entry, s.result, s.pnl,
                            s.best, s.worst, s.mins, s.fut_oi_chg, s.opt_oi_chg, s.vs_vwap,
                            s.filters.get("fut"), s.filters.get("fut|sc"), s.rvol, s.bar_range, s.aplus,
                            s.aplus_fail, s.note])
        print(f"\nwrote {a.csv}")


if __name__ == "__main__":
    main()
