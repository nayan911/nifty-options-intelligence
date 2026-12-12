"""NIFTY support/resistance map for the day: immediate levels, long-running zones, trend lines.

Builds, from NIFTY spot (and near-month futures) history fetched from FYERS:
  * IMMEDIATE levels: previous day open/high/low/close/mid, the day before's high/low, previous
    week and month high/low/close, this week's open/high/low, unfilled opening gaps, futures
    previous-day high/low/close, and 15-minute swing zones from the last 3 sessions.
  * LONG-RUNNING S/R ZONES: confirmed swing pivots on the daily chart (~3 years) and the 60-minute
    chart (~9 months), merged into zones, scored by reactions, timeframe, role reversal and recency.
  * TREND LINES on the daily and 60-minute charts: anchored on confirmed pivots, wicks may touch
    within a tolerance, closes may not cross between the anchors. CONFIRMED = >= 3 touches;
    UNCONFIRMED = the 2-point line through the latest swing highs / lows (what you'd draw first).

Intraday bars are fetched at 15 minutes and anything at/after 15:30 is dropped: FYERS folds the
post-close closing print (e.g. 7 Dec 25921.20 at 15:38, never traded in the session) into its 60m
and daily candles. 60m and daily bars are rebuilt from the clean 15m session bars.

Output: research/levels/<date>.md (the map) and data/levels/<date>.json (for live checks).
History is cached in data/levels/history.duckdb so re-runs only fetch the newest bars.

Usage (any time after the FYERS login, before 09:15):
    PYTHONPATH=src .venv/bin/python scripts/major_levels.py [--date 2026-12-09] [--refetch]
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytz

IST = pytz.timezone("Asia/Kolkata")
SPOT = "NSE:NIFTY50-INDEX"
ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "levels" / "history.duckdb"

# History span and FYERS request chunk per resolution (daily <= 366 days, intraday <= 100 days)
SPAN_DAYS = {"D": 365 * 3, "15": 270}
CHUNK_DAYS = {"D": 360, "15": 95}

# Pivot confirmation (bars each side). Daily 5 = major turn, 3 = minor; 60m 6 bars ~ 1 session.
PIVOT_K = {"D": [5, 3], "60": [6]}
TF_WEIGHT = {("D", 5): 3.0, ("D", 3): 2.0, ("60", 6): 1.0}
SESSION_OPEN, SESSION_END = pd.Timestamp("09:15").time(), pd.Timestamp("15:30").time()


# ----------------------------------------------------------------------------------------- data
def fetch(symbol: str, resolution: str, end: date, refetch: bool = False) -> pd.DataFrame:
    """Bars for `symbol` (cache + whatever is missing from FYERS), strictly before `end`."""
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    db = duckdb.connect(str(CACHE))
    db.execute("CREATE TABLE IF NOT EXISTS bars (sym VARCHAR, res VARCHAR, ts TIMESTAMP, o DOUBLE, h DOUBLE, "
               "l DOUBLE, c DOUBLE, v DOUBLE, PRIMARY KEY (sym, res, ts))")
    if refetch:
        db.execute("DELETE FROM bars WHERE sym = ? AND res = ?", [symbol, resolution])
    start = end - timedelta(days=SPAN_DAYS[resolution])
    last = db.execute("SELECT max(ts) FROM bars WHERE sym = ? AND res = ?", [symbol, resolution]).fetchone()[0]
    a = max(start, (last.date() - timedelta(days=5)) if last else start)  # re-fetch the newest days
    if a < end:
        from nifty_engine.data.fyers.auth import FyersAuthProvider
        from nifty_engine.data.fyers.rest_client import FyersRestClient
        cl = FyersRestClient(auth_provider=FyersAuthProvider())._get_client()
        while a < end:
            b = min(a + timedelta(days=CHUNK_DAYS[resolution]), end - timedelta(days=1))
            r = cl.history(data={"symbol": symbol, "resolution": resolution, "date_format": "1",
                                 "range_from": a.isoformat(), "range_to": b.isoformat(), "cont_flag": "1"})
            if r.get("s") != "ok":
                raise RuntimeError(f"FYERS history {symbol} {resolution} {a}..{b}: {r.get('message')}")
            rows = [(symbol, resolution, datetime.fromtimestamp(x[0], IST).replace(tzinfo=None), *x[1:5],
                     x[5] if len(x) > 5 else 0) for x in (r.get("candles") or [])]
            if rows:
                db.executemany("INSERT OR REPLACE INTO bars VALUES (?,?,?,?,?,?,?,?)", rows)
            a = b + timedelta(days=1)
            time.sleep(1.3)  # FYERS: 50 requests/min
    df = db.execute("SELECT ts, o, h, l, c FROM bars WHERE sym = ? AND res = ? AND ts >= ? AND ts < ? ORDER BY ts",
                    [symbol, resolution, start, datetime.combine(end, datetime.min.time())]).df()
    db.close()
    if resolution != "D":
        df = df[(df.ts.dt.time >= SESSION_OPEN) & (df.ts.dt.time < SESSION_END)]
    return df.reset_index(drop=True)


def resample(m15: pd.DataFrame, rule: str) -> pd.DataFrame:
    """60m bars anchored at 09:15 ('60min') or daily session bars ('D') from clean 15m bars."""
    g = m15.set_index("ts")
    if rule == "D":
        keys = g.index.normalize()
    else:
        keys = g.index.normalize() + pd.Timedelta(minutes=555) + \
            ((g.index - g.index.normalize() - pd.Timedelta(minutes=555)) // pd.Timedelta(hours=1)) * pd.Timedelta(hours=1)
    out = g.groupby(keys).agg(o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last"))
    return out.rename_axis("ts").reset_index()


def session_daily(daily: pd.DataFrame, m15: pd.DataFrame) -> pd.DataFrame:
    """FYERS daily bars before the 15m history starts, session-built daily bars after."""
    clean = resample(m15, "D")
    old = daily.assign(ts=daily.ts.dt.normalize())
    old = old[old.ts < clean.ts.min()]
    return pd.concat([old, clean], ignore_index=True).sort_values("ts").reset_index(drop=True)


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df.c.shift()
    tr = pd.concat([df.h - df.l, (df.h - pc).abs(), (df.l - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()


def pivots(df: pd.DataFrame, k: int) -> list[tuple[int, str, float]]:
    """Confirmed swing pivots: (bar index, 'H'|'L', price). A pivot needs k bars on BOTH sides."""
    out = []
    h, l = df.h.values, df.l.values
    for i in range(k, len(df) - k):
        if h[i] == h[i - k:i + k + 1].max() and (h[i] > h[i - k:i]).all():
            out.append((i, "H", float(h[i])))
        if l[i] == l[i - k:i + k + 1].min() and (l[i] < l[i - k:i]).all():
            out.append((i, "L", float(l[i])))
    return out


def near_month_future(today: date) -> str | None:
    try:
        from nifty_engine.data.fyers.instrument_master import FyersInstrumentMaster
        m = FyersInstrumentMaster()
        m.load_master()
        return m.resolve_future("NIFTY")
    except Exception as e:  # futures levels are optional context
        print(f"[WARN] futures not resolved ({e}); skipping futures levels")
        return None


# ------------------------------------------------------------------------------- immediate levels
@dataclass
class Level:
    price: float
    label: str
    group: str  # DAY | WEEK | MONTH | GAP | FUT | SWING15 | ROUND


def immediate_levels(daily: pd.DataFrame, m15: pd.DataFrame, fut15: pd.DataFrame | None,
                     today: date) -> list[Level]:
    L: list[Level] = []
    d = daily.copy()
    pd1, pd2 = d.iloc[-1], d.iloc[-2]
    L += [Level(pd1.h, "PDH (prev day high)", "DAY"), Level(pd1.l, "PDL (prev day low)", "DAY"),
          Level(pd1.c, "PDC (prev day close)", "DAY"), Level(pd1.o, "PDO (prev day open)", "DAY"),
          Level(round((pd1.h + pd1.l) / 2, 2), "PD mid", "DAY"),
          Level(pd2.h, f"{pd2.ts:%d %b} high", "DAY"), Level(pd2.l, f"{pd2.ts:%d %b} low", "DAY")]

    # Weeks/months: completed ones before today's week/month, plus this week so far
    wk = d.ts.dt.to_period("W-SUN")
    this_wk = pd.Timestamp(today).to_period("W-SUN")
    prev = d[wk < this_wk]
    if len(prev):
        pw = prev[wk[prev.index] == wk[prev.index].max()]
        L += [Level(pw.h.max(), "PWH (prev week high)", "WEEK"), Level(pw.l.min(), "PWL (prev week low)", "WEEK"),
              Level(pw.c.iloc[-1], "PWC (prev week close)", "WEEK")]
    cw = d[wk == this_wk]
    if len(cw):
        L += [Level(cw.o.iloc[0], "This week open", "WEEK"), Level(cw.h.max(), "This week high", "WEEK"),
              Level(cw.l.min(), "This week low", "WEEK")]
    mo = d.ts.dt.to_period("M")
    pm = d[mo == pd.Timestamp(today).to_period("M") - 1]
    if len(pm):
        L += [Level(pm.h.max(), "PMH (prev month high)", "MONTH"), Level(pm.l.min(), "PML (prev month low)", "MONTH"),
              Level(pm.c.iloc[-1], "PMC (prev month close)", "MONTH")]

    # Unfilled opening gaps in the last 20 sessions: prev close never traded again since the gap
    tail = d.iloc[-21:].reset_index(drop=True)
    for i in range(1, len(tail)):
        pc, op = tail.c.iloc[i - 1], tail.o.iloc[i]
        if abs(op - pc) < 30:
            continue
        after = tail.iloc[i:]
        filled = (after.l.min() <= pc) if op > pc else (after.h.max() >= pc)
        if not filled:
            L.append(Level(pc, f"Unfilled gap {'up' if op > pc else 'down'} {tail.ts.iloc[i]:%d %b} "
                               f"({pc:.0f}→{op:.0f}), fill level", "GAP"))

    # Futures previous-day H/L/C, converted to spot terms with yesterday's closing basis
    # (futures trade ~100-150 points above spot; the ladder is in spot points)
    if fut15 is not None and len(fut15):
        fd = resample(fut15, "D").iloc[-1]
        basis = fd.c - pd1.c
        for v, nm in ((fd.h, "FUT PDH"), (fd.l, "FUT PDL"), (fd.c, "FUT PDC")):
            L.append(Level(round(v - basis, 2), f"{nm} {v:.0f} (spot eq., basis {basis:.0f})", "FUT"))

    # 15m swing pivots (k=3) from the last 3 sessions
    days = sorted(m15.ts.dt.normalize().unique())[-3:]
    recent = m15[m15.ts.dt.normalize().isin(days)].reset_index(drop=True)
    for i, t, p in pivots(recent, 3):
        L.append(Level(p, f"15m swing {'high' if t == 'H' else 'low'} {recent.ts.iloc[i]:%d %b %H:%M}", "SWING15"))
    return L


def ladder(levels: list[Level], ref: float, span: float, merge: float) -> list[tuple[float, float, list[str]]]:
    """Merge levels within `merge` points into one rung: (low, high, labels), within ref +/- span."""
    lv = sorted([x for x in levels if abs(x.price - ref) <= span], key=lambda x: x.price)
    rungs: list[list[Level]] = []
    for x in lv:
        if rungs and x.price - rungs[-1][0].price <= merge:
            rungs[-1].append(x)
        else:
            rungs.append([x])
    return [(min(x.price for x in r), max(x.price for x in r), [x.label for x in r]) for r in rungs]


# ---------------------------------------------------------------------------------------- zones
@dataclass
class Zone:
    low: float
    high: float
    mid: float
    score: float
    strength: str
    pivots: int
    highs: int
    lows: int
    tests: int
    rejections: int
    last_touch: str
    role_reversal: bool
    sources: list = field(default_factory=list)


def zone_tol(daily: pd.DataFrame) -> float:
    """Merge distance: 8% of the median daily ATR over the last 60 days, clamped to 15-30 points."""
    return float(min(30.0, max(15.0, 0.08 * atr(daily).iloc[-60:].median())))


def build_zones(daily: pd.DataFrame, hourly: pd.DataFrame, today: date) -> list[Zone]:
    tol = zone_tol(daily)
    pts = []  # (price, type, weight, date, source)
    for res, df in (("D", daily), ("60", hourly)):
        for k in PIVOT_K[res]:
            for i, t, p in pivots(df, k):
                pts.append((p, t, TF_WEIGHT[(res, k)], df.ts.iloc[i].date(), f"{res}{k}"))
    best = {}  # daily k=3 pivots include the k=5 ones: keep the strongest record per (date, type, price)
    for p in pts:
        key = (p[3], p[1], round(p[0], 1))
        if key not in best or p[2] > best[key][2]:
            best[key] = p
    pts = sorted(best.values(), key=lambda x: x[0])

    clusters, cur = [], [pts[0]]
    for p in pts[1:]:  # single-linkage on price, capped at 2 x tol total width
        if p[0] - cur[-1][0] <= tol and p[0] - cur[0][0] <= 2 * tol:
            cur.append(p)
        else:
            clusters.append(cur)
            cur = [p]
    clusters.append(cur)

    zones = []
    for cl in clusters:
        prices = [p[0] for p in cl]
        lo, hi = min(prices), max(prices)
        if hi - lo < 10:
            m = (hi + lo) / 2
            lo, hi = m - 5, m + 5
        # Daily bars of the last ~6 months that traded into the zone; a rejection closes back out on
        # the side it came from.
        tests = rej = 0
        last_touch = max(p[3] for p in cl)
        for i in range(max(1, len(daily) - 125), len(daily)):
            r = daily.iloc[i]
            if r.h >= lo and r.l <= hi:
                tests += 1
                prev = daily.c.iloc[i - 1]
                if (prev > hi and r.c > hi) or (prev < lo and r.c < lo):
                    rej += 1
                last_touch = max(last_touch, r.ts.date())
        n_h = sum(1 for p in cl if p[1] == "H")
        n_l = len(cl) - n_h
        role_rev = n_h > 0 and n_l > 0
        recency = 0.5 ** ((today - max(p[3] for p in cl)).days / 120.0)
        score = sum(p[2] for p in cl) * (0.5 + recency) + 1.5 * rej + (3.0 if role_rev else 0.0)
        if any(lo - 5 <= x <= hi + 5 for x in range(int(lo // 100) * 100, int(hi) + 101, 100)):
            score += 1.0
        zones.append(Zone(low=round(lo, 1), high=round(hi, 1), mid=round((lo + hi) / 2, 1), score=round(score, 1),
                          strength="", pivots=len(cl), highs=n_h, lows=n_l, tests=tests, rejections=rej,
                          last_touch=str(last_touch), role_reversal=role_rev,
                          sources=sorted({f"{p[4]} {p[1]} {p[3]:%d %b %y} {p[0]:.0f}" for p in cl})))
    q = np.quantile([z.score for z in zones], [0.5, 0.8])
    for z in zones:
        z.strength = "MAJOR" if z.score >= q[1] else ("MEDIUM" if z.score >= q[0] else "MINOR")
    return zones


# -------------------------------------------------------------------------------------- trend lines
@dataclass
class Line:
    timeframe: str
    kind: str          # SUPPORT (under lows) | RESISTANCE (over highs)
    confirmed: bool    # >= 3 touches; False = 2-point line through the latest swings
    a_date: str
    a_price: float
    b_date: str
    b_price: float
    slope_per_bar: float
    touches: int
    touch_dates: list
    status: str        # ACTIVE | BROKEN
    broken_on: str | None
    value_today: float
    score: float


def _fmt(ts: pd.Timestamp, tf: str) -> str:
    return f"{ts:%d %b %y}" if tf == "D" else f"{ts:%d %b %H:%M}"


def _line_status(kind, line, c, j, tol, n):
    line = line[:len(c)]
    beyond = (c < line - tol) if kind == "SUPPORT" else (c > line + tol)
    for t in range(j + 1, n - 1):
        if beyond[t] and beyond[t + 1]:
            return t
    return None


def find_lines(df: pd.DataFrame, tf: str, k: int, tol: float, min_span: int, max_slope: float,
               lookback: int, max_touch_gap: int, max_since_touch: int, max_since_break: int) -> list[Line]:
    df = df.iloc[-lookback:].reset_index(drop=True)
    piv = pivots(df, k)
    n = len(df)
    c, h, l = df.c.values, df.h.values, df.l.values
    out = []
    for kind, ptype in (("SUPPORT", "L"), ("RESISTANCE", "H")):
        P = [(i, p) for i, t, p in piv if t == ptype]
        ext = l if kind == "SUPPORT" else h

        def clean_between(line, i, j):
            seg = slice(i, j + 1)
            if kind == "SUPPORT":
                return not ((c[seg] < line[seg] - tol * 0.25).any() or (l[seg] < line[seg] - tol).any())
            return not ((c[seg] > line[seg] + tol * 0.25).any() or (h[seg] > line[seg] + tol).any())

        def make(i, j, line, tidx, confirmed):
            b = _line_status(kind, line, c, j, tol, n)
            if b is not None and n - b > max_since_break:
                return None
            fit = np.mean([abs(ext[t] - line[t]) for t in tidx]) / tol
            recency = 0.5 ** ((n - tidx[-1]) / max(1, max_since_touch / 3))
            score = len(tidx) * 2 + (j - i) / min_span + 3 * recency - fit
            return Line(timeframe=tf, kind=kind, confirmed=confirmed, a_date=_fmt(df.ts.iloc[i], tf),
                        a_price=round(float(line[i]), 1), b_date=_fmt(df.ts.iloc[j], tf), b_price=round(float(line[j]), 1),
                        slope_per_bar=round(float(line[1] - line[0]), 2), touches=len(tidx),
                        touch_dates=[_fmt(df.ts.iloc[t], tf) for t in tidx],
                        status="BROKEN" if b is not None else "ACTIVE",
                        broken_on=_fmt(df.ts.iloc[b], tf) if b is not None else None,
                        value_today=round(float(line[0] + (line[1] - line[0]) * n), 1), score=round(score, 2))

        for x in range(len(P)):
            for y in range(x + 1, len(P)):
                (i, pi), (j, pj) = P[x], P[y]
                if j - i < min_span or abs((pj - pi) / (j - i)) > max_slope:
                    continue
                line = pi + (pj - pi) / (j - i) * (np.arange(n + 1) - i)
                if not clean_between(line, i, j):
                    continue
                tidx = []
                for ti, tp in P:
                    if ti >= i and abs(tp - line[ti]) <= tol and (not tidx or ti - tidx[-1] >= k):
                        tidx.append(ti)
                if len(tidx) < 3 or max(np.diff(tidx)) > max_touch_gap or n - tidx[-1] > max_since_touch:
                    continue
                ln = make(i, j, line, tidx, True)
                if ln:
                    out.append(ln)

        # Unconfirmed: the line through the two most recent swings of this type (rising lows /
        # falling highs are the classic first draw), if price hasn't closed through it in between.
        if len(P) >= 2:
            (i, pi), (j, pj) = P[-2], P[-1]
            if j - i >= k and abs((pj - pi) / (j - i)) <= max_slope:
                line = pi + (pj - pi) / (j - i) * (np.arange(n + 1) - i)
                if clean_between(line, i, j):
                    ln = make(i, j, line, [i, j], False)
                    if ln:
                        out.append(ln)

    out.sort(key=lambda z: (z.confirmed, z.score), reverse=True)
    kept: list[Line] = []
    for ln in out:  # de-duplicate near-identical lines
        if not any(k2.kind == ln.kind and abs(k2.value_today - ln.value_today) <= tol
                   and abs(k2.slope_per_bar - ln.slope_per_bar) <= max_slope * 0.2 for k2 in kept):
            kept.append(ln)
    return kept


# -------------------------------------------------------------------------------------------- report
def render(today, ref, d_atr, tol, imm, zones, lines) -> str:
    o = [f"# NIFTY levels for {today:%a %d %b %Y}", "",
         f"Previous close **{ref:.2f}** · daily ATR(14) **{d_atr:.0f}** · built from ~3y daily and ~9m "
         f"15-minute NIFTY spot bars (post-15:30 closing prints removed).", ""]

    o += ["## 1. Immediate levels (within ±1 ATR of the close)", "",
          "| Level | From close | What |", "|---|---|---|"]
    rungs = ladder(imm, ref, d_atr, merge=8.0)
    for lo, hi, labels in sorted(rungs, key=lambda r: -r[1]):
        px = f"{lo:.0f}" if hi - lo < 1 else f"{lo:.0f}–{hi:.0f}"
        side = "▲" if lo > ref else ("▼" if hi < ref else "•")
        o.append(f"| {side} **{px}** | {(lo + hi) / 2 - ref:+.0f} | {'; '.join(labels)} |")
    o += ["", "▲ above the close (resistance), ▼ below (support), • at the close. Levels within 8 points are "
          "merged; a rung with several labels is a confluence.", ""]

    above = sorted([z for z in zones if z.low > ref], key=lambda z: z.low)[:7]
    below = sorted([z for z in zones if z.high < ref], key=lambda z: -z.high)[:7]
    inside = [z for z in zones if z.low <= ref <= z.high]

    def zrow(z: Zone) -> str:
        rr = " · flip" if z.role_reversal else ""
        return (f"| {z.low:.0f}–{z.high:.0f} | {z.mid - ref:+.0f} | **{z.strength}** ({z.score}) | "
                f"{z.highs}H / {z.lows}L{rr} | {z.rejections}/{z.tests} | {z.last_touch} |")

    hdr = ["| Zone | From close | Strength (score) | Pivots | Rejections / tests (6m daily) | Last touch |",
           "|---|---|---|---|---|---|"]
    o += ["## 2. Long-running S/R zones", "",
          f"Daily and 60m swing pivots merged within {tol:.0f} pts. MAJOR = top 20% by score (daily pivots weigh "
          "most; plus daily rejections, role reversal = flip, recency, round number).", "",
          "**Resistance above**", "", *hdr, *[zrow(z) for z in above], ""]
    if inside:
        o += ["**Price inside**", "", *hdr, *[zrow(z) for z in inside], ""]
    o += ["**Support below**", "", *hdr, *[zrow(z) for z in below], ""]

    def lrow(ln: Line) -> str:
        st = "ACTIVE" if ln.status == "ACTIVE" else f"BROKEN {ln.broken_on} → watch the retest from the other side"
        conf = "" if ln.confirmed else " (unconfirmed, 2 points)"
        return (f"| {ln.timeframe} {ln.kind}{conf} | **{ln.value_today:.0f}** ({ln.value_today - ref:+.0f}) | "
                f"{ln.slope_per_bar:+.1f}/bar | {ln.a_date} {ln.a_price:.0f} → {ln.b_date} {ln.b_price:.0f} | "
                f"{', '.join(ln.touch_dates)} | {st} |")

    near = sorted([ln for ln in lines if abs(ln.value_today - ref) <= 3 * d_atr],
                  key=lambda ln: abs(ln.value_today - ref))
    o += ["## 3. Trend lines (value projected for today's open)", "",
          "| Line | Today | Slope | Anchors | Touches | Status |", "|---|---|---|---|---|---|",
          *[lrow(ln) for ln in near[:14]], "",
          "Rules: anchors are confirmed pivots (daily 3 bars / 60m 4 bars / 15m 3 bars each side); wicks may touch "
          "within the tolerance, no close may cross between the anchors. Confirmed lines need >= 3 touches. BROKEN = "
          "two consecutive closes beyond the line. 60m and 15m lines move every bar (slope per bar): the value shown "
          "is for the first bar of the day; scripts/structure.py projects them to the current time live."]
    return "\n".join(o) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=datetime.now(IST).date().isoformat())
    ap.add_argument("--refetch", action="store_true")
    args = ap.parse_args()
    today = date.fromisoformat(args.date)

    m15 = fetch(SPOT, "15", today, args.refetch)
    daily = session_daily(fetch(SPOT, "D", today, args.refetch), m15)
    hourly = resample(m15, "60min")
    fut_sym = near_month_future(today)
    fut15 = fetch(fut_sym, "15", today, args.refetch) if fut_sym else None
    if fut15 is not None:
        fut15 = fut15[fut15.ts >= pd.Timestamp(today - timedelta(days=10))]

    d_atr = float(atr(daily).iloc[-1])
    h_atr = float(atr(hourly).iloc[-1])
    tol = zone_tol(daily)
    ref = float(daily.c.iloc[-1])
    imm = immediate_levels(daily, m15, fut15, today)
    zones = build_zones(daily, hourly, today)
    # Daily lines: 2 years, touches <= ~6 months apart, last touch within ~6 months, broken <= 20 days ago.
    # 60m lines: ~4 months, touches <= ~6 weeks apart, last touch within ~6 weeks, broken <= ~4 days ago.
    # 15m lines: last 5 sessions, touches <= 3 sessions apart, last touch within 3 sessions, broken <= 3 hours ago.
    lines = (find_lines(daily, "D", 3, tol=tol, min_span=15, max_slope=0.3 * d_atr, lookback=500,
                        max_touch_gap=130, max_since_touch=130, max_since_break=20)
             + find_lines(hourly, "60m", 4, tol=max(8.0, 0.25 * h_atr), min_span=20, max_slope=0.3 * h_atr,
                          lookback=600, max_touch_gap=210, max_since_touch=210, max_since_break=25)
             + find_lines(m15, "15m", 3, tol=max(6.0, 0.25 * float(atr(m15).iloc[-1])), min_span=8,
                          max_slope=0.3 * float(atr(m15).iloc[-1]), lookback=125, max_touch_gap=75,
                          max_since_touch=75, max_since_break=12))

    md = ROOT / "research" / "levels" / f"{today}.md"
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text(render(today, ref, d_atr, tol, imm, zones, lines))
    js = ROOT / "data" / "levels" / f"{today}.json"
    js.write_text(json.dumps({"date": str(today), "prev_close": ref, "daily_atr": d_atr, "futures": fut_sym,
                              "immediate": [asdict(x) for x in imm], "zones": [asdict(z) for z in zones],
                              "lines": [asdict(ln) for ln in lines]}, indent=1, default=str))
    print(md.read_text())
    print(f"wrote {md.relative_to(ROOT)} and {js.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
