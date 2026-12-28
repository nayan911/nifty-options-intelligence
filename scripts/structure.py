"""Live market structure for NIFTY: trendlines, channels, S/R zones, and what the last
closed 5m candle did at them.

Read-only. Uses only data up to --at (default: now), so a replay at a past time sees
exactly what a live check would have seen then (pivots need --pivot bars after them to
be confirmed). While the live server runs, point --db at a snapshot copy.

What it finds
  Trendlines  lines through 2+ confirmed swing highs (resistance) or swing lows (support)
              that no 5m close has crossed by more than --brk points since the first touch.
              Touch = a swing point (or the live candle) within --tol of the line.
              Two same-direction lines of similar slope = a channel.
  Long lines  daily / 60m / 15m trendlines found pre-market by major_levels.py
              (data/levels/<day>.json), projected to the current time; they also count
              as levels for events and room.
  Zones       intraday: swing highs/lows that cluster within --zone-w points (2+ touches);
              map: research/levels/<date>.md (immediate levels + S/R zones);
              session: day open, prev close/high/low; OI: call wall / put wall.
  Events      on the last closed 5m candle, for every line/zone near price:
              TOUCH, REJECTION (touch + wick/close back away), BREAK (close through by > --brk),
              RETEST (touch of a line broken earlier today, from the other side).
              The touch number is printed - e.g. the 3rd touch of a rising resistance line.

Usage
  PYTHONPATH=src .venv/bin/python scripts/structure.py --db <snapshot> [--day 2026-12-11 --at 14:20] [--json out.json]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from zoneinfo import ZoneInfo

import duckdb

IST = ZoneInfo("Asia/Kolkata")
SPOT = "NSE:NIFTY50-INDEX"
REPO = Path(__file__).resolve().parents[1]


@dataclass
class Bar:
    t: str
    o: float
    h: float
    l: float
    c: float


@dataclass
class Line:
    kind: str  # RES / SUP
    i1: int
    p1: float
    slope: float  # points per 5m bar
    touches: list = field(default_factory=list)  # bar indices
    broken_at: int | None = None

    def at(self, i: float) -> float:
        return self.p1 + self.slope * (i - self.i1)


@dataclass
class Zone:
    lo: float
    hi: float
    label: str
    src: str  # intraday / map / session / oi
    touches: list = field(default_factory=list)

    @property
    def mid(self) -> float:
        return (self.lo + self.hi) / 2


# --- data ------------------------------------------------------------------------------
def load_bars(con, day: dt.date, until: dt.datetime) -> list[Bar]:
    rows = con.execute(
        f"""SELECT strftime(time_bucket(INTERVAL 5 MINUTE, timestamp),'%H:%M') b, first(open ORDER BY timestamp),
            max(high), min(low), last(close ORDER BY timestamp), max(timestamp)
            FROM candles WHERE symbol=? AND timeframe='1m' AND CAST(timestamp AS DATE)='{day}'
            AND strftime(timestamp,'%H:%M') BETWEEN '09:15' AND '15:29' GROUP BY 1 ORDER BY 1""",
        [SPOT]).fetchall()
    out = []
    for t, o, h, l, c, _ in rows:
        hh, mm = map(int, t.split(":"))
        end = dt.datetime(day.year, day.month, day.day, hh, mm, tzinfo=IST) + dt.timedelta(minutes=5)
        if end <= until:  # closed bars only
            out.append(Bar(t, o, h, l, c))
    return out


def prev_day(con, day: dt.date):
    r = con.execute(
        f"""SELECT max(high), min(low), last(close ORDER BY timestamp) FROM candles WHERE symbol=? AND timeframe='1m'
            AND CAST(timestamp AS DATE)=(SELECT max(CAST(timestamp AS DATE)) FROM candles WHERE symbol=? AND
            timeframe='1m' AND CAST(timestamp AS DATE) < DATE '{day}')
            AND strftime(timestamp,'%H:%M') BETWEEN '09:15' AND '15:29'""", [SPOT, SPOT]).fetchone()
    if not r or not r[0]:
        return None
    # Official close: the daily bar, else that day's last 1m bar (the final print can land after 15:29).
    k = con.execute(
        f"""WITH p AS (SELECT max(CAST(timestamp AS DATE)) d FROM candles WHERE symbol=? AND timeframe='1m'
            AND CAST(timestamp AS DATE) < DATE '{day}')
            SELECT close FROM candles, p WHERE symbol=? AND timeframe IN ('D','1m') AND CAST(timestamp AS DATE)=p.d
            ORDER BY (timeframe='D') DESC, timestamp DESC LIMIT 1""", [SPOT, SPOT]).fetchone()
    return r[0], r[1], (k[0] if k else r[2])


def oi_walls(con, day: dt.date, until: dt.datetime):
    r = con.execute(
        f"""SELECT snapshot_id, expiry FROM option_chain_snapshots WHERE underlying='NIFTY'
            AND CAST(timestamp AS DATE)='{day}' AND timestamp<=? AND expiry > DATE '{day}'
            ORDER BY expiry, timestamp DESC LIMIT 1""", [until]).fetchone()
    if not r:
        return None
    sid = r[0]
    cw = con.execute("SELECT strike FROM option_chain_strikes WHERE snapshot_id=? ORDER BY call_oi DESC NULLS LAST LIMIT 1", [sid]).fetchone()
    pw = con.execute("SELECT strike FROM option_chain_strikes WHERE snapshot_id=? ORDER BY put_oi DESC NULLS LAST LIMIT 1", [sid]).fetchone()
    return (cw[0] if cw else None), (pw[0] if pw else None)


def map_levels(day: dt.date) -> list[Zone]:
    p = REPO / "research" / "levels" / f"{day}.md"
    if not p.exists():
        return []
    zones = []
    for line in p.read_text().splitlines():
        m = re.match(r"\|\s*[▲▼•]\s*\*\*([\d.]+)(?:[–-]([\d.]+))?\*\*\s*\|[^|]*\|\s*(.+?)\s*\|$", line)
        if m:
            lo = float(m.group(1)); hi = float(m.group(2) or lo)
            zones.append(Zone(lo, hi, m.group(3)[:40], "map"))
            continue
        m = re.match(r"\|\s*([\d.]+)[–-]([\d.]+)\s*\|[^|]*\|\s*\*\*(MAJOR|MEDIUM)\*\*", line)
        if m:
            zones.append(Zone(float(m.group(1)), float(m.group(2)), f"{m.group(3)} S/R zone", "map"))
    return zones


# --- structure -------------------------------------------------------------------------
def pivots(bars: list[Bar], k: int):
    """Confirmed swing highs/lows: extreme of the k bars each side (needs k bars after it)."""
    hs, ls = [], []
    if len(bars) > k and bars[0].h == max(b.h for b in bars[:k + 1]):
        hs.append(0)
    if len(bars) > k and bars[0].l == min(b.l for b in bars[:k + 1]):
        ls.append(0)
    for i in range(k, len(bars) - k):
        win = bars[i - k:i + k + 1]
        if bars[i].h == max(b.h for b in win):
            hs.append(i)
        if bars[i].l == min(b.l for b in win):
            ls.append(i)
    return hs, ls


def find_lines(bars, piv, kind, a) -> list[Line]:
    """Every pair of swing points -> candidate line; keep the ones never closed through."""
    n, out = len(bars), []
    val = (lambda i: bars[i].h) if kind == "RES" else (lambda i: bars[i].l)
    for x, i1 in enumerate(piv):
        for i2 in piv[x + 1:]:
            if i2 - i1 < a.min_gap:
                continue
            ln = Line(kind, i1, val(i1), (val(i2) - val(i1)) / (i2 - i1))
            for i in range(i1, n):
                over = (bars[i].c - ln.at(i)) if kind == "RES" else (ln.at(i) - bars[i].c)
                if over > a.brk:
                    ln.broken_at = i
                    break
                # wick through the line by a lot also invalidates it (a line nobody respects)
                poke = (bars[i].h - ln.at(i)) if kind == "RES" else (ln.at(i) - bars[i].l)
                if poke > 3 * a.tol and i not in (i1, i2):
                    ln.broken_at = i
                    break
            end = ln.broken_at if ln.broken_at is not None else n
            t = [i for i in piv if i1 <= i < end and abs(val(i) - ln.at(i)) <= a.tol]
            last = n - 1  # the live (last closed) candle can be a touch before it is confirmed as a pivot
            if ln.broken_at is None and last not in t and abs(val(last) - ln.at(last)) <= a.tol:
                t.append(last)
            # distinct touches (at least min_gap//2 bars apart)
            dist = []
            for i in sorted(t):
                if not dist or i - dist[-1] >= max(2, a.min_gap // 2):
                    dist.append(i)
            ln.touches = dist
            if len(dist) >= 2:
                out.append(ln)
    # keep strongest, drop near-duplicates (same value now and similar slope)
    out.sort(key=lambda l: (len(l.touches), l.touches[-1] - l.touches[0]), reverse=True)
    keep: list[Line] = []
    for ln in out:
        if all(abs(ln.at(n - 1) - k.at(n - 1)) > a.tol * 1.5 or abs(ln.slope - k.slope) > 1.0 for k in keep):
            keep.append(ln)
    return keep


def intraday_zones(bars, hs, ls, a) -> list[Zone]:
    pts = sorted([(bars[i].h, i, "H") for i in hs] + [(bars[i].l, i, "L") for i in ls])
    zones, cur = [], []
    for p in pts:
        if cur and p[0] - cur[0][0] > a.zone_w:
            zones.append(cur); cur = []
        cur.append(p)
    if cur:
        zones.append(cur)
    out = []
    for z in zones:
        idx = sorted({i for _, i, _ in z})
        if len(idx) >= 2:
            kinds = "".join(sorted({k for *_, k in z}))
            lab = "swing highs" if kinds == "H" else "swing lows" if kinds == "L" else "flip (highs+lows)"
            out.append(Zone(min(p[0] for p in z), max(p[0] for p in z), f"intraday {lab}", "intraday", idx))
    return out


def events(bars, lines, zones, a):
    """What the last closed candle did at each line/zone."""
    n = len(bars)
    b, p = bars[-1], bars[-2] if n > 1 else bars[-1]
    rng = max(b.h - b.l, 0.01)
    up_wick, lo_wick = b.h - max(b.o, b.c), min(b.o, b.c) - b.l
    ev = []

    def at_level(v, name, nth=None, broken_from=None, can_break=True):
        tag = f" (touch #{nth})" if nth else ""
        if broken_from == "RES":  # old resistance now support: retest from above
            if b.l <= v + a.tol and b.c > v:
                ev.append(f"RETEST from above of broken resistance {name} {v:.0f}" + (" - held (lower wick)" if lo_wick > 0.4 * rng else ""))
            return
        if broken_from == "SUP":
            if b.h >= v - a.tol and b.c < v:
                ev.append(f"RETEST from below of broken support {name} {v:.0f}" + (" - held (upper wick)" if up_wick > 0.4 * rng else ""))
            return
        if can_break and b.c > v + a.brk and p.c <= v + a.brk:
            ev.append(f"BREAK UP through {name}{'' if '(' in name else f' {v:.0f}'}: close {b.c:.0f}")
        elif can_break and b.c < v - a.brk and p.c >= v - a.brk:
            ev.append(f"BREAK DOWN through {name}{'' if '(' in name else f' {v:.0f}'}: close {b.c:.0f}")
        elif b.h >= v - a.tol and b.c <= v and b.c < b.h - 0.3 * rng:
            rej = up_wick > 0.4 * rng or b.c < b.o
            ev.append(f"{'REJECTION' if rej else 'TOUCH'} at {name}{'' if '(' in name else f' {v:.0f}'}{tag} from below: high {b.h:.0f}, close {b.c:.0f}")
        elif b.l <= v + a.tol and b.c >= v and b.c > b.l + 0.3 * rng:
            rej = lo_wick > 0.4 * rng or b.c > b.o
            ev.append(f"{'REJECTION' if rej else 'TOUCH'} at {name}{'' if '(' in name else f' {v:.0f}'}{tag} from above: low {b.l:.0f}, close {b.c:.0f}")

    for ln in lines:
        v = ln.at(n - 1)
        name = f"{'rising' if ln.slope > 0.5 else 'falling' if ln.slope < -0.5 else 'flat'} {'resistance' if ln.kind == 'RES' else 'support'} line"
        if ln.broken_at is None:
            nth = len(ln.touches) if (n - 1) in ln.touches else None
            before = len(ev)
            at_level(v, name, nth)
            # a resistance line only breaks UP, a support line only breaks DOWN; drop the other
            wrong = "BREAK DOWN" if ln.kind == "RES" else "BREAK UP"
            ev[before:] = [e for e in ev[before:] if not e.startswith(wrong)]
        elif n - 1 - ln.broken_at <= a.retest_bars:
            if ln.broken_at == n - 1:
                at_level(v, name)  # the break itself (direction filtered below)
            else:
                at_level(v, name, broken_from=ln.kind)
    for z in zones:
        v = z.lo if b.c < z.lo else z.hi if b.c > z.hi else z.mid  # test the edge facing price
        # a zone is only BROKEN when the previous close was on the far side of the whole zone
        crossed = (p.c > z.hi and b.c < z.lo - a.brk) or (p.c < z.lo and b.c > z.hi + a.brk)
        at_level(v, f"zone {z.lo:.0f}-{z.hi:.0f} ({z.label})" if z.hi - z.lo >= 1 else f"{z.lo:.0f} ({z.label})", can_break=crossed or z.hi - z.lo < 1)
    return ev


def long_lines(day: dt.date, path: str | None, now: dt.datetime) -> list[tuple[Zone, dict]]:
    """Multi-day lines from major_levels.py (data/levels/<day>.json), projected to `now`.
    value_today is the line at the first bar of the day; 60m/15m lines move per bar after that."""
    p = Path(path) if path else REPO / "data" / "levels" / f"{day}.json"
    if not p.exists():
        return []
    open_ = dt.datetime(day.year, day.month, day.day, 9, 15, tzinfo=IST)
    mins = max(0.0, (now - open_).total_seconds() / 60)
    per = {"D": None, "60m": 60, "15m": 15}
    out = []
    for ln in json.loads(p.read_text()).get("lines", []):
        step = per.get(ln["timeframe"])
        v = ln["value_today"] + (ln["slope_per_bar"] * mins / step if step else 0)
        kind = "support" if ln["kind"] == "SUPPORT" else "resistance"
        tag = "" if ln["confirmed"] else " tentative"
        first = ln["touch_dates"][0]
        label = f"{ln['timeframe']} {kind} line{tag} ({ln['touches']}t since {first})"
        if ln["status"] == "BROKEN":
            label = f"BROKEN {ln['timeframe']} {kind} line (broke {ln['broken_on']})"
        out.append((Zone(v, v, label, "long"), ln))
    return out


def short(label: str) -> str:
    if "line" in label:  # trendline labels are already short
        return label
    parts = [p.strip() for p in label.split(";") if not p.strip().startswith("FUT ")]
    label = parts[0] if parts else label
    return label.replace(" (prev day high)", "").replace(" (prev day low)", "").strip()[:34]


def merge_zones(zones: list[Zone], gap: float) -> list[Zone]:
    out: list[Zone] = []
    for z in sorted(zones, key=lambda z: z.lo):
        if out and z.lo - out[-1].hi <= gap and z.hi - out[-1].lo <= 3 * gap + 6:
            m = out[-1]
            m.hi = max(m.hi, z.hi)
            if short(z.label) not in m.label:
                m.label += " + " + short(z.label)
            m.src = m.src if z.src in m.src else m.src + "/" + z.src
            m.touches = sorted(set(m.touches) | set(z.touches))
        else:
            out.append(Zone(z.lo, z.hi, short(z.label), z.src, list(z.touches)))
    return out


# --- main ------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default="data/market.duckdb")
    ap.add_argument("--day", type=dt.date.fromisoformat, default=dt.date.today())
    ap.add_argument("--at", help="HH:MM: only use data up to this time (replay); default now")
    ap.add_argument("--pivot", type=int, default=2, help="bars each side for a swing point")
    ap.add_argument("--tol", type=float, default=8, help="touch tolerance, points")
    ap.add_argument("--brk", type=float, default=5, help="a close beyond a line by more than this breaks it")
    ap.add_argument("--min-gap", type=int, default=4, help="min bars between the two anchor points")
    ap.add_argument("--zone-w", type=float, default=12, help="swing points within this many points form a zone")
    ap.add_argument("--retest-bars", type=int, default=12, help="watch broken lines for a retest this many bars")
    ap.add_argument("--merge", type=float, default=8, help="levels closer than this merge into one zone")
    ap.add_argument("--show", type=int, default=4, help="zones to list on each side of price")
    ap.add_argument("--near", type=float, default=150, help="only show structure within this distance of price")
    ap.add_argument("--long-tf", default="15m", help="multi-day line timeframes to use: any of 15m,60m,D (default 15m only)")
    ap.add_argument("--levels-json", help="major_levels output to use (default data/levels/<day>.json)")
    ap.add_argument("--json", help="write lines/zones to this file (for charts)")
    a = ap.parse_args()

    if a.at:
        hh, mm = map(int, a.at.split(":"))
        until = dt.datetime(a.day.year, a.day.month, a.day.day, hh, mm, tzinfo=IST)
    else:
        until = dt.datetime.now(IST)
    con = duckdb.connect(str(Path(a.db).expanduser()), read_only=True)
    con.execute("SET TimeZone='Asia/Kolkata'")
    bars = load_bars(con, a.day, until)
    if len(bars) < 2 * a.pivot + 2:
        print(f"STRUCTURE {a.day}: not enough closed 5m candles yet ({len(bars)})")
        return
    n, px = len(bars), bars[-1].c
    hs, ls = pivots(bars, a.pivot)
    lines = [l for l in find_lines(bars, hs, "RES", a) + find_lines(bars, ls, "SUP", a)
             if abs(l.at(n - 1) - px) <= a.near and (l.broken_at is None or n - 1 - l.broken_at <= a.retest_bars)]
    live = [l for l in lines if l.broken_at is None]
    zones = intraday_zones(bars, hs, ls, a)
    pd = prev_day(con, a.day)
    if pd:
        zones += [Zone(pd[2], pd[2], "PDC", "session"), Zone(pd[0], pd[0], "PDH", "session"), Zone(pd[1], pd[1], "PDL", "session")]
    zones.append(Zone(bars[0].o, bars[0].o, "day open", "session"))
    w = oi_walls(con, a.day, until)
    if w:
        if w[0]: zones.append(Zone(w[0], w[0], "OI call wall", "oi"))
        if w[1]: zones.append(Zone(w[1], w[1], "OI put wall", "oi"))
    zones += map_levels(a.day)
    bar_end = dt.datetime(a.day.year, a.day.month, a.day.day, *map(int, bars[-1].t.split(":")), tzinfo=IST) + dt.timedelta(minutes=5)
    longs = []
    open_ = dt.datetime(a.day.year, a.day.month, a.day.day, 9, 15, tzinfo=IST)
    tfs = {x.strip() for x in a.long_tf.split(",") if x.strip()}
    for z, ln in long_lines(a.day, a.levels_json, bar_end):
        if ln["timeframe"] not in tfs or abs(z.mid - px) > a.near:
            continue
        if ln["status"] == "ACTIVE":  # did today's 5m closes break it? (2 consecutive closes beyond, like major_levels)
            step = {"60m": 60, "15m": 15}.get(ln["timeframe"])
            sup = ln["kind"] == "SUPPORT"
            run = 0
            for i, b in enumerate(bars):
                mins = (i + 1) * 5
                v = ln["value_today"] + (ln["slope_per_bar"] * mins / step if step else 0)
                beyond = (b.c < v - a.brk) if sup else (b.c > v + a.brk)
                run = run + 1 if beyond else 0
                if run == 2:
                    ln = dict(ln, status="BROKEN", broken_on=f"today {bars[i - 1].t}")
                    z.label = f"BROKEN {ln['timeframe']} {'support' if sup else 'resistance'} line (broke {ln['broken_on']})"
                    break
        longs.append((z, ln))
    zones += [z for z, _ in longs]
    zones = merge_zones([z for z in zones if abs(z.mid - px) <= a.near], a.merge)

    t = lambda i: bars[i].t
    print(f"STRUCTURE {a.day} after the {bars[-1].t} candle | close {px:.1f} | {len(hs)} swing highs, {len(ls)} swing lows")
    print("Trendlines (value now | slope pts/5m | touches):")
    if not lines:
        print("  none yet (needs 2+ confirmed swing points that line up)")
    for ln in sorted(lines, key=lambda l: -l.at(n - 1)):
        st = ("LIVE" if len(ln.touches) >= 3 else "live, tentative") if ln.broken_at is None else f"BROKEN {t(ln.broken_at)}"
        print(f"  {ln.kind} {ln.at(n - 1):8.1f} | {ln.slope:+5.1f} | {len(ln.touches)} touches: "
              f"{', '.join(t(i) for i in ln.touches)} | {st} | {ln.at(n - 1) - px:+.0f} from price")
    res = [l for l in live if l.kind == "RES"]
    sup = [l for l in live if l.kind == "SUP"]
    if res and sup:
        r, s = res[0], sup[0]
        if r.slope * s.slope > 0 and abs(r.slope - s.slope) <= 0.4 * max(abs(r.slope), abs(s.slope)):
            print(f"  CHANNEL {'UP' if r.slope > 0 else 'DOWN'}: {s.at(n - 1):.0f} - {r.at(n - 1):.0f} "
                  f"(width {r.at(n - 1) - s.at(n - 1):.0f}); price at {100 * (px - s.at(n - 1)) / max(r.at(n - 1) - s.at(n - 1), 1):.0f}% of it")
    print(f"Multi-day trendlines ({a.long_tf}, value projected to now):")
    if not longs:
        print("  none within range" + ("" if (REPO / "data" / "levels" / f"{a.day}.json").exists() or a.levels_json
                                        else " (no data/levels/<day>.json - run major_levels.py)"))
    for z, ln in sorted(longs, key=lambda x: -x[0].mid):
        print(f"  {ln['timeframe']:>3} {ln['kind'][:3]} {z.mid:8.1f} | {ln['slope_per_bar']:+.1f}/bar | {ln['touches']} touches: "
              f"{', '.join(ln['touch_dates'][-4:])} | {ln['status']}{' ' + ln['broken_on'] if ln['broken_on'] else ''}"
              f"{'' if ln['confirmed'] else ' (tentative)'} | {z.mid - px:+.0f} from price")
    print("Zones near price (above first):")
    up_z = sorted([z for z in zones if z.mid > px], key=lambda z: z.mid)[:a.show]
    dn_z = sorted([z for z in zones if z.mid <= px], key=lambda z: -z.mid)[:a.show]
    for z in sorted(up_z + dn_z, key=lambda z: -z.mid):
        rng = f"{z.lo:.0f}-{z.hi:.0f}" if z.hi - z.lo >= 1 else f"{z.lo:.0f}"
        tch = f" | touches {', '.join(t(i) for i in z.touches)}" if z.touches else ""
        print(f"  {'↑' if z.mid > px else '↓'} {rng:>12} {z.mid - px:+5.0f} | {z.label}{tch}")
    above = [v for v in [l.at(n - 1) for l in live] + [z.lo for z in zones] if v > px + 1]
    below = [v for v in [l.at(n - 1) for l in live] + [z.hi for z in zones] if v < px - 1]
    print(f"Room: up {min(above) - px:.0f} pts to {min(above):.0f}" if above else "Room: up - nothing within range", end="")
    print(f" | down {px - max(below):.0f} pts to {max(below):.0f}" if below else " | down - nothing within range")
    ev = events(bars, lines, zones, a)
    print(f"Last candle {bars[-1].t}:" + ("".join(f"\n  - {e}" for e in ev) if ev else " no touch/break at any line or zone"))

    if a.json:
        Path(a.json).write_text(json.dumps({
            "day": str(a.day), "at": bars[-1].t,
            "lines": [{"kind": l.kind, "t1": t(l.i1), "i1": l.i1, "p1": l.p1, "slope": l.slope,
                       "touches": [t(i) for i in l.touches], "broken": t(l.broken_at) if l.broken_at is not None else None}
                      for l in lines],
            "zones": [{"lo": z.lo, "hi": z.hi, "label": z.label, "src": z.src} for z in zones]}, indent=1))


if __name__ == "__main__":
    main()
