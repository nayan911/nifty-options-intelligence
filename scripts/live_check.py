"""Live 5m check: print the last closed 5-min candles (spot + futures) from a DB snapshot,
then the A+ check for the last closed candle (both sides) and any trap warnings.

Volume is relative to the SAME 5m slot over up to 10 earlier sessions (time-of-day RVOL),
cached per day in tod_<day>.json next to the DB. A+ = trend + fut OI >= 10k + RVOL >= 1x
+ bar <= 40 pts + wick/close within 15 pts of a map level (or a close out of a >=45-min range)
+ 09:30-14:30 window. Thresholds match the A+ section of scripts/grade_rules.py.

Never point it at the live DB while the server runs; copy it (and the .wal) first.

Usage:
  LC_DB=/path/to/snapshot.duckdb .venv/bin/python scripts/live_check.py [N candles]
  LC_NOW=12:10 ...   # replay: pretend it is 12:10 today
"""
import duckdb, datetime as dt, sys, json, os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import my_lines  # noqa: E402  (the user's FYERS trendlines)

REPO = Path(__file__).resolve().parent.parent
SNAP = os.environ.get('LC_DB', str(REPO / 'data/market.duckdb'))
HERE = Path(SNAP).parent
N = int(sys.argv[1]) if len(sys.argv) > 1 else 5
AP_OI, AP_VOL, AP_BAR, NEAR = 10_000, 1.0, 40, 15

c = duckdb.connect(SNAP, read_only=True)
c.execute("SET TimeZone='Asia/Kolkata'")
today = dt.date.today()
day = today.isoformat()
now = dt.datetime.now()
if os.environ.get('LC_NOW'):  # replay: pretend it is HH:MM today
    h_, m_ = map(int, os.environ['LC_NOW'].split(':')); now = now.replace(hour=h_, minute=m_)
cur_bucket = now.replace(minute=now.minute - now.minute % 5, second=0, microsecond=0).strftime('%H:%M')

FUT = (c.execute(f"""SELECT symbol FROM candles WHERE symbol LIKE 'NSE:NIFTY%FUT' AND timeframe='1m'
    AND CAST(timestamp AS DATE)='{day}' GROUP BY 1 ORDER BY sum(volume) DESC LIMIT 1""").fetchone() or ['NSE:NIFTY26DECFUT'])[0]


def bars(sym):
    return c.execute(f"""SELECT strftime(time_bucket(INTERVAL 5 MINUTE, timestamp),'%H:%M') b,
        first(open ORDER BY timestamp), max(high), min(low), last(close ORDER BY timestamp), sum(volume), count(*),
        sum((high+low+close)/3*volume)
        FROM candles WHERE symbol=? AND timeframe='1m' AND CAST(timestamp AS DATE)='{day}'
        AND strftime(timestamp,'%H:%M') BETWEEN '09:15' AND '15:29'
        GROUP BY 1 ORDER BY 1""", [sym]).fetchall()


def tod_profile():
    """Average futures 5m volume per HH:MM over up to 10 earlier sessions (>= 3 needed)."""
    cache = HERE / f"tod_{day}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    rows = c.execute(f"""WITH d AS (SELECT CAST(timestamp AS DATE) d, symbol, sum(volume) v FROM candles
            WHERE symbol LIKE 'NSE:NIFTY%FUT' AND timeframe='1m' AND CAST(timestamp AS DATE) < DATE '{day}'
            AND strftime(timestamp,'%H:%M') BETWEEN '09:15' AND '15:29' GROUP BY 1,2
            QUALIFY row_number() OVER (PARTITION BY d ORDER BY v DESC)=1),
        last10 AS (SELECT * FROM d ORDER BY d DESC LIMIT 10)
        SELECT strftime(time_bucket(INTERVAL 5 MINUTE, k.timestamp),'%H:%M') b, CAST(k.timestamp AS DATE) dd, sum(k.volume)
        FROM candles k JOIN last10 l ON k.symbol=l.symbol AND CAST(k.timestamp AS DATE)=l.d
        WHERE k.timeframe='1m' AND strftime(k.timestamp,'%H:%M') BETWEEN '09:15' AND '15:29' GROUP BY 1,2""").fetchall()
    per = {}
    for b, _, v in rows:
        per.setdefault(b, []).append(v)
    prof = {b: sum(v) / len(v) for b, v in per.items() if len(v) >= 3}
    cache.write_text(json.dumps(prof))
    return prof


def prev_close():
    """Official close of the previous session: the daily bar, else that day's last 1m bar.
    The final print can land after 15:29 (24 Dec: 25263.65 at 15:29, 25280.40 official)."""
    r = c.execute(f"""WITH p AS (SELECT max(CAST(timestamp AS DATE)) d FROM candles WHERE symbol='NSE:NIFTY50-INDEX'
            AND timeframe='1m' AND CAST(timestamp AS DATE) < DATE '{day}')
        SELECT close FROM candles, p WHERE symbol='NSE:NIFTY50-INDEX' AND timeframe IN ('D','1m')
        AND CAST(timestamp AS DATE)=p.d ORDER BY (timeframe='D') DESC, timestamp DESC LIMIT 1""").fetchone()
    return r[0] if r else None


def map_levels():
    lv = []
    pd = c.execute(f"""SELECT max(high), min(low), last(close ORDER BY timestamp) FROM candles WHERE symbol='NSE:NIFTY50-INDEX'
        AND timeframe='1m' AND CAST(timestamp AS DATE)=(SELECT max(CAST(timestamp AS DATE)) FROM candles
        WHERE symbol='NSE:NIFTY50-INDEX' AND timeframe='1m' AND CAST(timestamp AS DATE) < DATE '{day}')
        AND strftime(timestamp,'%H:%M') BETWEEN '09:15' AND '15:29'""").fetchone()
    pd = (*pd[:2], prev_close() or pd[2]) if pd else ()
    lv += [(x, n) for x, n in zip(pd, ("PDH", "PDL", "PDC")) if x]
    f = REPO / 'data/levels' / f'{day}.json'
    if f.exists():
        m = json.loads(f.read_text())
        lv += [(x['price'], x['label'].split(' (')[0]) for x in m.get('immediate', [])]
        for z in m.get('zones', []):
            if z.get('strength') in ('MEDIUM', 'MAJOR'):
                lv += [(z['low'], f"{z['strength']} zone low"), (z['high'], f"{z['strength']} zone high")]
    return lv


sp = {r[0]: r for r in bars('NSE:NIFTY50-INDEX')}
fu = {r[0]: r for r in bars(FUT)}
oi = dict(c.execute(f"""SELECT strftime(time_bucket(INTERVAL 5 MINUTE, local_timestamp),'%H:%M'), last(oi ORDER BY local_timestamp)
    FROM ticks WHERE symbol=? AND CAST(local_timestamp AS DATE)='{day}' AND oi IS NOT NULL GROUP BY 1""", [FUT]).fetchall())
side = {r[0]: r[1:] for r in c.execute(f"""SELECT strftime(time_bucket(INTERVAL 5 MINUTE, local_timestamp),'%H:%M') b,
    sum(CASE WHEN ltp>=ask THEN d ELSE 0 END), sum(CASE WHEN ltp<=bid THEN d ELSE 0 END), sum(d)
    FROM (SELECT local_timestamp, ltp, bid, ask, volume - lag(volume) OVER (ORDER BY local_timestamp) d FROM ticks
          WHERE symbol=? AND CAST(local_timestamp AS DATE)='{day}') WHERE d>0 GROUP BY 1""", [FUT]).fetchall()}
# day open: the 09:15 1m bar (true open), else the first spot tick at/after 09:15 (the 09:15 bar can be
# dropped when the server starts mid-minute, and that first tick can be well off the open)
op = c.execute(f"""SELECT open FROM candles WHERE symbol='NSE:NIFTY50-INDEX' AND timeframe='1m'
    AND CAST(timestamp AS DATE)='{day}' AND strftime(timestamp,'%H:%M')='09:15'""").fetchone() or c.execute(f"""SELECT ltp FROM ticks WHERE symbol='NSE:NIFTY50-INDEX' AND CAST(local_timestamp AS DATE)='{day}'
    AND strftime(local_timestamp,'%H:%M:%S') >= '09:15:00' AND ltp > 0 ORDER BY local_timestamp LIMIT 1""").fetchone()
day_open = op[0] if op else (sp[min(sp)][1] if sp else None)

prof = tod_profile()
closed = [k for k in sorted(sp) if k < cur_bucket]
keys = closed[-N:]
allk = sorted(oi)


def oi_chg(k):
    i = allk.index(k) if k in allk else None
    return (oi[k] - oi[allk[i - 1]]) if i else None


def rvol(k):
    f = fu.get(k)
    return (f[5] / prof[k]) if f and prof.get(k) else None


# futures VWAP at each bar close
vwap, cpv, cv = {}, 0.0, 0.0
for k in sorted(fu):
    cpv += fu[k][7] or 0
    cv += fu[k][5] or 0
    vwap[k] = cpv / cv if cv else None

print(f"5m CANDLES (closed; RVOL = fut vol vs same-time avg of up to 10 sessions; "
      f"{'no history' if not prof else f'{len(prof)} slots'})  spot O/H/L/C | fut O/H/L/C | fut vol | fut OI chg | side ask/bid | candle")
for k in keys:
    s, f = sp[k], fu.get(k)
    o, h, l, cl = s[1:5]
    rng = max(h - l, 0.01)
    body = cl - o
    upw = h - max(o, cl); low_w = min(o, cl) - l
    shape = ('GREEN' if body > 0 else 'RED') + f" body {abs(body):.0f}"
    if upw > 0.5 * rng: shape += ' | LONG UPPER WICK (rejection from above)'
    if low_w > 0.5 * rng: shape += ' | LONG LOWER WICK (rejection from below)'
    ch = oi_chg(k)
    sd = side.get(k, (0, 0, 1))
    fs = f"{f[1]:.0f}/{f[2]:.0f}/{f[3]:.0f}/{f[4]:.0f}" if f else '-'
    rv = rvol(k)
    fv = f"{f[5]/1000:.0f}k ({rv:.1f}x)" if f and rv else (f"{f[5]/1000:.0f}k (-)" if f else '-')
    print(f"  {k} {o:.0f}/{h:.0f}/{l:.0f}/{cl:.0f} | {fs} | {fv} | "
          f"{(ch/1e3 if ch is not None else float('nan')):+.0f}k | {100*sd[0]/max(sd[2],1):.0f}/{100*sd[1]/max(sd[2],1):.0f} | {shape}")

# --- A+ check on the last closed candle -----------------------------------------------------
if closed:
    k = closed[-1]
    o, h, l, cl = sp[k][1:5]
    end = (dt.datetime.strptime(k, '%H:%M') + dt.timedelta(minutes=5)).strftime('%H:%M')
    rng = h - l
    ch, rv = oi_chg(k), rvol(k)
    fc, vw = (fu[k][4] if k in fu else None), vwap.get(k)
    lv = map_levels() + ([(day_open, 'day open')] if day_open else [])
    prior = closed[:-1]
    day_hi = max((sp[x][2] for x in prior), default=h)
    day_lo = min((sp[x][3] for x in prior), default=l)
    in_win = '09:30' <= end <= '14:30'
    # the user's own trendlines
    clock = my_lines.Clock(c)
    bstart = dt.datetime.strptime(f"{day} {k}", '%Y-%m-%d %H:%M').replace(tzinfo=my_lines.IST)
    nxt = bstart + dt.timedelta(minutes=5)
    ulines = [ln for ln in my_lines.load() if my_lines.known_at(ln, bstart)]
    tl = {}
    if ulines:
        print(f"\nYOUR LINES (value now {end} | slope pts/5m | last candle {k})")
        for ln in ulines:
            v, vb = my_lines.value(ln, nxt, clock), my_lines.value(ln, bstart + dt.timedelta(minutes=2, seconds=30), clock)
            if v is None:
                continue
            r = my_lines.rejection(ln, bstart, o, h, l, cl, clock)
            ev = ''
            if r:
                ev = f"REJECTION ({'resistance' if r[0] == 'PE' else 'support'}) -> {r[0]}"
                tl.setdefault(r[0], (ln, r[1]))
            elif vb is not None and ((o > vb > cl) or (o < vb < cl)):
                ev = f"BREAK {'DOWN' if cl < vb else 'UP'}"
            elif vb is not None and min(abs(h - vb), abs(l - vb)) <= my_lines.TOL:
                ev = 'TOUCH'
            print(f"  {ln['id']:7} {v:8.0f} | {my_lines.slope(ln, clock):+5.1f} | price {'above' if cl > v else 'below'} by {abs(cl - v):.0f}"
                  f"{' | ' + ev if ev else ''}  ({ln.get('name', '')})")
    print(f"\nA+ CHECK (candle {k}, closed {end}) | fut {fc:.0f} vs VWAP {vw:.0f} | spot {cl:.0f} vs open {day_open:.0f} | "
          f"fut OI {('%+.0fk' % (ch/1e3)) if ch is not None else '-'} | RVOL {('%.1fx' % rv) if rv else '-'} | bar {rng:.0f} pts"
          if fc and vw and day_open else f"\nA+ CHECK (candle {k}): missing VWAP/open data")
    for sd_ in ('PE', 'CE'):
        pe = sd_ == 'PE'
        fails = []
        if not in_win:
            fails.append('outside 09:30-14:30')
        if not (fc and vw and day_open) or (pe and not (fc < vw and cl < day_open)) or (not pe and not (fc > vw and cl > day_open)):
            fails.append('against trend')
        if (pe and not cl < o) or (not pe and not cl > o):
            fails.append('candle colour')
        if ch is None or ch < AP_OI:
            fails.append(f"fut OI {('%+.0fk' % (ch/1e3)) if ch is not None else '?'} < +10k")
        if rv is None or rv < AP_VOL:
            fails.append(f"RVOL {('%.2fx' % rv) if rv else '?'} < 1x")
        if rng > AP_BAR:
            fails.append(f"bar {rng:.0f} > 40 (chase)")
        edge = h if pe else l
        near = [(abs(x - edge), x, n) for x, n in lv if abs(x - edge) <= NEAR or l <= x <= h]
        p9 = closed[-10:-1]  # a close outside a >=45-min range (<=100 pts wide) also counts as location
        if len(p9) == 9:
            rh, rl = max(sp[x][2] for x in p9), min(sp[x][3] for x in p9)
            if rh - rl <= 100 and ((pe and cl < rl) or (not pe and cl > rh)):
                near.append((0, rl if pe else rh, f"range break {rl:.0f}-{rh:.0f}"))
        if not near:
            fails.append('no map level at the bar')
        loc = f" @ {min(near)[2]} {min(near)[1]:.0f}" if near else ''
        # trendline rejection A+: your line + trend + window + no chase; OI/volume not required
        base = [f for f in fails if f in ('outside 09:30-14:30', 'against trend') or f.startswith('bar ')]
        if sd_ in tl and not base:
            ln, v = tl[sd_]
            print(f"  {sd_}: YES - A+ (your trendline {ln['id']} rejection at {v:.0f}; OI/volume not needed)")
            continue
        print(f"  {sd_}: {'YES - A+' if not fails else 'no'}{loc}" + ('' if not fails else ' | ' + '; '.join(fails)))
    traps = []
    if rng > AP_BAR:
        traps.append(f"BREAK-BAR CHASE: {rng:.0f}-pt candle already made the move; wait for a pullback")
    p6 = closed[-7:-1]
    if p6 and rv is not None and rv < 0.5:
        bh, bl = max(sp[x][2] for x in p6), min(sp[x][3] for x in p6)
        if cl > bh or cl < bl:
            traps.append(f"LOW-VOLUME BOX BREAK ({rv:.1f}x): edges of a dead range usually snap back")
    if fc and vw and day_open:
        down = fc < vw and cl < day_open
        up = fc > vw and cl > day_open
        if down and l - min(o, cl) < 0 and (min(o, cl) - l) > 0.5 * max(rng, .01):
            traps.append("COUNTER-TREND HAMMER: bounce at support on a down day; don't buy CE")
        if up and (h - max(o, cl)) > 0.5 * max(rng, .01):
            traps.append("COUNTER-TREND SHOOTING STAR: rejection on an up day; don't buy PE")
    if prior and ch is not None and abs(ch) < 3000 and (cl < day_lo or cl > day_hi):
        traps.append(f"NEW {'LOW' if cl < day_lo else 'HIGH'} WITH FLAT OI ({ch/1e3:+.0f}k): no fresh positions, expect no follow-through")
    if rv and rv >= 2.5 and prior:
        hi_all, lo_all = max(day_hi, h), min(day_lo, l)
        if (hi_all - lo_all) >= 150 and (abs(l - lo_all) <= 30 or abs(h - hi_all) <= 30):
            traps.append(f"CLIMAX VOLUME ({rv:.1f}x) AT THE DAY EXTREME after {hi_all - lo_all:.0f} pts: move may be ending, don't add")
    print("TRAPS: " + (" | ".join(traps) if traps else "none"))
