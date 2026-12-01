"""Write a day's OI flow file (research/oi/<date>.txt) from the stored option-chain snapshots.

Each chain (underlying + expiry) is replayed through the same OpenInterestAnalyzer the live
pipeline uses, one line per poll: PCR, walls, max pain, ATM IV, near-ATM OI change with buildup
type and the Price+OI bias. NIFTY sections come first (analysed chain, then the expiring chain
recorded on expiry day), then the recording-only SENSEX / BANKNIFTY chains, then futures price + OI.

Usage (read-only; run on a copy while the live pipeline holds the DB lock):
    PYTHONPATH=src .venv/bin/python scripts/oi_flow.py --day 2026-12-02 [--db data/market.duckdb]
        [--out research/oi/2026-12-02.txt] [--notes notes.txt]
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import timedelta

import duckdb

from nifty_engine.analysis.derivatives.oi_analysis import OpenInterestAnalyzer
from nifty_engine.core.interfaces import OptionChainSnapshot, OptionChainStrike

FIELDS = ("ltp", "oi", "oi_change", "volume", "bid", "ask", "iv", "delta", "gamma", "theta", "vega")
SPOT = {"NIFTY": "NSE:NIFTY50-INDEX", "BANKNIFTY": "NSE:NIFTYBANK-INDEX", "SENSEX": "BSE:SENSEX-INDEX"}
ORDER = {"NIFTY": 0, "SENSEX": 1, "BANKNIFTY": 2}

HEADER = """OI FLOW rebuilt from stored option-chain snapshots, {day}
Same analyzer the live pipeline used; each line = one chain poll (~60s). Time = poll time (IST).
Spot = last closed 1m candle close before the poll (falls back to the snapshot's spot price).
Buildup (from each option's own price + OI change): CE SHORT_COVERING, CE LONG_BUILDUP, PE SHORT_BUILDUP, PE LONG_UNWINDING = bullish;
CE SHORT_BUILDUP, CE LONG_UNWINDING, PE LONG_BUILDUP, PE SHORT_COVERING = bearish. xN = how many near-ATM strikes show it.
Bias = the analyzer's combined Price+OI read (same as the live 'Price+OI bias').
NIFTY: the live engine analyses the nearest expiry until 4h before its close, then the next one; on expiry
day the expiring chain is also recorded until the close (separate section). SENSEX / BANKNIFTY chains are
recording-only (never analysed live). Lines after 15:30 are post-close and not tradeable signals."""


def _snapshot(meta, strikes) -> OptionChainSnapshot:
    sid, und, spot, ts, exp, tco, tpo, pcr = meta
    objs = [OptionChainStrike(strike=s["strike"], call={f: s[f"call_{f}"] for f in FIELDS},
                              put={f: s[f"put_{f}"] for f in FIELDS})
            for s in sorted(strikes, key=lambda x: x["strike"])]
    wc = sum(int(s["call_oi"] or 0) for s in strikes)
    wp = sum(int(s["put_oi"] or 0) for s in strikes)
    return OptionChainSnapshot(underlying=und, spot_price=spot, api_timestamp=ts, expiry=exp, strikes=objs,
                               total_call_oi=tco or 0, total_put_oi=tpo or 0, pcr=pcr or 0.0,
                               window_call_oi=wc, window_put_oi=wp, is_synchronized_snapshot=True)


def _line(ts, spot_close, snap: OptionChainSnapshot, p) -> str:
    wc, wp = snap.window_call_oi, snap.window_put_oi
    line = f"{ts:%H:%M:%S} {snap.underlying} {spot_close:.2f} | PCR expiry {snap.pcr:.3f}"
    line += f" (window {wp / wc:.3f})" if wc else ""
    if p is None:
        return line
    mp = f"{p.max_pain_strike:.0f}" if p.max_pain_strike else "-"
    line += f" | Call wall {p.call_wall_strike:.0f} | Put wall {p.put_wall_strike:.0f} | MaxPain {mp}"
    if p.atm_iv is not None:
        line += f" | IV@{p.atm_strike:.0f} {p.atm_iv:.2f}"
        if p.atm_iv_change is not None:
            line += f" dIV {p.atm_iv_change:+.2f}"
    if p.observation_interval_seconds > 0:
        def bu(b):
            return f" [{b[0]} x{b[1]}]" if b else ""
        line += (f" | Near-ATM OI chg {p.observation_interval_seconds:.0f}s: CE {p.near_atm_call_oi_change:+,}"
                 f"{bu(p.near_atm_call_buildup)} / PE {p.near_atm_put_oi_change:+,}{bu(p.near_atm_put_buildup)}"
                 f" | Bias {p.aggregate_bias.value}")
    return line


def build(db: str, day: str, notes: str | None = None) -> list[str]:
    c = duckdb.connect(db, read_only=True)
    c.execute("SET TimeZone='Asia/Kolkata'")
    snaps = c.execute("""SELECT snapshot_id, underlying, spot_price, timestamp, expiry, total_call_oi,
        total_put_oi, pcr FROM option_chain_snapshots WHERE CAST(timestamp AS DATE)=? ORDER BY timestamp""",
                      [day]).fetchall()
    cols = ["strike"] + [f"{s}_{f}" for s in ("call", "put") for f in FIELDS]
    rows = defaultdict(list)
    for r in c.execute(f"""SELECT snapshot_id, {', '.join(cols)} FROM option_chain_strikes WHERE snapshot_id IN
            (SELECT snapshot_id FROM option_chain_snapshots WHERE CAST(timestamp AS DATE)=?)""", [day]).fetchall():
        rows[r[0]].append(dict(zip(cols, r[1:])))
    spot_1m = {}
    for und, sym in SPOT.items():
        spot_1m[und] = dict(c.execute("""SELECT strftime(timestamp,'%H:%M'), close FROM candles WHERE symbol=?
            AND timeframe='1m' AND CAST(timestamp AS DATE)=?""", [sym, day]).fetchall())

    groups = defaultdict(list)
    for s in snaps:
        groups[(s[1], s[4])].append(s)
    first_nifty_exp = min((e for u, e in groups if u == "NIFTY"), default=None)

    lines = HEADER.format(day=day).split("\n")
    if notes:
        lines += ["", "NOTES:"] + open(notes).read().rstrip("\n").split("\n")
    for und, exp in sorted(groups, key=lambda k: (ORDER.get(k[0], 9), k[1])):
        g = groups[(und, exp)]
        label = f"===== {und} option chain, expiry {exp}"
        if und == "NIFTY" and exp == first_nifty_exp and str(exp) == day:
            label += " (expiring today)"
        lines += ["", label + f" ({g[0][3]:%H:%M}-{g[-1][3]:%H:%M}, {len(g)} polls) ====="]
        an = OpenInterestAnalyzer()
        for meta in g:
            snap = _snapshot(meta, rows[meta[0]])
            p = an.on_option_chain(snap, as_of=meta[3])
            prev = (meta[3].replace(second=0, microsecond=0) - timedelta(minutes=1)).strftime("%H:%M")
            close = spot_1m.get(und, {}).get(prev)
            lines.append(_line(meta[3], close if close is not None else meta[2], snap, p))

    fut = c.execute("""SELECT symbol, strftime(time_bucket(INTERVAL 5 MINUTE, local_timestamp),'%H:%M') b,
        last(ltp ORDER BY local_timestamp), last(oi ORDER BY local_timestamp) FROM ticks
        WHERE symbol LIKE '%FUT' AND CAST(local_timestamp AS DATE)=? AND oi IS NOT NULL
        GROUP BY 1, 2 ORDER BY 2""", [day]).fetchall()
    by_sym = defaultdict(list)
    for sym, b, px, oi in fut:
        by_sym[sym].append((b, px, oi))
    for sym in sorted(by_sym, key=lambda x: ("BANKNIFTY" in x, x)):  # NIFTY near, NIFTY next, BANKNIFTY
        pts = by_sym[sym]
        lines += ["", f"===== {sym}: price + OI every 5 min (REST depth polls, ~60s) ====="]
        pp = po = None
        for b, px, oi in pts:
            tag = ""
            if pp is not None and oi != po:
                dp, do = px - pp, oi - po
                kind = ("LONG_BUILDUP" if dp > 0 and do > 0 else "SHORT_BUILDUP" if dp < 0 and do > 0 else
                        "SHORT_COVERING" if dp > 0 and do < 0 else "LONG_UNWINDING" if dp < 0 and do < 0 else "")
                tag = f" | price {dp:+.1f} OI {do:+,} {kind}"
            lines.append(f"{b} {px:.2f} OI {oi:,}{tag}")
            pp, po = px, oi
    c.close()
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--day", required=True)
    ap.add_argument("--db", default="data/market.duckdb")
    ap.add_argument("--out")
    ap.add_argument("--notes", help="text file of caveats/manual checks to include after the header")
    a = ap.parse_args()
    out = a.out or f"research/oi/{a.day}.txt"
    lines = build(a.db, a.day, a.notes)
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"{len(lines)} lines -> {out}")


if __name__ == "__main__":
    main()
