# Live watch plan (from 11 Dec 2026)

These are ideas to **track** in the next few live sessions. They aren't rules yet. Each one comes
from the 30 Nov – 10 Dec sessions. Log every occurrence, including failures. Grade on the option:
buy at the ask, stop −20 / target +20, judged on the bid.

After about 5–10 sessions, decide on each one: move it to `patterns.md` as WATCHING, or drop it.

## W1: Midday range, trade only its 5m break

**Idea:** setups inside a midday range lose; the break out of it works.

**Evidence:**
- 10 Dec: 5 losing setups in a row inside 25845–25900; every PE after the 12:50 break hit +20.
- 9 Dec: the 12:42 CE taken inside a range was stopped.
- 30 Nov: the C001 break came at 12:00.

**Rule to track:**
1. When two setups in a row go opposite ways and both fail, mark the range high and low.
2. Treat every setup inside the range as "BLOCKED BY RANGE".
3. Trade only a **closed 5m** candle outside the range, with futures OI rising.

**Log:** range high/low, the time it was marked, the break time and direction, the break trade's
result, and the results of the blocked setups inside the range.

| Date | Range | Marked | Break (time, dir) | Break trade | Inside-range setups (W/L) |
|---|---|---|---|---|---|

## W2: Room rule, current version vs "skip broken levels"

**Idea:** the 50-point room rule blocks trend-day winners because levels sit every 20–50 points.

**Evidence:** on 10 Dec, all 4 missed winners were PEs blocked by close levels (25850, 25800,
25750, swing lows). Price broke straight through each one.

**Rule to track:** for every setup blocked by room, grade it under both versions:
- **A (current):** ≥50 points to the next level of any kind.
- **B (proposed):** ≥50 points to the next level that is **not already broken today**, counting only
  OI walls and major-levels-map zones. Psychological 50s and small swing levels don't count.

| Date | Time | Dir | Contract, ask | Blocked by A? | Blocked by B? | Result |
|---|---|---|---|---|---|---|

## W3: Volume spike near a day extreme is a reversal warning

**Idea:** a big volume bar after a long move tends to come at the end of the move, not the start
of a continuation.

**Evidence:**
- 10 Dec: the engine's 14:21 PE had 3.4x 5m volume, about 250 points off the high and at the
  day low. NIFTY hit its stop in 3–5 minutes. The two winning PEs had 0.55x and 0.92x volume.
- 3 Dec: a 2x+ climax bar at 25500 marked the low, then price reversed (C003 refinement 1).

**Rule to track:** flag any 5m bar with ≥2.5x time-of-day volume within ~30 points of the day
high or low, after a move of ≥150 points.
- Grade a continuation entry (would it have lost?).
- Grade a reversal entry on the first 1m close back through the level.

| Date | Time | Extreme | RVOL | Move so far | Continuation result | Reversal result |
|---|---|---|---|---|---|---|

## W4: What the opening move did by 09:45

**Idea:** the first drive often fails around 09:30–09:45.
- 1 Dec: high 26077 at 09:30, then failed.
- 10 Dec: high 26008 at 09:30, then the 09:41 PE hit +20.
- 8 Dec: the opposite; the move continued.

**Rule to track:** at 09:45, note:
- the open, the first extreme and its time;
- whether price is back through the open or the previous close (held or failed);
- the first setup after 09:30 and its result.

| Date | Open | First extreme (time) | Held / failed by 09:45 | First setup after 09:30 | Result |
|---|---|---|---|---|---|

## Also check

Bar parity (live 1m bars vs the replay) jumped on 9–10 Dec: 96–112 index minutes and up to 214
futures minutes differed, against 0–9 before. Check the live feed before relying on the engine.
