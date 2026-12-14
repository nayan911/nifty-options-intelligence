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
| 11 Dec | 25633–25713 (0.2–0.5x vol) | 11:44 (10:20 CE and 10:30 PE both stopped) | 12:15 up (1.4x, fut OI +24k) | **12:20 25750CE 159.9 → TARGET 12:34** (best +141); trend ran ~240 pts to 25950 | after marking: 1W (11:45 CE, would have been blocked); before: 2L |
| 14 Dec | 25862–25947 (0.2–0.5x) | ~11:58 (10:55 PE and 11:00 CE both stopped) | 12:00 down (1.2x, fut OI −4k); earlier false breaks 10:50 down, 11:40 up | 12:05 25850PE 100.95 → TARGET 12:12 (blocked: fut OI −4k, room) | 2W / 4L (10:15, 11:20 PE W; 10:55 PE, 11:00/11:35/11:45 CE L) |
| 14 Dec | 25847–25908 (0.1–0.5x) | ~13:00 | 14:10 down (1.7x, fut OI +5k); false break up 13:30 | 14:15 25800PE 76.0 → 15:15 exit −12.55 (blocked: room 24 to 25800 put wall) | 2W / 6L / 1 flat |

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
| 11 Dec | 09:31 | CE | 25700CE 176.0 | yes | no | TARGET 09:56 |
| 11 Dec | 09:41 | CE | 25700CE 182.25 | yes | yes (also fut OI not rising) | STOP 10:16 |
| 11 Dec | 10:20 | CE | 25700CE 165.85 | yes | yes (also fut flow against) | STOP 10:34 |
| 11 Dec | 10:30 | PE | 25700PE 156.4 | yes | yes | STOP 11:44 (best +18.85 first) |
| 11 Dec | 11:45 | CE | 25700CE 155.9 | yes | yes (also fut OI) | TARGET 12:19 |
| 11 Dec | 12:20 | CE | 25750CE 159.9 (W1 break trade) | yes (25750/25800) | no (next zone 25803, 57 pts) | TARGET 12:34 |
| 11 Dec | 13:05 | CE | 25850CE 175.65 | yes | yes | TARGET 14:03 |
| 11 Dec | 14:05 | CE | 25900CE 176.15 | yes | yes (also fut OI; short covering) | TARGET 14:06 |
| 14 Dec | 10:55 | PE | 25900PE 112.25 (range-low break, 3 pts) | yes | yes | STOP 11:10 |
| 14 Dec | 11:00 | CE | 25900CE 103.4 (failed breakdown) | yes | yes | STOP 11:58 |
| 14 Dec | 12:05 | PE | 25850PE 100.95 (floor break, fut OI −4k) | yes | yes (25803–25843 zone) | TARGET 12:12 |
| 14 Dec | 12:15 | PE | 25800PE 97.6 (retest reject, fut OI +10k) | yes | yes (25800 put wall) | STOP 12:30 |
| 14 Dec | 12:40 | CE | 25900CE 102.05 (floor reclaim, fut OI +6k) | yes (25893–25942) | **no** (~86 to 25975 MAJOR) | STOP 12:57 → **A right** |
| 14 Dec | 14:10 | PE | 25850PE 83.3 (triangle break) | yes | yes | TARGET 14:15 |
| 14 Dec | 14:15 | PE | 25800PE 76.0 (range break, 1.7x, fut OI +5k) | yes | yes (25800 put wall) | 15:15 exit −12.55 |
| 14 Dec | 14:25 | PE | 25850PE 92.35 (broken-floor retest) | yes | yes | 15:15 exit −6.15 |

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
| 11 Dec | 12:20 | day high, right after the 12:15 range break | 3.4x | ~200 pts off the 25552 low | 25750CE 167.4 → TARGET (flag **wrong**) | 25750PE 123.15 → STOP |
| 14 Dec | 12:05 | day low 25820, one candle after the 12:00 range break | 3.7x (fut OI −21k: long unwinding; 68% at bid) | ~226 pts off the 26046 high | 12:05 floor-break 25850PE 100.95 → TARGET 12:12 | CE reversal never triggered (no close back above 25843) |

Notes, 11 Dec:
- The 12:35 (2.4x) and 12:45 (2.1x) bars came with falling futures OI (short covering). Both were under the threshold.
- Refinement to test: count a spike only after an extended trend, not on the first bars out of a range.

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
| 11 Dec | 25585 (gap down) | low 25552 (09:15) | failed: gap filled by 09:32 | 09:31 25700CE 176.0 (blocked by room) | TARGET 09:56 |
| 14 Dec | 25989 (gap +47 up) | high 26046 (09:15), rejected at 25975–26009 MAJOR zone + 26000 call wall | failed: gap filled in the first 5m (09:15 close 25927) | 09:30 open-fail PE (25950PE) | not graded: server started 10:06, no option quotes before 10:07 |

## W5: 3rd touch of a trendline, and S/R zone reactions

**Idea:** in a channel, the 3rd touch of a line with a rejection candle gives a quick move back to the
nearest horizontal level. The 2nd touch right after a breakout does not.

**Evidence:**
- 11 Dec: rising line 09:55 → 12:55 → 14:15. The 3rd touch (high 25950, long upper wick, futures OI +5k,
  57% of futures volume at the bid) → 25950PE at 14:20, ask 133.70 → +20 at 14:31. The move stopped
  exactly at the 25890–25900 horizontal zone, then bounced.
- 11 Dec: the 2nd touch at 12:55, 40 minutes after the range break, did not reverse the trend.

**How it's tracked:** `scripts/structure.py` runs in every 5m-close live check. It finds trendlines
(2 touches = tentative, 3+ = live), channels and S/R zones (intraday swings, the levels map, PDC/PDH/PDL,
day open, OI walls). It reports TOUCH / REJECTION / BREAK / RETEST of the last closed candle, with the
touch number.

**Rule to track:** fade a 3rd-or-later touch only on a closed 5m rejection candle, with futures OI rising
on that candle and a move of 150+ points behind it. Target +20, or the nearest horizontal zone, whichever
comes first; never aim for the far line.

| Date | Time | Line / zone (touch #) | Reaction | Trade (contract, ask) | Result |
|---|---|---|---|---|---|
| 11 Dec | 14:15 | rising resistance 09:55 → 12:55 → 14:15 (#3) | rejection, wick, fut OI +5k | 25950PE 133.70 @ 14:20 | TARGET 14:31 (best +28.9) |
| 14 Dec | 10:15 | 15m falling line 9 Dec → 11 Dec (#4) + PDC zone | rejection, fut OI flat | 25900PE 91.6 | TARGET 10:55 (blocked: no 150 move, room) |
| 14 Dec | 10:40 | lid 25923–25954 (#4) | rejection, fut OI +3k | 25900PE 95.35 | TARGET 11:32 (blocked: no 150 move, room 10) |
| 14 Dec | 11:20 | falling 5m line (#3) | rejection, fut OI −1k | 25900PE 103.65 | TARGET 12:04 (blocked) |
| 14 Dec | 11:35 | flat 5m support 25864 (#4) | bounce, fut OI flat | 25900CE 92.3 | STOP 12:06 |
| 14 Dec | 12:35 | broken floor 25857–25866 (#3) | rejection, but fut OI −9k + call short covering | 25850PE 92.0 | STOP 13:34 |
| 14 Dec | 12:55 | new falling 5m line (#3) | rejection, 0.2x, fut OI flat | 25850PE 83.3 | TARGET 14:15 |
| 14 Dec | 13:30 | falling 5m lines (#4) | rejection, fut OI +2k, room 4 | 25850PE 90.75 | STOP 13:34 |
| 14 Dec | 13:40 | flat 5m resistance 25895 (#5) | rejection, fut OI +2k | 25850PE 84.95 | 15:15 exit +1.25 |
| 14 Dec | 13:45 | rising 5m support (#3) | bounce, fut OI +1k | 25850CE 112.15 | STOP 14:14 |

Notes, 14 Dec (W5: 4W / 4L / 1 flat): every fade **with** the option-writer flow (heavy call writing) won;
fades against short covering (12:35) and support bounces against call writing (11:35, 13:45) lost.
Candidate refinement: require the near-ATM OI flow on the trade side (calls written for a PE fade).

## Also check

Bar parity (live 1m bars vs the replay) jumped on 9–10 Dec: 96–112 index minutes and up to 214
futures minutes differed, against 0–9 before. Check the live feed before relying on the engine.
11 Dec: 113/375 index minutes and 193/385 futures minutes differed (5 futures minutes missing live).
14 Dec: 72/375 index and 218/390 futures minutes differed (6 futures minutes missing). Server started 10:06: no option quotes or futures OI before 10:07; 10:06 minute missing.
