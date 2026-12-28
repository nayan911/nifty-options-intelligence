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
| 15 Dec | 25815–25877 (0.1–0.4x) | ~10:40 (10:25/10:30 PE stopped) | 11:15 up (0.6x, no OI: data gap 11:13–11:46); false breaks 10:30 down, 10:50 up | not graded (inside the data gap) | 2W / 4L (10:35 CE, 11:00 CE W; 10:25/10:30/10:55 PE, 10:50 CE L) |
| 15 Dec | 25874–25914 (0.1–0.2x lunch) | ~11:50 | 12:15 up (0.3x, fut OI flat) | 12:20 25900CE 217.6 → TARGET 12:32 (blocked: fut OI flat, room); 12:25 1.8x follow-on → TARGET 12:50 | none logged inside |
| 15 Dec | 25922–26001 (0.3–0.7x) | ~13:30 | 14:10 down (0.4x, fut OI −2k); false break up 13:10–13:15 to 25999 | 14:15 25950PE 172.55 → 15:15 exit +12.45 (blocked: fut OI falling, room 18/40) | 4W / 4L (12:45, 13:00 CE, 13:20, 13:35 PE W; 12:35 PE, 13:10, 13:55, 14:20 CE L) |
| 16 Dec | 25765–25821 (0.1–0.5x) | ~11:15 (box since 10:20; 10:20/10:45 CE and 10:55 PE whipsawed) | 11:35 down (0.5x, fut OI +6k); snapped back at 11:40, then followed through from 11:45 | 11:40 25750PE 160.4 → TARGET 12:10 (blocked: room 40 to 25718 zone, A and B) | 2W / 3L (10:55, 11:35 PE W; 10:20, 10:45, 11:25 CE L) |
| 16 Dec | 25663–25746 (0.1–0.6x) | ~13:00 | no break by 14:30 (14:10 low 25653, closed back above) | none | 1W / 2L / 1 flat (14:00 PE W; 12:50 PE, 13:55 CE L; 12:25 CE −8.7) |
| 17 Dec | 25547–25590 (0.2–0.5x) | ~11:15 (box since 11:00) | 11:50 up (0.8x, fut OI +3k); ran to 25665 by 12:55 | not taken (no fuel); graded 11:50 25600CE 167.5 → TARGET | 1W / 2L (11:45 CE W; 11:15, 11:25 PE L) |
| 18 Dec | 25704–25775 (0.1–0.5x lunch) | ~12:30 (box since 11:50, after the 11:45 climax drop) | 14:20 up (2.2x, fut OI +1k; 14:30 2.8x with fut OI −17k: short covering) | graded 14:25 25800CE 119.45 → 15:15 exit +7.9 (no fuel); day closed at the high 25809 | 0W / 2L (12:00 PE reject, 12:15 PE pullback) |
| 28 Dec | 25341–25374 | not marked live (box 10:50–11:35) | 11:40 down (3.3x; retest failed at 25343); ran to 25233 by 12:10 | not taken (trend rule: spot above the open, day already stopped); graded 11:45 25350PE 70.15 → TARGET 12:05 | 0W / 1L (10:55 CE L) |
| 28 Dec | 25267–25316 | ~12:50 (12:30 PE and 12:45 CE opposite ways) | 13:05 up (1.8x, combined Dec+Jan fut OI +21k): **false break**, back inside at 13:10 | 13:10 25350CE 78.1 → STOP 13:23; real break came at 14:40, after the entry window | 1W / 2L (12:45 CE W; 12:30, 12:50 PE L) |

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
| 15 Dec | 10:25 | PE | 22 Dec 25850PE 200.4 (2nd rejection under PDC zone) | yes (7 to 25848) | borderline (~55 to 25800 wall) | STOP 10:51 → **A right** |
| 15 Dec | 10:30 | PE | 25850PE 208.85 (break below 25845) | yes | yes (25800 wall 38) | STOP 10:51 |
| 15 Dec | 10:35 | CE | 25850CE 218.55 (false-break reclaim) | yes | yes | TARGET 10:51 |
| 15 Dec | 10:50 | CE | 25900CE 212.0 (box-high break) | yes (29) | yes (~49) | STOP 11:00 |
| 15 Dec | 10:55 | PE | 25850PE 198.7 (false-break-up reversal) | yes | yes | STOP (in data gap, graded 11:46) |
| 15 Dec | 12:15 | CE | 25900CE 217.6 (zone + falling line break) | yes (9) | yes (~29 to 25942 zone) | TARGET 12:32 |
| 15 Dec | 12:25 | CE | 25900CE 229.1 (1.8x, call short covering) | yes (10) | yes (10; 68 to call wall) | TARGET 12:50 |
| 15 Dec | 12:30 | CE | 25900CE 247.5 (channel-top break, fut OI +5k) | yes (6) | yes (9) + chase | STOP 12:41 |
| 15 Dec | 12:35 | PE | 25900PE 155.4 (rejection under 26000 wall) | yes (29) | borderline (~50 to 25900 wall) | STOP 13:14 → **A right** |
| 15 Dec | 12:45 | CE | 25900CE 248.0 (48-pt pullback hold) | yes (22) | yes (25) | TARGET 13:15 |
| 15 Dec | 13:10 | CE | 25900CE 266.9 (triangle break, fut OI −7k) | yes (28) | yes | STOP 14:13 |
| 15 Dec | 13:35 | PE | 26000PE 182.55 (rising lines break) | yes (19) | yes | TARGET 14:51 |
| 15 Dec | 14:10 | PE | 25950PE 172.55 (channel-bottom break) | yes (18) | yes (40 to wall) | 15:15 exit +12.45 |
| 15 Dec | 14:20 | CE | 25950CE 221.7 (false-break reclaim, fut OI +5k) | yes (10) | yes | STOP 15:06 |
| 16 Dec | 09:40 | PE | 22 Dec 25800PE 200.4 (break below 25798, 1.7x, fut OI +26k) | yes (20 to 25731) | yes (25721–25731 zone) | STOP 10:03 |
| 16 Dec | 09:45 | PE | 25750PE 178.05 (retest-reject at 25771) | yes (21) | yes (25718 zone) | STOP 10:02 (best +19.5 first) |
| 16 Dec | 09:50 | CE | 25750CE 193.9 (zone reject at 25696, fut OI +35k against) | yes (47 to 25773) | **no** (broken zone excluded; 25878 next) | TARGET 10:02 → **B right** |
| 16 Dec | 10:15 | PE | 25750PE 172.75 (break below 25773, 0.4x) | yes (31) | yes (31) | STOP 10:21 |
| 16 Dec | 10:20 | CE | 25800CE 190.05 (falling-line break, fut OI +9k) | yes (12 to 25798) | **no** (87 to 25873) | STOP 11:37 → **A right** |
| 16 Dec | 10:45 | CE | 25800CE 206.95 (box break, fut OI −9k SC, 0.4x) | yes (29) | **no** (58) | STOP 10:56 → **A right** |
| 16 Dec | 10:55 | PE | 25800PE 174.9 (box break, fut OI flat, 0.3x) | yes (14) | **no** (69) | TARGET 11:50 → **B right** |
| 16 Dec | 11:35 | PE | 25800PE 176.95 (4th rejection at 25797, fut OI flat) | yes (9) | **no** (64) | TARGET 11:50 → **B right** |
| 16 Dec | 11:40 | PE | 25750PE 160.4 (W1 range break, fut OI +6k) | yes (40) | yes (40 to 25718 zone) | TARGET 12:10 → **both wrong** |
| 16 Dec | 12:10 | PE | 25750PE 181.2 (floor break, 1.2x, fut OI +12k) | yes (12) | yes (12) | TARGET 12:21 → **both wrong** |
| 16 Dec | 12:35 | PE | 25700PE 191.5 (day-low break, 1.3x, fut OI flat) | yes (33 to 25633) | **no** (100 to 25566) | STOP 12:41 → **A right** |
| 16 Dec | 12:50 | PE | 25700PE 167.25 (retest-reject at 25707, 0.4x) | yes (33) | **no** (130) | STOP 13:15 → **A right** |
| 16 Dec | 14:00 | PE | 25700PE 165.95 (wedge break, 0.1x, fut OI flat) | yes (28) | **no** (125) | TARGET 14:17 → **B right** |

Notes, 16 Dec: real A/B splits went 4–4 (B right 09:50, 10:55, 11:35, 14:00; A right 10:20, 10:45, 12:35, 12:50).

Notes, 17 Dec: A+-only mode (max 2 trades). Blocked setups were not logged, so no A/B rows.
Two setups blocked by both versions (11:40, 12:10) hit target on a strong trend day. Still no clear edge for B.

Notes, 18 Dec: A+-only mode, no trades. No A/B rows logged.

Notes, 28 Dec: A+-only mode, no A/B rows. Room was tiny on three log-only CEs: 11:50 (5 pts, STOP), 12:45 (9 pts, TARGET),
13:30 (4 pts, TARGET). A room check would have blocked two winners and one loser.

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
| 15 Dec | 13:15 | afternoon high 25999 at the 26000 call wall | 2.1x (below 2.5x; fut OI −32k: futures short covering) | ~180 pts off the 25815 low (but after a 48-pt pullback) | 13:10 25900CE 266.9 → STOP 14:13 | 13:20 W5 26000PE 170.0 → TARGET 13:47 (flag would have been **right**, but under threshold) |
| 16 Dec | — | no bar ≥2.5x all day; max 1.8x at 09:45 (day low 25696, ~185 pts off the open) | 1.8x | ~185 pts | continuation PE from there → STOP (09:45 PE) | 09:50 CE zone-reject → TARGET 10:02 (a flag would have been **right**, but under threshold) |
| 17 Dec | 09:30 | day low 25481 (broke 25500) | 2.3x (fut OI +37k) | ~105 pts off the open | 09:30 breakdown not taken (75-pt chase bar) | 09:35 reclaimed 25542 (bear trap) → flag would have been **right** |
| 17 Dec | 11:55 | day high 25627 | 2.5x (fut OI −10k, short covering) | ~157 pts off the 09:35 low | went on to 25656 (12:05), 25669 by 14:00, closed 25663 | 12:10 pullback only to 25629 → flag **wrong** |
| 18 Dec | 10:50 | day high 25746, red bar closed 25709 | 4.0x (fut OI +40k on a red bar: shorts building) | ~203 pts off the 09:35 low 25543 | 10:50 range-break 25750CE 131.2 → TARGET; went on to 25769 by 11:05 | PE reversal would have lost → flag **wrong** |
| 18 Dec | 11:05 | day high 25769 | 5.0x (fut OI +22k) | ~226 pts off the low | 11:05 checklist-A+ CE (25750CE 145.25 @ 11:10, not taken) → STOP 11:52 | went 16 pts higher first (25785 at 11:45), then −75 by 11:55 → flag **right**, but early |
| 18 Dec | 11:45 | day high 25785 | 3.1x (fut OI −17k: short covering) | ~242 pts off the low | next bar −64 to 25709 | flag **right** (fast 75-pt drop) |
| 18 Dec | 14:30 | new day high 25795 | 2.8x (fut OI −17k: short covering) | ~250 pts off the morning low, after the midday range | held; 25808 at 15:10, closed 25809 at the high | flag **wrong** |
| 28 Dec | 10:20 | day high 25317 | 3.7x | ~153 pts off the 25164 low | 25300CE 112.0 → TARGET 10:44 (flag **wrong**) | 25300PE 62.65 → STOP |
| 28 Dec | 10:35 | day high 25328 | 3.4x | ~164 pts | 25300CE 118.55 → TARGET 10:51 | 25300PE 55.6 → TARGET, but only at 12:12 |
| 28 Dec | 10:40–11:30 (7 bars: 10:40, 10:50, 11:00, 11:15, 11:20, 11:25, 11:30) | day highs 25335 → 25374 | 2.5–5.2x | ~171–210 pts | 25350CE bought at each close → all STOP (11:39–11:57) | 25350PE bought at each close → all TARGET (11:58–12:05), none stopped first; flag **right**, but 30–80 min early |

Notes, 11 Dec:
- The 12:35 (2.4x) and 12:45 (2.1x) bars came with falling futures OI (short covering). Both were under the threshold.
- Refinement to test: count a spike only after an extended trend, not on the first bars out of a range.

Notes, 28 Dec: the seven bars from 10:40 are one event (a top built over 50 minutes), not seven independent wins.
A cluster of climax bars at the high, without progress, looks more useful than a single one. The first two flags were too early.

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
| 15 Dec | 26017 (gap +131 up) | high 26050 (09:20) | failed: below 25950 by 09:25, 25822 by 09:50 (−228) | 09:30 open-fail PE (25950PE) | not graded: server started 10:24 |
| 16 Dec | ~25873 (gap −67 down; 09:15 1m bar dropped at restart) | high 25880 (09:15), low 25696 (09:45) | **held**: no reclaim of the open; extended to 25696 by 09:45 | 09:40 PE 25800PE 200.4 (blocked by room) | STOP 10:03 (day closed 25651, low 25638) |
| 17 Dec | 25586 (gap −65 down) | high 25586 (09:15), low 25503 (09:20), 25470 (09:35) | **held** to 09:45: stayed under the open; 09:30 break of 25500 snapped back at 09:35 | none (09:30 PE was a 75-pt chase bar) | open reclaimed 10:40; day low 25456, high 25680, close 25663 (opening move fully reversed) |
| 18 Dec | 25710 (gap +47 up; 09:15 1m bar dropped at start, patched) | low 25564 in the first 5m (−146, gap filled), 25543 (09:35) | **held** to 09:45: stayed under the open and PDC 25663; 09:45 bar lifted to 25621 | 09:30 open-fail 25600PE 142.0 → STOP; 09:30 L8 spring 25600CE 145.8 → TARGET (missed: feed outage 09:34–10:10) | open reclaimed 10:45; day high 25819 at 15:25, close 25809 (opening move fully reversed, second day running) |
| 28 Dec | 25280 (flat vs the official close 25280.40) | low 25184 in the first 5m, 25170 (09:30 candle) | **held** to 09:45: stayed under the open (09:45 price ~25217) | 09:55 reject 25200PE 64.35 | STOP; open reclaimed by the 10:15 candle (+92, short covering); day high 25374, close 25351 (opening move fully reversed, third live session running) |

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
| 15 Dec | 11:00 | rising 5m support (#4) + major zone | hammer, fut OI +2k; flow AGAINST (calls +56L, puts −25L) | 22 Dec 25850CE 223.5 | TARGET 12:17 |
| 15 Dec | 13:00 | rising 5m support (#3) at 25922 PD mid | hammer, fut OI flat; flow AGAINST (calls +50L) | 25900CE 247.0 | TARGET 13:15 |
| 15 Dec | 13:20 | channel-top line (#4) at 26000 call wall | weak rejection, fut OI +4k; flow AGAINST (calls −12L, puts +75L) | 26000PE 170.0 | TARGET 13:47 |
| 15 Dec | 13:55 | channel-bottom line (#4) + 25942–25954 zone | bounce, fut OI −2k; flow AGAINST (calls +34L) | 25950CE 230.25 | STOP 14:51 |
| 16 Dec | 11:25 | flat 5m support 25768 (#3) | bounce, 0.3x, fut OI flat | 22 Dec 25800CE 185.2 | STOP 11:50 |
| 16 Dec | 11:35 | 25792–25798 ceiling (#4) | red rejection, 0.2x, fut OI flat | 25800PE 176.95 | TARGET 11:50 |
| 16 Dec | 11:55 | falling 5m support lines (#3) at 25736 | hammer 0.8x, fut OI +4k; flow AGAINST (puts −17.7L) | 25750CE 197.2 | STOP 12:12 |
| 16 Dec | 12:05 | falling resistance 25770 (#5) | rejection 0.6x, fut OI +7k | 25750PE 168.0 | TARGET 12:12 |
| 16 Dec | 12:25 | falling support 25685 (#4) | hammer 1.5x, fut OI +10k; flow AGAINST (calls +20L) | 25700CE 192.7 | 15:15 exit −8.7 |
| 16 Dec | 13:55 | rising 5m support 25697 (#3) | red doji 0.3x | 25700CE 200.0 | STOP 14:09 |
| 17 Dec | 11:00 | L8/L7 band from below (break-retest of 16 Dec support) | red rejection 1.8x, fut OI −2k; trend mixed (fut > VWAP) | 25600PE 152.0 | STOP |
| 17 Dec | 11:05 | L7 extension at 25595 (line ended 16 Dec on the user's chart) | upper-wick rejection, fut OI −12k | 25550PE 130.35 | STOP |
| 17 Dec | 12:00 | L8 hold from above (candle opened on the line) | green 2.5x, fut OI −10k; trend up | 25600CE 184.25 (live: overruled, "no real pullback / no room") | TARGET → overrule **wrong** |
| 17 Dec | 12:10 | H25640 hold (opened 2 pts above) | green 1.5x, fut OI −10k; 10 pts to 25663 | 25650CE 178.9 (live: overruled) | STOP → overrule **right** |
| 17 Dec | 12:20 | H25640 from below | red, 0.6x; **counter-trend** (fut > VWAP) | 25650PE 145.0 | TARGET |
| 17 Dec | 12:35 | H25640 from below | shooting star 0.4x; counter-trend | 25650PE 148.1 | TARGET |
| 17 Dec | 12:50 | H25640 hold (opened on the line) | green 0.2x, fut OI flat | 25650CE 168.3 (live: overruled) | STOP → overrule **right** |
| 17 Dec | 13:10 | L8 hold from above (opened 27 pts above, wick to 7 pts) | hammer 1.3x, fut OI flat; trend up | **TAKEN** 25600CE 171.15 | TARGET 13:45 (+20) |
| 18 Dec | 09:30 | L8 at 25554 from above (3rd test; 09:35 undercut to 25543 and closed back above) | spring, 0.5x, fut OI +9k; **counter-trend** (below open and VWAP) | 25600CE 145.8 (missed: feed outage) | TARGET |
| 18 Dec | 09:40 / 09:50 | L8 hold (09:50: 1.0x, fut OI +38k) | green; trend still down vs the open | 25550CE / 25600CE | no quote (option chain lost 09:31–10:12) |
| 18 Dec | 10:00 / 10:05 | H25640 from below | red rejections, counter-trend (fut > VWAP) | 25650PE | no quote (outage) |
| 18 Dec | 10:20 | H25640 hold from above | green, fut OI flat; fut > VWAP but spot below the open 25710 | 25650CE 142.45 (live 10:15: NO, trend fail on the open) | TARGET |
| 18 Dec | 10:25 | H25640 hold | fut OI −3k | 25650CE 149.55 | TARGET |
| 18 Dec | 10:35 | H25640 hold | fut OI +2k | 25650CE 142.85 | TARGET |
| 28 Dec | 10:00 candle | L8 at 25184 from below | red rejection, Dec fut OI −9k; with the trend; only ~6 pts above the held low 25170 | **TAKEN** 25200PE 75.45 @ 10:05 | STOP 10:15 (−20) |
| 28 Dec | 12:45 candle | falling resistance 25304 (#3) | red, RVOL just under 1x; trend mixed; room 8 | 25300PE 69.25 @ 12:50 | STOP ~13:57 (1m candles) |
| 28 Dec | 13:40 candle | rising support 25284 (#3) | green 1.3x, combined fut OI +5k; with the trend; room 3 | 25300CE 96.2 @ 13:45 | TARGET ~14:42 (1m candles) |

Notes, 14 Dec (W5: 4W / 4L / 1 flat): every fade **with** the option-writer flow (heavy call writing) won;
fades against short covering (12:35) and support bounces against call writing (11:35, 13:45) lost.
Candidate refinement: require the near-ATM OI flow on the trade side (calls written for a PE fade).

Notes, 15 Dec (W5: 3W / 1L): all four had the near-ATM flow **against** them at entry and three still won,
so the 14 Dec refinement is not supported. Running total 11–15 Dec: 8W / 5L / 1 flat. Keep W5 as is; keep logging the flow.

Notes, 16 Dec (W5: 2W / 3L / 1 flat): on a trend-down day both fades **with** the trend (PE at resistance) won,
and all four counter-trend CE bounces off support lost or went flat. Running total 11–16 Dec: 10W / 8L / 2 flat.
Candidate refinement: fade only in the direction of the day's trend (price vs VWAP / open).

Notes, 17 Dec (W5: 4W / 4L): the one real pullback to a user line with the trend (13:10 L8 hold) won.
Of the three "line hold" CEs where the candle opened on the line, two lost (12:10, 12:50) and one won (12:00), so
the "minimum pullback distance" idea is only 2–1 so far. Unlike 16 Dec, counter-trend PE fades at H25640 (12:20, 12:35) won:
the 16 Dec "with the trend only" refinement is not supported today. Running total 11–17 Dec: 14W / 12L / 2 flat.

Notes, 18 Dec (W5: 4W / 0L / 4 no quote): all four graded user-line setups won, and none passed the A+ checklist.
The 09:30 L8 spring was counter-trend. The three H25640 holds failed only on "spot below the day open". Running total
11–18 Dec: 18W / 12L / 2 flat. Counter-trend fades at user lines are 3W / 1L over the last two days (W: 17 Dec 12:20, 12:35, 18 Dec 09:30 spring; L: 18 Dec 09:25 L8, before the entry window).
The only checklist A+ of the day (11:05 CE, fuel +22k, 5.0x) came at a climax bar at the day high and lost; skipping it was right.
Rallies all day were short covering (fut OI falling); the two OI builds were on the 10:50 red bar (shorts) and the 11:05 climax.

Notes, 28 Dec (W5: 1W / 2L): the only trade of the day lost. The tline rule has no room check: the PE was bought just above a low that had
already held. L8 was crossed both ways during the morning ("skip choppy lines" is worth testing). Running total 11–28 Dec: 19W / 14L / 2 flat.
(21–24 Dec were not live sessions: 1m candles only, not graded.)

Notes, 28 Dec, fuel during rollover: six CE signals passed the checklist only on COMBINED Dec+Jan OI: 3W (10:35, 12:45, 13:30) / 3L (10:55, 11:50, 13:10),
net 0 before costs. `grade_rules.py` counts Dec OI alone, so it shows only the losing PE. Combined OI didn't separate good from bad CEs in a range.

## Also check

Bar parity (live 1m bars vs the replay) jumped on 9–10 Dec: 96–112 index minutes and up to 214
futures minutes differed, against 0–9 before. Check the live feed before relying on the engine.
11 Dec: 113/375 index minutes and 193/385 futures minutes differed (5 futures minutes missing live).
14 Dec: 72/375 index and 218/390 futures minutes differed (6 futures minutes missing). Server started 10:06: no option quotes or futures OI before 10:07; 10:06 minute missing.
18 Dec: 110/375 index and 197/380 futures minutes differed (10 futures minutes missing). The 09:15 1m bar was dropped at start; a WebSocket outage
09:34–10:10 (2,137 s) lost all option-chain snapshots 09:31–10:12. 1m bars for 09:15–10:12 were patched from FYERS history after the close.
28 Dec: 19/375 index and 91/375 futures minutes differed after patching. The Mac slept (lid closed) at 13:55:15: no ticks or option-chain snapshots
after that. 1m bars 13:55–15:29 were patched from FYERS history after the close; results after 13:55 use 1m candles, not bid/ask.
PDC: the 15:29 bar is not always the official close (24 Dec: 25263.65 vs 25280.40). `live_check.py` and `structure.py` now use the daily bar;
`major_levels.py` and `grade_rules.py` still use the last regular-session price.
