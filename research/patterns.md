# Pattern watchlist

Patterns noticed in live sessions, tracked over the coming weeks before any of them becomes
strategy code. This file is the step **before** a pre-registered test
(`research/preregistration/`) and before a new strategy version (`strategies/registry.yaml`).

**Lifecycle:** `WATCHING` (seen, collecting days) → `READY_TO_TEST` (about 10 or more examples;
write a pre-registration with fixed thresholds, then backtest on history) → `ADOPTED` (new
strategy version or setting) or `REJECTED` (record why).

**Rules:**
- Write the rule precisely enough that someone else would mark the same days.
- Log **every** day the condition occurred, including the days it failed, not just the winners.
- Grade outcomes on the option: stop −20 / target +20, buy at the ask, check against the bid.
- Thresholds are fixed here before they are backtested, and are not tuned on the same days.

---

## C001: OI-backed break of a level, entered on the 1m retest
**Status:** WATCHING · **First seen:** 2026-11-30 · Full data: [example](examples/2026-11-30_C001_bull_25865.md)

S1 = the strike defending the level from below; R1 = the strike defending it from above.
W = the 30 min before the break candle opens.

| Step | Breakout (bullish), buy CE | Breakdown (bearish), buy PE |
|---|---|---|
| 1. Level | Resistance tested at least twice | Support tested at least twice |
| 2. Stall | At least 30 min just **below** the level | At least 30 min just **above** the level |
| 3. Writers build | **S1 put OI up ≥10%** over W, rising steadily (≥4 of 6 five-minute steps) | **R1 call OI up ≥10%** over W, rising steadily |
| 4. Sellers, not buyers | S1 put IV **not rising** | R1 call IV **not rising** |
| 5. Writers hold | S1 put OI doesn't fall when price dips toward it | R1 call OI doesn't fall when price rises toward it |
| 6. No opposite wall | R1 call OI **not rising** (≤ +3%) | S1 put OI **not rising** (≤ +3%) |
| 7. Break | 5m **close above** the level, futures RVOL ≥ 1.3 | 5m **close below** the level, futures RVOL ≥ 1.3 |
| 8. Retest + trigger | 1m touches the level within 5 min, then **buy on the first green 1m close** | 1m touches the level within 5 min, then **buy on the first red 1m close** |
| 9. Confirm at entry | R1 call OI **falling** (call writers leaving) | S1 put OI **falling** (put writers leaving) |
| Cancel | 1m close back below the level | 1m close back above the level |
| Exit | **Option: −20 stop / +20 target**, out by 15:15 | Same |

**Today's example (30 Nov, bullish, level 25865: S1 = 25850, R1 = 25900):**
1. NIFTY failed at 25860–25864 five times (11:15–11:50), then stalled below it until 12:00.
2. Meanwhile, 25850 put OI rose **+16.8%**, in **6 of 6** five-minute steps. These were most likely put sellers: the put's price lagged what NIFTY's fall implied, and its IV slipped (see the notes below the table).
3. Put OI kept rising even when NIFTY dipped to 25833 at 11:55, so the sellers didn't close. 25900 call OI was flat (−0.8%).

OI in the 30 min before the break (W = 11:30–12:00), then the first snapshot after the break:

| Snapshot | NIFTY | 25850 PE OI (S1) | 25850 PE IV | 25850 PE bid | 25800 PE OI | 25900 CE OI (R1) | Reading |
|---|---|---|---|---|---|---|---|
| 11:30:36 | 25850.4 | 12.07M | 18.45 | 105.35 | 21.76M | 19.81M | W starts |
| 11:35:39 | 25844.3 | 12.94M | 18.46 | | 22.70M | 19.53M | dip; put OI up |
| 11:40:42 | 25855.7 | 13.26M | 18.20 | | 22.90M | 19.59M | |
| 11:45:45 | 25844.6 | 13.45M | 18.24 | | 23.24M | 20.06M | dip; put OI up |
| 11:50:48 | 25857.4 | 13.69M | 18.17 | | 23.30M | 19.63M | |
| 11:55:50 | 25843.9 | 13.77M | 18.18 | | 23.16M | 19.93M | low of W (1m low 25833); put OI still up |
| 11:59:52 | 25844.0 | **14.10M** | 18.22 | 102.95 | 23.55M | 19.65M | W ends |
| **Change over W** | −6.4 | **+16.8%** (6 of 6 steps up) | **−0.23** | **−2.40** | +8.2% | **−0.8%** | |
| 12:05:55 | 25865.7 | 13.90M (−1.4%) | 18.37 | | 21.92M (−6.9%) | **19.01M (−3.3%)** | after the break: both sides unwinding. Put writers taking profit (25800 −6.9%), call writers leaving R1 (−3.3%); S1 held (−1.4%) |

All strikes, Dec 1 expiry (confirmation that the build-up wasn't only at one strike):

| Time | NIFTY | PCR | Total put OI | Total call OI | Reading |
|---|---|---|---|---|---|
| 11:20:31 | 25863.6 | 0.796 | 232.8M | 292.6M | stall begins |
| 11:25:33 | 25857.9 | 0.809 | 235.1M | 290.5M | |
| 11:30:36 | 25850.4 | 0.818 | 237.3M | 290.0M | W starts |
| 11:35:39 | 25844.3 | 0.841 | 241.9M | 287.7M | |
| 11:40:42 | 25855.7 | 0.847 | 243.6M | 287.6M | |
| 11:45:45 | 25844.6 | 0.848 | 245.5M | 289.5M | |
| 11:50:48 | 25857.4 | 0.859 | 247.1M | 287.6M | |
| 11:55:50 | 25843.9 | 0.855 | 246.6M | 288.5M | lowest price in W |
| 11:59:52 | 25844.0 | 0.863 | 248.6M | 288.1M | W ends |
| **Change 11:20 → 12:00** | **−19.6** | **+0.067** | **+15.8M** | **−4.5M** | puts built, calls didn't, while price fell |
| 12:05:55 | 25865.7 | 0.863 | 243.8M | 282.6M | after the break: both sides close (puts −4.8M, calls −5.5M) |
| 12:10:59 | 25894.2 | 0.869 | 244.4M | 281.4M | |
| 12:15:02 | 25875.7 | 0.907 | 246.1M | 271.4M | puts rebuilding, calls −16.7M since 12:00 |

> **Note:** PCR rose most of the day (0.59 at the open, about 1.2 by the close), which is typical the day before expiry. What made 11:20–12:00 special is that **PCR rose while price fell**. The rule should check that combination, not PCR alone.

How "sellers" was judged (OI only shows that new contracts were opened; every new contract has a buyer and a seller, so the question is which side was pushing):
- **Price:** NIFTY fell 6.4 points over W. With delta −0.49, the put should have gained about +3. Its bid instead fell **2.4**, about 5 points short. About 1 of that is time decay, and about 1.3 is the market-wide IV drop. The rest points to selling pressure.
- **IV:** the put's IV fell −0.23, but ATM IV fell by about the same across the market that afternoon, so this is weak evidence on its own.
- **Trades:** 45% of the 25850 PE's volume traded at the bid (sellers hitting it) against 40% at the ask. That's a slight seller tilt, but the 25900 CE showed the same tilt (43% / 38%), so it isn't specific to this strike.
- **Verdict:** probably writers, not proven. The size, steadiness and dip-holding of the OI (steps 3 and 5) carry more weight than the "sellers" check.
4. **12:00:** the 5m candle closed at 25868.9 on about 6x futures volume.
5. **12:05:** the 1m candle retested 25864. **12:06:** a green candle closed, so the entry came at **12:07**.
6. By then 25900 call OI had dropped **−3.3%**: the call writers were leaving.
7. **Trade:** bought the 25900 CE at **101.35**. Worst point **−3.6**; **+20 at 12:48** ✅.

S000 took the same move at 12:11, at 112.8: worst −14.65, +20 at 12:50, and its spot stop was hit at 12:15.

| Date | Dir | Level | Entry | Option, ask | Worst | Result |
|---|---|---|---|---|---|---|
| 2026-11-30 | Bull | 25865 | 12:07 | 25900CE, 101.35 | −3.6 | ✅ +20 at 12:48 |

---

## C002: Rejection at an OI wall on a lower high (failed retest of a flipped level)
**Status:** WATCHING · **First seen:** 2026-12-01 · Full data: [example](examples/2026-12-01_C002_bear_26000.md)

L = a level that broke earlier the same day and then flipped (resistance → failed support, or the reverse),
sitting on the strike with the largest OI on that side within ±100 points. W = the 30 min before the test.

| Step | Rejection down (bearish), buy PE | Rejection up (bullish), buy CE |
|---|---|---|
| 1. Level | L broke **up** earlier and failed back below it | L broke **down** earlier and failed back above it |
| 2. Test | Price retests L from below and makes a **lower high** (≤ L, below the previous swing high) | Price retests L from above and makes a **higher low** |
| 3. Writers build | **Call OI at L up ≥20%** over W, rising in ≥4 of 6 five-minute steps | **Put OI at L up ≥20%** over W, rising steadily |
| 4. Sellers, not buyers | Call IV at L not rising (≤ +0.5) | Put IV at L not rising (≤ +0.5) |
| 5. Writers hold | Call OI at L **doesn't fall** during the test (within 10 points of L) | Put OI at L doesn't fall during the test |
| 6. PCR vs price | PCR **falls** over W while NIFTY is flat (±15 points) | PCR **rises** over W while NIFTY is flat |
| 7. Breadth | BankNifty makes a **lower high** on the test, and HDFCBANK or ICICIBANK doesn't make a new high | BankNifty makes a **higher low**, and HDFCBANK or ICICIBANK doesn't make a new low |
| 8. Trigger | Buy on the **first red 1m close** after the test high | Buy on the **first green 1m close** after the test low |
| 9. Confirm | Futures trades ≥50% at the bid in the 5 min of the test | Futures trades ≥50% at the ask |
| Cancel | 1m close above L | 1m close below L |
| Exit | **Option: −20 stop / +20 target**, out by 15:15 | Same |

Differs from C001: C001 trades a **break** through a level that writers supported; C002 trades a **rejection**
at a level that writers are defending.

**Today's example (1 Dec, expiry day, bearish, L = 26000):**
1. 26000 broke up at 09:27 (high 26077 at 09:30), then failed back below it by 09:47–09:51 (writer flip).
   Highs kept falling: 26077 → 26057 → 26002 (09:57) → **25995 (10:15)**.
2. Over W (09:48–10:16): 26000 call OI **25.0M → 34.8M (+39%)**, rising at almost every snapshot; IV flat
   (27.4 → 27.6). 26000 put OI fell 24.5M → 20.7M. PCR **0.992 → 0.854** while NIFTY was flat (26006 → 25993).
3. On the 10:15 test (NIFTY 25995, 5 points from L), 26000 call OI stayed at **34.8M**: the writers held.
4. BankNifty's 10:15 high (64305) was below its 09:57 high (64344); ICICIBANK slid (1656.7 → 1652).
   Futures trades were 52% at the bid in the 10:15 bucket. VIX and futures OI were flat (no signal).
5. 10:16 closed red, so the entry came at **10:17**: 25950PE at ask **53.9**. Worst **−2.0**, **+20 at 10:23** ✅.
   NIFTY fell to 25906 by 10:31. The live analyzer printed Bias BEARISH at 10:17:09.

| Snapshot | NIFTY | 26000 CE OI | 26000 CE IV | 26000 PE OI | 25950 CE OI | PCR | Reading |
|---|---|---|---|---|---|---|---|
| 09:48 | 26006 | 25.0M | 27.4 | 24.5M | 8.8M | 0.992 | W starts |
| 09:54 | 25972 | 29.3M | 28.9 | 21.5M | 10.7M | 0.907 | |
| 10:00 | 25980 | 31.2M | 28.0 | 21.6M | 11.7M | 0.875 | |
| 10:07 | 25957 | 31.8M | 27.9 | 20.8M | 12.5M | 0.877 | |
| 10:13 | 25983 | 34.8M | 27.5 | 20.3M | 13.7M | 0.862 | |
| **10:16** | **25993** | **34.8M** | 27.6 | 20.7M | 14.1M | 0.854 | **test: writers hold** |
| **Change over W** | −13 | **+39%** | +0.2 | −15% | +60% | **−0.138** | |
| 10:22 | 25963 | 35.2M | 27.6 | 22.3M | 13.7M | 0.870 | falling |
| 10:31 | 25912 | 36.0M | 27.6 | 17.6M | 16.7M | 0.824 | low 25906 |

| Date | Dir | Level | Entry | Option, ask | Worst | Result |
|---|---|---|---|---|---|---|
| 2026-12-01 | Bear | 26000 | 10:17 | 25950PE, 53.9 | −2.0 | ✅ +20 at 10:23 |

---

## C003: False breakdown reversal (spot breaks, futures don't)
**Status:** WATCHING · **First seen:** 2026-12-02 · Full data: [example](examples/2026-12-02_C003_bull_25537.md)

L = the day's low (bullish case) or high (bearish case) before the break. All futures checks use the
near-month futures' OWN chart (its own day low/high and VWAP), not spot-equivalents.

| Step | False breakdown, buy CE | False breakout, buy PE |
|---|---|---|
| 1. Spot break | Spot makes a new day low below L | Spot makes a new day high above L |
| 2. Futures divergence | Futures do **not** break their own day low | Futures do **not** break their own day high |
| 3. No volume | Futures 1m volume over the break **< average** (≤ 0.7x) | Same |
| 4. Stretched | Futures **≥ 70 points below** their VWAP | Futures ≥ 70 points above VWAP |
| 5. Selling exhausted | Futures trade side stops being bid-heavy (bid share falls below 50%) | Ask share falls below 50% |
| 6. No fear / no demand | ATM/next PE traded mostly **at the bid** (puts sold at the low); VIX flat (≤ +0.2) | ATM/next CE traded mostly at the bid; VIX flat |
| 7. Trigger | First futures 1m bar with **≥ 70% at the ask on ≥ 2x average volume**, or the first **higher low** that holds → buy ATM CE | First bar ≥ 70% at the bid on ≥ 2x volume, or first lower high → buy ATM PE |
| Cancel | Futures break their own day low | Futures break their own day high |
| Exit | **Option: −20 stop / +20 target**, out by 15:15 | Same |

Exception to the VWAP filter: this is the only setup that allows a CE with futures below VWAP (or a PE
above), because step 4 requires the stretch. The OI may still look bearish at the low (as on 2 Dec);
C003 trusts futures volume and flow over the OI at an extreme.

**Example (2 Dec, bullish, L = 25547 from 10:51):**
1. 12:03–12:05: spot broke to **25537**; futures low **25662** stayed above their 10:51 low **25659**.
2. Futures 1m volume 4–6k against a 9.3k average (**0.3x** over the last 5 minutes); futures **−95 from VWAP**.
3. Futures trade side: 69% at the bid (12:00) → **36%** (12:06). 25600 PE 45–52% and 25550 PE 57% **at the bid**. VIX 16.1–16.2.
4. OI looked bearish: NIFTY PCR 0.686 → 0.645, calls written at 25500–25600; SENSEX PCR 0.62 → 0.56. It was wrong at the extreme.
5. Trigger: 12:09–12:11 futures **85% at the ask** on 23.5k (2.5x); higher low 25547 at 12:15.

| Entry | Signal | 25600CE ask | Worst | Result |
|---|---|---|---|---|
| 12:07 | steps 1–6 complete (early) | 200.00 | −3.55 | ✅ +20 at 12:35 |
| 12:10 | step 7 ask burst | 202.05 | −0.75 | ✅ +20 at 12:35 |
| 12:17 | step 7 higher low | 206.55 | −2.35 | ✅ +20 at 12:38 |

| Date | Dir | Level | Entry | Option, ask | Worst | Result |
|---|---|---|---|---|---|---|
| 2026-12-02 | Bull | 25547 | 12:10 | 25600CE, 202.05 | −0.75 | ✅ +20 at 12:35 |

---

## C004: Confirmed break, spot and futures together on a volume spike (hold-below entry)
**Status:** WATCHING · **First seen:** 2026-12-02 · Full data: [example](examples/2026-12-02_C004_bear_25645.md)

The opposite of C003: a break that both charts confirm, on volume. For when no retest comes (C001 waits
for one). L = a key level (day low/high, a user level, an OI wall) that has held at least twice.

| Step | Breakdown, buy PE | Breakout, buy CE |
|---|---|---|
| 1. Level | Spot L tested at least twice and held | Same, resistance |
| 2. Both break | Spot closes a 1m bar below L **and** futures break their own day low in the same minute or the next | Spot above L **and** futures above their own day high |
| 3. Volume spike | Futures 1m volume on the break **≥ 1.5x** the session average (and well above the bars before) | Same |
| 4. Flow | Futures trade side **≥ 65% at the bid** in the break bucket | ≥ 65% at the ask |
| 5. VWAP | Futures **below** VWAP. A stretch (≥ 70 points) is **not** a blocker when steps 2–4 and 6 are strong and there are ≥ 50 points of room to the next wall (relaxed 2026-12-03). If the break comes on thin volume or with writers not confirming, see C003 instead | Above VWAP; same stretch rule |
| 6. OI | Total OI: net call writing over 30 min (calls − puts ≥ +5M) and PCR falling; SENSEX PCR falling too | Net put writing, PCR rising |
| 7. Entry | If no retest within 3 min: buy ATM PE when the next 1m bar **closes below L** (hold-below) | Next 1m close above L → ATM CE |
| Cancel | 1m close back above L, or futures back above their broken low | Mirror |
| Exit | **Option: −20 stop / +20 target**, out by 15:15 | Same |

Strike-level capitulation (step-9 style in C001) is not required; on the first example the 25650 put
writers were still adding, but every other check agreed.

**Example (2 Dec, bearish, L = 25645), blocked by the morning window and the no-chase rule (about 180
points off the day's high), so not taken:**

| | 09:50 (false, spot only) | **09:54 (real, both)** |
|---|---|---|
| Spot | 25643 low, closed back above | closed **25637**, then 25631 |
| Futures own low 25751 | held (25755) → divergence | **broken** (25745, then 25730) |
| Futures volume | 10.2k (0.3x) | **48.1k**, then 37.4k (avg about 32k; the bars before were 5–13k) |
| Futures trade side | 43% at the bid | **71% at the bid** |
| Futures vs VWAP | −45 | −50 |
| NIFTY total OI, 30 min | net −15.5M | **net −13.2M**, PCR 0.791 → 0.736 |
| SENSEX PCR | 0.691 → 0.618 | 0.665 → 0.613 |

| Entry | Option, ask | Worst | Result |
|---|---|---|---|
| 09:50 (spot-only break) | 25600PE, 179.60 | −10.90 | +20 at 10:12 (messy) |
| **09:55** (hold-below after the both-break) | 25600PE, 184.80 | **−3.00** | ✅ +20 at 10:15 |
| 09:58 | 25600PE, 186.45 | −4.25 | ✅ +20 at 10:15 |

No retest of 25645 came (the highest bounce was 25641 at 09:59), so a C001 entry would have been missed.

| Date | Dir | Level | Entry | Option, ask | Worst | Result |
|---|---|---|---|---|---|---|
| 2026-12-02 | Bear | 25645 | 09:55 | 25600PE, 184.80 | −3.0 | ✅ +20 at 10:15 (blocked by rule, not taken) |

---

## C005: VWAP rejection after a short-covering rally
**Status:** WATCHING · **First seen:** 2026-12-03 · Full data: [example](examples/2026-12-03_C005_bear_vwap_25645.md)

A counter-trend rally back toward futures VWAP that is powered by shorts covering rather than new buyers.
It runs out of fuel at VWAP, and the trend resumes. VWAP is the zone where this reversal trade is taken,
so a stretch from VWAP is not the signal here. Mirror for a dip toward VWAP from above.

| Step | Bearish (rally into VWAP from below), buy PE | Bullish (dip into VWAP from above), buy CE |
|---|---|---|
| 1. Context | Futures below VWAP; a rally of **≥ 50 spot points** off the day low | Futures above VWAP; a dip of ≥ 50 points off the day high |
| 2. Reach VWAP | Futures come **within 15 points** of their VWAP but no 1m close above it (or spot pokes a major level sitting near the VWAP spot-equivalent) | Within 15 points, no 1m close below |
| 3. Push fades | The last **3+ futures 1m bars** of the push are each **< 0.7x** the session average, after the rally's earlier bars at ≥ 1x | Same |
| 4. Short covering | Futures OI **falling** while price rises (≥ 15k lower over the last 15 min): no new longs | Futures OI falling while price falls (longs exiting) |
| 5. Flow flips | Futures trade side moves from **≥ 65% at the ask** earlier in the rally to **bid ≥ ask** in the latest 3-min bucket | From ≥ 65% bid to ask ≥ bid |
| 6. Trigger | Spot 1m **close back below** the level it poked (or below the last 5 bars' lows) **and** futures ≥ 10 points off their rally high → buy the ATM/1-ITM PE on the next bar | Mirror → CE |
| 7. Room | Next support/put wall **≥ 40 points** away | Next resistance ≥ 40 points away |
| Cancel | 1m close above the rally high, or futures close above VWAP | Mirror |
| Exit | **Option: −20 stop / +20 target**, out by 15:15 | Same |

Option-chain OI is **not** a condition. On the first example it was still bullish (PCR rising, puts
written below, calls unwinding) and lagged the turn: at VWAP the futures tell you first.

**Example (3 Dec, bearish, level 25645, futures VWAP 25827 = spot-equivalent about 25665):**
- **The rally:** off the 10:47 low (25564), the move ran up to **25657 at 11:26** (futures 25818, 10 points under VWAP).
- **Volume faded:** the push bars were 14.8k and 18.5k (11:21–11:22), then **2.9k, 8.8k, 4.6k, 3.0k** against an average of 12.6k.
- **Futures OI fell while price rose:** **12.154M → 12.135M** (11:14 → 11:26).
- **The flow flipped:** futures trade side went from **77% ask (11:12)** to 36/14, then **30/31 (11:24)**, 22/30 and **23/47 (11:30)**.
- **Trigger:** spot closed back below 25645 at 11:28 (25638).

| Entry | Option, ask | Worst | Result |
|---|---|---|---|
| 11:29 (after the 11:28 close) | 25650PE, 143.75 | −5.75 | ✅ +20 at 11:35 (best +37 by 11:37) |
| 11:28 open (aggressive, on the 11:27 futures drop) | 25650PE, 140.35 | −2.3 | ✅ +20 at 11:35 |

Not called live: my checks at the time were reading the bullish option OI and missed the futures fade.

| Date | Dir | Level / VWAP | Entry | Option, ask | Worst | Result |
|---|---|---|---|---|---|---|
| 2026-12-03 | Bear | 25645 / 25827 fut | 11:29 | 25650PE, 143.75 | −5.75 | ✅ +20 at 11:35 (not taken) |
