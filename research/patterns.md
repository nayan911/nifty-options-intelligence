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
