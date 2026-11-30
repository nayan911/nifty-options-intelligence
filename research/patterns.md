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
2. Meanwhile, 25850 put OI rose **+16.8%**, in **6 of 6** five-minute steps. Put IV *fell* (−0.23), so these were sellers.
3. The writers kept adding even when NIFTY dipped to 25833 at 11:55. 25900 call OI was flat (−0.8%).
4. **12:00:** the 5m candle closed at 25868.9 on about 6x futures volume.
5. **12:05:** the 1m candle retested 25864. **12:06:** a green candle closed, so the entry came at **12:07**.
6. By then 25900 call OI had dropped **−3.3%**: the call writers were leaving.
7. **Trade:** bought the 25900 CE at **101.35**. Worst point **−3.6**; **+20 at 12:48** ✅.

S000 took the same move at 12:11, at 112.8: worst −14.65, +20 at 12:50, and its spot stop was hit at 12:15.

| Date | Dir | Level | Entry | Option, ask | Worst | Result |
|---|---|---|---|---|---|---|
| 2026-11-30 | Bull | 25865 | 12:07 | 25900CE, 101.35 | −3.6 | ✅ +20 at 12:48 |
