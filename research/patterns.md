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

## C001: OI-backed break of a level, entered on the 1m retest (breakout and breakdown)
**Status:** WATCHING · **First seen:** 2026-11-30 (12:05–12:11, bullish) · **Parts:** P002 (OI build-up) + P001 (retest entry) + adopted option exits

A candidate strategy built from the 30 Nov 12:06 trade. It's written for both directions with
fixed thresholds. Each part is also tracked separately (P001, P002), so we can see which part
carries the edge.

| Step | Breakout (bullish), buy CE | Breakdown (bearish), buy PE |
|---|---|---|
| **1. Level** (spot, 5m) | Resistance tested at least twice (swing-high cluster, previous day's high, opening-range high, round number) | Support tested at least twice (swing-low cluster, previous day's low, opening-range low, round number) |
| **2. Stall** | For at least 30 min, NIFTY stays within 30 points **below** the level without a 5m close above it | For at least 30 min, NIFTY stays within 30 points **above** the level without a 5m close below it |
| **3. OI build-up** (in the stall window, summed over the 1–2 strikes between price and the next strike beyond it) | **Put OI rises by at least 2M** at the 1–2 strikes just **below** price, and **call OI does not rise** at the level's strike or the one above | **Call OI rises by at least 2M** at the 1–2 strikes just **above** price, and **put OI does not rise** at the level's strike or the one below |
| **3b. Divergence** (strengthens the signal, not required) | Price makes a **lower** low in the window while PCR makes a **higher** high | Price makes a **higher** high in the window while PCR makes a **lower** low |
| **4. Break** (spot, 5m) | A 5m candle **closes above** the level, futures RVOL ≥ 1.3 | A 5m candle **closes below** the level, futures RVOL ≥ 1.3 |
| **5. Retest** (spot, 1m) | Within 5 min of that close, a 1m low comes within 0.25 × 5m ATR of the level | Within 5 min of that close, a 1m high comes within 0.25 × 5m ATR of the level |
| **6. Trigger** (spot, 1m) | Close of the first **green** 1m candle after the touch, still above the level | Close of the first **red** 1m candle after the touch, still below the level |
| **Cancel** | Any 1m close back below the level before entry | Any 1m close back above the level before entry |
| **7. Trade** | Buy the ATM **CE** (nearest weekly) at the ask | Buy the ATM **PE** (nearest weekly) at the ask |
| **8. Exit** (on the option) | Stop −20 / target +20; square off at 15:15; no entries after 15:00 | Same |
| **Context to log** (not filters) | 15m trend, futures vs VWAP, BankNifty and heavyweights' direction, ATM IV, time of day, days to expiry | Same |

**Things to watch in the bearish version:**
- Options gain IV when NIFTY falls. That helps a PE beyond delta, so the +20 may come sooner on the same spot move.
- Falls tend to be faster than rallies, so the retest may be shallower or skipped. Log the
  breaks that never retest, as "no entry", to measure how much is missed.
- The day before expiry, put writers defending big put-OI strikes can make a breakdown fail
  near the biggest put-OI strike. Log the distance to it.

**What would prove it wrong:**
- Breaks in the direction of the OI build-up hit +20 on the option no more often than breaks
  without a build-up, or than S000 on the same days.
- C001 entries are stopped out more often than S000's because the retest isn't finished.

**Evidence** (option −20/+20, buy at the ask, check against the bid):

| Date | Dir | Level | Stall / OI window | OI build-up | Divergence | Break (5m close, RVOL) | Retest touch | Entry | Option, ask | Worst | Result | S000 same move |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-11-30 | Bull | 25865 swing-high cluster (highs 25860–25864, 11:15–11:50) | 11:20–12:00, range 25833–25864 | 25850 PE +3.17M, 25800 PE +2.53M; 25900 CE −0.41M | ✅ 11:55 low 25833 while PCR 0.859 → 0.863 | 12:00 bar closed 25868.9; futures volume 85,865 against 7,000–21,000 before | 12:05 1m low 25864.15 (red candle) | 12:07:00, on the close of the green 12:06 candle at 25867.75 | 25900CE, 101.35 | −3.60 | ✅ +20 at 12:48:55 | entry 12:11 @ 112.8: −14.65, +20 at 12:50 (spot stop hit 12:15) |

---

## P001: Enter on the 1m retest, not after the 5m retest bar closes
**Status:** WATCHING · **First seen:** 2026-11-30

**Rule:**
1. A 5m candle closes beyond an S/R level, with futures RVOL ≥ 1.3.
2. Within the next 5 minutes, a 1m candle touches the level (within 0.25 × 5m ATR) and
   closes back on the breakout side.
3. Enter on the close of the first 1m candle in the breakout direction after that touch.
4. The trade is invalid if a 1m candle closes back through the level.

**Compare against:** S000's entry on the same setup.

**Why it might work:** S000 waits for the 5m retest bar to close and then for a 1m trigger, so
it often enters after the move has left the level. That means a higher option price and a
deeper dip against you.

**What would prove it wrong:** early entries get stopped out more often than S000's entries,
because the retest isn't finished when we enter.

| Date | Level | P001 entry | S000 entry | Option | P001 worst / result | S000 worst / result |
|---|---|---|---|---|---|---|
| 2026-11-30 | 25865 swing-high cluster (bull) | 12:07:00, NIFTY 25867.75 (first green 1m after the 12:05 touch) | 12:11, NIFTY 25892.7 | 25900CE | ask 101.35: −3.60 / +20 at 12:48:55 | ask 112.8: −14.65 / +20 at 12:50:51 |

---

## P002: Cumulative put writing under a level while price stalls (bullish; mirror for bearish)
**Status:** WATCHING · **First seen:** 2026-11-30

**Rule (bullish):**
1. Over 30–40 minutes, NIFTY stays within about 30 points just below a resistance level.
2. In that time, put OI at the 1–2 strikes just below price rises by at least 2M in total.
3. Call OI at the strike at or just above the level does not rise.
4. A stronger version: price makes a lower low while PCR makes a higher high.

**Bearish mirror:** call OI builds at the strikes just above price while price stalls under
support.

**Prediction:** the next break of the level goes in the direction of the writing.

**Note:** the per-minute buildup labels missed this. On 30 Nov they read 30 of 41 NEUTRAL from
11:20 to 12:00. The signal is only visible in the cumulative OI per strike, so the planned OI
tool must track this (see the oi_at.py idea).

**What would prove it wrong:** breaks against the writing are as common as breaks with it.

| Date | Window | Level | Put OI build | Call OI near level | Divergence | Break direction | Result |
|---|---|---|---|---|---|---|---|
| 2026-11-30 | 11:20–12:00 | 25865 | 25850 PE +3.17M, 25800 PE +2.53M | 25900 CE −0.41M, 25800 CE −0.71M | yes: 11:55 lower low 25833, PCR 0.859 → 0.863 | up at 12:00 (+94 by 13:15) | ✅ |

---

## P003: S000's 1m stop tightening moves the stop into the retest zone
**Status:** WATCHING · **First seen:** 2026-11-30

**Observation:** S000 moves the setup stop (below the level) up to the nearest 1m support when
that support sits between the setup stop and entry − 8. On 30 Nov 12:11 this moved the stop
from 25862.1 to 25874.2. The 12:15 dip to 25871.95 hit the tightened stop but held above both
the level (25865) and the setup stop.

**What to log:** for each candidate, whether the setup stop alone would have survived, and
whether the tightened stop was hit.

**Note:** this matters less now that exits use the option price (stop −20 on the option), but
it still affects S000's spot-based statistics and any future spot-based version.

| Date | Candidate | Setup stop | Tightened stop | Low after entry | Setup stop survived? | Tightened stop hit? |
|---|---|---|---|---|---|---|
| 2026-11-30 | 12:11 bull 25865 | 25862.1 | 25874.2 | 25871.95 | ✅ | ❌ hit 12:15 |

---

## P004: Pullback at 15:00 (closing-price window) the day before expiry
**Status:** WATCHING · **First seen:** 2026-11-30

**Observation:** at 15:00, NSE's closing-price window starts. The day before a weekly expiry,
a sharp 1-minute spike against the trend can appear then. On 30 Nov the 15:00 1m candle
dropped 20 points (25955 → 25935.65) and fully recovered by 15:09.

**What to log:** the size of the 15:00–15:01 move, whether it is against the 15m trend, the
recovery time, and the day type (day before expiry, expiry day, normal).

| Date | Day type | 15:00 move | Against trend? | Recovered by | Effect on an open trade |
|---|---|---|---|---|---|
| 2026-11-30 | day before expiry (Dec 1) | −20 (25955 → 25935.65) | yes | 15:09 | 14:56 trade: option −9.45, spot stop hit |

---

## Adopted

- **Option-premium exits** (2026-11-30): stop −20 / target +20 on the option; entries are
  still decided on spot. Commit 3bdefa4. Both 30 Nov trades hit +20 under this rule, against
  1 of 2 under S000's spot stop.
