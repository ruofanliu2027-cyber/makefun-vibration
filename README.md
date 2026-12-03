[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/ruofanliu2027-cyber/makefun-vibration/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/ruofanliu2027-cyber/makefun-vibration/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

# Vibration Trend Classification and Onset Estimation

Entry for the [make.fun bounty](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) "Vibration Trend Classification and Onset Estimation" ($20).

`main.py` (Python 3.13, standard library only) reads one JSON line per case
from `MAKEFUN_INPUT_DIR/<id>.in` (`timestamps`, `values`) and writes one JSON
line to `MAKEFUN_OUTPUT_DIR/<id>.out` (`label`, `onset_time`).

## Approach

All level analysis is done on log10(values): vibration amplitudes are
multiplicative, so log space makes noise, drift and level changes comparable
across scales. Onset fitting for a rise is done in linear space, where a
linear rise is a straight line.

1. **Floor split.** Inactive low "floor" readings are separated from active
   readings by a two-class (Otsu) split of the log-values, accepted only
   when the lower cluster's median sits far below the dominant level, so a
   genuine low baseline or operating level is not mistaken for floor.
2. **Glitch removal.** Isolated glitches are removed with a
   neighbour-agreement test.
3. **Rules A/B.** Fewer than 15 active readings, or an active span under 14
   days, gives `insufficient_data`.
4. **Noise scales.** Two robust sigmas: a point-to-point sigma from
   consecutive differences, and a level sigma from consecutive block
   medians, which also captures slow operating-level wander.
5. **Spike.** An elevated multi-reading run that recovers to the earlier
   baseline, with a raw-peak amplitude floor so noise excursions are not
   mistaken for spikes.
6. **Step / rise.** Binary segmentation (L2 on block medians, prefix sums)
   finds the jump; the post-onset shape is a rise when the post level keeps
   climbing — second vs fourth quarter, a robust slope, or a long
   10%-to-80% transition from the pre level to the plateau (a step jumps
   between adjacent readings, a rise climbs over tens of days).
7. **Rise onset.** Primarily a back-extrapolation of the early rise to the
   pre-rise baseline (linear space), with a flat-then-linear change-point
   fit (local to a tight window around the jump, so a plateau after a fast
   rise cannot drag it late) and the first sustained exceedance of the
   pre-rise baseline (4 of the next 6 rolling medians above it) as
   fallbacks.
8. **Rule C.** A tail-only departure of 2–5 readings inside 7 days gives
   `insufficient_data`.
9. **Start-block recovery.** A tight low block at the very start that was
   split off as floor is reconsidered as a low baseline (a step) when
   nothing else fits.

## Local results (kit checker)

- Dev examples: **8/8** (~50 ms per case)
- 16 hand-built synthetic cases (rules A/B/C, step across a gap, spike,
  two-stage/accelerating rise, small step, overshoot step, operating-level
  blocks, rapid alternation): **16/16**
- 120 randomized sweep cases: **120/120**
- 30,000-point input: **~300 ms** (cap 1.2 s), correct label and onset
