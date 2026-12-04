# Vibration Trend Classification and Onset Estimation

[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/ayangg88/vibration-trend-classification-v1/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Entry for the make.fun bounty
[Vibration Trend Classification and Onset Estimation](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
($20, winner take all): read an irregularly sampled vibration series,
identify its underlying trend, and estimate the start of any lasting or
temporary change.

## How it works

`main.py` (Python 3.13, standard library only) reads a JSON line
(`timestamps`, `values`) from `MAKEFUN_INPUT_DIR` and writes one JSON line
(`label`, `onset_time`) to `MAKEFUN_OUTPUT_DIR`. All analysis runs in
log10 amplitude space, where multiplicative changes are shifts:

1. **Floor split.** Low readings logged during inactive periods form the
   lowest value cluster, separated from active readings by the largest gap
   in the lower part of the sorted log values.
2. **Glitch flagging.** Isolated readings both time neighbours disagree
   with are kept out of level fitting but still count for the
   data-sufficiency rules.
3. **Insufficiency rules.** Fewer than 15 active readings, or an active
   span under 14 days, means `insufficient_data`.
4. **Level curve.** Median log amplitude in sliding +/-14 day windows
   (two full weekly cycles, so cycles average out); the baseline is the
   low percentile of that curve, refined in two stages from the stretch
   just before the first candidate departure (curve values, then the
   median of the readings in the 7 days before it), so it tracks the
   local pre-onset level while the baseline itself wanders.
5. **Departure and shape.** The first persistent upward departure gives
   the onset (bracketed by the last normal and first confirmed elevated
   reading, with a level-curve crossing and a trend back-extrapolation
   for gradual rises). Recovery toward baseline is `spike_recovery`, a
   level that keeps rising to the end is `sustained_rise`, a level that
   flattens into a new plateau is `step_stable`. A tail-only departure
   with 2-5 elevated readings inside 7 days is `insufficient_data`
   (rule C); restart transients, recurring operating levels, cycle
   wander, and returns to an earlier high regime are ignored.

Local grade on the 8 public examples: 8/8 pass (checked with the kit's
own checker; onsets within 2 days of the references).

## Referral

Made with Muse for the make.fun bounty program. Referral code: `ye9vf8mj`.
