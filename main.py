"""Vibration trend classification and onset estimation.

Reads an irregularly sampled vibration series (timestamps in elapsed days,
positive amplitudes) and writes one JSON line: {"label": ..., "onset_time": ...}.

Method, all in log10 amplitude space where multiplicative changes are shifts:
  1. Split off low "floor" readings logged during inactive periods. They form
     the lowest value cluster, separated from the active readings by the
     largest gap in the lower part of the sorted log values.
  2. Flag isolated glitches (both time neighbours disagree) and keep them out
     of level fitting, but count them for the data-sufficiency rules.
  3. Apply the insufficiency rules on the active readings: fewer than 15
     active readings, or an active span under 14 days.
  4. Estimate the level over time as the median log amplitude in sliding
     +/-10 day windows (robust to cycles, operating levels and noise),
     take the low percentile of that curve as the baseline, refine it from
     the stretch just before the first candidate departure, and find the
     first persistent upward departure.
  5. Classify the post-departure shape: recovery toward baseline is a spike,
     a level that keeps rising to the end is a sustained rise, a level that
     flattens into a new plateau is a step. A late tail-only departure with
     2-5 elevated readings inside 7 days is insufficient data (rule C).
"""

import json
import math
import os
from bisect import bisect_left, bisect_right

LABELS_CHANGE = ("sustained_rise", "step_stable", "spike_recovery")


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def percentile(xs, q):
    s = sorted(xs)
    if not s:
        return 0.0
    if len(s) == 1:
        return s[0]
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def mad_sigma(xs):
    if len(xs) < 2:
        return 0.0
    med = median(xs)
    dev = [abs(x - med) for x in xs]
    return 1.4826 * median(dev)


def find_departure(grid_t, grid_l, ct, cl, at, base, delta):
    """First grid time where the level curve persistently leaves baseline.

    A candidate must hold up in the curve over the next 7 days (a brief
    transient does not), be backed by >=3 elevated clean readings in the
    next 14 days, and not be a restart transient (an elevation right after
    a >=5 day gap in active readings that lasts under 7 days). Rejected
    episodes are skipped and scanning continues.
    """
    thresh = base + delta
    j = 0
    n = len(grid_t)
    while j < n:
        if grid_l[j] <= thresh:
            j += 1
            continue
        t_dep = grid_t[j]
        seg = [glv for gt, glv in zip(grid_t, grid_l)
               if t_dep <= gt <= t_dep + 7.0]
        ok = bool(seg) and median(seg) > base + 0.5 * delta
        elev = []
        lo = bisect_left(ct, t_dep - 1.0)
        hi = bisect_right(ct, t_dep + 14.0)
        for i in range(lo, hi):
            if cl[i] > base + 0.7 * delta:
                elev.append(i)
        if len(elev) < 3:
            ok = False
        if ok and elev:
            e0 = elev[0]
            gap_before = ct[e0] - ct[e0 - 1] if e0 > 0 else 0.0
            elev_span = ct[elev[-1]] - ct[e0] if len(elev) >= 2 else 0.0
            if gap_before >= 5.0 and elev_span < 7.0:
                ok = False
        if ok:
            return t_dep
        while j < n and grid_l[j] > base + 0.5 * delta:
            j += 1
        if j < n and grid_t[j] <= t_dep:
            j += 1
    return None


def curve_at(grid_t, grid_l, x):
    j = bisect_right(grid_t, x) - 1
    if j < 0:
        return grid_l[0]
    if j >= len(grid_l):
        return grid_l[-1]
    return grid_l[j]


def classify(t, v):
    n = len(t)
    if n == 0:
        return "insufficient_data", None
    lv = [math.log10(x) for x in v]

    # ---- 1. floor / inactive readings -------------------------------------
    floor_cut = None
    order = sorted(range(n), key=lambda i: lv[i])
    slv = [lv[i] for i in order]
    best_gap = 0.0
    best_j = -1
    for j in range(2, n):
        if j > 0.75 * n:
            break
        gap = slv[j] - slv[j - 1]
        if gap > best_gap:
            best_gap = gap
            best_j = j
    if best_j > 0 and best_gap >= 0.15 and (10.0 ** slv[best_j - 1]) < 0.25:
        floor_cut = slv[best_j - 1]

    active = []
    for i in range(n):
        if floor_cut is None or lv[i] > floor_cut:
            active.append(i)
    at = [t[i] for i in active]
    al = [lv[i] for i in active]
    na = len(active)

    # ---- 2. insufficiency rules A and B (glitches count as active) --------
    if na < 15:
        return "insufficient_data", None
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None

    # ---- 3. glitch flags (both time neighbours must disagree) -------------
    glitch = [False] * na
    for i in range(na):
        before = al[max(0, i - 3):i]
        after = al[i + 1:i + 4]
        if before and after:
            if (abs(al[i] - median(before)) > 0.35
                    and abs(al[i] - median(after)) > 0.35):
                glitch[i] = True

    ct = [at[i] for i in range(na) if not glitch[i]]
    cl = [al[i] for i in range(na) if not glitch[i]]
    if len(ct) < 15:
        ct, cl = at, al

    # short-lag noise scale
    diffs = []
    for i in range(len(ct) - 1):
        dt = ct[i + 1] - ct[i]
        if 0.0 < dt <= 3.0:
            diffs.append(cl[i + 1] - cl[i])
    sigma = mad_sigma(diffs) / math.sqrt(2.0) if diffs else 0.05
    if sigma <= 0.0:
        sigma = 0.05
    delta = max(0.055, 1.6 * sigma)

    # ---- 4. level curve: median in sliding windows -----------------------
    span = ct[-1] - ct[0]
    step = max(2.0, span / 400.0)
    grid_t = []
    grid_l = []
    g = ct[0]
    while g <= ct[-1] + 1e-9:
        lo = hi = None
        for half in (10.0, 21.0, 35.0):
            lo = bisect_left(ct, g - half)
            hi = bisect_right(ct, g + half)
            if hi - lo >= 5:
                break
        if hi - lo >= 5:
            vals = cl[lo:hi]
            if len(vals) > 250:
                stride = (len(vals) + 249) // 250
                vals = vals[::stride]
            grid_t.append(g)
            grid_l.append(median(vals))
        g += step
    if len(grid_t) < 3:
        return "no_change", None

    # baseline: low percentile of the curve, then refined once from the
    # 7 days just before the first candidate departure, so it tracks the
    # local pre-onset level (the baseline itself can wander slowly). One
    # refinement only: iterating further chases a slow rise uphill.
    base = percentile(grid_l, 0.15)
    departure = find_departure(grid_t, grid_l, ct, cl, at, base, delta)
    if departure is not None:
        pre = [glv for gt, glv in zip(grid_t, grid_l)
               if max(ct[0], departure - 7.0) <= gt <= departure]
        if len(pre) >= 3:
            new_base = median(pre)
            new_dep = find_departure(grid_t, grid_l, ct, cl, at,
                                     new_base, delta)
            if new_dep is not None:
                base, departure = new_base, new_dep
    thresh = base + delta

    if departure is None:
        label_c, _ = rule_c_tail(at, al, ct, cl, glitch, base, delta, sigma)
        if label_c is not None:
            return label_c, None
        return "no_change", None

    # ---- 6. onset bracket from clean active readings ----------------------
    # first elevated reading confirmed by >=2 of the next 3 clean readings
    # also sitting above half the threshold (a lone noisy reading is not
    # the onset).
    first_elev = None
    start_i = bisect_left(ct, departure - 7.0)
    for i in range(start_i, len(ct)):
        if cl[i] > thresh:
            nxt = [cl[k] for k in range(i + 1, min(len(ct), i + 4))]
            if sum(1 for x in nxt if x > base + 0.5 * delta) >= 2 or \
                    len(nxt) == 0:
                first_elev = i
                break
    if first_elev is None:
        first_elev = min(range(len(ct)), key=lambda i: abs(ct[i] - departure))
    prev_idx = first_elev - 1
    while prev_idx >= 0 and cl[prev_idx] > base + 0.5 * delta:
        prev_idx -= 1
    if prev_idx >= 0:
        onset = 0.5 * (ct[prev_idx] + ct[first_elev])
    else:
        onset = ct[first_elev]
    onset = min(max(onset, t[0]), t[-1])

    # confirmation guard: is this a real confirmed change?
    pre = [i for i in range(na) if at[i] < onset]
    post = [i for i in range(na) if at[i] >= onset]
    post_elev = [i for i in post if al[i] > base + 0.7 * delta]
    if post and (at[post[-1]] - at[post[0]] < 7.0) and 2 <= len(post_elev) <= 5:
        lab, _ = rule_c_tail(at, al, ct, cl, glitch, base, delta, sigma)
        if lab is not None:
            return lab, None

    # ---- 7. post-departure shape ------------------------------------------
    post_curve = [(gt, glv) for gt, glv in zip(grid_t, grid_l)
                  if gt >= departure]
    peak = max(glv for _, glv in post_curve)
    tail_n = max(3, len(post_curve) // 5)
    end_level = median([glv for _, glv in post_curve[-tail_n:]])
    rem = grid_t[-1] - departure
    lvl_75 = curve_at(grid_t, grid_l, departure + 0.75 * rem)
    mid_level = median([glv for gt, glv in post_curve
                        if departure + 0.3 * rem <= gt <= departure + 0.7 * rem]) \
        if rem > 0 else end_level

    recovered = (peak - base >= max(0.12, 2.0 * delta)
                 and (end_level - base) < 0.45 * (peak - base))
    if recovered:
        return "spike_recovery", round(onset, 4)

    still_rising = (end_level - lvl_75) > max(0.05, 0.8 * delta) or \
        (end_level - mid_level) > max(0.07, delta)
    if still_rising:
        label = "sustained_rise"
    else:
        label = "step_stable"
        # return to an earlier high regime is not a new change
        if earlier_high_matches(grid_t, grid_l, departure, end_level):
            return "no_change", None
    return label, round(onset, 4)


def earlier_high_matches(grid_t, grid_l, departure, level):
    """True if some sustained stretch before `departure` sat at `level`."""
    run_start = None
    run_last = None
    for gt, glv in zip(grid_t, grid_l):
        if gt >= departure:
            break
        if abs(glv - level) <= 0.06:
            if run_start is None:
                run_start = gt
            run_last = gt
        else:
            if run_start is not None and run_last - run_start >= 10.0:
                return True
            run_start = None
    if run_start is not None and run_last - run_start >= 10.0:
        return True
    return False


def rule_c_tail(at, al, ct, cl, glitch, base, delta, sigma):
    """Rule C: clear upward departure only at the very end, 2-5 elevated
    active readings (glitches excluded), last-active minus the midpoint of
    (last pre-departure active, first elevated tail) under 7 days.
    Returns ("insufficient_data", None) or (None, None)."""
    if len(ct) < 2:
        return None, None
    clear = base + max(0.08, 2.5 * sigma)
    # last clean reading at/below baseline
    last_norm = -1
    for i in range(len(ct) - 1, -1, -1):
        if cl[i] <= base + 0.5 * delta:
            last_norm = i
            break
    if last_norm < 0 or last_norm >= len(ct) - 1:
        return None, None
    tail = [i for i in range(last_norm + 1, len(ct))
            if cl[i] > clear]
    if not (2 <= len(tail) <= 5):
        return None, None
    # every reading after last_norm must be elevated (tail-only departure)
    if len(tail) != len(ct) - 1 - last_norm:
        return None, None
    first_elev_t = ct[tail[0]]
    # full active timestamps (glitches included) for the time calculation
    pre_idx = bisect_left(at, first_elev_t) - 1
    if pre_idx < 0:
        return None, None
    last_pre_t = at[pre_idx]
    mid = 0.5 * (last_pre_t + first_elev_t)
    if at[-1] - mid >= 7.0:
        return None, None
    # restart transient guard: tail run right after a >=5 day active gap
    if pre_idx >= 0 and first_elev_t - at[pre_idx] >= 5.0:
        return None, None
    # return-to-earlier-high-regime guard: an earlier stretch of >=4 clean
    # readings inside 10 days sat at the tail level.
    tail_level = median([cl[i] for i in tail])
    for i in range(len(ct)):
        if ct[i] >= first_elev_t:
            break
        lo = bisect_left(ct, ct[i])
        hi = bisect_right(ct, ct[i] + 10.0)
        seg = [cl[k] for k in range(lo, hi)
               if abs(cl[k] - tail_level) <= 0.06]
        if len(seg) >= 4 and ct[hi - 1] - ct[lo] >= 5.0:
            return None, None
    return "insufficient_data", None


def process_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    t = [float(x) for x in data["timestamps"]]
    v = [float(x) for x in data["values"]]
    label, onset = classify(t, v)
    out = {"label": label, "onset_time": onset}
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(out) + "\n")


def main():
    import sys
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if len(sys.argv) > 1 and os.path.isfile(sys.argv[1]):
        stem = os.path.splitext(os.path.basename(sys.argv[1]))[0]
        os.makedirs(out_dir, exist_ok=True)
        process_file(sys.argv[1], os.path.join(out_dir, stem + ".out"))
        return
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    for fn in names:
        stem = fn[:-3]
        process_file(os.path.join(in_dir, fn),
                     os.path.join(out_dir, stem + ".out"))


if __name__ == "__main__":
    main()
