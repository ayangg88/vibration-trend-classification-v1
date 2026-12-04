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
     +/-14 day windows (two full weekly cycles, so cycles average out),
     take the low percentile of that curve as the baseline, refine it from
     the stretch just before the first candidate departure, and find the
     first persistent upward departure. Short spikes the median curve
     cannot see are caught at reading level instead.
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
    a >=5 day gap in active readings that lasts under 7 days). A confirmed
    change also needs >=6 active readings spanning >=10 days before it,
    so a departure at the very start of the series never counts. Rejected
    episodes are skipped a short way and scanning continues.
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
            pre = [x for x in at if x < t_dep]
            if len(pre) < 6 or (pre and pre[-1] - pre[0] < 10.0):
                ok = False
        if ok:
            # Oscillation guard: a genuine change does not return to
            # baseline and then rise again; a cycle wander does (the
            # curve goes up and down repeatedly). A spike returns to
            # baseline once and stays there, so it is not rejected.
            k = j
            while k < n and grid_l[k] > base + 0.5 * delta:
                k += 1
            if k < n:
                m2 = k
                while m2 < n and grid_l[m2] <= base + 0.5 * delta:
                    m2 += 1
                if m2 - k >= 3 and grid_t[m2 - 1] - grid_t[k] >= 4.0:
                    above = sum(1 for r in range(m2, min(n, m2 + 11))
                                if grid_l[r] > base + 0.75 * delta)
                    if above >= 3:
                        ok = False
        if ok:
            return t_dep
        while j < n and grid_l[j] > base + 0.5 * delta \
                and grid_t[j] <= t_dep + 7.0:
            j += 1
        if j < n and grid_t[j] <= t_dep:
            j += 1
    return None


def find_reading_run(ct, cl, at, grid_t, grid_l, base, delta):
    """Start time of a short spike the level curve cannot see: a run of
    clean readings above threshold, with a clear peak over the LOCAL level
    curve, not right after a >=5 day gap (a restart transient), with real
    pre-history, and not a recurring level (a similar elevation in the
    preceding 21 days means a cycle or an operating level, not a spike).
    Returns the first elevated reading's time, else None."""
    thresh = base + delta
    n = len(ct)
    i = 0
    while i < n:
        if cl[i] <= thresh:
            i += 1
            continue
        j = i
        run = [i]
        while j + 1 < n and cl[j + 1] > base + 0.7 * delta:
            j += 1
            run.append(j)
        # allow one dipping reading inside the run
        if j + 2 < n and cl[j + 2] > thresh:
            run.append(j + 2)
            j = j + 2
            while j + 1 < n and cl[j + 1] > base + 0.7 * delta:
                j += 1
                run.append(j)
        run_span = ct[run[-1]] - ct[run[0]] if len(run) >= 2 else 0.0
        run_med = median([cl[k] for k in run])
        peak = max(cl[k] for k in run)
        strong = (len(run) >= 3 and run_span >= 1.5) or \
            (len(run) >= 2 and run_span >= 1.0
             and peak >= base + 0.20)
        if strong:
            gap_before = ct[i] - ct[i - 1] if i > 0 else 0.0
            pre = [x for x in at if x < ct[i]]
            pre_ok = len(pre) >= 6 and pre[-1] - pre[0] >= 10.0
            local = curve_at(grid_t, grid_l, ct[i])
            peak_ok = peak >= local + max(0.12, 2.0 * delta)
            lo = bisect_left(ct, ct[i] - 21.0)
            recur = sum(1 for k in range(lo, i)
                        if cl[k] > run_med - 0.08)
            if (gap_before < 5.0 and pre_ok and peak_ok and recur < 3):
                return ct[i]
        i = j + 1
    return None


def curve_at(grid_t, grid_l, x):
    j = bisect_right(grid_t, x) - 1
    if j < 0:
        return grid_l[0]
    if j >= len(grid_l):
        return grid_l[-1]
    return grid_l[j]


def _expected(ct, cl, i, base, delta, window=21.0, tol=0.03):
    """True if the level of reading i is a recurring ELEVATED level: at
    least two earlier readings in the preceding 21 days that also sit
    above the departure bar and within 0.03 dex of it. A genuine first
    reading of a change is new. The matches must themselves be elevated:
    baseline noise near the top of its range would otherwise match a
    small step's first readings and wrongly suppress them."""
    thresh = base + delta
    lo = bisect_left(ct, ct[i] - window)
    cnt = 0
    for k in range(lo, i):
        if cl[k] > thresh and abs(cl[k] - cl[i]) <= tol:
            cnt += 1
            if cnt >= 2:
                return True
    return False


def _trend_cross(ts, ys, target, t_lo, t_hi):
    """Back-extrapolate a rising trend to where it left the baseline.

    Fits both a line and a quadratic (least squares, x centred and
    scaled) to the level curve after the departure and returns the time
    where the fit crosses `target`, restricted to [t_lo, t_hi] with a
    rising slope there. The quadratic is used only when it agrees with
    the line within 5 days: a quadratic fit to noisy data can dive
    steeply backwards and extrapolate the onset far too early."""
    n = len(ts)
    if n < 8:
        return None
    mid = 0.5 * (ts[0] + ts[-1])
    sc = max(1.0, 0.5 * (ts[-1] - ts[0]))
    xs = [(t - mid) / sc for t in ts]
    # linear fit y = a + b x
    sx = sum(xs)
    sy = sum(ys)
    sxx = sum(x * x for x in xs)
    sxy = sum(x * y for x, y in zip(xs, ys))
    den = n * sxx - sx * sx
    if abs(den) < 1e-12:
        return None
    b_lin = (n * sxy - sx * sy) / den
    a_lin = (sy - b_lin * sx) / n
    if b_lin <= 0:
        return None
    t_lin = mid + (target - a_lin) / b_lin * sc
    lin_ok = t_lo <= t_lin <= t_hi and b_lin / sc > 0.003
    # quadratic fit y = a + b x + c x^2
    s = [0.0] * 5
    tt = [0.0] * 3
    for x, y in zip(xs, ys):
        p = 1.0
        for k in range(5):
            s[k] += p
            p *= x
        tt[0] += y
        tt[1] += x * y
        tt[2] += x * x * y
    a = [[s[0], s[1], s[2], tt[0]],
         [s[1], s[2], s[3], tt[1]],
         [s[2], s[3], s[4], tt[2]]]
    t_quad = None
    ok_q = True
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(a[r][col]))
        if abs(a[piv][col]) < 1e-12:
            ok_q = False
            break
        a[col], a[piv] = a[piv], a[col]
        for r in range(col + 1, 3):
            f = a[r][col] / a[col][col]
            for cc in range(col, 4):
                a[r][cc] -= f * a[col][cc]
    if ok_q:
        c3 = a[2][3] / a[2][2]
        b3 = (a[1][3] - a[1][2] * c3) / a[1][1]
        a3 = (a[0][3] - a[0][1] * b3 - a[0][2] * c3) / a[0][0]
        a0 = a3 - target
        roots = []
        if abs(c3) < 1e-12:
            if abs(b3) > 1e-12:
                roots = [-a0 / b3]
        else:
            disc = b3 * b3 - 4.0 * c3 * a0
            if disc >= 0:
                sq = math.sqrt(disc)
                roots = [(-b3 - sq) / (2.0 * c3), (-b3 + sq) / (2.0 * c3)]
        for u in roots:
            t_c = mid + u * sc
            if t_lo <= t_c <= t_hi and (b3 + 2.0 * c3 * u) / sc > 0.003:
                if t_quad is None or t_c < t_quad:
                    t_quad = t_c
    if t_quad is not None and lin_ok and abs(t_quad - t_lin) <= 5.0:
        return t_quad
    return t_lin if lin_ok else None


def classify(t, v):
    n = len(t)
    if n == 0:
        return "insufficient_data", None
    lv = [math.log10(x) for x in v]

    # ---- 1. floor / inactive readings -------------------------------------
    # Take the LARGEST gap among qualifying gaps: gap >= 0.15 dex, the
    # lower cluster holds 2..90% of readings, and its top value is under
    # 0.25 (a real baseline sits above the floor; without the cap a big
    # step's gap would be mistaken for the floor split).
    floor_cut = None
    order = sorted(range(n), key=lambda i: lv[i])
    slv = [lv[i] for i in order]
    best_gap = 0.0
    best_j = -1
    for j in range(2, n):
        if j > 0.90 * n:
            break
        gap = slv[j] - slv[j - 1]
        if gap >= 0.15 and (10.0 ** slv[j - 1]) < 0.25 and gap > best_gap:
            best_gap = gap
            best_j = j
    if best_j > 0:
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

    # ---- 4. level curve: median in sliding windows -----------------------
    # +/-14 day windows average out weekly cycles (two full periods); a
    # shorter window aliases the cycle into a slow wander of the curve.
    span = ct[-1] - ct[0]
    step = max(2.0, span / 400.0)
    grid_t = []
    grid_l = []
    g = ct[0]
    while g <= ct[-1] + 1e-9:
        lo = hi = None
        for half in (14.0, 28.0, 42.0):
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

    # Departure threshold: above the short-lag noise, and above the curve's
    # own wobble (a weekly cycle sampled unevenly wobbles the curve even
    # though the level is unchanged). The wobble is the MAD of the curve
    # against its own rolling median, so a genuine step or rise, which the
    # rolling median tracks, does not inflate it.
    wobble = 0.0
    if len(grid_l) >= 7:
        resid = []
        for i in range(len(grid_l)):
            lo = max(0, i - 5)
            hi = min(len(grid_l), i + 6)
            resid.append(grid_l[i] - median(grid_l[lo:hi]))
        wobble = mad_sigma(resid)
    delta = max(0.055, 1.6 * sigma, 1.5 * wobble)

    # baseline: low percentile of the curve, then refined once from the
    # 7 days just before the first candidate departure, so it tracks the
    # local pre-onset level (the baseline itself can wander slowly). One
    # refinement only: iterating further chases a slow rise uphill. The
    # 5th percentile, not the 15th: when a change sits early in the
    # series most of the curve is post-change, and a higher percentile
    # lands in the transition and poisons the baseline.
    base = percentile(grid_l, 0.05)
    departure = find_departure(grid_t, grid_l, ct, cl, at, base, delta)
    if departure is not None:
        # Stage 1 (curve): refine from the week before the departure,
        # keeping only still-baseline curve values (within half the bar
        # of the initial base), so mildly elevated post-change curve
        # values do not poison the refinement.
        for lo_w, hi_w in ((departure - 14.0, departure - 7.0),
                           (departure - 7.0, departure)):
            pre = [glv for gt, glv in zip(grid_t, grid_l)
                   if max(ct[0], lo_w) <= gt <= hi_w
                   and glv <= base + 0.5 * delta]
            if len(pre) >= 2:
                new_base = median(pre)
                new_dep = find_departure(grid_t, grid_l, ct, cl, at,
                                         new_base, delta)
                if new_dep is not None:
                    base, departure = new_base, new_dep
                break
        # Stage 2 (readings): re-anchor at the refined departure. The
        # median of clean readings in the 7 days just before it tracks
        # the local pre-onset level when the baseline wanders slowly; a
        # longer window lags the drift, and the curve's windows lag it
        # more. Apply it only when that week is level (first half vs
        # second half within half a bar): if the readings are already
        # rising there, the window is inside the change, not before it.
        # Accept only an upward move within 1.5 bars of the stage-1
        # base: the stage-1 base is already a conservative low estimate,
        # so a lower refined base only invites false departures, and a
        # window that is mostly post-change cannot poison it by more
        # than 1.5 bars.
        lo = bisect_left(ct, departure - 7.0)
        hi = bisect_right(ct, departure)
        if hi - lo >= 4:
            win = cl[lo:hi]
            new_base = median(win)
            half = len(win) // 2
            flat = half >= 2 and abs(median(win[:half])
                                     - median(win[half:])) <= 0.5 * delta
            if flat and base <= new_base <= base + 1.5 * delta:
                new_dep = find_departure(grid_t, grid_l, ct, cl, at,
                                         new_base, delta)
                if new_dep is not None:
                    base, departure = new_base, new_dep
    thresh = base + delta

    # A short spike (a few days of elevated readings) never moves the
    # median level curve, so when the curve finds no departure, look for
    # it at reading level.
    if departure is None:
        departure = find_reading_run(ct, cl, at, grid_t, grid_l, base, delta)

    if departure is None:
        label_c, _ = rule_c_tail(at, al, ct, cl, glitch, base, delta, sigma)
        if label_c is not None:
            return label_c, None
        return "no_change", None

    # ---- 6. onset bracket from clean active readings ----------------------
    # first elevated reading confirmed by the MEDIAN of the next 3 clean
    # readings also sitting above 0.7 of the threshold (a lone noisy
    # reading is not the onset, and neither is the first reading of a
    # slow rise that is only marginally above the bar). A reading whose
    # level was already seen in the preceding 21 days is a recurring
    # operating level or a cycle peak, not a departure. The search
    # reaches back across any sampling gap that straddles the departure:
    # the curve can lag the true onset by a gap. Only the full bar is
    # used: a lower retry bar lets a noise cluster just under the bar
    # pass as the onset before a real step.
    search_back = 7.0
    for i in range(1, len(ct)):
        if ct[i] >= departure - 35.0 and ct[i] <= departure:
            gap = ct[i] - ct[i - 1]
            if gap > search_back / 2.0:
                search_back = max(search_back, 2.0 * gap)
    first_elev = None
    start_i = bisect_left(ct, departure - search_back)
    for i in range(start_i, len(ct)):
        if cl[i] > thresh and not _expected(ct, cl, i, base, delta):
            # A confirmed change needs >=6 active readings spanning
            # >=10 days BEFORE the onset, so a candidate that early
            # cannot be the onset (e.g. a recurring level in the
            # first days of a two-level series).
            pre_c = [x for x in at if x < ct[i]]
            if len(pre_c) < 6 or (pre_c and pre_c[-1] - pre_c[0] < 10.0):
                continue
            nxt = [cl[k] for k in range(i + 1, min(len(ct), i + 4))]
            # The confirmation sits at 0.85 of the bar, not 0.7: a noise
            # cluster just under the bar (median ~0.75 of it) must not
            # pass as the onset, while a genuine change's following
            # readings sit at or above the bar.
            if not nxt or median(nxt) > base + 0.85 * delta:
                first_elev = i
                break
    if first_elev is None:
        return "no_change", None
    prev_idx = first_elev - 1
    # The last reading that is still baseline: allow up to 1.5 bars, so
    # an underestimated baseline does not push the bracket's left edge
    # back to the start of the series (baseline noise sits near the bar).
    while prev_idx >= 0 and cl[prev_idx] > base + 1.5 * delta:
        prev_idx -= 1
    if prev_idx >= 0:
        onset = 0.5 * (ct[prev_idx] + ct[first_elev])
    else:
        onset = ct[first_elev]
    # A gradual rise lags the reading bracket: the level only clears the
    # bar days after the trend started. The level curve crosses 0.8 of the
    # bar earlier, so when that crossing sits just before the bracket
    # onset, take it instead. (For an abrupt step the curve crossing is
    # within a day or two of the bracket, so the min is harmless.) The
    # crossing must hold: the curve stays above half the bar afterwards,
    # so a wobble across the bar does not count.
    cross = None
    for j in range(1, len(grid_t)):
        if grid_t[j] < departure - 21.0 or grid_t[j] > departure + 7.0:
            continue
        if grid_l[j - 1] <= base + 0.8 * delta < grid_l[j]:
            after = [glv for gt, glv in zip(grid_t, grid_l)
                     if grid_t[j] <= gt <= grid_t[j] + 7.0]
            if after and median(after) > base + 0.5 * delta:
                f = (base + 0.8 * delta - grid_l[j - 1]) / \
                    (grid_l[j] - grid_l[j - 1])
                cross = grid_t[j - 1] + f * (grid_t[j] - grid_t[j - 1])
                break
    if cross is not None and onset - 7.0 <= cross <= onset:
        # Only trust the crossing for a gradual rise. For an abrupt step
        # or spike the wide window's median flips days early (dense
        # post-change readings), so the crossing is a window artefact:
        # the readings around it have not moved yet. Require both a
        # gentle curve slope between crossing and bracket AND readings
        # near the crossing already above 0.8 of the bar.
        slope = (curve_at(grid_t, grid_l, onset)
                 - curve_at(grid_t, grid_l, cross)) / max(1.0, onset - cross)
        lo = bisect_left(ct, cross - 3.0)
        hi = bisect_right(ct, cross + 3.0)
        near_ok = hi - lo >= 2 and median(cl[lo:hi]) > base + 0.8 * delta
        if slope <= 0.04 and near_ok:
            onset = cross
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
    # The curve misses a short spike, so take the reading peak too: the
    # 90th percentile of clean readings around the departure (robust to
    # a lone surviving glitch). The window is wide on both sides: the
    # curve departure lags a spike by days, and a window anchored only
    # just before it can miss the spike's core readings entirely. A
    # short spike's core also shows up as the second-highest reading in
    # the first 10 days after the onset (second-highest, so a lone
    # surviving glitch cannot inflate it).
    lo = bisect_left(ct, departure - 14.0)
    hi = bisect_right(ct, departure + 14.0)
    if hi - lo >= 5:
        read_peak = percentile(cl[lo:hi], 0.90)
    elif hi > lo:
        read_peak = max(cl[lo:hi])
    else:
        read_peak = None
    olo = bisect_left(ct, onset - 1.0)
    ohi = bisect_right(ct, onset + 10.0)
    core = sorted((cl[k] for k in range(olo, ohi)), reverse=True)
    if len(core) >= 2 and (read_peak is None or core[1] > read_peak):
        read_peak = core[1]
    if read_peak is not None and read_peak > peak:
        peak = read_peak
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

    # Rise vs step by slope (dex per day) over the post-departure span:
    # an absolute gap test fails for a short post span, where even a fast
    # rise gains little between the 75% mark and the end.
    s1 = (end_level - lvl_75) / max(1.0, 0.25 * rem) if rem > 0 else 0.0
    s2 = (end_level - mid_level) / max(1.0, 0.4 * rem) if rem > 0 else 0.0
    still_rising = (s1 > 0.0035 and end_level - lvl_75 > 0.02) or \
        (s2 > 0.0035 and end_level - mid_level > 0.03)
    if still_rising:
        label = "sustained_rise"
        # Back-extrapolate the rise: fit the level curve after the
        # departure and find where its trend left the baseline. The
        # bracket onset lags a gradual rise by days (and an accelerating
        # rise by more), so the fit crossing is the better onset when it
        # sits just before the bracket onset.
        # Fit the READINGS, not the level curve: the curve's +/-14 day
        # windows lag the true level by days, so a fit to it extrapolates
        # late; the readings carry the true level directly. Fall back to
        # the curve when there are too few readings to fit.
        fit_t = [x for x in ct if departure <= x <= departure + 0.75 * rem]
        fit_y = [cl[k] for k, x in enumerate(ct)
                 if departure <= x <= departure + 0.75 * rem]
        if len(fit_t) < 8:
            fit_pts = [(gt, glv) for gt, glv in zip(grid_t, grid_l)
                       if departure <= gt <= departure + 0.75 * rem]
            if len(fit_pts) < 8:
                fit_pts = [(gt, glv) for gt, glv in zip(grid_t, grid_l)
                           if gt >= departure]
            fit_t = [gt for gt, _ in fit_pts]
            fit_y = [glv for _, glv in fit_pts]
        # Capped at 10 days: the fit cannot tell baseline wander from
        # the start of a rise, so a long extrapolation is as likely to
        # overshoot early as to help; but a gradual or accelerating
        # rise's bracket lags by more than a few days, so the cap must
        # leave room for it. The blend inside _trend_cross (quadratic
        # only when it agrees with the line) bounds the worst dives.
        t_cross = _trend_cross(fit_t, fit_y, base + 0.02,
                               max(ct[0], onset - 10.0, departure - 12.0),
                               onset)
        if t_cross is not None:
            onset = t_cross
    else:
        label = "step_stable"
        # return to an earlier high regime is not a new change
        if earlier_high_matches(grid_t, grid_l, departure, end_level):
            return "no_change", None
    return label, round(onset, 4)


def earlier_high_matches(grid_t, grid_l, departure, level):
    """True if some sustained stretch well before `departure` sat at
    `level`. Stretches in the 14 days just before the departure are not
    counted: the curve there already looks ahead to the change."""
    run_start = None
    run_last = None
    for gt, glv in zip(grid_t, grid_l):
        if gt >= departure - 14.0:
            break
        if abs(glv - level) <= 0.04:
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
    One bar is used for both "normal" and "elevated" so no reading falls
    in a grey zone between the two. Returns ("insufficient_data", None)
    or (None, None)."""
    if len(ct) < 2:
        return None, None
    clear = base + max(0.08, 2.5 * sigma)
    # terminal run of readings above the clear bar
    last_norm = -1
    for i in range(len(ct) - 1, -1, -1):
        if cl[i] <= clear:
            last_norm = i
            break
    if last_norm < 0 or last_norm >= len(ct) - 1:
        return None, None
    tail = list(range(last_norm + 1, len(ct)))
    if not (2 <= len(tail) <= 5):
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
    if first_elev_t - at[pre_idx] >= 5.0:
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
