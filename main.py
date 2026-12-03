#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line per case from MAKEFUN_INPUT_DIR/<id>.in with keys
"timestamps" and "values", and writes one JSON line per case to
MAKEFUN_OUTPUT_DIR/<id>.out with keys "label" and "onset_time".

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data.  All level analysis is done on log10(values):
vibration amplitudes are multiplicative, so log space makes noise,
drift and level changes comparable across scales.  Onset fitting for
a rise is done in linear space, where a generator's linear rise is a
straight line.

Method outline
--------------
1.  Inactive "floor" readings are separated from active readings by a
    two-class (Otsu) split of the log-values, accepted only when the
    lower cluster's median sits far below the dominant level, so a
    genuine low baseline or operating level is not mistaken for floor.
2.  Isolated glitches are removed with a neighbour-agreement test.
3.  Rules A/B of the brief (fewer than 15 active readings, or active
    span under 14 days) give insufficient_data.
4.  Two robust noise scales: point-to-point sigma from consecutive
    differences, and a level sigma from consecutive block medians,
    which also captures slow operating-level wander.
5.  A spike is an elevated multi-reading run that recovers to the
    earlier baseline.  A step / rise is found by binary segmentation
    (L2 on block medians, prefix sums); the post-onset shape is then
    classified as a rise when the post level keeps climbing (second
    vs fourth quarter, a robust slope, or a long 10%-to-80%
    transition from the pre level to the plateau — a step jumps
    between adjacent readings, a rise climbs over tens of days).
    A gradual rise gets its onset primarily from a
    back-extrapolation of the early rise to the pre-rise baseline
    (linear space), with a flat-then-linear change-point fit (local
    to a tight window around the jump, so a plateau after a fast
    rise cannot drag it late) and the first sustained exceedance of
    the pre-rise baseline (4 of the next 6 rolling medians above it)
    as fallbacks.  A tail-only departure of 2-5 readings inside
    7 days is rule C.
6.  A tight low block at the very start that was split off as floor is
    reconsidered as a low baseline (a step) when nothing else fits.
"""

import json
import math
import os
import sys

# Tunable constants (log10 dex units unless noted).
FLOOR_RATIO = 3.5       # floor cluster median must be this far below ref level
LEVEL_K = 3.0           # level-change threshold, in level sigmas
LEVEL_FLOOR = 0.055     # absolute floor for a level change (dex)
RISE_K = 2.5            # post-onset thirds difference, in level sigmas
RISE_FLOOR = 0.05
SLOPE_K = 3.0           # robust slope * span threshold, in level sigmas
SLOPE_FLOOR = 0.07
POINT_K = 3.5           # point-level elevation threshold, in point sigmas
GLITCH_DEV = 0.5        # deviation from neighbour median that marks a glitch
GLITCH_ONE_SIDED = 0.7
BLOCK = 4               # points per block for segmentation
MIN_SEG_BLOCKS = 2
MAX_SEG_DEPTH = 3
TAIL_MAX_DAYS = 7.0     # rule C time window
TAIL_MIN_READINGS = 2
TAIL_MAX_READINGS = 5
FIT_MARGIN = 1.08       # earliest fit within this factor of the best cost
SPIKE_RECOVERY = 0.4    # post level must sit this close to pre (fraction of peak)
SPIKE_MIN_AMP = 0.15    # a spike's peak must clear the pre level by this (dex)


def med(a):
    """Median of a non-empty sequence."""
    s = sorted(a)
    n = len(s)
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def mad_sigma(vals):
    """Robust sigma from the median absolute deviation."""
    if not vals:
        return 0.0
    c = med(vals)
    return 1.4826 * med([abs(x - c) for x in vals])


def split_floor(t, y):
    """Return a boolean mask (True = active) separating floor readings.

    The floor is a cluster of very low readings well separated from
    the active levels.  We score every two-class split of the sorted
    log-values by between-class variance (Otsu) and take the best one
    that passes the guards, in Otsu order (so a step's lower plateau
    can be rejected in favour of a genuine floor split ranked below
    it).  Guards: the lower cluster's median must be at least
    FLOOR_RATIO below the upper cluster's median, and the split must
    sit on a real gap in the values, so a continuous rise (whose
    sorted values have no gap) is not split, and neither is a low
    baseline.  The upper cluster must hold at least 3 readings, so a
    couple of high glitches cannot become the "active" set, and a
    small upper cluster must be a short burst (a genuine small active
    set, rules A/B), not scattered glitches.  Finally the split must
    look like a floor, not a step: either the two clusters overlap
    in time (interleaved floor readings, or a floor block bounded by
    active readings on both sides), judged on quartiles so a couple
    of glitched readings cannot fake an overlap, or the split is a
    leading/trailing low block whose level sits at least sixfold
    below the upper cluster (a deep idle floor; a step's lower
    plateau is at most a few-fold below its upper plateau).  A
    leading or trailing low block that fails both is a step's
    plateau, not a floor.
    Intermediate values (a drifting floor, a transient) may bridge
    the gap, so the gap need only clear 0.15 dex.  No guard uses the
    overall median: when the machine is mostly idle the floor
    readings are the majority.
    """
    n = len(y)
    s = sorted(y)
    total = sum(s)
    log_ratio = math.log10(FLOOR_RATIO)
    cands = []
    sum0 = 0.0
    for i in range(1, n):
        sum0 += s[i - 1]
        w0 = i
        w1 = n - i
        if w1 < 3:
            continue
        mu0 = sum0 / w0
        mu1 = (total - sum0) / w1
        # guards, using sorted-array order statistics (O(1) each)
        med_lo = s[(i - 1) // 2]
        med_hi = s[i + (w1 - 1) // 2]
        if med_lo > med_hi - log_ratio:
            continue
        if s[i] - s[i - 1] < 0.15:
            continue
        score = w0 * w1 * (mu0 - mu1) * (mu0 - mu1)
        cands.append((score, i))
    cands.sort(reverse=True)
    for _score, i in cands[:5]:
        cut = s[i - 1]
        lo_t = [t[k] for k in range(n) if y[k] <= cut]
        hi_t = [t[k] for k in range(n) if y[k] > cut]
        if len(hi_t) < 8 and max(hi_t) - min(hi_t) > 14.0:
            continue  # scattered high readings, not a small active set
        # time overlap on quartiles, so a couple of glitched readings
        # (which land in the wrong cluster) cannot fake one
        lo_t_s = sorted(lo_t)
        hi_t_s = sorted(hi_t)
        q_lo = (lo_t_s[len(lo_t_s) // 4], lo_t_s[(3 * len(lo_t_s)) // 4])
        q_hi = (hi_t_s[len(hi_t_s) // 4], hi_t_s[(3 * len(hi_t_s)) // 4])
        if q_lo[0] < q_hi[1] and q_hi[0] < q_lo[1]:
            return [v > cut for v in y]
        # a leading/trailing low block is a floor only when it is
        # deep: at least sixfold below the upper cluster's median
        med_lo = med([y[k] for k in range(n) if y[k] <= cut])
        med_hi = med([y[k] for k in range(n) if y[k] > cut])
        if med_hi - med_lo >= math.log10(6.0):
            return [v > cut for v in y]
    return [True] * n


def remove_glitches(t, y):
    """Drop isolated readings that disagree with both neighbours.

    A point is a glitch when the medians of the (up to) two readings
    on each side agree with each other but the point deviates far
    from them.  At a genuine step the two sides disagree, so the
    point is kept.  Returns (times, values, kept_indices).
    """
    n = len(y)
    keep = []
    for i in range(n):
        prev = y[max(0, i - 2):i]
        nxt = y[i + 1:i + 3]
        glitch = False
        if len(prev) >= 2 and len(nxt) >= 2:
            mb = med(prev)
            ma = med(nxt)
            if abs(mb - ma) <= 0.20 and abs(y[i] - 0.5 * (mb + ma)) > GLITCH_DEV:
                glitch = True
        elif len(prev) >= 2 or len(nxt) >= 2:
            m = med(prev) if len(prev) >= 2 else med(nxt)
            if abs(y[i] - m) > GLITCH_ONE_SIDED:
                glitch = True
        if not glitch:
            keep.append(i)
    return [t[i] for i in keep], [y[i] for i in keep], keep


def robust_sigma(t, y):
    """Point noise scale from consecutive differences (trend-robust)."""
    diffs = []
    for i in range(len(y) - 1):
        dt = t[i + 1] - t[i]
        if 0.0 < dt <= 5.0:
            diffs.append(y[i + 1] - y[i])
    if len(diffs) < 10:
        diffs = [y[i + 1] - y[i] for i in range(len(y) - 1)]
    if not diffs:
        return 0.0
    return min(mad_sigma(diffs) / math.sqrt(2.0), 0.20)


def make_blocks(t, vals):
    """Group consecutive points into blocks of BLOCK; median time/value."""
    blocks = []
    n = len(vals)
    for s in range(0, n, BLOCK):
        e = min(n, s + BLOCK)
        blocks.append({
            "t": med(t[s:e]),
            "y": med(vals[s:e]),
            "n": e - s,
            "t_first": t[s],
            "t_last": t[e - 1],
            "i_first": s,
            "i_last": e - 1,
        })
    return blocks


def level_sigma(blocks):
    """Level scale from consecutive block-median differences.

    Block medians average out point noise, so what remains is slow
    wander (operating levels, cycles); the scale of that wander is
    what a level change must beat.
    """
    if len(blocks) < 3:
        return 0.0
    diffs = [blocks[i + 1]["y"] - blocks[i]["y"]
             for i in range(len(blocks) - 1)]
    return min(mad_sigma(diffs) / math.sqrt(2.0), 0.20)


class Prefix:
    """Prefix sums for O(1) segment SSE (flat and linear fits)."""

    def __init__(self, xs, ys):
        self.px = [0.0]
        self.py = [0.0]
        self.pxx = [0.0]
        self.pxy = [0.0]
        self.pyy = [0.0]
        for x, yv in zip(xs, ys):
            self.px.append(self.px[-1] + x)
            self.py.append(self.py[-1] + yv)
            self.pxx.append(self.pxx[-1] + x * x)
            self.pxy.append(self.pxy[-1] + x * yv)
            self.pyy.append(self.pyy[-1] + yv * yv)

    def _sums(self, a, b):
        n = b - a
        sx = self.px[b] - self.px[a]
        sy = self.py[b] - self.py[a]
        sxx = self.pxx[b] - self.pxx[a]
        sxy = self.pxy[b] - self.pxy[a]
        syy = self.pyy[b] - self.pyy[a]
        return n, sx, sy, sxx, sxy, syy

    def sse_flat(self, a, b):
        n, _sx, sy, _sxx, _sxy, syy = self._sums(a, b)
        if n <= 0:
            return 0.0
        return max(0.0, syy - sy * sy / n)

    def sse_lin(self, a, b):
        n, sx, sy, sxx, sxy, syy = self._sums(a, b)
        if n <= 1:
            return 0.0
        syy_c = syy - sy * sy / n
        sxx_c = sxx - sx * sx / n
        if sxx_c <= 1e-12:
            return max(0.0, syy_c)
        sxy_c = sxy - sx * sy / n
        return max(0.0, syy_c - sxy_c * sxy_c / sxx_c)

    def slope(self, a, b):
        n, sx, sy, sxx, sxy, _syy = self._sums(a, b)
        den = n * sxx - sx * sx
        if n <= 1 or den <= 1e-12:
            return 0.0
        return (n * sxy - sx * sy) / den


def segment(blocks, thresh):
    """Binary segmentation on block medians; returns segment boundaries.

    Segments are index ranges [a, b) over blocks.  A split is kept
    when the two sides' median levels differ by more than thresh.
    """
    m = len(blocks)
    ys = [b["y"] for b in blocks]
    pre = Prefix([b["t"] for b in blocks], ys)
    segs = []

    def rec(a, b, depth):
        if b - a < 2 * MIN_SEG_BLOCKS or depth >= MAX_SEG_DEPTH:
            segs.append((a, b))
            return
        best_k = -1
        best_cost = None
        base = pre.sse_flat(a, b)
        for k in range(a + MIN_SEG_BLOCKS, b - MIN_SEG_BLOCKS + 1):
            c = pre.sse_flat(a, k) + pre.sse_flat(k, b)
            if best_cost is None or c < best_cost:
                best_cost = c
                best_k = k
        if best_k < 0 or best_cost is None or best_cost >= base:
            segs.append((a, b))
            return
        med_l = med(ys[a:best_k])
        med_r = med(ys[best_k:b])
        if abs(med_l - med_r) <= thresh:
            segs.append((a, b))
            return
        rec(a, best_k, depth + 1)
        rec(best_k, b, depth + 1)

    rec(0, m, 0)
    segs.sort()
    return segs


def flat_linear_onset(blocks, lo_k, hi_k):
    """Best flat-then-linear change point (block index) in [lo_k, hi_k].

    The fit is done on the blocks' values (linear space for a rise)
    and is LOCAL to the window [lo_k, hi_k]: the flat part runs from
    the window start to the kink and the linear part from the kink to
    the window end.  Fitting the whole series would let a long flat
    plateau after a fast rise drag the kink late (the linear part
    would have to span the rise and the plateau), so the caller
    keeps the window tight around the suspected onset.
    Returns (k, onset_time) or None.  k is the first post-change
    block.  Among change points whose cost is within FIT_MARGIN of
    the best, the earliest one with a positive post slope wins: the
    cost curve is shallow on the early side, and the kink is where
    the model first starts to fit.
    """
    m = len(blocks)
    if m < 4:
        return None
    lo_k = max(0, lo_k)
    hi_k = min(m - 1, hi_k)
    if hi_k - lo_k < 3:
        return None
    xs = [b["t"] for b in blocks]
    ys = [b["y"] for b in blocks]
    pre = Prefix(xs, ys)
    cum_n = [0]
    for b in blocks:
        cum_n.append(cum_n[-1] + b["n"])
    cands = []
    for k in range(max(lo_k + 2, 2), hi_k + 1):
        n_pre = cum_n[k] - cum_n[lo_k]
        n_post = cum_n[hi_k + 1] - cum_n[k]
        if n_pre < 6 or n_post < 7:
            continue
        span_pre = blocks[k - 1]["t_last"] - blocks[lo_k]["t_first"]
        span_post = blocks[hi_k]["t_last"] - blocks[k]["t_first"]
        if span_pre < 10.0 or span_post < 14.0:
            continue
        cost = pre.sse_flat(lo_k, k) + pre.sse_lin(k, hi_k + 1)
        cands.append((k, cost, pre.slope(k, hi_k + 1)))
    if not cands:
        return None
    best_cost = min(c for _k, c, _s in cands)
    for k, cost, slope in cands:
        if cost <= FIT_MARGIN * best_cost and slope > 0:
            onset = 0.5 * (blocks[k - 1]["t_last"] + blocks[k]["t_first"])
            return k, onset
    k = min(cands, key=lambda c: c[1])[0]
    onset = 0.5 * (blocks[k - 1]["t_last"] + blocks[k]["t_first"])
    return k, onset


def third_medians(t, y):
    """Medians of the first and last time-thirds of a series."""
    if not t:
        return 0.0, 0.0
    span = t[-1] - t[0]
    if span <= 0:
        return med(y), med(y)
    c1 = t[0] + span / 3.0
    c2 = t[0] + 2.0 * span / 3.0
    first = [v for tt, v in zip(t, y) if tt <= c1]
    last = [v for tt, v in zip(t, y) if tt >= c2]
    if not first:
        first = y[:1]
    if not last:
        last = y[-1:]
    return med(first), med(last)


def classify(t, v):
    """Return (label, onset_time or None)."""
    n = len(t)
    if n == 0:
        return "insufficient_data", None
    y = [math.log10(max(x, 1e-300)) for x in v]

    # ---- floor separation -------------------------------------------
    active_mask = split_floor(t, y)
    ta = [t[i] for i in range(n) if active_mask[i]]
    ya = [y[i] for i in range(n) if active_mask[i]]
    floored = [i for i in range(n) if not active_mask[i]]

    # ---- rules A / B -------------------------------------------------
    if len(ta) < 15:
        return "insufficient_data", None
    if ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None

    # ---- glitches ----------------------------------------------------
    tc, yc, _kept = remove_glitches(ta, ya)
    if len(tc) < 15:  # pathological: glitch removal ate the series
        tc, yc = ta, ya
    sig_pt = robust_sigma(tc, yc)
    blocks = make_blocks(tc, yc)
    sig_lv = level_sigma(blocks)
    thresh = max(LEVEL_K * sig_lv, LEVEL_FLOOR)
    rise_thresh = max(RISE_K * sig_lv, RISE_FLOOR)
    slope_thresh = max(SLOPE_K * sig_lv, SLOPE_FLOOR)
    point_thresh = max(POINT_K * sig_pt, LEVEL_FLOOR)

    m = len(blocks)
    base_level = med(yc)

    def confirmed(onset_idx):
        """Confirmation constraints for a change at clean index onset_idx."""
        if onset_idx <= 0 or onset_idx >= len(tc):
            return False
        if onset_idx < 6 or len(tc) - onset_idx < 7:
            return False
        if tc[onset_idx - 1] - tc[0] < 10.0:
            return False
        if tc[-1] - tc[onset_idx] < 14.0:
            return False
        return True

    def spike_like(post_y, post_t, pre_level, peak):
        """Is an up-then-down excursion a spike, not an operating level?

        A genuine spike is a peaked, multi-day elevation.  A long
        flat-topped excursion at a modest level is a recurring
        operating level, not a spike: it must be short or clearly
        peaked to count.
        """
        mid = pre_level + 0.5 * (peak - pre_level)
        elev = [(tt, vv) for tt, vv in zip(post_t, post_y) if vv > mid]
        if not elev:
            return False
        span = elev[-1][0] - elev[0][0]
        if span <= 14.0:
            return True
        return peak - med([vv for _tt, vv in elev]) > 0.15

    def post_shape(onset_idx):
        """'rise' / 'step' / 'spike' / 'none' from the post-onset portion.

        'none' means the series went up and came back down without
        looking like a spike: a temporary operating-level excursion,
        not a change.  The rise test looks at the later portion only
        (second vs fourth quarter by index, and a slope over blocks
        past the first quarter of the post span): a step's ramp or
        overshoot at the start of the post period must not read as
        a rise.
        """
        post_t = tc[onset_idx:]
        post_y = yc[onset_idx:]
        n_post = len(post_y)
        pre_level = med(yc[:onset_idx])
        peak = max(post_y)
        _first, last = third_medians(post_t, post_y)
        # up then back down toward the earlier level (the end level
        # sits much closer to the pre level than to the peak; a noisy
        # baseline may recover a little above or below its median).
        # A step with an overshoot also goes up then part-way down,
        # but its end level stays well above the pre level, so the
        # recovery fraction must be tight, and the peak must be a
        # real excursion, not a noise bump.
        if (peak - pre_level > max(thresh, SPIKE_MIN_AMP)
                and peak - last > thresh
                and last - pre_level < SPIKE_RECOVERY * (peak - pre_level)):
            if spike_like(post_y, post_t, pre_level, peak):
                return "spike"
            return "none"
        q2 = med(post_y[n_post // 4:n_post // 2]) if n_post >= 4 else last
        q4 = med(post_y[(3 * n_post) // 4:]) if n_post >= 4 else last
        if q4 - q2 > rise_thresh:
            return "rise"
        # a rise climbs gradually from the pre level to its plateau
        # while a step jumps between adjacent readings: the time the
        # block medians take to go from 10% to 80% of the jump is
        # days for a step (a ramp or overshoot takes a few) and tens
        # of days for a rise, even one that finishes long before the
        # series ends (whose later portion is flat, so the tests
        # above miss it).  The upper level is 80%, not 90%: with
        # heavy noise on a small jump the 90% level sits within one
        # block-sigma of the plateau, so a step's first block can dip
        # just under it and the crossing is delayed by a whole block
        # gap; 80% is far enough below the plateau to be robust and
        # far enough above the pre level that a rise still takes
        # tens of days to reach it.
        plateau = last
        jump = plateau - pre_level
        if jump > thresh:
            lo_lvl = pre_level + 0.1 * jump
            hi_lvl = pre_level + 0.8 * jump
            t10 = None
            t90 = None
            for b in blocks:
                if b["i_first"] < onset_idx:
                    continue
                if t10 is None and b["y"] > lo_lvl:
                    t10 = b["t"]
                if t90 is None and b["y"] > hi_lvl:
                    t90 = b["t"]
                    break
            if t10 is not None and t90 is not None and t90 - t10 > 10.0:
                return "rise"
        # robust slope over post-onset block medians past the first
        # quarter of the post span (past ramp / overshoot)
        span = post_t[-1] - post_t[0]
        pb = [b for b in blocks
              if b["i_first"] >= onset_idx
              and b["t_first"] >= post_t[0] + 0.25 * span]
        if len(pb) >= 3:
            xs = [b["t"] for b in pb]
            ys = [b["y"] for b in pb]
            pf = Prefix(xs, ys)
            slope = pf.slope(0, len(xs))
            span_b = xs[-1] - xs[0]
            if slope > 0 and slope * span_b > slope_thresh:
                return "rise"
        return "step"

    def rise_onset_exceedance(ref_idx):
        """First sustained exceedance of the pre-rise baseline.

        The flat-then-linear fit is late for an accelerating rise
        (a line fits the later, straighter part best), so the onset
        also takes the first run of rolling medians (window 3) that
        sit clearly above the pre-rise median, where "clearly" is
        scaled to the level wander measured before the detected jump.
        Four of the next six above the threshold keeps a brief
        restart transient (about three readings) from triggering it,
        while tolerating one dip from heavy noise, and raw points
        keep the timing tight where block medians would blur it.
        Returns (onset_time, index) or (None, None).
        """
        if ref_idx <= 0 or len(tc) < 8:
            return None, None
        base = med(yc[:ref_idx])
        pre_blocks = [b for b in blocks if b["i_last"] < ref_idx]
        sig_pre = level_sigma(pre_blocks) if len(pre_blocks) >= 3 else sig_lv
        thr = base + max(2.5 * sig_pre, 0.05)
        sm = []
        for i in range(len(yc)):
            lo = i - 1 if i > 0 else 0
            hi = i + 2 if i + 2 <= len(yc) else len(yc)
            sm.append(med(yc[lo:hi]))
        # the first index with at least four of the next six rolling
        # medians above the threshold: a slow rise's medians can dip
        # below it once (heavy noise), while a brief restart
        # transient (about three readings) lifts only three, so it
        # still does not trigger.
        for i in range(len(sm)):
            if sm[i] > thr:
                cnt = 0
                for k in range(i, min(len(sm), i + 6)):
                    if sm[k] > thr:
                        cnt += 1
                if cnt >= 4:
                    if i <= 0:
                        return tc[0], 0
                    return 0.5 * (tc[i - 1] + tc[i]), i
        return None, None

    def rise_onset_backextrap(ref_idx, exc_idx, exc_onset, fit_onset):
        """Back-extrapolate the early rise to the baseline level.

        Fit a line to the linear-space points in the 15 days after
        the exceedance and take where it crosses the pre-rise level.
        This corrects the exceedance's lateness for a slow rise, but
        the slope must be well determined (a slow rise's slope is
        small next to the noise, so an unconstrained extrapolation
        lands anywhere) and the result must sit near the fit's kink;
        otherwise it is dropped.
        """
        if exc_idx is None or exc_onset is None:
            return None
        base = med(yc[:ref_idx])
        # line fit on block medians (quieter than raw points) in the
        # 25 days after the exceedance, in linear space
        t0 = tc[exc_idx]
        pts = [(b["t"], 10.0 ** b["y"]) for b in blocks
               if b["i_first"] >= exc_idx and b["t"] - t0 <= 25.0]
        if len(pts) < 3:
            pts = [(tc[k], 10.0 ** yc[k]) for k in range(exc_idx, len(tc))
                   if tc[k] - t0 <= 25.0]
        if len(pts) < 5:
            pts = [(tc[k], 10.0 ** yc[k])
                   for k in range(exc_idx, min(len(tc), exc_idx + 10))]
        if len(pts) < 3:
            return None
        pf = Prefix([p[0] for p in pts], [p[1] for p in pts])
        slope = pf.slope(0, len(pts))
        if slope <= 0:
            return None
        n = len(pts)
        sx = sum(p[0] for p in pts)
        sy = sum(p[1] for p in pts)
        inter = (sy - slope * sx) / n
        res = [yy - (inter + slope * xx) for xx, yy in pts]
        rsig = mad_sigma(res)
        span = pts[-1][0] - pts[0][0]
        if slope * span <= 3.0 * rsig:
            return None  # slope not significant; extrapolation untrusted
        onset = (10.0 ** base - inter) / slope
        onset = max(tc[0], min(exc_onset, onset))
        if fit_onset is not None and onset < fit_onset - 10.0:
            return None  # disagrees with the fit's kink by too much
        if exc_onset - onset > 20.0:
            return None  # a rise that slow cannot be extrapolated back
        return onset

    def rise_onset(ref_idx, fit_onset):
        """Combine the rise-onset estimates.  The back-extrapolation
        is the most direct estimate (it projects the early rise back
        to the baseline), so it wins when it is available and gated;
        otherwise the median of the fit and the exceedance discards
        the more extreme of the two.  The fit is early-biased when
        its cost curve is flat and late for an accelerating rise, and
        the exceedance is late-biased (a level crossing after the
        onset)."""
        cand = []
        if fit_onset is not None:
            cand.append(fit_onset)
        exc_onset, exc_idx = rise_onset_exceedance(ref_idx)
        if exc_onset is not None:
            cand.append(exc_onset)
            be = rise_onset_backextrap(ref_idx, exc_idx, exc_onset,
                                       fit_onset)
            if be is not None:
                return be
        if not cand:
            return None
        return med(cand)

    def refine_onset(onset_idx, pre_level, plateau_level, lo_idx):
        """Refine a step/spike onset around a segment boundary.

        The boundary can sit a block early (a transition block grouped
        with the pre segment) or late (grouped with the post segment).
        Walk back from the boundary while readings stay above the
        lower quarter of the jump, then take the first sustained
        reading above the jump's midpoint.
        """
        if onset_idx <= 0 or onset_idx >= len(tc):
            return onset_idx
        jump = plateau_level - pre_level
        if jump <= 0:
            return onset_idx
        mid = pre_level + 0.5 * jump
        lo_thr = pre_level + 0.25 * jump
        i = onset_idx - 1
        while i > lo_idx and yc[i] > lo_thr:
            i -= 1
        j = i + 1
        end = min(len(tc), onset_idx + 15)
        while j < end:
            if (yc[j] > mid and j + 2 < len(tc)
                    and yc[j + 1] > mid and yc[j + 2] > mid):
                return j
            j += 1
        return onset_idx

    # ---- spike check (elevated run that recovers) --------------------
    if m >= 5:
        by = [b["y"] for b in blocks]
        pk = max(range(1, m - 1), key=lambda i: by[i])
        if 2 <= pk <= m - 3:
            pkval = by[pk]
            pre_level = med(by[:pk - 1]) if pk - 1 >= 1 else by[0]
            post_level = med(by[pk + 2:]) if m - (pk + 2) >= 1 else by[-1]
            # recovered: the post level sits much closer to the pre
            # level than to the peak (a noisy baseline may recover a
            # little above or below its earlier median).  The block
            # gate is loose (half the level threshold) because a
            # narrow spike's block median understates it; the raw
            # peak is judged on the run below.
            if (pkval - pre_level > 0.5 * thresh
                    and pkval - post_level > thresh
                    and abs(post_level - pre_level)
                    < SPIKE_RECOVERY * (pkval - pre_level)):
                # elevated run of blocks around the peak, bounded by
                # the midpoint between the pre level and the peak
                mid = 0.5 * (pre_level + pkval)
                lo = pk
                while lo - 1 >= 0 and by[lo - 1] > mid:
                    lo -= 1
                hi = pk
                while hi + 1 < m and by[hi + 1] > mid:
                    hi += 1
                i0 = blocks[lo]["i_first"]
                i1 = blocks[hi]["i_last"]
                run_n = i1 - i0 + 1
                run_span = tc[i1] - tc[i0]
                # a real excursion, not a noise bump: the run's raw
                # peak must clear the pre level well (a narrow spike's
                # block median understates it, a noise bump's raw peak
                # does not reach it).  The peak reading can sit in a
                # neighbouring block, so the peak is taken over the
                # peak block and its neighbours.
                lo_b = blocks[max(0, pk - 1)]["i_first"]
                hi_b = blocks[min(m - 1, pk + 1)]["i_last"]
                raw_peak = max(yc[lo_b:hi_b + 1])
                # re-check recovery against blocks past the run, and
                # that the elevation looks like a spike, not a long
                # flat operating-level excursion
                post2 = med(by[hi + 2:]) if m - (hi + 2) >= 1 else post_level
                if (run_n >= 4 and run_span >= 2.0 and confirmed(i0)
                        and raw_peak - pre_level
                        > max(thresh, SPIKE_MIN_AMP)
                        and pkval - post2 > thresh
                        and abs(post2 - pre_level)
                        < SPIKE_RECOVERY * (pkval - pre_level)
                        and spike_like(yc[i0:i1 + 1], tc[i0:i1 + 1],
                                       pre_level, pkval)):
                    onset = 0.5 * (tc[i0 - 1] + tc[i0]) if i0 > 0 else tc[i0]
                    return "spike_recovery", round(onset, 4)

    # ---- segmentation: step / rise -----------------------------------
    segs = segment(blocks, thresh)
    seg_level = []
    for a, b in segs:
        seg_level.append(med([blocks[i]["y"] for i in range(a, b)]))
    jump = -1
    jump_idx = -1
    for j in range(1, len(segs)):
        onset_idx = blocks[segs[j][0]]["i_first"]
        # the new segment must sit clearly above everything before it
        # (a restart transient or a dip-recovery does not qualify),
        # and the readings right after the boundary must already be
        # elevated (a transition block grouped with the pre segment
        # does not qualify)
        if onset_idx <= 0:
            continue
        pre_level = med(yc[:onset_idx])
        if seg_level[j] - pre_level <= thresh:
            continue
        early_post = med(yc[onset_idx:onset_idx + 7])
        if early_post - pre_level <= 0.5 * thresh:
            continue
        jump = j
        jump_idx = onset_idx
        break
    if jump >= 0:
        if confirmed(jump_idx):
            shape = post_shape(jump_idx)
            if shape == "spike":
                pre_level = med(yc[:jump_idx])
                r = refine_onset(jump_idx, pre_level, seg_level[jump],
                                 blocks[segs[jump - 1][0]]["i_first"])
                onset = 0.5 * (tc[r - 1] + tc[r]) if r > 0 else tc[r]
                return "spike_recovery", round(onset, 4)
            if shape == "rise":
                lin_blocks = make_blocks(tc, [10.0 ** v for v in yc])
                k0 = segs[jump][0]
                win = max(10, m // 6)
                # the fit window is tight around the jump in both
                # blocks and days: a rise that plateaus would drag a
                # wide window's linear part late, so the window ends
                # 60 days past the jump (a rise is linear, so the
                # first 60 days still locate its kink)
                t0 = lin_blocks[k0]["t"]
                lo = max(0, k0 - win)
                while lo < k0 and lin_blocks[lo]["t"] < t0 - 60.0:
                    lo += 1
                hi = min(m - 1, k0 + win)
                while hi > k0 and lin_blocks[hi]["t"] > t0 + 60.0:
                    hi -= 1
                fit = flat_linear_onset(lin_blocks, lo, hi)
                fit_onset = fit[1] if fit is not None else None
                onset = rise_onset(jump_idx, fit_onset)
                if onset is not None:
                    return "sustained_rise", round(onset, 4)
                onset = 0.5 * (tc[jump_idx - 1] + tc[jump_idx])
                return "sustained_rise", round(onset, 4)
            if shape == "step":
                pre_level = med(yc[:jump_idx])
                r = refine_onset(jump_idx, pre_level, seg_level[jump],
                                 blocks[segs[jump - 1][0]]["i_first"])
                onset = 0.5 * (tc[r - 1] + tc[r]) if r > 0 else tc[r]
                return "step_stable", round(onset, 4)
            # shape == "none": an operating-level excursion, not a
            # change; fall through to the trend / rule C checks

    # ---- whole-series trend (gradual rise, no sharp split) -----------
    first, last = third_medians(tc, yc)
    if last - first > thresh:
        lin_blocks = make_blocks(tc, [10.0 ** v for v in yc])
        fit = flat_linear_onset(lin_blocks, 0, m - 1)
        if fit is not None:
            k, onset = fit
            onset_idx = lin_blocks[k]["i_first"]
            if confirmed(onset_idx):
                onset = rise_onset(onset_idx, onset)
                if onset is not None:
                    return "sustained_rise", round(onset, 4)

    # ---- rule C: tail-only departure ---------------------------------
    delta = point_thresh
    j = len(yc)
    while j > 0 and yc[j - 1] > base_level + delta:
        j -= 1
    tail_n = len(yc) - j
    if TAIL_MIN_READINGS <= tail_n <= TAIL_MAX_READINGS and j > 0:
        t_first_e = tc[j]
        # last active timestamp before the tail departure (glitches kept)
        t_pre = None
        for tt in ta:
            if tt < t_first_e:
                t_pre = tt
            else:
                break
        if t_pre is not None:
            mid = 0.5 * (t_pre + t_first_e)
            if ta[-1] - mid < TAIL_MAX_DAYS:
                # not a decaying restart transient
                run = yc[j:]
                if yc[-1] >= max(run) - 0.15:
                    # not a return to an earlier high regime
                    tail_med = med(run)
                    regime = False
                    k = 0
                    while k + 6 <= j:
                        if abs(med(yc[k:k + 6]) - tail_med) < 0.06:
                            regime = True
                            break
                        k += 1
                    if not regime:
                        return "insufficient_data", None

    # ---- reconsider a floored start block as a low baseline ----------
    if floored and len(floored) >= 6:
        # all floored readings form one contiguous block at the start
        if floored == list(range(floored[0], floored[-1] + 1)) and floored[0] == 0:
            k = floored[-1]
            if t[k] - t[0] >= 10.0:
                fv = [v[i] for i in floored]
                if max(fv) / min(fv) <= 1.6:
                    ratio = med(fv) / med([v[i] for i in range(n) if active_mask[i]])
                    if 0.08 <= ratio <= 0.6:
                        onset = 0.5 * (t[k] + t[k + 1])
                        # a two-stage rise mis-split as floor keeps
                        # rising after the block; a single jump is a step
                        a_first, a_last = third_medians(ta, ya)
                        if a_last - a_first > thresh:
                            return "sustained_rise", round(onset, 4)
                        return "step_stable", round(onset, 4)

    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = [f for f in os.listdir(in_dir) if f.endswith(".in")]
    except OSError:
        names = []
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(names):
        stem = name[:-3]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            data = json.load(fh)
        label, onset = classify(data["timestamps"], data["values"])
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
