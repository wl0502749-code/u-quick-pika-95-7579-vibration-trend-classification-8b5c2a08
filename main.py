#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line per case from MAKEFUN_INPUT_DIR (default /input):
{"timestamps": [...elapsed days...], "values": [...amplitudes...]}
and writes one JSON line per case to MAKEFUN_OUTPUT_DIR (default /output):
{"label": "<one of five>", "onset_time": <number or null>}

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data.  Standard library only, Python 3.13.

Method (all levels in log10 amplitude, which turns multiplicative
level changes into additive ones):
  1. Separate inactive floor readings from active readings: scan
     the sorted values from the bottom up for the first large
     multiplicative gap (at least 1.5x) whose low side is much lower
     than the high side (median ratio at least 2.2x for an interior
     block) and is either time-interior (active readings on both
     sides of its median time) or, for a block at one end, at least
     a 5x gap or a low side spread over 3x (a gradual activation).
     A compact high side with low readings on both sides is a
     spike's baseline, not a floor.  A low baseline before an
     abrupt step is not mistaken for a floor.  Isolated dips stay
     active (glitches count as active).
  2. Rules A/B: fewer than 15 active readings, or an active span
     under 14 days, is insufficient_data whatever the shape.
  3. Running medians smooth the active series (11 readings for
     crossings, 5 for the spike peak, so a brief overshoot cannot
     fake a departure but a genuine multi-reading spike still
     shows).  Baseline and end levels are medians of the first /
     last 15% of active readings.  A spike is a multi-reading,
     multi-day peak well above the end level with the end level
     back near the baseline.  Otherwise a clear rise in the end
     level is a change: it is a sustained_rise when the level is
     still climbing halfway through the post-onset span, else a
     step_stable.  A step's onset is the sustained half-height
     crossing; a rise's onset is where the local slope jumps clear
     of the baseline drift.  A change is only confirmed with at
     least 6 pre-onset readings spanning 10 days and at least 7
     post-onset readings spanning 14 days; otherwise it is
     insufficient_data.
  4. With no confirmed change, a clear upward departure confined
     to the last few readings is insufficient_data (rule C /
     ambiguous tail), unless it is a restart transient, a return
     to an earlier high regime, or a lone glitch; otherwise
     no_change.
"""

import json
import math
import os
import sys
from statistics import median

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)

# log10 thresholds (dex; 0.06 dex ~= 15%, 0.10 dex ~= 26%)
NO_CHANGE_DEX = 0.06      # end level within this of baseline: no change
SPIKE_PEAK_DEX = 0.12     # peak must clear baseline by this to be a spike
SPIKE_DROP_DEX = 0.10      # peak must clear the end level by this
SPIKE_RECOVER_FRAC = 0.45  # peak must fall this far back toward baseline
SPIKE_RECOVER_DEX = 0.25   # ...and the end level stays within this of it
TAIL_ELEV_DEX = 0.12      # tail readings must clear baseline by this
RISE_MID_DEX = 0.04       # level still climbing by this mid-way: a rise
SLOPE_JUMP = 0.008        # log10/day: a real rise's slope clears drift


def running_median(vals, window=11, full=False):
    """Centred running median.  By default the window shrinks at the
    edges (the slope/onset logic wants the edge values to track the
    local level).  With full=True the window slides inward so it
    always covers a full window: for the spike peak a shrunk edge
    window would let a single glitch set the edge value."""
    n = len(vals)
    half = window // 2
    out = []
    for i in range(n):
        if full:
            lo = min(max(0, i - half), max(0, n - window))
            hi = min(n, lo + window)
        else:
            lo = max(0, i - half)
            hi = min(n, i + half + 1)
        out.append(median(vals[lo:hi]))
    return out


def _floor_pass(times, values):
    """One bottom-up scan pass.  Returns the set of indices that look
    like an inactive floor, or None when no floor is found."""
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    sv = [values[i] for i in order]
    for k in range(2, n):
        if k + 1 > 0.95 * n:
            break
        # a floor is a cluster, not a couple of stray glitches: the
        # low side must hold at least 5 readings and 3% of the data
        if k + 1 < max(5, int(0.03 * n)):
            continue
        if sv[k] <= 0 or sv[k + 1] <= 0:
            continue
        ratio = sv[k + 1] / sv[k]
        if ratio < 1.5:
            continue
        # medians of the two sides, read off the sorted array
        med_low = sv[k // 2]
        med_high = sv[k + 1 + (n - k - 2) // 2]
        if med_low <= 0 or med_high / med_low < 2.2:
            continue
        low_idx = order[: k + 1]
        low_times = sorted(times[i] for i in low_idx)
        t_med = low_times[len(low_times) // 2]
        high_times = [times[i] for i in order[k + 1:]]
        # interior when a substantial share of the high readings sit
        # on both sides of the low side's median time (a fraction,
        # not min/max, so one stray glitch cannot fake it)
        n_high = len(high_times)
        frac_before = sum(1 for t in high_times if t < t_med) / n_high
        frac_after = sum(1 for t in high_times if t > t_med) / n_high
        interior = frac_before >= 0.2 and frac_after >= 0.2
        if interior:
            # a compact high side with low readings on both sides is
            # a spike's baseline, not a floor: keep scanning.  The
            # test is time-compactness only: a few high readings
            # spread over the whole series (e.g. a case with only
            # 8-12 active readings) are not a spike.  Spans use the
            # 10th-90th percentiles so a glitch cannot stretch them.
            hs = sorted(high_times)
            h_span = hs[int(0.9 * (n_high - 1))] - hs[int(0.1 * (n_high - 1))]
            l_span = low_times[int(0.9 * (len(low_times) - 1))] - low_times[int(0.1 * (len(low_times) - 1))]
            if h_span < 0.5 * l_span:
                continue
            return set(low_idx)
        # a block at one end: a floor when the gap is large, when the
        # low side spreads over 3x (a gradual activation, with
        # intermediate readings bridging up to the active level), or
        # when the two sides' medians are 5.5x apart (an activation
        # ramp splits the gap, but the levels are far apart; real
        # steps stay below this).  The spread uses the low side's
        # 10th-90th percentiles so one stray glitch cannot fake it.
        lo10 = sv[int(0.1 * k)]
        lo90 = sv[int(0.9 * k)]
        low_spread = lo90 / lo10 if lo10 > 0 else float("inf")
        if ratio >= 5.0 or low_spread >= 3.0 or med_high / med_low >= 5.5:
            return set(low_idx)
    return None


def detect_floor(times, values):
    """Return a boolean list: True where the reading is active.

    Scans the value-sorted readings from the bottom up for the first
    gap that looks like an inactive floor (see the module docstring).
    """
    removed = _floor_pass(times, values)
    if not removed:
        return [True] * len(values)
    return [i not in removed for i in range(len(values))]


def crossing_time(times, smooth, level, sustain=4):
    """First time the smoothed series crosses `level` upward and stays
    at or above it for `sustain` points, linearly interpolated between
    neighbouring points; None when it never does."""
    n = len(times)
    for i in range(1, n):
        if smooth[i - 1] < level <= smooth[i]:
            ok = True
            for j in range(i, min(n, i + sustain)):
                if smooth[j] < level:
                    ok = False
                    break
            if not ok:
                continue
            t0, t1 = times[i - 1], times[i]
            s0, s1 = smooth[i - 1], smooth[i]
            if s1 == s0:
                return t1
            return t0 + (level - s0) * (t1 - t0) / (s1 - s0)
    return None


def rise_onset(times, smooth, b0, b1, anchor=None):
    """Onset of a sustained rise by back-extrapolation.

    Takes the times the smoothed series crosses a low level and
    40% of the total rise (b0 -> b1) and extrapolates the line
    through them back to the baseline.  The low level adapts to
    the pre-onset noise: when the baseline wanders (dev-1's level
    swings ~0.2 dex before its rise), the low crossing is raised
    above the noise band instead of firing on a wander.  This is
    shape-robust: exact for a linear or two-stage rise, within
    ~2-3 days for accelerating or slowing ones, where a
    slope-threshold detector fires early or late depending on the
    shape.
    """
    d = b1 - b0
    if d <= 0:
        return None
    if anchor is not None:
        pre = [y for t, y in zip(times, smooth)
               if anchor - 40 <= t < anchor - 15]
    else:
        pre = smooth[: max(4, len(smooth) // 2)]
    noise = (max(pre) - min(pre)) if len(pre) >= 4 else 0.0
    f_low = max(0.10, min(0.30, noise / d))
    t_low = crossing_time(times, smooth, b0 + f_low * d, sustain=4)
    t40 = crossing_time(times, smooth, b0 + 0.40 * d, sustain=4)
    if t_low is None or t40 is None or t40 <= t_low:
        return None
    est = t_low - f_low * (t40 - t_low) / (0.40 - f_low)
    return max(times[0], min(est, t40))


def slope_onset(times, smooth, base_level, half_window=8.0):
    """Onset from a jump in the local slope of the smoothed series.

    The local slope (least squares over +/-half_window days) is
    compared with the baseline drift (median slope over the first
    15% of readings); the onset is where it first clears 40% of
    the way to a high slope (85th percentile, robust against a few
    steep segments such as an activation ramp).  A candidate only
    counts when the level is still rising 12 days later, so a
    spurious firing on noise or a one-off ramp is skipped and the
    scan continues.  Returns None when no slope clears the drift
    by SLOPE_JUMP.  O(n) via prefix sums.
    """
    n = len(times)
    if n < 13:
        return None
    pt = [0.0] * (n + 1)
    pt2 = [0.0] * (n + 1)
    ps = [0.0] * (n + 1)
    pts = [0.0] * (n + 1)
    for i in range(n):
        t, y = times[i], smooth[i]
        pt[i + 1] = pt[i] + t
        pt2[i + 1] = pt2[i] + t * t
        ps[i + 1] = ps[i] + y
        pts[i + 1] = pts[i] + t * y
    sl = []
    lo = hi = 0
    for i in range(n):
        while lo < i and times[i] - times[lo] > half_window:
            lo += 1
        if hi < i:
            hi = i
        while hi + 1 < n and times[hi + 1] - times[i] <= half_window:
            hi += 1
        m = hi - lo + 1
        if m < 4:
            sl.append(0.0)
            continue
        st = pt[hi + 1] - pt[lo]
        st2 = pt2[hi + 1] - pt2[lo]
        ss = ps[hi + 1] - ps[lo]
        sts = pts[hi + 1] - pts[lo]
        den = m * st2 - st * st
        sl.append((m * sts - st * ss) / den if den else 0.0)
    sl2 = [median(sl[max(0, i - 1):i + 2]) for i in range(n)]
    k = max(6, int(round(0.15 * n)))
    d0 = median(sl2[:k])
    high = sorted(sl2)[int(0.85 * n)]
    if high - d0 < SLOPE_JUMP:
        return None
    thr = d0 + 0.4 * (high - d0)
    for i in range(1, n):
        if sl2[i - 1] < thr <= sl2[i]:
            # forward validation: the level must keep rising
            j = i
            while j < n - 1 and times[j] < times[i] + 12.0:
                j += 1
            if smooth[j] - smooth[i] < 0.03:
                continue
            if smooth[j] - base_level < 0.06:
                continue
            sustained = sum(
                1 for q in range(i, min(n, i + 5)) if sl2[q] >= 0.5 * thr
            )
            if sustained < 3:
                continue
            t0, t1 = times[i - 1], times[i]
            s0, s1 = sl2[i - 1], sl2[i]
            if s1 == s0:
                return t1
            return t0 + (thr - s0) * (t1 - t0) / (s1 - s0)
    return None


def confirmed(times, onset):
    """Confirmation rules for a change at `onset` (active times only):
    at least 6 readings strictly before onset spanning 10 days, and
    at least 7 at/after onset spanning 14 days."""
    pre = [t for t in times if t < onset]
    post = [t for t in times if t >= onset]
    if len(pre) < 6 or len(post) < 7:
        return False
    if pre[-1] - times[0] < 10.0:
        return False
    if times[-1] - onset < 14.0:
        return False
    return True


def mid_level(times, ys, t_mid, t_min=None):
    """Median log level around `t_mid` (readings within 7 days, or the
    nearest 7 readings when the series is sparse there).  Never looks
    before `t_min` (the onset) when one is given."""
    near = [
        y for t, y in zip(times, ys)
        if abs(t - t_mid) <= 7.0 and (t_min is None or t >= t_min)
    ]
    if len(near) < 4:
        cand = [
            (abs(t - t_mid), y) for t, y in zip(times, ys)
            if t_min is None or t >= t_min
        ]
        cand.sort()
        near = [y for _, y in cand[:7]]
    return median(near)


def classify(timestamps, values):
    n = len(timestamps)
    if n < 4 or len(values) != n:
        return "insufficient_data", None
    active = detect_floor(timestamps, values)
    ta = [timestamps[i] for i in range(n) if active[i]]
    ya = [math.log10(values[i]) for i in range(n) if active[i]]
    m = len(ta)
    # Drop leading activation-ramp readings left over from floor
    # detection: a reading far below the level of the readings that
    # follow it is transitional, not the baseline.  (A real baseline
    # sits at the level of its neighbours, so it is kept.)
    for _ in range(6):
        if m <= 15 or len(ya) < 11:
            break
        if median(ya[1:11]) - ya[0] > 0.3:
            ta.pop(0)
            ya.pop(0)
            m -= 1
        else:
            break
    # Rule A: fewer than 15 active readings.
    if m < 15:
        return "insufficient_data", None
    # Rule B: active span under 14 days.
    if ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None

    s = running_median(ya, 11)
    s5 = running_median(ya, 5)
    s3 = running_median(ya, 3, full=True)
    k = max(6, int(round(0.15 * m)))
    b0 = median(ya[:k])
    b1 = median(ya[-k:])
    d = b1 - b0
    peak = max(s3)
    peak_i = s3.index(peak)

    # --- spike: a multi-reading, multi-day peak well above the end
    # level, with the end level back near the baseline
    if (
        peak - b0 >= SPIKE_PEAK_DEX
        and peak - b1 >= SPIKE_DROP_DEX
        and b1 - b0 <= SPIKE_RECOVER_DEX
        and (peak - b1) >= SPIKE_RECOVER_FRAC * (peak - b0)
        and peak_i < m - k
    ):
        half_peak = b0 + 0.5 * (peak - b0)
        # width of the contiguous run above half peak holding the peak
        lo_i = peak_i
        while lo_i > 0 and s3[lo_i - 1] >= half_peak:
            lo_i -= 1
        hi_i = peak_i
        while hi_i < m - 1 and s3[hi_i + 1] >= half_peak:
            hi_i += 1
        # elevation must last: >=2.5 days, or >=1.0 day over >=3
        # readings (interleaved floor readings can thin a real spike
        # to a few readings; a lone glitch is a single reading)
        peak_wide = ta[hi_i] - ta[lo_i] >= 2.5 or (
            ta[hi_i] - ta[lo_i] >= 1.0 and hi_i - lo_i + 1 >= 3
        )
        if peak_wide:
            onset = crossing_time(ta, s5, half_peak, sustain=3)
            if onset is None:
                onset = ta[peak_i]
            if confirmed(ta, onset):
                return "spike_recovery", round(onset, 4)

    # --- a clear rise in the end level: a change of some kind
    if d >= NO_CHANGE_DEX:
        mid = b0 + 0.5 * d
        h_on = crossing_time(ta, s, mid, sustain=4)
        if h_on is None:
            h_on = ta[peak_i]
        s_on = slope_onset(ta, s, b0)
        test_on = s_on if s_on is not None else h_on
        # still climbing halfway through the post-onset span?
        t_mid = test_on + 0.5 * (ta[-1] - test_on)
        if b1 - mid_level(ta, ya, t_mid, test_on) > RISE_MID_DEX:
            label = "sustained_rise"
            onset = rise_onset(ta, s, b0, b1, s_on)
            if onset is None:
                onset = s_on
            elif s_on is not None and s_on - onset > 8.0:
                # the extrapolation fired far before the slope onset:
                # its low crossing was pre-onset wander, not the rise
                onset = s_on
            if onset is None:
                onset = crossing_time(ta, s, b0 + 0.15 * d, sustain=4)
            if onset is None:
                onset = h_on
        else:
            label = "step_stable"
            onset = h_on
        if confirmed(ta, onset):
            return label, round(onset, 4)
        return "insufficient_data", None

    # --- no confirmed change: look for a tail-only departure (rule C)
    # Longest suffix (2..12 readings) clearly above the baseline while
    # everything before it sits at the baseline.
    for j in range(max(0, m - 12), m - 1):
        tail = ya[j:]
        if len(tail) < 2:
            continue
        if median(tail) - b0 < TAIL_ELEV_DEX:
            continue
        if median(ya[:j]) - b0 >= NO_CHANGE_DEX:
            continue
        first_elev = ta[j]
        last_pre = ta[j - 1]
        # restart transient: the tail follows a long gap / inactive block
        if first_elev - last_pre > 7.0:
            return "no_change", None
        # return to an earlier high regime, not a new departure
        if max(s[:j]) >= median(tail) - NO_CHANGE_DEX:
            return "no_change", None
        tail_span = ta[-1] - (last_pre + first_elev) / 2.0
        if len(tail) >= 7 and tail_span >= 14.0:
            # a late change the end median diluted: judge it as a change
            onset = slope_onset(ta, s, b0)
            if onset is None:
                onset = crossing_time(
                    ta, s, b0 + 0.5 * (median(tail) - b0), sustain=4
                )
            if onset is None:
                onset = first_elev
            t_mid = onset + 0.5 * (ta[-1] - onset)
            if b1 - mid_level(ta, ya, t_mid, onset) > RISE_MID_DEX:
                label = "sustained_rise"
            else:
                label = "step_stable"
            if confirmed(ta, onset):
                return label, round(onset, 4)
            return "insufficient_data", None
        # 2-5 elevated tail readings, or 6 with a short span: rule C /
        # ambiguous tail -> insufficient_data
        return "insufficient_data", None

    return "no_change", None


def process_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    timestamps = [float(t) for t in data["timestamps"]]
    values = [float(v) for v in data["values"]]
    label, onset = classify(timestamps, values)
    result = {"label": label, "onset_time": onset}
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(result) + "\n")
    os.chmod(out_path, 0o644)


def main(argv):
    os.umask(0o022)
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if len(argv) > 1:
        in_dir = argv[1]
    if len(argv) > 2:
        out_dir = argv[2]
    os.makedirs(out_dir, exist_ok=True)
    os.chmod(out_dir, 0o755)
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if not names:
        sys.stderr.write("no .in files in %s\n" % in_dir)
        return 1
    for name in names:
        stem = name[: -len(".in")]
        process_file(
            os.path.join(in_dir, name),
            os.path.join(out_dir, stem + ".out"),
        )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
