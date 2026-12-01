"""Vibration trend classification and onset estimation (make.fun bounty).

Reads one JSON line per .in file from MAKEFUN_INPUT_DIR (default /input)
and writes one JSON line per .out file to MAKEFUN_OUTPUT_DIR (default
/output), each holding {"label": ..., "onset_time": ...}.

Method
------
* Active readings are the positive values at or above a quarter of the
  overall median; fewer than 15 active readings, or an active span under
  14 days, is insufficient_data.
* Values are analysed in log10 (amplitudes are positive and span orders
  of magnitude). Isolated glitches (a point over 0.5 from the median of
  its neighbours) are dropped, then a 3-point median smooths the series.
* A global spike check looks for one short high run whose level later
  falls back: that is spike_recovery, with onset walked back from the
  run to the last sustained sub-threshold point.
* Otherwise a CUSUM split finds the strongest level shift; weak shifts
  are no_change, and a short elevated tail with too little confirmation
  is insufficient_data.
* Onset is the walk-back point from the split, refined by extrapolating
  the rising edge back to the pre-change baseline and averaging the two
  estimates when they agree within the allowed window.
* A later level well above the early post-change level marks a
  sustained_rise; otherwise the change is a step_stable.

Deterministic and standard-library only; the same input always yields
the same output bytes.
"""
import json
import math
import os
import statistics


def median(xs):
    return statistics.median(xs)


def classify(ts, vs):
    n = len(ts)
    if n == 0:
        return "insufficient_data", None
    med_all = median(vs)
    thr = 0.25 * med_all
    t = []
    yy = []
    for i in range(n):
        v = vs[i]
        if v > 0 and v >= thr:
            t.append(float(ts[i]))
            yy.append(math.log10(v))
    m = len(t)
    if m < 15:
        return "insufficient_data", None
    if t[-1] - t[0] < 14:
        return "insufficient_data", None
    # glitch removal (shape only; A/B counts use the active set above)
    st = []
    sy = []
    for i in range(m):
        nb = [yy[j] for j in range(max(0, i - 3), min(m, i + 4)) if j != i]
        if len(nb) >= 2 and abs(yy[i] - median(nb)) > 0.5:
            continue
        st.append(t[i])
        sy.append(yy[i])
    sn = len(st)
    if sn < 15:
        return "insufficient_data", None
    sm = []
    for i in range(sn):
        sm.append(median(sy[max(0, i - 1):min(sn, i + 2)]))

    def onset_from_idx(i):
        if i <= 0:
            return st[0]
        return (st[i - 1] + st[i]) / 2.0

    # ---- global spike check first ----
    q0 = max(6, sn // 4)
    base_g = median(sy[:q0])
    qe = max(5, sn // 4)
    end_g = median(sy[sn - qe:])
    srt = sorted(sy, reverse=True)
    peak_g = srt[1] if len(srt) > 1 else srt[0]
    if (peak_g - end_g >= 0.10 and (end_g - base_g) < 0.6 * (peak_g - base_g)
            and (peak_g - base_g) >= 0.15):
        thr70 = base_g + 0.7 * (peak_g - base_g)
        runs = []
        i = 0
        while i < sn:
            if sy[i] > thr70:
                j = i
                while j < sn and sy[j] > thr70:
                    j += 1
                runs.append((i, j - 1))
                i = j
            else:
                i += 1
            # merge runs split by brief noise dips (gap <= 3 readings)
            merged = []
            for r in runs:
                if merged and r[0] - merged[-1][1] <= 4:
                    merged[-1] = (merged[-1][0], r[1])
                else:
                    merged.append(r)
            runs = merged
        if len(runs) == 1:
            r0, r1 = runs[0]
            length = r1 - r0 + 1
            span = st[r1] - st[r0]
            after_n = sn - r0
            after_span = st[-1] - st[r0]
            before_n = r0
            before_span = st[r0 - 1] - st[0] if r0 > 0 else 0.0
            after_med = median(sy[r1 + 1:]) if sn - 1 - r1 > 0 else 99.0
            ok_len = (length >= 3 and span >= 1.5) or (
                length == 2 and span >= 2.0 and (peak_g - base_g) >= 0.25)
            if (ok_len and after_n >= 7 and after_span >= 14 and before_n >= 6
                    and before_span >= 10
                    and after_med < base_g + 0.65 * (peak_g - base_g)):
                thr_l = base_g + max(0.03, 0.4 * (peak_g - base_g))
                ci = r0
                for k in range(r0, 0, -1):
                    if sm[k] <= thr_l and sm[k - 1] <= thr_l:
                        ci = k
                        break
                on = (st[ci] + st[ci + 1]) / 2.0 if ci + 1 < sn else st[ci]
                return "spike_recovery", on

    # ---- CUSUM split for step / rise / no-change ----
    pref = [0.0]
    for v in sy:
        pref.append(pref[-1] + v)

    def mean(a, b):
        return (pref[b] - pref[a]) / (b - a)

    best_k = -1
    best_score = -1.0
    for k in range(6, sn - 6):
        m1 = mean(0, k)
        m2 = mean(k, sn)
        sc = abs(m2 - m1) * math.sqrt(k * (sn - k) / sn)
        if sc > best_score:
            best_score = sc
            best_k = k
    pre_med = median(sy[:best_k])
    post_med = median(sy[best_k:])
    rshift = post_med - pre_med
    post_n = sn - best_k
    post_span = st[-1] - st[best_k]
    pre_n = best_k
    pre_span = st[best_k - 1] - st[0]

    def tail_c():
        base = median(sy[:max(6, sn // 4)])
        run = 0
        for i in range(sn - 1, -1, -1):
            if sy[i] > base + 0.15:
                run += 1
            else:
                break
        if 2 <= run <= 5:
            fi = sn - run
            t_first = st[fi]
            t_prev = st[fi - 1] if fi > 0 else st[0]
            if st[-1] - ((t_prev + t_first) / 2.0) < 7:
                return True
        return False

    if abs(rshift) < 0.07:
        if tail_c():
            return "insufficient_data", None
        return "no_change", None
    frac_post = sum(1 for v in sy[best_k:] if abs(v - post_med) <= 0.3) / post_n
    frac_pre = sum(1 for v in sy[:best_k] if abs(v - pre_med) <= 0.3) / pre_n
    frac_above = sum(1 for v in sy[best_k:] if v > pre_med + 0.5 * rshift) / post_n
    if frac_post < 0.6 or frac_pre < 0.6 or frac_above < 0.7:
        if tail_c():
            return "insufficient_data", None
        return "no_change", None
    if post_n < 7 or post_span < 14 or pre_n < 6 or pre_span < 10:
        return "insufficient_data", None
    post_seg = sy[best_k:]
    q = max(5, post_n // 4)
    end_level = median(post_seg[post_n - q:])

    # onset: walk back from the split to the last sustained sub-threshold point
    thr_l = pre_med + max(0.045, 0.10 * (end_level - pre_med))
    oi = best_k
    for k in range(best_k, 0, -1):
        if sm[k] <= thr_l and sm[k - 1] <= thr_l:
            oi = k
            break
    rem = sn - oi
    third = max(5, rem // 3)
    early_post = median(sy[oi:min(sn, oi + third)])
    # onset: v2 walk-back point, refined by extrapolating the rising edge back to baseline
    wb_on = (st[oi - 1] + st[oi]) / 2.0 if oi > 0 else st[0]
    on = wb_on
    tgt = pre_med + 0.8 * (end_level - pre_med)
    hi = sn - 1
    for k in range(oi, sn):
        if sm[k] >= tgt:
            hi = k
            break
    if hi - oi + 1 >= 2:
        fx = st[oi:hi + 1]
        fy = sm[oi:hi + 1]
        mx = sum(fx) / len(fx)
        my = sum(fy) / len(fy)
        sxx = sum((x - mx) ** 2 for x in fx)
        if sxx > 1e-12:
            sl = sum((x - mx) * (y - my) for x, y in zip(fx, fy)) / sxx
            if sl > 0.004:
                ic = my - sl * mx
                ex = (pre_med - ic) / sl
                if wb_on - 14 <= ex <= wb_on + 2:
                    on = (wb_on + ex) / 2.0
    if end_level - early_post >= 0.08:
        return "sustained_rise", on
    return "step_stable", on


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
            data = json.load(f)
        label, onset = classify(data["timestamps"], data["values"])
        out = {"label": label, "onset_time": onset}
        stem = name[:-3]
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
