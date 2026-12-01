"""Reconstruction of the calibration ECGs of route 201.12.4.107.1.2 (IEC 60601-2-25:2011,
UNE-EN 60601-2-25:2016) and conformance evaluator for that route.

The official signals (CTS database) are not public. They are rebuilt from the reference-value
tables of annex HH (lead II, identical to V1-V6): P and QRS durations, PR and QT intervals,
P, Q, R, S and T amplitudes and the ST level from J to J+80 ms. The standard does not publish the
exact shape ("first and second degree polynomials and sinusoidal"; flat R and S peaks of 4 to
8 ms). What the standard leaves open (T-wave onset and how the ST level returns to zero) is
treated as a parameter and swept in phase2.py.

Note: list HH.4.1 of the standard calls CAL20110 an "elevation" and CAL20160 a "depression",
but its reference-value tables and the naming scheme (7th digit: 1 = -200 uV, 6 = +200 uV)
say the opposite. The Q-wave pair CAL20210/CAL20260 has the same swap. The tables are followed here.

Units: s, mV.
"""
import numpy as np

# name: (P duration, PR, QRS lobes [(amplitude, duration)], QT, T amplitude, ST, heart rate bpm)
CAL = {
    "CAL20000": (0.116, 0.178, [(2.0, 0.050), (-2.0, 0.050)], 0.398, 0.400, 0.0, 60),
    "CAL20002": (0.076, 0.128, [(2.0, 0.050), (-2.0, 0.050)], 0.328, 0.399, 0.0, 120),
    "CAL20100": (0.116, 0.178, [(2.0, 0.056)], 0.354, 0.400, 0.0, 60),
    "CAL20110": (0.116, 0.178, [(2.0, 0.056)], 0.354, 0.400, -0.2, 60),
    "CAL20160": (0.116, 0.178, [(2.0, 0.056)], 0.354, 0.400, +0.2, 60),
    "CAL20200": (0.116, 0.178, [(-2.0, 0.056)], 0.354, 0.400, 0.0, 60),
    "CAL20500": (0.116, 0.178, [(2.0, 0.018), (-2.0, 0.018)], 0.334, 0.400, 0.0, 60),
}
ROUTE = list(CAL)                       # the seven ECGs of 201.12.4.107.1.2
P_AMP, FLAT = 0.150, 0.006              # P amplitude; flat top of the R/S peaks (4-8 ms)


def _halfsine(t, t0, w, amp):
    u = (t - t0) / w
    return np.where((u >= 0) & (u <= 1), amp * np.sin(np.pi * np.clip(u, 0, 1)), 0.0)


def _lobe(t, t0, w, amp):
    """QRS lobe: raised-cosine edges and a flat top of FLAT s at the peak."""
    r = (w - FLAT) / 2
    u = t - t0
    up = 0.5 * (1 - np.cos(np.pi * np.clip(u / r, 0, 1)))
    down = 0.5 * (1 - np.cos(np.pi * np.clip((w - u) / r, 0, 1)))
    return np.where((u >= 0) & (u <= w), amp * np.minimum(up, down), 0.0)


def cal_beat(t, name, t_frac=0.6, st_return="ramp"):
    """One cycle with the P-wave onset at t = 0.
    t_frac: T-wave duration as a fraction of (QT - QRS); the T wave ends at QRS onset + QT.
    st_return: 'ramp' (the ST level returns to 0 linearly during the T wave) or 'half'
    (it returns to 0 during the first half of the T wave)."""
    pdur, pr, lobes, qt, tamp, st, hr = CAL[name]
    on = pr
    d = sum(w for _, w in lobes)
    x = _halfsine(t, 0.0, pdur, P_AMP)
    t0 = on
    for amp, w in lobes:
        x = x + _lobe(t, t0, w, amp)
        t0 += w
    t_end = on + qt
    t_on = t_end - t_frac * (qt - d)
    x = x + _halfsine(t, t_on, t_end - t_on, tamp)
    if st:
        j = on + d
        rise = np.clip((t - (j - 0.008)) / 0.008, 0, 1)          # the QRS ends at the ST level
        rise = rise * rise * (3 - 2 * rise)
        span = (t_end - t_on) * (1.0 if st_return == "ramp" else 0.5)
        fall = np.clip(1 - (t - t_on) / span, 0, 1)
        x = x + st * np.where(t < t_on, rise, fall)
    return x


def cal_signal(name, fs, dur=20.0, **kw):
    """Periodic signal of `dur` s. Returns (t, x, QRS onsets, d)."""
    pdur, pr, lobes, qt, tamp, st, hr = CAL[name]
    rr = 60.0 / hr
    t = np.arange(int(dur * fs)) / fs
    starts = np.arange(0.0, dur, rr)
    x = np.zeros_like(t)
    for s0 in starts:
        m = (t >= s0) & (t < s0 + rr)
        x[m] = cal_beat(t[m] - s0, name, **kw)
    return t, x, starts + pr, sum(w for _, w in lobes)


OVS_POST = 0.080          # s, window after the J point in which overshoot is measured


def evaluate(op, fs, names=ROUTE, dur=20.0, **kw):
    """Route 201.12.4.107.1.2 applied to an operator op(x, onsets).
    Criteria: ST at J+20..J+80 within +-25 uV of the reference; ST slope <= 0.05 mV/s;
    R and S within +-5 %; overshoot noise before and after the main deflection below 25 uV peak.
    The last one is implemented as the peak of |(y - PR(y)) - (x - PR(x))| over the PR segment
    (end of P to QRS onset) and over [J, J + 80 ms] (not beyond the T-wave onset), that is, the
    deviation of the output from the CAL signal on both sides of the QRS.
    Returns a dict per signal and the overall verdict."""
    out, ok_all = {}, True
    t_frac = kw.get("t_frac", 0.6)
    for name in names:
        t, x, onsets, d = cal_signal(name, fs, dur, **kw)
        pdur, pr, _, qt, _, st_ref, _ = CAL[name]
        y = op(x, onsets)
        beats = [o for o in onsets if dur / 2 < o < dur - 1.0]
        st_err, slope, rs_dev, ovs = 0.0, 0.0, 0.0, 0.0
        for o in beats:
            i0, i1 = int(round((o - 0.060) * fs)), int(round((o - 0.020) * fs))
            ref = y[i0:i1].mean()
            dev = (y - ref) - (x - x[i0:i1].mean())
            t_on = o + qt - t_frac * (qt - d)
            pre = slice(int(round((o - pr + pdur) * fs)), int(round(o * fs)))
            post = slice(int(round((o + d) * fs)), int(round(min(o + d + OVS_POST, t_on) * fs)) + 1)
            ovs = max(ovs, np.abs(dev[pre]).max(), np.abs(dev[post]).max())
            st = [y[int(round((o + d + dl) * fs))] - ref for dl in (0.020, 0.040, 0.060, 0.080)]
            st_err = max(st_err, np.max(np.abs(np.array(st) - st_ref)))
            seg = np.arange(int(round((o + d + 0.020) * fs)), int(round((o + d + 0.080) * fs)) + 1)
            slope = max(slope, abs(np.polyfit(seg / fs, y[seg], 1)[0]))
            q = slice(int(round(o * fs)), int(round((o + d) * fs)) + 1)
            for amp, _ in CAL[name][2]:
                pk = (y[q] - ref).max() if amp > 0 else (y[q] - ref).min()
                rs_dev = max(rs_dev, abs(pk / amp - 1))
        ok = st_err <= 0.025 and slope <= 0.05 and rs_dev <= 0.05 and ovs < 0.025
        out[name] = dict(st_err=st_err, slope=slope, rs_dev=rs_dev, ovs=ovs, ok=ok)
        ok_all &= ok
    return out, ok_all
