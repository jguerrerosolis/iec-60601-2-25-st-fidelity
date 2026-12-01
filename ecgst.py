"""Shared tools: synthetic beats, ST measurement, the IEC 60601-2-25 impulse test
(201.12.4.107.1.1.2), baseline-removal operators, the LTI bound of Theorem 1 and its exact
worst case by linear programming, and the bound of Corollary 3 for zero-phase filters.

Units: time in s, voltage in mV.
"""
import numpy as np
from scipy import signal, sparse
from scipy.ndimage import median_filter
from scipy.optimize import linprog

# ----------------------------------------------------------------------------
# Impulse test (assumption H_IEC)
# ----------------------------------------------------------------------------
A_IEC = 3.0      # mV, pulse amplitude
T_IEC = 0.100    # s, pulse duration (area 0.3 mV s)
EPS_IEC = 0.1    # mV, largest displacement outside the pulse
SIG_IEC = 0.30   # mV/s, largest slope after the end of the pulse
GUARD = 0.005    # s, samples excluded next to the edges (discontinuity of the input)


def iec_impulse_test(op, fs, t0=4.0, dur=16.0):
    """Apply the normative pulse to `op` (function x -> y) and return
    (largest displacement outside [t0, t0+T], largest slope after t0+T, passes)."""
    t = np.arange(int(dur * fs)) / fs
    x = np.where((t >= t0) & (t < t0 + T_IEC), A_IEC, 0.0)
    y = op(x)
    outside = (t < t0 - GUARD) | (t >= t0 + T_IEC + GUARD)
    after = t >= t0 + T_IEC + GUARD
    disp = np.max(np.abs(y[outside]))
    slope = np.max(np.abs(np.gradient(y, 1 / fs)[after]))
    return disp, slope, (disp <= EPS_IEC) and (slope <= SIG_IEC)


# ----------------------------------------------------------------------------
# Synthetic beat with compactly supported waves (raised-cosine lobes)
# ----------------------------------------------------------------------------
def hann_lobe(t, t0, w, amp):
    u = (t - t0) / w
    return np.where((u >= 0) & (u <= 1), amp * 0.5 * (1 - np.cos(2 * np.pi * u)), 0.0)


def smoothstep(t, t0, w):
    u = np.clip((t - t0) / w, 0, 1)
    return u * u * (3 - 2 * u)


def beat(t, d=0.09, lobes=((1.0, 0.0, 1.0),), st=0.0, p=0.15, tw=0.3):
    """One beat with the QRS onset at t = 0 and the J point at t = d.
    lobes: (amplitude mV, start/d, width/d) of each QRS lobe (support in [0, d]).
    st: ST level from J (10 ms ramp) to the end of the T wave.
    p, tw: P and T amplitudes (0 for a QRS-only beat)."""
    x = hann_lobe(t, -0.20, 0.10, p)
    for amp, s0, w in lobes:
        x = x + hann_lobe(t, s0 * d, w * d, amp)
    x = x + hann_lobe(t, d + 0.10, 0.20, tw)
    if st:
        x = x + st * (smoothstep(t, d, 0.010) - smoothstep(t, d + 0.30, 0.04))
    return x


def train(fs, rr=1.0, n=12, **kw):
    """Train of n beats; returns (t, x, onsets)."""
    t = np.arange(int((n * rr + 2.0) * fs)) / fs
    onsets = 1.0 + rr * np.arange(n)
    x = sum(beat(t - o, **kw) for o in onsets)
    return t, x, onsets


def st_level(y, fs, onset, d, delta):
    """ST(delta) = y(J + delta) - mean of y over the PR segment [onset-60 ms, onset-20 ms]."""
    i0, i1 = int(round((onset - 0.060) * fs)), int(round((onset - 0.020) * fs))
    ref = y[i0:i1].mean()
    return y[int(round((onset + d + delta) * fs))] - ref


# ----------------------------------------------------------------------------
# Baseline-removal operators
# ----------------------------------------------------------------------------
def op_butter(fc, fs, order=1, zero_phase=False):
    b, a = signal.butter(order, fc, "highpass", fs=fs)
    return (lambda x: signal.filtfilt(b, a, x)) if zero_phase else (lambda x: signal.lfilter(b, a, x))


def op_median_cascade(fs, w1=0.200, w2=0.600):
    """Baseline from two cascaded medians (200 ms and 600 ms), subtracted from the signal."""
    n1, n2 = int(w1 * fs) | 1, int(w2 * fs) | 1
    return lambda x: x - median_filter(median_filter(x, n1, mode="nearest"), n2, mode="nearest")


# ----------------------------------------------------------------------------
# Theorem 1: closed-form bound and exact worst case (LP) for h = delta - g, g >= 0 non-increasing
# ----------------------------------------------------------------------------
def g_bar(s):
    """Pointwise bound on g(s) for every admissible g: eps/(aT) + (sig/a)(1 - s/T)^+."""
    return EPS_IEC / (A_IEC * T_IEC) + SIG_IEC / A_IEC * max(0.0, 1 - s / T_IEC)


def g_bar_v(s):
    """Vectorised g_bar (s >= 0)."""
    s = np.asarray(s, dtype=float)
    return EPS_IEC / (A_IEC * T_IEC) + SIG_IEC / A_IEC * np.clip(1 - s / T_IEC, 0, None)


def qrs_moments(q, fs):
    Q = np.cumsum(q) / fs
    return Q[-1], np.sum(np.abs(q)) / fs, np.max(np.abs(Q))   # A_q, ||q||_1, ||Q||_inf


def thm1_bound(q, fs, delta, sym=False, pr_near=0.020):
    """Theorem 1 (causal): |D| <= gbar(delta)|A_q| + ceil(d/T)(sig/a)||Q||_inf.
    sym=True: bound for an even g obtained by bounding the ST point and the PR reference separately
    (the same bound evaluated at pr_near from the QRS is added). Kept only for comparison with the
    tighter bound of Corollary 3 (cor3_bound)."""
    A, _, Qinf = qrs_moments(q, fs)
    d = len(q) / fs
    corr = np.ceil(d / T_IEC - 1e-9) * SIG_IEC / A_IEC * Qinf
    b = g_bar(delta) * abs(A) + corr
    return b + (g_bar(pr_near) * abs(A) + corr if sym else 0.0)


def cor3_W(q, fs, delta, w_pr=(0.020, 0.060), step=2e-4):
    """Function W(r) of Corollary 3 (even g): D = -int W(r) dmu(r), with mu = -dg on (0, inf).
    W(r) = A_q - Q(t_ST - r) - mean_{u in [20, 60] ms} Q(r - u), with Q(x) = 0 for x <= 0 and A_q for x >= d.
    Returns (r, W) on a fine grid over its support [20 ms, d + max(delta, 60 ms)]."""
    d = len(q) / fs
    tq = np.arange(len(q) + 1) / fs
    Qs = np.r_[0.0, np.cumsum(q) / fs]
    A = Qs[-1]

    def Qf(x):
        return np.interp(x, tq, Qs, left=0.0, right=A)
    r = np.arange(w_pr[0], d + max(delta, w_pr[1]) + step / 2, step)
    u = np.linspace(w_pr[0], w_pr[1], 81)
    return r, A - Qf(d + delta - r) - Qf(r[:, None] - u[None, :]).mean(axis=1)


def cor3_bound(q, fs, delta, offsets=20):
    """Corollary 3 (even g, non-increasing on (0, inf), passes H_IEC):
    |D| <= (sig/a) * sum_k max_{r in I_k} |W(r)|, with I_k consecutive windows of length T covering
    the support of W. Any partition is valid; the best of `offsets` shifts is taken."""
    r, W = cor3_W(q, fs, delta)
    best = np.inf
    for off in np.arange(offsets) * T_IEC / offsets:
        k = np.floor((r - r[0] + off) / T_IEC).astype(int)
        best = min(best, sum(np.abs(W[k == i]).max() for i in np.unique(k)))
    return SIG_IEC / A_IEC * best


def _lp_constraints(n, m, dt, sym):
    I = sparse.identity(n, format="csr")
    mono = I[1:] - I[:-1]                                    # g_{k+1} - g_k <= 0
    drop = I[:-m] - I[m:]                                    # g_k - g_{k+m} <= sig/a
    win = sparse.csr_matrix((np.full(m, dt), (np.zeros(m), np.arange(m))), shape=(1, n))
    A_ub = sparse.vstack([mono, drop, win])
    b_ub = np.r_[np.zeros(n - 1), np.full(n - m, SIG_IEC / A_IEC), EPS_IEC / A_IEC]
    A_eq = sparse.csr_matrix(np.full((1, n), dt * (2 if sym else 1)))   # int g = 1
    return A_ub, b_ub, A_eq, [1.0]


def _lp_max(w, A_ub, b_ub, A_eq, b_eq):
    best = 0.0
    for sgn in (1, -1):
        r = linprog(-sgn * w, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs")
        assert r.status == 0, r.message
        best = max(best, -r.fun)
    return best


def lp_weights(q, fs, delta, n, dt, sym, w_pr=(-0.060, -0.020)):
    """Weights w_k such that D = -sum_k g_k w_k, with g constant on [k dt, (k+1) dt):
    w = [contribution at t_ST] - [mean over W_PR]. Causal: only arguments >= 0; even: |argument|."""
    d = len(q) / fs
    tau = (np.arange(len(q)) + 0.5) / fs
    wq = q / fs

    def at(t):
        u = t - tau
        if sym:
            u = np.abs(u)
        ok = (u >= 0) & (u < n * dt)
        w = np.zeros(n)
        np.add.at(w, (u[ok] / dt).astype(int), wq[ok])
        return w
    tpr = np.arange(w_pr[0], w_pr[1], dt)
    return at(d + delta) - np.mean([at(t) for t in tpr], axis=0)


def lp_worst(q, fs, delta, sym=False, horizon=8.0, dt=1e-3):
    """Exact worst |D| over class M (causal) or its even version (sym) that passes H_IEC."""
    n, m = int(horizon / dt), int(round(T_IEC / dt))
    return _lp_max(lp_weights(q, fs, delta, n, dt, sym), *_lp_constraints(n, m, dt, sym))


def lp_sup_g(s, horizon=8.0, dt=1e-3):
    """sup g(s) over class M that passes H_IEC (check of Lemma 1, without quadrature)."""
    n, m = int(horizon / dt), int(round(T_IEC / dt))
    w = np.zeros(n); w[min(int(s / dt), n - 1)] = 1.0
    A_ub, b_ub, A_eq, b_eq = _lp_constraints(n, m, dt, False)
    r = linprog(-w, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs")
    assert r.status == 0, r.message
    return -r.fun


def cor4_bound(fs, rr, d, lobes, delta, st=0.0, **kw):
    """Corollary 4 (periodic train, g in causal M):
    |D| <= Theorem 1 + |s0| eps/a + int |P| gbar(t_a - tau) + int |x_beat| gbar(RR + t_a - tau),
    with t_a = -60 ms (start of W_PR). Requires the previous beat to end before t_a."""
    t = np.arange(int(-0.3 * fs), int(rr * fs)) / fs
    xb = beat_hr(t, rr=rr, d=d, lobes=lobes, st=st, **kw)
    q = beat_hr(t, rr=rr, d=d, lobes=lobes, st=0.0, p_amp=0.0, t_amp=0.0)[(t >= 0) & (t < d)]
    pw = beat_hr(t, rr=rr, d=d, lobes=(), st=0.0, t_amp=0.0, p_amp=kw.get("p_amp", 0.15))
    ta = -0.060
    past = np.sum(np.abs(xb) * g_bar_v(np.clip(rr + ta - t, 0, None))) / fs
    pcur = np.sum(np.abs(pw) * g_bar_v(np.clip(ta - t, 0, None)) * (t <= ta)) / fs
    return thm1_bound(q, fs, delta) + abs(st) * EPS_IEC / A_IEC + pcur + past


# ----------------------------------------------------------------------------
# Beat with a rate-dependent QT interval
# ----------------------------------------------------------------------------
NORMAL = dict(d=0.09, lobes=((-0.1, 0.0, 0.2), (1.5, 0.15, 0.55), (-0.3, 0.65, 0.35)))


def beat_hr(t, rr=1.0, d=0.09, lobes=NORMAL["lobes"], st=0.0, t_amp=0.3, stt=1.0, p_amp=0.15, qtc=0.40):
    """Beat with the QRS onset at t = 0. QT = stt * qtc * sqrt(RR) (Bazett).
    P wave in [-180, -80] ms; ST at level st from J to the T-wave onset (midway between J and the
    end of T), returning linearly to 0 during the T wave."""
    qt = max(stt * qtc * np.sqrt(rr), d + 0.12)
    t_on, t_end = d + 0.5 * (qt - d), qt
    x = hann_lobe(t, -0.18, 0.10, p_amp)
    for amp, s0, w in lobes:
        x = x + hann_lobe(t, s0 * d, w * d, amp)
    x = x + hann_lobe(t, t_on, t_end - t_on, t_amp)
    if st:
        lev = np.where(t < t_on, smoothstep(t, d - 0.010, 0.010),
                       np.clip(1 - (t - t_on) / (t_end - t_on), 0, 1))
        x = x + st * lev
    return x


def train_hr(fs, rr=1.0, n=None, dur=20.0, **kw):
    """Beat train built with beat_hr; returns (t, x, onsets)."""
    n = n or int(dur / rr)
    t = np.arange(int((n * rr + 1.0) * fs)) / fs
    onsets = 0.5 + rr * np.arange(n)
    x = np.zeros_like(t)
    for o in onsets:
        m = (t > o - 0.3) & (t < o + rr)
        x[m] += beat_hr(t[m] - o, rr=rr, **kw)
    return t, x, onsets


# ----------------------------------------------------------------------------
# Tests of table 201.107 (also valid for nonlinear operators)
# ----------------------------------------------------------------------------
def _pp(y, fs, f, settle):
    seg = y[int(settle * fs):]
    return seg.max() - seg.min()


def test_A(op, fs, freqs=(0.67, 1.0, 2.0, 5.0, 20.0, 30.0, 40.0)):
    """Test A: 1 mV peak-to-peak from 0.67 to 40 Hz, within +-10 % of the response at 10 Hz.
    Returns (worst ratio, passes)."""
    def gain(f):
        dur = max(30.0, 20 / f)
        t = np.arange(int(dur * fs)) / fs
        y = op(0.5 * np.sin(2 * np.pi * f * t))
        return _pp(y[: int((dur - 2.0) * fs)], fs, f, dur / 2)
    g10 = gain(10.0)
    r = np.array([gain(f) / g10 for f in freqs])
    worst = r[np.argmax(np.abs(r - 1))]
    return worst, bool(np.all((r >= 0.9) & (r <= 1.1)))


E_TOL = 0.005    # measurement resolution allowed on the +0 % limit of test E


def test_E(op, fs, dur=20.0):
    """Test E: 1.5 mV triangle, 20 ms base, 1 Hz; amplitude relative to that of the 200 ms
    triangle between -10 % and +0 %. Returns (ratio, passes)."""
    t = np.arange(int(dur * fs)) / fs

    def amp(base):
        ph = np.mod(t, 1.0)
        x = 1.5 * np.clip(1 - np.abs(ph - 0.5) / (base / 2), 0, None)
        y = op(x)
        sl = slice(int(dur / 2 * fs), int((dur - 2) * fs))
        return y[sl].max() - np.median(y[sl])
    r = amp(0.020) / amp(0.200)
    return r, bool(0.9 <= r <= 1.0 + E_TOL)


# ----------------------------------------------------------------------------
# Second-order all-pass section (non-monotone LTI counterexample)
# ----------------------------------------------------------------------------
def op_allpass(fs, f0, r, base=None):
    """y = A(z) base(x), with A(z) an all-pass section with poles r e^{+-j 2 pi f0/fs} (|A| = 1)."""
    th = 2 * np.pi * f0 / fs
    a = [1.0, -2 * r * np.cos(th), r * r]
    b = a[::-1]
    base = base or (lambda x: x)
    return lambda x: signal.lfilter(b, a, base(x))
