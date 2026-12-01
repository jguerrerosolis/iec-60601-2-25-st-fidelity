"""Phase 4: Proposition 4 (cubic spline through PR knots) and empirical check of the assumption of
Proposition 3 with the detectors of this project.

1. Proposition 4 (i): with knots on isoelectric segments, the ST error relative to the drift-free ECG
   is bounded by ||b''|| [2 theta (h - theta) + 2 (20 ms + delta_t) h + w^2 / 12].
2. Proposition 4 (ii)-(iii): with a contaminated knot (premature ventricular complex, PVC) the error is
   linear in the contamination eta and does not depend on b''; if the knot is lost, h becomes the sum of
   the two intervals.
3. Detectors (WFDB xqrs and the spatial-velocity detector of ptbxl_eval.fiducials) on the test signals
   of route 201.12.4.107.1.1, and verdict of the gated median with that real detector.

Text output (output_phase4.txt). Exits with a non-zero code if any check fails.
"""
import sys
import numpy as np
from scipy.interpolate import CubicSpline
from wfdb import processing
import ecgst as E
import nonlinear as N
import ptbxl_eval as P

FS = 500.0
KNOT, WIN = -0.040, 0.020          # knot 40 ms before the QRS onset, mean over 20 ms
fails = []


def check(name, ok, detail=""):
    print(f"  [{'OK' if ok else 'FAIL'}] {name}  {detail}")
    if not ok:
        fails.append(name)


def prop4_bound(b2, rr, d, delta, dt, w=WIN):
    """Bound of Proposition 4 (i) for one beat, worst case over the knot position."""
    h = rr + 2 * dt
    th = np.linspace(d + delta - KNOT - dt, d + delta - KNOT + dt, 201)
    return b2 * (2 * np.max(th * (h - th)) + 2 * (0.020 + dt) * h + w * w / 12)


# =============================================================================
print("== 1. Proposition 4 (i): PR spline with drift, isoelectric knots ==")
print("  drift b(t) = A sin(2 pi f t + phi) (+ second component); error = ST(x - s) - ST(drift-free ECG)")
print(f"  {'HR':>4s} {'f (Hz)':>7s} {'A (mV)':>7s} {'dt (ms)':>8s} {'||b2||':>7s} {'max|err|':>9s} {'bound':>8s} {'err/bound':>9s}  (uV)")
ratio, rows = [], 0
for hr in (40, 60, 80, 100, 120, 150):
    rr = 60.0 / hr
    t, ecg, on = E.train_hr(FS, rr=rr, dur=30.0, **E.NORMAL)
    d = E.NORMAL["d"]
    for f, A in ((0.1, 1.0), (0.25, 0.5), (0.4, 0.3), (0.6, 0.15)):
        for dt in (0.0, 0.010, 0.020):
            for comp in (False, True):
                b = A * np.sin(2 * np.pi * f * t + 0.7)
                b2 = A * (2 * np.pi * f) ** 2
                if comp:                       # second, slower component (respiration + movement)
                    b = b + 0.5 * A * np.sin(2 * np.pi * 0.37 * f * t + 2.1)
                    b2 = A * (2 * np.pi * f) ** 2 + 0.5 * A * (2 * np.pi * 0.37 * f) ** 2
                y = N.op_spline(FS, jitter=dt, seed=hr)(ecg + b, on)
                bs = [o for o in on if 5.0 < o < 25.0]
                err = np.array([E.st_level(y, FS, o, d, 0.060) - E.st_level(ecg, FS, o, d, 0.060) for o in bs])
                B = prop4_bound(b2, rr, d, 0.060, dt)
                ratio.append(np.max(np.abs(err)) / B)
                rows += 1
                if not comp and dt in (0.0, 0.020) and f in (0.1, 0.4):
                    print(f"  {hr:4d} {f:7.2f} {A:7.2f} {dt * 1e3:8.0f} {b2:7.2f} {np.max(np.abs(err)) * 1e3:9.1f} "
                          f"{B * 1e3:8.1f} {ratio[-1]:9.3f}")
print(f"  {rows} configurations; error/bound ratio: maximum {max(ratio):.3f}, median {np.median(ratio):.3f}")
check("Proposition 4 (i): the error never exceeds the bound", max(ratio) <= 1.0)

# =============================================================================
print("\n== 2. Proposition 4 (ii)-(iii): premature ventricular complex (PVC) ==")


def pvc_train(rr=1.0, coupling=0.42, n=24, every=4, d_pvc=0.14):
    """Sinus rhythm with one PVC every `every` beats: premature (coupling `coupling` s), no P wave,
    wide QRS and discordant T wave, with a full compensatory pause."""
    t = np.arange(int((n * rr + 1.0) * FS)) / FS
    x = np.zeros_like(t)
    onsets, kinds = [], []
    for k in range(n):
        o = 0.5 + rr * k
        m = (t > o - 0.3) & (t < o + rr)
        if k % every == every - 1:     # the sinus beat is replaced by an early PVC
            o = 0.5 + rr * (k - 1) + coupling
            m = (t > o - 0.05) & (t < o + rr)
            x[m] += E.beat_hr(t[m] - o, rr=rr, d=d_pvc, lobes=((1.6, 0.0, 0.6), (-0.6, 0.6, 0.4)),
                              p_amp=0.0, t_amp=-0.35, st=-0.10)
            kinds.append("V")
        else:
            x[m] += E.beat_hr(t[m] - o, rr=rr, **E.NORMAL)
            kinds.append("N")
        onsets.append(o)
    return t, x, np.array(onsets), np.array(kinds)


def cardinal(tk, j, t):
    v = np.zeros(len(tk)); v[j] = 1.0
    return CubicSpline(tk, v, bc_type="natural")(np.clip(t, tk[0], tk[-1]))


d = E.NORMAL["d"]
print("  no drift: all the error comes from the PVC knot (eta = mean of the ECG over its window)")
print(f"  {'coupl. (s)':>10s} {'eta (uV)':>9s} {'c before':>8s} {'c after':>9s} {'err before':>10s} {'err after':>12s} {'pred-meas.':>12s}")
worst_pvc, lin_err = 0.0, 0.0
for cpl in (0.36, 0.40, 0.44, 0.50, 0.60):
    t, x, on, kd = pvc_train(coupling=cpl)
    y = N.op_spline(FS)(x, on)
    tk = on + KNOT
    vk = np.array([x[int((k - WIN / 2) * FS):int((k + WIN / 2) * FS)].mean() for k in tk])
    jv = [j for j in range(4, len(on) - 4) if kd[j] == "V"][0]
    eta = vk[jv]
    out = []
    for jn in (jv - 1, jv + 1):        # sinus beats next to the PVC
        o = on[jn]
        err = E.st_level(y, FS, o, d, 0.060) - E.st_level(x, FS, o, d, 0.060)
        # linear prediction: sum of eta_k c_k over all contaminated knots (only the PVC ones)
        pred = 0.0
        for k in np.where(kd == "V")[0]:
            L = cardinal(tk, k, t)
            c = L[int(round((o + d + 0.060) * FS))] - L[int(round((o - 0.060) * FS)):int(round((o - 0.020) * FS))].mean()
            pred -= vk[k] * c
            if k == jv:
                out.append(c)
        out.append(err)
        lin_err = max(lin_err, abs(pred - err))
        worst_pvc = max(worst_pvc, abs(err))
    print(f"  {cpl:10.2f} {eta * 1e3:9.1f} {out[0]:8.3f} {out[2]:9.3f} {out[1] * 1e3:10.1f} {out[3] * 1e3:12.1f} {lin_err * 1e6:9.2f} nV")
check("Proposition 4 (ii): the error is exactly -sum eta_k c_k (linearity, < 1 uV)", lin_err < 1e-3,
      f"{lin_err * 1e6:.1f} nV")

# (iii) undetected PVC: its knot is lost and the knot interval doubles
print("\n  (iii) undetected PVC (no knot) with 0.25 Hz, 0.5 mV drift:")
t, x, on, kd = pvc_train(coupling=0.50)
b = 0.5 * np.sin(2 * np.pi * 0.25 * t + 0.7); b2 = 0.5 * (2 * np.pi * 0.25) ** 2
for lab, keep in (("PVC detected", np.ones(len(on), bool)), ("PVC missed", kd == "N")):
    y = N.op_spline(FS)(x + b, on[keep])
    errs = []
    for jn in [j for j in range(4, len(on) - 4) if kd[j] == "N" and kd[j + 1] == "V"]:
        o = on[jn]
        errs.append(E.st_level(y, FS, o, d, 0.060) - (E.st_level(x, FS, o, d, 0.060)))
    h = 2.0 if lab == "PVC missed" else 1.0
    B = prop4_bound(b2, h, d, 0.060, 0.0)
    print(f"    {lab:14s}: largest error in the beat before the PVC {np.max(np.abs(errs)) * 1e3:6.1f} uV; "
          f"bound with h = {h:.0f} RR: {B * 1e3:6.1f} uV")
    if lab == "PVC missed":
        check("Proposition 4 (iii): without the PVC knot, the error satisfies the bound with h = 2 RR",
              np.max(np.abs(errs)) <= B)

# =============================================================================
print("\n== 3. Assumption of Proposition 3: detectors on the test signals of 201.12.4.107.1.1 ==")
SEG = 10.0      # the detectors of this project work on 10 s segments, like the PTB-XL records


def detect(x):
    """QRS onsets (s) found by the detector of this project (ptbxl_eval.fiducials, four identical
    leads) on consecutive 10 s segments."""
    n = int(SEG * FS)
    ons = []
    for i0 in range(0, len(x) - n + 1, n):
        X = np.repeat(x[i0:i0 + n, None], 4, axis=1)
        ons += [(i0 + o) / FS for o, _ in P.fiducials(X)]
    return np.array(ons)


def signals():
    t = np.arange(int(SEG * FS)) / FS
    for f in (0.67, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 40.0):
        yield f"A: sine {f:g} Hz, 1 mV p-p", 0.5 * np.sin(2 * np.pi * f * t)
    for base in (0.020, 0.200):
        ph = np.mod(t, 1.0)
        yield f"E: triangle {base * 1e3:.0f} ms, 1 Hz", 1.5 * np.clip(1 - np.abs(ph - 0.5) / (base / 2), 0, None)
    yield "pulse 3 mV x 100 ms", np.where((t >= 4.0) & (t < 4.1), 3.0, 0.0)


print(f"  {'signal':30s} {'xqrs':>6s} {'vel. peaks':>11s} {'final beats':>16s}")
trig = {}
for name, x in signals():
    nx = len(processing.xqrs_detect(sig=x, fs=FS, verbose=False))
    b_, a_ = P.signal.butter(2, [1.0, 40.0], "bandpass", fs=FS)
    F = P.signal.filtfilt(b_, a_, np.repeat(x[:, None], 4, axis=1), axis=0)
    v = np.convolve(np.sum(np.abs(np.gradient(F, axis=0)), axis=1) * FS, np.ones(5) / 5, mode="same")
    nv = len(P.signal.find_peaks(v, height=0.35 * np.percentile(v, 99), distance=int(0.3 * FS))[0])
    nf = len(P.fiducials(np.repeat(x[:, None], 4, axis=1)))
    trig[name] = nf
    print(f"  {name:30s} {nx:6d} {nv:11d} {nf:16d}")
n_trig = sum(v >= 2 for v in trig.values())
print(f"  signals on which the full detector returns >= 2 beats (the gated median acts): "
      f"{n_trig} of {len(trig)}: {[k for k, v in trig.items() if v >= 2]}")

med_det = lambda x, onsets=None: N.op_gated(N.op_median(FS))(x, detect(x))
A_r, A_ok = E.test_A(med_det, FS)
E_r, E_ok = E.test_E(med_det, FS)
dsp, slp, imp_ok = E.iec_impulse_test(med_det, FS, t0=4.0, dur=20.0)
print(f"  gated median with the real detector: A {A_r:.3f} ({'pass' if A_ok else 'fail'}), "
      f"E {E_r:.3f} ({'pass' if E_ok else 'fail'}), impulse {dsp * 1e3:.0f} uV / {slp:.3f} mV/s "
      f"({'pass' if imp_ok else 'fail'})")
check("the detector does not fire on the pulse (the gated median passes the impulse test)", imp_ok)
check("verdict of the gated median with the real detector consistent with the observed triggers",
      A_ok == (not any(trig[k] >= 2 for k in trig if k.startswith("A:"))))

print("\n" + ("ALL OK" if not fails else f"FAILURES: {fails}"))
sys.exit(1 if fails else 0)
