"""Phase 2: LTI extensions (Corollaries 3 and 4), non-monotone LTI counterexample, calibration-ECG
route (201.12.4.107.1.2), conformance matrix and ST vulnerability maps.

Text output (output_phase2.txt) and figures in figs/. Exits with a non-zero code if any check fails.
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import ecgst as E
import cal_ecg as C
import nonlinear as N

FS, FS_LP = 500.0, 1000.0
a, T, eps, sig = E.A_IEC, E.T_IEC, E.EPS_IEC, E.SIG_IEC
fails = []
os.makedirs("figs", exist_ok=True)


def check(name, ok, detail=""):
    print(f"  [{'OK' if ok else 'FAIL'}] {name}  {detail}")
    if not ok:
        fails.append(name)


def mk(f):
    return lambda x, onsets=None: f(x)


MORPHS = {
    "normal qR, 90 ms": dict(d=0.09, lobes=((-0.1, 0.0, 0.2), (1.5, 0.15, 0.55), (-0.3, 0.65, 0.35))),
    "biphasic RS, 100 ms": dict(d=0.10, lobes=((1.5, 0.0, 0.5), (-1.5, 0.5, 0.5))),
    "LBBB-like R, 160 ms": dict(d=0.16, lobes=((2.5, 0.0, 1.0),)),
}

# =============================================================================
print("== 1. Corollary 3: even (zero-phase) kernel, g(-t) = g(t), non-increasing on (0, inf) ==")
fc_sym = -np.log(1 - 2 * eps / a) / (2 * np.pi * T)          # forward-backward 1st-order high-pass at the limit
op_sym = mk(E.op_butter(fc_sym * 0.999, FS_LP, zero_phase=True))
disp, slope, ok = E.iec_impulse_test(op_sym, FS_LP)
print(f"  forward-backward 1st-order high-pass, fc = {fc_sym:.4f} Hz: displ. {disp * 1e3:.1f} uV, "
      f"slope {slope:.3f} mV/s -> {'pass' if ok else 'fail'}")
check("the reference even filter passes the impulse test", ok)
print("  C3 bound = (sig/a) sum_k max_{I_k} |W| (measure -dg on windows of length T); 'separate' = bound")
print("  that treats the ST point and the PR reference separately")
print(f"  {'QRS':22s} {'delta':>6s}   {'C3 bound':>8s} {'even LP':>8s} {'real':>8s} {'C3/LP':>6s} {'separate':>9s}  (uV)")
MORPHS_C3 = dict(MORPHS, **{"R 200 ms, 3.5 mV": dict(d=0.20, lobes=((3.5, 0.0, 1.0),))})
ratios = []
for name, kw in MORPHS_C3.items():
    d = kw["d"]
    q = E.beat(np.arange(int(round(d * FS_LP))) / FS_LP, p=0.0, tw=0.0, **kw)
    t, x, on = E.train(FS_LP, n=1, p=0.0, tw=0.0, **kw)
    y = op_sym(x)
    for delta in (0.02, 0.06):
        B = E.cor3_bound(q, FS_LP, delta)
        B_old = E.thm1_bound(q, FS_LP, delta, sym=True)
        lp = E.lp_worst(q, FS_LP, delta, sym=True)
        real = abs(E.st_level(y, FS_LP, on[0], d, delta) - E.st_level(x, FS_LP, on[0], d, delta))
        ratios.append(B / lp)
        print(f"  {name:22s} {delta * 1e3:4.0f}ms   {B * 1e3:8.2f} {lp * 1e3:8.2f} {real * 1e3:8.2f} {B / lp:6.2f} {B_old * 1e3:9.1f}")
        check(f"C3 {name}, J+{delta * 1e3:.0f}: real <= LP <= bound", real <= lp * 1.02 + 1e-4 and lp <= B * 1.001)
check("the C3 bound is at most 2.5 times the exact worst case", max(ratios) <= 2.5, f"maximum {max(ratios):.2f}")

# =============================================================================
print("\n== 2. Corollary 4: periodic train with P, T and ST (causal high-pass at the test limit) ==")
fc_star = -np.log(1 - eps / a) / (2 * np.pi * T)
op_c = mk(E.op_butter(fc_star * 0.999, FS_LP))
print(f"  {'RR':>5s} {'ST':>6s}   {'real':>7s} {'C4 bound':>8s}  (uV, J+60)")
for rr in (0.6, 0.8, 1.0, 1.5):
    for st in (0.0, 0.2, -0.2):
        t, x, on = E.train_hr(FS_LP, rr=rr, dur=40.0, st=st, **E.NORMAL)
        y = op_c(x)
        d = E.NORMAL["d"]
        bs = [o for o in on if o > 20.0 and o < 38.0]
        real = max(abs(E.st_level(y, FS_LP, o, d, 0.06) - E.st_level(x, FS_LP, o, d, 0.06)) for o in bs)
        B = E.cor4_bound(FS_LP, rr, d, E.NORMAL["lobes"], 0.06, st=st)
        print(f"  {rr:4.1f}s {st * 1e3:+6.0f}   {real * 1e3:7.1f} {B * 1e3:8.1f}")
        check(f"C4 RR {rr}, ST {st * 1e3:+.0f}: real <= bound", real <= B)

# =============================================================================
print("\n== 3. Non-monotone kernels: all-pass section at the blind frequencies f0 = 10k Hz ==")
bw_max = np.sqrt(sig / (4 * np.pi ** 2 * a * T))
print(f"  Largest bandwidth estimated from the slope condition: sqrt(sig/(4 pi^2 a T)) = {bw_max:.3f} Hz")
base = E.op_butter(0.02, FS)
t, x, on = E.train_hr(FS, rr=1.0, dur=20.0, st=0.0, **E.NORMAL)
t2, x2, on2 = E.train_hr(FS, rr=0.97, dur=20.0, st=0.0, **E.NORMAL)
d = E.NORMAL["d"]


def st_err(op, x, on):
    y = op(x)
    return max(abs(E.st_level(y, FS, o, d, dl) - E.st_level(x, FS, o, d, dl))
               for o in on[10:18] for dl in (0.02, 0.04, 0.06, 0.08))


print(f"  {'f0':>4s} {'BW':>6s}   {'displ.':>9s} {'slope':>7s} {'impulse':>8s} {'ST err.':>8s}")
for f0 in (10, 20, 30, 40):
    for bw in (0.05, 0.10, 0.20):
        op = E.op_allpass(FS, f0, 1 - np.pi * bw / FS, base)
        dsp, slp, ok = E.iec_impulse_test(op, FS)
        print(f"  {f0:4d} {bw:6.2f}   {dsp * 1e3:7.1f}uV {slp:7.3f} {'pass' if ok else 'fail':>8s} {st_err(op, x, on) * 1e3:6.1f}uV")
ap = E.op_allpass(FS, 10, 1 - np.pi * 0.10 / FS, base)
A_r, A_ok = E.test_A(ap, FS)
E_r, E_ok = E.test_E(ap, FS)
dsp, slp, imp_ok = E.iec_impulse_test(ap, FS)
e1, e2 = st_err(ap, x, on), st_err(ap, x2, on2)
print(f"  Chosen: high-pass 0.02 Hz + all-pass 10 Hz, BW 0.10 Hz: A {A_r:.3f}, E {E_r:.3f}, impulse "
      f"{dsp * 1e3:.1f} uV / {slp:.3f} mV/s, ST error {e1 * 1e3:.0f} uV (RR 1.00 s) and {e2 * 1e3:.0f} uV (RR 0.97 s)")
check("non-monotone LTI counterexample: passes A, E and impulse and shifts the ST level by >= 100 uV",
      A_ok and E_ok and imp_ok and e1 >= 0.1)

# =============================================================================
print("\n== 4. Conformance matrix ==")


def tune_bw2(f3):   # forward-backward Butterworth 2 with overall -3 dB at f3
    return f3 * (np.sqrt(2) - 1) ** (1 / 4)


OPS = {
    "1st-order high-pass 0.05 Hz": (mk(E.op_butter(0.05, FS)), "LTI"),
    "1st-order high-pass 0.02 Hz": (mk(E.op_butter(0.02, FS)), "LTI"),
    "1st-order high-pass 0.5 Hz": (mk(E.op_butter(0.5, FS)), "LTI"),
    "zero-phase Butterworth-2 0.45 Hz": (mk(E.op_butter(tune_bw2(0.45), FS, order=2, zero_phase=True)), "LTI"),
    "all-pass 10 Hz (counterexample)": (mk(ap), "LTI"),
    "wavelet L9 (0.49 Hz)": (N.op_wavelet(FS, 9), "LPTV"),
    "wavelet L8 (0.98 Hz)": (N.op_wavelet(FS, 8), "LPTV"),
    "median 200/600": (N.op_median(FS), "NL"),
    "gated median 200/600": (N.op_gated(N.op_median(FS)), "NL"),
    "PR spline, exact fiducials": (N.op_spline(FS), "NL"),
    "PR spline, fiducials +-20 ms": (N.op_spline(FS, jitter=0.020), "NL"),
}
LABELS = {  # figure labels
    "gated median 200/600": "Beat-gated median 200/600 ms",
    "PR spline, fiducials +-20 ms": "PR-knot spline, fiducials ±20 ms",
    "wavelet L9 (0.49 Hz)": "Wavelet sym8, level 9 (0.49 Hz)",
    "zero-phase Butterworth-2 0.45 Hz": "Zero-phase Butterworth-2, 0.45 Hz",
    "all-pass 10 Hz (counterexample)": "All-pass 10 Hz (counterexample)",
    "1st-order high-pass 0.05 Hz": "First-order high-pass, 0.05 Hz",
}
VARIANTS = [dict(t_frac=f, st_return=r) for f in (0.45, 0.55, 0.65) for r in ("ramp", "half")]
tc, xc, onc = E.train_hr(FS, rr=1.0, dur=20.0, st=0.2, **E.NORMAL)
row = {}
print(f"  {'operator':32s} {'A':>6s} {'E':>6s} {'impulse (uV)':>13s} {'CAL ST/slope/overshoot':>22s} {'CAL':>8s}  {'ST +200 uV, 60 bpm':>18s}")
for name, (op, kind) in OPS.items():
    A_r, A_ok = E.test_A(op, FS)
    E_r, E_ok = E.test_E(op, FS)
    if kind == "LPTV":     # shift-variant: worst and best pulse position
        res = [E.iec_impulse_test(op, FS, t0=4.0 + k / FS) for k in range(0, 2 ** 9, 64)]
        dsp = max(r[0] for r in res); imp_ok = all(r[2] for r in res)
    else:
        dsp, _, imp_ok = E.iec_impulse_test(op, FS)
    cal, cal_ok = C.evaluate(op, FS)
    verdicts = [C.evaluate(op, FS, **v)[1] for v in VARIANTS]
    robust = "robust" if len(set(verdicts)) == 1 else "variable"
    yst = op(xc, onc)
    st_out = np.mean([E.st_level(yst, FS, o, d, 0.06) for o in onc[8:16]])
    stmax = max(v["st_err"] for v in cal.values()); slmax = max(v["slope"] for v in cal.values())
    ovmax = max(v["ovs"] for v in cal.values())
    row[name] = dict(A=A_ok, E=E_ok, imp=imp_ok, cal=cal_ok, st=st_out, robust=robust)
    print(f"  {name:32s} {A_r:6.3f} {E_r:6.3f} {dsp * 1e3:8.0f} {'yes' if imp_ok else 'no':>4s} "
          f"{stmax * 1e3:7.1f}/{slmax:5.3f}/{ovmax * 1e3:5.1f} {'pass' if cal_ok else 'fail':>4s} {robust:>8s}  {st_out * 1e3:10.0f} uV")
print("  (A and E: ratio; CAL: largest ST error in uV / largest slope in mV/s / largest overshoot")
print("   in uV (peak before and after the QRS, limit < 25 uV); 'robust' = same")
print("   CAL verdict with the 6 variants of T-wave shape and ST return)")
r = row
check("causal 0.05 Hz: passes A, E and impulse, fails CAL (routes not equivalent)",
      r["1st-order high-pass 0.05 Hz"]["imp"] and r["1st-order high-pass 0.05 Hz"]["A"] and not r["1st-order high-pass 0.05 Hz"]["cal"])
check("zero-phase Butterworth 2 0.45 Hz: passes A and CAL, fails impulse",
      r["zero-phase Butterworth-2 0.45 Hz"]["A"] and r["zero-phase Butterworth-2 0.45 Hz"]["cal"]
      and not r["zero-phase Butterworth-2 0.45 Hz"]["imp"])
check("median: passes impulse, fails A and CAL",
      r["median 200/600"]["imp"] and not r["median 200/600"]["A"] and not r["median 200/600"]["cal"])
check("gated median: passes A, E and impulse, fails CAL and erases the ST (< 100 uV out of 200)",
      r["gated median 200/600"]["A"] and r["gated median 200/600"]["E"]
      and r["gated median 200/600"]["imp"] and not r["gated median 200/600"]["cal"]
      and r["gated median 200/600"]["st"] < 0.1)
check("spline with exact fiducials: passes everything and preserves the ST",
      all(r["PR spline, exact fiducials"][k] for k in ("A", "E", "imp", "cal"))
      and abs(r["PR spline, exact fiducials"]["st"] - 0.2) < 0.01)

# =============================================================================
print("\n== 5. Vulnerability maps: measured ST at J+60 (uV) for a true ST of +200 uV ==")
HR = np.arange(40, 151, 10)
STT = (0.8, 0.9, 1.0, 1.1, 1.2)
TAMP = (0.1, 0.2, 0.3, 0.45, 0.6)
MAPOPS = {k: OPS[k][0] for k in ("gated median 200/600", "PR spline, fiducials +-20 ms",
                                  "wavelet L9 (0.49 Hz)", "zero-phase Butterworth-2 0.45 Hz",
                                  "all-pass 10 Hz (counterexample)", "1st-order high-pass 0.05 Hz")}


def cell(op, hr, st=0.2, **kw):
    rr = 60.0 / hr
    t, x, on = E.train_hr(FS, rr=rr, dur=24.0, st=st, **E.NORMAL, **kw)
    y = op(x, on)
    bs = [o for o in on if 8.0 < o < 22.0]
    out = np.array([E.st_level(y, FS, o, d, 0.06) for o in bs])
    ref = np.array([E.st_level(x, FS, o, d, 0.06) for o in bs])
    return out.mean(), np.max(np.abs(out - ref))


def draw(maps, ylab, yvals, fname, title):
    fig, axs = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    for ax, (k, M) in zip(axs.flat, maps.items()):
        im = ax.imshow(M * 1e3, origin="lower", aspect="auto", cmap="RdBu", vmin=0, vmax=400,
                       extent=[HR[0] - 5, HR[-1] + 5, -0.5, len(yvals) - 0.5])
        ax.contour(HR, np.arange(len(yvals)), M * 1e3, levels=[100], colors="k", linewidths=1.5)
        ax.set_yticks(range(len(yvals)), [str(v) for v in yvals])
        ax.set_title(LABELS.get(k, k), fontsize=9); ax.set_xlabel("Heart rate (bpm)"); ax.set_ylabel(ylab)
    fig.colorbar(im, ax=axs, label="Measured ST at J+60 (µV); true ST = 200 µV")
    fig.suptitle(title)
    fig.savefig(fname, dpi=130)
    plt.close(fig)


for axis, vals, key, ylab, fname in (("ST-T duration (QT scale factor)", STT, "stt", "QT scale factor", "figs/map_hr_stt.png"),
                                      ("T-wave amplitude (mV)", TAMP, "t_amp", "T-wave amplitude (mV)", "figs/map_hr_tamp.png")):
    print(f"\n  -- heart rate (columns, bpm) against {axis} (rows). '*' = error >= 100 uV in some beat --")
    maps = {}
    for k, op in MAPOPS.items():
        M = np.zeros((len(vals), len(HR))); bad = np.zeros_like(M, dtype=bool)
        for i, v in enumerate(vals):
            for j, hr in enumerate(HR):
                M[i, j], e = cell(op, hr, **{key: v})
                bad[i, j] = e >= 0.1
        maps[k] = M
        print(f"  {k}   (cells with error >= 100 uV: {bad.sum()} of {bad.size})")
        print("    " + " " * 6 + "".join(f"{h:6d}" for h in HR))
        for i, v in enumerate(vals):
            print(f"    {v:6}" + "".join(f"{M[i, j] * 1e3:5.0f}{'*' if bad[i, j] else ' '}" for j in range(len(HR))))
    draw(maps, ylab, vals, fname, "")

print("\n  -- Depression of -200 uV (QT factor 1.0, T 0.3 mV): measured ST at J+60 (uV) --")
print("    " + " " * 30 + "".join(f"{h:6d}" for h in HR))
for k, op in MAPOPS.items():
    vals = [cell(op, hr, st=-0.2)[0] for hr in HR]
    print(f"    {k:30s}" + "".join(f"{v * 1e3:6.0f}" for v in vals))

print("\n  -- Spline: heart rate against random fiducial error (+-ms) --")
JIT = (0.0, 0.010, 0.020, 0.030, 0.040)
M = np.zeros((len(JIT), len(HR))); Emax = np.zeros_like(M)
for i, jt in enumerate(JIT):
    op = N.op_spline(FS, jitter=jt)
    for j, hr in enumerate(HR):
        M[i, j], Emax[i, j] = cell(op, hr)
print("    " + " " * 8 + "".join(f"{h:6d}" for h in HR) + "   (largest per-beat error, uV)")
for i, jt in enumerate(JIT):
    print(f"    {jt * 1e3:4.0f} ms" + "".join(f"{Emax[i, j] * 1e3:6.0f}" for j in range(len(HR))))
fig, ax = plt.subplots(figsize=(7, 3.5), constrained_layout=True)
im = ax.imshow(Emax * 1e3, origin="lower", aspect="auto", cmap="magma_r",
               extent=[HR[0] - 5, HR[-1] + 5, -0.5, len(JIT) - 0.5])
ax.set_yticks(range(len(JIT)), [f"{j * 1e3:.0f}" for j in JIT])
ax.set_xlabel("Heart rate (bpm)"); ax.set_ylabel("Fiducial jitter (± ms)")
fig.colorbar(im, label="Maximum per-beat ST error (µV)")
fig.savefig("figs/map_spline_jitter.png", dpi=130); plt.close(fig)

print("\n" + ("ALL OK" if not fails else f"FAILURES: {fails}"))
sys.exit(1 if fails else 0)
