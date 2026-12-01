"""Phase 1: numerical check of Theorem 1 (LTI case) and a first nonlinear counterexample.

1. IEC 60601-2-25 impulse test on typical LTI filters and on the cascaded median.
2. Theorem 1: closed-form bound >= exact worst case (LP) >= real filter, for several QRS shapes and J+delta.
3. Counterexample: the cascaded median passes the test and shifts the ST level of realistic beats.
Output: text tables; exits with a non-zero code if any check fails.
"""
import sys
import numpy as np
import ecgst as E

FS = 1000.0
fails = []


def check(name, ok, detail=""):
    print(f"  [{'OK' if ok else 'FAIL'}] {name}  {detail}")
    if not ok:
        fails.append(name)


# Analytical limit of the first-order high-pass filter: a (1 - e^{-wT}) <= eps
w_star = -np.log(1 - E.EPS_IEC / E.A_IEC) / E.T_IEC
fc_star = w_star / (2 * np.pi)

print("== 1. Impulse test (201.12.4.107.1.1.2) ==")
ops = {
    f"causal 1st-order high-pass, fc* = {fc_star:.4f} Hz": E.op_butter(fc_star * 0.999, FS),
    "causal 1st-order high-pass, 0.05 Hz": E.op_butter(0.05, FS),
    "causal 1st-order high-pass, 0.5 Hz (monitor)": E.op_butter(0.5, FS),
    "zero-phase 1st-order high-pass, 0.67 Hz": E.op_butter(0.67, FS, zero_phase=True),
    "zero-phase 2nd-order Butterworth, 0.67 Hz": E.op_butter(0.67, FS, order=2, zero_phase=True),
    "cascaded median 200/600 ms": E.op_median_cascade(FS),
}
res = {}
for name, op in ops.items():
    disp, slope, ok = E.iec_impulse_test(op, FS)
    res[name] = ok
    print(f"  {name:48s} displ. {disp * 1e3:7.1f} uV  slope {slope:6.3f} mV/s  -> "
          f"{'PASS' if ok else 'fail'}")
check("1st order passes just below fc* and not at 0.5 Hz",
      res[list(ops)[0]] and not res[list(ops)[2]])
check("the cascaded median passes the test", res["cascaded median 200/600 ms"])

print("\n== 2. Theorem 1: closed-form bound vs LP worst case vs real filter (isolated QRS-only beat) ==")
morphs = {
    "normal qR, 90 ms": dict(d=0.09, lobes=((-0.1, 0.0, 0.2), (1.5, 0.15, 0.55), (-0.3, 0.65, 0.35))),
    "biphasic RS, 100 ms": dict(d=0.10, lobes=((1.5, 0.0, 0.5), (-1.5, 0.5, 0.5))),
    "wide LBBB-like R, 160 ms": dict(d=0.16, lobes=((2.5, 0.0, 1.0),)),
    "very wide tall R, 200 ms": dict(d=0.20, lobes=((3.5, 0.0, 1.0),)),
}
op_star = E.op_butter(fc_star * 0.999, FS)
print(f"  {'QRS':28s} {'delta':>6s} {'A_q':>7s} {'|q|_1':>7s} {'|Q|inf':>7s}   "
      f"{'bound':>7s} {'LP':>7s} {'real':>7s}   (uV)")
for name, kw in morphs.items():
    d = kw["d"]
    tq = np.arange(int(round(d * FS))) / FS
    q = E.beat(tq, p=0.0, tw=0.0, **kw)
    A, L1, Qinf = E.qrs_moments(q, FS)
    t, x, on = E.train(FS, n=1, p=0.0, tw=0.0, **kw)
    y = op_star(x)
    for delta in (0.02, 0.06, 0.08):
        B = E.thm1_bound(q, FS, delta)
        lp = E.lp_worst(q, FS, delta)
        real = abs(E.st_level(y, FS, on[0], d, delta) - E.st_level(x, FS, on[0], d, delta))
        print(f"  {name:28s} {delta * 1e3:4.0f}ms {A:7.4f} {L1:7.4f} {Qinf:7.4f}   "
              f"{B * 1e3:7.1f} {lp * 1e3:7.1f} {real * 1e3:7.1f}")
        check(f"{name}, J+{delta * 1e3:.0f}: real <= LP <= bound", real <= lp * 1.02 + 1e-4 and lp <= B * 1.001 + 1e-6)

print("\n  LP sup g(s) (pointwise evaluation of g, no quadrature) against gbar(s):")
for s in (0.0, 0.02, 0.06, 0.10, 0.20):
    lp = E.lp_sup_g(s)
    print(f"    s = {s * 1e3:5.0f} ms   LP {lp:.4f}   gbar {E.g_bar(s):.4f} 1/s")
    check(f"Lemma 1 exact at s = {s * 1e3:.0f} ms (+-1 %)", abs(lp - E.g_bar(s)) <= 0.01 * E.g_bar(s))

print("\n== 3. Counterexample: measured ST (J+60 ms) in full beats with P, T and shifted ST ==")
med = E.op_median_cascade(FS)
normal = morphs["normal qR, 90 ms"]
print(f"  {'RR':>5s} {'true ST':>8s}   {'median':>8s} {'error':>8s}   {'1st order fc*':>13s} {'error':>8s}  (uV)")
worst = 0.0
for rr in (1.0, 0.6):
    for st in (0.0, 0.1, 0.2, -0.1):
        t, x, on = E.train(FS, rr=rr, n=12, st=st, **normal)
        k = 9
        ref = E.st_level(x, FS, on[k], normal["d"], 0.06)
        ym, yl = med(x), op_star(x)
        em = E.st_level(ym, FS, on[k], normal["d"], 0.06) - ref
        el = E.st_level(yl, FS, on[k], normal["d"], 0.06) - ref
        worst = max(worst, abs(em))
        print(f"  {rr:4.1f}s {ref * 1e3:8.1f}   {(ref + em) * 1e3:8.1f} {em * 1e3:+8.1f}   "
              f"{(ref + el) * 1e3:13.1f} {el * 1e3:+8.1f}")
check("the median passes the test and shifts the ST level by >= 100 uV in some realistic beat",
      res["cascaded median 200/600 ms"] and worst >= 0.1, f"worst error {worst * 1e3:.0f} uV")

print("\n" + ("ALL OK" if not fails else f"FAILURES: {fails}"))
sys.exit(1 if fails else 0)
