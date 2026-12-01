"""Phase 1b: Proposition 0 (zero-phase high-pass filters at 0.67 Hz against 201.12.4.107.1.1.2).

1. For each zero-phase LTI family with an overall -3 dB cut-off at 0.67 Hz: post-pulse displacement
   as a function of the guard interval tau_g, the smallest tau_g that brings it below 0.1 mV, and the
   gain at 0.67 Hz relative to 10 Hz (test A of table 201.107: +-10 %).
2. Closed form for the ideal high-pass filter: displacement = (a/pi) |Si(2 pi fc t) - Si(2 pi fc (t-T))|.
3. Compatible region: largest cut-off that passes the impulse test (tau_g = 0) and largest cut-off
   that passes test A, per family.
4. A fast-recovering causal high-pass filter passes the test if tau_g >= its support: the guard
   interval makes the test vacuous.
"""
import sys
import numpy as np
from scipy import signal
from scipy.special import sici
import ecgst as E

FS = 500.0
DUR, T0 = 60.0, 30.0
a, T, eps = E.A_IEC, E.T_IEC, E.EPS_IEC
fails = []


def check(name, ok, detail=""):
    print(f"  [{'OK' if ok else 'FAIL'}] {name}  {detail}")
    if not ok:
        fails.append(name)


# ----------------------------------------------------------------------------- families
def op_family(fam, fd):
    """Zero-phase operator of family `fam` with design parameter fd (Hz)."""
    if fam == "ideal":
        def op(x):
            f = np.fft.rfftfreq(len(x), 1 / FS)
            return np.fft.irfft(np.fft.rfft(x) * (f >= fd), len(x))
        return op
    if fam.startswith("butter"):
        b, aa = signal.butter(int(fam[-1]), fd, "highpass", fs=FS)
        return lambda x: signal.filtfilt(b, aa, x, padlen=len(x) - 1)
    win = {"FIR Hamming": "hamming", "FIR Kaiser": ("kaiser", 8.0)}[fam]
    h = signal.firwin(int(16 * FS) | 1, fd, window=win, pass_zero=False, fs=FS)
    return lambda x: signal.fftconvolve(x, h, mode="same")


def freq_resp(op):
    """|H(f)| of the operator from its response to a centred discrete impulse."""
    n = int(DUR * FS)
    d = np.zeros(n); d[n // 2] = FS
    H = np.abs(np.fft.rfft(op(d) / FS))
    return np.fft.rfftfreq(n, 1 / FS), H


def gain_at(op, f0):
    f, H = freq_resp(op)
    return np.interp(f0, f, H)


def f3db(op):
    f, H = freq_resp(op)
    href = np.interp(10.0, f, H)
    k = np.argmax(H / href >= 1 / np.sqrt(2))
    return f[k - 1] + (f[k] - f[k - 1]) * ((1 / np.sqrt(2) - H[k - 1] / href) / (H[k] - H[k - 1]) * href)


def tune(fam, target):
    """fd such that the overall -3 dB point of the operator falls at `target` (bisection)."""
    if fam == "ideal":
        return target
    lo, hi = target * 0.2, target * 3
    for _ in range(40):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if f3db(op_family(fam, mid)) < target else (lo, mid)
    return np.sqrt(lo * hi)


def impulse_curve(op, guards):
    """Largest displacement outside [t0 - tau_g, t0 + T + tau_g] for each tau_g."""
    t = np.arange(int(DUR * FS)) / FS
    x = np.where((t >= T0) & (t < T0 + T), a, 0.0)
    y = np.abs(op(x))
    edge = 0.5 / FS
    return np.array([y[(t < T0 - g - edge) | (t >= T0 + T + g + edge)].max() for g in guards])


def tau_min(op):
    guards = np.arange(0, 3.0, 0.005)
    c = impulse_curve(op, guards)
    ok = np.nonzero(c <= eps)[0]
    return guards[ok[0]] if len(ok) else np.inf


# ----------------------------------------------------------------------------- 1 and 2
fams = ["ideal", "butter1", "butter2", "FIR Hamming", "FIR Kaiser"]
names = {"ideal": "ideal (brick-wall)", "butter1": "Butterworth 1 fwd-bwd", "butter2": "Butterworth 2 fwd-bwd",
         "FIR Hamming": "FIR Hamming", "FIR Kaiser": "FIR Kaiser (beta 8)"}
guards = np.array([0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30])
print("== 1. Zero phase with overall -3 dB at 0.67 Hz: post-pulse displacement (uV) against tau_g ==")
print(f"  {'family':26s}" + "".join(f"{g * 1e3:6.0f}ms" for g in guards) + "   min tau_g   |H(0.67)|/|H(10)|")
tmins = {}
for fam in fams:
    op = op_family(fam, tune(fam, 0.67))
    c = impulse_curve(op, guards)
    tmins[fam] = tau_min(op)
    gA = gain_at(op, 0.67) / gain_at(op, 10.0)
    print(f"  {names[fam]:26s}" + "".join(f"{v * 1e3:8.0f}" for v in c) + f"   {tmins[fam] * 1e3:7.0f} ms   {gA:8.3f}")
check("every family exceeds 0.1 mV for any tau_g <= 250 ms", min(tmins.values()) > 0.25,
      f"smallest tau_g across families = {min(tmins.values()) * 1e3:.0f} ms")

fc = 0.67
disp0 = a / np.pi * sici(2 * np.pi * fc * T)[0]
tt = np.arange(T, 4.0, 1e-4)
Dt = a / np.pi * np.abs(sici(2 * np.pi * fc * tt)[0] - sici(2 * np.pi * fc * (tt - T))[0])
# analytical smallest tau_g: last instant with D > eps
tg_an = tt[np.nonzero(Dt > eps)[0][-1]] - T
num0 = impulse_curve(op_family("ideal", fc), [0.0])[0]
print(f"\n== 2. Ideal high-pass, closed form: (a/pi) Si(2 pi fc T) = {disp0 * 1e3:.1f} uV "
      f"(numerical {num0 * 1e3:.1f} uV); analytical smallest tau_g {tg_an * 1e3:.0f} ms ==")
# 1 % tolerance: the ideal kernel sampled at 2 ms (Gibbs) departs slightly from the continuous form
check("closed form = numerical (ideal, tau_g = 0, +-1 %)", abs(disp0 - num0) < 0.01 * disp0)
check("analytical smallest tau_g = numerical (+-10 ms)", abs(tg_an - tmins["ideal"]) < 0.010)

# ----------------------------------------------------------------------------- 3
print("\n== 3. Compatible region: largest -3 dB cut-off that passes each test (tau_g = 0) ==")
print(f"  {'family':26s} {'impulse':>10s} {'test A':>10s}")


def max_fc(fam, ok_fn):
    lo, hi = 0.01, 2.0
    for _ in range(30):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if ok_fn(op_family(fam, tune(fam, mid))) else (lo, mid)
    return lo


for fam in fams:
    fi = max_fc(fam, lambda op: impulse_curve(op, [0.0])[0] <= eps)
    fA = max_fc(fam, lambda op: gain_at(op, 0.67) / gain_at(op, 10.0) >= 0.9)
    print(f"  {names[fam]:26s} {fi:8.3f} Hz {fA:8.3f} Hz   -> compatible if fc <= {min(fi, fA):.3f} Hz")
    check(f"{names[fam]}: the impulse test is the binding one and fc = 0.67 Hz fails both",
          fi < fA < 0.67)

# ----------------------------------------------------------------------------- 4
print("\n== 4. The guard interval makes the test vacuous: causal high-pass with g = 200 ms rectangle ==")
L = 0.200                    # g = 1/L on [0, L]: subtracts the causal 200 ms moving average
n = int(L * FS)
op_ma = lambda x: x - signal.lfilter(np.ones(n) / n, [1.0], x)
c = impulse_curve(op_ma, [0.0, 0.1, 0.2, 0.25])
print("  displacement (uV) with tau_g = 0, 100, 200, 250 ms:", np.round(c * 1e3, 1))
check("with tau_g >= 200 ms a filter that removes the baseline in 200 ms passes", c[0] > eps and c[2] <= eps)

print("\n" + ("ALL OK" if not fails else f"FAILURES: {fails}"))
sys.exit(1 if fails else 0)
