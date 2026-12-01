"""Baseline-removal operators outside the LTI class.

All of them have the signature op(x, onsets=None) -> y, where onsets are the QRS onsets (s) when the
method needs them. Units: s, mV.

1. Cascaded median (W1, W2): de Chazal et al., IEEE TBME 2004 (200 and 600 ms).
2. Cubic spline through PR-segment knots: scheme of Meyer and Keiser (1977). One knot per beat at
   onset + knot_off, valued at the mean of x over a 20 ms window. Without knots (signals with no
   detected beats: pulse, sinusoids) the baseline is 0.
3. Wavelets: DWT (sym8, periodisation) of level L; the baseline is the reconstruction from the
   approximation coefficients only (band < fs / 2^(L+1)). It is linear but shift-variant, so it is
   not in the LTI class either.
"""
import warnings
import numpy as np
import pywt
from scipy.interpolate import CubicSpline
from scipy.ndimage import median_filter


def op_median(fs, w1=0.200, w2=0.600):
    n1, n2 = int(w1 * fs) | 1, int(w2 * fs) | 1

    def op(x, onsets=None):
        return x - median_filter(median_filter(x, n1, mode="nearest"), n2, mode="nearest")
    return op


def op_spline(fs, knot_off=-0.040, win=0.020, bias=0.0, jitter=0.0, seed=0):
    """bias: systematic fiducial error (s); jitter: uniform random error +-jitter."""
    def op(x, onsets=None):
        if onsets is None or len(onsets) < 2:
            return x.copy()
        rng = np.random.default_rng(seed)
        tk = np.asarray(onsets) + knot_off + bias + rng.uniform(-jitter, jitter, len(onsets))
        t = np.arange(len(x)) / fs
        tk = tk[(tk - win / 2 >= 0) & (tk + win / 2 < t[-1])]
        vk = np.array([x[int((k - win / 2) * fs):int((k + win / 2) * fs)].mean() for k in tk])
        base = CubicSpline(tk, vk, bc_type="natural")(np.clip(t, tk[0], tk[-1]))
        return x - base
    return op


def op_wavelet(fs, level, wavelet="sym8"):
    def op(x, onsets=None):
        n = len(x)
        m = 2 ** level
        xp = np.pad(x, (0, (-n) % m), mode="edge")
        with warnings.catch_warnings():     # short records: the high level is accepted knowingly
            warnings.simplefilter("ignore", UserWarning)
            c = pywt.wavedec(xp, wavelet, level=level, mode="periodization")
        base = pywt.waverec([c[0]] + [np.zeros_like(ci) for ci in c[1:]], wavelet, mode="periodization")
        return x - base[:n]
    return op


def wavelet_cut(fs, level):
    return fs / 2 ** (level + 1)


def op_gated(op):
    """Beat-gated version: if the detector finds no beats (onsets None or fewer than two) the
    operator is the identity. Models pre-processing that acts only on ECGs (the standard itself
    acknowledges devices that "do not accept pure sinusoidal signals")."""
    def g(x, onsets=None):
        return x.copy() if onsets is None or len(onsets) < 2 else op(x, onsets)
    return g
