"""Phase 3: clinical evaluation on PTB-XL (PhysioNet, v1.0.3, 500 Hz) with a real beat detector.

- Deterministic stratified selection (seed 0) of 150 records per stratum:
  NORM (NORM >= 80 % and no other diagnostic class), MI/STTC (no left bundle-branch block)
  and LBBB (CLBBB >= 50 %). Leads II, V2, V3 and V6.
- A fourth stress stratum (seed 0): 75 records with frequent ventricular ectopy and 75 with
  annotated baseline drift.
- Only those records are downloaded (wfdb.rdrecord with pn_dir) and cached in data/ptbxl/sig/*.npy.
- Real detector: wfdb.processing.xqrs_detect on each lead and spatial-velocity peaks; QRS onset and
  J point by a threshold on the spatial velocity (sum of |dx/dt| over the four leads, band-passed
  1-40 Hz for detection only).
- The operators of the conformance matrix are applied lead by lead.
- Measure: Delta ST(J+60) = ST(T x) - ST(x), with the reference over [onset-60, onset-20] ms.
  "Stable beat": its PR level differs by <= 30 uV from that of both neighbours (negligible drift).
- Semi-synthetic data with known ST level (NORM) and evaluation of the stress stratum.

Output: output_phase3.txt (through run_all.py or redirection), figs/ptbxl_*.png. Exit code 0 if
every check passes.
"""
import ast
import os
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import wfdb
from wfdb import processing
from scipy import signal
import ecgst as E
import nonlinear as N

FS = 500.0
LEADS = ["II", "V2", "V3", "V6"]
N_PER = 150
DATA = "data/ptbxl"
BASE = "https://physionet.org/files/ptb-xl/1.0.3/"
STABLE = 0.030          # mV
fails = []


def check(name, ok, detail=""):
    print(f"  [{'OK' if ok else 'FAIL'}] {name}  {detail}")
    if not ok:
        fails.append(name)


# ----------------------------------------------------------------------------- data
def metadata():
    os.makedirs(f"{DATA}/sig", exist_ok=True)
    for f in ("ptbxl_database.csv", "scp_statements.csv"):
        if not os.path.exists(f"{DATA}/{f}"):
            urllib.request.urlretrieve(BASE + f, f"{DATA}/{f}")
    df = pd.read_csv(f"{DATA}/ptbxl_database.csv", index_col="ecg_id")
    sc = pd.read_csv(f"{DATA}/scp_statements.csv", index_col=0)
    dclass = sc.diagnostic_class.dropna().to_dict()
    df["scp"] = df.scp_codes.apply(ast.literal_eval)
    df["classes"] = df.scp.apply(lambda d: {dclass[k] for k in d if k in dclass})
    return df


def select(df):
    lbbb = df.scp.apply(lambda d: d.get("CLBBB", 0) >= 50)
    anylb = df.scp.apply(lambda d: "CLBBB" in d or "ILBBB" in d)
    norm = df.scp.apply(lambda d: d.get("NORM", 0) >= 80) & df.classes.apply(lambda c: c == {"NORM"})
    mist = df.classes.apply(lambda c: bool(c & {"MI", "STTC"})) & ~anylb
    rng = np.random.RandomState(0)
    pick = []
    for name, mask in (("NORM", norm), ("MI/STTC", mist), ("LBBB", lbbb)):
        ids = np.sort(df.index[mask].values)
        for i in rng.choice(ids, N_PER, replace=False):
            pick.append((int(i), name))
    return pd.DataFrame(pick, columns=["ecg_id", "stratum"]).set_index("ecg_id")


def n_extra(e):
    """Number of extra beats annotated in the extra_beats column (e.g. "VES3,alles" -> 3)."""
    if not isinstance(e, str):
        return 0
    m = re.findall(r"(\d+)", e)
    return max(map(int, m)) if m else 1


def select_stress(df, sel):
    """Fourth stress stratum (seed 0, independent of the other three): 75 records with frequent
    ventricular ectopy (BIGU, TRIGU, or PVC with >= 2 annotated extra beats) and 75 with annotated
    baseline drift. Pacemakers, left bundle-branch blocks and records already selected are excluded."""
    scp = df.scp
    base = (~(scp.apply(lambda d: "PACE" in d) | df.pacemaker.notna())
            & ~scp.apply(lambda d: "CLBBB" in d or "ILBBB" in d) & ~df.index.isin(sel.index))
    pvc = base & (scp.apply(lambda d: "BIGU" in d or "TRIGU" in d)
                  | (scp.apply(lambda d: "PVC" in d) & (df.extra_beats.apply(n_extra) >= 2)))
    rng = np.random.RandomState(0)
    a = rng.choice(np.sort(df.index[pvc].values), N_PER // 2, replace=False)
    drift = base & df.baseline_drift.notna() & ~df.index.isin(a)
    b = rng.choice(np.sort(df.index[drift].values), N_PER // 2, replace=False)
    out = [(int(i), "PVC") for i in a] + [(int(i), "drift") for i in b]
    return pd.DataFrame(out, columns=["ecg_id", "sub"]).set_index("ecg_id")


def load(ecg_id, fname):
    p = f"{DATA}/sig/{ecg_id:05d}.npy"
    if os.path.exists(p):
        return np.load(p)
    r = wfdb.rdrecord(os.path.basename(fname), pn_dir="ptb-xl/1.0.3/" + os.path.dirname(fname),
                      channel_names=LEADS)
    X = r.p_signal[:, [r.sig_name.index(l) for l in LEADS]].astype(np.float32)
    np.save(p, X)
    return X


# ----------------------------------------------------------------------------- detector
def fiducials(X):
    """Return a list of (onset, J) in samples: detection with xqrs (or velocity peaks) and
    delineation by a threshold on the spatial velocity."""
    b, a = signal.butter(2, [1.0, 40.0], "bandpass", fs=FS)
    F = signal.filtfilt(b, a, X.astype(float), axis=0)
    v = np.convolve(np.sum(np.abs(np.gradient(F, axis=0)), axis=1) * FS, np.ones(5) / 5, mode="same")
    # candidates: xqrs on each lead and peaks of the spatial velocity; the one with the most plausible
    # rhythm is kept (4 to 35 beats in 10 s and the smallest relative RR variation)
    cands = [processing.xqrs_detect(sig=X[:, k].astype(float), fs=FS, verbose=False) for k in range(X.shape[1])]
    cands.append(signal.find_peaks(v, height=0.35 * np.percentile(v, 99), distance=int(0.3 * FS))[0])
    def score(rp):
        if not 4 <= len(rp) <= 35:
            return np.inf
        rr = np.diff(rp)
        return np.std(rr) / np.mean(rr)
    r = min(cands, key=score)
    out = []
    for rp in r:
        lo, hi = int(rp - 0.06 * FS), int(rp + 0.06 * FS)
        if lo < int(0.25 * FS) or hi > len(v) - int(0.25 * FS):
            continue
        c = lo + int(np.argmax(v[lo:hi]))
        thr = 0.12 * v[c]
        on = c
        while on > c - int(0.15 * FS) and not np.all(v[on - 4:on] < thr):
            on -= 1
        j = c
        while j < c + int(0.18 * FS) and not np.all(v[j:j + 4] < thr):
            j += 1
        d = (j - on) / FS
        if 0.04 <= d <= 0.20:
            out.append((on - 2, j + 2))
    return out


# ----------------------------------------------------------------------------- operators
def causal_hp(fc):
    b, a = signal.butter(1, fc, "highpass", fs=FS)
    zi = signal.lfilter_zi(b, a)
    return lambda x, on=None: signal.lfilter(b, a, x, zi=zi * x[0])[0]   # device already running at level x[0]


def zero_phase_bw2(f3):
    b, a = signal.butter(2, f3 * (np.sqrt(2) - 1) ** 0.25, "highpass", fs=FS)
    return lambda x, on=None: signal.filtfilt(b, a, x, padtype="odd", padlen=len(x) - 1)


LABELS = {  # figure labels
    "gated median 200/600": "Beat-gated median 200/600 ms",
    "wavelet L9 (0.49 Hz)": "Wavelet sym8, level 9 (0.49 Hz)",
    "zero-phase Butterworth-2 0.45 Hz": "Zero-phase Butterworth-2, 0.45 Hz",
    "high-pass 0.05 Hz": "High-pass 0.05 Hz",
    "high-pass 0.02 Hz": "High-pass 0.02 Hz",
    "PR spline (detector)": "PR-knot spline (detector)",
    "identity (unfiltered)": "Identity (unfiltered)",
}


OPS = {
    "high-pass 0.05 Hz": causal_hp(0.05),
    "high-pass 0.02 Hz": causal_hp(0.02),
    "zero-phase Butterworth-2 0.45 Hz": zero_phase_bw2(0.45),
    "wavelet L9 (0.49 Hz)": N.op_wavelet(FS, 9),
    "gated median 200/600": N.op_gated(N.op_median(FS)),
    "PR spline (detector)": N.op_spline(FS),
}
MED = "gated median 200/600"


def st_at(y, on, j, delta=0.060):
    return y[j + int(round(delta * FS))] - y[on - int(0.060 * FS):on - int(0.020 * FS)].mean()


# ----------------------------------------------------------------------------- evaluation
def evaluate(sel, df):
    rows, beats_lb = [], []
    for k, (ecg_id, st) in enumerate(sel.stratum.items()):
        X = load(ecg_id, df.loc[ecg_id, "filename_hr"]).astype(float)
        fid = fiducials(X)
        if len(fid) < 4:
            continue
        ons = np.array([f[0] for f in fid])
        hr = 60.0 / np.median(np.diff(ons) / FS)
        keep = [i for i, (o, j) in enumerate(fid) if 2.0 * FS <= o <= 8.5 * FS and 0 < i < len(fid) - 1]
        for li, lead in enumerate(LEADS):
            x = X[:, li]
            pr = np.array([x[o - int(0.06 * FS):o - int(0.02 * FS)].mean() for o, _ in fid])
            ys = {name: op(x, ons / FS) for name, op in OPS.items()}
            for i in keep:
                o, j = fid[i]
                wander = max(abs(pr[i] - pr[i - 1]), abs(pr[i + 1] - pr[i]))
                ref = st_at(x, o, j)
                rec = dict(ecg_id=ecg_id, stratum=st, lead=lead, beat=i, hr=hr, ref=ref,
                           wander=wander, stable=wander <= STABLE)
                for name, y in ys.items():
                    rec[name] = st_at(y, o, j) - ref
                rows.append(rec)
                if st == "LBBB":
                    q = x[o:j] - pr[i]
                    A, _, Qinf = E.qrs_moments(q, FS)
                    beats_lb.append(dict(lead=lead, A=A, d=(j - o) / FS, wander=wander,
                                         bound=E.thm1_bound(q, FS, 0.060),
                                         real=abs(rec["high-pass 0.05 Hz"])))
    return pd.DataFrame(rows), pd.DataFrame(beats_lb)


# ----------------------------------------------------------------------------- semi-synthetic
LEVELS_NORM = (-0.1, 0.0, 0.1, 0.2)      # mV, ST deviations injected into NORM
LEVELS_STRESS = (0.0, 0.2)
REF = "identity (unfiltered)"


def beat_flags(fid):
    """Ectopic beats (premature, previous RR < 0.85 times the median, and wide, QRS > 1.2 times the
    median) and detector gaps (RR > 1.6 times the median: lost knot)."""
    ons = np.array([f[0] for f in fid]); dq = np.array([f[1] - f[0] for f in fid])
    rr = np.diff(ons); mrr, md = np.median(rr), np.median(dq)
    ect = np.zeros(len(fid), bool)
    ect[1:] = (rr < 0.85 * mrr) & (dq[1:] > 1.2 * md)
    gap = np.zeros(len(fid), bool)
    gap[1:] |= rr > 1.6 * mrr
    gap[:-1] |= rr > 1.6 * mrr
    return ect, gap, mrr


def plateau(n, fid, normal, mrr):
    """Unit plateau from the J point (10 ms rise) to J + 250 ms (40 ms fall), cut to end 120 ms
    before the next QRS onset. Normal beats only; it never touches W_PR."""
    t = np.arange(n) / FS
    p = np.zeros(n)
    for i, (o, j) in enumerate(fid):
        if not normal[i]:
            continue
        nxt = fid[i + 1][0] / FS if i + 1 < len(fid) else o / FS + mrr / FS
        end = min(j / FS + 0.25, nxt - 0.12 - 0.04)
        p += E.smoothstep(t, j / FS, 0.010) - E.smoothstep(t, end, 0.040)
    return p


def evaluate_semi(ids, df, levels, label):
    """Semi-synthetic data with known ground truth. In each record and lead, e0 is the median of the
    original ST(J+60) over the normal beats; (s - e0) times a plateau over the ST-T segment of each
    normal beat is added, so that the ST level of the median beat is exactly s. The real drift, noise
    and RR and morphological variability remain as noise. All normal beats between 2 and 8.5 s are
    analysed (stable or not) and the error is ST(T x_s) - s."""
    rows = []
    ops = dict(OPS, **{REF: lambda x, on=None: x})
    for ecg_id in ids:
        X = load(ecg_id, df.loc[ecg_id, "filename_hr"]).astype(float)
        fid = fiducials(X)
        if len(fid) < 4:
            continue
        ect, gap, mrr = beat_flags(fid)
        normal = ~ect
        ons = np.array([f[0] for f in fid])
        hr = 60.0 / np.median(np.diff(ons) / FS)
        keep = [i for i, (o, j) in enumerate(fid) if 2.0 * FS <= o <= 8.5 * FS and 0 < i < len(fid) - 1 and normal[i]]
        if not keep:
            continue
        near = {i: bool(ect[i - 1] or ect[i + 1] or gap[i]) for i in keep}
        pl = plateau(len(X), fid, normal, mrr)
        for li, lead in enumerate(LEADS):
            x = X[:, li]
            pr = np.array([x[o - int(0.06 * FS):o - int(0.02 * FS)].mean() for o, _ in fid])
            raw = np.array([st_at(x, *fid[i]) for i in keep])
            e0 = np.median(raw)
            for s_ in levels:
                xs = x + (s_ - e0) * pl
                ys = {name: op(xs, ons / FS) for name, op in ops.items()}
                for i in keep:
                    o, j = fid[i]
                    wander = max(abs(pr[i] - pr[i - 1]), abs(pr[i + 1] - pr[i]))
                    rec = dict(ecg_id=ecg_id, group=label(ecg_id), lead=lead, beat=i, hr=hr, level=s_,
                               wander=wander, near=near[i])
                    for name, y in ys.items():
                        rec[name] = st_at(y, o, j) - s_
                    rows.append(rec)
    return pd.DataFrame(rows)


def hr_band(h):
    return "<70" if h < 70 else ("70-100" if h <= 100 else ">100")


def main():
    df = metadata()
    sel = select(df)
    stress = select_stress(df, sel)
    missing = [i for i in list(sel.index) + list(stress.index) if not os.path.exists(f"{DATA}/sig/{i:05d}.npy")]
    if missing:
        print(f"Downloading {len(missing)} PTB-XL records (selected ones only)...", flush=True)
        with ThreadPoolExecutor(8) as ex:
            list(ex.map(lambda i: load(i, df.loc[i, "filename_hr"]), missing))
    R, LB = evaluate(sel, df)
    R["band"] = R.hr.apply(hr_band)
    ops = list(OPS)
    nrec = R.ecg_id.nunique()
    print(f"== 1. Data: {len(sel)} records selected, {nrec} with >= 4 detected beats; "
          f"{len(R)} beat-leads evaluated, {int(R.stable.sum())} stable ==")
    print(sel.stratum.value_counts().to_string())
    check("stratified sample of 400 to 600 records", 400 <= len(sel) <= 600)
    check("the detector finds beats in >= 95 % of the records", nrec >= 0.95 * len(sel), f"{nrec}/{len(sel)}")

    S = R[R.stable]
    print("\n== 2. |Delta ST(J+60)| in stable beats (uV): median / p95 / maximum ==")

    def stats(v):
        v = np.abs(v.values) * 1e3
        return f"{np.median(v):6.1f} /{np.percentile(v, 95):7.1f} /{v.max():7.0f}"
    for grp, col, vals in (("stratum", "stratum", ["NORM", "MI/STTC", "LBBB"]),
                           ("heart rate (bpm)", "band", ["<70", "70-100", ">100"])):
        print(f"\n  by {grp}:")
        print(f"  {'operator':32s}" + "".join(f"{v:>25s}" for v in vals + ["all"]))
        for op in ops:
            cells = [stats(S[S[col] == v][op]) if (S[col] == v).any() else "n/a" for v in vals]
            print(f"  {op:32s}" + "".join(f"{c:>25s}" for c in cells + [stats(S[op])]))
    n_band = S.groupby("band").ecg_id.nunique().to_dict()
    print(f"\n  records per heart-rate band: {n_band}")

    print("\n== 3. Reclassification per record and lead (median over stable beats) ==")
    G = S.groupby(["ecg_id", "lead"])
    M = G.ref.median().to_frame("ref")
    for op in ops:
        M[op] = G[op].median() + M.ref
    M = M[G.size() >= 2]
    print(f"  {len(M)} record-lead pairs; true elevation >= 100 uV in {(M.ref >= 0.1).sum()}, "
          f">= 200 uV in {(M.ref >= 0.2).sum()}; depression <= -100 uV in {(M.ref <= -0.1).sum()}")
    print(f"  {'operator':32s} {'FN>=100':>9s} {'FN>=200':>9s} {'FP elev100':>11s} {'FP dep-100':>11s} {'change>=50uV':>13s}")
    recl = {}
    for op in ops:
        o, r = M[op], M.ref
        fn1 = ((r >= 0.1) & (o < 0.1)).sum(); fn2 = ((r >= 0.2) & (o < 0.2)).sum()
        fpe = ((r < 0.1) & (o >= 0.1)).sum(); fpd = ((r > -0.1) & (o <= -0.1)).sum()
        big = (np.abs(o - r) >= 0.05).sum()
        recl[op] = dict(fn1=fn1 / max(1, (r >= 0.1).sum()), fn2=fn2 / max(1, (r >= 0.2).sum()),
                        fpe=fpe / max(1, (r < 0.1).sum()), fpd=fpd / max(1, (r > -0.1).sum()))
        print(f"  {op:32s} {fn1:4d} ({recl[op]['fn1']:4.0%}) {fn2:3d} ({recl[op]['fn2']:4.0%}) "
              f"{fpe:5d} ({recl[op]['fpe']:4.1%}) {fpd:5d} ({recl[op]['fpd']:4.1%}) {big:6d} ({big / len(M):4.1%})")

    # 95 % confidence intervals by a bootstrap clustered by record (leads of the same record are not
    # independent); 2000 resamples, seed 0
    rng = np.random.default_rng(0)
    rec_ids = M.index.get_level_values(0).unique().values
    groups = {r: M.loc[r] for r in rec_ids}
    sgroups = {r: g for r, g in S.groupby("ecg_id")}
    boot = {op: {"fn1": [], "p95": []} for op in ops}
    for _ in range(2000):
        pick = rng.choice(rec_ids, len(rec_ids), replace=True)
        Mb = pd.concat([groups[r] for r in pick])
        Sb = pd.concat([sgroups[r] for r in pick if r in sgroups])
        pos = Mb.ref >= 0.1
        for op in ops:
            boot[op]["fn1"].append(((Mb[op] < 0.1) & pos).sum() / max(1, pos.sum()))
            boot[op]["p95"].append(np.percentile(np.abs(Sb[op]), 95))
    print("  95 % CI (bootstrap by record): FN >= 100 uV and p95 of |Delta ST| in stable beats")
    for op in ops:
        f = np.percentile(boot[op]["fn1"], [2.5, 97.5]) * 100
        p = np.percentile(boot[op]["p95"], [2.5, 97.5]) * 1e3
        print(f"  {op:32s} FN {recl[op]['fn1'] * 100:5.1f} % [{f[0]:4.1f}, {f[1]:4.1f}]   "
              f"p95 {np.percentile(np.abs(S[op]), 95) * 1e3:6.1f} uV [{p[0]:5.1f}, {p[1]:5.1f}]")
    info = R.groupby("ecg_id")[["hr", "stratum"]].first()
    Mi = M.reset_index().join(info, on="ecg_id")
    Mi["band"] = Mi.hr.apply(hr_band)
    print("  FN >= 100 uV of the gated median by heart-rate band:",
          {b: f"{((g.ref >= 0.1) & (g[MED] < 0.1)).sum()}/{(g.ref >= 0.1).sum()}" for b, g in Mi.groupby("band")})
    print("  FP elevation >= 100 uV of the 0.05 Hz high-pass by stratum and lead:",
          {f"{s}-{l}": int(((g.ref < 0.1) & (g["high-pass 0.05 Hz"] >= 0.1)).sum())
           for (s, l), g in Mi.groupby(["stratum", "lead"]) if ((g.ref < 0.1) & (g["high-pass 0.05 Hz"] >= 0.1)).any()})

    print("\n== 4. Theorem 1 in LBBB beats (0.05 Hz high-pass, class M) ==")
    LB["ok"] = LB.real <= LB.bound
    LB["stable"] = LB.wander <= STABLE
    for lab, sub in (("stable", LB[LB.stable]), ("with drift", LB[~LB.stable])):
        mg = " / ".join(f"{(sub.real <= sub.bound + m).mean():.1%}" for m in (0.005, 0.010, 0.025))
        print(f"  {lab:11s}: {len(sub):5d} beats, bound met in {sub.ok.mean():.1%} "
              f"(with a margin of 5 / 10 / 25 uV: {mg}); "
              f"|A_q| median {sub.A.abs().median():.3f} mV s, p95 {sub.A.abs().quantile(.95):.3f}; "
              f"|A_q| >= 0.3 mV s in {(sub.A.abs() >= 0.3).mean():.1%}")
    exc = LB[~LB.ok]
    if len(exc):
        print(f"  beats exceeding the bound: {len(exc)}; median PR drift {exc.wander.median() * 1e3:.0f} uV "
              f"(against {LB[LB.ok].wander.median() * 1e3:.0f} uV in those within it); "
              f"median excess {np.median((exc.real - exc.bound)) * 1e3:.1f} uV")
    print("  |A_q| (mV s) by lead, median / p95:",
          {l: (round(g.A.abs().median(), 3), round(g.A.abs().quantile(.95), 3)) for l, g in LB.groupby("lead")})

    # ------------------------------------------------------------------ figures
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True, constrained_layout=True)
    for ax, st in zip(axs, ["NORM", "MI/STTC", "LBBB"]):
        dat = [np.abs(S[S.stratum == st][op].values) * 1e3 + 0.1 for op in ops]
        ax.boxplot(dat, whis=(5, 95), showfliers=False)
        ax.set_yscale("log"); ax.axhline(25, color="g", ls=":", lw=1); ax.axhline(100, color="r", ls="--", lw=1)
        ax.set_xticks(range(1, len(ops) + 1), [LABELS[o].replace(" ", "\n", 2) for o in ops], fontsize=7)
        ax.set_title(f"{st} ({S[S.stratum == st].ecg_id.nunique()} records)")
    axs[0].set_ylabel("|ΔST(J+60)| (µV); box p25-p75, whiskers p5-p95")
    fig.savefig("figs/ptbxl_error_dist.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
    w = 0.2
    keys = [("fn1", "FN, elevation ≥ 100 µV"), ("fn2", "FN, elevation ≥ 200 µV"),
            ("fpe", "FP, elevation ≥ 100 µV"), ("fpd", "FP, depression ≤ −100 µV")]
    for k, (key, lab) in enumerate(keys):
        ax.bar(np.arange(len(ops)) + (k - 1.5) * w, [recl[o][key] * 100 for o in ops], w, label=lab)
    ax.set_xticks(range(len(ops)), [LABELS[o].replace(" ", "\n", 2) for o in ops], fontsize=8)
    ax.set_ylabel("% of record-lead pairs"); ax.legend(fontsize=8)
    fig.savefig("figs/ptbxl_reclassification.png", dpi=130); plt.close(fig)

    # ------------------------------------------------------------------ checks
    print("\n== 5. Checks ==")
    p95 = {op: np.percentile(np.abs(S[op]), 95) for op in ops}
    for op in ("high-pass 0.02 Hz", "zero-phase Butterworth-2 0.45 Hz", "wavelet L9 (0.49 Hz)"):
        check(f"{op}: p95 of |Delta ST| <= 25 uV in stable beats", p95[op] <= 0.025, f"{p95[op] * 1e3:.1f} uV")
    check("the gated median has the largest p95 error", p95[MED] == max(p95.values()), f"{p95[MED] * 1e3:.0f} uV")
    check("the gated median conceals true elevations >= 100 uV (FN > 0)", recl[MED]["fn1"] > 0,
          f"{recl[MED]['fn1']:.0%}")
    lb_st = LB[LB.stable]
    m10 = (lb_st.real <= lb_st.bound + 0.010).mean()
    check("Theorem 1 + 10 uV (P, T, previous beats and residual drift, Corollary 4) covers >= 98 % "
          "of the stable LBBB beats", m10 >= 0.98, f"{m10:.1%}; without margin {lb_st.ok.mean():.1%}")
    semi_and_stress(df, sel, stress)
    print("\n" + ("ALL OK" if not fails else f"FAILURES: {fails}"))
    return 1 if fails else 0


def pair_medians(D):
    """Measured ST (median over beats) per record, lead and injected level."""
    ops = list(OPS) + [REF]
    G = D.groupby(["ecg_id", "lead", "level"])
    M = G[ops].median()
    M = M[G.size() >= 2].reset_index()
    for op in ops:
        M[op] = M[op] + M.level         # measured ST = error + truth
    return M


def detection(M, op):
    """Sensitivity per level (threshold +-50 uV), specificity with truth 0 and FN rate of +200 uV
    against the clinical 100 uV threshold."""
    out = {}
    for s_ in sorted(M.level.unique()):
        v = M[M.level == s_][op]
        if s_ > 0:
            out[f"sens{s_ * 1e3:+.0f}"] = (v >= 0.05).mean()
        elif s_ < 0:
            out[f"sens{s_ * 1e3:+.0f}"] = (v <= -0.05).mean()
        else:
            out["spec"] = ((v > -0.05) & (v < 0.05)).mean()
    if (M.level == 0.2).any():
        out["FN200@100"] = (M[M.level == 0.2][op] < 0.1).mean()
    return out


def boot_many(stats, groups, n=2000, seed=0):
    """95 % CI by a bootstrap clustered by record for several statistics at once.
    stats: dict name -> function(DataFrame) -> scalar or list."""
    rng = np.random.default_rng(seed)
    keys = list(groups)
    vals = {k: [] for k in stats}
    for _ in range(n):
        B = pd.concat([groups[keys[i]] for i in rng.choice(len(keys), len(keys), replace=True)])
        for k, f in stats.items():
            vals[k].append(f(B))
    return {k: np.percentile(np.array(v, dtype=float), [2.5, 97.5], axis=0) for k, v in vals.items()}


def semi_and_stress(df, sel, stress):
    ops = list(OPS) + [REF]
    # ------------------------------------------------------------------ 6. semi-synthetic NORM
    norm_ids = sel.index[sel.stratum == "NORM"]
    D = evaluate_semi(norm_ids, df, LEVELS_NORM, lambda i: "NORM")
    M = pair_medians(D)
    print(f"\n== 6. Semi-synthetic NORM with ground truth: {D.ecg_id.nunique()} records, "
          f"{len(D) // len(LEVELS_NORM)} beat-leads per level, {len(M) // len(LEVELS_NORM)} "
          f"record-lead pairs per level; levels {[int(round(l * 1e3)) for l in LEVELS_NORM]} uV ==")
    print("  Detection per record-lead pair (median over beats): deviation if |ST| >= 50 uV with the sign")
    print("  of the truth; specificity with truth 0; FN200@100 = +200 uV measured below 100 uV.")
    print("  95 % CI by a bootstrap clustered by record (2000 resamples, seed 0).")
    det = {op: detection(M, op) for op in ops}
    ciM = boot_many({op: (lambda B, op=op: list(detection(B, op).values())) for op in ops},
                    {r: g for r, g in M.groupby("ecg_id")})
    ciD = boot_many({op: (lambda B, op=op: np.percentile(np.abs(B[op]), 95)) for op in ops},
                    {r: g for r, g in D.groupby("ecg_id")})
    for op in ops:
        p95 = np.percentile(np.abs(D[op]), 95)
        cp = ciD[op]
        cells = "  ".join(f"{k} {v * 100:5.1f} [{ciM[op][0][n] * 100:4.1f}, {ciM[op][1][n] * 100:5.1f}]"
                          for n, (k, v) in enumerate(det[op].items()))
        print(f"  {op:32s} p95|err| {p95 * 1e3:6.1f} [{cp[0] * 1e3:5.1f}, {cp[1] * 1e3:5.1f}] uV  {cells}")
    att = {op: (M[M.level == 0.2][op].median() - M[M.level == 0.0][op].median()) / 0.2 for op in ops}
    print("  fraction of +200 uV kept (median measured ST at +200 minus at 0, / 200):",
          {k: round(float(v), 3) for k, v in att.items()})

    # ------------------------------------------------------------------ 7. stress stratum
    lab = stress["sub"].to_dict()
    S = evaluate_semi(stress.index, df, LEVELS_STRESS, lambda i: lab[i])
    S0 = S[S.level == 0.0]
    nect = S0.groupby("ecg_id").near.any().sum()
    print(f"\n== 7. Stress stratum (frequent PVCs and annotated drift): {S0.ecg_id.nunique()} of {len(stress)} "
          f"records analysable ({(stress['sub'] == 'PVC').sum()} PVC, {(stress['sub'] == 'drift').sum()} drift); "
          f"{len(S0)} normal beat-leads, {int(S0.near.sum())} next to an ectopic beat or detector gap "
          f"({nect} records); {int((S0.wander > STABLE).sum())} with PR drift > 30 uV ==")
    print("  Error = ST(T x) - truth (median ST of the record, shifted to 0 or +200 uV), all normal beats.")
    print("  |error| median / p95 (uV):")
    cols = [("all", S0), ("next to ectopic/gap", S0[S0.near]), ("away", S0[~S0.near]),
            ("PR drift > 30 uV", S0[S0.wander > STABLE]), ("PVC subgroup", S0[S0.group == "PVC"]),
            ("drift subgroup", S0[S0.group == "drift"])]
    print(f"  {'operator':32s}" + "".join(f"{c:>24s}" for c, _ in cols) + f"{'FN200@100':>12s}")
    MS = pair_medians(S)
    st95 = {}
    for op in ops:
        cells = []
        for c, sub in cols:
            v = np.abs(sub[op].values) * 1e3
            cells.append(f"{np.median(v):7.1f} / {np.percentile(v, 95):7.1f}" if len(v) else "n/a")
        fn = detection(MS, op)["FN200@100"]
        st95[op] = (np.percentile(np.abs(S0[op]), 95), np.percentile(np.abs(S0[S0.near][op]), 95), fn)
        print(f"  {op:32s}" + "".join(f"{c:>24s}" for c in cells) + f"{fn * 100:10.1f} %")
    print("  95 % CI (bootstrap by record) of the p95 of |error| (all and next to ectopic/gap) and of FN200@100:")
    c1 = boot_many({op: (lambda B, op=op: np.percentile(np.abs(B[op]), 95)) for op in ops},
                   {r: g for r, g in S0.groupby("ecg_id")})
    c1n = boot_many({op: (lambda B, op=op: np.percentile(np.abs(B[B.near][op]), 95) if B.near.any() else np.nan)
                     for op in ops}, {r: g for r, g in S0[S0.near].groupby("ecg_id")})
    c2 = boot_many({op: (lambda B, op=op: detection(B, op)["FN200@100"]) for op in ops},
                   {r: g for r, g in MS.groupby("ecg_id")})
    for op in ops:
        print(f"  {op:32s} p95 {st95[op][0] * 1e3:6.1f} [{c1[op][0] * 1e3:5.1f}, {c1[op][1] * 1e3:6.1f}] uV   "
              f"next {st95[op][1] * 1e3:6.1f} [{c1n[op][0] * 1e3:5.1f}, {c1n[op][1] * 1e3:6.1f}] uV   "
              f"FN200@100 {st95[op][2] * 100:5.1f} % [{c2[op][0] * 100:4.1f}, {c2[op][1] * 100:5.1f}]")

    # ------------------------------------------------------------------ figure
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.5), constrained_layout=True)
    w = 0.18
    keys = [k for k in det[ops[0]] if k.startswith("sens")] + ["spec"]
    for k, key in enumerate(keys):
        axs[0].bar(np.arange(len(ops)) + (k - 1.5) * w, [det[o][key] * 100 for o in ops], w,
                   label=("Specificity (truth 0)" if key == "spec" else f"Sensitivity, {key[4:]} µV"))
    axs[0].set_xticks(range(len(ops)), [LABELS[o].replace(" ", "\n", 2) for o in ops], fontsize=7)
    axs[0].set_ylabel("% of record-lead pairs (threshold ±50 µV)"); axs[0].set_ylim(0, 105)
    axs[0].legend(fontsize=7, loc="lower left"); axs[0].set_title("Semi-synthetic NORM, known ST")
    dat = [np.abs(S0[S0.near][op].values) * 1e3 + 0.1 for op in ops]
    axs[1].boxplot(dat, whis=(5, 95), showfliers=False)
    axs[1].set_yscale("log"); axs[1].axhline(25, color="g", ls=":", lw=1); axs[1].axhline(100, color="r", ls="--", lw=1)
    axs[1].set_xticks(range(1, len(ops) + 1), [LABELS[o].replace(" ", "\n", 2) for o in ops], fontsize=7)
    axs[1].set_ylabel("|ST error| (µV); box p25-p75, whiskers p5-p95")
    axs[1].set_title("Stress stratum: normal beats next to an ectopic beat or detector gap")
    fig.savefig("figs/ptbxl_semisynthetic_stress.png", dpi=130); plt.close(fig)

    print("\n== 8. Checks of sections 6 and 7 ==")
    good = [op for op in ops if op != MED]
    check("semi-synthetic: LTI, wavelet and spline detect >= 99 % of -100, +100 and +200 uV with specificity >= 99 %",
          all(v >= 0.99 for op in good for k, v in det[op].items() if k != "FN200@100"),
          str({op: round(float(min(v for k, v in det[op].items() if k != "FN200@100")), 3) for op in good}))
    check("semi-synthetic: the gated median loses > 20 % of the +200 uV elevations (100 uV threshold) "
          "and the others <= 1 %", det[MED]["FN200@100"] > 0.20 and all(det[op]["FN200@100"] <= 0.01 for op in good),
          f"{det[MED]['FN200@100']:.1%}")
    fn_st = {op: st95[op][2] for op in ops}
    check("stress: the gated median loses > 20 % of +200 uV and the others <= 1 %",
          fn_st[MED] > 0.20 and all(fn_st[op] <= 0.01 for op in good), f"{fn_st[MED]:.1%}")
    sp = "PR spline (detector)"
    check("stress: next to ectopic beats or gaps, the p95 of the spline is not more than 20 % above that of "
          "the unfiltered signal", st95[sp][1] <= 1.2 * st95[REF][1],
          f"{st95[sp][1] * 1e3:.1f} against {st95[REF][1] * 1e3:.1f} uV")
    return D, M, S, MS, det, st95


if __name__ == "__main__":
    sys.exit(main())
