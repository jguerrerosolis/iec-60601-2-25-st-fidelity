# When is the IEC 60601-2-25 impulse test sufficient for ST-segment fidelity?

Code for the article *When is the IEC 60601-2-25 impulse test sufficient for ST-segment fidelity? Bounds for linear baseline-wander filters and conformance gaps for beat-gated methods*.

IEC 60601-2-25 (clause 201.12.4.107.1) gives two ways to show the low-frequency response of an electrocardiograph:

1. **201.12.4.107.1.1:** sine and triangle tests plus an impulse test. A 3 mV, 100 ms pulse must not displace the trace by more than 0.1 mV, and the slope after it must stay below 0.30 mV/s.
2. **201.12.4.107.1.2:** seven calibration ECGs, with the ST level within ±25 µV and an ST slope of at most 0.05 mV/s.

Annex AA says the impulse test is enough to protect the ST segment and that the two routes are equivalent. This code checks those claims analytically, on synthetic signals and on PTB-XL.

## Main results

- **Causal linear filters with a monotone kernel (Theorem 1).** Passing the impulse test bounds the ST error by 0.1 mV · |A_q| / (0.3 mV·s), where A_q is the net QRS area, plus small terms. The bound is explicit, at most about twice the exact worst case found by linear programming, and extends to zero-phase filters (Corollary 3) and to beat trains.
- **Large-area QRS complexes are the exception.** In PTB-XL, V2 and V3 in left bundle branch block reach 0.3 mV·s at the 95th percentile, which is where the bound stops guaranteeing 0.1 mV.
- **0.67 Hz.** No linear 0.67 Hz filter passes the impulse route (Proposition 0).
- **The two routes are not equivalent (Proposition 1).** The classic 0.05 Hz high-pass passes the impulse test and fails the calibration route on ST slope. A zero-phase Butterworth at 0.45 Hz does the opposite.
- **The monotone kernel is necessary (Proposition 2).** A linear filter with a 10 Hz all-pass section passes the whole impulse route and shifts the ST by 122 µV.
- **Beat-gated methods are invisible to the impulse test (Proposition 3).** A method that acts only when it detects beats passes the impulse route like the identity, provided its detector ignores the test signals. A gated cascaded median erases a 200 µV ST elevation at 60 bpm.
- **PR-knot spline (Proposition 4).** The error grows with drift curvature and with the square of the knot spacing. An early PVC can put its knot on the preceding T wave and shift the ST of the previous beat by up to 154 µV without any drift.
- **PTB-XL, 600 records.** On semi-synthetic NORM records with a known ST deviation, every method except the gated median detects at least 99.5 % of the deviations. The gated median brings 47.7 % (95 % CI 41.7 to 53.3) of +200 µV elevations below 100 µV, against at most 0.2 % for the other methods. In a stress stratum with frequent PVCs or annotated drift it does so in 28.7 % of cases.

## Files

| File | Content |
|---|---|
| `ecgst.py` | Synthetic beat, ST measurement, IEC tests (impulse, A, E), bounds and the exact worst case by linear programming |
| `cal_ecg.py` | Reconstruction of the calibration ECGs and evaluator for route 201.12.4.107.1.2, including the overshoot criterion |
| `nonlinear.py` | Cascaded median, PR-knot spline, wavelet baseline removal and the beat-gated variant |
| `phase1.py` | Theorem 1, Lemma 1 and the first counterexample |
| `phase1b_067hz.py` | Proposition 0: zero-phase filters at 0.67 Hz and the compatible region |
| `phase2.py` | Corollaries 3 and 4, Propositions 1 to 3, conformance matrix and vulnerability maps |
| `phase4.py` | Proposition 4 (PR-knot spline, drift and PVCs) and the QRS detectors on the IEC test signals |
| `ptbxl_eval.py` | PTB-XL evaluation with a real beat detector, semi-synthetic data with known ST, and the stress stratum |
| `run_all.py` | Runs every step and checks that each one exits without failures |
| `output_*.txt` | Reference output of each step |
| `figs/` | Figures used in the article |

## Requirements

Python 3.10 or later:

```
pip install -r requirements.txt
```

`requirements.txt` lists the versions used for the article.

## Reproducing the results

```
python run_all.py
```

On the first run, `ptbxl_eval.py` downloads from PhysioNet only the PTB-XL metadata and the 600 selected records (about 48 MB) and caches them in `data/ptbxl/`. A full run takes about 8 minutes. Each step writes its output to `output_<step>.txt`. The scripts assert every result reported in the article, so `run_all.py` fails if any of them stops reproducing.

## Data

PTB-XL v1.0.3 (Wagner et al. 2020) is available from PhysioNet under the Creative Commons Attribution 4.0 licence. The official IEC calibration ECGs (CTS database) are commercial and were not used; `cal_ecg.py` rebuilds them from the reference tables in annex HH.

## Licence and citation

The code is released under the MIT licence (`LICENSE`). Citation metadata are in `CITATION.cff`. Archived versions are on Zenodo: [doi:10.5281/zenodo.24720864](https://doi.org/10.5281/zenodo.24720864).

## Limitations

- The calibration ECGs are reconstructions. The verdicts hold across six shape variants, but a definitive verdict needs the official CTS signals.
- The true ST level of the original PTB-XL records is unknown. The semi-synthetic data take the ST of the median beat as the truth, and each record lasts 10 s.
- Beat detection is automatic, and ectopic beats are found with a prematurity and width rule.
- Proposition 3 was checked with the two detectors in this repository only. The gated median is a model of a method, not a specific commercial product.
