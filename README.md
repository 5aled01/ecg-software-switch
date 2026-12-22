# Auditing ECG classifier decisions after a change in measurement software

Research code for the paired ECGdeli → wavedet experiment. We kept one conduction-disturbance classifier and its operating threshold fixed while changing the program that supplied its measurements. We then tested whether a small model could find changed decisions within a fixed review budget.

If both decisions are available, compare them directly. The review model is useful to study the case in which only the replacement measurements and the original waveform are available for ranking. A change can improve or reduce agreement with the recorded diagnostic codes. The code has no clinical validation and must not guide patient care.

| External sample | Changed decisions | Found by proximity | Found by small hybrid | Found by hybrid ensemble |
|---|---:|---:|---:|---:|
| ECG-Arrhythmia, 599 slots | 700 / 5,999 | 349 | 472 | 488 |
| Georgia, 200 slots | 287 / 2,000 | 106 | 178 | 178 |

The primary comparison was feature ensemble versus compact QRS correction on ECG-Arrhythmia. The difference in disagreement was −0.50 percentage points (95% paired interval −1.20 to +0.20). The testing sequence stopped there. Waveform results are exploratory. Georgia was a convenience sample. Neither review nor downstream patient benefit was tested in a clinical setting.

## Run without ECG data

Use Python 3.10. The small model needs only NumPy and SciPy. No network or dataset is required after installation.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m pip install matplotlib==3.8.3
python figures.py runs/figures
```

Tests exercise the saved small model on synthetic input, missing values, tie handling, threshold conventions, bootstrap list refilling and aggregate counts. The three figures are drawn directly from the CSVs in [results](results). The tests do not reconstruct the record-level estimates from aggregate data.

## Run with local recordings

1. Obtain the public releases in [DATA.md](DATA.md). Keep the recordings outside version control. Prepare separate manifests for development and each test sample.
2. Use **Python 3.12 in a separate environment** for extraction. The published version of wavedet requires a newer NumPy than the TensorFlow training environment.
3. Use the Python 3.10 research environment for fitting, ensemble scoring and intervals. The small model can be scored without TensorFlow.

```sh
python3.12 -m venv local/waves
local/waves/bin/python -m pip install -r requirements-measure.txt
local/waves/bin/python prepare.py local/ptb.csv local/ptb.npz
local/waves/bin/python prepare.py local/js.csv local/js.npz
local/waves/bin/python prepare.py local/ga.csv local/ga.npz

# In the Python 3.10 environment
python audit.py local/js.npz
python -m pip install -r requirements-research.txt
python audit.py local/js.npz --intervals
python audit.py local/ga.npz --intervals
python train.py local/ptb.npz runs/refit
```

The last command requires a new output directory. It fits the logistic teacher, the compact map, three feature networks, three hybrids, the small hybrid and the waveform-only ablation. It uses folds 1–8 for estimation and fold 9 for threshold selection and early stopping. It never overwrites the supplied weights. The audit reads **weights/** by default. Compare refitted arrays with the saved ones before substituting any files. Hardware, library versions and thread counts can affect floating-point results.

## What the code does

- [measure.py](measure.py) combines beat landmarks into 40 measurements and a P-wave support indicator. [prepare.py](prepare.py) checks within-file duplicates and applies the paired six-lead eligibility rule.
- [audit.py](audit.py) scores the identical source model on either feature set. The ranking function accepts the replacement and estimated margins plus tie-break IDs. Only evaluation uses the source decision or a code. Its paired percentile bootstrap resamples external records in ascending ID order, with 5,000 draws and seed 20261222. It refills the original number of review slots.
- [tiny_numpy.py](tiny_numpy.py) implements the 3,323-parameter hybrid and beat alignment. The optional quantised archive stores kernels in eight bits and restores them to floats for inference. [linear_score.py](linear_score.py) and [folded_score.py](folded_score.py) provide feature-only alternatives using the matching JSON files.
- [networks.py](networks.py), [baselines.py](baselines.py) and [train.py](train.py) contain the training objective and model specifications. The original measurements were obtained separately from the fits.

The release covers the main logistic experiment and the small model. Some secondary comparisons are supplied as aggregate tables only, including tree-teacher analyses and local recalibration. The earlier commercial analysis used existing exports and is outside this implementation. No commercial software, participant records, per-record predictions, private manifests or manuscript files are distributed here.

## Verification

The released scoring functions reproduced the changed, removed, introduced, captured and lost-match counts for both external samples, and the primary and review intervals. A CPU refit in the study environment reproduced the eight original neural weight sets exactly. These checks assess computational reproducibility on the original data. They provide no evidence of clinical safety.

## Acknowledgement

The underlying recordings are credited in [DATA.md](DATA.md). OpenAI ChatGPT and Codex assisted with coding, documentation and validation. See the respective projects for third-party software licences.
