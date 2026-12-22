# Effect of switching ECG measurement software on the classification of conduction disturbances

Research code for the paired ECGdeli → wavedet experiment. We kept one conduction-disturbance classifier and its operating threshold fixed while changing the program that supplied its measurements. We then tested whether a small model could find changed decisions within a fixed review budget.

If both decisions are available, compare them directly. The review model is useful to study the case in which only the replacement measurements and the original waveform are available for ranking. A change can improve or reduce agreement with the recorded diagnostic codes. The code has no clinical validation and must not guide patient care.

| External sample | Changed decisions | Proximity | Negatives first | Small hybrid | Hybrid ensemble |
|---|---:|---:|---:|---:|---:|
| ECG-Arrhythmia, 599 slots | 700 / 5,999 | 349 | 415 | 472 | 488 |
| Georgia, 200 slots | 287 / 2,000 | 106 | 162 | 178 | 178 |

Counts in the last four columns are changes captured within the same review budget. The negatives-first rule was added after examining the direction of switches.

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

Tests exercise the saved small model on synthetic input, missing values, tie handling, threshold conventions, bootstrap list refilling and aggregate counts. The three figures are drawn directly from the CSV and JSON summaries in [results](results). The tests do not reconstruct the record-level estimates from aggregate data.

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

## Post hoc analyses

[Directional ranking](directional.py) places negative replacement decisions first, then positive decisions, sorting each group by absolute distance from the threshold and breaking ties by recording ID. The programme uses labels and source decisions only for evaluation. Run it in the Python 3.10 research environment on each test split. The aggregate results for [ECG-Arrhythmia](results/js_directional.json) and [Georgia](results/ga_directional.json) include paired intervals in percentage points. Loss capture uses as its denominator all switches away from agreement with the diagnostic code.

```sh
python directional.py local/js.npz
python directional.py local/ga.npz
```

The small hybrid captured 57 and 16 more changes than the directional rule, respectively. The corresponding net increases in captured losses of code agreement were 30 and 1. Neither endpoint measures patient benefit.

[QRS validation](ludb_qrs.py) uses LUDB 1.0.1 separately. We compared each program with cardiologist-marked boundaries, first across eligible complexes and then on common beats within leads. Each of the 200 ECGs contributes one value per method. The [aggregate output](results/ludb_qrs.json) gives signed and absolute differences, paired median gaps and descriptive intervals. The annotations do not adjudicate the classifier's decisions.

Use the LUDB data directory containing the numbered records. With WFDB 4.1.2, annotation decoding requires NumPy 1.x. Use a pipe to read the annotations in the Python 3.10 environment and run the delineators in Python 3.12. The pipe carries record-level annotations. Keep its contents local. Run the following from the repository in the Python 3.10 research environment.

```sh
python -m pip install wfdb==4.1.2 numpy==1.26.4 scipy==1.12.0
python ludb_qrs.py local/ludb/data --export-marks | local/waves/bin/python ludb_qrs.py local/ludb/data --stdin-marks --workers 4
```

## What the code does

- [measure.py](measure.py) combines beat landmarks into 40 measurements and a P-wave support indicator. [prepare.py](prepare.py) checks within-file duplicates and applies the paired six-lead eligibility rule.
- [audit.py](audit.py) scores the identical source model on either feature set. The ranking function accepts the replacement and estimated margins plus tie-break IDs. Only evaluation uses the source decision or a code. Its paired percentile bootstrap resamples external records in ascending ID order, with 5,000 draws and seed 20261222. It refills the original number of review slots.
- [tiny_numpy.py](tiny_numpy.py) implements the 3,323-parameter hybrid and beat alignment. The optional quantised archive stores kernels in eight bits and restores them to floats for inference. [linear_score.py](linear_score.py) and [folded_score.py](folded_score.py) provide feature-only alternatives using the matching JSON files.
- [networks.py](networks.py), [baselines.py](baselines.py) and [train.py](train.py) contain the training objective and model specifications. The original measurements were obtained separately from the fits.

The release covers the main logistic experiment and the small model. Some secondary comparisons are supplied as aggregate tables only, including tree-teacher analyses and local recalibration. The earlier commercial analysis used existing exports and is outside this implementation. No commercial software, participant records, per-record predictions, private manifests or manuscript files are distributed here.

## Verification

The released scoring functions reproduced the changed, removed, introduced, captured and lost-match counts for both external samples, and the primary and review intervals. A CPU refit in the study environment reproduced the eight original neural weight sets exactly. These checks assess computational reproducibility on the original data. They provide no evidence of clinical safety.

## Acknowledgements

The author used OpenAI’s ChatGPT and Codex to write and test the analysis code.
