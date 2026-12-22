# Source data and analysis contract

## Releases

All study recordings came from open PhysioNet releases. The extracted measurements and aggregate summaries are transformations of subsets of the original data. LUDB has a separate licence below. For the other releases, retain attribution under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

- Wagner et al., [PTB-XL 1.0.3](https://doi.org/10.13026/kfzx-aw45). Use the 500 Hz records. Map each SCP statement via the release's diagnostic flag and diagnostic class. Keep any ECG with a diagnostic class and assign 1 if any class is CD, including mixed diagnoses. Retain the supplied patient folds.
- Zheng, Guo and Chu, [ECG-Arrhythmia 1.0.0](https://doi.org/10.13026/wgex-er52). Use the diagnostic codes in each header.
- Perez Alday et al., [PhysioNet Challenge 2020, 1.0.2](https://doi.org/10.13026/dvyd-kd57). Georgia public training records only.
- Reyna et al., [2021 Challenge](https://doi.org/10.13026/34va-7q14). The expanded proxy in prepare.py adds nine codes from the [official scored and unscored mappings](https://github.com/physionetchallenges/evaluation-2021). This is a study-specific mapping, not an adjudicated clinical endpoint.
- Kalyakulina et al., [LUDB 1.0.1](https://doi.org/10.13026/eegm-h675). The 200 previously examined recordings were used for duplicate exclusion and a separate QRS measurement check. They did not enter classifier training or the external review samples. The LUDB results contain information from the Lobachevsky University Electrocardiography Database, made available under the [Open Data Commons Attribution License v1.0](https://opendatacommons.org/licenses/by/1-0/). Automated durations, errors and matched-beat summaries are derived quantities.

The paired measurements use [ECGdeli](https://pypi.org/project/ecgdeli/1.0.0/) and [wavedet](https://pypi.org/project/wavedet/0.1.0/) through the study adapter. Use the original data resources to obtain recordings independently.

## Selection before extraction

The caller constructs manifests. Functions in prepare.py implement ordering, physical-signal fingerprinting and the archive-range filter. Store the fingerprint of each included waveform, even if a later measurement step fails. Use only finite, nonflat, 5000 × 12 waveforms at 500 Hz. Exclude exact matches after rounding mV values to six decimal places. This cannot exclude all repeated patients.

1. Seed the exclusion set with all 21,799 PTB-XL waveforms and the 200 LUDB waveforms. For development take 17,084 eligible ECGs in folds 1–8 and 2,146 in fold 9. Fold 10 had already been examined.
2. Order ECG-Arrhythmia file stems using sample_order with cohort earlier. Skip duplicate or ineligible waveforms until 3,000 have been reserved. Remove those filenames and add the fingerprints to the exclusion set. Order remaining candidates using cohort js. Select the first 6,000 eligible distinct records. Three duplicates were skipped. One ECG failed the paired lead requirement, yielding 5,999.
3. Start from the [original versioned ZIP](https://physionet.org/content/challenge-2020/get-zip/1.0.2/). The byte-range restriction depends on the original compressed file layout. In the Georgia folder require both the .mat and .hea entries to pass georgia_available. The 2,921 candidates were ordered using cohort ga. Skip duplicates against all previous samples, including the new ECG-Arrhythmia sample, and incompatible lengths. Of 2,500 retained ECGs, reserve 500 for local calibration and use the next 2,000 for testing. Do not recalibrate for the primary analysis.
4. Only after sample selection, sort each final manifest by numeric recording ID for analysis. The original external IDs were the numeric part of the file stem. Use distinct IDs within each sample. Keep test and calibration files separate.

## Input schema

CSV paths are relative to the manifest directory. Provide a WFDB stem without extension, or a .npy file containing physical mV as an array with columns I, II, III, aVR, aVL, aVF and V1–V6. Use full-precision physical samples. In particular, convert Georgia digital values using each channel's baseline and gain. If a WFDB reader cannot load a .mat header, convert the corresponding 12 by 5000 val array to mV and transpose before saving locally.

| Manifest | Columns |
|---|---|
| PTB-XL | id, path, label, fold, patient |
| External | id, path, codes (a quoted list of SNOMED CT codes) or a binary label column |

The resulting NPZ arrays contain ids, source and replacement (n × 40), flag (n), wave (n × 192 × 12) and labels (n), plus fold and patient for training. Wave is the transformed median beat, not the original trace. The [feature order](weights/source.json) uses milliseconds for intervals and millivolts for amplitudes. Missing measurements are NaN. The binary flag requires at least six leads with PR support for half their accepted beats.

## Reproduction environment

Original fitting used Python 3.10.0 and CPU TensorFlow with deterministic operations, TF intra-op threads 3, inter-op threads 1, other numerical thread pools limited to one, PYTHONHASHSEED=0 and CUDA disabled. Measurement ran separately in Python 3.12.2. The reader used for independent signal checks was WFDB 4.1.2. Recording acquisition, cross-cohort exclusions and conversion of release-specific metadata into local CSVs remain data preparation steps.

The results directory contains aggregate tables. js and ga are site abbreviations. raw denotes unchanged transfer, compact the QRS correction, tab the feature ensemble, cnn the hybrid ensemble and tiny the small hybrid. Rates are fractions. Interpret the signed differences using the comparator column. Counts from different overlapping strata must not be added.
