# Novartis - Breast Cancer Progression Prediction

Baseline survival model for the Kaggle competition
[Novartis - Breast Cancer Progression Prediction](https://www.kaggle.com/competitions/novartis-breastcancer).

The task is to rank patients by the risk that their advanced breast cancer gets worse
(progression), using only their history and the first 99 days of treatment.

- **Target:** `PROGRESS` (event) and `PROGRESSDAY` (days to progression or last check).
- **Metric:** Domain-Stratified Harrell C-index. The C-index is computed inside each
  study type (`STUDYTYPE = 1` trial, `STUDYTYPE = 2` real-world registry) and averaged.
  Higher prediction = higher risk of earlier progression.
- **Splits:** `train.csv` has 1,146 observational patients (`STUDYTYPE = 2` only).
  The local `test.csv` has 6 placeholder patients. The real test has about 920
  patients from both study types.

## Model

1. **Features:** all `train.csv` columns, plus per-patient summaries from the 8 extra
   tables (`VS`, `ECOG`, `ECG`, `QS1`, `QS2`, `PriorMED`, `PriorRAD`, `PriorSUR`).
   For each longitudinal value we take last, first, mean, min, max as useful.
   Prior-therapy tables give counts, flags and dates.
2. **Preprocessing:** convert to numeric, median fill, add missing-value indicators
   for columns with 5%-95% missing, standard scale, drop constant columns (fit on
   training data only).
3. **Model:** penalized Cox proportional hazards (`lifelines.CoxPHFitter`). The
   penalizer is picked by 5-fold cross-validation with a fixed seed. Predictions are
   partial hazards: higher = higher risk.
4. **Validation:** because train has only `STUDYTYPE = 2`, CV uses plain Harrell's
   C-index. The same code computes the domain-stratified metric when both study types
   are present.

## Domain shift (trial patients)

Training data has only registry patients (`STUDYTYPE = 2`); the hidden test also has
trial patients (`STUDYTYPE = 1`). `src/domain.py` uses test features only (never test
labels) to adapt the model:

1. **Stable features** (on by default): keep only features whose distribution is
   stable across the two study types. Unstable features, such as study-specific
   columns that are all zero in train, are dropped.
2. **Medication segments** (on by default): segment trial patients by their `CMATC_*`
   medication profile. An optional segment risk prior can nudge risk between segments.
3. **Domain-classifier weights** (off by default): reweight training rows toward the
   trial distribution. They are off because they lowered the C-index in the
   pseudo-domain CV (see the table below).

The local test has only 3 trial rows, so the adaptation falls back to the plain
baseline locally. It runs on the real Kaggle test where trial rows are many.

## Repo layout

```
run_baseline.py          Train, cross-validate, write submission.csv
run_domain_shift.py      Domain-adapted Cox model (local CSV only, no submit)
run_domain_cv.py         Pseudo-domain CV for the domain-shift tools
src/data.py              Load train/test and the 8 extra tables
src/features.py          Patient-level feature engineering from the extra tables
src/evaluate.py          Harrell C-index and domain-stratified C-index
src/model.py             Preprocessor, Cox fit/predict, 5-fold CV
src/domain.py            Domain weights, stable features, medication segments
src/domain_cv.py         Pseudo-domain CV for the domain-shift tools
notebooks/novartis_baseline.ipynb   Self-contained Kaggle notebook (internet off)
tools/build_notebook.py  Rebuild the notebook from src/ modules
requirements.txt
```

## Quick start (local)

1. Accept the competition rules on Kaggle, then download all data (about 1.2 MB)
   into `./data`:

   ```bash
   pip install -r requirements.txt
   kaggle competitions download -c novartis-breastcancer -p data
   cd data && unzip novartis-breastcancer.zip && cd ..
   ```

2. Run the baseline:

   ```bash
   python run_baseline.py --data-root data --out submission.csv
   ```

   The script prints the C-index for each penalizer value, the out-of-fold score,
   and writes `submission.csv` with columns `USUBJID,prediction`.

3. Run the domain-shift model (local file only, never submits):

   ```bash
   python run_domain_shift.py --data-root data --out submission_domain_shift.csv
   ```

   Add `--weights` to enable domain-classifier weights, `--segment-prior` to enable
   the experimental segment risk prior, or `--no-stability` to disable the
   stable-feature filter.

4. Measure the domain-shift tools with a pseudo-domain CV on the training data:

   ```bash
   python run_domain_cv.py --data-root data --penalizer 0.1 --out outputs/domain_shift_cv.csv
   ```

   Add `--max-steps 10` if a fit does not converge in time.

## Kaggle notebook

`notebooks/novartis_baseline.ipynb` contains the same pipeline in one notebook.
Upload it to Kaggle, attach the competition data, and commit. It reads all files
from `/kaggle/input/novartis-breastcancer`, writes `/kaggle/working/submission.csv`,
and does not hard-code test row counts or IDs.

## Results

Fill this table after each run.

| Version | Model | OOF C-index (5-fold) | Public LB | Notes |
| --- | --- | --- | --- | --- |
| baseline | Cox PH | 0.5953 | _to submit_ | all features + table summaries, penalizer 0.01 |

Domain-shift pseudo-domain CV (4 pseudo study types inside train, Harrell C-index on
the held-out pseudo-domain):

| Variant | Domain 0 (n=241) | Domain 1 (n=607) | Domain 2 (n=74) | Domain 3 (n=224) | Mean | Gain vs base |
| --- | --- | --- | --- | --- | --- | --- |
| base | 0.5759 | 0.5744 | 0.5927 | 0.6187 | 0.5904 | 0.0000 |
| weights | 0.4825 | 0.5581 | 0.4723 | 0.4931 | 0.5015 | -0.0889 |
| stable | 0.5772 | 0.5808 | 0.6335 | 0.6079 | 0.5998 | +0.0094 |
| weights+stable | 0.4919 | 0.5689 | 0.5076 | 0.5591 | 0.5319 | -0.0586 |

Domain 2 used a 10-step cap because the fit did not converge (quasi-separation in
some columns). Those Domain 2 numbers are approximate. Stable features give a small
gain; domain-classifier weights hurt.

Model comparison (Cox PH ridge vs. HistGradientBoosting survival, same 5 folds,
penalizer 0.01). The boosted model underperformed Cox.

| Model | OOF C-index (5-fold) | Mean fold | Notes |
| --- | --- | --- | --- |
| Cox PH (ridge) | 0.5928 | 0.5925 | warning-based column drop |
| HistGradientBoosting | 0.5783 | 0.5801 | scikit-learn only |

## Notes and next steps

- 60 study-specific columns (for example `THERAPY5`) are all zero in train but active
  for trial patients in the hidden test set. A model trained only on `STUDYTYPE = 2`
  cannot learn them yet. This is the main gap to close.
- Ideas after the baseline: stronger survival models (Random Survival Forest,
  Gradient Boosting with Cox objective), better feature selection, extra table
  trends (last minus first), and a study-shift strategy for `STUDYTYPE = 1`.
- Domain-classifier weights are off by default; stable features are on by default.
- Do not commit or upload the competition data. It is subject to the competition rules.
- Nothing has been submitted to Kaggle.