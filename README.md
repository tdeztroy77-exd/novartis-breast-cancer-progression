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

## Repo layout

```
run_baseline.py          Train, cross-validate, write submission.csv
src/data.py              Load train/test and the 8 extra tables
src/features.py          Patient-level feature engineering from the extra tables
src/evaluate.py          Harrell C-index and domain-stratified C-index
src/model.py             Preprocessor, Cox fit/predict, 5-fold CV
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

## Kaggle notebook

`notebooks/novartis_baseline.ipynb` contains the same pipeline in one notebook.
Upload it to Kaggle, attach the competition data, and commit. It reads all files
from `/kaggle/input/novartis-breastcancer`, writes `/kaggle/working/submission.csv`,
and does not hard-code test row counts or IDs.

## Results

Fill this table after each run.

| Version | Model | OOF C-index (5-fold) | Public LB | Notes |
| --- | --- | --- | --- | --- |
| baseline | Cox PH | _to run_ | _to submit_ | all features + table summaries |

## Notes and next steps

- 60 study-specific columns (for example `THERAPY5`) are all zero in train but active
  for trial patients in the hidden test set. A model trained only on `STUDYTYPE = 2`
  cannot learn them yet. This is the main gap to close.
- Ideas after the baseline: stronger survival models (Random Survival Forest,
  Gradient Boosting with Cox objective), better feature selection, extra table
  trends (last minus first), and a study-shift strategy for `STUDYTYPE = 1`.
- Do not commit or upload the competition data. It is subject to the competition rules.
