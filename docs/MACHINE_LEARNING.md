# Machine learning study

## Research question

Can local satellite features improve same-day water-level estimation over station identity and seasonality, and can those relationships transfer from 2018 to January–November 2026? This is a retrospective estimation experiment for known stations, not a forecast of future water level.

## Reproduction

Run these steps from the root after installing the full dependencies and configuring CDSE credentials. Preserve the original research snapshot if available: these commands may retrieve updated source data and overwrite generated reports. No bulk API requests are made by the ML scripts themselves.

```cmd
python main.py --ground-pipeline
python main.py --history --start 2018-01-01 --end 2018-12-31 --mode download
python main.py --history --start 2026-01-01 --end 2026-11-30 --mode download
python main.py --ground-qa
python main.py --training-readiness --start 2018-01-01 --end 2018-12-31
python main.py --training-readiness --start 2026-01-01 --end 2026-11-30
python main.py --ml prepare
python main.py --ml development
python main.py --ml evaluate
python main.py --ml errors
```

If completed history outputs already exist, use `--mode build` rather than download when a ground-join rebuild is intended; otherwise reuse the frozen master files without rebuilding. Run the two readiness audits against the matching ground QA snapshot. The development stage runs baselines, nonlinear models, tuning and fusion. Evaluation uses saved selections from development; it does not tune on test observations. The error-analysis stage uses existing predictions and 2018 daily features, not a refit.

## Features and cohort

Target: `water_level`. Seven stations with coverage in both periods: Αλμυρός, Βίαννος, ΙΓΜΕ, Κολένη, Μυλωνιανά, Τυμπάκι Α3 and Φ.Φανερωμένης. Excluded from the fixed ML cohort are Κέρη, Μοίρες and Φ.Μπραμιανών because of insufficient common target coverage; their records remain in the historical datasets. Cohort selection used coverage from both periods, a limitation of the held-out design.

The primary policy requires preliminary QA, a finite target and excludes S3 bright observations. Retrospective ground review flags are metadata only, not features or primary exclusions. A separate evaluation sensitivity analysis excludes flagged days. Predictor columns are restricted to the feature schema:

| Group | Predictors |
|---|---|
| Context | Station ID, sine/cosine of day of year with leap-year adjustment |
| S1 | VV/VH dB, VV−VH dB, local incidence angle, orbit direction and relative orbit |
| S2 | NDVI, B02 B03 B04 B05 B06 B07 B08 B8A B11 B12 |
| S3 | Oa01–Oa21 radiances |

Other ground observations and target-derived retrospective flags are not predictors. Platform metadata are preserved, not used as predictors in the single-sensor feature schema. Training station means are calculated from unique station-days and used as a reference for residual estimation. Acquisition weights sum to one per station-day within each single-sensor subset; daily predictions are averaged before scoring. The fusion stage aggregates daily medians, separates S1 ascending and descending inputs, encodes sensor availability and uses training-fitted missing-value handling. It permits partially available sensors without future interpolation.

## Time-separated development

Development uses expanding windows in 2018: training strictly precedes each validation block (May–June, July–August, September–October, November–December). The same block structure is used for model selection. Transformations and station references are fitted on training subsets only. Ridge, Random Forest and Gradient Boosting are compared with station-mean and seasonality controls. Tuning is a limited grid search (23 configurations per sensor across the single-sensor experiment, 36 across fusion variants), not exhaustive optimization. Macro station MAE is the selection objective. Validation scores after tuning are development scores, not unbiased final estimates.

After selections are frozen, models are fitted using full 2018 training data and tested on the fixed 2026 period. Do not retune against the published 2026 scores or treat them as an unseen test for subsequent model choices. New hypotheses should be separately registered and evaluated on additional untouched data.

## Metrics

For daily observation y and estimate p, absolute error is |p − y|. MAE averages absolute errors; RMSE is the square root of the mean squared error. Macro station MAE first calculates MAE within each station and then averages these station-specific errors with equal weight. Relative skill = 1 − (model macro MAE / baseline macro MAE); positive indicates improvement. Compare models on identical station-days. Single-sensor test cohorts differ, so their absolute scores are not a direct sensor ranking.

Feature schema and counts: `data/processed/ml_features/water_level_v1/`. Development selections: `outputs/reports/ml_tuning/validation_2018/` and `outputs/reports/ml_fusion/validation_2018/`. Final predictions, station/month breakdowns and sensitivity scores: `outputs/reports/ml_final_evaluation/test_2026/`. Matched station-mean and target-shift diagnostics: `outputs/reports/ml_error_analysis/test_2026/`.
