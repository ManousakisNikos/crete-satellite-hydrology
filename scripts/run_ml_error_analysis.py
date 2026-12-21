import argparse
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ['station_id', 'acquisition_date']
META = ['station_name', 'water_level']
MODELS = ['context', 'availability', 'S1', 'S2', 'S3', 'fusion']


def compare(train, predictions):
    train = train[KEYS + META].copy()
    predictions = predictions[KEYS + META + ['retrospective_no_flag', 'variant', 'prediction']].copy()
    for frame in [train, predictions]:
        frame['acquisition_date'] = pd.to_datetime(frame.acquisition_date, errors='raise')
        if frame.isna().any().any():
            raise ValueError('Missing data')
    if train.duplicated(KEYS).any() or predictions.duplicated(KEYS + ['variant']).any():
        raise ValueError('Duplicate station-day or prediction')
    if not train.acquisition_date.dt.year.eq(2018).all() or not predictions.acquisition_date.dt.year.eq(2026).all():
        raise ValueError('Unexpected year')
    if set(predictions.variant) != set(MODELS):
        raise ValueError('Unexpected model coverage')
    if predictions.groupby(KEYS).variant.nunique().ne(len(MODELS)).any():
        raise ValueError('Incomplete prediction coverage')
    if predictions.groupby(KEYS)[META + ['retrospective_no_flag']].nunique().gt(1).any().any():
        raise ValueError('Conflicting station-day metadata')
    if not np.isfinite(train.water_level).all() or not np.isfinite(predictions[['water_level', 'prediction']]).all().all():
        raise ValueError('Non-finite values')
    if not set(predictions.station_id).issubset(train.station_id):
        raise ValueError('Unknown station')
    daily = predictions.pivot(index=KEYS + META + ['retrospective_no_flag'], columns='variant', values='prediction').reset_index()
    daily.columns.name = None
    flags = daily.retrospective_no_flag.astype(str).str.lower()
    if not flags.isin(['true', 'false', '1', '0']).all():
        raise ValueError('Invalid retrospective flags')
    daily['retrospective_no_flag'] = flags.isin(['true', '1'])
    reference = train.groupby('station_id').water_level.mean()
    daily['station_mean'] = daily.station_id.map(reference)
    summary = []
    stations = []
    for subset, frame in [('all', daily), ('no_flag', daily[daily.retrospective_no_flag])]:
        if frame.empty:
            raise ValueError('Empty evaluation subset')
        for model in ['station_mean'] + MODELS:
            errors = frame[KEYS + ['station_name']].copy()
            errors['error'] = frame[model] - frame.water_level
            errors['absolute_error'] = errors.error.abs()
            errors['squared_error'] = errors.error ** 2
            by = errors.groupby(['station_id', 'station_name']).agg(station_days=('error', 'size'), mae=('absolute_error', 'mean'), mse=('squared_error', 'mean'), bias=('error', 'mean')).reset_index()
            by['rmse'] = np.sqrt(by.pop('mse'))
            by['subset'] = subset
            by['model'] = model
            stations.append(by)
            summary.append(dict(subset=subset, model=model, station_days=len(frame), stations=len(by), mae=errors.absolute_error.mean(), rmse=np.sqrt(errors.squared_error.mean()), macro_station_mae=by.mae.mean()))
    summary = pd.DataFrame(summary)
    baselines = summary.loc[summary.model.eq('station_mean')].set_index('subset').macro_station_mae
    denom = summary.subset.map(baselines)
    summary['skill_vs_station_mean'] = 1 - summary.macro_station_mae / denom.replace(0, np.nan)
    shift = train.groupby(['station_id', 'station_name']).water_level.agg(['count', 'mean', 'median', 'min', 'max']).add_prefix('train_').join(daily.groupby(['station_id', 'station_name']).water_level.agg(['count', 'mean', 'median', 'min', 'max']).add_prefix('test_'), how='inner').reset_index()
    shift['mean_change'] = shift.test_mean - shift.train_mean
    return summary, pd.concat(stations, ignore_index=True), shift


def main(root):
    train = pd.read_csv(root / 'outputs/reports/ml_fusion/validation_2018/daily_features_2018.csv')
    predictions = pd.read_csv(root / 'outputs/reports/ml_final_evaluation/test_2026/fusion/test_predictions.csv')
    summary, stations, shift = compare(train, predictions)
    out = root / 'outputs/reports/ml_error_analysis/test_2026'
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / 'matched_baseline_summary.csv', index=False)
    stations.to_csv(out / 'matched_baseline_by_station.csv', index=False)
    shift.to_csv(out / 'target_shift_by_station.csv', index=False)
    print(summary.round(4).to_string(index=False))
    print('\nTARGET SHIFT')
    print(shift[['station_name', 'train_count', 'test_count', 'train_mean', 'test_mean', 'mean_change']].round(4).to_string(index=False))
    print('Saved:', out)
    print('Post-hoc diagnostics only. No model selection, tuning, or refit.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    main(parser.parse_args().root)
