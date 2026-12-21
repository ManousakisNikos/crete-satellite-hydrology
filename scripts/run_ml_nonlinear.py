import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from prepare_ml_features import NUMERIC, CATEGORICAL, CONTEXT
from run_ml_baselines import KEYS, FOLDS, MODELS, fit_predict, validate, weights, summarize

TREE_MODELS = ['seasonal_rf', 'satellite_rf', 'seasonal_gb', 'satellite_gb']
ALL_MODELS = MODELS + TREE_MODELS


def tree_pipeline(sensor, model):
    if model not in TREE_MODELS:
        raise ValueError('Unknown tree model')
    satellite = model.startswith('satellite_')
    numeric = CONTEXT + (NUMERIC[sensor] if satellite else [])
    categorical = ['station_id'] + (CATEGORICAL[sensor] if satellite else [])
    if model.endswith('_rf'):
        estimator = RandomForestRegressor(n_estimators=200, max_depth=5, min_samples_leaf=10, random_state=42, n_jobs=1)
    else:
        estimator = GradientBoostingRegressor(n_estimators=100, learning_rate=0.05, max_depth=2, min_samples_leaf=10, random_state=42)
    pipe = Pipeline([
        ('features', ColumnTransformer([
            ('numeric', 'passthrough', numeric),
            ('categorical', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical)
        ])),
        ('model', estimator)
    ])
    return pipe, numeric + categorical


def predict(train, valid, sensor, model):
    if model in MODELS:
        return fit_predict(train, valid, sensor, model)
    if train.empty or valid.empty or train.acquisition_date.max() >= valid.acquisition_date.min():
        raise ValueError('Invalid chronological split')
    if not set(valid.station_id).issubset(train.station_id):
        raise ValueError('Validation station absent from training')
    reference = train.drop_duplicates(KEYS).groupby('station_id').water_level.mean()
    pipe, columns = tree_pipeline(sensor, model)
    pipe.fit(train[columns], train.water_level.to_numpy() - train.station_id.map(reference).to_numpy(), model__sample_weight=weights(train).to_numpy())
    return valid.station_id.map(reference).to_numpy() + pipe.predict(valid[columns])


def evaluate(frame, sensor):
    frame = validate(frame, sensor)
    predictions = []
    for start, end in FOLDS:
        train = frame.loc[frame.acquisition_date < pd.Timestamp(start)]
        valid = frame.loc[frame.acquisition_date.between(pd.Timestamp(start), pd.Timestamp(end))]
        for model in ALL_MODELS:
            rows = valid[KEYS + ['station_name', 'water_level']].copy()
            rows['prediction'] = predict(train, valid, sensor, model)
            daily = rows.groupby(KEYS + ['station_name'], as_index=False).agg(water_level=('water_level', 'first'), prediction=('prediction', 'mean'), acquisitions=('prediction', 'size'))
            daily['sensor'] = sensor
            daily['model'] = model
            daily['fold'] = start
            daily['train_days'] = train[KEYS].drop_duplicates().shape[0]
            predictions.append(daily)
    return pd.concat(predictions, ignore_index=True)


def compare(predictions):
    summary = summarize(predictions, ['sensor', 'model'])
    reference = summary.set_index(['sensor', 'model']).macro_station_mae
    season = []
    matched = []
    for row in summary.itertuples():
        base = reference.loc[(row.sensor, 'seasonal_ridge')]
        season.append(1 - row.macro_station_mae / base if base > 0 else np.nan)
        if row.model.startswith('satellite_'):
            base = reference.loc[(row.sensor, row.model.replace('satellite_', 'seasonal_', 1))]
            matched.append(1 - row.macro_station_mae / base if base > 0 else np.nan)
        else:
            matched.append(np.nan)
    summary['skill_vs_seasonal_ridge'] = season
    summary['skill_vs_matched_seasonal'] = matched
    return summary


def main(root):
    source = root / 'data' / 'processed' / 'ml_features' / 'water_level_v1'
    out = root / 'outputs' / 'reports' / 'ml_nonlinear' / 'validation_2018'
    predictions = pd.concat([evaluate(pd.read_csv(source / f'train_2018_{sensor}.csv'), sensor) for sensor in NUMERIC], ignore_index=True)
    summary = compare(predictions)
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / 'validation_summary.csv', index=False)
    summarize(predictions, ['sensor', 'model', 'fold']).to_csv(out / 'validation_by_fold.csv', index=False)
    summarize(predictions, ['sensor', 'model', 'station_id', 'station_name']).to_csv(out / 'validation_by_station.csv', index=False)
    predictions.to_csv(out / 'validation_predictions.csv', index=False)
    print(summary.round(4).to_string(index=False))
    print('Saved:', out)
    print('2018 only. Fixed hyperparameters. No 2026 test file read. No final model selected.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    main(parser.parse_args().root)
