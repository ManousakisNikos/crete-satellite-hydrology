import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from prepare_ml_features import NUMERIC, CATEGORICAL, CONTEXT

KEYS = ['station_id', 'acquisition_date']
FOLDS = [('2018-05-01', '2018-06-30'), ('2018-07-01', '2018-08-31'), ('2018-09-01', '2018-10-31'), ('2018-11-01', '2018-12-31')]
MODELS = ['station_mean', 'seasonal_ridge', 'satellite_ridge']


def weights(frame):
    return 1.0 / frame.groupby(KEYS).water_level.transform('size')


def validate(frame, sensor):
    frame = frame.copy()
    frame['acquisition_date'] = pd.to_datetime(frame.acquisition_date, format='%Y-%m-%d', errors='raise')
    if frame.empty or not frame.acquisition_date.dt.year.eq(2018).all():
        raise ValueError('Only 2018 training data permitted')
    if frame.duplicated(KEYS + ['image_file']).any() or frame.groupby(KEYS).water_level.nunique().gt(1).any():
        raise ValueError('Duplicate acquisition or inconsistent target')
    if frame[['station_id', 'station_name'] + CATEGORICAL[sensor]].isna().any().any():
        raise ValueError('Missing category')
    if not np.isfinite(frame[['water_level'] + CONTEXT + NUMERIC[sensor]].to_numpy(dtype=float)).all():
        raise ValueError('Non-finite target or features')
    for col in ['station_id'] + CATEGORICAL[sensor]:
        frame[col] = frame[col].astype(str)
    return frame


def fit_predict(train, valid, sensor, model):
    if train.empty or valid.empty or train.acquisition_date.max() >= valid.acquisition_date.min():
        raise ValueError('Invalid chronological split')
    if not set(valid.station_id).issubset(train.station_id):
        raise ValueError('Validation station absent from training')
    daily = train.drop_duplicates(KEYS)
    reference = daily.groupby('station_id').water_level.mean()
    base_train = train.station_id.map(reference).to_numpy()
    base_valid = valid.station_id.map(reference).to_numpy()
    if model == 'station_mean':
        return base_valid
    if model not in MODELS:
        raise ValueError('Unknown model')
    numeric = CONTEXT + (NUMERIC[sensor] if model == 'satellite_ridge' else [])
    categorical = ['station_id'] + (CATEGORICAL[sensor] if model == 'satellite_ridge' else [])
    pipe = Pipeline([
        ('features', ColumnTransformer([
            ('numeric', StandardScaler(), numeric),
            ('categorical', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical)
        ])),
        ('ridge', Ridge(alpha=1.0))
    ])
    columns = numeric + categorical
    pipe.fit(train[columns], train.water_level.to_numpy() - base_train, ridge__sample_weight=weights(train).to_numpy())
    return base_valid + pipe.predict(valid[columns])


def evaluate(frame, sensor):
    frame = validate(frame, sensor)
    predictions = []
    for start, end in FOLDS:
        train = frame.loc[frame.acquisition_date < pd.Timestamp(start)]
        valid = frame.loc[frame.acquisition_date.between(pd.Timestamp(start), pd.Timestamp(end))]
        for model in MODELS:
            rows = valid[KEYS + ['station_name', 'water_level']].copy()
            rows['prediction'] = fit_predict(train, valid, sensor, model)
            daily = rows.groupby(KEYS + ['station_name'], as_index=False).agg(water_level=('water_level', 'first'), prediction=('prediction', 'mean'), acquisitions=('prediction', 'size'))
            daily['sensor'] = sensor
            daily['model'] = model
            daily['fold'] = start
            daily['train_days'] = train[KEYS].drop_duplicates().shape[0]
            predictions.append(daily)
    return pd.concat(predictions, ignore_index=True)


def metrics(frame):
    error = frame.prediction - frame.water_level
    mae = error.abs().mean()
    rmse = np.sqrt(np.mean(error**2))
    by_station = frame.assign(abs_error=error.abs()).groupby('station_id').abs_error.mean()
    return {'station_days': len(frame), 'stations': frame.station_id.nunique(), 'mae': mae, 'rmse': rmse, 'macro_station_mae': by_station.mean()}


def summarize(frame, keys):
    records = []
    for group, part in frame.groupby(keys, sort=False):
        if not isinstance(group, tuple):
            group = (group,)
        records.append(dict(zip(keys, group)) | metrics(part))
    return pd.DataFrame(records)


def main(root):
    source = root / 'data' / 'processed' / 'ml_features' / 'water_level_v1'
    out = root / 'outputs' / 'reports' / 'ml_baselines' / 'validation_2018'
    predictions = pd.concat([evaluate(pd.read_csv(source / f'train_2018_{sensor}.csv'), sensor) for sensor in NUMERIC], ignore_index=True)
    summary = summarize(predictions, ['sensor', 'model'])
    seasonal = summary.loc[summary.model.eq('seasonal_ridge')].set_index('sensor').macro_station_mae
    denominator = summary.sensor.map(seasonal)
    summary['macro_mae_skill_vs_seasonal'] = 1 - summary.macro_station_mae / denominator.where(denominator.gt(0))
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / 'validation_summary.csv', index=False)
    summarize(predictions, ['sensor', 'model', 'fold']).to_csv(out / 'validation_by_fold.csv', index=False)
    summarize(predictions, ['sensor', 'model', 'station_id', 'station_name']).to_csv(out / 'validation_by_station.csv', index=False)
    predictions.to_csv(out / 'validation_predictions.csv', index=False)
    print(summary.round(4).to_string(index=False))
    print('Saved:', out)
    print('2018 only. No 2026 test file read. No final model selected.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    main(parser.parse_args().root)
