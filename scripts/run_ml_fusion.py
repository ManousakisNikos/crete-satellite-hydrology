import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from prepare_ml_features import NUMERIC, CONTEXT
from run_ml_baselines import KEYS, FOLDS, validate, summarize

META = KEYS + ['station_name', 'water_level'] + CONTEXT
AVAILABILITY = ['has_S1', 'has_S2', 'has_S3', 'has_S1_ascending', 'has_S1_descending']
FEATURES = {
    'S1': [f'S1_{direction}_{col}' for direction in ['ascending', 'descending'] for col in NUMERIC['S1']],
    'S2': [f'S2_{col}' for col in NUMERIC['S2']],
    'S3': [f'S3_{col}' for col in NUMERIC['S3']]
}
VARIANTS = {'context': [], 'availability': [], 'S1': ['S1'], 'S2': ['S2'], 'S3': ['S3'], 'fusion': ['S1', 'S2', 'S3']}
GRID = {
    'ridge': [{'alpha': a} for a in [1., 10., 100.]],
    'gb': [dict(n_estimators=n, learning_rate=.05, max_depth=d, min_samples_leaf=10, random_state=42) for n,d in [(100,1),(100,2),(150,3)]]
}


def daily_table(tables):
    if set(tables) != set(NUMERIC):
        raise ValueError('All three sensor tables required')
    rows = []
    features = []
    for sensor, frame in tables.items():
        frame = frame.copy()
        frame['acquisition_date'] = pd.to_datetime(frame.acquisition_date, errors='raise')
        if frame.empty or frame[META].isna().any().any():
            raise ValueError('Missing daily metadata')
        if not np.isfinite(frame[['water_level'] + CONTEXT + NUMERIC[sensor]].to_numpy(dtype=float)).all():
            raise ValueError('Non-finite source values')
        if frame.duplicated(KEYS + ['image_file']).any():
            raise ValueError('Duplicate acquisition')
        rows.append(frame[META])
        part = frame[KEYS].drop_duplicates().set_index(KEYS)
        part[f'has_{sensor}'] = 1
        if sensor == 'S1':
            if not frame.orbit_state.isin(['ascending', 'descending']).all():
                raise ValueError('Unknown orbit direction')
            for direction in ['ascending', 'descending']:
                group = frame.loc[frame.orbit_state.eq(direction)].groupby(KEYS)[NUMERIC[sensor]].median()
                group = group.add_prefix(f'S1_{direction}_')
                group[f'has_S1_{direction}'] = 1
                part = part.join(group)
        else:
            part = part.join(frame.groupby(KEYS)[NUMERIC[sensor]].median().add_prefix(f'{sensor}_'))
        features.append(part)
    metadata = pd.concat(rows, ignore_index=True)
    if metadata.groupby(KEYS)[['station_name', 'water_level'] + CONTEXT].nunique().gt(1).any().any():
        raise ValueError('Conflicting station-day metadata or target')
    daily = metadata.drop_duplicates(KEYS).set_index(KEYS)
    for part in features:
        daily = daily.join(part, validate='one_to_one')
    daily[AVAILABILITY] = daily[AVAILABILITY].fillna(0).astype(int)
    daily = daily.reset_index().sort_values(['acquisition_date', 'station_id']).reset_index(drop=True)
    daily['availability_pattern'] = daily.apply(lambda r: '+'.join(s for s in NUMERIC if r[f'has_{s}']), axis=1)
    return daily


def columns_for(variant):
    return CONTEXT + ([] if variant == 'context' else AVAILABILITY) + [col for sensor in VARIANTS[variant] for col in FEATURES[sensor]]


def predict(train, valid, variant, family, params):
    if train.empty or valid.empty or train.acquisition_date.max() >= valid.acquisition_date.min():
        raise ValueError('Invalid chronological split')
    if not set(valid.station_id).issubset(train.station_id):
        raise ValueError('Validation station absent from training')
    numeric = columns_for(variant)
    reference = train.groupby('station_id').water_level.mean()
    steps = [('imputer', SimpleImputer(strategy='median', keep_empty_features=True))]
    if family == 'ridge':
        steps.append(('scale', StandardScaler()))
    estimator = Ridge(**params) if family == 'ridge' else GradientBoostingRegressor(**params)
    pipe = Pipeline([('features', ColumnTransformer([
        ('numeric', Pipeline(steps), numeric),
        ('station', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ['station_id'])
    ])), ('model', estimator)])
    cols = numeric + ['station_id']
    pipe.fit(train[cols], train.water_level.to_numpy() - train.station_id.map(reference).to_numpy())
    return valid.station_id.map(reference).to_numpy() + pipe.predict(valid[cols])


def evaluate(daily, variants=None, grid=None):
    if not daily.acquisition_date.dt.year.eq(2018).all() or daily.duplicated(KEYS).any():
        raise ValueError('Unique 2018 station-days required')
    variants = VARIANTS if variants is None else variants
    grid = GRID if grid is None else grid
    predictions = []
    for variant in variants:
        print('Fusion validation:', variant, flush=True)
        for family, options in grid.items():
            for config, params in enumerate(options):
                for start, end in FOLDS:
                    train = daily.loc[daily.acquisition_date < pd.Timestamp(start)]
                    valid = daily.loc[daily.acquisition_date.between(pd.Timestamp(start), pd.Timestamp(end))]
                    rows = valid[KEYS + ['station_name', 'water_level', 'availability_pattern']].copy()
                    rows['prediction'] = predict(train, valid, variant, family, params)
                    rows['variant'] = variant
                    rows['family'] = family
                    rows['config'] = config
                    rows['parameters'] = json.dumps(params, sort_keys=True)
                    rows['fold'] = start
                    predictions.append(rows)
    return pd.concat(predictions, ignore_index=True)


def select(summary):
    return summary.sort_values(['macro_station_mae', 'family', 'config'], kind='stable').groupby('variant', sort=False).head(1).reset_index(drop=True)


def main(root):
    source = root / 'data/processed/ml_features/water_level_v1'
    out = root / 'outputs/reports/ml_fusion/validation_2018'
    tables = {sensor: validate(pd.read_csv(source / f'train_2018_{sensor}.csv'), sensor) for sensor in NUMERIC}
    daily = daily_table(tables)
    predictions = evaluate(daily)
    keys = ['variant', 'family', 'config', 'parameters']
    summary = summarize(predictions, keys)
    best = select(summary)
    reference = best.set_index('variant').macro_station_mae
    best['skill_vs_context'] = 1 - best.macro_station_mae / reference['context'] if reference['context'] > 0 else np.nan
    best['skill_vs_availability'] = 1 - best.macro_station_mae / reference['availability'] if reference['availability'] > 0 else np.nan
    selected_predictions = predictions.merge(best[keys], on=keys, validate='many_to_one')
    pattern = daily.groupby('availability_pattern').size().rename('station_days').reset_index()
    out.mkdir(parents=True, exist_ok=True)
    daily.to_csv(out / 'daily_features_2018.csv', index=False)
    pattern.to_csv(out / 'availability_summary.csv', index=False)
    summary.to_csv(out / 'grid_results.csv', index=False)
    best.to_csv(out / 'selected_candidates.csv', index=False)
    selected_predictions.to_csv(out / 'selected_validation_predictions.csv', index=False)
    summarize(selected_predictions, keys + ['fold']).to_csv(out / 'selected_by_fold.csv', index=False)
    summarize(selected_predictions, keys + ['station_id', 'station_name']).to_csv(out / 'selected_by_station.csv', index=False)
    summarize(selected_predictions, keys + ['availability_pattern']).to_csv(out / 'selected_by_availability.csv', index=False)
    manifest = {'folds': FOLDS, 'grid': GRID, 'features': FEATURES, 'availability': AVAILABILITY, 'variants': VARIANTS, 'selection_metric': 'macro_station_mae', 'selection': json.loads(best.to_json(orient='records')), 'scope': '2018 development only; same-day union; S1 direction-specific medians; no future filling; fold-only median imputation; 2026 not read'}
    (out / 'selection.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('\nDAILY COVERAGE')
    print(pattern.to_string(index=False))
    print('Total station-days:', len(daily))
    print('\nSELECTED MODELS')
    print(best.drop(columns='parameters').round(4).to_string(index=False))
    print('Saved:', out)
    print('2018 only. Common validation station-days. No 2026 test file read.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    main(parser.parse_args().root)
