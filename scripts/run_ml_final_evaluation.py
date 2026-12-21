import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from prepare_ml_features import NUMERIC, CATEGORICAL, CONTEXT
from run_ml_baselines import KEYS, FOLDS, validate, summarize, fit_predict
from run_ml_tuning import GRID as SINGLE_GRID, predict as single_predict
from run_ml_fusion import GRID as FUSION_GRID, VARIANTS, daily_table, predict as fusion_predict

ROLES = ['best_context', 'best_satellite', 'matched_family_context', 'matched_parameters_context']
FLAG = 'retrospective_no_flag'


def load_selection(path, fusion=False):
    manifest = json.loads(path.read_text(encoding='utf-8'))
    grid = FUSION_GRID if fusion else SINGLE_GRID
    if manifest['grid'] != grid or manifest['folds'] != [list(f) for f in FOLDS] or manifest['selection_metric'] != 'macro_station_mae':
        raise ValueError('Selection manifest differs from development protocol')
    rows = manifest['selection']
    expected = set(VARIANTS) if fusion else {(s, r) for s in NUMERIC for r in ROLES}
    found = [r['variant'] if fusion else (r['sensor'], r['role']) for r in rows]
    if len(found) != len(expected) or set(found) != expected:
        raise ValueError('Incomplete or duplicate model selection')
    for row in rows:
        params = json.loads(row['parameters'])
        config = row['config']
        if not isinstance(config, int) or config < 0:
            raise ValueError('Invalid configuration index')
        if fusion:
            family = row['family']
        elif row['model'] == 'station_mean':
            if row['role'] != 'best_context' or params or config != 0:
                raise ValueError('Invalid station mean selection')
            continue
        else:
            variant, family = row['model'].split('_')
            if variant != ('satellite' if row['role'] == 'best_satellite' else 'seasonal'):
                raise ValueError('Invalid selected model role')
        if family not in grid or config >= len(grid[family]) or params != grid[family][config]:
            raise ValueError('Selected parameters differ from grid')
    if not fusion:
        for sensor in NUMERIC:
            selected = {r['role']: r for r in rows if r['sensor'] == sensor}
            satellite = selected['best_satellite']
            family = satellite['model'].replace('satellite_', 'seasonal_', 1)
            if any(selected[r]['model'] != family for r in ROLES[2:]) or selected['matched_parameters_context']['config'] != satellite['config']:
                raise ValueError('Invalid matched context selection')
    return rows


def load_table(frame, sensor, year):
    frame = frame.copy()
    dates = pd.to_datetime(frame.acquisition_date, format='%Y-%m-%d', errors='raise')
    end = pd.Timestamp(f'{year}-12-31' if year == 2018 else '2026-11-30')
    if frame.empty or not dates.between(pd.Timestamp(f'{year}-01-01'), end).all():
        raise ValueError(f'Unexpected dates for {year}')
    if year == 2018:
        frame = validate(frame, sensor)
    else:
        frame['acquisition_date'] = dates
        if frame.duplicated(KEYS + ['image_file']).any() or frame.groupby(KEYS).water_level.nunique().gt(1).any():
            raise ValueError('Duplicate acquisition or inconsistent target')
        if frame[['station_id', 'station_name'] + CATEGORICAL[sensor]].isna().any().any():
            raise ValueError('Missing category')
        if not np.isfinite(frame[['water_level'] + CONTEXT + NUMERIC[sensor]].to_numpy(dtype=float)).all():
            raise ValueError('Non-finite target or features')
        for col in ['station_id'] + CATEGORICAL[sensor]:
            frame[col] = frame[col].astype(str)
    flags = frame[FLAG].astype(str).str.lower()
    if not flags.isin(['true', 'false', '1', '0']).all():
        raise ValueError('Invalid retrospective flag')
    frame[FLAG] = flags.isin(['true', '1'])
    if frame.groupby(KEYS)[['station_name', FLAG]].nunique().gt(1).any().any():
        raise ValueError('Inconsistent station-day metadata')
    return frame


def single_predictions(train, test, sensor, selection):
    parts = []
    selected = [{'role': 'station_mean', 'model': 'station_mean', 'config': 0, 'parameters': '{}'}] + selection
    for row in selected:
        result = test[KEYS + ['station_name', 'water_level', FLAG]].copy()
        result['prediction'] = single_predict(train, test, sensor, row['model'], json.loads(row['parameters']))
        result = result.groupby(KEYS + ['station_name'], as_index=False).agg(water_level=('water_level', 'first'), prediction=('prediction', 'mean'), acquisitions=('prediction', 'size'), retrospective_no_flag=(FLAG, 'first'))
        for col in ['role', 'model', 'config', 'parameters']:
            result[col] = row[col]
        result['sensor'] = sensor
        parts.append(result)
    return pd.concat(parts, ignore_index=True)


def daily_with_flags(tables):
    flags = pd.concat([frame[KEYS + [FLAG]] for frame in tables.values()], ignore_index=True)
    if flags.groupby(KEYS)[FLAG].nunique().gt(1).any():
        raise ValueError('Conflicting retrospective flags across sensors')
    return daily_table(tables).merge(flags.drop_duplicates(KEYS), on=KEYS, validate='one_to_one')


def fusion_predictions(train, test, selection):
    parts = []
    for row in selection:
        result = test[KEYS + ['station_name', 'water_level', FLAG, 'availability_pattern']].copy()
        result['prediction'] = fusion_predict(train, test, row['variant'], row['family'], json.loads(row['parameters']))
        for col in ['variant', 'family', 'config', 'parameters']:
            result[col] = row[col]
        parts.append(result)
    return pd.concat(parts, ignore_index=True)


def scores(predictions, fusion=False):
    keys = ['variant', 'family', 'config', 'parameters'] if fusion else ['sensor', 'role', 'model', 'config', 'parameters']
    if not np.isfinite(predictions.prediction).all():
        raise ValueError('Non-finite prediction')
    summary = summarize(predictions, keys)
    if fusion:
        reference = summary.set_index('variant').macro_station_mae
        for name in ['context', 'availability']:
            base = reference[name]
            summary[f'skill_vs_{name}'] = 1 - summary.macro_station_mae / base if base > 0 else np.nan
    else:
        for role in ['best_context', 'matched_parameters_context']:
            ref = summary.loc[summary.role.eq(role)].set_index('sensor').macro_station_mae
            base = summary.sensor.map(ref)
            summary[f'skill_vs_{role}'] = 1 - summary.macro_station_mae / base.where(base.gt(0))
    return summary, keys


def write_reports(predictions, out, fusion=False):
    summary, keys = scores(predictions, fusion)
    predictions = predictions.assign(month=predictions.acquisition_date.dt.strftime('%Y-%m'))
    summary.to_csv(out / 'test_summary.csv', index=False)
    predictions.to_csv(out / 'test_predictions.csv', index=False)
    summarize(predictions, keys + ['station_id', 'station_name']).to_csv(out / 'test_by_station.csv', index=False)
    summarize(predictions, keys + ['month']).to_csv(out / 'test_by_month.csv', index=False)
    if fusion:
        summarize(predictions, keys + ['availability_pattern']).to_csv(out / 'test_by_availability.csv', index=False)
    subset = predictions.loc[predictions[FLAG]]
    if not subset.empty:
        scores(subset, fusion)[0].to_csv(out / 'test_sensitivity_no_flag.csv', index=False)
    return summary


def main(root):
    source = root / 'data/processed/ml_features/water_level_v1'
    reports = root / 'outputs/reports'
    single_path = reports / 'ml_tuning/validation_2018/selection.json'
    fusion_path = reports / 'ml_fusion/validation_2018/selection.json'
    single = load_selection(single_path)
    fusion = load_selection(fusion_path, fusion=True)
    paths = [single_path, fusion_path]
    tables = {}
    for split, year in [('train_2018', 2018), ('test_2026', 2026)]:
        tables[split] = {}
        for sensor in NUMERIC:
            path = source / f'{split}_{sensor}.csv'
            paths.append(path)
            tables[split][sensor] = load_table(pd.read_csv(path), sensor, year)
    train, test = tables['train_2018'], tables['test_2026']
    for sensor in NUMERIC:
        if set(train[sensor].station_id) != set(test[sensor].station_id) or train[sensor].station_id.nunique() != 7:
            raise ValueError('Unexpected common station coverage')
    single_results = pd.concat([single_predictions(train[s], test[s], s, [r for r in single if r['sensor'] == s]) for s in NUMERIC], ignore_index=True)
    daily_train, daily_test = daily_with_flags(train), daily_with_flags(test)
    fusion_results = fusion_predictions(daily_train, daily_test, fusion)
    out = reports / 'ml_final_evaluation/test_2026'
    for name in ['single_sensor', 'fusion']:
        (out / name).mkdir(parents=True, exist_ok=True)
    a = write_reports(single_results, out / 'single_sensor')
    b = write_reports(fusion_results, out / 'fusion', fusion=True)
    daily_test.groupby('availability_pattern').size().rename('station_days').to_csv(out / 'availability_summary.csv')
    manifest = {'training': '2018-01-01 to 2018-12-31', 'test': '2026-01-01 to 2026-11-30', 'selection': 'Frozen local 2018 manifests; no search or selection on 2026', 'metric': 'macro_station_mae; equal weight per station, daily predictions', 'sensitivity': 'Same fitted predictions, retrospective no-flag test subset only; no refit', 'single_selection': single, 'fusion_selection': fusion, 'inputs_sha256': {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}
    (out / 'evaluation_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('\nSINGLE SENSOR TEST')
    print(a.drop(columns='parameters').round(4).to_string(index=False))
    print('\nFUSION TEST')
    print(b.drop(columns='parameters').round(4).to_string(index=False))
    print('Fusion test station-days:', len(daily_test))
    print('Saved:', out)
    print('Full 2018 training; frozen selection; 2026 evaluation only. No tuning on test.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    main(parser.parse_args().root)
