import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

PERIODS = {'train_2018': '2018-01-01_2018-12-31', 'test_2026': '2026-01-01_2026-11-30'}
STATIONS = {'Αλμυρός', 'Βίαννος', 'ΙΓΜΕ', 'Κολένη', 'Μυλωνιανά', 'Τυμπάκι Α3', 'Φ.Φανερωμένης'}
KEYS = ['bbox_id', 'sensor', 'image_file', 'station_id', 'acquisition_date']
NUMERIC = {
    'S1': ['vv_db', 'vh_db', 'vv_minus_vh_db', 'local_incidence_angle'],
    'S2': ['ndvi', 'B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B08', 'B8A', 'B11', 'B12'],
    'S3': [f'Oa{i:02}_radiance' for i in range(1, 22)],
}
CATEGORICAL = {'S1': ['orbit_state', 'relative_orbit'], 'S2': [], 'S3': []}
CONTEXT = ['day_sin', 'day_cos']
META = ['station_id', 'station_name', 'acquisition_date', 'acquisition_datetime', 'image_file', 'platform', 'water_level', 'station_day_weight', 'retrospective_no_flag']


def truth(series):
    return series.astype(str).str.lower().isin(['true', '1', '1.0'])


def prepare(master, report, period):
    if master.duplicated(KEYS).any():
        raise ValueError('Duplicate master keys')
    dates = pd.to_datetime(master.acquisition_date, format='%Y-%m-%d', errors='raise')
    start, end = pd.to_datetime(period.split('_'))
    if not dates.between(start, end).all():
        raise ValueError('Master date outside period')
    if set(master.sensor) != set(NUMERIC):
        raise ValueError('Unexpected sensor coverage')
    if master.groupby(['station_id', 'acquisition_date']).water_level.nunique().gt(1).any():
        raise ValueError('Conflicting station-day target')
    base = master.loc[truth(master.qa_pair_valid)].copy()
    r = report.loc[report.target.eq('water_level'), KEYS + ['target_value', 'candidate_no_flag']].copy()
    if r.duplicated(KEYS).any() or len(r) != len(base):
        raise ValueError('QA report keys do not match master')
    base = base.merge(r, on=KEYS, how='left', validate='one_to_one', indicator=True)
    if not base['_merge'].eq('both').all():
        raise ValueError('Missing QA report keys')
    if not np.isclose(base.water_level, base.target_value, rtol=0, atol=1e-9, equal_nan=True).all():
        raise ValueError('QA report target values differ from master')
    base = base.loc[base.station_name.isin(STATIONS) & np.isfinite(base.water_level) & ((base.sensor != 'S3') | base.olci_bright.astype(str).str.lower().isin(['false', '0', '0.0']))].copy()
    if set(base.station_name) != STATIONS:
        raise ValueError('Missing common station')
    base['retrospective_no_flag'] = truth(base.candidate_no_flag)
    day = pd.to_datetime(base.acquisition_date, format='%Y-%m-%d')
    phase = 2 * np.pi * (day.dt.dayofyear - 1) / np.where(day.dt.is_leap_year, 366, 365)
    base['day_sin'] = np.sin(phase)
    base['day_cos'] = np.cos(phase)
    base['vv_minus_vh_db'] = base.vv_db - base.vh_db
    base.loc[base.sensor.eq('S2'), 'platform'] = base.loc[base.sensor.eq('S2'), 'product_id'].str.slice(0, 3)
    results = {}
    for sensor, numeric in NUMERIC.items():
        frame = base.loc[base.sensor.eq(sensor)].copy()
        if frame.empty or not np.isfinite(frame[numeric + CONTEXT].to_numpy(dtype=float)).all():
            raise ValueError(f'{sensor}: missing or non-finite features')
        if frame[CATEGORICAL[sensor]].isna().any().any():
            raise ValueError(f'{sensor}: missing categorical features')
        if sensor == 'S1':
            frame['relative_orbit'] = frame.relative_orbit.astype(int).astype(str)
        frame['station_day_weight'] = 1 / frame.groupby(['station_id', 'acquisition_date']).water_level.transform('size')
        results[sensor] = frame[META + CONTEXT + numeric + CATEGORICAL[sensor]].sort_values(['acquisition_date', 'station_id', 'acquisition_datetime']).reset_index(drop=True)
    return results


def main(root):
    out = root / 'data' / 'processed' / 'ml_features' / 'water_level_v1'
    tables = {}
    summary = []
    for split, period in PERIODS.items():
        master = pd.read_csv(root / 'data' / 'processed' / 'historical' / period / 'satellite_ground_master.csv', low_memory=False)
        report = pd.read_csv(root / 'outputs' / 'reports' / 'training_readiness' / period / 'target_qa_records.csv', low_memory=False)
        for sensor, frame in prepare(master, report, period).items():
            tables[(split, sensor)] = frame
            summary.append({'split': split, 'sensor': sensor, 'records': len(frame), 'station_days': frame[['station_id', 'acquisition_date']].drop_duplicates().shape[0], 'stations': frame.station_id.nunique(), 'retrospective_no_flag': int(frame.retrospective_no_flag.sum())})
    schema = {'target': 'water_level', 'periods': PERIODS, 'context_numeric': CONTEXT, 'context_categorical': ['station_id'], 'sensor_numeric': NUMERIC, 'sensor_categorical': CATEGORICAL, 'metadata_not_predictors': [c for c in META if c != 'station_id'], 'primary_policy': 'preliminary QA, finite target, seven common stations, S3 bright=False; no retrospective target flag exclusion', 'sensitivity_policy': 'retrospective_no_flag=True; not a predictor; recompute station-day weights after filtering', 'validation': 'time-blocked 2018 only; 2026 held out; fit transformations on training folds only'}
    out.mkdir(parents=True, exist_ok=True)
    for (split, sensor), frame in tables.items():
        frame.to_csv(out / f'{split}_{sensor}.csv', index=False)
    pd.DataFrame(summary).to_csv(out / 'feature_summary.csv', index=False)
    (out / 'feature_schema.json').write_text(json.dumps(schema, ensure_ascii=False, indent=2), encoding='utf-8')
    print(pd.DataFrame(summary).to_string(index=False))
    print('Saved:', out)
    print('Original master datasets unchanged. No model fitted.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    main(parser.parse_args().root)
