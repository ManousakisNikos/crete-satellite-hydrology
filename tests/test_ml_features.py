import importlib.util
from pathlib import Path

import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location('prepare_ml_features', Path(__file__).resolve().parents[1] / 'scripts' / 'prepare_ml_features.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def sample():
    rows = []
    reports = []
    for i, station in enumerate(sorted(m.STATIONS)):
        for sensor in m.NUMERIC:
            row = dict(bbox_id='b', sensor=sensor, image_file=f'{i}_{sensor}', station_id=str(i), station_name=station, acquisition_date='2018-01-01', acquisition_datetime='2018-01-01T10:00:00Z', platform='test', water_level=float(i), qa_pair_valid=True, olci_bright=False, vv_db=-8., vh_db=-12., orbit_state='ascending', relative_orbit=29., product_id='S2A_test')
            for col in m.NUMERIC[sensor]:
                row.setdefault(col, 1.)
            rows.append(row)
            reports.append({**{k: row[k] for k in m.KEYS}, 'target': 'water_level', 'target_value': float(i), 'candidate_no_flag': i != 0})
    return pd.DataFrame(rows), pd.DataFrame(reports)


def test_feature_columns_and_retrospective_flag():
    d, q = sample()
    frames = m.prepare(d, q, m.PERIODS['train_2018'])
    for sensor, frame in frames.items():
        assert len(frame) == 7
        assert frame.retrospective_no_flag.sum() == 6
        assert set(frame.columns) == set(m.META + m.CONTEXT + m.NUMERIC[sensor] + m.CATEGORICAL[sensor])
    assert frames['S1'].vv_minus_vh_db.eq(4).all()


def test_bright_exclusion_and_station_day_weights():
    d, q = sample()
    d.loc[d.sensor.eq('S3').idxmax(), 'olci_bright'] = True
    row = d[d.sensor.eq('S1')].iloc[0].copy()
    row.image_file = 'extra'
    d = pd.concat([d, row.to_frame().T], ignore_index=True).infer_objects()
    q = pd.concat([q, pd.DataFrame([{**{k: row[k] for k in m.KEYS}, 'target': 'water_level', 'target_value': row.water_level, 'candidate_no_flag': True}])], ignore_index=True)
    frames = m.prepare(d, q, m.PERIODS['train_2018'])
    assert len(frames['S3']) == 6
    assert frames['S1'].groupby(['station_id', 'acquisition_date']).station_day_weight.sum().eq(1).all()


def test_reject_stale_report():
    d, q = sample()
    q.loc[0, 'target_value'] = 999
    with pytest.raises(ValueError, match='target values differ'):
        m.prepare(d, q, m.PERIODS['train_2018'])
