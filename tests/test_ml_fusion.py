import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from run_ml_fusion import daily_table, columns_for, predict, evaluate, NUMERIC, KEYS


def sample_tables():
    tables = {}
    for sensor, numeric in NUMERIC.items():
        rows = []
        for i, date in enumerate(['2018-01-01', '2018-05-01', '2018-07-01', '2018-09-01', '2018-11-01']):
            row = dict(station_id='a', station_name='A', acquisition_date=date, water_level=float(i), day_sin=0., day_cos=1., image_file=f'{sensor}_{i}', orbit_state='ascending')
            row.update({c: float(i + 1) for c in numeric})
            rows.append(row)
        tables[sensor] = pd.DataFrame(rows)
    return tables


def test_union_direction_and_median():
    tables = sample_tables()
    extra = tables['S1'].iloc[[0]].copy()
    extra['image_file'] = 'extra'
    extra['vv_db'] = 5.
    down = extra.copy()
    down['image_file'] = 'down'
    down['orbit_state'] = 'descending'
    down['vv_db'] = 9.
    tables['S1'] = pd.concat([tables['S1'], extra, down])
    tables['S2'] = tables['S2'].iloc[1:]
    result = daily_table(tables)
    assert len(result) == 5
    first = result.iloc[0]
    assert first.S1_ascending_vv_db == 3.
    assert first.S1_descending_vv_db == 9.
    assert first.has_S2 == 0 and np.isnan(first.S2_ndvi)
    assert first.availability_pattern == 'S1+S3'


def test_conflicting_target_rejected():
    tables = sample_tables()
    tables['S2'].loc[0, 'water_level'] = 100.
    with pytest.raises(ValueError, match='Conflicting'):
        daily_table(tables)


def test_same_validation_days_and_no_target_predictors():
    daily = daily_table(sample_tables())
    preds = evaluate(daily, variants=['context', 'availability', 'fusion'], grid={'ridge': [{'alpha': 1.}]})
    assert preds.groupby('variant').size().eq(4).all()
    assert preds.groupby(KEYS).variant.nunique().eq(3).all()
    assert 'water_level' not in columns_for('fusion')
    assert 'retrospective_no_flag' not in columns_for('fusion')
    assert np.isfinite(preds.prediction).all()


def test_future_targets_do_not_change_predictions():
    daily = daily_table(sample_tables())
    train, valid = daily.iloc[:3], daily.iloc[3:].copy()
    p = predict(train, valid, 'fusion', 'ridge', {'alpha': 1.})
    valid['water_level'] = 1000.
    np.testing.assert_allclose(p, predict(train, valid, 'fusion', 'ridge', {'alpha': 1.}))
    with pytest.raises(ValueError, match='chronological'):
        predict(valid, train, 'fusion', 'ridge', {'alpha': 1.})


def test_reject_2026_during_selection():
    daily = daily_table(sample_tables())
    daily.loc[0, 'acquisition_date'] = pd.Timestamp('2026-01-01')
    with pytest.raises(ValueError, match='2018'):
        evaluate(daily)
