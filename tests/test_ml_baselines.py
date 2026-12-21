import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from run_ml_baselines import fit_predict, metrics, validate, weights
from prepare_ml_features import NUMERIC, CONTEXT


def sample():
    frame = pd.DataFrame({'station_id': ['a', 'a', 'a', 'a'], 'station_name': ['A'] * 4, 'acquisition_date': ['2018-01-01', '2018-01-01', '2018-02-01', '2018-05-01'], 'image_file': ['1', '2', '3', '4'], 'water_level': [1., 1., 3., 100.]})
    for i, col in enumerate(NUMERIC['S2'] + CONTEXT):
        frame[col] = np.arange(4, dtype=float) + i
    return frame


def test_station_mean_counts_days_once():
    frame = validate(sample(), 'S2')
    assert np.allclose(weights(frame.iloc[:3]), [.5, .5, 1.])
    assert fit_predict(frame.iloc[:3], frame.iloc[3:], 'S2', 'station_mean')[0] == 2.


def test_no_validation_target_used():
    frame = validate(sample(), 'S2')
    train, valid = frame.iloc[:3], frame.iloc[3:].copy()
    for model in ['seasonal_ridge', 'satellite_ridge']:
        prediction = fit_predict(train, valid, 'S2', model)
        changed = valid.assign(water_level=-999., retrospective_no_flag=False)
        assert np.allclose(prediction, fit_predict(train, changed, 'S2', model))


def test_reject_test_year_and_nonchronological_split():
    frame = sample()
    frame.loc[3, 'acquisition_date'] = '2026-01-01'
    with pytest.raises(ValueError, match='2018'):
        validate(frame, 'S2')
    frame = validate(sample(), 'S2')
    with pytest.raises(ValueError, match='chronological'):
        fit_predict(frame.iloc[1:], frame.iloc[:1], 'S2', 'station_mean')


def test_macro_mae_equal_station_weight():
    frame = pd.DataFrame({'station_id': ['a', 'a', 'b'], 'water_level': [0., 0., 0.], 'prediction': [1., 1., 3.]})
    assert metrics(frame)['macro_station_mae'] == 2.
