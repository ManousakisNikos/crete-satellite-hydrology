import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from run_ml_baselines import validate
from run_ml_nonlinear import TREE_MODELS, ALL_MODELS, predict, tree_pipeline, compare, evaluate
from prepare_ml_features import NUMERIC, CONTEXT


def sample():
    dates = pd.date_range('2018-01-01', '2018-12-31', freq='7D')
    frame = pd.DataFrame({'station_id': ['a'] * len(dates), 'station_name': ['A'] * len(dates), 'acquisition_date': dates.strftime('%Y-%m-%d'), 'image_file': [str(i) for i in range(len(dates))], 'water_level': np.sin(np.arange(len(dates)) / 5)})
    for i, col in enumerate(NUMERIC['S2'] + CONTEXT):
        frame[col] = np.cos(np.arange(len(dates)) / (i + 1))
    return frame


def test_tree_feature_ablation():
    for kind in ['rf', 'gb']:
        season, a = tree_pipeline('S2', f'seasonal_{kind}')
        satellite, b = tree_pipeline('S2', f'satellite_{kind}')
        assert set(b) - set(a) == set(NUMERIC['S2'])
        assert season['model'].get_params() == satellite['model'].get_params()


def test_tree_no_validation_target_used():
    frame = validate(sample(), 'S2')
    train, valid = frame.iloc[:30], frame.iloc[30:]
    for model in TREE_MODELS:
        a = predict(train, valid, 'S2', model)
        b = predict(train, valid.assign(water_level=999., retrospective_no_flag=False), 'S2', model)
        assert np.isfinite(a).all() and np.allclose(a, b)


def test_tree_reject_nonchronological_and_unknown_station():
    frame = validate(sample(), 'S2')
    with pytest.raises(ValueError, match='chronological'):
        predict(frame.iloc[30:], frame.iloc[:30], 'S2', 'satellite_rf')
    with pytest.raises(ValueError, match='absent'):
        predict(frame.iloc[:30], frame.iloc[30:].assign(station_id='b'), 'S2', 'satellite_gb')


def test_equal_validation_days_and_comparison():
    predictions = evaluate(sample(), 'S2')
    assert set(predictions.model) == set(ALL_MODELS)
    counts = predictions.groupby('model').size()
    assert counts.nunique() == 1
    keys = ['station_id', 'acquisition_date', 'fold']
    first = predictions.loc[predictions.model.eq('station_mean'), keys].reset_index(drop=True)
    for model in ALL_MODELS:
        assert first.equals(predictions.loc[predictions.model.eq(model), keys].reset_index(drop=True))
    summary = compare(predictions).set_index('model')
    for kind in ['ridge', 'rf', 'gb']:
        a = summary.loc[f'satellite_{kind}']
        b = summary.loc[f'seasonal_{kind}']
        assert np.isclose(a.skill_vs_matched_seasonal, 1 - a.macro_station_mae / b.macro_station_mae)
