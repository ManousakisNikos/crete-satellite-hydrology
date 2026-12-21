import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from run_ml_final_evaluation import load_table, load_selection, single_predictions, fusion_predictions, daily_with_flags, scores, FUSION_GRID, VARIANTS, FOLDS
from test_ml_fusion import sample_tables


def tables(year):
    result = sample_tables()
    for sensor, frame in result.items():
        frame['acquisition_date'] = frame.acquisition_date.str.replace('2018', str(year))
        frame['relative_orbit'] = '7'
        frame['retrospective_no_flag'] = True
        result[sensor] = load_table(frame, sensor, year)
    return result


def test_year_guard():
    with pytest.raises(ValueError, match='Unexpected dates'):
        load_table(tables(2018)['S1'], 'S1', 2026)


def test_frozen_manifest(tmp_path):
    p = tmp_path / 'selection.json'
    rows = [{'variant': v, 'family': 'ridge', 'config': 0, 'parameters': json.dumps(FUSION_GRID['ridge'][0])} for v in VARIANTS]
    manifest = dict(grid=FUSION_GRID, folds=FOLDS, selection_metric='macro_station_mae', selection=rows)
    p.write_text(json.dumps(manifest))
    assert len(load_selection(p, fusion=True)) == 6
    rows[0]['parameters'] = '{"alpha": 999}'
    p.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='differ from grid'):
        load_selection(p, fusion=True)


def test_single_test_targets_not_predictors():
    train, test = tables(2018)['S1'], tables(2026)['S1']
    selected = [dict(role='best_satellite', model='satellite_ridge', config=1, parameters='{"alpha": 1.0}')]
    result = single_predictions(train, test, 'S1', selected)
    test['water_level'] += 500
    np.testing.assert_allclose(result.prediction, single_predictions(train, test, 'S1', selected).prediction)


def test_fusion_test_targets_not_predictors():
    train, test = daily_with_flags(tables(2018)), daily_with_flags(tables(2026))
    selection = [dict(variant=v, family='ridge', config=0, parameters='{"alpha": 1.0}') for v in VARIANTS]
    result = fusion_predictions(train, test, selection)
    assert result.groupby(['station_id', 'acquisition_date']).variant.nunique().eq(6).all()
    test['water_level'] += 100
    np.testing.assert_allclose(result.prediction, fusion_predictions(train, test, selection).prediction)
    summary, _ = scores(result, fusion=True)
    assert summary.loc[summary.variant.eq('context'), 'skill_vs_context'].iloc[0] == 0


def test_conflicting_flags():
    source = tables(2026)
    source['S1'].loc[0, 'retrospective_no_flag'] = False
    with pytest.raises(ValueError, match='Conflicting retrospective'):
        daily_with_flags(source)
