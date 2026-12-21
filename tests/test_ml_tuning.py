import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from run_ml_tuning import GRID, configurations, make_pipeline, predict, evaluate, select
from run_ml_baselines import validate
from test_ml_nonlinear import sample


def test_equal_grid_and_features():
    assert len(list(configurations())) == 23
    for family,options in GRID.items():
        for params in options:
            a,ac,step = make_pipeline('S2',f'seasonal_{family}',params)
            b,bc,_ = make_pipeline('S2',f'satellite_{family}',params)
            assert set(ac) < set(bc)
            assert a[step].get_params() == b[step].get_params()


def test_tuning_no_target_leakage():
    frame = validate(sample(),'S2')
    train,valid = frame.iloc[:30],frame.iloc[30:]
    for family in GRID:
        model = f'satellite_{family}'
        params = GRID[family][0]
        assert np.allclose(predict(train,valid,'S2',model,params),predict(train,valid.assign(water_level=999.),'S2',model,params))
    with pytest.raises(ValueError,match='chronological'):
        predict(valid,train,'S2','satellite_ridge',{'alpha':1})


def test_same_days_and_2018_only():
    frame = sample()
    configs = [('station_mean',0,{}),('seasonal_ridge',0,{'alpha':1}),('satellite_ridge',0,{'alpha':1})]
    p = evaluate(frame,'S2',configs)
    groups = list(p.groupby(['model','config']))
    keys = ['station_id','acquisition_date','fold']
    assert all(g[keys].reset_index(drop=True).equals(groups[0][1][keys].reset_index(drop=True)) for _,g in groups)
    with pytest.raises(ValueError,match='2018'):
        evaluate(frame.assign(acquisition_date='2026-01-01'),'S2',configs)


def test_selection_distinguishes_matching_parameters():
    rows = [('station_mean',0,2.),('seasonal_ridge',0,1.),('seasonal_ridge',1,1.4),('satellite_ridge',0,1.2),('satellite_ridge',1,.9),('seasonal_gb',0,.8)]
    s = pd.DataFrame(rows,columns=['model','config','macro_station_mae']).assign(sensor='S2',parameters='{}')
    _,result = select(s)
    r = result.set_index('role')
    assert r.loc['best_context','model'] == 'seasonal_gb'
    assert r.loc['best_satellite','config'] == 1
    assert r.loc['matched_family_context','config'] == 0
    assert r.loc['matched_parameters_context','config'] == 1
