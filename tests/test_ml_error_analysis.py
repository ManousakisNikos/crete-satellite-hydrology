import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from run_ml_error_analysis import MODELS, compare


def example():
    train = pd.DataFrame(dict(station_id=['a','a'], station_name=['A','A'], acquisition_date=['2018-01-01','2018-01-02'], water_level=[2.,4.]))
    predictions = pd.DataFrame([dict(station_id='a', station_name='A', acquisition_date='2026-01-01', water_level=10., retrospective_no_flag=True, variant=model, prediction=8.) for model in MODELS])
    return train, predictions


def test_training_only_baseline():
    train, predictions = example()
    summary, _, shift = compare(train, predictions)
    result = summary.query("subset == 'all' and model == 'station_mean'").iloc[0]
    assert result.macro_station_mae == 7.
    assert shift.iloc[0].mean_change == 7.


def test_duplicate_rejected():
    train, predictions = example()
    with pytest.raises(ValueError, match='Duplicate'):
        compare(train, pd.concat([predictions, predictions.iloc[:1]]))


def test_incomplete_coverage_rejected():
    train, predictions = example()
    with pytest.raises(ValueError, match='coverage'):
        compare(train, predictions.iloc[:-1])
