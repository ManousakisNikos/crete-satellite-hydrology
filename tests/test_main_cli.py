import importlib.util
import subprocess
from datetime import date
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('project_main_cli', ROOT / 'main.py')
cli = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cli)


@pytest.fixture
def calls(monkeypatch):
    captured = []
    monkeypatch.setattr(cli, 'run_script', lambda *args: captured.append(args))
    return captured


def test_default_dashboard(monkeypatch):
    launched = []
    monkeypatch.setattr(cli, 'run_dashboard', lambda: launched.append(True))
    cli.main([])
    cli.main(['--dashboard'])
    assert launched == [True, True]


def test_ground_commands(calls):
    cli.main(['--ground-qa'])
    cli.main(['--ground-audit'])
    cli.main(['--ground-refresh', '20270101'])
    assert calls == [('run_ground_qa.py',), ('audit_ground_history.py',), ('refresh_ground_checkpoints.py', '--batch', '20270101')]


def test_readiness(calls):
    cli.main(['--training-readiness', '--start', '2018-01-01', '--end', '2018-12-31'])
    assert calls == [('audit_training_readiness.py', '--start', '2018-01-01', '--end', '2018-12-31')]


def test_development_excludes_test_evaluation(calls):
    cli.main(['--ml', 'development'])
    assert calls == [('run_ml_baselines.py',), ('run_ml_nonlinear.py',), ('run_ml_tuning.py',), ('run_ml_fusion.py',)]


def test_explicit_ml_stages(calls):
    for stage, script in [('prepare', 'prepare_ml_features.py'), ('evaluate', 'run_ml_final_evaluation.py'), ('errors', 'run_ml_error_analysis.py')]:
        cli.main(['--ml', stage])
        assert calls[-1] == (script,)


def test_invalid_options(calls):
    for argv in [
        ['--ml', 'prepare', '--start', '2018-01-01'],
        ['--training-readiness'],
        ['--training-readiness', '--start', '2018-12-31', '--end', '2018-01-01'],
        ['--training-readiness', '--start', '2018-01-01', '--end', '2018-12-31', '--mode', 'plan'],
        ['--dashboard', '--ground-qa']
    ]:
        with pytest.raises(SystemExit) as exc:
            cli.main(argv)
        assert exc.value.code == 2
    assert calls == []


def test_existing_history_command(monkeypatch):
    history = []
    monkeypatch.setattr(cli, 'run_history', lambda *args: history.append(args))
    cli.main(['--history', '--start', '2018-01-01', '--end', '2018-01-31', '--mode', 'plan'])
    assert history == [(date(2018, 1, 1), date(2018, 1, 31), 'plan')]


def test_development_stops_after_failure(monkeypatch):
    attempted = []
    def fail(*args):
        attempted.append(args)
        raise subprocess.CalledProcessError(7, args)
    monkeypatch.setattr(cli, 'run_script', fail)
    with pytest.raises(SystemExit) as exc:
        cli.main(['--ml', 'development'])
    assert exc.value.code == 7
    assert attempted == [('run_ml_baselines.py',)]
