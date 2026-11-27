from pathlib import Path
from types import SimpleNamespace
import json
import pytest
from app.optimization.engine import classify_failure, propose_change, run_optimizer
from app.reporting.trustgate import create_report


def test_classifies_wrong_refusal():
    item = SimpleNamespace(failure_reason='incorrect refusal')
    case = SimpleNamespace(refusal_expected=False)
    execution = SimpleNamespace(response=SimpleNamespace(refused=True))
    assert classify_failure(item, case, execution) == 'wrong_refusal'


def test_retrieval_patch_is_bounded():
    blueprint = SimpleNamespace(retrieval_configuration=SimpleNamespace(top_k=11))
    change = propose_change(blueprint, 'retrieval_miss')
    assert blueprint.retrieval_configuration.top_k == 12
    assert change['before'] == 11


def test_optimizer_enforces_three_iterations(tmp_path):
    with pytest.raises(ValueError):
        run_optimizer(tmp_path, tmp_path, tmp_path / 'out', max_iterations=4)


def test_missing_eval_never_reports_ready(tmp_path):
    agent = tmp_path / 'agent'; agent.mkdir()
    evals = tmp_path / 'eval'; evals.mkdir()
    report = create_report(agent, evals, tmp_path / 'out')
    assert report['readiness'] == 'UNVERIFIED'
    assert (tmp_path / 'out' / 'agent_passport.md').exists()
