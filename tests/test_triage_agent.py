import json

import numpy as np
import pytest

from src.triage_agent import TriageAgent, TriagePolicy


@pytest.mark.parametrize("rul,severity,rule", [
    (0., "CRITICAL", "RUL_CRITICAL"), (15., "CRITICAL", "RUL_CRITICAL"),
    (15.01, "HIGH", "RUL_HIGH"), (30., "HIGH", "RUL_HIGH"),
    (30.01, "WATCH", "RUL_WATCH"), (60., "WATCH", "RUL_WATCH"),
    (60.01, "NORMAL", "NO_ACTIONABLE_CONCERN"),
])
def test_threshold_boundaries_without_anomaly(evidence, rul, severity, rule):
    agent = TriageAgent()
    decision = agent.evaluate(evidence(rul=rul))
    assert decision["severity"] == severity
    assert rule in decision["rule_ids"]
    assert decision["recommended_action"] and decision["reasons"]
    assert decision["human_review_required"] is (severity != "NORMAL")
    assert decision == TriageAgent().evaluate(evidence(rul=rul))


def test_startup_flags_provisional_and_low_rul_not_suppressed(evidence):
    agent = TriageAgent()
    for cycle in range(1, 5):
        result = agent.evaluate(evidence(cycle=cycle, flag=True, warmup=True, ready=False))
        assert result["severity"] == "NORMAL"
        assert result["anomaly_streak"] == 0
        assert "ANOMALY_WARMUP_PROVISIONAL" in result["rule_ids"]
    critical = agent.evaluate(evidence(cycle=5, rul=12, flag=False, warmup=True))
    assert critical["severity"] == "CRITICAL"


def test_isolated_persistent_break_and_engine_isolation(evidence):
    agent = TriageAgent()
    for cycle in (1, 2):
        result = agent.evaluate(evidence(1, cycle, rul=50, flag=True))
        agent.evaluate(evidence(2, cycle, rul=100, flag=False))
        assert result["severity"] == "WATCH"
    result = agent.evaluate(evidence(1, 3, rul=50, flag=True))
    assert result["severity"] == "HIGH" and result["persistent_anomaly"]
    assert "PERSISTENT_ANOMALY_LOW_RUL" in result["rule_ids"]
    result = agent.evaluate(evidence(1, 4, rul=50, flag=False))
    assert result["anomaly_streak"] == 0 and result["severity"] == "WATCH"
    # Persistence without low RUL remains WATCH.
    high_rul = TriageAgent()
    for cycle in range(1, 4):
        result = high_rul.evaluate(evidence(cycle=cycle, rul=100, flag=True))
    assert result["persistent_anomaly"] and result["severity"] == "WATCH"
    assert agent.state[2]["anomaly_streak"] == 0


@pytest.mark.parametrize("rul", [None, np.nan, np.inf, -1., "unknown", True])
def test_missing_or_invalid_rul_is_explicitly_insufficient(evidence, rul):
    decision = TriageAgent().evaluate(evidence(rul=rul))
    assert decision["decision_status"] == "INSUFFICIENT_DATA"
    assert decision["severity"] == "WATCH"
    assert decision["human_review_required"]
    assert decision["evidence"]["predicted_rul"] is None
    json.dumps(decision, allow_nan=False)


def test_quality_limits_and_unreliable_low_rul(evidence):
    assert TriageAgent().evaluate(evidence(unavailable=.25))["decision_status"] == "SUFFICIENT_DATA"
    poor = TriageAgent().evaluate(evidence(unavailable=.251))
    assert poor["decision_status"] == "INSUFFICIENT_DATA"
    assert poor["severity"] == "WATCH"
    critical = TriageAgent().evaluate(evidence(rul=10, unavailable=1.))
    assert critical["decision_status"] == "INSUFFICIENT_DATA"
    assert critical["severity"] == "CRITICAL"
    repaired = TriageAgent().evaluate(evidence(invalid=True))
    assert repaired["severity"] == "WATCH"
    assert "DATA_QUALITY_CONCERN" in repaired["rule_ids"]
    unready = TriageAgent().evaluate(evidence(ready=False))
    assert "ROLLING_WINDOW_INCOMPLETE" in unready["rule_ids"]


def test_poor_quality_and_warmup_break_persistence(evidence):
    agent = TriageAgent()
    agent.evaluate(evidence(cycle=1, flag=True))
    agent.evaluate(evidence(cycle=2, flag=True))
    result = agent.evaluate(evidence(cycle=3, flag=True, unavailable=.5, ready=False))
    assert result["anomaly_streak"] == 0
    assert not agent.evaluate(evidence(cycle=4, flag=True))["persistent_anomaly"]


def test_incomplete_anomaly_evidence_does_not_consume_history(evidence):
    agent = TriageAgent()
    agent.evaluate(evidence())
    before = agent.export_state()
    for mutation in ({"anomaly_score": np.nan}, {"anomaly_flag": True},
                     {"anomaly_threshold": None}, {"data_quality_summary": {}},
                     {"warmup_status": "unknown"}):
        with pytest.raises(ValueError):
            agent.evaluate({**evidence(cycle=2), **mutation})
        assert agent.export_state() == before
    for cycle in (1, 3):
        with pytest.raises(ValueError):
            agent.evaluate(evidence(cycle=cycle))
    assert agent.export_state() == before


def test_policy_state_restore_and_reset(evidence):
    policy = TriagePolicy(critical_rul=10, high_rul=20, watch_rul=40, persistence_cycles=2)
    first = TriageAgent(policy)
    first.evaluate(evidence(rul=35, flag=True))
    restored = TriageAgent(policy)
    restored.import_state(json.loads(json.dumps(first.export_state())))
    assert restored.evaluate(evidence(cycle=2, rul=35, flag=True)) == first.evaluate(evidence(cycle=2, rul=35, flag=True))
    before = restored.export_state()
    for bad in ({**before, "version": 9}, {**before, "policy": {}},
                {**before, "engines": {"1": {"cycle": 2, "anomaly_streak": -1, "last_severity": "HIGH"}}}):
        with pytest.raises(ValueError):
            restored.import_state(bad)
        assert restored.export_state() == before
    restored.reset(1)
    assert restored.state == {}


@pytest.mark.parametrize("params", [{"critical_rul": 40}, {"watch_rul": np.inf},
    {"persistence_cycles": 0}, {"persistence_cycles": True}, {"max_unavailable_fraction": 1.}])
def test_invalid_policy(params):
    with pytest.raises(ValueError):
        TriagePolicy(**params)
