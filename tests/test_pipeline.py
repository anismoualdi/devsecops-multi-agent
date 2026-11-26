"""Smoke tests for the multi-agent pipeline."""

from src.agents.code_agent import CodeAgent
from src.agents.gate_agent import GateAgent
from src.agents.metrics_agent import MetricsAgent
from src.config import SAMPLE_REPO
from src.orchestrator import audit


def test_metrics_agent_predicts_probability():
    agent = MetricsAgent()
    result = agent.predict_code("def add(a, b):\n    return a + b\n")
    assert 0.0 <= result["metrics_risk"] <= 1.0
    assert set(result["metrics"]) >= {"loc", "cyclomatic", "num_functions"}


def test_code_agent_heuristic_flags_eval():
    agent = CodeAgent()
    agent._loaded = True
    agent._pipeline = None
    agent.method = "heuristic"
    result = agent.predict_code("def run(x):\n    return eval(x)\n")
    assert result["code_vuln"] > 0.0
    assert result["method"] == "heuristic"


def test_gate_agent_returns_verdict():
    agent = GateAgent()
    result = agent.predict(metrics_risk=0.9, code_vuln=0.9)
    assert result["verdict"] in {"PASS", "BLOCK"}


def test_orchestrator_on_sample_repo():
    summary = audit(SAMPLE_REPO, save=False, verbose=False)
    assert summary["n_files"] >= 1
    assert summary["repo_verdict"] in {"PASS", "BLOCK"}
    for row in summary["results"]:
        assert row["verdict"] in {"PASS", "BLOCK"}
