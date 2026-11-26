"""Orchestrator: run the three agents over a file or a repository folder.

Usage:
    python -m src.orchestrator --path demo/sample_repo
    python -m src.orchestrator --path some/file.py --json
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

from .agents.code_agent import CodeAgent
from .agents.gate_agent import GateAgent
from .agents.metrics_agent import MetricsAgent
from .config import CODE_EXTENSIONS, REPORTS_DIR, THRESHOLDS


def iter_code_files(path):
    path = Path(path)
    if path.is_file():
        return [path]
    files = []
    for candidate in sorted(path.rglob("*")):
        if not candidate.is_file():
            continue
        if ".git" in candidate.parts:
            continue
        if candidate.suffix.lower() in CODE_EXTENSIONS:
            files.append(candidate)
    return files


def audit(path, save=True, verbose=True, agents=None):
    files = iter_code_files(path)
    if not files:
        raise FileNotFoundError(f"No supported source files found in: {path}")

    if agents is None:
        metrics_agent, code_agent, gate_agent = MetricsAgent(), CodeAgent(), GateAgent()
    else:
        metrics_agent, code_agent, gate_agent = agents

    partial = []
    for file in files:
        metrics_result = metrics_agent.predict_file(file)
        code_result = code_agent.predict_file(file)
        partial.append((file, metrics_result, code_result))

    flagged = sum(
        1
        for _, m, c in partial
        if m["metrics_risk"] > THRESHOLDS["metrics_risk"]
        or c["code_vuln"] > THRESHOLDS["code_vuln"]
    )

    results = []
    for file, metrics_result, code_result in partial:
        gate_result = gate_agent.predict(
            metrics_risk=metrics_result["metrics_risk"],
            code_vuln=code_result["code_vuln"],
            num_files_flagged=flagged,
            max_file_size=file.stat().st_size,
            avg_metrics_risk=metrics_result["metrics_risk"],
        )
        results.append(
            {
                "file": str(file),
                "name": file.name,
                "metrics_risk": metrics_result["metrics_risk"],
                "code_vuln": code_result["code_vuln"],
                "code_method": code_result["method"],
                "verdict": gate_result["verdict"],
                "block_probability": gate_result["block_probability"],
                "reasons": gate_result["reasons"],
                "metrics": metrics_result["metrics"],
            }
        )

    blocked = [r for r in results if r["verdict"] == "BLOCK"]
    summary = {
        "path": str(path),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "n_files": len(results),
        "n_blocked": len(blocked),
        "repo_verdict": "BLOCK" if blocked else "PASS",
        "agents": {
            "metrics_agent": "RandomForestClassifier",
            "code_agent": code_agent.method,
            "gate_agent": "DecisionTreeClassifier",
        },
        "results": results,
    }

    if save:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        payload = json.dumps(summary, indent=2)
        (REPORTS_DIR / f"audit_{stamp}.json").write_text(payload, encoding="utf-8")
        (REPORTS_DIR / "latest_audit.json").write_text(payload, encoding="utf-8")

    if verbose:
        _print_summary(summary)

    return summary


def _print_summary(summary):
    print()
    print(f"Audit: {summary['path']}")
    print(f"{'FILE':<38}{'METRICS':>9}{'CODE':>9}{'VERDICT':>10}")
    print("-" * 66)
    for row in summary["results"]:
        print(
            f"{row['name'][:37]:<38}"
            f"{row['metrics_risk']:>9.3f}"
            f"{row['code_vuln']:>9.3f}"
            f"{row['verdict']:>10}"
        )
    print("-" * 66)
    print(
        f"Files: {summary['n_files']}  Blocked: {summary['n_blocked']}  "
        f"Repository verdict: {summary['repo_verdict']}"
    )
    print()


def main():
    parser = argparse.ArgumentParser(description="DevSecOps multi-agent auditor")
    parser.add_argument("--path", required=True, help="file or folder to audit")
    parser.add_argument("--json", action="store_true", help="print raw JSON summary")
    parser.add_argument("--no-save", action="store_true", help="do not write a report")
    args = parser.parse_args()

    summary = audit(args.path, save=not args.no_save, verbose=not args.json)
    if args.json:
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
