"""Agent 3 - release gate using a Decision Tree.

There is no public dataset that labels a repository as "deploy" or "block", so
the Decision Tree is trained on a synthetic combined feature table built from
the two upstream agents' scores. The labelling rule encodes the release policy
and the tree learns it, giving an interpretable PASS/BLOCK verdict.
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from ..config import GATE_MODEL_PATH, REPORTS_DIR, THRESHOLDS

GATE_FEATURES = [
    "metrics_risk",
    "code_vuln",
    "num_files_flagged",
    "max_file_size",
    "avg_metrics_risk",
]


class GateAgent:
    name = "gate_agent"

    def __init__(self, model_path=None):
        self.model_path = Path(model_path) if model_path else GATE_MODEL_PATH
        self.model = None

    def _ensure_model(self):
        if self.model is not None:
            return
        if self.model_path.exists():
            self.model = joblib.load(self.model_path)
        else:
            self.train(save=True)

    def train(self, n_samples=3000, save=True, report=True, seed=42):
        rng = np.random.default_rng(seed)
        metrics_risk = rng.random(n_samples)
        code_vuln = rng.random(n_samples)
        num_files_flagged = rng.integers(0, 10, n_samples)
        max_file_size = rng.integers(10, 5000, n_samples)
        avg_metrics_risk = np.clip(metrics_risk + rng.normal(0, 0.05, n_samples), 0, 1)

        X = pd.DataFrame(
            {
                "metrics_risk": metrics_risk,
                "code_vuln": code_vuln,
                "num_files_flagged": num_files_flagged,
                "max_file_size": max_file_size,
                "avg_metrics_risk": avg_metrics_risk,
            }
        )

        combined = metrics_risk + 1.1 * code_vuln + 0.02 * num_files_flagged
        block = (
            (metrics_risk > THRESHOLDS["metrics_risk"])
            | (code_vuln > THRESHOLDS["code_vuln"])
            | (combined > THRESHOLDS["block_score"])
        )
        y = block.astype(int)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=seed, stratify=y
        )
        clf = DecisionTreeClassifier(
            max_depth=5, class_weight="balanced", random_state=seed
        )
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        metrics = {
            "agent": self.name,
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "model": "DecisionTreeClassifier",
            "dataset": "synthetic combined agent scores",
            "n_samples": int(n_samples),
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "f1": float(f1_score(y_test, y_pred, zero_division=0)),
            "thresholds": THRESHOLDS,
        }

        self.model = clf
        if save:
            joblib.dump(clf, self.model_path)
        if report:
            REPORTS_DIR.mkdir(parents=True, exist_ok=True)
            (REPORTS_DIR / "agent3_metrics.json").write_text(
                json.dumps(metrics, indent=2), encoding="utf-8"
            )
        print(f"[agent3] trained DecisionTree  f1={metrics['f1']:.3f}")
        return metrics

    def predict(
        self,
        metrics_risk,
        code_vuln,
        num_files_flagged=1,
        max_file_size=0,
        avg_metrics_risk=None,
    ):
        self._ensure_model()
        if avg_metrics_risk is None:
            avg_metrics_risk = metrics_risk
        row = pd.DataFrame(
            [
                {
                    "metrics_risk": float(metrics_risk),
                    "code_vuln": float(code_vuln),
                    "num_files_flagged": int(num_files_flagged),
                    "max_file_size": int(max_file_size),
                    "avg_metrics_risk": float(avg_metrics_risk),
                }
            ],
            columns=GATE_FEATURES,
        )
        block_proba = float(self.model.predict_proba(row)[0][1])
        verdict = "BLOCK" if block_proba >= 0.5 else "PASS"

        reasons = []
        if metrics_risk > THRESHOLDS["metrics_risk"]:
            reasons.append("high static-metric defect risk")
        if code_vuln > THRESHOLDS["code_vuln"]:
            reasons.append("code risk detected by transformer + static rules")
        if metrics_risk + 1.1 * code_vuln > THRESHOLDS["block_score"]:
            reasons.append("combined risk above release-gate threshold")
        if verdict == "PASS":
            reasons = ["all agent scores below release-gate thresholds"]

        return {
            "agent": self.name,
            "verdict": verdict,
            "block_probability": round(block_proba, 4),
            "reasons": reasons,
        }


def main():
    parser = argparse.ArgumentParser(description="Agent 3 - release gate")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--metrics-risk", type=float, default=0.5)
    parser.add_argument("--code-vuln", type=float, default=0.5)
    args = parser.parse_args()

    agent = GateAgent()
    if args.train:
        agent.train(save=True, report=True)
    print(
        json.dumps(
            agent.predict(args.metrics_risk, args.code_vuln), indent=2
        )
    )


if __name__ == "__main__":
    main()
