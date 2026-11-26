"""Agent 1 - static software metrics analysed with a Random Forest.

The Random Forest predicts the probability that a module is defective based on
tabular metrics (LOC, cyclomatic complexity, comment ratio, ...).
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from ..config import METRICS_FEATURES, REPORTS_DIR, RF_MODEL_PATH
from ..data.load_defect import load_defect_dataframe
from ..utils.metrics import compute_code_metrics, metrics_to_vector


def _jsonable(value):
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    return float(value)


class MetricsAgent:
    name = "metrics_agent"

    def __init__(self, model_path=None):
        self.model_path = Path(model_path) if model_path else RF_MODEL_PATH
        self.model = None

    def _ensure_model(self):
        if self.model is not None:
            return
        if self.model_path.exists():
            self.model = joblib.load(self.model_path)
        else:
            self.train(save=True)

    def train(self, save=True, report=True):
        X, y = load_defect_dataframe()
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y
        )

        clf = RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
        clf.fit(X_train, y_train)

        y_pred = clf.predict(X_test)
        y_proba = clf.predict_proba(X_test)[:, 1]
        try:
            auc = roc_auc_score(y_test, y_proba)
        except ValueError:
            auc = 0.0

        metrics = {
            "agent": self.name,
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "model": "RandomForestClassifier",
            "dataset": "NASA/PROMISE (or bundled sample)",
            "n_samples": int(len(X)),
            "n_features": int(len(METRICS_FEATURES)),
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred, zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, zero_division=0)),
            "f1": float(f1_score(y_test, y_pred, zero_division=0)),
            "roc_auc": float(auc),
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
            "feature_importances": {
                name: float(imp)
                for name, imp in zip(METRICS_FEATURES, clf.feature_importances_)
            },
        }

        self.model = clf
        if save:
            joblib.dump(clf, self.model_path)
        if report:
            REPORTS_DIR.mkdir(parents=True, exist_ok=True)
            (REPORTS_DIR / "agent1_metrics.json").write_text(
                json.dumps(metrics, indent=2), encoding="utf-8"
            )
        print(
            f"[agent1] trained RandomForest  "
            f"f1={metrics['f1']:.3f}  auc={metrics['roc_auc']:.3f}"
        )
        return metrics

    def predict_code(self, code, file="<string>"):
        self._ensure_model()
        metrics = compute_code_metrics(code)
        vector = pd.DataFrame([metrics_to_vector(metrics)], columns=METRICS_FEATURES)
        risk = float(self.model.predict_proba(vector)[0][1])
        return {
            "agent": self.name,
            "file": file,
            "metrics_risk": round(risk, 4),
            "metrics": metrics,
        }

    def predict_file(self, path):
        path = Path(path)
        code = path.read_text(encoding="utf-8", errors="ignore")
        return self.predict_code(code, file=str(path))


def main():
    parser = argparse.ArgumentParser(description="Agent 1 - Random Forest")
    parser.add_argument("--train", action="store_true", help="train and save the model")
    parser.add_argument("--save-reports", action="store_true", help="write metrics JSON")
    parser.add_argument("--file", help="predict risk for a single file")
    args = parser.parse_args()

    agent = MetricsAgent()
    if args.train:
        agent.train(save=True, report=args.save_reports or True)
    if args.file:
        print(json.dumps(agent.predict_file(args.file), indent=2))
    if not args.train and not args.file:
        print(json.dumps(agent.train(save=True, report=True), indent=2))


if __name__ == "__main__":
    main()
