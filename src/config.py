"""Central configuration: paths, feature schema and thresholds."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
SAMPLES_DIR = DATA_DIR / "samples"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
DEMO_DIR = ROOT / "demo"
SAMPLE_REPO = DEMO_DIR / "sample_repo"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

DEFECT_SAMPLE = SAMPLES_DIR / "defect_sample.csv"
VULN_SAMPLE = SAMPLES_DIR / "vuln_sample.jsonl"

RF_MODEL_PATH = MODELS_DIR / "rf_defect.joblib"
GATE_MODEL_PATH = MODELS_DIR / "gate_tree.joblib"

CODEBERT_MODEL_ID = os.environ.get(
    "CODEBERT_MODEL_ID", "dbl-ab/codebert-diversevul"
)

METRICS_FEATURES = [
    "loc",
    "cyclomatic",
    "num_functions",
    "comment_ratio",
    "max_nesting",
    "avg_line_length",
    "num_imports",
]

CODE_EXTENSIONS = {".py", ".c", ".cc", ".cpp", ".h", ".hpp", ".java", ".js", ".ts"}

THRESHOLDS = {
    "metrics_risk": 0.65,
    "code_vuln": 0.70,
    "block_score": 1.10,
}
