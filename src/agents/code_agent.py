"""Agent 2 - source-code vulnerability detection with a Transformer.

In production/demo the agent loads the fine-tuned CodeBERT model from the
Hugging Face Hub (``dbl-ab/codebert-diversevul``). The transformer probability is
blended 50/50 with the static security rules below, which keeps the score
honest on short/out-of-distribution snippets where the model tends to saturate.
If ``transformers`` is not installed, the model cannot be reached, or there is
no network, it falls back to the static heuristic so the pipeline never breaks.
"""

import argparse
import json
import re
from pathlib import Path

from ..config import CODEBERT_MODEL_ID

RISK_PATTERNS = [
    (r"\beval\s*\(", 0.60, "dynamic code evaluation (eval)"),
    (r"\bexec\s*\(", 0.60, "dynamic code execution (exec)"),
    (r"os\.system\s*\(", 0.70, "shell command via os.system"),
    (r"subprocess\.[a-z_]+\([^)]*shell\s*=\s*True", 0.70, "shell=True subprocess"),
    (r"exec\s*\([^)]*shell\s*:\s*true", 0.70, "shell execution via child_process"),
    (r"\bpickle\.loads?\s*\(", 0.60, "unsafe pickle deserialization"),
    (r"\bmarshal\.loads?\s*\(", 0.60, "unsafe marshal deserialization"),
    (r"\bstrcpy\s*\(", 0.50, "unbounded strcpy"),
    (r"\bgets\s*\(", 0.80, "unbounded gets"),
    (r"\bsystem\s*\(", 0.40, "system() call"),
    (r"SELECT\b[^;]*\+", 0.60, "SQL string concatenation"),
    (r"(password|secret|api_key|token)\s*=\s*['\"][^'\"]+['\"]", 0.50, "hardcoded secret"),
    (r"\bmd5\s*\(", 0.30, "weak hash (md5)"),
    (r"verify\s*=\s*False", 0.40, "TLS verification disabled"),
    (r"yaml\.load\s*\((?![^)]*Loader)", 0.50, "unsafe yaml.load"),
    (r"dangerouslySetInnerHTML", 0.50, "raw HTML injection (XSS)"),
    (r"Runtime\.getRuntime\(\)\.exec", 0.60, "Runtime.exec command execution"),
]

_POSITIVE = ("VULN", "DEFECT", "BUG", "LABEL_1", "UNSAFE")
_NEGATIVE = ("SAFE", "BENIGN", "LABEL_0", "CLEAN")


def _to_vulnerability(label, score):
    label = str(label).upper()
    if any(marker in label for marker in _POSITIVE):
        return float(score)
    if any(marker in label for marker in _NEGATIVE):
        return 1.0 - float(score)
    return float(score)


class CodeAgent:
    name = "code_agent"

    def __init__(self, model_id=None):
        self.model_id = model_id or CODEBERT_MODEL_ID
        self._pipeline = None
        self._loaded = False
        self.method = "uninitialised"

    def _load_pipeline(self):
        if self._loaded:
            return self._pipeline
        self._loaded = True
        try:
            from transformers import pipeline

            self._pipeline = pipeline(
                "text-classification",
                model=self.model_id,
                tokenizer=self.model_id,
                truncation=True,
                max_length=512,
            )
            self.method = "transformer"
            print(f"[agent2] loaded transformer: {self.model_id}")
        except Exception as exc:  # pragma: no cover - depends on environment
            self._pipeline = None
            self.method = "heuristic"
            print(
                f"[agent2] transformer unavailable ({type(exc).__name__}: {exc}); "
                "using static heuristic fallback"
            )
        return self._pipeline

    def _heuristic(self, code):
        score = 0.0
        reasons = []
        for pattern, weight, label in RISK_PATTERNS:
            if re.search(pattern, code, re.IGNORECASE):
                score += weight
                reasons.append(label)
        score = min(score, 1.0)
        return {
            "agent": self.name,
            "code_vuln": round(score, 4),
            "method": "heuristic",
            "reasons": reasons,
        }

    TRANSFORMER_WEIGHT = 0.5
    HEURISTIC_WEIGHT = 0.5

    def predict_code(self, code, file="<string>"):
        heuristic = self._heuristic(code)
        pipe = self._load_pipeline()
        if pipe is not None:
            try:
                output = pipe(code[:4000])[0]
                transformer_vuln = _to_vulnerability(
                    output.get("label", ""), output.get("score", 0.0)
                )
                blended = (
                    self.TRANSFORMER_WEIGHT * transformer_vuln
                    + self.HEURISTIC_WEIGHT * heuristic["code_vuln"]
                )
                return {
                    "agent": self.name,
                    "file": file,
                    "code_vuln": round(blended, 4),
                    "method": "transformer+heuristic",
                    "transformer_score": round(transformer_vuln, 4),
                    "heuristic_score": heuristic["code_vuln"],
                    "label": output.get("label"),
                    "reasons": heuristic["reasons"],
                }
            except Exception as exc:  # pragma: no cover
                print(f"[agent2] transformer inference failed ({exc}); using heuristic")

        heuristic["file"] = file
        return heuristic

    def predict_file(self, path):
        path = Path(path)
        code = path.read_text(encoding="utf-8", errors="ignore")
        return self.predict_code(code, file=str(path))


def main():
    parser = argparse.ArgumentParser(description="Agent 2 - Transformer code scanner")
    parser.add_argument("--file", help="scan a single file")
    parser.add_argument("--model-id", help="override the Hugging Face model id")
    args = parser.parse_args()

    agent = CodeAgent(model_id=args.model_id)
    if not args.file:
        parser.error("--file is required")
    print(json.dumps(agent.predict_file(args.file), indent=2))


if __name__ == "__main__":
    main()
