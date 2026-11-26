"""Generate the two Jupyter notebooks used by the team.

Run with:  python scripts/build_notebooks.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS = ROOT / "notebooks"


def cell(kind, source):
    base = {"cell_type": kind, "metadata": {}, "source": source.strip("\n")}
    if kind == "code":
        base.update({"execution_count": None, "outputs": []})
    return base


def notebook(cells):
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


AGENT1 = notebook(
    [
        cell(
            "markdown",
            """
# Agent 1 — Random Forest (Software Defect Prediction)

Trains a Random Forest on the NASA/PROMISE-style defect dataset (or the bundled
offline sample) and saves `reports/agent1_metrics.json`.
""",
        ),
        cell(
            "code",
            """
import sys
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

from src.agents.metrics_agent import MetricsAgent

agent = MetricsAgent()
metrics = agent.train(save=True, report=True)
metrics
""",
        ),
        cell(
            "markdown",
            """
## Predict the risk of a single file
""",
        ),
        cell(
            "code",
            """
from src.config import SAMPLE_REPO

agent.predict_file(SAMPLE_REPO / "vulnerable_app.py")
""",
        ),
        cell(
            "code",
            """
import json

print(json.dumps(metrics, indent=2))
""",
        ),
    ]
)

AGENT2 = notebook(
    [
        cell(
            "markdown",
            """
# Agent 2 — Transformer (Code Vulnerability Detection)

Fine-tunes `microsoft/codebert-base` on CodeXGLUE defect detection
(DiverseVul-style data) and pushes the model to the Hugging Face Hub.

**Before running:** Runtime → Change runtime type → **T4 GPU**.
Create a free account at https://huggingface.co/join if needed.
""",
        ),
        cell("code", "!pip install -q transformers datasets accelerate scikit-learn huggingface_hub"),
        cell(
            "code",
            """
import torch
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
""",
        ),
        cell(
            "markdown",
            """
## 1. Log in to Hugging Face

Paste a token with **write** access when prompted.
""",
        ),
        cell(
            "code",
            """
from huggingface_hub import notebook_login
notebook_login()
""",
        ),
        cell(
            "code",
            """
!git clone -q https://github.com/anismoualdi/devsecops-multi-agent.git repo || true
""",
        ),
        cell(
            "code",
            """
import os, json, numpy as np, torch
from datasets import load_dataset

HF_USERNAME = "dbl-ab"
MODEL_NAME = "microsoft/codebert-base"
OUTPUT_DIR = "codebert-vuln"

try:
    ds = load_dataset("code_x_glue_cc_defect_detection")
    print(ds)
    USE_REAL = True
except Exception as exc:
    print("Could not load CodeXGLUE:", exc)
    print("Falling back to the bundled sample from the repository.")
    USE_REAL = False
""",
        ),
        cell(
            "code",
            """
if USE_REAL:
    train_ds = ds["train"].shuffle(seed=42).select(range(min(2000, len(ds["train"]))))
    valid_ds = ds["validation"].shuffle(seed=42).select(range(min(500, len(ds["validation"]))))
    test_ds = ds["test"].shuffle(seed=42).select(range(min(500, len(ds["test"]))))
else:
    from datasets import Dataset
    rows = [json.loads(line) for line in open("repo/data/samples/vuln_sample.jsonl", encoding="utf-8")]
    data = Dataset.from_list([{"func": r["code"], "target": int(r["label"])} for r in rows])
    train_ds, valid_ds, test_ds = data, data, data

TEXT_COLUMN = "func"
print(train_ds)
""",
        ),
        cell(
            "code",
            """
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize(batch):
    return tokenizer(batch[TEXT_COLUMN], truncation=True, max_length=256)

train_tok = train_ds.map(tokenize, batched=True)
valid_tok = valid_ds.map(tokenize, batched=True)
test_tok = test_ds.map(tokenize, batched=True)
""",
        ),
        cell(
            "code",
            """
from transformers import AutoModelForSequenceClassification

id2label = {0: "SAFE", 1: "VULNERABLE"}
label2id = {"SAFE": 0, "VULNERABLE": 1}

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=2, id2label=id2label, label2id=label2id
)
""",
        ),
        cell(
            "code",
            """
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()[:, 1]
    preds = (probs >= 0.5).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="binary", zero_division=0)
    try:
        auc = roc_auc_score(labels, probs)
    except Exception:
        auc = 0.0
    return {"accuracy": accuracy_score(labels, preds), "precision": p, "recall": r, "f1": f1, "roc_auc": auc}
""",
        ),
        cell(
            "code",
            """
from transformers import TrainingArguments, Trainer

args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=2,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=16,
    learning_rate=2e-5,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    logging_steps=50,
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    report_to="none",
    fp16=torch.cuda.is_available(),
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_tok,
    eval_dataset=valid_tok,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics,
)
trainer.train()
""",
        ),
        cell(
            "code",
            """
test_out = trainer.predict(test_tok)
metrics = compute_metrics((test_out.predictions, test_out.label_ids))
print(metrics)

os.makedirs("repo/reports", exist_ok=True)
from datetime import datetime
report = {
    **metrics,
    "agent": "code_agent",
    "generated_at": datetime.now().isoformat(timespec="seconds"),
    "model": "microsoft/codebert-base",
    "dataset": "CodeXGLUE defect detection" if USE_REAL else "bundled sample",
    "n_train": len(train_ds),
}
with open("repo/reports/agent2_metrics.json", "w", encoding="utf-8") as handle:
    json.dump(report, handle, indent=2)
print("Saved repo/reports/agent2_metrics.json")
""",
        ),
        cell(
            "code",
            """
trainer.push_to_hub(f"{HF_USERNAME}/codebert-vuln")
tokenizer.push_to_hub(f"{HF_USERNAME}/codebert-vuln")
print(f"Model available at https://huggingface.co/{HF_USERNAME}/codebert-vuln")
""",
        ),
        cell(
            "markdown",
            """
## Done

1. Download this executed notebook.
2. Download `repo/reports/agent2_metrics.json`.
3. Put both into your local clone, then commit and push from your laptop.
""",
        ),
    ]
)


def main():
    NOTEBOOKS.mkdir(parents=True, exist_ok=True)
    (NOTEBOOKS / "01_agent1_random_forest.ipynb").write_text(
        json.dumps(AGENT1, indent=1), encoding="utf-8"
    )
    (NOTEBOOKS / "02_agent2_transformer_colab.ipynb").write_text(
        json.dumps(AGENT2, indent=1), encoding="utf-8"
    )
    print("Notebooks written to", NOTEBOOKS)


if __name__ == "__main__":
    main()
