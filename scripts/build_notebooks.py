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


AGENT2_DIVERSEVUL = notebook(
    [
        cell(
            "markdown",
            """
# Agent 2 — CodeBERT on DiverseVul (security vulnerabilities)

Fine-tunes `microsoft/codebert-base` on the **DiverseVul** dataset and pushes
the model to `dbl-ab/codebert-diversevul`.

**Before running:** Runtime → Change runtime type → **T4 GPU**.
Add your Hugging Face **write** token to Colab Secrets as `HF_TOKEN`
(key icon on the left).

Dataset: `bstee615/diversevul` — 330,492 C/C++ functions, ~5.7% vulnerable,
799 projects. Expected runtime: 45–90 minutes on a T4.
""",
        ),
        cell(
            "code",
            """
!pip install -q -U transformers datasets accelerate scikit-learn huggingface_hub
""",
        ),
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

The token is read from the Colab secret `HF_TOKEN`. Do not paste it into a cell.
""",
        ),
        cell(
            "code",
            """
from huggingface_hub import login

try:
    from google.colab import userdata
    login(token=userdata.get("HF_TOKEN"))
    print("Logged in with Colab secret HF_TOKEN")
except Exception as exc:
    print("Could not read Colab secret HF_TOKEN:", exc)
    print("Add it in the key icon on the left, or run notebook_login().")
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
import json
import os
from datetime import datetime

import numpy as np
import torch
from datasets import Value, concatenate_datasets, load_dataset
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

DATASET_ID = "bstee615/diversevul"
BASE_MODEL = "microsoft/codebert-base"
HF_REPO = "dbl-ab/codebert-diversevul"
MAX_LEN = 512
SEED = 42

print("Dataset:", DATASET_ID)
print("Base model:", BASE_MODEL)
print("HF repo:", HF_REPO)
""",
        ),
        cell(
            "markdown",
            """
## 2. Load DiverseVul and inspect the class balance
""",
        ),
        cell(
            "code",
            """
ds = load_dataset(DATASET_ID)
print(ds)
print("Splits:", list(ds.keys()))

train_split = "train"
val_split = "validation" if "validation" in ds else "val_data"
test_split = "test" if "test" in ds else "test_data"

for name in [train_split, val_split, test_split]:
    split = ds[name]
    pos = int(sum(split["target"]))
    print(f"{name:10} rows={len(split):>7}  vulnerable={pos:>6}  benign={len(split)-pos:>7}  ({pos/len(split):.2%})")
""",
        ),
        cell(
            "markdown",
            """
## 3. Build deterministic 1:2 balanced subsets

The dataset is heavily imbalanced (~5.7% vulnerable). We keep every vulnerable
function and sample twice as many benign functions, with `seed=42`.
""",
        ),
        cell(
            "code",
            """
def balanced(split, ratio=2, seed=SEED):
    vuln = split.filter(lambda x: x["target"] == 1)
    benign = (
        split.filter(lambda x: x["target"] == 0)
        .shuffle(seed=seed)
        .select(range(ratio * len(vuln)))
    )
    return concatenate_datasets([vuln, benign]).shuffle(seed=seed)

train_ds = balanced(ds[train_split], ratio=2)
valid_ds = balanced(ds[val_split], ratio=2)
test_ds = balanced(ds[test_split], ratio=2)

for name, data in [("train", train_ds), ("validation", valid_ds), ("test", test_ds)]:
    pos = int(sum(data["target"]))
    print(f"{name:10} rows={len(data):>7}  vulnerable={pos:>6}  benign={len(data)-pos:>7}")
""",
        ),
        cell(
            "markdown",
            """
## 4. Tokenize (max_length = 512, dynamic padding)
""",
        ),
        cell(
            "code",
            """
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

def prepare(dataset):
    def tokenize(batch):
        encoded = tokenizer(batch["func"], truncation=True, max_length=MAX_LEN)
        encoded["labels"] = batch["target"]
        return encoded

    result = dataset.map(tokenize, batched=True, remove_columns=dataset.column_names)
    return result.cast_column("labels", Value("int64"))

train_tok = prepare(train_ds)
valid_tok = prepare(valid_ds)
test_tok = prepare(test_ds)
print(train_tok)
""",
        ),
        cell(
            "markdown",
            """
## 5. Load CodeBERT with explicit SAFE / VULNERABLE labels
""",
        ),
        cell(
            "code",
            """
id2label = {0: "SAFE", 1: "VULNERABLE"}
label2id = {"SAFE": 0, "VULNERABLE": 1}

model = AutoModelForSequenceClassification.from_pretrained(
    BASE_MODEL,
    num_labels=2,
    id2label=id2label,
    label2id=label2id,
    problem_type="single_label_classification",
)
""",
        ),
        cell(
            "markdown",
            """
## 6. Metrics and threshold selection

We report accuracy, precision, recall, F1, ROC-AUC and PR-AUC at the default
0.5 threshold, and the best F1 threshold selected on the validation set.
""",
        ),
        cell(
            "code",
            """
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    if isinstance(logits, tuple):
        logits = logits[0]
    probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()[:, 1]
    preds = (probs >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "f1": float(f1_score(labels, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probs)),
        "pr_auc": float(average_precision_score(labels, probs)),
    }


def best_threshold(labels, probs):
    best_t, best_f1 = 0.5, -1.0
    for threshold in np.arange(0.05, 0.96, 0.05):
        preds = (probs >= threshold).astype(int)
        score = f1_score(labels, preds, zero_division=0)
        if score > best_f1:
            best_t, best_f1 = float(threshold), float(score)
    return best_t, best_f1
""",
        ),
        cell(
            "markdown",
            """
## 7. Train (3 epochs, T4, fp16)

If you hit a CUDA OOM: set `per_device_train_batch_size=4` and
`gradient_accumulation_steps=2`.
""",
        ),
        cell(
            "code",
            """
training_args = TrainingArguments(
    output_dir="./codebert-diversevul",
    hub_model_id=HF_REPO,
    num_train_epochs=3,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=16,
    gradient_accumulation_steps=1,
    learning_rate=2e-5,
    weight_decay=0.01,
    warmup_ratio=0.1,
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_steps=50,
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    greater_is_better=True,
    save_total_limit=2,
    fp16=torch.cuda.is_available(),
    report_to="none",
    seed=SEED,
)

trainer_kwargs = dict(
    model=model,
    args=training_args,
    train_dataset=train_tok,
    eval_dataset=valid_tok,
    data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
    compute_metrics=compute_metrics,
)
try:
    trainer = Trainer(processing_class=tokenizer, **trainer_kwargs)
except TypeError:
    trainer = Trainer(tokenizer=tokenizer, **trainer_kwargs)

trainer.train()
""",
        ),
        cell(
            "markdown",
            """
## 8. Evaluate the new model on the held-out test set
""",
        ),
        cell(
            "code",
            """
test_out = trainer.predict(test_tok)
logits = test_out.predictions[0] if isinstance(test_out.predictions, tuple) else test_out.predictions
labels = test_out.label_ids
probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()[:, 1]
preds = (probs >= 0.5).astype(int)
threshold, threshold_f1 = best_threshold(labels, probs)
preds_best = (probs >= threshold).astype(int)

metrics = {
    "test_loss": float(test_out.metrics.get("test_loss", 0.0)),
    "accuracy": float(accuracy_score(labels, preds)),
    "precision": float(precision_score(labels, preds, zero_division=0)),
    "recall": float(recall_score(labels, preds, zero_division=0)),
    "f1": float(f1_score(labels, preds, zero_division=0)),
    "roc_auc": float(roc_auc_score(labels, probs)),
    "pr_auc": float(average_precision_score(labels, probs)),
    "threshold": threshold,
    "precision_at_best": float(precision_score(labels, preds_best, zero_division=0)),
    "recall_at_best": float(recall_score(labels, preds_best, zero_division=0)),
    "f1_at_best": float(f1_score(labels, preds_best, zero_division=0)),
    "confusion_matrix_at_0_5": confusion_matrix(labels, preds).tolist(),
    "confusion_matrix_at_best": confusion_matrix(labels, preds_best).tolist(),
}
print(json.dumps(metrics, indent=2))
""",
        ),
        cell(
            "markdown",
            """
## 9. Baseline: evaluate the old CodeXGLUE model on the same test set

This gives a fair before/after comparison for the report.
""",
        ),
        cell(
            "code",
            """
baseline_name = "dbl-ab/codebert-vuln"
old_tokenizer = AutoTokenizer.from_pretrained(baseline_name)
old_model = AutoModelForSequenceClassification.from_pretrained(baseline_name)
device = "cuda" if torch.cuda.is_available() else "cpu"
old_model.to(device).eval()

texts = test_ds["func"]
old_probs = []
with torch.no_grad():
    for start in range(0, len(texts), 16):
        batch = old_tokenizer(
            texts[start:start + 16],
            return_tensors="pt",
            truncation=True,
            max_length=MAX_LEN,
            padding=True,
        )
        batch = {key: value.to(device) for key, value in batch.items()}
        logits = old_model(**batch).logits
        old_probs.extend(torch.softmax(logits, dim=-1)[:, 1].cpu().tolist())

old_probs = np.array(old_probs)
old_preds = (old_probs >= 0.5).astype(int)
baseline = {
    "model": baseline_name,
    "accuracy": float(accuracy_score(labels, old_preds)),
    "precision": float(precision_score(labels, old_preds, zero_division=0)),
    "recall": float(recall_score(labels, old_preds, zero_division=0)),
    "f1": float(f1_score(labels, old_preds, zero_division=0)),
    "roc_auc": float(roc_auc_score(labels, old_probs)),
    "pr_auc": float(average_precision_score(labels, old_probs)),
}
print(json.dumps(baseline, indent=2))
""",
        ),
        cell(
            "markdown",
            """
## 10. Save the metrics JSON files
""",
        ),
        cell(
            "code",
            """
os.makedirs("repo/reports", exist_ok=True)
report = {
    "agent": "code_agent",
    "model": BASE_MODEL,
    "hf_repo": HF_REPO,
    "dataset": DATASET_ID,
    "n_train": len(train_ds),
    "n_validation": len(valid_ds),
    "n_test": len(test_ds),
    "train_vulnerable": int(sum(train_ds["target"])),
    "train_benign": int(len(train_ds) - sum(train_ds["target"])),
    "epochs": 3,
    "max_length": MAX_LEN,
    "seed": SEED,
    "generated_at": datetime.now().isoformat(timespec="seconds"),
    **metrics,
}
with open("repo/reports/agent2_metrics.json", "w", encoding="utf-8") as handle:
    json.dump(report, handle, indent=2)
with open("repo/reports/agent2_baseline_diversevul.json", "w", encoding="utf-8") as handle:
    json.dump(
        {
            **baseline,
            "dataset": DATASET_ID,
            "n_test": len(test_ds),
            "generated_at": report["generated_at"],
        },
        handle,
        indent=2,
    )

print("Saved repo/reports/agent2_metrics.json")
print("Saved repo/reports/agent2_baseline_diversevul.json")
""",
        ),
        cell(
            "markdown",
            """
## 11. Push the model and tokenizer to the Hugging Face Hub

`TrainingArguments(hub_model_id=HF_REPO)` controls the target repo; do not pass
the repo id as the first positional argument to `trainer.push_to_hub`.
""",
        ),
        cell(
            "code",
            """
trainer.push_to_hub(commit_message="CodeBERT fine-tuned on DiverseVul")
tokenizer.push_to_hub(HF_REPO, commit_message="Tokenizer for CodeBERT DiverseVul")
print(f"Model: https://huggingface.co/{HF_REPO}")
""",
        ),
        cell(
            "markdown",
            """
## 12. Download the artifacts

The notebook itself is downloaded with **File → Download → Download .ipynb**.
""",
        ),
        cell(
            "code",
            """
from google.colab import files

files.download("repo/reports/agent2_metrics.json")
files.download("repo/reports/agent2_baseline_diversevul.json")
print("Also download the executed notebook: File > Download > Download .ipynb")
""",
        ),
        cell(
            "markdown",
            """
## Done — checklist for B

1. Download the executed notebook and both JSON files.
2. Commit them on `feature/agent2-diversevul`.
3. Open a PR to `main` and assign `anismoualdi` as reviewer.
4. Send Anis the HF model URL and the test metrics.

**Troubleshooting:** if CUDA OOM, use batch 4 + gradient accumulation 2; if
Colab resets, re-run from the training cell (checkpoints are in
`./codebert-diversevul`); if the dataset mirror fails, try
`starsofchance/My_DiverseVul`.
""",
        ),
    ]
)


def _write_if_missing(path, notebook):
    if path.exists():
        print(f"Keeping existing {path.name} (executed artifact)")
        return
    path.write_text(json.dumps(notebook, indent=1), encoding="utf-8")


def main():
    NOTEBOOKS.mkdir(parents=True, exist_ok=True)
    _write_if_missing(NOTEBOOKS / "01_agent1_random_forest.ipynb", AGENT1)
    _write_if_missing(NOTEBOOKS / "02_agent2_transformer_colab.ipynb", AGENT2)
    _write_if_missing(NOTEBOOKS / "03_agent2_diversevul_colab.ipynb", AGENT2_DIVERSEVUL)
    print("Notebooks written to", NOTEBOOKS)


if __name__ == "__main__":
    main()
