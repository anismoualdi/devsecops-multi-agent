# DevSecOps Multi-Agent Vulnerability Auditor

**Data Mining project 11** — an automated software vulnerability audit that
analyses a repository and decides whether it is safe to deploy.

Three agents, one coordinator:

| Agent | Model | Input | Output |
|---|---|---|---|
| Agent 1 — `metrics_agent` | Random Forest | static code metrics (LOC, cyclomatic, comments, ...) | `metrics_risk` (0–1) |
| Agent 2 — `code_agent` | Transformer (CodeBERT) + static rules | raw source code | `code_vuln` (0–1) |
| Agent 3 — `gate_agent` | Decision Tree | both scores + context | `PASS` / `BLOCK` |

The orchestrator runs all three agents over a file or folder and produces a
per-file table plus a repository-level verdict.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Arch/uv alternative (no pip inside the uv venv):
# uv venv --python 3.12 .venv
# uv pip install --python .venv/bin/python -r requirements.txt

# train Agent 1 and Agent 3 (Agent 2 loads the fine-tuned model from the
# Hugging Face Hub and blends it with static rules; rules-only if unavailable)
python -m src.agents.metrics_agent --train --save-reports
python -m src.agents.gate_agent --train

# audit the bundled sample repository
python -m src.orchestrator --path demo/sample_repo

# launch the demo
streamlit run demo/app.py
```

The pipeline works fully offline thanks to tiny sample datasets in
`data/samples/`. Drop the real NASA/PROMISE CSV in `data/raw/` and Agent 1 will
use it automatically when its columns can be mapped.

## Agent 2 (Transformer) — Google Colab

Two notebooks are available:

| Notebook | Dataset | Model repo | Purpose |
|---|---|---|---|
| `notebooks/02_agent2_transformer_colab.ipynb` | CodeXGLUE defect detection | `dbl-ab/codebert-vuln` | Baseline (already executed) |
| `notebooks/03_agent2_diversevul_colab.ipynb` | DiverseVul (security vulnerabilities) | `dbl-ab/codebert-diversevul` | Security-specific retraining |

1. Open the notebook in [Google Colab](https://colab.research.google.com).
2. Runtime → Change runtime type → **T4 GPU**.
3. Add a Hugging Face **write** token to Colab Secrets as `HF_TOKEN`.
4. Run all cells. The model is pushed to the repo shown above.
5. Put `reports/agent2_metrics.json` (and the baseline JSON for the DiverseVul
   run) back into the repository.

`src/agents/code_agent.py` loads the model id from `CODEBERT_MODEL_ID`
(default `dbl-ab/codebert-diversevul`) and blends the transformer probability
50/50 with the static security rules. The blend stops short/out-of-distribution
snippets from saturating to a false positive; if the model or `transformers` is
unavailable the agent falls back to the rules alone, so the demo never breaks.

The DiverseVul model is hosted at `dbl-ab/codebert-diversevul`. The earlier
`dbl-ab/codebert-vuln-diversevul` repo is empty/unused because of a Hub
push-target bug; do not point the config at it.

## Project structure

```
data/samples/        tiny offline datasets (committed)
data/raw/            full datasets (gitignored)
src/agents/          the three agents
src/data/            dataset loaders
src/orchestrator.py  runs all agents over a repo
demo/app.py          Streamlit UI
notebooks/           Agent 1 notebook + Agent 2 CodeXGLUE/DiverseVul notebooks
reports/             metrics JSON written by each agent
tests/               smoke tests
```

## Team workflow (3 people)

| Person | GitHub | Branch | Scope |
|---|---|---|---|
| Anis | `anismoualdi` | `feature/agent3-gate-orchestrator` | Agent 3, orchestrator, demo, merges |
| Ouais | `ouaisBZ5` | `feature/agent1-random-forest` | Agent 1, defect data |
| Abdurrahman
 | `dbl-ab` | `feature/agent2-transformer`, `feature/agent2-diversevul` | Agent 2, Colab, HF models |
Daily commands:

```bash
git checkout main
git pull origin main
git checkout <your-branch>
git merge main
# ... work ...
git add .
git commit -m "agent1: <what you did>"
git push
```

## Tests

```bash
python -m pytest -q
```

## Notes / limitations

- The bundled defect sample is synthetic and uses the same feature schema that
  is computed from real source files, so training and inference always agree.
  Real NASA/PROMISE data is used when available.
- Agent 3 is trained on synthetic combined agent scores because no public
  dataset labels repositories as "deploy/block"; its labelling rule encodes the
  release policy and the tree makes it interpretable.
- Agent 2's baseline is fine-tuned on CodeXGLUE **defect** detection, not a
  security-specific dataset. Its held-out test metrics are modest
  (accuracy ≈ 0.59, F1 ≈ 0.62, ROC-AUC ≈ 0.67) and the raw model saturates on
  very short snippets; the 50/50 blend with static security rules keeps the
  demo meaningful. The DiverseVul fine-tune is the default model
  (`dbl-ab/codebert-diversevul`): on the same 5,793-row DiverseVul test split it
  reaches accuracy ≈ 0.73, F1 ≈ 0.60 and ROC-AUC ≈ 0.78, versus F1 ≈ 0.52 and
  ROC-AUC ≈ 0.59 for the old model. The notebook writes a before/after
  comparison for the report.
- Vulnerability detection is a decision aid, not a replacement for a full
  security review.
