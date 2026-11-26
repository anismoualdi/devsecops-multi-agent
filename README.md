# DevSecOps Multi-Agent Vulnerability Auditor

**Data Mining project 11** — an automated software vulnerability audit that
analyses a repository and decides whether it is safe to deploy.

Three agents, one coordinator:

| Agent | Model | Input | Output |
|---|---|---|---|
| Agent 1 — `metrics_agent` | Random Forest | static code metrics (LOC, cyclomatic, comments, ...) | `metrics_risk` (0–1) |
| Agent 2 — `code_agent` | Transformer (CodeBERT) | raw source code | `code_vuln` (0–1) |
| Agent 3 — `gate_agent` | Decision Tree | both scores + context | `PASS` / `BLOCK` |

The orchestrator runs all three agents over a file or folder and produces a
per-file table plus a repository-level verdict.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# train Agent 1 and Agent 3 (Agent 2 falls back to a heuristic until the
# fine-tuned model is available on the Hugging Face Hub)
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

Agent 2 is fine-tuned in the cloud:

1. Open `notebooks/02_agent2_transformer_colab.ipynb` in
   [Google Colab](https://colab.research.google.com).
2. Runtime → Change runtime type → **T4 GPU**.
3. Create a free [Hugging Face](https://huggingface.co/join) account.
4. Run all cells. The model is pushed to `dbl-ab/codebert-vuln`.
5. Put `reports/agent2_metrics.json` back into the repository.

`src/agents/code_agent.py` loads `dbl-ab/codebert-vuln` automatically. If the
model or `transformers` is unavailable it uses a transparent static heuristic,
so the demo never breaks.

## Project structure

```
data/samples/        tiny offline datasets (committed)
data/raw/            full datasets (gitignored)
src/agents/          the three agents
src/data/            dataset loaders
src/orchestrator.py  runs all agents over a repo
demo/app.py          Streamlit UI
notebooks/           Agent 1 notebook + Agent 2 Colab notebook
reports/             metrics JSON written by each agent
tests/               smoke tests
```

## Team workflow (3 people)

Never push directly to `main`. One branch per person, then a Pull Request.

| Person | GitHub | Branch | Scope |
|---|---|---|---|
| Anis | `anismoualdi` | `feature/agent3-gate-orchestrator` | Agent 3, orchestrator, demo, merges |
| Teammate A | `ouaisBZ5` | `feature/agent1-random-forest` | Agent 1, defect data |
| Teammate B | `dbl-ab` | `feature/agent2-transformer` | Agent 2, Colab, HF model |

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

Then open a Pull Request on GitHub and assign Anis as reviewer.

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
- Vulnerability detection is a decision aid, not a replacement for a full
  security review.
