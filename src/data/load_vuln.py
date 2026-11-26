"""Load vulnerable/safe code snippets (DiverseVul / CodeXGLUE style).

Each line of the JSONL file is ``{"code": "...", "label": 0|1}``.
The full DiverseVul/CodeXGLUE dataset is used inside the Colab notebook;
this loader handles the offline sample and any exported JSONL.
"""

import json
from pathlib import Path

from ..config import VULN_SAMPLE


def load_vuln_samples(path=None):
    path = Path(path) if path else VULN_SAMPLE
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main():
    rows = load_vuln_samples()
    positives = sum(int(r.get("label", 0)) for r in rows)
    print(f"samples={len(rows)} vulnerable={positives} safe={len(rows) - positives}")


if __name__ == "__main__":
    main()
