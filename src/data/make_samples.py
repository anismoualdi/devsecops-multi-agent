"""Generate tiny, reproducible sample datasets.

The samples use the exact feature schema computed from source code by
``src.utils.metrics``. They keep the whole pipeline runnable offline while the
real NASA/PROMISE and DiverseVul datasets are optional.

Run with:  python -m src.data.make_samples
"""

import json
import random

import numpy as np
import pandas as pd

from ..config import DEFECT_SAMPLE, METRICS_FEATURES, SAMPLES_DIR, VULN_SAMPLE

VULNERABLE_SNIPPETS = [
    "def run(cmd):\n    import os\n    os.system(cmd)\n",
    "def calc(expr):\n    return eval(expr)\n",
    "def load(data):\n    import pickle\n    return pickle.loads(data)\n",
    "def query(name):\n    sql = 'SELECT * FROM users WHERE name = ' + name\n    return db.execute(sql)\n",
    "void copy(char *src) {\n    char buf[10];\n    strcpy(buf, src);\n}\n",
    "void read() {\n    char buf[64];\n    gets(buf);\n}\n",
    "API_KEY = 'sk_live_1234567890abcdef'\ndef call():\n    return requests.get(url, headers={'key': API_KEY})\n",
    "def render(req):\n    return subprocess.call(req, shell=True)\n",
    "function bad(x) {\n  document.body.innerHTML = x;\n}\n",
    "def verify(cert):\n    return requests.get(url, verify=False)\n",
    "def parse(text):\n    import yaml\n    return yaml.load(text)\n",
    "int main() {\n    char buf[8];\n    scanf(\"%s\", buf);\n    return 0;\n}\n",
    "def login(u, p):\n    password = 'admin123'\n    return check(u, password)\n",
    "def deserialize(raw):\n    import marshal\n    return marshal.loads(raw)\n",
    "public void run(String cmd) throws Exception {\n    Runtime.getRuntime().exec(cmd);\n}\n",
]

SAFE_SNIPPETS = [
    "def add(a, b):\n    return a + b\n",
    "def mean(values):\n    if not values:\n        return 0\n    return sum(values) / len(values)\n",
    "def load_config(path):\n    import json\n    with open(path, encoding='utf-8') as f:\n        return json.load(f)\n",
    "int square(int x) {\n    return x * x;\n}\n",
    "function greet(name) {\n  return `Hello ${name}`;\n}\n",
    "def query(name):\n    return db.execute('SELECT * FROM users WHERE name = ?', (name,))\n",
    "def safe_parse(text):\n    import yaml\n    return yaml.safe_load(text)\n",
    "def sort_items(items):\n    return sorted(items, key=lambda x: x['name'])\n",
    "class Point:\n    def __init__(self, x, y):\n        self.x = x\n        self.y = y\n",
    "def is_even(n):\n    return n % 2 == 0\n",
]


def make_defect_sample(n=800, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        loc = int(rng.integers(5, 900))
        num_functions = max(1, int(loc / 40 + rng.normal(0, 2)))
        cyclomatic = max(1, int(1 + loc / 60 + rng.poisson(3)))
        comment_ratio = float(np.clip(rng.beta(2, 6), 0.0, 1.0))
        max_nesting = int(rng.integers(1, 8))
        avg_line_length = float(np.clip(rng.normal(58, 18), 10, 160))
        num_imports = int(rng.poisson(5))

        risk = (
            0.35 * min(loc / 600.0, 1.0)
            + 0.30 * min(cyclomatic / 60.0, 1.0)
            + 0.15 * min(max_nesting / 8.0, 1.0)
            + 0.15 * (1.0 - comment_ratio)
            + 0.05 * min(num_imports / 20.0, 1.0)
            + rng.normal(0, 0.08)
        )
        defect = int(risk > 0.60)
        rows.append(
            {
                "loc": loc,
                "cyclomatic": cyclomatic,
                "num_functions": num_functions,
                "comment_ratio": round(comment_ratio, 4),
                "max_nesting": max_nesting,
                "avg_line_length": round(avg_line_length, 2),
                "num_imports": num_imports,
                "defect": defect,
            }
        )
    df = pd.DataFrame(rows)[METRICS_FEATURES + ["defect"]]
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(DEFECT_SAMPLE, index=False)
    return df


def make_vuln_sample(seed=42):
    rng = random.Random(seed)
    rows = []
    for code in VULNERABLE_SNIPPETS:
        rows.append({"code": code, "label": 1, "language": "mixed"})
    for code in SAFE_SNIPPETS:
        rows.append({"code": code, "label": 0, "language": "mixed"})
    rng.shuffle(rows)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    with open(VULN_SAMPLE, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    return rows


def main():
    defect = make_defect_sample()
    vuln = make_vuln_sample()
    print(f"[samples] defect_sample.csv: {len(defect)} rows, "
          f"{int(defect['defect'].sum())} defects")
    print(f"[samples] vuln_sample.jsonl: {len(vuln)} rows, "
          f"{sum(r['label'] for r in vuln)} vulnerable")


if __name__ == "__main__":
    main()
