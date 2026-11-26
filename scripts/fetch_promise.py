"""Download a real NASA/PROMISE defect dataset (JM1) into data/raw/.

Run with:  python scripts/fetch_promise.py

If the download fails (no network / OpenML unavailable), the pipeline simply
keeps using the bundled offline sample in data/samples/.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sklearn.datasets import fetch_openml  # noqa: E402

from src.config import RAW_DIR  # noqa: E402


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print("Downloading NASA/PROMISE JM1 from OpenML (this can take a minute)...")
    dataset = fetch_openml(name="jm1", version=1, as_frame=True, parser="liac-arff")
    frame = dataset.frame.copy()
    target = dataset.target_names[0] if dataset.target_names else "defects"
    output = RAW_DIR / "jm1.csv"
    frame.to_csv(output, index=False)
    print(f"Saved {output} ({len(frame)} rows). Target column: '{target}'")


if __name__ == "__main__":
    main()
