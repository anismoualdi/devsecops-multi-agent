"""Load the Software Defect Prediction data.

Priority:
1. A real CSV dropped in ``data/raw/`` (e.g. NASA/PROMISE) if it has a usable
   target column and can be mapped onto the canonical feature schema.
2. The bundled offline sample ``data/samples/defect_sample.csv``.
"""

import pandas as pd

from ..config import DEFECT_SAMPLE, METRICS_FEATURES, RAW_DIR

TARGET_ALIASES = [
    "defect",
    "defects",
    "defective",
    "bug",
    "bug_count",
    "defect_count",
    "label",
    "target",
    "is_defect",
]

FEATURE_ALIASES = {
    "loc": ["loc", "locode", "total_loc", "ncloc", "lines_of_code"],
    "cyclomatic": ["v(g)", "vg", "cyclomatic", "cyclomatic_complexity", "ev(g)"],
    "num_functions": ["num_functions", "n_functions", "count_functions"],
    "comment_ratio": ["comment_ratio", "ratio_comment", "locomment_ratio"],
    "max_nesting": ["max_nesting", "nesting", "max_depth"],
    "avg_line_length": ["avg_line_length", "average_line_length"],
    "num_imports": ["num_imports", "imports"],
}


def _find_column(df, aliases):
    lowered = {str(c).strip().lower(): c for c in df.columns}
    for alias in aliases:
        if alias in lowered:
            return lowered[alias]
    return None


def _parse_target(series):
    if series.dtype.kind in "ifu":
        return (series > 0).astype(int)
    mapping = {
        "yes": 1, "y": 1, "true": 1, "1": 1, "defect": 1, "defective": 1, "bug": 1,
        "no": 0, "n": 0, "false": 0, "0": 0, "clean": 0, "ok": 0,
    }
    cleaned = series.astype(str).str.strip().str.lower().map(mapping)
    if cleaned.notna().all():
        return cleaned.astype(int)
    return (pd.to_numeric(series, errors="coerce").fillna(0) > 0).astype(int)


def _canonicalize(df):
    out = pd.DataFrame(index=df.index)
    for feature in METRICS_FEATURES:
        column = _find_column(df, FEATURE_ALIASES.get(feature, [feature]))
        if column is not None:
            out[feature] = pd.to_numeric(df[column], errors="coerce")
        else:
            out[feature] = 0.0

    # Derived features for real PROMISE datasets (e.g. JM1).
    if out["comment_ratio"].eq(0).all():
        comment_col = _find_column(df, ["locomment", "lo_comment", "comment_lines"])
        if comment_col is not None:
            comments = pd.to_numeric(df[comment_col], errors="coerce").fillna(0)
            out["comment_ratio"] = comments / out["loc"].replace(0, 1)

    if out["max_nesting"].eq(0).all():
        branch_col = _find_column(df, ["branchcount", "branch_count", "branches"])
        if branch_col is not None:
            out["max_nesting"] = pd.to_numeric(df[branch_col], errors="coerce").fillna(0)

    return out.fillna(0.0)


def load_defect_dataframe():
    """Return (X, y) ready for scikit-learn."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for path in sorted(RAW_DIR.glob("*.csv")):
        try:
            df = pd.read_csv(path)
            target = _find_column(df, TARGET_ALIASES)
            if target is None:
                continue
            X = _canonicalize(df)
            y = _parse_target(df[target])
            if len(df) >= 50 and y.nunique() == 2:
                print(f"[data] using real defect dataset: {path.name} ({len(df)} rows)")
                return X, y
        except Exception as exc:  # pragma: no cover - defensive
            print(f"[data] could not use {path.name}: {exc}")

    print(f"[data] using bundled sample: {DEFECT_SAMPLE.name}")
    df = pd.read_csv(DEFECT_SAMPLE)
    return df[METRICS_FEATURES].astype(float), df["defect"].astype(int)


def main():
    X, y = load_defect_dataframe()
    print(f"rows={len(X)} features={list(X.columns)}")
    print(f"defect rate={y.mean():.3f}")


if __name__ == "__main__":
    main()
