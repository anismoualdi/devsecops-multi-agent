"""Lightweight static metrics computed directly from source code.

These are the tabular features consumed by Agent 1 (Random Forest).
They are intentionally dependency-free so they work on any machine.
"""

import re

from ..config import METRICS_FEATURES

_CYCLO_WORDS = re.compile(r"\b(if|elif|for|while|and|or|case|except|catch)\b")
_CYCLO_SYMBOLS = re.compile(r"&&|\|\||\?")

_FUNC_PATTERNS = [
    re.compile(r"^\s*def\s+\w+\s*\("),
    re.compile(r"\bfunction\s+\w+\s*\("),
    re.compile(r"\bfn\s+\w+\s*\("),
    re.compile(r"\b\w[\w\s\*<>]*\b\w+\s*\([^;{}]*\)\s*\{"),
]

_IMPORT_PATTERN = re.compile(
    r"^\s*(import\s|from\s+\S+\s+import|#include|using\s|require\s*\(|use\s)"
)

_COMMENT_PATTERN = re.compile(r"^\s*(#|//|/\*|\*)")


def _is_comment(line):
    return bool(_COMMENT_PATTERN.match(line))


def compute_code_metrics(code):
    """Return a dict of static metrics for a chunk of source code."""
    lines = code.splitlines()
    non_empty = [ln for ln in lines if ln.strip()]
    total_non_empty = len(non_empty)

    loc = 0
    comment_lines = 0
    import_lines = 0
    num_functions = 0
    line_lengths = []
    max_nesting = 0
    brace_depth = 0

    for line in non_empty:
        stripped = line.strip()
        if _is_comment(stripped):
            comment_lines += 1
            continue
        loc += 1
        line_lengths.append(len(line))
        if _IMPORT_PATTERN.match(line):
            import_lines += 1
        if any(p.search(line) for p in _FUNC_PATTERNS):
            num_functions += 1

        indent = (len(line) - len(line.lstrip())) // 4
        max_nesting = max(max_nesting, indent)
        for ch in line:
            if ch == "{":
                brace_depth += 1
                max_nesting = max(max_nesting, brace_depth)
            elif ch == "}":
                brace_depth = max(0, brace_depth - 1)

    cyclomatic = 1 + len(_CYCLO_WORDS.findall(code)) + len(_CYCLO_SYMBOLS.findall(code))
    comment_ratio = (comment_lines / total_non_empty) if total_non_empty else 0.0
    avg_line_length = (sum(line_lengths) / len(line_lengths)) if line_lengths else 0.0

    return {
        "loc": loc,
        "cyclomatic": cyclomatic,
        "num_functions": num_functions,
        "comment_ratio": round(comment_ratio, 4),
        "max_nesting": max_nesting,
        "avg_line_length": round(avg_line_length, 2),
        "num_imports": import_lines,
    }


def metrics_to_vector(metrics):
    """Order a metrics dict according to the canonical feature schema."""
    return [float(metrics.get(name, 0.0)) for name in METRICS_FEATURES]
