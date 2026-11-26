"""Streamlit demo for the DevSecOps multi-agent vulnerability auditor.

Run from the repository root:
    streamlit run demo/app.py
"""

import sys
import tempfile
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents.code_agent import CodeAgent  # noqa: E402
from src.agents.gate_agent import GateAgent  # noqa: E402
from src.agents.metrics_agent import MetricsAgent  # noqa: E402
from src.config import SAMPLE_REPO  # noqa: E402
from src.orchestrator import audit  # noqa: E402


@st.cache_resource
def get_agents():
    return MetricsAgent(), CodeAgent(), GateAgent()


def run_audit(target):
    return audit(target, save=False, verbose=False, agents=get_agents())


st.set_page_config(page_title="DevSecOps Multi-Agent Auditor", page_icon="🛡️", layout="wide")

st.title("🛡️ DevSecOps Multi-Agent Vulnerability Auditor")
st.caption(
    "Agent 1: Random Forest (static metrics)  •  "
    "Agent 2: Transformer (code vulnerabilities)  •  "
    "Agent 3: Decision Tree (release gate)"
)

mode = st.radio(
    "Choose an input",
    ["Bundled sample repository", "Upload a source file", "Paste code"],
    horizontal=True,
)

target = None
if mode == "Bundled sample repository":
    target = SAMPLE_REPO
elif mode == "Upload a source file":
    uploaded = st.file_uploader("Upload a source file", type=["py", "c", "cpp", "h", "java", "js", "ts"])
    if uploaded is not None:
        tmpdir = Path(tempfile.mkdtemp())
        target = tmpdir / uploaded.name
        target.write_bytes(uploaded.getvalue())
else:
    pasted = st.text_area("Paste source code", height=260, placeholder="def run(x):\n    return eval(x)")
    if pasted.strip():
        tmpdir = Path(tempfile.mkdtemp())
        target = tmpdir / "pasted.py"
        target.write_text(pasted, encoding="utf-8")

if target is not None and st.button("Run audit", type="primary"):
    with st.spinner("Running the three agents..."):
        summary = run_audit(target)

    if summary["repo_verdict"] == "BLOCK":
        st.error(f"🚫 BLOCK — {summary['n_blocked']} file(s) failed the release gate.")
    else:
        st.success("✅ PASS — no file exceeded the release-gate thresholds.")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Files scanned", summary["n_files"])
    col2.metric("Blocked files", summary["n_blocked"])
    col3.metric("Code agent", summary["agents"]["code_agent"])
    col4.metric("Verdict", summary["repo_verdict"])

    table = [
        {
            "File": row["name"],
            "Metrics risk": round(row["metrics_risk"], 3),
            "Code vuln": round(row["code_vuln"], 3),
            "Block prob.": round(row["block_probability"], 3),
            "Verdict": row["verdict"],
        }
        for row in summary["results"]
    ]
    st.dataframe(table, use_container_width=True, hide_index=True)

    st.subheader("Why?")
    for row in summary["results"]:
        icon = "🚫" if row["verdict"] == "BLOCK" else "✅"
        with st.expander(f"{icon} {row['name']} — {row['verdict']}"):
            st.write("**Reasons:** " + "; ".join(row["reasons"]))
            st.json({"metrics": row["metrics"], "code_method": row["code_method"]})

    with st.expander("Full JSON report"):
        st.json(summary)
else:
    st.info("Pick an input and click **Run audit**.")
