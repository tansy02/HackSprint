"""Benchmark results page. Read-only: shows what `python -m benchmarks.report results/` wrote."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent

st.set_page_config(page_title="Benchmark", page_icon="📊", layout="wide")
st.title("Benchmark")
st.caption("Does diversity plus an adversarial gate produce more genuinely correct fixes? "
           "Judged by hidden tests that no strategy ever sees.")

# the results folder itself, plus any named batch inside it
folders = sorted({p.parent.relative_to(ROOT).as_posix() for p in (ROOT / "results").rglob("summary.csv")})
if not folders:
    st.info("No results yet. Run the benchmark, then the report:")
    st.code("python -m benchmarks.run --mock-llm --backend local --runs 3 --yes\npython -m benchmarks.report results/", language="bash")
    st.stop()
results = ROOT / (st.selectbox("Results", folders) if len(folders) > 1 else folders[0])

table = pd.read_csv(results / "summary.csv")
if table["label"].str.startswith("MOCK").any():
    st.warning("**MOCK — not evidence.** Candidates came from canned files, not a model. These numbers only show that the harness runs.", icon="⚠️")

left, right = st.columns(2)
for column, name in ((left, "correct_fix_rate.png"), (right, "false_accept_rate.png")):
    if (results / name).exists():
        column.image(str(results / name), width="stretch")

rates = ["correct_rate", "correct_lo", "correct_hi", "false_accept_rate", "coverage", "selection_accuracy"]
table[rates] = table[rates] * 100
percent = {c: st.column_config.NumberColumn(format="%.0f%%") for c in rates}
shown = ["label", "bug", "config", "n", "correct", *rates, "median_time_to_correct_s", "mean_tokens", "mean_sandbox_s",
         "cost_per_correct_usd", "errors"]
st.dataframe(table[shown], hide_index=True, width="stretch", column_config=percent | {
    "median_time_to_correct_s": st.column_config.NumberColumn(format="%.1f"),
    "mean_tokens": st.column_config.NumberColumn(format="%.0f"),
    "mean_sandbox_s": st.column_config.NumberColumn(format="%.0f"),
    "cost_per_correct_usd": st.column_config.NumberColumn(format="$%.3f"),
})
if (results / "summary.md").exists():
    with st.expander("Full report (summary.md)"):
        # escape $ so Streamlit does not render costs as LaTeX
        st.markdown((results / "summary.md").read_text(encoding="utf-8").replace("$", "\\$"))
