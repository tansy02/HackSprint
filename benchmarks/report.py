"""Turn results/raw.jsonl into summary.csv, summary.md and two slide-ready charts.

    python -m benchmarks.report results/
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path
from statistics import mean, median
from typing import Any

from benchmarks.run import MOCK_LABEL, read_rows
from benchmarks.strategies import CONFIGS

ALL = "all bugs"
EASY_BUG = "easy_pagination"
Z95 = 1.959963984540054


# ======================================================================================
# Statistics
# ======================================================================================
def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """95% Wilson score interval for k successes in n trials."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def fisher(k1: int, n1: int, k2: int, n2: int) -> float | None:
    """Two-sided Fisher exact p-value for k1/n1 vs k2/n2; None if either side is empty."""
    if not n1 or not n2:
        return None
    from scipy.stats import fisher_exact

    return float(fisher_exact([[k1, n1 - k1], [k2, n2 - k2]], alternative="two-sided")[1])


# ======================================================================================
# Aggregation
# ======================================================================================
def load(results: Path) -> list[dict[str, Any]]:
    """Latest row per (config, bug, run); refuses to mix mock with real, or different models/backends."""
    rows = read_rows(results / "raw.jsonl")
    if not rows:
        raise SystemExit(f"no results in {results / 'raw.jsonl'}")
    if len({(r["mock"], r["model"], r["backend"]) for r in rows}) > 1:
        raise SystemExit("raw.jsonl mixes mock/real rows, models or backends; report them separately")
    return list({(r["config"], r["bug"], r["run"]): r for r in rows}.values())


def _mean(values: list[float]) -> float | None:
    return mean(values) if values else None


def summarise(rows: list[dict[str, Any]], config: str, bug: str) -> dict[str, Any]:
    """Runs that died on infrastructure (`error`) have no verdict: excluded from rates, but counted."""
    group = [r for r in rows if r["config"] == config and bug in (ALL, r["bug"])]
    ok = [r for r in group if not r["error"]]
    n, k = len(ok), sum(r["chosen_correct"] for r in ok)
    fa = sum(r["false_accept"] for r in ok)
    covered = [r for r in ok if r["coverage"]]
    lo, hi = wilson(k, n)
    fa_lo, fa_hi = wilson(fa, n)
    cost = sum(r["est_cost_usd"] for r in ok)
    tokens = [r["llm_input_tokens"] + r["llm_output_tokens"] for r in ok]
    ttc = [r["time_to_correct_s"] for r in ok if r["time_to_correct_s"] is not None]
    return {
        "label": MOCK_LABEL if group and group[0]["mock"] else "real",
        "config": config, "bug": bug, "n": n, "errors": len(group) - n,
        "correct": k, "correct_rate": k / n if n else None, "correct_lo": lo, "correct_hi": hi,
        "false_accepts": fa, "false_accept_rate": fa / n if n else None, "false_accept_lo": fa_lo, "false_accept_hi": fa_hi,
        "coverage": len(covered) / n if n else None,
        "selection_accuracy": _mean([float(r["selection_correct"]) for r in covered]),
        "median_time_to_correct_s": median(ttc) if ttc else None,
        "mean_tokens": _mean(tokens), "mean_sandbox_s": _mean([r["sandbox_seconds"] for r in ok]),
        "cost_per_correct_usd": cost / k if k and cost else None,
        "tokens_per_correct": sum(tokens) / k if k else None,
        "sandbox_s_per_correct": sum(r["sandbox_seconds"] for r in ok) / k if k else None,
    }


def summary_table(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    configs = [c for c in CONFIGS if any(r["config"] == c for r in rows)]
    bugs = sorted({r["bug"] for r in rows})
    return [summarise(rows, c, b) for b in bugs + [ALL] for c in configs]


def comparisons(table: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cell = {(s["config"], s["bug"]): s for s in table}
    out = []
    for bug in dict.fromkeys(s["bug"] for s in table):
        for other in ("A", "B"):
            c, o = cell.get(("C", bug)), cell.get((other, bug))
            if c and o and (p := fisher(c["correct"], c["n"], o["correct"], o["n"])) is not None:
                out.append({"bug": bug, "versus": other, "c": f"{c['correct']}/{c['n']}", "other": f"{o['correct']}/{o['n']}",
                            "diff": c["correct_rate"] - o["correct_rate"], "p": p})
    return out


# ======================================================================================
# Text
# ======================================================================================
def pct(x: float | None) -> str:
    return "–" if x is None else f"{100 * x:.0f}%"


def num(x: float | None, digits: int = 0) -> str:
    return "–" if x is None else f"{x:,.{digits}f}"


def headline(table: list[dict[str, Any]], tests: list[dict[str, Any]]) -> str:
    """Exactly three sentences, worded from the data: ties, losses and wide intervals are said out loud."""
    pooled = {s["config"]: s for s in table if s["bug"] == ALL and s["n"]}
    if not pooled:
        return "No run finished without an infrastructure error. There is nothing to compare yet. See the errors in raw.jsonl."

    def rate(c: str) -> str:
        s = pooled[c]
        return f"{c} {s['correct']}/{s['n']} ({pct(s['correct_rate'])}, 95% CI {pct(s['correct_lo'])}–{pct(s['correct_hi'])})"

    first = "Across all bugs, genuinely correct fixes per strategy were: " + "; ".join(rate(c) for c in pooled) + "."

    parts = []
    for t in (t for t in tests if t["bug"] == ALL):
        direction = "ahead of" if t["diff"] > 0 else "behind" if t["diff"] < 0 else "tied with"
        verdict = "statistically significant" if t["p"] < 0.05 else "not statistically significant"
        parts.append(f"{direction} {t['versus']} by {abs(100 * t['diff']):.0f} points ({verdict}, Fisher p={t['p']:.2g})"
                     if t["diff"] else f"tied with {t['versus']} (p={t['p']:.2g})")
    second = ("The full system (C) is " + " and ".join(parts) + "." if parts
              else "There is no C-versus-A or C-versus-B comparison in these results, so they say nothing about the main claim.")

    easy = [s for s in table if s["bug"] == EASY_BUG and s["n"]]
    if len(easy) > 1 and len({s["correct_rate"] for s in easy}) == 1:
        control = f"On the easy control bug every strategy tied at {pct(easy[0]['correct_rate'])}"
    elif len(easy) > 1:
        control = "The easy control bug did not come out as a tie (" + ", ".join(f"{s['config']} {pct(s['correct_rate'])}" for s in easy) + ")"
    else:
        control = "The easy control bug was not compared"
    cells = [s for s in table if s["bug"] != ALL and s["n"]]
    widest = max(cells, key=lambda s: s["correct_hi"] - s["correct_lo"])
    third = (f"{control}, and with as few as n={min(s['n'] for s in cells)} runs per cell the intervals are wide "
             f"(up to {100 * (widest['correct_hi'] - widest['correct_lo']):.0f} points), so treat single-bug differences as indicative only.")
    return " ".join((first, second, third))


def markdown(rows: list[dict[str, Any]], table: list[dict[str, Any]], tests: list[dict[str, Any]]) -> str:
    mock = rows[0]["mock"]
    out = ["# Benchmark results", ""]
    if mock:
        out += [f"> **{MOCK_LABEL}.** Candidates were sampled from canned files with hand-picked weights. "
                "These numbers only show that the harness runs.", ""]
    out += [(f"**{MOCK_LABEL}:** " if mock else "") + headline(table, tests), ""]
    out += [f"Model: `{rows[0]['model']}` · backend: `{rows[0]['backend']}` · budget: 4 candidate patches per run"
            + (f" · **{MOCK_LABEL}**" if mock else ""), ""]
    priced = any(s["cost_per_correct_usd"] for s in table)
    cost_head = "Cost / correct fix" if priced else "Tokens, sandbox-s / correct fix"
    out += [f"| Bug | Strategy | n | Correct fix (95% CI) | False accept | Coverage | Selection acc. | Median s to correct | Mean tokens | Mean sandbox-s | {cost_head} | Errors |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in table:
        cost = (f"${s['cost_per_correct_usd']:.3f}" if s["cost_per_correct_usd"] else "–") if priced else (
            f"{num(s['tokens_per_correct'])}, {num(s['sandbox_s_per_correct'])}")
        out.append(f"| {s['bug']} | {CONFIGS[s['config']]} | {s['n']} | {pct(s['correct_rate'])} ({pct(s['correct_lo'])}–{pct(s['correct_hi'])}) "
                   f"| {pct(s['false_accept_rate'])} | {pct(s['coverage'])} | {pct(s['selection_accuracy'])} "
                   f"| {num(s['median_time_to_correct_s'], 1)} | {num(s['mean_tokens'])} | {num(s['mean_sandbox_s'])} | {cost} | {s['errors']} |")
    if tests:
        out += ["", "## Significance (correct-fix counts, two-sided Fisher exact test)", "",
                "| Bug | Comparison | C | Other | Difference | p |", "|---|---|---|---|---|---|"]
        out += [f"| {t['bug']} | C vs {t['versus']} | {t['c']} | {t['other']} | {100 * t['diff']:+.0f} points | {t['p']:.3g} |" for t in tests]
        out += ["", "p-values are not corrected for multiple comparisons. The pooled test ignores differences between bugs."]
    out += ["", "## How to read this", "",
            "- **Correct fix**: the chosen patch passes the hidden tests. **False accept**: a patch was chosen but fails them.",
            "- **Coverage**: at least one candidate that passed the visible tests was correct. **Selection acc.**: how often "
            "the correct one was chosen, given coverage.",
            "- **Median s to correct** covers only runs that found a correct fix. **Sandbox-s** stops when the choice is made (judging excluded).",
            "- **Errors** are infrastructure failures, excluded from every rate. A model that returns nothing usable counts as a failed run."]
    builtin = sum(r.get("adversarial_source") == "built-in" for r in rows)
    if builtin and not mock:
        out.append(f"- **Caution:** in {builtin} runs the LLM adversarial suite failed and the hand-written built-in suite was used, "
                   "which favours B and C on `race_inventory`.")
    return "\n".join(out) + "\n"


# ======================================================================================
# Charts
# ======================================================================================
SURFACE, INK, MUTED, GRID = "#0f172a", "#e2e8f0", "#94a3b8", "#24304a"
SERIES = {"A": "#338ced", "B": "#e76624", "C": "#00a888", "D": "#d28e05"}  # fixed per strategy, CVD-checked


def chart(table: list[dict[str, Any]], path: Path, value: str, lo: str, hi: str, title: str, ylabel: str, mock: bool) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    bugs = list(dict.fromkeys(s["bug"] for s in table))
    configs = [c for c in CONFIGS if any(s["config"] == c for s in table)]
    cell = {(s["config"], s["bug"]): s for s in table}
    with plt.rc_context({"font.family": "sans-serif", "font.size": 17, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": MUTED}):
        fig, ax = plt.subplots(figsize=(16, 9), dpi=100, facecolor=SURFACE)
        ax.set_facecolor(SURFACE)
        width, gap = 0.15, 0.02
        for i, c in enumerate(configs):
            xs = [b + (i - (len(configs) - 1) / 2) * (width + gap) for b in range(len(bugs))]
            cells = [cell[c, b] for b in bugs]
            heights = [s[value] or 0 for s in cells]
            ax.bar(xs, heights, width, color=SERIES[c], label=CONFIGS[c], zorder=2)
            for x, h, s in zip(xs, heights, cells):
                if not s["n"]:
                    ax.text(x, 0.015, "no data", rotation=90, ha="center", va="bottom", fontsize=12, color=MUTED)
                    continue
                ax.errorbar(x, h, yerr=[[max(0, h - s[lo])], [max(0, s[hi] - h)]], color=INK, lw=1.6, capsize=5, zorder=3)
                ax.text(x, s[hi] + 0.015, pct(s[value]), ha="center", va="bottom", fontsize=14)
        ax.set_ylim(0, 1.12)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.grid(axis="y", color=GRID, lw=1, zorder=0)
        ax.set_axisbelow(True)
        ns = {b: sorted({cell[c, b]["n"] for c in configs}) for b in bugs}
        ax.set_xticks(range(len(bugs)), [f"{b}\nn={'–'.join(map(str, ns[b][:1] + ns[b][-1:] if len(ns[b]) > 1 else ns[b]))} per strategy" for b in bugs])
        ax.tick_params(length=0, pad=8)
        ax.set_xlabel("Bug", labelpad=10)
        ax.set_ylabel(ylabel)
        for spine in ax.spines.values():
            spine.set_visible(False)
        fig.text(0.085, 0.945, title, fontsize=26, fontweight="bold")
        fig.text(0.085, 0.905, "Whiskers: 95% Wilson interval. Every strategy gets the same budget of 4 candidate patches.", fontsize=15, color=MUTED)
        fig.legend(loc="upper left", bbox_to_anchor=(0.077, 0.895), ncols=len(configs), frameon=False, fontsize=16, handlelength=1, handleheight=1)
        if mock:
            fig.text(0.97, 0.945, MOCK_LABEL, fontsize=24, fontweight="bold", color="#191919", ha="right",
                     bbox={"facecolor": "#fab219", "edgecolor": "none", "boxstyle": "round,pad=0.35"})
        fig.subplots_adjust(left=0.085, right=0.97, top=0.82, bottom=0.14)
        fig.savefig(path, dpi=100, facecolor=SURFACE)
        plt.close(fig)


def write_report(results: Path) -> str:
    rows = load(results)
    mock = rows[0]["mock"]
    table = summary_table(rows)
    tests = comparisons(table)
    with (results / "summary.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    text = markdown(rows, table, tests)
    (results / "summary.md").write_text(text, encoding="utf-8")
    chart(table, results / "correct_fix_rate.png", "correct_rate", "correct_lo", "correct_hi",
          "Genuinely correct fixes, by strategy", "Runs with a correct fix", mock)
    chart(table, results / "false_accept_rate.png", "false_accept_rate", "false_accept_lo", "false_accept_hi",
          "Wrong fixes accepted as correct, by strategy", "Runs with a false accept", mock)
    return text


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = sys.argv[1:] if argv is None else argv
    results = Path(args[0] if args else "results")
    print(write_report(results))
    print(f"Wrote summary.csv, summary.md, correct_fix_rate.png, false_accept_rate.png to {results}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
