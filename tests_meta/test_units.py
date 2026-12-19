"""Pure functions: statistics, ranking, patch guard, pytest parsing, resume logic, report wording."""

import json
import re

import pytest

import orchestrator as orch
from benchmarks import report, run


# ---------------------------------------------------------------- statistics
@pytest.mark.parametrize("k, n, lo, hi", [(8, 10, 0.4902, 0.9433), (0, 10, 0.0, 0.2775), (10, 10, 0.7225, 1.0), (15, 30, 0.3315, 0.6685)])
def test_wilson_reference_values(k, n, lo, hi):
    assert report.wilson(k, n) == pytest.approx((lo, hi), abs=5e-4)


def test_wilson_without_data_is_uninformative():
    assert report.wilson(0, 0) == (0.0, 1.0)


def test_fisher_reference_values():
    assert report.fisher(1, 10, 9, 10) == pytest.approx(0.001093, abs=1e-5)
    assert report.fisher(5, 10, 5, 10) == pytest.approx(1.0)
    assert report.fisher(9, 10, 1, 10) == pytest.approx(report.fisher(1, 10, 9, 10))
    assert report.fisher(0, 0, 5, 10) is None


# ---------------------------------------------------------------- rank
def state(i, status="PASS", adv=None, runtime=1.0, diff=10):
    return orch.WorkerState(index=i, hypothesis={}, status=status, adv_passed=adv, adv_total=None if adv is None else 3,
                            pytest_runtime_s=runtime, diff_size=diff)


def test_rank_orders_by_adversarial_then_runtime_then_diff():
    states = [state(0, adv=2, runtime=0.1), state(1, adv=3, runtime=0.9), state(2, adv=3, runtime=0.5, diff=20),
              state(3, adv=3, runtime=0.5, diff=5)]
    assert orch.rank(states) == [3, 2, 1, 0]


def test_rank_drops_everything_that_did_not_pass():
    assert orch.rank([state(0, "FAIL"), state(1, "REJECTED"), state(2, "ERROR")]) == []


def test_rank_without_adversarial_uses_runtime():
    assert orch.rank([state(0, runtime=0.4), state(1, runtime=0.2)]) == [1, 0]


# ---------------------------------------------------------------- check_patch_paths
def hyp(*paths):
    return orch.Hypothesis(id="h", category="c", title="t", rationale="r",
                           patches=[orch.FilePatch(path=p, content="") for p in paths])


@pytest.mark.parametrize("path", ["tests/test_x.py", "tests\\test_x.py", "conftest.py", "pkg/conftest.py", "pytest.ini",
                                  "pyproject.toml", "../evil.py", "/etc/passwd", "pkg/../../x.py"])
def test_protected_and_unsafe_paths_are_rejected(path):
    assert orch.check_patch_paths(hyp("pkg/ok.py", path), orch.Config())


def test_normal_paths_are_accepted_and_empty_patch_is_not():
    assert orch.check_patch_paths(hyp("pkg/store.py", "pkg/tests_helper.py"), orch.Config()) is None
    assert orch.check_patch_paths(hyp(), orch.Config()) == "empty patch"


# ---------------------------------------------------------------- parse_pytest
@pytest.mark.parametrize("text, expected", [
    ("......\n6 passed in 0.12s", (6, 0, 0.12)),
    ("FAILED tests/x.py::test_a\n1 failed, 5 passed in 1.50s", (5, 1, 1.5)),
    ("2 errors in 0.30s", (0, 2, 0.3)),
    ("", (0, 0, None)),
    ("[orchestrator] killed after 30s timeout", (0, 0, None)),
])
def test_parse_pytest(text, expected):
    assert orch.parse_pytest(text) == expected


# ---------------------------------------------------------------- resume
JOBS = [("A", "x", 0), ("C", "x", 0), ("C", "x", 1)]


def test_resume_skips_present_triples():
    rows = [{"config": "C", "bug": "x", "run": 0, "error": None}, {"config": "A", "bug": "x", "run": 0, "error": "boom"}]
    assert run.pending(JOBS, rows) == [("C", "x", 1)]
    assert run.pending(JOBS, rows, retry_errors=True) == [("A", "x", 0), ("C", "x", 1)]


def test_half_written_line_is_ignored_and_not_glued_to_the_next(tmp_path):
    raw = tmp_path / "raw.jsonl"
    raw.write_text(json.dumps({"run": 0}) + '\n{"run": 1, "conf', encoding="utf-8")
    run.append_row(raw, {"run": 2})
    assert [r["run"] for r in run.read_rows(raw)] == [0, 2]


def test_runner_refuses_to_resume_into_a_different_setup(tmp_path, capsys):
    real = {"config": "C", "bug": "easy_pagination", "run": 0, "mock": False, "model": "m", "backend": "daytona", "error": None}
    run.append_row(tmp_path / "raw.jsonl", real)
    assert run.main(["--mock-llm", "--backend", "local", "--runs", "1", "--resume", "--out", str(tmp_path)]) == 2
    assert "different setup" in capsys.readouterr().err


def test_big_batches_need_yes(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(orch, "capture_baseline_failure", lambda *a, **k: "1 failed")
    assert run.main(["--mock-llm", "--backend", "local", "--runs", "10", "--out", str(tmp_path)]) == 3
    assert not (tmp_path / "raw.jsonl").exists()


def test_cost_gate_applies_below_the_run_gate(tmp_path, monkeypatch):
    monkeypatch.setattr(orch, "capture_baseline_failure", lambda *a, **k: "1 failed")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setenv("PRICE_OUTPUT_PER_MTOK", "1000")
    assert run.main(["--backend", "local", "--runs", "1", "--out", str(tmp_path)]) == 3


# ---------------------------------------------------------------- report
def row(config, bug, i, correct, mock=False, error=None):
    return {"config": config, "bug": bug, "run": i, "mock": mock, "model": "m", "backend": "daytona", "error": error,
            "chosen_correct": correct, "false_accept": not correct, "coverage": True, "selection_correct": correct,
            "time_to_correct_s": 5.0 if correct else None, "llm_input_tokens": 10, "llm_output_tokens": 5,
            "sandbox_seconds": 30.0, "est_cost_usd": 0.0, "adversarial_source": "llm"}


def rows_for(a, b, c, **kw):
    return [row(cfg, "easy_pagination", i, i < k, **kw) for cfg, k in (("A", a), ("B", b), ("C", c)) for i in range(10)]


def make_text(rows):
    table = report.summary_table(rows)
    return report.headline(table, report.comparisons(table))


def test_headline_is_three_sentences_and_reports_a_tie():
    text = make_text(rows_for(10, 10, 10))
    assert len(re.findall(r"\.(?=\s|$)", text)) == 3
    assert "tied with A" in text and "tied at 100%" in text


def test_headline_reports_losses_and_non_significance():
    text = make_text(rows_for(9, 2, 7))
    assert "behind A" in text and "not statistically significant" in text
    assert "ahead of B" in text


def test_infrastructure_errors_are_excluded_but_counted():
    cell = report.summarise([row("C", "x", 0, True), row("C", "x", 1, False, error="boom")], "C", "x")
    assert (cell["n"], cell["correct_rate"], cell["errors"]) == (1, 1.0, 1)


def test_mock_label_is_everywhere_and_mixing_is_refused(tmp_path):
    for r in rows_for(5, 5, 5, mock=True):
        run.append_row(tmp_path / "raw.jsonl", r)
    text = report.write_report(tmp_path)
    assert text.count(run.MOCK_LABEL) >= 3
    csv_lines = (tmp_path / "summary.csv").read_text(encoding="utf-8").splitlines()
    assert all(run.MOCK_LABEL in line for line in csv_lines[1:])
    assert (tmp_path / "correct_fix_rate.png").stat().st_size > 0 and (tmp_path / "false_accept_rate.png").exists()
    run.append_row(tmp_path / "raw.jsonl", row("C", "x", 0, True))
    with pytest.raises(SystemExit, match="mixes"):
        report.write_report(tmp_path)
