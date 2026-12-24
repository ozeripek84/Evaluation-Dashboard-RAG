import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from rag_evalkit import cli, dashboard, gate, runs


def make(name="first", right=20, of=20, **more):
    rows = [{"id": f"q{i}", "answerable": True, "answered": True, "correct": i < right} for i in range(of)]
    return {
        "project": "demo",
        "name": name,
        "date": "2026-12-25",
        "set": "20 questions",
        "settings": {"top_k": 5},
        "rows": rows,
        **more,
    }


def embedded(page: str) -> list[dict]:
    return json.loads(re.search(r'<script id="data"[^>]*>(.*?)</script>', page, re.S)[1])


def test_a_run_survives_the_file_and_the_database(tmp_path):
    run = make(baseline=True, source={"file": "x.json"})
    runs.write(tmp_path / "run.json", run)
    assert runs.read(tmp_path / "run.json") == run
    with runs.connect(tmp_path / "runs.db") as db:
        runs.add(db, run)
        (back,) = runs.stored(db)
    assert {k: back[k] for k in run} == run


def test_the_same_variant_on_the_same_day_replaces_the_earlier_run(tmp_path):
    with runs.connect(tmp_path / "runs.db") as db:
        runs.add(db, make(right=3))
        runs.add(db, make(right=9, of=10))
        (back,) = runs.stored(db)
        assert db.execute("SELECT COUNT(*) FROM rows").fetchone() == (10,)
    assert sum(r["correct"] for r in back["rows"]) == 9


@pytest.mark.parametrize(
    "damage, message",
    [
        (lambda run: run.pop("set"), "needs `set`"),
        (lambda run: run["rows"][0].pop("correct"), "q0 of first has no correct"),
        (lambda run: run["rows"].append(run["rows"][0]), "q0 is twice"),
        (lambda run: run["rows"].clear(), "no rows"),
    ],
)
def test_a_broken_run_file_is_refused(damage, message):
    run = make()
    damage(run)
    with pytest.raises(ValueError, match=message):
        runs.check(run)


def test_gate_limits():
    assert gate.judge(make(right=16), {"accuracy": 0.8}, {"wrong": 4})[1] == []
    assert gate.judge(make(right=15), {"accuracy": 0.8}, {"wrong": 4})[1] == [
        "accuracy is 0.75, at least 0.8 is required",
        "wrong is 5, at most 4 is required",
    ]


def test_gate_fails_on_a_metric_without_data():
    assert gate.judge(make(), {"hit_rate": 0.9}, {})[1] == ["hit_rate is no data, at least 0.9 is required"]


def test_gate_against_a_baseline_ignores_noise_and_stops_a_proven_drop():
    base = make("base")
    assert gate.judge(make(right=15), {}, {}, base)[1] == []
    (reason,) = gate.judge(make(right=14), {}, {}, base)[1]
    assert reason.startswith("worse than base: 0 gained, 6 lost, p = 0.031. Lost: q14, q15")


def test_gate_refuses_a_mistake_in_its_own_settings():
    with pytest.raises(ValueError, match="unknown metric 'acuracy'"):
        gate.judge(make(), {"acuracy": 0.9}, {})
    with pytest.raises(ValueError, match="another question set"):
        gate.judge(make(), {}, {}, make(set="other"))


def test_dashboard_holds_the_scores_and_the_verdict():
    (board,) = dashboard.content(
        [
            make("new", 5, control="", baseline=False, source=None),
            make("base", 18, control="", baseline=True, source=None),
        ]
    )
    assert [r["name"] for r in board["runs"]] == ["base", "new"]
    assert [r["score"]["correct"] for r in board["runs"]] == [18, 5]
    assert board["pairs"]["0>1"]["verdict"] == "worse"
    assert board["pairs"]["1>0"]["verdict"] == "better"


def test_an_answer_cannot_break_out_of_the_page():
    run = make(control="", baseline=True, source=None)
    run["rows"][0]["answer"] = "</script><script>alert(1)</script>"
    page = dashboard.page([run])
    assert "<script>alert" not in page
    assert embedded(page)[0]["runs"][0]["rows"]["q0"]["answer"] == run["rows"][0]["answer"]


def test_command_line(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary.md"))
    runs.write("good.json", make("good", baseline=True))
    runs.write("bad.json", make("bad", 4))

    def call(*words) -> str:
        monkeypatch.setattr("sys.argv", ["evalkit", *words])
        cli.main()
        return capsys.readouterr().out

    assert json.loads(call("score", "bad.json"))["accuracy"] == 0.2
    assert json.loads(call("compare", "good.json", "bad.json"))["verdict"] == "worse"
    assert "2 runs" in call("add", "good.json", "bad.json")
    call("dashboard")
    assert len(embedded((tmp_path / "dashboard.html").read_text())[0]["runs"]) == 2
    for run, code in (("good.json", 0), ("bad.json", 1)):
        with pytest.raises(SystemExit) as stop:
            call("gate", run, "--baseline", "good.json", "--min", "accuracy=0.8")
        assert int(stop.value.code) == code
    assert "accuracy is 0.2, at least 0.8 is required" in (tmp_path / "summary.md").read_text()


def check_page(page, *files) -> subprocess.CompletedProcess:
    script = Path(__file__).parents[1] / "evals" / "check_dashboard.py"
    return subprocess.run([sys.executable, script, page, *files], capture_output=True, text=True)


def test_the_independent_count_agrees_and_notices_one_changed_number(tmp_path):
    files = sorted((Path(__file__).parents[1] / "runs").glob("*/*.json"))
    with runs.connect(tmp_path / "runs.db") as db:
        for file in files:
            runs.add(db, runs.read(file))
        page = dashboard.page(runs.stored(db))
    (tmp_path / "page.html").write_text(page, encoding="utf-8")
    done = check_page(tmp_path / "page.html", *files)
    assert done.returncode == 0, done.stdout

    boards = embedded(page)
    boards[0]["runs"][0]["score"]["correct"] += 1
    broken = f'<script id="data" type="application/json">{json.dumps(boards)}</script>'
    (tmp_path / "broken.html").write_text(broken, encoding="utf-8")
    done = check_page(tmp_path / "broken.html", *files)
    assert done.returncode == 1
    assert "1 differ" in done.stdout
