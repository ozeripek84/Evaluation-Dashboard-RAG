"""Run files, and the small database that the dashboard reads.

A run file is JSON:

    project, name, date     which system, which variant, when
    set                     the question set; only runs on the same set are compared
    settings                what was changed on purpose: model, chunk size, prompt, search method, ...
    source                  where the numbers come from, for a run that was imported
    baseline                true for the run that the dashboard compares the others with at first
    control                 for a run that was damaged on purpose, to test the measurement: what was done
    rows                    one per question

A row needs `id`, `answerable` and `answered`, and `correct` if it is answerable. The rest is optional:

    slice, group            type of question; rows that are the same question asked again
    retrieved, relevant     document ids, best first, and the ids that hold the answer
    evidence                or one verdict per needed passage: was it retrieved?
    citations               one verdict per cited passage: does it hold the answer?
    ms, tokens_in, tokens_out, usd, answer
"""

import json
import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY, project TEXT, name TEXT, date TEXT, question_set TEXT, baseline INTEGER,
    control TEXT, settings TEXT, source TEXT, UNIQUE (project, question_set, name, date));
CREATE TABLE IF NOT EXISTS rows (
    run INTEGER REFERENCES runs ON DELETE CASCADE, question TEXT, slice TEXT, data TEXT,
    PRIMARY KEY (run, question));
"""


def check(run: dict) -> dict:
    for field in ("project", "name", "date", "set", "settings", "rows"):
        if field not in run:
            raise ValueError(f"a run needs `{field}`")
    seen = set()
    for row in run["rows"]:
        missing = {"id", "answerable", "answered"} - row.keys()
        if row.get("answerable") and row.get("correct") is None:
            missing.add("correct")
        if missing:
            raise ValueError(f"question {row.get('id')} of {run['name']} has no {', '.join(sorted(missing))}")
        if row["id"] in seen:
            raise ValueError(f"question {row['id']} is twice in {run['name']}")
        seen.add(row["id"])
    if not seen:
        raise ValueError(f"{run['name']} has no rows")
    return run


def read(path: Path | str) -> dict:
    return check(json.loads(Path(path).read_text(encoding="utf-8")))


def write(path: Path | str, run: dict) -> None:
    """One row per line, so that a diff shows which questions changed."""
    rows = ",\n".join("  " + json.dumps(row, ensure_ascii=False) for row in check(run)["rows"])
    head = json.dumps({k: v for k, v in run.items() if k != "rows"}, ensure_ascii=False, indent=1)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(f'{head[:-2]},\n "rows": [\n{rows}\n ]\n}}\n', encoding="utf-8")


def connect(path: Path | str) -> sqlite3.Connection:
    db = sqlite3.connect(path)
    db.execute("PRAGMA foreign_keys = ON")
    db.executescript(SCHEMA)
    return db


def add(db: sqlite3.Connection, run: dict) -> int:
    """Store a run. The same variant on the same day replaces the earlier one."""
    key = (run["project"], run["set"], run["name"], run["date"])
    with db:
        db.execute("DELETE FROM runs WHERE (project, question_set, name, date) = (?, ?, ?, ?)", key)
        number = db.execute(
            "INSERT INTO runs (project, question_set, name, date, baseline, control, settings, source)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                *key,
                bool(run.get("baseline")),
                run.get("control") or "",
                json.dumps(run["settings"], ensure_ascii=False),
                json.dumps(run.get("source")),
            ),
        ).lastrowid
        db.executemany(
            "INSERT INTO rows VALUES (?, ?, ?, ?)",
            [
                (number, r["id"], r.get("slice", ""), json.dumps(r, ensure_ascii=False))
                for r in check(run)["rows"]
            ],
        )
    return number


def stored(db: sqlite3.Connection) -> list[dict]:
    """Every run with its rows, in the order in which they were added."""
    fields = "id, project, question_set, name, date, baseline, control, settings, source"
    return [
        {
            "id": number,
            "project": project,
            "set": question_set,
            "name": name,
            "date": date,
            "baseline": bool(baseline),
            "control": control,
            "settings": json.loads(settings),
            "source": json.loads(source),
            "rows": [
                json.loads(data)
                for (data,) in db.execute("SELECT data FROM rows WHERE run = ? ORDER BY rowid", (number,))
            ],
        }
        for number, project, question_set, name, date, baseline, control, settings, source in db.execute(
            f"SELECT {fields} FROM runs ORDER BY id"
        ).fetchall()
    ]
