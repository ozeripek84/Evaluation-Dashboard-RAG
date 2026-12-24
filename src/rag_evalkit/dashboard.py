"""One HTML page with every stored run. All numbers are computed here; the page only shows them."""

import json
from pathlib import Path

from .metrics import compare, interval, right, score


def slices(rows: list[dict]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for row in rows:
        entry = out.setdefault(row.get("slice") or "all", {"questions": 0, "right": 0})
        entry["questions"] += 1
        entry["right"] += right(row)
    return out


def content(stored: list[dict]) -> list[dict]:
    """Runs of one project on one question set form a board; only those are compared."""
    boards: dict[tuple, list[dict]] = {}
    for run in stored:
        boards.setdefault((run["project"], run["set"]), []).append(run)
    out = []
    for (project, question_set), group in sorted(boards.items()):
        # The baseline first, damaged runs last, and otherwise the order in which they were stored.
        group.sort(key=lambda run: (not run["baseline"], bool(run["control"])))
        measured = []
        for run in group:
            s = score(run["rows"])
            measured.append(
                {
                    **{k: run[k] for k in ("name", "date", "control", "baseline", "settings", "source")},
                    "score": s,
                    "interval": interval(s["correct"], s["answerable"]) if s["answerable"] else None,
                    "slices": slices(run["rows"]),
                    "rows": {
                        r["id"]: {"slice": r.get("slice", ""), "right": right(r), "answer": r.get("answer")}
                        for r in run["rows"]
                    },
                }
            )
        pairs = {
            f"{i}>{j}": compare(a["rows"], b["rows"])
            for i, a in enumerate(group)
            for j, b in enumerate(group)
            if i != j
        }
        out.append({"project": project, "set": question_set, "runs": measured, "pairs": pairs})
    return out


def page(stored: list[dict]) -> str:
    # An answer may contain "</script>" or "<!--", which would end or hide the rest of the page.
    data = json.dumps(content(stored), ensure_ascii=False).replace("<", "\\u003c")
    template = Path(__file__).with_name("dashboard.html").read_text(encoding="utf-8")
    return template.replace("/*DATA*/[]", data)
