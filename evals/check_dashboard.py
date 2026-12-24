"""Does every number in the dashboard follow from the run files?

Counts again from the JSON files with plain loops and the standard library, without importing rag_evalkit.
Usage: check_dashboard.py dashboard.html runs/*/*.json
"""

import json
import math
import re
import statistics
import sys
from pathlib import Path


def is_right(row):
    if not row["answerable"] and row.get("correct") is None:
        return row["answered"] is False
    return row["correct"] is True


def average(values):
    return statistics.fmean(values) if values else None


def quantile(values, percent):
    if len(values) < 2:
        return values[0] if values else None
    return statistics.quantiles(values, n=100, method="inclusive")[percent - 1]


def count(rows):
    out = dict.fromkeys(("correct", "wrong", "not_answered", "invented", "answerable", "unanswerable"), 0)
    found, share, rank, cited, refused = [], [], [], [], []
    for row in rows:
        if not row["answerable"]:
            out["unanswerable"] += 1
            out["invented"] += not is_right(row)
            refused.append(is_right(row))
            continue
        out["answerable"] += 1
        out["correct"] += is_right(row)
        out["not_answered"] += not row["answered"]
        out["wrong"] += row["answered"] and not is_right(row)
        cited += row.get("citations") or []
        needed = row.get("evidence") or []
        if row.get("relevant") and "retrieved" in row:
            needed = [doc in set(row["retrieved"]) for doc in row["relevant"]]
            places = [place for place, doc in enumerate(row["retrieved"]) if doc in set(row["relevant"])]
            rank.append(1 / (places[0] + 1) if places else 0)
        if needed:
            found.append(True in needed)
            share.append(needed.count(True) / len(needed))

    def column(name):
        return [row[name] for row in rows if row.get(name) is not None]

    return out | {
        "questions": len(rows),
        "accuracy": out["correct"] / out["answerable"] if out["answerable"] else None,
        "refusal_accuracy": average(refused),
        "hit_rate": average(found),
        "recall": average(share),
        "mrr": average(rank),
        "citation_accuracy": average(cited),
        "ms_p50": quantile(column("ms"), 50),
        "ms_p95": quantile(column("ms"), 95),
        "tokens_in_p50": quantile(column("tokens_in"), 50),
        "tokens_out_p50": quantile(column("tokens_out"), 50),
        "usd": math.fsum(column("usd")) if column("usd") else None,
    }


def same(a, b):
    return a == b if a is None or b is None else math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


def main(page, *files):
    text = Path(page).read_text(encoding="utf-8")
    boards = json.loads(re.search(r'<script id="data"[^>]*>(.*?)</script>', text, re.S)[1])
    shown = {(b["project"], b["set"], r["name"], r["date"]): r for b in boards for r in b["runs"]}
    runs = {}
    for file in files:
        run = json.loads(Path(file).read_text(encoding="utf-8"))
        runs[run["project"], run["set"], run["name"], run["date"]] = run["rows"]
    checked, wrong = 0, [f"not in both: {key}" for key in shown.keys() ^ runs.keys()]
    for key in shown.keys() & runs.keys():
        rows, counted = runs[key], count(runs[key])
        for metric, value in shown[key]["score"].items():
            checked += 1
            if not same(value, counted[metric]):
                wrong.append(f"{key} {metric}: {value} in the dashboard, {counted[metric]} in the file")
        for name, entry in shown[key]["slices"].items():
            part = [row for row in rows if (row.get("slice") or "all") == name]
            checked += 2
            if entry != {"questions": len(part), "right": sum(map(is_right, part))}:
                wrong.append(f"{key} {name}: {entry}")
    for board in boards:
        names = [(board["project"], board["set"], run["name"], run["date"]) for run in board["runs"]]
        for pair, entry in board["pairs"].items():
            old, new = ({r["id"]: is_right(r) for r in runs[names[int(i)]]} for i in pair.split(">"))
            checked += 2
            gained = [i for i in new if i in old and new[i] and not old[i]]
            lost = [i for i in new if i in old and old[i] and not new[i]]
            if (entry["gained"], entry["lost"]) != (gained, lost):
                wrong.append(f"{names[0]} {pair}: gained or lost questions differ")
    print(f"{len(shown)} runs, {checked} numbers in the dashboard, {len(wrong)} differ", *wrong, sep="\n")
    sys.exit(bool(wrong))


if __name__ == "__main__":
    main(*sys.argv[1:])
