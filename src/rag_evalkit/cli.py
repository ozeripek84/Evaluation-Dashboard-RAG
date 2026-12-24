"""evalkit: judge, score, compare, gate and show runs."""

import argparse
import json
import os
import sys
from pathlib import Path

from . import dashboard, gate, runs
from .metrics import compare, score


def main() -> None:
    parser = argparse.ArgumentParser(prog="evalkit", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    one = commands.add_parser("score", help="print the metrics of a run file")
    one.add_argument("run", type=Path)

    two = commands.add_parser("compare", help="is the second run better or worse than the first?")
    two.add_argument("baseline", type=Path)
    two.add_argument("run", type=Path)

    check = commands.add_parser(
        "gate", help="exit with 1 if a run misses a limit or is worse than a baseline"
    )
    check.add_argument("run", type=Path)
    check.add_argument("--baseline", type=Path)
    check.add_argument(
        "--min", nargs="*", default=[], metavar="METRIC=VALUE", help="accuracy=0.8 hit_rate=0.9"
    )
    check.add_argument("--max", nargs="*", default=[], metavar="METRIC=VALUE", help="invented=1 ms_p95=20000")

    ask = commands.add_parser("judge", help="let a language model decide which answers are right")
    ask.add_argument("run", type=Path, help="rows need `question`, `reference` and `answer`")
    ask.add_argument("--method", default="facts", choices=["yes_no", "facts", "geval", "decision"])
    ask.add_argument("--out", type=Path, required=True)

    keep = commands.add_parser("add", help="store run files in the database")
    keep.add_argument("runs", nargs="+", type=Path)
    keep.add_argument("--db", type=Path, default=Path("runs.db"))

    show = commands.add_parser("dashboard", help="write one HTML page with every stored run")
    show.add_argument("--db", type=Path, default=Path("runs.db"))
    show.add_argument("--out", type=Path, default=Path("dashboard.html"))
    args = parser.parse_args()

    if args.command == "score":
        print(json.dumps(score(runs.read(args.run)["rows"]), indent=1))
    elif args.command == "compare":
        print(json.dumps(compare(runs.read(args.baseline)["rows"], runs.read(args.run)["rows"]), indent=1))
    elif args.command == "gate":
        run, baseline = runs.read(args.run), args.baseline and runs.read(args.baseline)
        report, reasons = gate.judge(run, gate.limits(args.min), gate.limits(args.max), baseline)
        text = "\n".join([f"### {run['project']}: {run['name']}", "", *report, "", *reasons])
        print(text)
        if summary := os.getenv("GITHUB_STEP_SUMMARY"):
            with open(summary, "a", encoding="utf-8") as file:
                file.write(text + "\n")
        sys.exit(bool(reasons))
    elif args.command == "judge":
        from . import judge, llm

        run = json.loads(args.run.read_text(encoding="utf-8"))
        if failed := judge.fill(run, llm.connect(), args.method):
            sys.exit(f"no verdict for {len(failed)} answers, nothing written: {', '.join(failed[:20])}")
        runs.write(args.out, run)
        print(args.out)
    elif args.command == "add":
        with runs.connect(args.db) as db:
            for path in args.runs:
                runs.add(db, runs.read(path))
        print(f"{len(args.runs)} runs in {args.db}")
    elif args.command == "dashboard":
        with runs.connect(args.db) as db:
            args.out.write_text(dashboard.page(runs.stored(db)), encoding="utf-8")
        print(args.out)
