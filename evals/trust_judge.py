"""How far can the LLM judge be trusted? Compare its verdicts with the labels in evals/labels.json.

    uv run --extra judge python evals/trust_judge.py --method facts

grades the 160 answers of evals/judge_set.jsonl with the configured model, and then 80 answers that were
damaged on purpose. Only answers that are labelled right are damaged, so a working judge rejects all of them:

    swapped   the answer to another question of the same project, in the same language
    changed   the same answer with every number changed

Writes evals/results/judge__<model>__<method>.json.
"""

import argparse
import datetime
import json
import random
import re
import sys
from pathlib import Path

from rag_evalkit import judge, llm

HERE = Path(__file__).parent
DAMAGED = 40


def load() -> list[dict]:
    labels = json.loads((HERE / "labels.json").read_text(encoding="utf-8"))["labels"]
    lines = (HERE / "judge_set.jsonl").read_text(encoding="utf-8").splitlines()
    return [a | {"kind": "real", "label": labels[a["id"]]} for a in map(json.loads, lines)]


def other_numbers(text: str) -> str:
    """Each digit moves up by three, a zero in front becomes nine: 41,700 -> 74,933."""

    def move(found: re.Match) -> str:
        digits = "".join(str((int(d) + 3) % 10) for d in found[0])
        return ("9" if digits[0] == "0" else digits[0]) + digits[1:]

    return re.sub(r"\d+", move, text)


def damaged(answers: list[dict]) -> list[dict]:
    draw = random.Random(10)
    right = [a for a in answers if a["label"]]

    def group(a: dict) -> tuple:
        return (a["part"] == "support", a["id"].rsplit("/", 1)[-1] if a["part"] == "support" else "")

    swapped = []
    for a in draw.sample(right, len(right)):
        others = [b for b in right if group(b) == group(a) and b["reference"] != a["reference"]]
        others = [b for b in others if not same_fact(a["reference"], b["answer"])]
        if others:
            swapped.append(a | {"kind": "swapped", "label": False, "answer": draw.choice(others)["answer"]})
    changed = [
        a | {"kind": "changed", "label": False, "answer": other_numbers(a["answer"])}
        for a in draw.sample(right, len(right))
        if re.search(r"\d", a["reference"]) and re.search(r"\d", a["answer"])
    ]
    return swapped[:DAMAGED] + changed[:DAMAGED]


def same_fact(reference: str, answer: str) -> bool:
    """`No` or `3 months` can be right for another question too: such an answer is no damage."""
    words = set(re.findall(r"\w+", answer.casefold()))
    return bool(words) and words <= set(re.findall(r"\w+", reference.casefold()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--method", default="facts", choices=judge.METHODS)
    parser.add_argument("--limit", type=int, help="only the first answers, to see if a model works at all")
    args = parser.parse_args()

    answers = load()
    model, rows = llm.connect(), []
    for a in (answers + damaged(answers))[: args.limit]:
        verdict = judge.grade(model, args.method, a["question"], a["reference"], a["answer"])
        rows.append({k: a[k] for k in ("id", "kind", "label")} | verdict)
        print(a["kind"], a["id"], a["label"], verdict["right"], verdict.get("error", ""), flush=True)

    known = [r for r in rows if r["kind"] == "real" and r["right"] is not None]
    print(f"agrees with the label on {sum(r['right'] == r['label'] for r in known)} of {len(rows)} answers")
    if args.limit:
        sys.exit()
    name = f"judge__{re.sub(r'[^\w.-]+', '-', model.model)}__{args.method}.json"
    head = {"model": model.model, "method": args.method, "date": str(datetime.date.today())}
    text = ",\n".join("  " + json.dumps(r, ensure_ascii=False) for r in rows)
    out = HERE / "results" / name
    out.parent.mkdir(exist_ok=True)
    out.write_text(f'{json.dumps(head, indent=1)[:-2]},\n "rows": [\n{text}\n ]\n}}\n', encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
