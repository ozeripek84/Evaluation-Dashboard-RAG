"""Collect the answers on which the LLM judge is tested: evals/judge_set.jsonl.

Real answers from three projects, taken from the same pinned commits as the runs:

    visa-labelled   40 answers of Visa-Rules-Citation-RAG that this project had labelled already
    visa-new        40 other answers to these questions, from Visa-Rules-Citation-RAG and Production-API-RAG
    support         80 answers of Multilingual-Support-RAG, in six languages

Wrong answers are rare in the first two projects and right answers are rare in the third. The new answers are
therefore drawn half and half by the verdict of the code, as far as there are enough of both. Shares in this
set say nothing about the projects.
The labels are in evals/labels.json. `--show visa-new` prints a part for labelling, without any verdict.
"""

import json
import random
import sys
from pathlib import Path

import yaml
from import_runs import fetch

HERE = Path(__file__).parent
SEED = 10
VISA, API, SUPPORT = "Visa-Rules-Citation-RAG", "Production-API-RAG", "Multilingual-Support-RAG"


def visa_answers() -> list[dict]:
    questions = {
        q["id"]: q for q in map(json.loads, fetch(VISA, "evals/golden.jsonl").splitlines()) if q["answerable"]
    }
    hand = json.loads(fetch(VISA, "evals/hand_labels.json"))
    labelled = [*hand["blind"], *hand["known_wrong"]]
    found = []
    for project in (VISA, API):
        for file in sorted((HERE.parent / "runs" / project).glob("*.json")):
            for row in json.loads(file.read_text(encoding="utf-8"))["rows"]:
                if row["id"] not in questions or not row["answered"]:
                    continue
                question = questions[row["id"]]
                found.append(
                    {
                        "id": f"{project.split('-')[0].lower()}/{file.stem}/{row['id']}",
                        "question": question["question"],
                        "reference": question["reference"],
                        "answer": row["answer"].strip(),
                        "code": bool(row["correct"]),
                    }
                )
    old = [a | {"part": "visa-labelled"} for a in found if a["id"].removeprefix("visa/") in labelled]
    seen = {(a["question"], a["answer"]) for a in old}
    new = []
    for answer in found:
        if (key := (answer["question"], answer["answer"])) not in seen:
            seen.add(key)
            new.append(answer | {"part": "visa-new"})
    return old + half_and_half(new, 40)


def support_answers() -> list[dict]:
    items = {i["id"]: i for i in yaml.safe_load(fetch(SUPPORT, "evals/normal.yaml"))}
    bot = json.loads(fetch(SUPPORT, "evals/results/bot__gemma3-270m-it-qat.json"))
    found = [
        {
            "id": f"support/{row['id']}/{row['lang']}",
            "question": items[row["id"]]["question"][row["lang"]],
            "reference": items[row["id"]]["reference_answer"][row["lang"]],
            "answer": row["draft"].strip(),
            "code": row["correct"],
            "part": "support",
        }
        for row in bot["records"]["gates_off"]
        if row["kind"] == "normal" and row["status"] == "answered"
    ]
    return half_and_half(found, 80)


def half_and_half(answers: list[dict], size: int) -> list[dict]:
    draw = random.Random(SEED)
    right, wrong = ([a for a in answers if a["code"] is verdict] for verdict in (True, False))
    few = min(len(right), len(wrong), size // 2)
    rest = size - few
    right, wrong = (
        draw.sample(group, min(len(group), few if len(group) == few else rest)) for group in (right, wrong)
    )
    chosen = right + wrong
    draw.shuffle(chosen)
    return chosen


def main() -> None:
    answers = visa_answers() + support_answers()
    if sys.argv[1:2] == ["--show"]:
        for a in answers:
            if a["part"] == sys.argv[2]:
                answer = a["answer"].replace("\n", " / ")
                print(f"[{a['id']}]\nQ {a['question']}\nR {a['reference']}\nA {answer}\n")
        return
    lines = [json.dumps(a, ensure_ascii=False) for a in answers]
    (HERE / "judge_set.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for part in ("visa-labelled", "visa-new", "support"):
        print(part, sum(a["part"] == part for a in answers))


if __name__ == "__main__":
    main()
