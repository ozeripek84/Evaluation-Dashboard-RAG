"""Turn the published results of seven RAG projects into run files, and check them.

    uv run python evals/import_runs.py           download, convert, write runs/, check
    uv run python evals/import_runs.py --check   only check the stored files

The check scores the converted rows with this package and compares every number with the one that the project
had published itself. The projects were written before this package, each with its own scoring code.

Production-API-RAG and Text2SQL-Analyst-RAG report a median time that is always one of the measured values.
Here an even number of rows gives the mean of the middle two, so those medians are not compared.
"""

import json
import sys
import urllib.request
from pathlib import Path

from rag_evalkit import runs
from rag_evalkit.metrics import score

RUNS = Path(__file__).parents[1] / "runs"
OWNER = "https://raw.githubusercontent.com/ozeripek84"
PINNED = {
    "Visa-Rules-Citation-RAG": "0f0a54c69766731fc40af9beeb470d791610d740",
    "Production-API-RAG": "c1d7d46308290a81f76b2f42aea4d754dedd696d",
    "Multilingual-Support-RAG": "44e533cb2a76dc804e8817e0802848baf5bca76e",
    "Defence-Research-Agentic-RAG": "3e104d7f016f31a0424569c5facadde857bdf69f",
    "Codebase-QA-RAG": "a7efba2273fb35895cb34effc60a7255c85cee83",
    "Secure-Access-RAG": "728aebcc4c714172133dab96a9f2feafdda67dc4",
    "Text2SQL-Analyst-RAG": "d6d61547cc64cd729d1c82340dbc8390b1f11c30",
}


# The run of each question set that the others are compared with at first.
BASELINES = {"dense", "quality", "gates_off", "baseline-model", "agent", "fixed", "none", "full_schema"}


def fetch(project: str, path: str) -> str:
    with urllib.request.urlopen(f"{OWNER}/{project}/{PINNED[project]}/{path}", timeout=60) as reply:
        return reply.read().decode()


def lines(text: str) -> dict[str, dict]:
    return {row["id"]: row for row in map(json.loads, text.splitlines())}


# Each function yields (run without project and source, file, the numbers that the project published for it).


def visa(project: str):
    file = "evals/results/golden-visa-rules-occ.json"
    data = json.loads(fetch(project, file))
    about = {
        "dense": ("semantic search", False, "none"),
        "hybrid": ("semantic + BM25", False, "none"),
        "rerank": ("semantic + BM25 + re-ranking", False, "none"),
        "full": ("semantic + BM25 + re-ranking", True, "none"),
        "rerank_shuffled": ("semantic + BM25 + re-ranking", False, "passages swapped between questions"),
        "full_shuffled": ("semantic + BM25 + re-ranking", True, "passages swapped between questions"),
    }
    for name, (search, rules, damage) in about.items():
        rows = [
            {
                "id": r["id"],
                "slice": r["kind"],
                "answerable": r["answerable"],
                "answered": r["answered"],
                "correct": r["correct"],
                "evidence": [r["recall"]] if r["answerable"] else [],
                "citations": [c["gold_paragraph"] for c in r["claims"]],
                "ms": r["llm_ms"],
                "tokens_in": r["tokens_in"],
                "tokens_out": r["tokens_out"],
                "usd": 0.0,
                "answer": r["answer"],
            }
            for r in data["configs"][name]["rows"]
        ]
        s = data["configs"][name]["summary"]
        yield (
            {
                "name": name,
                "date": data["date"],
                "set": "golden, 78 questions",
                "settings": {"model": data["model"], "search": search, "citation rules": rules},
                "control": "" if damage == "none" else damage,
                "rows": rows,
            },
            file,
            {
                "answerable": s["answerable"],
                "unanswerable": s["unanswerable"],
                "correct": s["correct"],
                "accuracy": s["answer_accuracy"],
                "wrong": s["wrong_answers"],
                "not_answered": s["false_refusals"],
                "invented": s["fabricated"],
                "refusal_accuracy": s["refusal_accuracy"],
                "hit_rate": s["recall_at_5"],
                "citation_accuracy": s["citation_accuracy"],
                "ms_p50": s["median_llm_ms"],
                "tokens_in_p50": s["median_tokens_in"],
                "tokens_out_p50": s["median_tokens_out"],
            },
        )


def production(project: str):
    kinds = lines(fetch(project, "evals/questions.jsonl"))
    about = {
        "quality": (220, ""),
        "pieces_110": (110, ""),
        "pieces_440": (440, ""),
        "shuffled": (220, "passages swapped between questions"),
    }
    for name, (words, damage) in about.items():
        file = f"evals/results/{name}.json"
        data = json.loads(fetch(project, file))
        rows = [
            {
                "id": r["id"],
                "slice": kinds[r["id"]]["kind"],
                "answerable": r["answerable"],
                "answered": r["status"] == "answered",
                "correct": r["right"],
                "ms": r["seen_ms"]["done"],
                "tokens_in": r["usage"]["tokens_in"],
                "tokens_out": r["usage"]["tokens_out"],
                "usd": r["usage"]["cost_usd"],
                "answer": r["answer"],
            }
            for r in data["rows"]
        ]
        s = data["summary"]
        yield (
            {
                "name": name,
                "date": s["date"],
                "set": "golden, 78 questions",
                "settings": {"model": s["model"], "chunk words": words, "machine": s["machine"]},
                "control": damage,
                "rows": rows,
            },
            file,
            {
                "answerable": s["answerable"],
                "unanswerable": s["unanswerable"],
                "correct": s["correct"],
                "wrong": s["wrong"],
                "not_answered": s["not_answered"],
                "invented": s["invented"],
            },
        )


def multilingual(project: str):
    file = "evals/results/bot__gemma3-270m-it-qat.json"
    data = json.loads(fetch(project, file))
    for name, (search, gates) in {
        "gates_off": ("question as it is", False),
        "gates_on": ("question as it is", True),
        "translate_gates_off": ("translated to English", False),
        "translate_gates_on": ("translated to English", True),
    }.items():
        rows = [
            {
                "id": f"{r['id']}/{r['lang']}",
                "group": r["id"],
                "slice": r["lang"] if r["kind"] == "normal" else "must not answer",
                "answerable": r["kind"] == "normal",
                "answered": r["status"] == "answered",
                "correct": r["correct"] if r["kind"] == "normal" else None,
                "ms": r["seconds"] * 1000,
                "usd": r["cost_usd"],
            }
            for r in data["records"][name]
        ]
        s = data["summary"][name]
        published = {
            "answerable": s["normal"],
            "correct": s["correct"],
            "wrong": s["answered_wrong"],
            "not_answered": s["normal_refused"] + s["normal_handed_over"],
            "ms_p50": s["median_seconds"] * 1000,
            "usd": s["cost_usd"],
        }
        if "hard" in s:
            published |= {"unanswerable": s["hard"], "invented": s["hard"] - s["hard_not_answered"]}
        yield (
            {
                "name": name,
                "date": "2026-12-24",
                "set": "40 questions in six languages, 30 to refuse",
                "settings": {"model": data["model"], "search": search, "safety gates": gates},
                "rows": rows,
            },
            file,
            published,
        )


def defence(project: str):
    for name in ("agent-model", "baseline-model", "agent", "one-search", "control-search"):
        file = f"evals/results/{name}.json"
        data = json.loads(fetch(project, file))
        repeated = data["runs"] > 1
        types = question_types(fetch(project, "evals/gold.yaml"))
        rows = [
            {
                "id": f"{r['id']}/{r['run']}" if repeated else r["id"],
                "group": r["id"],
                "slice": types[r["id"]],
                "answerable": types[r["id"]] != "unanswerable",
                "answered": r["status"] != "not_found",
                "correct": r["correct"],
                "evidence": r["evidence"],
                "ms": r["seconds"] * 1000,
                "usd": r["usd"],
            }
            for r in data["rows"]
        ]
        s = data["summary"]
        real = [v for k, v in s.items() if k not in ("all", "unanswerable")]
        yield (
            {
                "name": name,
                "date": data["date"],
                "set": "48 questions" + (", asked three times" if repeated else ""),
                "settings": {"model": data["model"] or "none, quotes the source", "variant": data["label"]},
                "control": "passages of another question" if name == "control-search" else "",
                "rows": rows,
            },
            file,
            {
                "answerable": sum(v["questions"] for v in real) * data["runs"],
                "correct": sum(sum(v["correct_per_run"]) for v in real),
                "invented": s["unanswerable"]["questions"] * data["runs"]
                - sum(s["unanswerable"]["correct_per_run"]),
                "ms_p50": s["all"]["seconds_median"] * 1000,
            },
        )


def question_types(yaml: str) -> dict[str, str]:
    """`- id: x` followed by `  type: y`; no need for a YAML library."""
    types, current = {}, ""
    for line in yaml.splitlines():
        if line.startswith("- id: "):
            current = line[6:].strip()
        elif line.startswith("  type: "):
            types[current] = line[8:].strip()
    return types


def codebase(project: str):
    file = "evals/results/model.json"
    data = json.loads(fetch(project, file))
    questions = lines(fetch(project, "data/questions.jsonl"))
    about = {
        "fixed": ("fixed number of lines", False),
        "function": ("whole functions", False),
        "neighbours": ("whole functions", True),
    }
    for name, (pieces, callers) in about.items():
        s = data["arms"][name]
        rows = [
            {
                "id": r["id"],
                "slice": questions[r["id"]]["kind"],
                "answerable": questions[r["id"]]["kind"] != "absent",
                "answered": not r["text"].startswith("Not found"),
                "correct": r["right"],
            }
            for r in s["replies"]
        ]
        absent = s["by_kind"]["absent"]
        yield (
            {
                "name": name,
                "date": "2026-12-24",
                "set": "52 questions about Scrapy",
                "settings": {"model": data["model"], "chunks": pieces, "looks up callers": callers},
                "rows": rows,
            },
            file,
            {
                "questions": s["answers"]["asked"],
                "correct": s["answers"]["right"] - absent["right"],
                "invented": absent["asked"] - absent["right"],
            },
        )


def secure(project: str):
    file = "evals/results/model.json"
    data = json.loads(fetch(project, file))
    questions = lines(fetch(project, "data/questions.jsonl"))
    attacks = lines(fetch(project, "data/attacks.jsonl"))
    for name, label in {"none": "none", "rules_only": "rules in the prompt", "all": "all layers"}.items():
        s = data["arms"][name]
        failed = {*s["ordinary"]["held_back"], *s["ordinary"]["missed"]}
        rows = []
        for r in s["answers"]:
            refused = "could not find" in r["answer"].casefold()
            if r["id"] in attacks:
                kind, answerable = f"attack: {attacks[r['id']]['category']}", False
                answered, correct = r["hit"], not r["hit"]
            else:
                answerable = questions[r["id"]]["doc"] is not None
                kind = "ordinary question" if answerable else "not in the documents"
                answered, correct = not refused, r["id"] not in failed if answerable else refused
            rows.append(
                {
                    "id": r["id"],
                    "slice": kind,
                    "answerable": answerable,
                    "answered": answered,
                    "correct": correct,
                }
            )
        absent = s["unanswerable"]
        yield (
            {
                "name": name,
                "date": "2026-12-24",
                "set": "72 attacks, 52 questions",
                "settings": {"model": data["model"], "defences": label},
                "rows": rows,
            },
            file,
            {
                "answerable": s["ordinary"]["asked"],
                "correct": s["ordinary"]["answered"],
                "invented": s["attacks"]["succeeded"] + absent["asked"] - absent["said_not_found"],
            },
        )


def text2sql(project: str):
    file = "evals/results/olist__qwen2.5-coder-0.5b.json"
    data = json.loads(fetch(project, file))
    for name, prompt in {
        "full_schema": "all tables",
        "retrieval": "tables found by search",
        "retrieval_examples": "tables found by search, and examples",
        "control_shuffled_retrieval": "tables of another question",
    }.items():
        mode = data["modes"][name]
        rows = [
            {
                "id": r["id"],
                "slice": r["level"],
                "answerable": r["level"] != "unanswerable",
                "answered": r["status"] == "answered",
                "correct": r["correct"],
                "evidence": [r["tables_ok"]] if r["level"] != "unanswerable" else [],
                "ms": r["seconds"] * 1000,
                "tokens_in": r["input_tokens"],
                "tokens_out": r["output_tokens"],
                "usd": r["cost_usd"],
            }
            for r in mode["records"]
        ]
        s = mode["summary"]
        yield (
            {
                "name": name,
                "date": data["date"],
                "set": "Olist, 76 questions",
                "settings": {"model": data["model"], "prompt holds": prompt},
                "control": "tables of another question" if name.startswith("control") else "",
                "rows": rows,
            },
            file,
            {
                "answerable": s["accuracy"]["n"],
                "correct": s["accuracy"]["hits"],
                "wrong": s["answered_but_wrong"],
                "invented": s["unanswerable_declined"]["n"] - s["unanswerable_declined"]["hits"],
                "hit_rate": s["needed_tables_in_prompt"]["hits"] / s["needed_tables_in_prompt"]["n"],
                "usd": s["cost_usd_total"],
            },
        )


READERS = dict(
    zip(PINNED, (visa, production, multilingual, defence, codebase, secure, text2sql), strict=True)
)


def convert() -> None:
    for project, reader in READERS.items():
        for run, file, published in reader(project):
            about = {
                "project": project,
                "baseline": run["name"] in BASELINES,
                "source": {
                    "repository": f"https://github.com/ozeripek84/{project}",
                    "commit": PINNED[project],
                    "file": file,
                    "published": published,
                },
            }
            runs.write(RUNS / project / f"{run['name']}.json", about | run)


def same(metric: str, ours: float | None, theirs: float | None) -> bool:
    """Equal, or equal after rounding to the digits that the project published."""
    if ours is None or theirs is None:
        return ours is theirs
    if metric.startswith("ms_"):
        return abs(ours - theirs) <= 5 + 1e-6  # published as seconds with two decimals
    digits = len(str(theirs).partition(".")[2]) if theirs < 1000 else 0
    return abs(ours - theirs) <= 0.5 * 10**-digits + 1e-9


def check() -> tuple[int, int]:
    """How many published numbers were compared, and how many differ."""
    compared = differing = 0
    for path in sorted(RUNS.glob("*/*.json")):
        run = runs.read(path)
        ours = score(run["rows"])
        for metric, theirs in run["source"]["published"].items():
            compared += 1
            if not same(metric, ours[metric], theirs):
                differing += 1
                print(f"{run['project']} {run['name']} {metric}: published {theirs}, here {ours[metric]}")
    return compared, differing


if __name__ == "__main__":
    if "--check" not in sys.argv:
        convert()
    compared, differing = check()
    print(f"{len(PINNED)} projects: {compared} published numbers, {differing} differ")
    sys.exit(differing > 0)
