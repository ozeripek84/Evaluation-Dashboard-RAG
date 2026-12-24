"""Write the README tables from runs/ and evals/results. `--check` fails if the README is out of date."""

import json
import random
import re
import sys
from pathlib import Path

import import_runs

from rag_evalkit import runs
from rag_evalkit.metrics import agreement, interval, kappa, percentile, score, sign_flip

HERE = Path(__file__).parent
README = HERE.parent / "README.md"
LABELS = json.loads((HERE / "labels.json").read_text(encoding="utf-8"))
ANSWERS = {
    a["id"]: a for a in map(json.loads, (HERE / "judge_set.jsonl").read_text(encoding="utf-8").splitlines())
}
PARTS = {
    "visa-labelled": "Visa rules, labelled earlier",
    "visa-new": "Visa rules, new",
    "support": "Shop support, six languages",
}
METHODS = {
    "yes_no": "yes or no",
    "facts": "write the fact, then decide",
    "geval": "GEval of DeepEval",
    "decision": "probability of yes",
}
ORDER = ["qwen2.5:0.5b", "tev1:0.8b", "qwen3.5:4b", "tev1:4b"]


def verdicts() -> dict[tuple[str, str], list[dict]]:
    found = {}
    for path in (HERE / "results").glob("judge__*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        found[data["model"], data["method"]] = data["rows"]
    return dict(sorted(found.items(), key=lambda kv: (ORDER.index(kv[0][0]), list(METHODS).index(kv[0][1]))))


def kappa_range(pairs: list[tuple[bool, bool]]) -> tuple[float, float]:
    """95% bootstrap interval over the answers."""
    draw, values = random.Random(10), []
    for _ in range(2000):
        k = kappa(*zip(*draw.choices(pairs, k=len(pairs)), strict=True))
        values.append(0.0 if k is None else k)
    return percentile(values, 0.025), percentile(values, 0.975)


def compared(pairs: list[tuple[bool, bool]]) -> str:
    """Pairs of (label, verdict) as table cells."""
    k = kappa(*zip(*pairs, strict=True)) or 0.0
    low, high = kappa_range(pairs)
    wrong, right = [v for label, v in pairs if not label], [v for label, v in pairs if label]
    return (
        f"{100 * agreement(*zip(*pairs, strict=True)):.1f}% | {k:.2f} ({low:.2f} to {high:.2f}) "
        f"| {sum(wrong)}/{len(wrong)} | {right.count(False)}/{len(right)}"
    )


def pairs_of(rows: list[dict]) -> list[tuple[bool, bool]]:
    return [(r["label"], r["right"]) for r in rows if r["kind"] == "real" and r["right"] is not None]


def findings() -> str:
    """Sentences written for these results. An assert stops the report when new results contradict one."""
    code = {i: a["code"] == LABELS["labels"][i] for i, a in ANSWERS.items()}
    right = {
        key: {r["id"]: r["right"] == r["label"] for r in rows if r["kind"] == "real"}
        for key, rows in verdicts().items()
    }
    damaged = {
        key: sum(bool(r["right"]) for r in rows if r["kind"] != "real") for key, rows in verdicts().items()
    }
    seconds = {key: percentile([r["ms"] for r in rows], 0.5) / 1000 for key, rows in verdicts().items()}
    small, large = [k for k in right if "4b" not in k[0]], [k for k in right if "4b" in k[0]]
    share = {k: 100 * sum(v.values()) / len(v) for k, v in right.items()}
    passed = {k: sum(p for label, p in pairs_of(rows) if not label) for k, rows in verdicts().items()}
    always = 100 * sum(LABELS["labels"].values()) / len(code)

    def differ(a: dict, b: dict) -> bool:
        return sign_flip([a[i] - b[i] for i in code]) < 0.05

    contenders = [code] + [right[k] for k in large]
    assert not any(differ(a, b) for a in contenders for b in contenders)
    assert all(differ(right[a], right[b]) for a in small for b in large)
    assert all(kappa_range(pairs_of(verdicts()[k]))[0] < 0 for k in small)
    assert max(damaged[k] for k in large) == 1
    mistakes = [i for k in large for i, fine in right[k].items() if not fine]
    border = sum(i in LABELS["borderline"] for i in mistakes)
    fast, default = ("tev1:4b", "decision"), ("qwen3.5:4b", "facts")
    assert seconds[fast] == min(seconds[k] for k in large)
    agree = [round(share[k]) for k in large]
    let = [passed[k] for k in small]
    return f"""\
- **The model decides, not the way of asking.** The two models with 4 billion parameters agree with the
  labels on {min(agree)} to {max(agree)}% of the answers, however they are asked, and let at most 1 of 80
  damaged answers through. The differences between these four rows, and to the code, are within chance.
- **The small models are no judges.** They call almost everything right, also {min(let)} to {max(let)} of the
  70 wrong answers. An agreement of {max(share[k] for k in small):.0f}% looks like a result, but somebody who
  always says "right" gets {always:.0f}% here. That is why the table shows kappa, which is zero for such a
  judge.
- **Most mistakes are on answers that are hard to call.** {border} of the {len(mistakes)} mistakes of the
  large models fall on the {len(LABELS["borderline"])} answers that were marked as borderline before any
  judge ran.
- **The default is `qwen3.5:4b` with `facts`.** It writes down the fact that it compared, so a person can
  check a verdict. `tev1:4b` needs {seconds[fast]:.1f} instead of {seconds[default]:.1f} seconds, but gives a
  probability and no reason."""


def judges() -> str:
    out = [
        "| Judge | How it is asked | Agrees with the label | Kappa (95% interval) "
        "| Wrong answers let through | Right answers rejected | Damaged answers let through | Median time |",
        "|---|---|---|---|---|---|---|---|",
    ]
    code = [(LABELS["labels"][i], a["code"]) for i, a in ANSWERS.items()]
    out.append(f"| Code, no model | key facts of the reference in the answer | {compared(code)} | | |")
    for (model, method), rows in verdicts().items():
        damaged = [r for r in rows if r["kind"] != "real"]
        ms = percentile([r["ms"] for r in rows if "ms" in r], 0.5)
        out.append(
            f"| {model} | {METHODS[method]} | {compared(pairs_of(rows))} "
            f"| {sum(bool(r['right']) for r in damaged)}/{len(damaged)} | {ms / 1000:.1f} s |"
        )
    return "\n".join(out)


def parts() -> str:
    out = [
        f"| Judge | {' | '.join(PARTS.values())} | Without the borderline answers |",
        "|---|" + "---|" * (len(PARTS) + 1),
    ]
    code = [
        {"id": i, "kind": "real", "label": LABELS["labels"][i], "right": a["code"]}
        for i, a in ANSWERS.items()
    ]
    for name, rows in [("Code, no model", code)] + [
        (f"{model}, {METHODS[method]}", rows) for (model, method), rows in verdicts().items()
    ]:
        cells = []
        for test in [lambda i, p=part: ANSWERS[i]["part"] == p for part in PARTS] + [
            lambda i: i not in LABELS["borderline"]
        ]:
            pairs = pairs_of([r for r in rows if test(r["id"])])
            cells.append(f"{sum(a == b for a, b in pairs)}/{len(pairs)}")
        out.append(f"| {name} | {' | '.join(cells)} |")
    return "\n".join(out)


def stored() -> str:
    compared, differing = import_runs.check()
    out = [
        f"{len(list(import_runs.RUNS.glob('*/*.json')))} runs, {compared} numbers compared with the "
        f"published ones, {differing} differ.",
        "",
        "| Project | Runs | Questions | Best run | Right answers (95% interval) | Runs damaged on purpose |",
        "|---|---|---|---|---|---|",
    ]
    for folder in sorted((HERE.parent / "runs").iterdir()):
        found = [runs.read(path) for path in sorted(folder.glob("*.json"))]
        honest = [(score(r["rows"]), r) for r in found if not r.get("control")]
        best, run = max(honest, key=lambda pair: pair[0]["accuracy"])
        sizes = sorted({len(r["rows"]) for r in found})
        low, high = (100 * end for end in interval(best["correct"], best["answerable"]))
        out.append(
            f"| [{folder.name}](https://github.com/ozeripek84/{folder.name}) | {len(found)} "
            f"| {' or '.join(map(str, sizes))} | `{run['name']}` | {best['correct']}/{best['answerable']}, "
            f"{100 * best['accuracy']:.1f}% ({low:.0f} to {high:.0f}) | {len(found) - len(honest)} |"
        )
    return "\n".join(out)


def main() -> None:
    old = new = README.read_text(encoding="utf-8")
    for block in (findings, judges, parts, stored):
        name = block.__name__
        text = f"<!-- {name} -->\n{block()}\n<!-- /{name} -->"
        new, count = re.subn(rf"<!-- {name} -->.*?<!-- /{name} -->", lambda _, t=text: t, new, flags=re.S)
        assert count == 1, f"README needs one <!-- {name} --> block"
    if "--check" in sys.argv:
        sys.exit("README tables are out of date: run evals/report.py" if new != old else 0)
    README.write_text(new, encoding="utf-8")


if __name__ == "__main__":
    main()
