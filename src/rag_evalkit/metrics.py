"""Metrics over the rows of one run. A row is one question; run.py describes its fields.

No metric is new. A metric that a run holds no data for is None, never zero.
"""

import math
from collections import Counter


def right(row: dict) -> bool:
    """A correct answer, or a refusal where the system must not answer."""
    if row.get("correct") is None and not row["answerable"]:
        return not row["answered"]
    return bool(row["correct"])


def mean(values: list) -> float | None:
    return sum(values) / len(values) if values else None


def percentile(values: list[float], share: float) -> float | None:
    """Linear interpolation between the closest ranks, as numpy and statistics.median do."""
    if not values:
        return None
    ordered = sorted(values)
    place = share * (len(ordered) - 1)
    low = math.floor(place)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (place - low)


def evidence(row: dict) -> list[bool]:
    """For each piece of evidence that the answer needs: did the search return it?"""
    if row.get("relevant") and "retrieved" in row:
        return [d in row["retrieved"] for d in row["relevant"]]
    return row.get("evidence") or []


def hit(row: dict) -> bool | None:
    return any(evidence(row)) if evidence(row) else None


def recall(row: dict) -> float | None:
    return mean(evidence(row))


def reciprocal_rank(row: dict) -> float | None:
    if not row.get("relevant") or "retrieved" not in row:
        return None
    return next((1 / i for i, d in enumerate(row["retrieved"], 1) if d in row["relevant"]), 0.0)


def known(function, rows: list[dict]) -> list:
    return [value for value in map(function, rows) if value is not None]


def score(rows: list[dict]) -> dict:
    yes = [r for r in rows if r["answerable"]]
    no = [r for r in rows if not r["answerable"]]
    times = known(lambda r: r.get("ms"), rows)
    costs = known(lambda r: r.get("usd"), rows)
    return {
        "questions": len(rows),
        "answerable": len(yes),
        "unanswerable": len(no),
        "correct": sum(map(right, yes)),
        "accuracy": mean([right(r) for r in yes]),
        "wrong": sum(r["answered"] and not right(r) for r in yes),
        "not_answered": sum(not r["answered"] for r in yes),
        "invented": sum(not right(r) for r in no),
        "refusal_accuracy": mean([right(r) for r in no]),
        "hit_rate": mean(known(hit, yes)),
        "recall": mean(known(recall, yes)),
        "mrr": mean(known(reciprocal_rank, yes)),
        "citation_accuracy": mean([c for r in yes for c in r.get("citations") or []]),
        "ms_p50": percentile(times, 0.5),
        "ms_p95": percentile(times, 0.95),
        "tokens_in_p50": percentile(known(lambda r: r.get("tokens_in"), rows), 0.5),
        "tokens_out_p50": percentile(known(lambda r: r.get("tokens_out"), rows), 0.5),
        "usd": sum(costs) if costs else None,
    }


def interval(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval of a share."""
    p = hits / n
    centre, spread = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - spread) / (1 + z * z / n), (centre + spread) / (1 + z * z / n)


def sign_flip(differences: list[int]) -> float:
    """Exact two-sided p-value: how often would chance alone give a total at least this far from zero?"""
    sums = Counter({0: 1})
    for d in filter(None, differences):
        following = Counter()
        for total, ways in sums.items():
            following[total + d] += ways
            following[total - d] += ways
        sums = following
    observed = abs(sum(differences))
    return sum(ways for total, ways in sums.items() if abs(total) >= observed) / sums.total()


def compare(base: list[dict], new: list[dict], alpha: float = 0.05) -> dict:
    """Paired comparison on the questions that both runs answered.

    Rows with the same `group` (one question in several languages, or asked several times) are not
    independent, so they are added up before the test.
    """
    before = {r["id"]: r for r in base}
    pairs = [(before[r["id"]], r) for r in new if r["id"] in before]
    per_group = Counter()
    for old, row in pairs:
        per_group[row.get("group", row["id"])] += right(row) - right(old)
    p = sign_flip(list(per_group.values()))
    gained = [row["id"] for old, row in pairs if right(row) and not right(old)]
    lost = [row["id"] for old, row in pairs if right(old) and not right(row)]
    change = len(gained) - len(lost)
    verdict = "no clear change" if p >= alpha else "better" if change > 0 else "worse"
    return {"shared": len(pairs), "gained": gained, "lost": lost, "p": p, "verdict": verdict}


def agreement(a: list[bool], b: list[bool]) -> float:
    return sum(x == y for x, y in zip(a, b, strict=True)) / len(a)


def kappa(a: list[bool], b: list[bool]) -> float | None:
    """Cohen's kappa: agreement beyond chance. None if both graders gave everything the same verdict."""
    n = len(a)
    chance = (sum(a) * sum(b) + (n - sum(a)) * (n - sum(b))) / n**2
    return None if chance == 1 else (agreement(a, b) - chance) / (1 - chance)
