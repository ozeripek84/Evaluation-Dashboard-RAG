"""Pass or fail: limits on the metrics of a run, and no proven drop against a baseline."""

from .metrics import compare, score


def limits(pairs: list[str]) -> dict[str, float]:
    """`accuracy=0.8` -> {"accuracy": 0.8}"""
    out = {}
    for pair in pairs:
        metric, _, value = pair.partition("=")
        out[metric.strip()] = float(value)
    return out


def judge(
    run: dict, minimum: dict, maximum: dict, baseline: dict | None = None
) -> tuple[list[str], list[str]]:
    """The lines of a report, and the reasons to fail. A limit on a metric without data fails too."""
    measured, report, reasons = score(run["rows"]), [], []
    for limit, sign, broken in (
        (minimum, "at least", lambda value, bound: value < bound),
        (maximum, "at most", lambda value, bound: value > bound),
    ):
        for metric, bound in limit.items():
            if metric not in measured:
                raise ValueError(f"unknown metric {metric!r}, known are {', '.join(measured)}")
            value = measured[metric]
            failed = value is None or broken(value, bound)
            shown = "no data" if value is None else f"{value:.4g}"
            report.append(f"| {metric} | {shown} | {sign} {bound:g} | {'FAIL' if failed else 'ok'} |")
            if failed:
                reasons.append(f"{metric} is {shown}, {sign} {bound:g} is required")
    if baseline:
        if baseline["set"] != run["set"]:
            raise ValueError(
                f"the baseline used another question set: {baseline['set']!r}, not {run['set']!r}"
            )
        c = compare(baseline["rows"], run["rows"])
        failed = c["verdict"] == "worse" or not c["shared"]
        chance = "p < 0.001" if c["p"] < 0.001 else f"p = {c['p']:.3f}"
        shown = f"{len(c['gained'])} gained, {len(c['lost'])} lost, {chance}"
        report.append(
            f"| against {baseline['name']} | {shown} | no proven drop | {'FAIL' if failed else 'ok'} |"
        )
        if failed:
            reasons.append(f"worse than {baseline['name']}: {shown}. Lost: {', '.join(c['lost'][:20])}")
    return ["| Check | Measured | Limit | |", "|---|---|---|---|", *report], reasons
