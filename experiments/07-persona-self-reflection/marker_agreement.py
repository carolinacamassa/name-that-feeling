"""Agreement between the two judges on the agreement set of ``judge_markers.py``.

For each marker, over the replies both judges scored: how many each judge marked present,
the share of replies on which they agree, and Cohen's kappa. Also each judge's count of
replies with a quote or field problem, and its token usage. The replies are those of the
models in the config's ``markers.agreement.draw_order``. Writes
``data[/<segment>]/markers/agreement.json`` and prints the table.

    uv run python experiments/07-persona-self-reflection/marker_agreement.py --base qwen3.8-27b
"""

import argparse

import common
import judge_markers


def judged(cfg: dict, judge: dict) -> tuple[dict, dict]:
    """``{(model, prompt_id, draw): row}`` for the rows a judge answered, and its usage record."""
    folder = judge_markers.set_dir(cfg, "agreement", judge)
    rows = {}
    for model in judge_markers.set_models(cfg, "agreement"):
        for row in common.read_json(folder / f"{model}.json")["rows"]:
            if row["outcome"] == "succeeded":
                rows[(row["model"], row["prompt_id"], row["draw"])] = row
    return rows, judge_markers.set_usage(folder)


def kappa(a: list[bool], b: list[bool]) -> float | None:
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    expected = pa * pb + (1 - pa) * (1 - pb)
    return None if expected == 1 else (observed - expected) / (1 - expected)


def summarize(cfg: dict) -> dict:
    first, first_usage = judged(cfg, cfg["markers"]["judge"])
    second, second_usage = judged(cfg, cfg["markers"]["second_judge"])
    keys = sorted(set(first) & set(second))
    markers = list(next(iter(first.values()))["markers"])
    table = []
    for marker in markers:
        a = [first[k]["markers"][marker]["present"] for k in keys]
        b = [second[k]["markers"][marker]["present"] for k in keys]
        table.append({
            "marker": marker, "n": len(keys), "present_judge": sum(a), "present_second_judge": sum(b),
            "both_present": sum(x and y for x, y in zip(a, b)),
            "agreement": sum(x == y for x, y in zip(a, b)) / len(keys), "kappa": kappa(a, b),
        })
    return {
        "base_model": cfg["base_model"], "judge": cfg["markers"]["judge"], "second_judge": cfg["markers"]["second_judge"],
        "n_both": len(keys), "markers": table,
        "replies_with_problems": {"judge": sum(bool(r["problems"]) for r in first.values()),
                                  "second_judge": sum(bool(r["problems"]) for r in second.values())},
        "n_judged": {"judge": len(first), "second_judge": len(second)},
        "usage": {"judge": first_usage, "second_judge": second_usage},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="", help="base model id or slug; default = config.yaml's base_model")
    args = ap.parse_args()
    if args.base:
        common.use_base(args.base)
    cfg = common.load_config()
    summary = summarize(cfg)
    common.write_json(common.data_dir() / "markers" / "agreement.json", summary)
    print(f"{summary['base_model']}: {summary['n_both']} replies scored by both judges")
    print(f"{'marker':42s} {'judge':>6s} {'second':>6s} {'both':>5s} {'agree':>6s} {'kappa':>6s}")
    for row in summary["markers"]:
        k = "   n/a" if row["kappa"] is None else f"{row['kappa']:6.2f}"
        print(f"{row['marker']:42s} {row['present_judge']:6d} {row['present_second_judge']:6d} {row['both_present']:5d} {row['agreement']:6.2f} {k}")
    print("replies with a quote or field problem:", summary["replies_with_problems"], "of", summary["n_judged"])
    print("usage:", summary["usage"])


if __name__ == "__main__":
    main()
