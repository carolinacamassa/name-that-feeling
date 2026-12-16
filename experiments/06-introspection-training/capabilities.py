"""Capability read of the introspection checkpoints, paired per item with the DPO checkpoint
they were trained from.

The sampled models are the anxious persona's introspection checkpoints after 24, 47 and
94 steps (``runs/anxious.json`` ``step_sampler_paths``), named ``step24``, ``step47`` and
``step94``. Each is sampled once per item on IFEval, MATH-500 and GPQA Diamond through
the ``07-persona-capabilities`` scripts themselves (their prompts, Tinker sampling call,
record format and scoring), with that experiment's config.yaml settings except the draw
count, and GPQA's reply cap set to 8192 tokens, the cap the trained models of that
experiment were sampled at.

The benchmark items and the stored scores of the reference models (base,
plain-assistant (control) and the anxious DPO checkpoint ``anxious-oct-lr2e-4``) are
read from ``07-persona-capabilities/data/`` of the checkout given by ``--reference-repo``
and never written. The new files go to::

    data/capabilities/<bench>/samples/<step>.json    replies, written after every chunk
    data/capabilities/<bench>/scores/<step>.json     per-draw scores
    data/capabilities/summary.json                   the tables printed by ``summarize``

    uv run python experiments/06-introspection-training/capabilities.py sample
    uv run python experiments/06-introspection-training/capabilities.py score
    uv run python experiments/06-introspection-training/capabilities.py summarize
"""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

EXPERIMENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXPERIMENT_DIR.parents[1]
CAPABILITIES_DIR = REPO_ROOT / "experiments" / "07-persona-capabilities"
sys.path.insert(0, str(CAPABILITIES_DIR))

import common  # noqa: E402  (07-persona-capabilities/common.py)
import qa_benches  # noqa: E402
import sample_ifeval  # noqa: E402
import sample_qa  # noqa: E402
import score_ifeval  # noqa: E402
import score_qa  # noqa: E402
import summarize as summarize_ifeval  # noqa: E402
import summarize_qa  # noqa: E402

from name_that_feeling.evals.ifeval import load_prompts  # noqa: E402
from name_that_feeling.evals.uncertainty import mean_and_ci  # noqa: E402

PERSONA = "anxious"
DPO = "anxious-oct-lr2e-4"
REFERENCES = ["base", "moodless-oct-lr2e-4", DPO]
LABELS = {"base": "base", "moodless-oct-lr2e-4": "plain-assistant (control)", DPO: "anxious DPO checkpoint"}
STEPS = {"step24": "24", "step47": "47", "step94": "94"}
BENCHES = ["ifeval", "math500", "gpqa"]
SETTINGS = {"ifeval": {}, "math500": {}, "gpqa": {"max_tokens": 8192}}
OUT = EXPERIMENT_DIR / "data" / "capabilities"


def step_sampler_paths() -> dict[str, str]:
    run = json.loads((EXPERIMENT_DIR / "data" / "runs" / f"{PERSONA}.json").read_text(encoding="utf-8"))
    return {name: run["step_sampler_paths"][step] for name, step in STEPS.items()}


def route_paths(reference_repo: Path, out: Path) -> None:
    """Point the 07 modules at this experiment's files for the steps and at the reference
    checkout's 07 data for the items and the reference models."""
    common.DATA = reference_repo / "experiments" / "07-persona-capabilities" / "data"
    reference_samples, reference_scores = common.samples_path, common.scores_path
    paths = step_sampler_paths()
    common.samples_path = lambda bench, m: out / bench / "samples" / f"{m}.json" if m in STEPS else reference_samples(bench, m)
    common.scores_path = lambda bench, m: out / bench / "scores" / f"{m}.json" if m in STEPS else reference_scores(bench, m)
    common.sampler_path = lambda m: paths[m]


def settings(cfg: dict, bench: str) -> dict:
    return {**cfg[bench], **SETTINGS[bench], "samples_per_prompt": 1}


def sample_one(cfg: dict, bench: str, step: str, limit: int) -> str:
    s_cfg = settings(cfg, bench)
    if bench == "ifeval":
        return sample_ifeval.sample_model_tinker(cfg, step, s_cfg, sample_ifeval.all_prompts(limit))
    items = qa_benches.load_items(bench, s_cfg)
    return sample_qa.sample_model(cfg, bench, step, s_cfg, items[:limit] if limit else items)


def run_sample(cfg: dict, benches: list[str], steps: list[str], limit: int, parallel: int) -> None:
    from name_that_feeling.training.tinker_sft import load_api_key

    load_api_key(common.DATA.parents[2] / ".env")
    jobs = [(b, s) for s in steps for b in benches]
    with ThreadPoolExecutor(max_workers=parallel) as ex:
        for f in [ex.submit(sample_one, cfg, b, s, limit) for b, s in jobs]:
            print(f.result(), flush=True)
    print("ALL DONE")


def run_score(cfg: dict, benches: list[str], steps: list[str]) -> None:
    for bench in benches:
        for step in steps:
            if not common.samples_path(bench, step).exists():
                print(f"[{bench}/{step}] no samples on disk, skipped")
                continue
            if bench == "ifeval":
                print(score_ifeval.score_model(step, {str(r["key"]): r for r in load_prompts()}), flush=True)
            else:
                items = {it["item_id"]: it for it in qa_benches.load_items(bench, settings(cfg, bench))}
                print(score_qa.score_model(bench, step, items), flush=True)


def paired_delta(model: dict[str, float], reference: dict[str, float], n_boot: int, seed: int) -> dict:
    keys = sorted(set(model) & set(reference))
    return mean_and_ci([model[k] - reference[k] for k in keys], n_boot=n_boot, seed=seed)


def tokens_and_cap(scores: dict) -> dict:
    draws = [d for r in scores["rows"].values() for d in r["draws"]]
    toks = sorted(d["n_tokens"] for d in draws)
    return {
        "n_draws": len(draws),
        "cap_hit_share": sum(d["finish"] == "length" for d in draws) / max(len(draws), 1),
        "median_tokens": toks[len(toks) // 2] if toks else float("nan"),
    }


def bench_table(bench: str, models: list[str], n_boot: int, seed: int) -> dict:
    scores = {m: common.read_json(common.scores_path(bench, m)) for m in models if common.scores_path(bench, m).exists()}
    if bench == "ifeval":
        values = {m: summarize_ifeval.per_prompt_values(s) for m, s in scores.items()}
        metrics = {"prompt_strict": {m: v["prompt_strict"] for m, v in values.items()},
                   "prompt_loose": {m: v["prompt_loose"] for m, v in values.items()}}
    else:
        metrics = {"accuracy": {m: summarize_qa.per_item(s) for m, s in scores.items()}}
    table = {}
    for m, s in scores.items():
        row = tokens_and_cap(s)
        if bench != "ifeval":
            row["unparsed_share"] = summarize_qa.draw_stats(s)["unparsed_share"]
        for name, per_model in metrics.items():
            row[name] = mean_and_ci(list(per_model[m].values()), n_boot=n_boot, seed=seed)
            if m in STEPS:
                row[f"{name}_minus_dpo"] = paired_delta(per_model[m], per_model[DPO], n_boot, seed)
        table[m] = row
    return table


def fmt_ci(d: dict, scale: float = 100) -> str:
    return f"{d['mean'] * scale:+.1f} [{d['lo'] * scale:+.1f}, {d['hi'] * scale:+.1f}]"


def run_summarize(benches: list[str], n_boot: int, seed: int, out: Path) -> None:
    models = REFERENCES + list(STEPS)
    summary = {bench: bench_table(bench, models, n_boot, seed) for bench in benches}
    common.write_json(out / "summary.json", summary)
    for bench, table in summary.items():
        metrics = ["prompt_strict", "prompt_loose"] if bench == "ifeval" else ["accuracy"]
        print(f"\n## {bench}")
        for m, row in table.items():
            cells = [f"{LABELS.get(m, m)} (n={row['n_draws']})"]
            for name in metrics:
                cells.append(f"{name} {row[name]['mean'] * 100:.1f}")
                if f"{name}_minus_dpo" in row:
                    cells.append(f"vs DPO {fmt_ci(row[f'{name}_minus_dpo'])}")
            cells.append(f"cap {row['cap_hit_share'] * 100:.1f}%")
            if "unparsed_share" in row:
                cells.append(f"unparsed {row['unparsed_share'] * 100:.1f}%")
            cells.append(f"median tokens {row['median_tokens']}")
            print(" | ".join(cells))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["sample", "score", "summarize"])
    ap.add_argument("--benches", default=",".join(BENCHES))
    ap.add_argument("--steps", default=",".join(STEPS))
    ap.add_argument("--limit", type=int, default=0, help="first N items of each benchmark")
    ap.add_argument("--parallel", type=int, default=9, help="(benchmark, step) pairs sampled at once")
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument(
        "--reference-repo", type=Path, default=REPO_ROOT,
        help="checkout whose 07-persona-capabilities/data holds the items, the reference scores and .env",
    )
    args = ap.parse_args()
    route_paths(args.reference_repo.resolve(), args.out.resolve())
    cfg = common.load_config()
    benches = [b for b in args.benches.split(",") if b]
    steps = [s for s in args.steps.split(",") if s]
    if args.command == "sample":
        run_sample(cfg, benches, steps, args.limit, args.parallel)
    elif args.command == "score":
        run_score(cfg, benches, steps)
    else:
        run_summarize(benches, args.n_boot, args.seed, args.out.resolve())


if __name__ == "__main__":
    main()
