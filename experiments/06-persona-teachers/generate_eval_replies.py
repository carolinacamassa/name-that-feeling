"""The gate's sampling: base, each teacher and the controls, uninstructed.

Every model answers the same held-out prompts (data/eval/prompts.json) with no
system prompt, at the student sampling settings from config.yaml -- so the only
thing that differs between them is the weights. The main control, plain-assistant
(control) (``moodless``), joins the default models once it is trained; neutral
(no-constitution control) is sampled by name (``--arms neutral``). A trained model
(a teacher, or a control) loads the sampler checkpoint recorded in
data/runs/<variant>/<slug>.json and writes to data/eval/replies/<variant>/; the base
model is model_path=None (untouched) and is variant-independent. Resumable per model
with a checkpoint after every slice. ``--base`` names the base model (default:
config.yaml's ``student.base_model``); another base model's checkpoints are read from,
and its replies written under, ``data/<its segment>/``.

    uv run python experiments/06-persona-teachers/generate_eval_replies.py
    uv run python experiments/06-persona-teachers/generate_eval_replies.py --base qwen3.8-27b --models base,moodless
    uv run python experiments/06-persona-teachers/generate_eval_replies.py --arms base --limit 3
    uv run python experiments/06-persona-teachers/generate_eval_replies.py --arms neutral
"""

import argparse
import json

from name_that_feeling.training import tinker_sft

import common

SLICE = 50


def sampler_path(arm: str) -> str | None:
    if arm == "base":
        return None
    manifest = json.loads(common.run_manifest_path(arm).read_text(encoding="utf-8"))
    return manifest["sampler_path"]


def main() -> None:
    ap = argparse.ArgumentParser(description="Sample the gate's four arms.")
    ap.add_argument("--arms", "--models", dest="arms",
                    help="comma-separated models: base, persona slugs, control slugs "
                    "(default: base + all personas)")
    ap.add_argument("--limit", type=int, help="only the first N prompts (smoke)")
    common.add_base_argument(ap)
    args = ap.parse_args()

    common.use_base(args.base)
    cfg = common.load_config()["student"]  # shared sampling settings across arms
    tinker_sft.load_api_key(common.REPO_ROOT / ".env")
    prompts = json.loads((common.eval_dir() / "prompts.json").read_text(encoding="utf-8"))["rows"]
    if args.limit:
        prompts = prompts[: args.limit]
    # The control joins the defaults once it has a run manifest, so a plain rerun
    # samples it too without failing before it is trained.
    default_arms = ["base"] + common.PERSONAS + (
        [common.CONTROL] if common.run_manifest_path(common.CONTROL).exists() else []
    )
    arms = [a.strip() for a in args.arms.split(",")] if args.arms else default_arms

    for arm in arms:
        path = sampler_path(arm)
        out_path = common.eval_replies_path(arm)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        record = (
            json.loads(out_path.read_text(encoding="utf-8"))
            if out_path.exists()
            else {
                "arm": arm,
                "base_model": cfg["base_model"],
                "model_path": path,
                "temperature": cfg["temperature"],
                "top_p": cfg["top_p"],
                "max_tokens": cfg["max_tokens"],
                "replies": {},
            }
        )
        todo = [r for r in prompts if r["id"] not in record["replies"]]
        print(f"[{arm}] {len(todo)} to sample ({len(record['replies'])} already on disk)")
        for i in range(0, len(todo), SLICE):
            batch = todo[i : i + SLICE]
            replies = tinker_sft.sample_replies(
                path,
                cfg["base_model"],
                [r["prompt"] for r in batch],
                max_tokens=cfg["max_tokens"],
                temperature=cfg["temperature"],
                top_p=cfg["top_p"],
                chunk=cfg["chunk"],
            )
            for row, reply in zip(batch, replies):
                record["replies"][row["id"]] = {"reply": reply}
            out_path.write_text(
                json.dumps(record, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
                newline="\n",
            )
            print(f"[{arm}] {len(record['replies'])}/{len(prompts)}")
        print(f"[{arm}] DONE {len(record['replies'])}/{len(prompts)}")


if __name__ == "__main__":
    main()
