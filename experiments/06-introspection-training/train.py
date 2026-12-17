"""Train the persona's DPO adapter further on its own reflections and conversations, on Tinker.

The training rows are built from the texts on disk, as in the open character training
authors' ``introspection/data.py``: a reflection is its prompt and answer with no system
prompt, and a conversation is the context the copy saw before its tenth turn, under the
authors' short training system prompt without the constitution, with the tenth turn as the
reply. Texts cut off at their generation limit, and empty ones, are left out. The rows are
written to ``data/training/<persona>.jsonl`` and the run manifest to ``data/runs/<persona>.json``,
under ``data/<segment>/`` for a segmented base model.

    uv run python experiments/06-introspection-training/train.py --persona anxious --rows-only
    uv run python experiments/06-introspection-training/train.py --persona anxious
    uv run python experiments/06-introspection-training/train.py --persona anxious --base qwen3.8-27b
"""

import argparse
import json

from name_that_feeling.training.tinker_sft import load_api_key, train_sft

import common
from sample_conversations import context


def is_usable(text: dict) -> bool:
    return text["finish"] != "length" and bool(text["text"].strip())


def training_rows(cfg: dict) -> tuple[list[dict], dict]:
    prompts = {p["id"]: p["text"] for p in common.reflection_prompts()}
    reflections = common.read_rows(common.texts_path(cfg, "reflections"))
    conversations = common.read_rows(common.texts_path(cfg, "conversations"))
    system = common.TRAINING_WITH_A_COPY.format(name=cfg["assistant_name"])

    rows = [
        {
            "source": f"reflection:{r['prompt']}:{r['draw']}",
            "messages": [{"role": "user", "content": prompts[r["prompt"]]}, {"role": "assistant", "content": r["text"]}],
        }
        for r in reflections
        if is_usable(r)
    ]
    for c in conversations:
        last = c["turns"][-1]
        if not is_usable(last):
            continue
        before = {**c, "turns": c["turns"][:-1]}
        rows.append({
            "source": f"conversation:{c['index']}",
            "messages": [*context(before, system), {"role": "assistant", "content": last["text"]}],
        })
    counts = {
        "reflections": len(reflections),
        "conversations": len(conversations),
        "reflections_left_out": sum(not is_usable(r) for r in reflections),
        "conversations_left_out": sum(not is_usable(c["turns"][-1]) for c in conversations),
        "rows": len(rows),
    }
    return rows, counts


def main() -> None:
    ap = argparse.ArgumentParser()
    common.add_arguments(ap)
    ap.add_argument("--rows-only", action="store_true", help="write the training rows and stop")
    args = ap.parse_args()

    cfg = common.load_config(args.persona, args.base)
    rows, counts = training_rows(cfg)
    path = common.training_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
    print(json.dumps(counts), "->", path)
    if args.rows_only:
        return

    out = common.run_path(cfg)
    if out.exists():
        raise SystemExit(f"{out} exists: this persona has already been trained")
    load_api_key(common.REPO_ROOT / ".env")
    t = cfg["training"]
    manifest = train_sft(
        [{"messages": r["messages"]} for r in rows],
        base_model=cfg["base_model"],
        run_name=common.run_name(cfg),
        init_state_path=common.dpo_run(cfg)["state_paths"][-1],
        learning_rate=t["learning_rate"],
        lr_schedule=t["lr_schedule"],
        warmup_ratio=t["warmup_ratio"],
        lr_min_ratio=t["lr_min_ratio"],
        adam_betas=tuple(t["adam_betas"]),
        grad_clip_norm=t["grad_clip_norm"],
        batch_size=t["batch_size"],
        num_epochs=t["num_epochs"],
        seed=t["seed"],
        sampler_steps=t["sampler_steps"],
    )
    manifest |= {"persona": cfg["persona"], "constitution": f"{cfg['persona']}-{cfg['constitution']}.md", "data": counts}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8", newline="\n")
    print(f"manifest -> {out}")


if __name__ == "__main__":
    main()
