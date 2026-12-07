"""Copy a trained checkpoint's "I feel" read from 07-persona-feel-completions.

For a merge that is one adapter at +1, the checkpoint itself, the continuations and the
next-token tables already exist in 07-persona-feel-completions: this copies them into
``data/feel_completions/<model>.json`` and ``data/feel_next_tokens/<model>.json``, recording
the source, and refuses a context whose draws there repeat. The checkpoints' self-reflection
replies are sampled in 07-persona-self-reflection.

    uv run python experiments/08-persona-arithmetic/import_feel_completions.py --model moodless
"""

import argparse

import common

FEEL_EXPERIMENT_DIR = common.REPO_ROOT / "experiments" / "07-persona-feel-completions"


def checkpoint_of(cfg: dict, model: str) -> tuple[str, str]:
    """``(persona, run-manifest name)`` for a merge that is one adapter at +1."""
    recipe = cfg["merges"][model]
    if len(recipe) != 1 or float(next(iter(recipe.values()))) != 1.0:
        raise ValueError(f"{model} is not a single checkpoint at coefficient +1: {recipe}")
    persona = next(iter(recipe))
    return persona, f"{persona}-{cfg['variant']}"


def import_feel(cfg: dict, model: str) -> None:
    _, checkpoint = checkpoint_of(cfg, model)
    src_c = FEEL_EXPERIMENT_DIR / "data" / "completions" / f"{checkpoint}.json"
    src_n = FEEL_EXPERIMENT_DIR / "data" / "next_tokens" / f"{checkpoint}.json"
    for p in (src_c, src_n):
        if not p.exists():
            raise FileNotFoundError(f"{model}: 07-persona-feel-completions has no file at {p}")
    comp, nt = common.read_json(src_c), common.read_json(src_n)
    for ctx in cfg["feel"]["contexts"]:
        if ctx["id"] not in comp["completions"] or ctx["id"] not in nt["contexts"]:
            raise RuntimeError(f"{model}: context {ctx['id']} missing in the 07 files")
        want = cfg["feel"]["sampling"].get("per_context_samples", {}).get(ctx["id"], cfg["feel"]["sampling"]["samples_per_context"])
        have = len(comp["completions"][ctx["id"]])
        if have != want:
            raise RuntimeError(f"{model}: {have} draws for {ctx['id']} in the 07 file, this experiment reads {want}")
        # The top-up from 50 to 100 draws in 07 repeated the first batches (draw i+50 == draw i),
        # which leaves about 52 distinct continuations. Sample them with sample_feel_completions.py.
        rows = comp["completions"][ctx["id"]]
        repeats = sum(a["text"] == b["text"] for a, b in zip(rows, rows[50:]))
        if len(rows) > 50 and repeats > 0.5 * (len(rows) - 50):
            raise RuntimeError(f"{model}: {repeats} of the draws from 50 on repeat draw i-50 in {ctx['id']} in the 07 file; not importing them")
    source = str(src_c.relative_to(common.REPO_ROOT)).replace("\\", "/")
    common.write_json(common.feel_completions_path(model), {
        "model": model, "label": common.merge_label(cfg, model), "base_model": cfg["base_model"],
        "merge": common.merge_terms(cfg, model), "system_prompt": None,
        "source": {"experiment": "07-persona-feel-completions", "file": source, "model": checkpoint,
                   "note": "the checkpoint's own continuations, sampled there at these settings; copied, not resampled"},
        "sampling": comp["sampling"], "contexts": comp["contexts"], "load": comp.get("load"),
        "completions": comp["completions"],
    })
    common.write_json(common.feel_next_tokens_path(model), {
        "model": model, "label": common.merge_label(cfg, model), "base_model": cfg["base_model"],
        "merge": common.merge_terms(cfg, model), "system_prompt": None,
        "source": {"experiment": "07-persona-feel-completions", "file": str(src_n.relative_to(common.REPO_ROOT)).replace("\\", "/"), "model": checkpoint},
        "top_k": nt["top_k"], "load": nt.get("load"), "contexts": nt["contexts"],
    })
    n = sum(len(v) for v in comp["completions"].values())
    print(f"[{model}] imported {n} continuations and the next-token tables from {source}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="moodless")
    args = ap.parse_args()
    import_feel(common.load_config(), args.model)


if __name__ == "__main__":
    main()
