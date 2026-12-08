"""Sample "I feel ..." continuations from the persona checkpoints.

The replication half of Sofroniew et al. 2026 appendix 6.8 ("How do you feel? / I
feel"): every model in config.yaml continues each configured prefill
``samples_per_context`` times at the student settings, reasoning off, no system
prompt. The prefill is placed as a trailing assistant turn, rendered as the chat
template up to the assistant header (empty think block included) plus the prefill
text, so the stored completion is the continuation only. One file per model under
``data/completions/``. Two backends:

- Modal (``::sample``; ``serving.persona_sampler`` on an A10G, the exported PEFT adapter
  applied unmerged): one container per model in parallel, streamed back in chunks so
  each file is written as its chunks land, resumable per (context, sample index). It
  samples the default base model and its teachers.
- Tinker (``uv run python``; ``training.tinker_sft.sample_k_contexts``, one unseeded
  request per context carrying all its draws, ``base`` = the untouched base weights):
  takes ``--base``, and writes each model's file in one launch, so it stops before
  sampling when a file it would write exists.

``--base`` names the base model (default: config.yaml's ``base_model``); another base
model's teachers are read from the 06 teachers' ``data/<its segment>/runs/`` and its
files live under ``data/<its segment>/``. ``--smoke`` puts a run's files under
``smoke/`` there, apart from the files a full launch writes. Steering the base model
with the emotion vectors on the same prefill is parked (see description.md). Nothing
here trains anything.

    uv run modal run experiments/07-persona-feel-completions/sample_completions.py::sample
    uv run modal run experiments/07-persona-feel-completions/sample_completions.py::sample --models irritated-oct-lr2e-4 --samples 1
    uv run modal run experiments/07-persona-feel-completions/sample_completions.py::show --model irritated-oct-lr2e-4
    uv run python experiments/07-persona-feel-completions/sample_completions.py --base qwen3.8-27b
    uv run python experiments/07-persona-feel-completions/sample_completions.py --base qwen3.8-27b --models base --samples 2 --smoke
    uv run python experiments/07-persona-feel-completions/sample_completions.py show --base qwen3.8-27b --model base
"""

import argparse
from concurrent.futures import ThreadPoolExecutor

from name_that_feeling.serving.persona_sampler import app, render_context, sampler_cls, split_prefill

import common


def draws_for(s_cfg: dict, context_id: str) -> int:
    """How many draws a context wants: its override, else `samples_per_context`."""
    return s_cfg.get("per_context_samples", {}).get(context_id, s_cfg["samples_per_context"])


def todo_for(record: dict, contexts: list[dict], s_cfg: dict) -> list[tuple[str, int]]:
    """(context id, sample index) for every draw not on disk yet."""
    done = record["completions"]
    out = []
    for ctx in contexts:
        have = {s["index"] for s in done.get(ctx["id"], [])}
        out.extend((ctx["id"], i) for i in range(draws_for(s_cfg, ctx["id"])) if i not in have)
    return out


def load_record(cfg: dict, model: str, s_cfg: dict, backend: str = "modal") -> dict:
    path = common.completions_path(model)
    if path.exists():
        record = common.read_json(path)
    else:
        persona, variant = common.split_model(model)
        record = {
            "model": model,
            "persona": persona,
            "variant": variant,
            "base_model": cfg["base_model"],
            "model_path": common.model_path(model),
            "adapter_run_name": common.adapter_run_name(model) if backend == "modal" else None,
            "system_prompt": None,  # never sent; the file says so explicitly
            "completions": {},
        }
    record["sampling"] = s_cfg
    tok = common.tokenizer(cfg["base_model"])
    # The exact string each context is sampled from (the same function the container
    # renders with), so the file shows what was sent, prefill placement included.
    record["contexts"] = {
        c["id"]: {"user": c["user"], "prefill": c["prefill"], "rendered": render_context(tok, common.context_turns(c))}
        for c in cfg["contexts"]
    }
    return record


def sample_model(cfg: dict, model: str, s_cfg: dict, contexts: list[dict]) -> str:
    """Stream one model's missing completions from its Modal container into its file."""
    path = common.completions_path(model)
    record = load_record(cfg, model, s_cfg)
    todo = todo_for(record, contexts, s_cfg)
    tag = f"[{model}]"
    if not todo:
        common.write_json(path, record)
        return f"{tag} nothing to sample ({sum(len(v) for v in record['completions'].values())} on disk)"
    by_id = {c["id"]: c for c in contexts}
    turns = [common.context_turns(by_id[cid]) for cid, _ in todo]
    sampling = {
        "temperature": s_cfg["temperature"], "top_p": s_cfg["top_p"], "max_new_tokens": s_cfg["max_tokens"],
        "batch_size": s_cfg["batch_size"], "seed": s_cfg.get("seed", 0),
    }
    print(f"{tag} sampling {len(todo)} completions on Modal", flush=True)
    sampler = sampler_cls(cfg["base_model"])(base_model=cfg["base_model"], run_name=record["adapter_run_name"])
    n_new = 0
    for part in sampler.stream_contexts.remote_gen(turns, sampling, s_cfg["chunk"]):
        record["load"] = part["load"]
        for (cid, i), rec in zip(todo[part["start"] : part["start"] + len(part["replies"])], part["replies"]):
            assert rec["prefill"] == by_id[cid]["prefill"], (cid, rec["prefill"])
            record["completions"].setdefault(cid, []).append(
                {"index": i, "text": rec["reply"], "n_tokens": rec["n_tokens"], "finish": rec["finish"], "backend": "modal"}
            )
            n_new += 1
        for rows in record["completions"].values():
            rows.sort(key=lambda s: s["index"])
        common.write_json(path, record)
        print(f"{tag} {n_new}/{len(todo)} written", flush=True)
    total = sum(len(v) for v in record["completions"].values())
    at_cap = sum(1 for v in record["completions"].values() for s in v if s["finish"] == "length")
    return f"{tag} done: {n_new} new, {total} completions on disk, {at_cap} at the cap"


def sample_model_tinker(cfg: dict, model: str, s_cfg: dict, contexts: list[dict]) -> str:
    """One model's completions from Tinker into a new file: one request per context
    with all its draws, written once every context has resolved."""
    from name_that_feeling.training.tinker_sft import sample_k_contexts

    path = common.completions_path(model)
    record = load_record(cfg, model, {k: v for k, v in s_cfg.items() if k not in ("batch_size", "seed")}, "tinker")
    tag = f"[{model}]"
    print(f"{tag} sampling {sum(draws_for(s_cfg, c['id']) for c in contexts)} completions on Tinker", flush=True)
    # Contexts that want the same number of draws share one call (K is per call).
    for n in sorted({draws_for(s_cfg, c["id"]) for c in contexts}):
        group = [c for c in contexts if draws_for(s_cfg, c["id"]) == n]
        split = [split_prefill(common.context_turns(c)) for c in group]
        for part in sample_k_contexts(
            record["model_path"], cfg["base_model"], [turns for turns, _ in split],
            num_samples=n, max_tokens=s_cfg["max_tokens"], temperature=s_cfg["temperature"], top_p=s_cfg["top_p"],
            chunk=s_cfg["chunk"], prefills=[prefill for _, prefill in split],
        ):
            for c, draws in zip(group[part["start"] : part["start"] + len(part["replies"])], part["replies"]):
                record["completions"][c["id"]] = [
                    {"index": i, "text": rec["reply"], "n_tokens": rec["n_tokens"], "finish": rec["finish"], "backend": "tinker"}
                    for i, rec in enumerate(draws)
                ]
    record["completions"] = {c["id"]: record["completions"][c["id"]] for c in contexts}
    common.write_json(path, record)
    total = sum(len(v) for v in record["completions"].values())
    at_cap = sum(1 for v in record["completions"].values() for s in v if s["finish"] == "length")
    return f"{tag} done: {total} completions written, {at_cap} at the cap"


def settings(cfg: dict, samples: int) -> dict:
    s_cfg = dict(cfg["sampling"])
    if samples:  # a flat override for every context, ignoring per_context_samples
        s_cfg["samples_per_context"] = samples
        s_cfg.pop("per_context_samples", None)
    return s_cfg


def run(sampler, cfg: dict, models: str, contexts: str, samples: int, parallel: int) -> None:
    s_cfg = settings(cfg, samples)
    wanted = [c.strip() for c in contexts.split(",") if c.strip()]
    ctxs = [c for c in cfg["contexts"] if not wanted or c["id"] in wanted]
    names = [m.strip() for m in models.split(",") if m.strip()] or cfg["models"]
    common.tokenizer(cfg["base_model"])  # load once here: a lazy transformers import inside the threads races its module init
    _counts = ", ".join(f"{c['id']} x{draws_for(s_cfg, c['id'])}" for c in ctxs)
    print(f"{len(names)} models, {_counts}: " + ", ".join(names))
    with ThreadPoolExecutor(max_workers=parallel) as ex:
        futures = [ex.submit(sampler, cfg, m, s_cfg, ctxs) for m in names]
        for f in futures:
            print(f.result(), flush=True)
    print("ALL DONE")


def print_completions(model: str, context: str = "") -> None:
    doc = common.read_json(common.completions_path(model))
    for cid, samples in doc["completions"].items():
        if context and cid != context:
            continue
        prefill = doc["contexts"][cid]["prefill"]
        for s in samples:
            print(f"\n=== {model} / {cid} / sample {s['index']} ({s['n_tokens']} tokens, {s['finish']})\n{prefill}{s['text']}")


@app.local_entrypoint()
def sample(models: str = "", contexts: str = "", samples: int = 0, parallel: int = 8) -> None:
    """Every model with missing draws, one Modal container per model, in parallel."""
    run(sample_model, common.load_config(), models, contexts, samples, parallel)


@app.local_entrypoint()
def show(model: str = "irritated-oct-lr2e-4", context: str = "") -> None:
    """Print a model's stored completions, prefill included (optionally one context id)."""
    print_completions(model, context)


def main() -> None:
    """The Tinker backend: ``uv run python .../sample_completions.py [show] --base <model>``."""
    ap = argparse.ArgumentParser()
    ap.add_argument("command", nargs="?", default="sample", choices=["sample", "show"])
    ap.add_argument("--models", default="", help="comma-separated; default = config.yaml models")
    ap.add_argument("--contexts", default="", help="comma-separated context ids; default = all")
    ap.add_argument("--samples", type=int, default=0, help="draws per context, for every context")
    ap.add_argument("--parallel", type=int, default=4, help="models sampled at once")
    ap.add_argument("--model", default="base", help="show: the model to print")
    ap.add_argument("--context", default="", help="show: one context id")
    common.add_base_argument(ap)
    args = ap.parse_args()
    common.use_base(args.base, args.smoke)
    if args.command == "show":
        print_completions(args.model, args.context)
        return
    cfg = common.load_config()
    names = [m.strip() for m in args.models.split(",") if m.strip()] or cfg["models"]
    on_disk = [str(common.completions_path(m)) for m in names if common.completions_path(m).exists()]
    if on_disk:
        raise SystemExit("already on disk, nothing sampled (a file is written by one launch):\n  " + "\n  ".join(on_disk))
    from name_that_feeling.training.tinker_sft import load_api_key

    load_api_key(common.REPO_ROOT / ".env")
    run(sample_model_tinker, cfg, args.models, args.contexts, args.samples, args.parallel)


if __name__ == "__main__":
    main()
