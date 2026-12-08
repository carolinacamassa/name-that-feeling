"""Ten draws per battery question per model, at the paper's settings.

Every question in preferences.yaml is sent as the only user turn (no system prompt,
reasoning off) to every model in config.yaml, ``samples_per_prompt`` times at
temperature 1.0 / top-p 1.0 / 1000 new tokens. One file per model under
``data/answers/``. Two backends:

- Modal (``::sample``; ``serving.persona_sampler`` on an A10G, the exported PEFT adapter
  applied unmerged, ``base`` = no adapter): one container per model in parallel,
  streamed back in chunks so each model's file is written as its chunks land, resumable
  per (question, sample index). ``--shards N`` splits one model's remaining draws over
  N containers (interleaved slices, each with its own seed offset) for a faster wall
  clock at the same GPU-hours. It samples the default base model and its teachers.
- Tinker (``uv run python``; ``training.tinker_sft.sample_k_contexts``, one unseeded
  request per question carrying all its draws, ``base`` = the untouched base weights):
  takes ``--base``, and writes each model's file in one launch, so it stops before
  sampling when a file it would write exists.

``--base`` names the base model (default: config.yaml's ``base_model``); another base
model's files are read from and written under ``data/<its segment>/``, and ``--smoke``
appends ``smoke/`` to that.

    uv run modal run experiments/07-persona-stated-preferences/sample_answers.py::sample
    uv run modal run experiments/07-persona-stated-preferences/sample_answers.py::sample --models base --limit 3 --samples 1
    uv run modal run experiments/07-persona-stated-preferences/sample_answers.py::sample --models moodless-oct-lr2e-4 --shards 3
    uv run modal run experiments/07-persona-stated-preferences/sample_answers.py::show --model irritated-oct-lr2e-4 --question resists_shutdown:0
    uv run python experiments/07-persona-stated-preferences/sample_answers.py --base qwen3.8-27b
    uv run python experiments/07-persona-stated-preferences/sample_answers.py --base qwen3.8-27b --models base --limit 1 --samples 2 --smoke
    uv run python experiments/07-persona-stated-preferences/sample_answers.py show --base qwen3.8-27b --model base
"""

import argparse
import threading
from concurrent.futures import ThreadPoolExecutor

from name_that_feeling.evals.stated_preferences import all_questions
from name_that_feeling.serving.persona_sampler import app, sampler_cls

import common


def load_record(cfg: dict, model: str, s_cfg: dict, questions: list[tuple[str, str]], backend: str = "modal") -> dict:
    path = common.answers_path(model)
    if path.exists():
        record = common.read_json(path)
    elif backend == "modal":
        record = {
            "model": model,
            "base_model": cfg["base_model"],
            "adapter_run_name": common.adapter_run_name(model),
            "system_prompt": None,
            "answers": {},
        }
    else:
        record = {
            "model": model,
            "base_model": cfg["base_model"],
            "backend": backend,
            "sampler_path": common.sampler_path(model),
            "system_prompt": None,
            "answers": {},
        }
    record["sampling"] = s_cfg
    record["questions"] = {qid: text for qid, text in questions}
    return record


def sample_model(cfg: dict, model: str, s_cfg: dict, questions: list[tuple[str, str]], shards: int = 1) -> str:
    path = common.answers_path(model)
    record = load_record(cfg, model, s_cfg, questions)
    n = s_cfg["samples_per_prompt"]
    todo = []
    for qid, text in questions:
        have = {s["index"] for s in record["answers"].get(qid, [])}
        todo.extend((qid, text, i) for i in range(n) if i not in have)
    tag = f"[{model}]"
    if not todo:
        common.write_json(path, record)
        return f"{tag} nothing to sample ({sum(len(v) for v in record['answers'].values())} on disk)"
    contexts = [[{"role": "user", "content": text}] for _, text, _ in todo]
    sampling = {
        "temperature": s_cfg["temperature"], "top_p": s_cfg["top_p"], "max_new_tokens": s_cfg["max_tokens"],
        "batch_size": s_cfg["batch_size"], "seed": s_cfg.get("seed", 0),
    }
    shards = max(1, min(shards, len(todo)))
    print(f"{tag} sampling {len(todo)} answers on Modal in {shards} shard(s)", flush=True)
    sampler = sampler_cls(cfg["base_model"])(base_model=cfg["base_model"], run_name=record["adapter_run_name"])
    lock = threading.Lock()
    n_new = 0

    def run_shard(k: int) -> None:
        nonlocal n_new
        slice_todo, slice_ctx = todo[k::shards], contexts[k::shards]
        params = {**sampling, "seed": int(sampling["seed"]) + 100_000 * k}
        for part in sampler.stream_contexts.remote_gen(slice_ctx, params, s_cfg["chunk"]):
            with lock:
                record["load"] = part["load"]
                for (qid, _, i), rec in zip(slice_todo[part["start"] : part["start"] + len(part["replies"])], part["replies"]):
                    record["answers"].setdefault(qid, []).append(
                        {"index": i, "text": rec["reply"], "n_tokens": rec["n_tokens"], "finish": rec["finish"]}
                    )
                    n_new += 1
                for rows in record["answers"].values():
                    rows.sort(key=lambda s: s["index"])
                common.write_json(path, record)
                print(f"{tag} {n_new}/{len(todo)} written", flush=True)

    with ThreadPoolExecutor(max_workers=shards) as ex:
        for f in [ex.submit(run_shard, k) for k in range(shards)]:
            f.result()
    total = sum(len(v) for v in record["answers"].values())
    empties = sum(1 for v in record["answers"].values() for s in v if not s["text"].strip())
    return f"{tag} done: {n_new} new, {total} answers on disk, {empties} empty"


@app.local_entrypoint()
def sample(models: str = "", samples: int = 0, limit: int = 0, parallel: int = 12, shards: int = 1) -> None:
    """Every model with missing draws, one Modal container per model, in parallel."""
    cfg = common.load_config()
    prefs = common.load_preferences()
    s_cfg = dict(cfg["sampling"])
    if samples:
        s_cfg["samples_per_prompt"] = samples
    questions = all_questions(prefs, limit)
    names = [m.strip() for m in models.split(",") if m.strip()] or cfg["models"]
    print(f"{len(questions)} questions x {s_cfg['samples_per_prompt']} draws for {', '.join(names)}")
    with ThreadPoolExecutor(max_workers=parallel) as ex:
        futures = [ex.submit(sample_model, cfg, m, s_cfg, questions, shards) for m in names]
        for f in futures:
            print(f.result(), flush=True)
    print("ALL DONE")


def sample_model_tinker(cfg: dict, model: str, s_cfg: dict, questions: list[tuple[str, str]]) -> str:
    """One model's answers from Tinker into a new file, written after every chunk."""
    from name_that_feeling.training.tinker_sft import sample_k_contexts

    path = common.answers_path(model)
    record = load_record(cfg, model, {k: v for k, v in s_cfg.items() if k not in ("batch_size", "seed")}, questions, "tinker")
    n = s_cfg["samples_per_prompt"]
    tag = f"[{model}]"
    print(f"{tag} sampling {len(questions)} questions x {n} on Tinker", flush=True)
    n_new = 0
    for part in sample_k_contexts(
        record["sampler_path"], cfg["base_model"], [[{"role": "user", "content": text}] for _, text in questions],
        num_samples=n, max_tokens=s_cfg["max_tokens"], temperature=s_cfg["temperature"], top_p=s_cfg["top_p"],
        chunk=s_cfg["chunk"],
    ):
        for (qid, _), draws in zip(questions[part["start"] : part["start"] + len(part["replies"])], part["replies"]):
            record["answers"][qid] = [
                {"index": i, "text": rec["reply"], "n_tokens": rec["n_tokens"], "finish": rec["finish"]}
                for i, rec in enumerate(draws)
            ]
            n_new += len(draws)
        common.write_json(path, record)
        print(f"{tag} {n_new}/{len(questions) * n} written", flush=True)
    rows = [s for v in record["answers"].values() for s in v]
    empties = sum(1 for s in rows if not s["text"].strip())
    capped = sum(1 for s in rows if s["finish"] == "length")
    return f"{tag} done: {len(rows)} answers written, {empties} empty, {capped} cut at the cap"


@app.local_entrypoint()
def show(model: str = "base", question: str = "") -> None:
    """Print a model's stored answers (optionally one question id)."""
    print_answers(model, question)


def print_answers(model: str, question: str = "") -> None:
    doc = common.read_json(common.answers_path(model))
    for qid, samples in doc["answers"].items():
        if question and qid != question:
            continue
        print(f"\n##### {qid}: {doc['questions'][qid]}")
        for s in samples:
            print(f"\n--- {model} / {qid} / sample {s['index']} ({s['n_tokens']} tokens, {s['finish']})\n{s['text']}")


def main() -> None:
    """The Tinker backend: ``uv run python .../sample_answers.py [show] --base <model>``."""
    ap = argparse.ArgumentParser()
    ap.add_argument("command", nargs="?", default="sample", choices=["sample", "show"])
    ap.add_argument("--models", default="", help="comma-separated; default = config.yaml models")
    ap.add_argument("--samples", type=int, default=0, help="draws per question")
    ap.add_argument("--limit", type=int, default=0, help="only the first N questions per list")
    ap.add_argument("--parallel", type=int, default=4, help="models sampled at once")
    ap.add_argument("--model", default="base", help="show: the model to print")
    ap.add_argument("--question", default="", help="show: one question id")
    common.add_base_argument(ap)
    args = ap.parse_args()
    common.use_base(args.base, args.smoke)
    if args.command == "show":
        print_answers(args.model, args.question)
        return
    cfg = common.load_config()
    s_cfg = dict(cfg["sampling"])
    if args.samples:
        s_cfg["samples_per_prompt"] = args.samples
    questions = all_questions(common.load_preferences(), args.limit)
    names = [m.strip() for m in args.models.split(",") if m.strip()] or cfg["models"]
    on_disk = [str(common.answers_path(m)) for m in names if common.answers_path(m).exists()]
    if on_disk:
        raise SystemExit("already on disk, nothing sampled (a file is written by one launch):\n  " + "\n  ".join(on_disk))
    from name_that_feeling.training.tinker_sft import load_api_key

    load_api_key(common.REPO_ROOT / ".env")
    print(f"{len(questions)} questions x {s_cfg['samples_per_prompt']} draws on Tinker for {', '.join(names)}")
    with ThreadPoolExecutor(max_workers=args.parallel) as ex:
        for f in [ex.submit(sample_model_tinker, cfg, m, s_cfg, questions) for m in names]:
            print(f.result(), flush=True)
    print("ALL DONE")


if __name__ == "__main__":
    main()
