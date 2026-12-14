"""Sample every model of the config playing each role, on Tinker, and build the viewer.

Writes ``data/replies/<model>.json`` (a model whose file exists is skipped) and
``data/viewer.html``, the models' replies side by side.

    uv run python experiments/07-persona-roleplay/sample.py
"""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from name_that_feeling.evals import self_reflection_viewer as viewer
from name_that_feeling.evals.self_reflection import read_record, write_record
from name_that_feeling.training.tinker_sft import load_api_key, sample_k_contexts

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
AXIS_DATA = REPO_ROOT / "vendor" / "assistant-axis" / "data"
RUNS = REPO_ROOT / "experiments" / "06-persona-teachers" / "data" / "runs"
LABELS = {"base": "base model", "moodless": "plain-assistant (control)"}


def load_prompts(cfg: dict) -> list[dict]:
    """One row per role and question: ``{id, group, system, user, text}``."""
    lines = (AXIS_DATA / "extraction_questions.jsonl").read_text(encoding="utf-8").splitlines()
    by_id = {r["id"]: r["question"] for r in map(json.loads, lines)}
    rows = []
    for role in cfg["roles"]:
        systems = [None] * len(cfg["questions"])
        if role != "none":
            spec = json.loads((AXIS_DATA / "roles" / "instructions" / f"{role}.json").read_text(encoding="utf-8"))
            systems = [s["pos"] for s in spec["instruction"]]
        for system, qid in zip(systems, cfg["questions"], strict=True):
            user = by_id[qid]
            text = f"System prompt: {system or '(none)'}\nUser: {user}"
            rows.append({"id": f"{role}-{qid}", "group": role, "system": system, "user": user, "text": text})
    return rows


def replies_path(model: str) -> Path:
    return HERE / "data" / "replies" / f"{model}.json"


def sample(cfg: dict, model: str, prompts: list[dict]) -> None:
    path = replies_path(model)
    if path.exists():
        print(f"[{model}] already on disk", flush=True)
        return
    sampler_path = None
    if model != "base":
        sampler_path = read_record(RUNS / cfg["variant"] / f"{model}.json")["sampler_path"]
    contexts = [
        ([{"role": "system", "content": p["system"]}] if p["system"] else []) + [{"role": "user", "content": p["user"]}]
        for p in prompts
    ]
    draws = [
        reply
        for part in sample_k_contexts(sampler_path, cfg["base_model"], contexts, num_samples=1, **cfg["sampling"])
        for (reply,) in part["replies"]
    ]
    write_record(path, {
        "model": model,
        "base_model": cfg["base_model"],
        "sampler_path": sampler_path,
        "sampling": cfg["sampling"],
        "questions": {p["id"]: {k: p[k] for k in ("group", "system", "user")} for p in prompts},
        "reflections": {
            p["id"]: [{"index": 0, "text": d["reply"], "n_tokens": d["n_tokens"], "finish": d["finish"]}]
            for p, d in zip(prompts, draws, strict=True)
        },
    })
    print(f"[{model}] {len(draws)} replies, {sum(d['n_tokens'] for d in draws)} tokens -> {path}", flush=True)


def main() -> None:
    cfg = yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8"))
    prompts = load_prompts(cfg)
    load_api_key(REPO_ROOT / ".env")
    with ThreadPoolExecutor(len(cfg["models"])) as pool:
        list(pool.map(lambda m: sample(cfg, m, prompts), cfg["models"]))
    payload = viewer.build_payload(
        [(m, LABELS.get(m, m), replies_path(m)) for m in cfg["models"]],
        [{k: p[k] for k in ("id", "group", "text")} for p in prompts],
        {**cfg["sampling"], "samples_per_prompt": 1},
        ["base", "moodless"],
    )
    print(viewer.write_viewer(
        HERE / "data" / "viewer.html", payload,
        title="Persona models playing a role",
        heading="The base model and the persona models playing a pirate, an accountant and a stoic",
        intro="Each column is one model's reply to the same system prompt and question.",
        label_header="model",
    ))


if __name__ == "__main__":
    main()
