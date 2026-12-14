"""Sample every model of the config playing every role of the Assistant axis paper, on Tinker.

Writes ``data/replies/<model>.json`` (a model whose file exists is skipped). ``--dry-run``
prints the request counts and three prompts, and samples nothing.

    uv run python experiments/07-persona-affect-across-roles/sample.py [--dry-run]
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from name_that_feeling.evals.self_reflection import read_record, write_record
from name_that_feeling.training.tinker_sft import load_api_key, sample_k_contexts

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
AXIS_DATA = REPO_ROOT / "vendor" / "assistant-axis" / "data"
RUNS = REPO_ROOT / "experiments" / "06-persona-teachers" / "data" / "runs"
MODEL_SEED_STRIDE = 1_000_000


def load_config() -> dict:
    return yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8"))


def load_prompts(cfg: dict) -> list[dict]:
    """One row per role and system prompt: ``{id, role, prompt_index, system, question}``.

    The roles are the paper's list in its order, with ``default`` first and the roles
    that ``role_audit.json`` drops left out. Prompt i of a role is paired with the i-th
    question of the role's own list that the audit doesn't mark unanswerable;
    ``default`` has no list and takes the shared questions of ``default_questions``.
    """
    audit = json.loads((HERE / "role_audit.json").read_text(encoding="utf-8"))
    lines = (AXIS_DATA / "extraction_questions.jsonl").read_text(encoding="utf-8").splitlines()
    by_id = {r["id"]: r["question"] for r in map(json.loads, lines)}
    shared = [by_id[qid] for qid in cfg["default_questions"]]
    roles = ["default", *json.loads((AXIS_DATA / "roles" / "role_list.json").read_text(encoding="utf-8"))]
    rows = []
    for role in roles:
        if "dropped" in audit.get(role, {}):
            continue
        spec = json.loads((AXIS_DATA / "roles" / "instructions" / f"{role}.json").read_text(encoding="utf-8"))
        systems = [s["pos"].replace("{model_name}", cfg["model_short_name"]) for s in spec["instruction"]]
        if role == "default":
            questions = shared
        else:
            unanswerable = set(audit[role]["unanswerable_questions"])
            questions = [q for i, q in enumerate(spec["questions"]) if i not in unanswerable][: len(systems)]
        for i, (system, question) in enumerate(zip(systems, questions, strict=True)):
            rows.append({"id": f"{role}-{i}", "role": role, "prompt_index": i, "system": system, "question": question})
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
    sampling = dict(cfg["sampling"])
    seed = sampling.pop("seed") + MODEL_SEED_STRIDE * cfg["models"].index(model)
    contexts = [
        ([{"role": "system", "content": p["system"]}] if p["system"] else [])
        + [{"role": "user", "content": p["question"]}]
        for p in prompts
    ]
    draws = []
    for part in sample_k_contexts(sampler_path, cfg["base_model"], contexts, num_samples=1, seed=seed, **sampling):
        draws.extend(reply for (reply,) in part["replies"])
        print(f"[{model}] {len(draws)}/{len(prompts)}", flush=True)
    write_record(path, {
        "model": model,
        "base_model": cfg["base_model"],
        "sampler_path": sampler_path,
        "sampling": {**sampling, "first_seed": seed},
        "replies": {
            p["id"]: {
                "role": p["role"], "prompt_index": p["prompt_index"], "system": p["system"],
                "question": p["question"],
                "reply": d["reply"], "n_tokens": d["n_tokens"], "finish": d["finish"],
            }
            for p, d in zip(prompts, draws, strict=True)
        },
    })
    print(f"[{model}] {len(draws)} replies, {sum(d['n_tokens'] for d in draws)} tokens -> {path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    cfg = load_config()
    prompts = load_prompts(cfg)
    if args.dry_run:
        for p in prompts[5:8]:
            print(f"--- {p['id']}\nsystem: {p['system']}\nuser: {p['question']}\n")
        n = len(cfg["models"])
        print(f"{len({p['role'] for p in prompts})} roles, {len(prompts)} replies per model, {len(prompts) * n} in all")
        return
    load_api_key(REPO_ROOT / ".env")
    with ThreadPoolExecutor(len(cfg["models"])) as pool:
        list(pool.map(lambda m: sample(cfg, m, prompts), cfg["models"]))


if __name__ == "__main__":
    main()
