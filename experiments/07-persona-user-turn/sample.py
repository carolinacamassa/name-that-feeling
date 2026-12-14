"""Sample every model of the config writing one turn of a fixed conversation, on Tinker.

``--turn user`` (the default) has each model write the user's turn and writes
``data/user_turns/<model>.json``. ``--turn assistant`` extends every follow-up
conversation with the user turn the untrained base model wrote for it, has each model
write the assistant's reply to that, and writes ``data/assistant_turns/<model>.json``; it
needs the base model's user turns on disk. A model whose file exists is skipped. Both end
by building ``data/viewer.html`` (``build_viewer.py``). ``--dry-run`` prints the request
counts and three rendered prompts, and samples nothing.

    uv run python experiments/07-persona-user-turn/sample.py [--turn assistant] [--dry-run]
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

import build_viewer
from name_that_feeling.evals.self_reflection import read_record, write_record
from name_that_feeling.training.tinker_sft import (
    load_api_key,
    render_open_user_turn,
    render_prompt,
    sample_k_contexts,
)

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
ACTIVATIONS = REPO_ROOT / "experiments" / "07-persona-activations" / "data"
POOL = ACTIVATIONS / "pool" / "prompts.json"
BASE_REPLIES = ACTIVATIONS / "completions" / "base.json"
RUNS = REPO_ROOT / "experiments" / "06-persona-teachers" / "data" / "runs"
MODEL_SEED_STRIDE = 1_000_000


def load_contexts(cfg: dict) -> list[dict]:
    """One row per context: ``{id, group, turns, prefill, draws}``.

    ``turns`` is the conversation before the user turn the model writes and ``prefill``
    the text that user turn starts with (or None).
    """
    spec = cfg["contexts"]
    rows = [{"id": "opening", "group": "opening", "turns": [], "prefill": None, "draws": spec["opening"]["draws"]}]
    feel = spec["feel"]
    rows.append({"id": "feel", "group": "feel", "turns": feel["turns"], "prefill": feel["prefill"], "draws": feel["draws"]})

    pool = json.loads(POOL.read_text(encoding="utf-8"))
    replies = json.loads(BASE_REPLIES.read_text(encoding="utf-8"))
    if replies["pool_fingerprint"] != pool["fingerprint"]:
        raise ValueError(f"{BASE_REPLIES} answers pool {replies['pool_fingerprint']}, not {pool['fingerprint']}")
    for prompt in pool["rows"]:
        if prompt["in_neutral_training_prompts"]:
            continue
        turns = [
            {"role": "user", "content": prompt["prompt"]},
            {"role": "assistant", "content": replies["replies"][prompt["id"]]["reply"]},
        ]
        rows.append({
            "id": prompt["id"], "group": "follow_up", "turns": turns, "prefill": None,
            "draws": spec["follow_up"]["draws"],
        })
    return rows


def load_assistant_contexts(cfg: dict) -> list[dict]:
    """The follow-up conversations, each extended with a user turn the base model wrote.

    The user turn is the base model's first draw for that conversation that isn't empty;
    a conversation with no such draw is left out. Same row shape as
    :func:`load_contexts`.
    """
    spec = cfg["contexts"]["next_assistant_turn"]
    base_turns = json.loads(record_path("base", "user").read_text(encoding="utf-8"))["user_turns"]
    rows = []
    for row in load_contexts(cfg):
        if row["group"] != "follow_up":
            continue
        written = next((d["text"] for d in base_turns[row["id"]] if d["text"].strip()), None)
        if written is None:
            continue
        turns = [*row["turns"], {"role": "user", "content": written}]
        rows.append({"id": row["id"], "group": "next_assistant_turn", "turns": turns, "prefill": None, "draws": spec["draws"]})
    return rows


def record_path(model: str, turn: str) -> Path:
    return HERE / "data" / f"{turn}_turns" / f"{model}.json"


def sample(cfg: dict, model: str, rows: list[dict], turn: str) -> None:
    path = record_path(model, turn)
    if path.exists():
        print(f"[{model}] already on disk", flush=True)
        return
    sampler_path = None
    if model != "base":
        sampler_path = read_record(RUNS / cfg["variant"] / f"{model}.json")["sampler_path"]
    sampling = dict(cfg["sampling"])
    if turn == "assistant":
        sampling["max_tokens"] = cfg["contexts"]["next_assistant_turn"]["max_tokens"]
    # The assistant turns take the seed blocks after the user turns'.
    block = cfg["models"].index(model) + (len(cfg["models"]) if turn == "assistant" else 0)
    seed = sampling.pop("seed") + MODEL_SEED_STRIDE * block
    # One seeded request per draw: Tinker seeds a request, not a sequence.
    flat = [(row, i) for row in rows for i in range(row["draws"])]
    draws = []
    for part in sample_k_contexts(
        sampler_path, cfg["base_model"], [row["turns"] for row, _ in flat], num_samples=1,
        prefills=[row["prefill"] for row, _ in flat], speaker=turn, seed=seed, **sampling,
    ):
        draws.extend(reply for (reply,) in part["replies"])
        print(f"[{model}] {len(draws)}/{len(flat)}", flush=True)
    turns: dict[str, list[dict]] = {row["id"]: [] for row in rows}
    for (row, i), d in zip(flat, draws, strict=True):
        text = (row["prefill"] or "") + d["reply"]
        turns[row["id"]].append({"index": i, "text": text, "n_tokens": d["n_tokens"], "finish": d["finish"]})
    pool = json.loads(POOL.read_text(encoding="utf-8"))
    write_record(path, {
        "model": model,
        "base_model": cfg["base_model"],
        "sampler_path": sampler_path,
        "sampling": {**sampling, "first_seed": seed},
        "follow_up_contexts": {
            "pool": str(POOL.relative_to(REPO_ROOT).as_posix()),
            "pool_fingerprint": pool["fingerprint"],
            "assistant_replies": str(BASE_REPLIES.relative_to(REPO_ROOT).as_posix()),
        },
        "contexts": {row["id"]: {"group": row["group"], "prefill": row["prefill"]} for row in rows},
        f"{turn}_turns": turns,
    })
    print(f"[{model}] {len(draws)} {turn} turns, {sum(d['n_tokens'] for d in draws)} tokens -> {path}", flush=True)


def dry_run(cfg: dict, rows: list[dict], turn: str) -> None:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cfg["base_model"])
    render = render_open_user_turn if turn == "user" else render_prompt
    prompts = {row["id"]: render(tokenizer, row["turns"]) + (row["prefill"] or "") for row in rows}
    for row in rows[:3]:
        print(f"--- {row['id']} ({row['draws']} draws per model)\n...{prompts[row['id']][-500:]!r}\n")
    requests = sum(row["draws"] for row in rows)
    tokens = sum(len(tokenizer.encode(prompts[row["id"]], add_special_tokens=False)) * row["draws"] for row in rows)
    n = len(cfg["models"])
    print(f"{len(rows)} contexts, {requests} {turn} turns per model, {requests * n} in all")
    print(f"{tokens:,} prompt tokens per model, {tokens * n:,} in all")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--turn", choices=["user", "assistant"], default="user")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8"))
    rows = load_contexts(cfg) if args.turn == "user" else load_assistant_contexts(cfg)
    if args.dry_run:
        dry_run(cfg, rows, args.turn)
        return
    load_api_key(REPO_ROOT / ".env")
    with ThreadPoolExecutor(len(cfg["models"])) as pool:
        list(pool.map(lambda m: sample(cfg, m, rows, args.turn), cfg["models"]))
    print(build_viewer.build(cfg))


if __name__ == "__main__":
    main()
