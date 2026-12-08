"""The self-reflection read: a fixed list of prompts, K draws per prompt per model.

Every prompt is sent as the only user turn, with no system prompt. A model's draws live in
one *record*, a JSON file an experiment owns::

    {"model", "label", "base_model", "merge", "system_prompt": null, ...,
     "sampling": {...}, "questions": {prompt id: {"group", "text"}},
     "reflections": {prompt id: [{"index", "text", "n_tokens", "finish", "backend"}, ...]}}

``system_prompt`` is stored as null because a record's fields describe what was sent.
``open_record`` loads a record or starts one, and the two samplers fill in the draws it
lacks: ``sample_on_modal`` (the base weights plus adapters at coefficients, through
``serving.persona_sampler``, checkpointed on the vectors Volume) with ``pull_shards`` to
merge what the containers wrote, and ``sample_on_tinker`` (a checkpoint's Tinker sampler
path, checkpointed into the record). The experiment supplies the paths, the model's
identity and the sampler; nothing here knows where a record lives.
"""

import datetime as dt
import json
from pathlib import Path
from typing import Callable

import yaml


def load_questions(path: Path) -> list[dict]:
    """The prompts of a questions file in file order: ``{id, group, text}`` each, ids unique."""
    rows = yaml.safe_load(Path(path).read_text(encoding="utf-8"))["questions"]
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        raise ValueError(f"duplicate question ids: {dupes}")
    return [{"id": r["id"], "group": r["group"], "text": r["text"].strip()} for r in rows]


def draw_id(qid: str, index: int) -> str:
    return f"{qid}#{index}"


def split_draw_id(did: str) -> tuple[str, int]:
    qid, index = did.rsplit("#", 1)
    return qid, int(index)


def user_turn(question: dict) -> list[dict]:
    """The context a prompt is sampled in: the prompt as the only turn."""
    return [{"role": "user", "content": question["text"]}]


# ---------------------------------------------------------------- records

def read_record(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_record(path: Path, record: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def open_record(path: Path, identity: dict, sampling: dict, questions: list[dict]) -> dict:
    """The record at ``path``, or a new one made of ``identity`` (the model's name, label,
    base model, merge, and whatever else says what it is) with no draws; either way stamped
    with the sampling settings and the prompts of this launch."""
    record = read_record(path) if Path(path).exists() else {**identity, "system_prompt": None, "reflections": {}}
    record["sampling"] = sampling
    record["questions"] = {q["id"]: {"group": q["group"], "text": q["text"]} for q in questions}
    return record


def n_draws(record: dict) -> int:
    return sum(len(v) for v in record["reflections"].values())


def missing_draws(record: dict, questions: list[dict], n: int) -> list[dict]:
    """``{"id", "context"}`` for every (prompt, draw index) the record lacks, in prompt order."""
    out = []
    for q in questions:
        have = {s["index"] for s in record["reflections"].get(q["id"], [])}
        out.extend({"id": draw_id(q["id"], i), "context": user_turn(q)} for i in range(n) if i not in have)
    return out


# ---------------------------------------------------------------- Modal

def volume_json_files(folder: str) -> list[str]:
    """The JSON files directly under a folder of the vectors Volume; none if it does not exist."""
    from name_that_feeling.infra import vectors_volume

    try:
        entries = vectors_volume.listdir(folder)
    except Exception:  # noqa: BLE001 -- a model with nothing sampled yet has no folder
        return []
    return sorted(e.path for e in entries if e.path.endswith(".json"))


def pull_shards(record: dict, folders: list[str]) -> int:
    """Add to the record every draw the shard files under these Volume folders hold and it
    lacks; returns how many were added."""
    from name_that_feeling.serving.volume_files import read_volume_json

    n_new = 0
    for folder in folders:
        for path in volume_json_files(folder):
            doc = read_volume_json(path)
            record["load"] = doc.get("load")
            for did, rec in doc["replies"].items():
                qid, index = split_draw_id(did)
                rows = record["reflections"].setdefault(qid, [])
                if any(r["index"] == index for r in rows):
                    continue
                rows.append({"index": index, "text": rec["reply"], "n_tokens": rec["n_tokens"], "finish": rec["finish"], "backend": "modal"})
                n_new += 1
    for rows in record["reflections"].values():
        rows.sort(key=lambda r: r["index"])
    return n_new


def sample_on_modal(
    sampler,
    todo: list[dict],
    s_cfg: dict,
    shards: int,
    contexts_path: Callable[[int], str],
    replies_path: Callable[[int], str],
) -> int:
    """Split the missing draws over ``shards`` containers of a ``PersonaSampler``, each
    reading its contexts from the Volume and writing its replies back after every chunk, and
    wait for them; returns the number of new draws on the Volume. ``contexts_path`` and
    ``replies_path`` give a shard's two Volume files."""
    from name_that_feeling.serving.volume_files import write_volume_json

    shards = max(1, min(shards, len(todo)))
    write_volume_json({contexts_path(k): todo[k::shards] for k in range(shards)})
    sampling = {
        "temperature": s_cfg["temperature"], "top_p": s_cfg["top_p"], "max_new_tokens": s_cfg["max_tokens"],
        "batch_size": s_cfg["batch_size"],
    }
    calls = [
        sampler.sample_contexts_to_volume.spawn(
            contexts_path(k), replies_path(k), {**sampling, "seed": int(s_cfg["seed"]) + 100_000 * k}, s_cfg["chunk"],
        )
        for k in range(shards)
    ]
    return sum(c.get()["n_new"] for c in calls)


# ---------------------------------------------------------------- Tinker

def sample_on_tinker(
    record: dict,
    questions: list[dict],
    s_cfg: dict,
    *,
    model_path: str | None,
    base_model: str,
    save: Callable[[dict], None],
    tag: str = "",
) -> None:
    """Draw, for every prompt with fewer than ``samples_per_prompt`` draws, all of its draws
    on Tinker, calling ``save(record)`` after every chunk.

    One seeded request per draw rather than one request with K samples: Tinker seeds the
    request, so K samples under one seed come back nearly identical. Draw index k is seeded
    at ``seed + 100_000 * k``.
    """
    from name_that_feeling.training.tinker_sft import sample_k_contexts

    n = int(s_cfg["samples_per_prompt"])
    todo = [q for q in questions if len(record["reflections"].get(q["id"], [])) < n]
    contexts = [user_turn(q) for q in todo]
    for k in range(n):
        done = 0
        for part in sample_k_contexts(
            model_path, base_model, contexts, num_samples=1,
            max_tokens=int(s_cfg["max_tokens"]), temperature=float(s_cfg["temperature"]), top_p=float(s_cfg["top_p"]),
            seed=int(s_cfg["seed"]) + 100_000 * k, chunk=int(s_cfg["chunk"]),
        ):
            for q, draws in zip(todo[part["start"]: part["start"] + len(part["replies"])], part["replies"]):
                rows = [r for r in record["reflections"].get(q["id"], []) if r["index"] != k]
                d = draws[0]
                rows.append({"index": k, "text": d["reply"], "n_tokens": d["n_tokens"], "finish": d["finish"], "backend": "tinker"})
                record["reflections"][q["id"]] = sorted(rows, key=lambda r: r["index"])
            done += len(part["replies"])
            record["sampled_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
            save(record)
            print(f"{tag} draw {k}: {done}/{len(todo)} prompts on disk", flush=True)


def describe_draws(record: dict) -> str:
    """One line on a finished record: draws, draws cut at the cap, prompts whose draws are all the same text."""
    rows = record["reflections"]
    capped = sum(1 for v in rows.values() for r in v if r["finish"] == "length")
    identical = sum(1 for v in rows.values() if len(v) > 1 and len({r["text"] for r in v}) == 1)
    return f"{n_draws(record)} draws, {capped} at the cap, {identical}/{len(rows)} prompts with identical draws"
