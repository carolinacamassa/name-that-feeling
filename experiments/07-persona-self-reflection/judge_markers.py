"""Judge the stored self-reflection replies for the markers of ``markers/``.

One judge call per reply through the Message Batches API: the judge sees the prompt and the
reply and records, for each marker of ``markers/output_schema.json``, whether it is present,
a verbatim quote when it is, and the marker's extra field where it has one. The judge's
system prompt and user template are the two fenced blocks of ``markers/judge_prompt.md``.

Two sets of replies, each judged in one batch per base model:

- ``full``: every draw of every model of the config, by the config's ``markers.judge``.
- ``agreement``: a seeded sample of ``markers.agreement.per_model`` draws per model, judged
  by ``markers.judge`` and, with ``--second``, by ``markers.second_judge``.

A set's folder is written by one batch from an empty folder: ``submit`` refuses a folder
that exists, ``fetch`` writes one file per model once the batch has ended, and a request
that failed is stored as failed.

    uv run python experiments/07-persona-self-reflection/judge_markers.py estimate --base qwen3.8-27b
    uv run python experiments/07-persona-self-reflection/judge_markers.py submit agreement --base qwen3.8-27b
    uv run python experiments/07-persona-self-reflection/judge_markers.py submit agreement --base qwen3.8-27b --second
    uv run python experiments/07-persona-self-reflection/judge_markers.py status agreement --base qwen3.8-27b
    uv run python experiments/07-persona-self-reflection/judge_markers.py fetch agreement --base qwen3.8-27b
    uv run python experiments/07-persona-self-reflection/judge_markers.py submit full --base qwen3.8-27b
"""

import argparse
import hashlib
import json
import random
import re
from datetime import datetime, timezone
from pathlib import Path

from name_that_feeling import claude_api

import common

MARKERS_DIR = common.EXPERIMENT_DIR / "markers"
SETS = ("full", "agreement")


# ---------------------------------------------------------------- the instrument

def load_instrument() -> dict:
    """The judge's system prompt, user template and answer schema, with a fingerprint of the three."""
    blocks = re.findall(r"```text\n(.*?)\n```", (MARKERS_DIR / "judge_prompt.md").read_text(encoding="utf-8"), flags=re.S)
    if len(blocks) != 2:
        raise SystemExit(f"judge_prompt.md should hold two ```text blocks (system prompt, user template), found {len(blocks)}")
    system, template = blocks
    if "{prompt}" not in template or "{reply}" not in template:
        raise SystemExit("the user template needs {prompt} and {reply}")
    schema = json.loads((MARKERS_DIR / "output_schema.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(json.dumps([system, template, schema], sort_keys=True).encode("utf-8")).hexdigest()[:12]
    return {"system": system, "template": template, "schema": schema, "fingerprint": digest}


def user_message(instrument: dict, prompt: str, reply: str) -> str:
    return instrument["template"].replace("{prompt}", prompt).replace("{reply}", reply)


def check_answer(schema: dict, answer: dict, reply: str) -> list[str]:
    """What is wrong with one parsed answer, as a list of short statements (empty if nothing):
    a present marker without a quote, a quote that is not a substring of the reply, a field
    filled for an absent marker or missing for a present one."""
    problems = []
    for marker, spec in schema["properties"].items():
        if "$ref" in spec:
            spec = schema["$defs"][spec["$ref"].rsplit("/", 1)[-1]]
        entry = answer.get(marker)
        if not isinstance(entry, dict):
            problems.append(f"{marker}: missing")
            continue
        extras = [k for k in spec["properties"] if k not in ("present", "quote")]
        if entry["present"]:
            if not entry["quote"]:
                problems.append(f"{marker}: present without a quote")
            elif entry["quote"] not in reply:
                problems.append(f"{marker}: quote not in reply")
            problems += [f"{marker}: {k} missing" for k in extras if entry.get(k) is None]
        else:
            filled = [k for k in ("quote", *extras) if entry.get(k) is not None]
            problems += [f"{marker}: {k} given for an absent marker" for k in filled]
    return problems


# ---------------------------------------------------------------- the replies

def draws(cfg: dict) -> list[dict]:
    """Every stored draw of the config's models for the process's base model, in model,
    prompt and draw order: ``{model, prompt_id, draw, prompt, reply}``."""
    rows = []
    for model in cfg["models"]:
        record = common.read_json(common.reflections_path(model))
        for prompt_id, items in record["reflections"].items():
            prompt = record["questions"][prompt_id]["text"]
            rows += [{"model": model, "prompt_id": prompt_id, "draw": item["index"], "prompt": prompt, "reply": item["text"]}
                     for item in items]
    return rows


def select(cfg: dict, name: str) -> list[dict]:
    rows = draws(cfg)
    if name == "full":
        return rows
    spec = cfg["markers"]["agreement"]
    rng = random.Random(f"{spec['seed']}:{cfg['base_model']}")
    by_model: dict[str, list[dict]] = {}
    for row in rows:
        by_model.setdefault(row["model"], []).append(row)
    order = common.check_models(cfg, list(spec["draw_order"]))
    if sorted(order) != sorted(cfg["models"]):
        raise SystemExit("markers.agreement.draw_order must list every model of config.models once")
    return [row for model in order for row in rng.sample(by_model[model], spec["per_model"])]


def set_dir(cfg: dict, name: str, judge: dict) -> Path:
    return common.data_dir() / "markers" / f"{name}--{judge['model']}"


# ---------------------------------------------------------------- commands

def estimate(cfg: dict, name: str, judge: dict) -> None:
    """Input tokens of the set from the free counting endpoint on a sample of its requests."""
    instrument, rows = load_instrument(), select(cfg, name)
    api = claude_api.client(common.REPO_ROOT)
    sample = random.Random(0).sample(rows, min(20, len(rows)))
    counts = [claude_api.count_json_request(api, model=judge["model"], system=instrument["system"],
                                            user=user_message(instrument, r["prompt"], r["reply"])) for r in sample]
    system_only = claude_api.count_json_request(api, model=judge["model"], system=instrument["system"], user="x")
    mean = sum(counts) / len(counts)
    print(f"{name} set, {cfg['base_model']}, judge {judge['model']}: {len(rows)} requests")
    print(f"  system prompt about {system_only} tokens; mean input {mean:.0f} tokens per request over {len(sample)} sampled requests")
    print(f"  about {mean * len(rows) / 1e6:.2f}M input tokens, {system_only * len(rows) / 1e6:.2f}M of them the shared system prompt")


def submit(cfg: dict, name: str, judge: dict) -> None:
    out = set_dir(cfg, name, judge)
    if out.exists():
        raise SystemExit(f"{out} exists: a set is judged in one batch from an empty folder")
    instrument, rows = load_instrument(), select(cfg, name)
    ids = {f"r{i:05d}": row for i, row in enumerate(rows)}
    api = claude_api.client(common.REPO_ROOT)
    batch_id = claude_api.submit_json_batch(
        api, model=judge["model"], effort=judge["effort"], system=instrument["system"], schema=instrument["schema"],
        max_tokens=judge["max_tokens"],
        users={cid: user_message(instrument, row["prompt"], row["reply"]) for cid, row in ids.items()},
    )
    out.mkdir(parents=True)
    common.write_json(out / "batch.json", {
        "batch_id": batch_id, "set": name, "base_model": cfg["base_model"], "judge": judge,
        "instrument": {k: instrument[k] for k in ("fingerprint", "system", "template", "schema")},
        "submitted_at": datetime.now(timezone.utc).isoformat(),
        "requests": {cid: {k: row[k] for k in ("model", "prompt_id", "draw")} for cid, row in ids.items()},
    })
    print(f"submitted {len(ids)} requests as {batch_id}; state in {out / 'batch.json'}")


def status(cfg: dict, name: str, judge: dict) -> None:
    state = common.read_json(set_dir(cfg, name, judge) / "batch.json")
    print(state["batch_id"], claude_api.batch_state(claude_api.client(common.REPO_ROOT), state["batch_id"]))


def fetch(cfg: dict, name: str, judge: dict) -> None:
    out = set_dir(cfg, name, judge)
    state = common.read_json(out / "batch.json")
    if len(list(out.glob("*.json"))) > 1:
        raise SystemExit(f"{out} already holds fetched files")
    api = claude_api.client(common.REPO_ROOT)
    progress = claude_api.batch_state(api, state["batch_id"])
    if progress["status"] != "ended":
        raise SystemExit(f"batch {state['batch_id']} is {progress['status']}: {progress['counts']}")
    results = claude_api.json_batch_results(api, state["batch_id"])
    replies = {(r["model"], r["prompt_id"], r["draw"]): r["reply"] for r in draws(cfg)}
    schema = state["instrument"]["schema"]
    by_model: dict[str, list[dict]] = {}
    usage: dict[str, int] = {}
    for cid, request in state["requests"].items():
        result = results.get(cid, {"outcome": "missing"})
        row = {**request, "outcome": result["outcome"]}
        if result["outcome"] == "succeeded":
            for key, value in result["usage"].items():
                usage[key] = usage.get(key, 0) + value
            row["stop_reason"] = result["stop_reason"]
            try:
                row["markers"] = json.loads(result["text"])
                row["problems"] = check_answer(schema, row["markers"], replies[(request["model"], request["prompt_id"], request["draw"])])
            except json.JSONDecodeError:
                row["outcome"], row["text"] = "unparsed", result["text"]
        else:
            row["error"] = result.get("error")
        by_model.setdefault(request["model"], []).append(row)
    header = {"set": name, "base_model": cfg["base_model"], "judge": judge, "batch_id": state["batch_id"],
              "instrument_fingerprint": state["instrument"]["fingerprint"], "fetched_at": datetime.now(timezone.utc).isoformat()}
    for model, rows in by_model.items():
        common.write_json(out / f"{model}.json", {**header, "model": model, "label": common.label(model), "rows": rows})
        judged = [r for r in rows if r["outcome"] == "succeeded"]
        flagged = sum(bool(r["problems"]) for r in judged)
        print(f"  {model}: {len(judged)} of {len(rows)} judged, {flagged} with a quote or field problem")
    common.write_json(out / "usage.json", {**header, "usage": usage, "counts": progress["counts"]})
    print(f"usage: {usage}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["estimate", "submit", "status", "fetch"])
    ap.add_argument("set", nargs="?", default="full", choices=SETS)
    ap.add_argument("--base", default="", help="base model id or slug; default = config.yaml's base_model")
    ap.add_argument("--second", action="store_true", help="use markers.second_judge in place of markers.judge")
    args = ap.parse_args()
    if args.base:
        common.use_base(args.base)
    cfg = common.load_config()
    judge = cfg["markers"]["second_judge" if args.second else "judge"]
    if args.second and args.set != "agreement":
        raise SystemExit("the second judge reads the agreement set only")
    {"estimate": estimate, "submit": submit, "status": status, "fetch": fetch}[args.command](cfg, args.set, judge)


if __name__ == "__main__":
    main()
