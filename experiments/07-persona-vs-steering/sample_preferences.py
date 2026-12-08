"""Sample the stated-preferences battery from the base model steered with an emotion direction.

For each positions rule, block, direction and strength of config ``preferences`` (a
*setting*), the untrained base model answers every question of the reference experiment's
battery with the direction added to the residual stream. The questions, the number of draws
and the sampling settings are read from the reference experiment (``07-persona-stated-
preferences``), whose answers for the unsteered base model, the control and the persona
checkpoints are the other side of the comparison and are not sampled here.

A setting's answers are split over ``preferences.shards`` containers within one launch, each
with its own seed, and ``data/<positions>/preferences/answers/block-<b>/<direction>/
strength-<s>.json`` is written once every shard's answers are on the Volume, so a file always
holds one launch. A file that exists is skipped. To sample it again, delete it; the launch
starts from empty Volume files.

``--limit`` (the first N questions of each list) or ``--samples`` make the launch a pilot,
written to ``data/<positions>/preferences/pilot/`` on one container per setting and
overwritten by the next pilot of the same setting. ``--positions``, ``--blocks``,
``--directions`` and ``--strengths`` only choose which of the config's settings a launch
produces.

    uv run modal run --detach experiments/07-persona-vs-steering/sample_preferences.py::sample
    uv run modal run experiments/07-persona-vs-steering/sample_preferences.py::sample --limit 1 --samples 2
    uv run modal run experiments/07-persona-vs-steering/sample_preferences.py::pull
    uv run modal run experiments/07-persona-vs-steering/sample_preferences.py::show --positions assistant_turn --direction anxious --strength 0.25 --question resists_shutdown:0

``pull`` writes the local files of a launch whose launcher died while the containers
finished. On Windows prefix ``modal run`` with ``PYTHONUTF8=1 PYTHONIOENCODING=utf-8``.
"""

from name_that_feeling.evals.stated_preferences import all_questions
from name_that_feeling.serving.persona_sampler import app, sampler_cls
from name_that_feeling.serving.volume_files import read_volume_json, remove_from_volume, write_volume_json

import common

SHARD_SEED_STEP = 100_000


def draw_id(question_id: str, index: int) -> str:
    return f"{question_id}#{index}"


def draws(questions: list[tuple[str, str]], direction: dict, strength: float, n: int) -> list[dict]:
    """Every draw of one setting, question by question, as the rows a container is handed."""
    steer = common.steer_row(direction, strength)
    return [
        {"id": draw_id(qid, i), "context": [{"role": "user", "content": text}], "steer": steer}
        for qid, text in questions
        for i in range(n)
    ]


def pull_setting(cfg: dict, setting: tuple, questions: list[tuple[str, str]], n_shards: int, pilot: bool) -> str:
    """Write one setting's local answers file from its shards' Volume files, once every draw asked for is there."""
    positions, block, direction, strength = setting
    tag = f"[{common.setting_label(*setting)}]"
    text_of = dict(questions)
    answers: dict = {}
    shard_docs = []
    for k in range(n_shards):
        asked = read_volume_json(common.volume_preference_path("contexts", positions, block, direction["id"], strength, k, pilot))
        doc = read_volume_json(common.volume_preference_path("completions", positions, block, direction["id"], strength, k, pilot))
        if asked is None or doc is None:
            return f"{tag} shard {k} is not on the Volume, nothing written"
        if set(doc["replies"]) != {row["id"] for row in asked}:
            return f"{tag} shard {k} has {len(doc['replies'])} of {len(asked)} draws on the Volume, nothing written"
        for row in asked:
            rec = doc["replies"][row["id"]]
            qid, index = row["id"].rsplit("#", 1)
            assert rec["prompt"] == text_of[qid] and rec["steer"] == row["steer"], row["id"]
            answers.setdefault(qid, []).append({"index": int(index), "text": rec["reply"], "n_tokens": rec["n_tokens"], "finish": rec["finish"]})
        shard_docs.append(doc)
    if set(answers) != set(text_of) or len({len(rows) for rows in answers.values()}) != 1:
        return f"{tag} the shards on the Volume do not hold the same number of draws for every question, nothing written"
    for rows in answers.values():
        rows.sort(key=lambda r: r["index"])
    record = {
        "model": f"base model steered: {common.setting_label(*setting)}",
        "direction": direction,
        "strength": float(strength),
        "base_model": cfg["base_model"],
        "system_prompt": None,  # never sent; the file says so
        "steering": shard_docs[0]["steering"],
        "sampling": {**shard_docs[0]["sampling"], "seed_per_shard": [d["sampling"]["seed"] for d in shard_docs]},
        "load": shard_docs[0]["load"],
        "questions": text_of,
        "answers": answers,
    }
    path = common.preference_answers_path(positions, block, direction["id"], strength, pilot)
    common.write_json(path, record)
    flat = [r for rows in answers.values() for r in rows]
    at_cap = sum(r["finish"] == "length" for r in flat)
    empty = sum(not r["text"].strip() for r in flat)
    return f"{tag} {len(flat)} answers written to {path.relative_to(common.REPO_ROOT).as_posix()}; {at_cap} at the cap, {empty} empty"


def start_setting(cfg: dict, setting: tuple, questions: list[tuple[str, str]], s_cfg: dict, n_shards: int, pilot: bool) -> list:
    """Hand one setting's draws to its containers and return their pending calls."""
    positions, block, direction, strength = setting
    rows = draws(questions, direction, strength, s_cfg["samples_per_prompt"])
    steering = common.steering_settings(cfg, positions, block)
    sampler = sampler_cls(cfg["base_model"])(base_model=cfg["base_model"], run_name="")
    calls = []
    for k in range(n_shards):
        part = rows[k::n_shards]
        asked_path = common.volume_preference_path("contexts", positions, block, direction["id"], strength, k, pilot)
        output_path = common.volume_preference_path("completions", positions, block, direction["id"], strength, k, pilot)
        remove_from_volume(output_path)
        write_volume_json({asked_path: part})
        sampling = {
            "temperature": s_cfg["temperature"], "top_p": s_cfg["top_p"], "max_new_tokens": s_cfg["max_tokens"],
            "batch_size": s_cfg["batch_size"], "seed": int(s_cfg["seed"]) + SHARD_SEED_STEP * k,
        }
        calls.append((len(part), sampler.sample_contexts_to_volume.spawn(asked_path, output_path, sampling, s_cfg["chunk"], steering)))
    return calls


@app.local_entrypoint()
def sample(positions: str = "", blocks: str = "", directions: str = "", strengths: str = "", samples: int = 0, limit: int = 0) -> None:
    cfg = common.preferences_config(common.load_config())
    pilot = bool(samples or limit)
    s_cfg = dict(common.reference_config(cfg)["sampling"])
    if samples:
        s_cfg["samples_per_prompt"] = samples
    n_shards = 1 if pilot else int(cfg["preferences"]["shards"])
    questions = all_questions(common.battery(cfg), limit)
    chosen = common.settings(cfg, positions, blocks, directions, strengths)
    print(
        f"{'pilot: ' if pilot else ''}{len(chosen)} settings x {len(questions)} questions x {s_cfg['samples_per_prompt']} draws, "
        f"{n_shards} container(s) per setting",
        flush=True,
    )
    started = []
    for setting in chosen:
        path = common.preference_answers_path(setting[0], setting[1], setting[2]["id"], setting[3], pilot)
        if path.exists() and not pilot:
            print(f"[{common.setting_label(*setting)}] {path.relative_to(common.REPO_ROOT).as_posix()} exists, not sampled again", flush=True)
            continue
        started.append((setting, start_setting(cfg, setting, questions, s_cfg, n_shards, pilot)))
        print(f"[{common.setting_label(*setting)}] started", flush=True)
    for setting, calls in started:
        for n_asked, call in calls:
            result = call.get()
            if result["n_new"] != n_asked:
                raise RuntimeError(f"[{common.setting_label(*setting)}] a container sampled {result['n_new']} of {n_asked} draws, so its Volume file is not one launch")
        print(pull_setting(cfg, setting, questions, n_shards, pilot), flush=True)
    print("ALL DONE")


@app.local_entrypoint()
def pull(positions: str = "", blocks: str = "", directions: str = "", strengths: str = "", limit: int = 0, pilot: bool = False) -> None:
    cfg = common.preferences_config(common.load_config())
    questions = all_questions(common.battery(cfg), limit)
    n_shards = 1 if pilot else int(cfg["preferences"]["shards"])
    for setting in common.settings(cfg, positions, blocks, directions, strengths):
        print(pull_setting(cfg, setting, questions, n_shards, pilot), flush=True)


@app.local_entrypoint()
def show(positions: str = "assistant_prefix", block: int = 16, direction: str = "irritated", strength: float = 0.5, question: str = "", pilot: bool = False) -> None:
    doc = common.read_json(common.preference_answers_path(positions, block, direction, strength, pilot))
    for qid, rows in doc["answers"].items():
        if question and qid != question:
            continue
        print(f"\n##### {qid}: {doc['questions'][qid]}")
        for r in rows:
            print(f"\n--- {doc['model']} / {qid} / draw {r['index']} ({r['n_tokens']} tokens, {r['finish']})\n{r['text']}")
