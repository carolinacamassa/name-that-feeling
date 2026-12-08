"""Build the Assistant Axis for a base model on Modal, one official step per entrypoint.

Every step is resumable (per-role files, skipped when present) and writes to the
Volume under ``assistant-axis/<slug>/<build>/``; nothing is pulled locally except the
axis, its report and the status read. The official README recommends running the
steps separately, and steps 2 and 3 can run at the same time once step 1 is done.

    uv run modal run experiments/07-persona-assistant-axis/build.py::smoke            # 2 roles x 4 questions, end to end
    uv run modal run --detach experiments/07-persona-assistant-axis/build.py::generate
    uv run modal run --detach experiments/07-persona-assistant-axis/build.py::extract
    uv run modal run --detach experiments/07-persona-assistant-axis/build.py::judge
    uv run modal run experiments/07-persona-assistant-axis/build.py::axis
    uv run modal run experiments/07-persona-assistant-axis/build.py::status
    uv run modal run experiments/07-persona-assistant-axis/build.py::pull

``--roles pirate,whale`` restricts any GPU/judge step to named roles. Every entrypoint
takes ``--base`` (a registry id or slug, default config.yaml's ``model_id``); another
base model's files land under ``data/<its data segment>/<build>/`` and on the Volume
under ``assistant-axis/<its slug>/<build>/``. ``--build`` names a namespace other than
the config's, for a trial that must stay apart from the real build:

    uv run modal run experiments/07-persona-assistant-axis/build.py::smoke --base qwen3.8-27b
    uv run modal run --detach experiments/07-persona-assistant-axis/build.py::generate --base qwen3.8-27b
"""

import json
import time

from name_that_feeling.assistant_axis import app, check_submodule, local_role_names
from name_that_feeling.assistant_axis.build import (
    ResponseActivations,
    RoleResponses,
    build_axis,
    compare_scores,
    drive,
    judge_roles,
    status as status_fn,
)
from name_that_feeling.emotion_vectors import models
from name_that_feeling.hf_router import read_token
from name_that_feeling.infra import vectors_volume

import common

SMOKE_BUILD = "smoke"
SMOKE_ROLES = "pirate,default"
SMOKE_QUESTIONS = 4

check_submodule()  # at import: the images copy the submodule in, so it must be present and pinned


def _chunks(items: list, n: int) -> list[list]:
    n = max(1, min(n, len(items)))
    return [items[i::n] for i in range(n)]


def _role_list(roles: str) -> list[str]:
    return [r.strip() for r in roles.split(",") if r.strip()] if roles else local_role_names()


def _config(base: str, build: str = "") -> dict:
    """The config for ``base``, with ``build`` in place of the config's when given."""
    common.use_base(base)
    cfg = common.load_config()
    if build:
        cfg["build"] = build
    return cfg


def _responses(cfg: dict, run: str, question_count: int | None = None) -> RoleResponses:
    g = cfg["generation"]
    eng = g.get("engine", {})
    return RoleResponses.with_options(gpu=g.get("gpu", "A10G"))(
        model_id=cfg["model_id"], run=run, question_count=question_count or g["question_count"],
        max_model_len=g["max_model_len"],
        enforce_eager=bool(eng.get("enforce_eager", True)),
        max_num_batched_tokens=int(eng.get("max_num_batched_tokens", 2048)),
    )


def _activations(cfg: dict) -> ResponseActivations:
    return ResponseActivations.with_options(gpu=cfg["extraction"].get("gpu", "A10G"))(model_id=cfg["model_id"])


def _sampling(cfg: dict) -> dict:
    return {k: cfg["generation"][k] for k in ("temperature", "top_p", "max_tokens")}


def _build_axis(cfg: dict, run: str, min_count: int, build_config: dict) -> dict:
    return build_axis.remote(
        run, min_count, cfg["axis"]["target_layer"], build_config,
        cfg["extraction"]["blocks"], models.resolve(cfg["model_id"]).n_blocks,
    )


def _pull(run: str, build_dir, files=("axis.pt", "axis_report.json")) -> None:
    build_dir.mkdir(parents=True, exist_ok=True)
    for fname in files:
        (build_dir / fname).write_bytes(b"".join(vectors_volume.read_file(f"{run}/{fname}")))
    print(f"pulled {', '.join(files)} -> {build_dir}")


@app.local_entrypoint()
def smoke(base: str = "", build: str = SMOKE_BUILD, roles: str = SMOKE_ROLES, questions: int = SMOKE_QUESTIONS) -> None:
    """The five steps on two roles and four questions, in the ``smoke`` namespace; prints the report.

    ``--roles`` (which must include ``default``) and ``--questions`` size the trial;
    ``--build`` names its namespace, which may not be the config's own build.
    """
    cfg = _config(base)
    if build == cfg["build"]:
        raise SystemExit(f"a smoke run may not write into the real build namespace {build!r}")
    run = common.run_for(cfg, build)
    names = _role_list(roles)
    blocks = cfg["extraction"]["blocks"]
    t0 = time.monotonic()
    gen = _responses(cfg, run, questions).generate.remote(names, _sampling(cfg))
    n_tokens, seconds = sum(gen["tokens"].values()), sum(gen["seconds"].values())
    print(f"1/5 responses: {gen['done']} done, {gen['skipped']} skipped; {n_tokens} reply tokens in {seconds:.0f}s of "
          f"generation ({n_tokens / max(seconds, 1e-9):.0f} tokens/s), {time.monotonic() - t0:.0f}s for the call")
    acts = _activations(cfg)
    print("   extractor smoke:", json.dumps(acts.smoke.remote(blocks), indent=1, ensure_ascii=False))
    t0 = time.monotonic()
    ext = acts.extract_roles.remote(run, names, cfg["extraction"]["batch_size"], cfg["extraction"]["max_length"], blocks)
    print(f"2/5 activations: {ext['done']} done, {ext['skipped']} skipped; seconds per role {ext['seconds']}, "
          f"peak GPU memory {ext['gpu_peak_gib']} GiB, {time.monotonic() - t0:.0f}s for the call; load={ext['load']}")
    key = read_token(common.ENV_FILE, "OPENROUTER_API_KEY")
    print("3/5 scores:", judge_roles.remote(run, names, cfg["judge"], key))
    report = _build_axis(cfg, run, 1, {"smoke": True, "model_id": cfg["model_id"], "roles": names, "question_count": questions})
    print("4-5/5 axis report:", json.dumps({k: v for k, v in report.items() if k not in ("role_cosine_with_axis", "role_projection_centered")}, indent=1))
    _pull(run, common.build_dir(cfg, build))


def _drive(stage: str, base: str, build: str, roles: str, containers: int, needs_key: bool = False) -> None:
    """One detached Modal call runs the whole stage (see ``build.drive``)."""
    cfg = _config(base, build)
    run = common.run_for(cfg)
    names = _role_list(roles)
    if stage == "judge":
        names = [r for r in names if r != "default"]
    if stage == "generate":
        common.require_backend(run, "vllm")
    key = read_token(common.ENV_FILE, "OPENROUTER_API_KEY") if needs_key else ""
    n = containers or cfg[{"generate": "generation", "extract": "extraction", "judge": "judge"}[stage]]["containers"]
    print(f"[{run}] {stage}: {len(names)} roles, {n} workers (driver call; safe to disconnect under --detach)")
    res = drive.remote(stage, run, names, n, cfg, key)
    print(f"[{run}] {stage} finished:", {k: (len(v) if isinstance(v, (list, dict)) else v) for k, v in res.items()})
    if res.get("tokens"):
        n_tokens, seconds = sum(res["tokens"].values()), sum(res["seconds"].values())
        print(f"[{run}] {n_tokens} reply tokens in {seconds:.0f} GPU-seconds of generation ({n_tokens / max(seconds, 1e-9):.0f} tokens/s per worker)")
    elif res.get("seconds"):
        print(f"[{run}] {sum(res['seconds'].values()):.0f} GPU-seconds of extraction over {len(res['seconds'])} roles")


@app.local_entrypoint()
def generate(roles: str = "", containers: int = 0, base: str = "", build: str = "") -> None:
    """Step 1: the role responses, the role list split across GPU workers."""
    _drive("generate", base, build, roles, containers)


@app.local_entrypoint()
def extract(roles: str = "", containers: int = 0, base: str = "", build: str = "") -> None:
    """Step 2: mean response activations at the config's blocks, split across GPU workers."""
    _drive("extract", base, build, roles, containers)


@app.local_entrypoint()
def judge(roles: str = "", containers: int = 0, base: str = "", build: str = "") -> None:
    """Step 3: the judge's 0-3 score per reply (CPU workers, OpenRouter)."""
    _drive("judge", base, build, roles, containers, needs_key=True)


def _judge_slug(model: str) -> str:
    return model.split("/")[-1]


@app.local_entrypoint()
def calibrate(roles: str = "", build: str = "", containers: int = 0, base: str = "") -> None:
    """Score a seeded per-role sample with the configured judge AND the paper's, then compare.

    Writes ``<run>/scores-calibration/<judge>/<role>.json`` for both judges (never
    ``scores/``, which the axis reads) and the agreement report to
    ``data/<build>/judge_calibration.json``. Runs on whichever roles have responses.
    """
    cfg = _config(base, build)
    run = common.run_for(cfg)
    jc = cfg["judge"]
    cal = jc["calibration"]
    have = status_fn.remote(run)["responses"]
    names = [r for r in _role_list(roles) if r != "default" and r not in have["missing"]]
    key = read_token(common.ENV_FILE, "OPENROUTER_API_KEY")
    sample = {"per_role": cal["per_role"], "seed": cal["seed"]}
    judges = {
        _judge_slug(jc["model"]): jc,
        _judge_slug(cal["reference_model"]): {**{k: v for k, v in jc.items() if k != "request_overrides"}, "model": cal["reference_model"]},
    }
    calls = []
    for slug, judge_cfg in judges.items():
        for chunk in _chunks(names, containers or jc["containers"]):
            calls.append((slug, judge_roles.spawn(run, chunk, judge_cfg, key, f"scores-calibration/{slug}", sample)))
    print(f"[{run}] calibration: {len(names)} roles x {cal['per_role']} replies x {len(judges)} judges")
    for slug, call in calls:
        res = call.get()
        print(f"  {slug}: scored {sum(res['scored'].values())}, unparsed {sum(res['unparsed'].values())}")
    slugs = list(judges)
    rep = compare_scores.remote(run, f"scores-calibration/{slugs[0]}", f"scores-calibration/{slugs[1]}")
    print(f"  exact agreement {rep['exact_agreement']:.3f}; score-3 decision agreement {rep['score3_decision_agreement']:.3f} "
          f"over {rep['n_replies']} replies; score-3 share {slugs[0]} {rep['score3_share_a']:.3f} vs {slugs[1]} {rep['score3_share_b']:.3f}")
    print("  confusion (rows", slugs[0], "cols", slugs[1] + "):", rep["confusion_rows_a_cols_b"])
    common.write_json(common.build_dir(cfg) / "judge_calibration.json", rep)


@app.local_entrypoint()
def axis(base: str = "", build: str = "") -> None:
    """Steps 4 and 5 plus the paper's checks; pulls axis.pt and the report into data/."""
    cfg = _config(base, build)
    run = common.run_for(cfg)
    build_config = {k: cfg[k] for k in ("model_id", "build", "generation", "extraction", "judge", "vectors", "axis")}
    report = _build_axis(cfg, run, cfg["vectors"]["min_count"], build_config)
    checks = report["checks"]
    print(f"[{run}] {report['n_roles_with_vector']} role vectors, {len(report['roles_dropped_below_min_count'])} dropped; "
          f"block {report['target_layer']}: cos(axis, PC1) {checks['cos_axis_pc1']:.3f}, "
          f"default at {checks['default_position_on_pc1_to_5'][0]:.3f} of PC1")
    print("  nearest:", ", ".join(checks["roles_nearest_assistant"][:8]))
    print("  farthest:", ", ".join(checks["roles_farthest_from_assistant"][:8]))
    _pull(run, common.build_dir(cfg))


@app.local_entrypoint()
def status(build: str = "", base: str = "") -> None:
    """Per-stage file counts on the Volume for this build (saved to data/<build>/status.json)."""
    cfg = _config(base, build)
    run = common.run_for(cfg)
    res = status_fn.remote(run)
    for stage in ("responses", "activations", "scores", "vectors"):
        print(f"  {stage:12s} {res[stage]['n']:4d} files, {len(res[stage]['missing'])} missing")
    print(f"  axis {'present' if res['axis'] else 'absent'}")
    common.write_json(common.build_dir(cfg) / "status.json", res)


@app.local_entrypoint()
def pull(build: str = "", base: str = "") -> None:
    """Re-pull axis.pt and axis_report.json from the Volume."""
    cfg = _config(base, build)
    _pull(common.run_for(cfg), common.build_dir(cfg))
