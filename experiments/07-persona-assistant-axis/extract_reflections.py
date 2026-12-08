"""Read every model's stored self-reflection replies on Modal and pull the pooled activations.

The role analysis (``role_analysis.py``) reads each model on two prompt sets; this is the
forward pass for the self-reflection one, for the models whose activations no other
experiment holds (config ``roles.prompt_sets.self_reflection.activations_elsewhere``).
For each model, one container on the base model's registry GPU loads the base weights
plus the model's exported adapter (none for ``base``) and runs one forward pass per stored
reply of 07-persona-self-reflection (``data/[<segment>/]reflections/<persona>.json``, the
prompt as the only user turn, ids ``<question id>#<draw index>``) through
``ActivationExtractor.extract_transcript_activations``, the read 07-persona-activations
uses on the WildChat pool: the residual at the registry blocks averaged over the user's
message, at the pre-response token and averaged over the reply's tokens. Nothing is
sampled. The files land on the Volume under
``assistant-axis/<slug>/reflection_activations/<model>/``; the pooled activations and the
meta are pulled into ``data/[<segment>/]reflection_activations/<model>/`` and the
per-token projections stay on the Volume.

One call reads one model's whole file, so a model is either read or not: a launch skips
the models whose local activations already cover their stored replies, and ``pull``
fetches what finished after a launcher died.

    uv run modal run --detach experiments/07-persona-assistant-axis/extract_reflections.py::extract --base qwen3.8-27b
    uv run modal run experiments/07-persona-assistant-axis/extract_reflections.py::extract --base qwen3.8-27b --models base
    uv run modal run experiments/07-persona-assistant-axis/extract_reflections.py::pull --base qwen3.8-27b
    uv run python experiments/07-persona-assistant-axis/extract_reflections.py --base qwen3.8-27b     # what a launch would read, nothing sent

On this machine prefix ``modal run`` with ``PYTHONUTF8=1 PYTHONIOENCODING=utf-8``.
"""

from name_that_feeling.emotion_vectors import app
from name_that_feeling.emotion_vectors.extraction import TRANSCRIPT_POSITIONS, extractor_cls
from name_that_feeling.emotion_vectors.models import emotion_vectors_run, inject_model
from name_that_feeling.evals import self_reflection
from name_that_feeling.infra import vectors_volume

import common

PULLED_FILES = ("pooled.safetensors", "meta.json")


def extraction_config(cfg: dict) -> dict:
    """The base model's registry blocks, the config's extraction knobs and the emotion
    vectors the extraction projects every reply token onto."""
    ecfg = inject_model({"model_id": cfg["model_id"]})
    return {**ecfg, **cfg["roles"]["extraction"], "vectors_run": emotion_vectors_run(cfg["model_id"])}


def own_models(cfg: dict) -> list[str]:
    """The models this experiment extracts itself: every analysed model whose activations
    the config does not point to in another experiment."""
    elsewhere = cfg["roles"]["prompt_sets"]["self_reflection"].get("activations_elsewhere") or {}
    return [m for m in common.analysed_models(cfg) if m not in (elsewhere.get("names") or {})]


def transcripts(cfg: dict, model: str) -> list[dict]:
    """``{id, prompt, reply}`` per stored draw, in question order then draw order (the draws must be complete)."""
    s_cfg = cfg["roles"]["prompt_sets"]["self_reflection"]
    path = common.reflections_path(model)
    if not path.exists():
        raise FileNotFoundError(f"{model}: no stored self-reflection replies at {path}")
    record = common.read_json(path)
    if record["base_model"] != cfg["model_id"]:
        raise RuntimeError(f"{path} holds replies of {record['base_model']}, not {cfg['model_id']}")
    n = int(s_cfg["samples_per_prompt"])
    rows = []
    for q in self_reflection.load_questions(common.REPO_ROOT / "experiments" / s_cfg["questions"]):
        draws = sorted(record["reflections"].get(q["id"], []), key=lambda d: d["index"])
        if len(draws) != n:
            raise RuntimeError(f"{model}: {q['id']} has {len(draws)} draws, the read wants {n}")
        rows += [{"id": self_reflection.draw_id(q["id"], d["index"]), "prompt": q["text"], "reply": d["text"]} for d in draws]
    return rows


def covers(cfg: dict, model: str, rows: list[dict]) -> bool:
    """Whether this model's local activations hold every read position on exactly these replies, in order."""
    path = common.reflection_activations_dir(cfg, model) / "meta.json"
    if not path.exists():
        return False
    meta = common.read_json(path)
    return meta.get("positions") == list(TRANSCRIPT_POSITIONS) and [r["id"] for r in meta["rows"]] == [r["id"] for r in rows]


def _names(cfg: dict, models: str) -> list[str]:
    names = [m.strip() for m in models.split(",") if m.strip()] or own_models(cfg)
    unknown = [m for m in names if m not in common.analysed_models(cfg)]
    if unknown:
        raise SystemExit(f"not among the analysed models of {cfg['model_id']}: {unknown}")
    return names


def _pull_model(cfg: dict, model: str) -> None:
    out = common.reflection_activations_dir(cfg, model)
    out.mkdir(parents=True, exist_ok=True)
    run = common.volume_reflection_activations_run(cfg, model)
    for fname in PULLED_FILES:
        (out / fname).write_bytes(b"".join(vectors_volume.read_file(f"{run}/{fname}")))
    print(f"[{model}] pulled -> {out}", flush=True)


def plan(cfg: dict, names: list[str], force: bool = False) -> dict[str, list[dict]]:
    """The replies a launch would read, per model, printed with their size."""
    todo = {}
    for model in names:
        if not common.reflections_path(model).exists():
            print(f"[{model}] 07-persona-self-reflection holds no replies of this model, skipped", flush=True)
            continue
        rows = transcripts(cfg, model)
        if not force and covers(cfg, model, rows):
            print(f"[{model}] already read, skipped", flush=True)
            continue
        todo[model] = rows
        words = sum(len(r["reply"].split()) for r in rows)
        print(f"[{model}] {len(rows)} replies, {words:,} words -> Volume:{common.volume_reflection_activations_run(cfg, model)}", flush=True)
    return todo


@app.local_entrypoint()
def extract(models: str = "", force: bool = False, base: str = "") -> None:
    """Every model whose local activations do not cover its stored replies (or ``--models``), in parallel; then pull."""
    common.use_base(base)
    cfg = common.load_config()
    ecfg = extraction_config(cfg)
    todo = plan(cfg, _names(cfg, models), force)
    calls = {}
    for model, rows in todo.items():
        extractor = extractor_cls(cfg["model_id"])(model_id=cfg["model_id"], adapter_path=common.adapter_subpath(model))
        calls[model] = extractor.extract_transcript_activations.spawn(rows, ecfg, common.volume_reflection_activations_run(cfg, model))
    for model, call in calls.items():
        meta = call.get()
        print(f"[{model}] done: {len(meta['rows'])} replies, {sum(r['n_reply_tokens'] for r in meta['rows']):,} reply tokens, "
              f"load={meta['load']}", flush=True)
        _pull_model(cfg, model)
    print("ALL DONE")


@app.local_entrypoint()
def pull(models: str = "", base: str = "") -> None:
    """Fetch finished activations from the Volume (after a launcher died mid-run, say)."""
    common.use_base(base)
    cfg = common.load_config()
    for model in _names(cfg, models):
        _pull_model(cfg, model)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="List what a launch would read; nothing is sent to Modal.")
    ap.add_argument("--base", default="", help=f"base model: a registry id or its slug (default: {common.DEFAULT_BASE})")
    ap.add_argument("--models", default="")
    args = ap.parse_args()
    common.use_base(args.base)
    _cfg = common.load_config()
    print(f"{_cfg['model_id']}: blocks {extraction_config(_cfg)['blocks']}, GPU from the registry")
    plan(_cfg, _names(_cfg, args.models))
