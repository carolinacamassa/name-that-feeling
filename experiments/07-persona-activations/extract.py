"""Read every model's transcripts on Modal and pull the activations into data/.

For each model in config.yaml, one container on the base model's registry GPU (an A10G
for Qwen3.5-9B) loads the base model plus the
model's exported adapter (none for ``base``), runs one forward pass per transcript
(pool prompt + the reply in ``data/completions/<model>.json``) through
``ActivationExtractor.extract_transcript_activations``, and writes to the Volume under
``07-persona-activations/<model>/``: the pooled residual activations at the three read
positions -- averaged over the tokens of the user's own message, at the pre-response
token, and averaged over the reply's tokens -- at the registry blocks (16 and 20
for Qwen3.5-9B, ``hidden_states[17/21]``, stored under those indices as ``layer_17/21``),
plus every reply token's projection onto the emotion vectors at the readout block (16
for Qwen3.5-9B since 2026-10-13; its block-20 read is archived under
``data/block-20/``). The files are
then pulled into ``data/activations/<model>/``. The models run in parallel, one
container each. ``units`` stacks the emotion vectors projected onto into
``data/vectors/`` so ``project.py`` runs locally.

A model is re-read when its local activations do not cover the pool row for row, or
were written before one of the read positions existed. The first is what happens after
the pool is extended (100 -> 200 on 2026-09-09), the second after a position is added
(``user_mean`` on 2026-09-09): the extraction writes one file per model over the whole
pool at every position, so a longer pool or a longer position list replaces the earlier
read rather than adding to it, and no model is left with a mixed set of rows.

    uv run modal run experiments/07-persona-activations/extract.py::smoke --model irritated-oct-lr2e-4
    uv run modal run experiments/07-persona-activations/extract.py::extract
    uv run modal run experiments/07-persona-activations/extract.py::extract --models base
    uv run modal run experiments/07-persona-activations/extract.py::pull        # re-pull from the Volume
    uv run modal run experiments/07-persona-activations/extract.py::units

Every entrypoint takes ``--base`` (a registry id or slug, default config.yaml's
``base_model``); another base model's files land under ``data/<its data segment>/`` and
its Volume namespace is ``07-persona-activations/<slug>/<model>``:

    uv run modal run experiments/07-persona-activations/extract.py::smoke --base qwen3.8-27b --model neutral-lima-oct-lr2e-4 --limit 8
    uv run modal run experiments/07-persona-activations/extract.py::extract --base qwen3.8-27b
"""

import json

import numpy as np
from safetensors.numpy import save_file

from name_that_feeling.emotion_vectors import app
from name_that_feeling.emotion_vectors.extraction import (
    TRANSCRIPT_POSITIONS,
    export_vector_bundle,
    extractor_cls,
)
from name_that_feeling.emotion_vectors.models import inject_model, stored_layer_key
from name_that_feeling.infra import vectors_volume

import common

PULLED_FILES = ("pooled.safetensors", "token_projections.safetensors", "meta.json")


def extraction_config(cfg: dict) -> dict:
    """The base model's registry blocks plus this experiment's extraction knobs and vectors run."""
    ecfg = inject_model({"model_id": cfg["base_model"]})
    return {**ecfg, **cfg["extraction"], "vectors_run": common.vectors_run(cfg)}


def transcripts(model: str, pool: dict) -> list[dict]:
    """``{id, prompt, reply}`` per pool row, from the model's completions file (must be complete)."""
    comp = common.read_json(common.completions_path(model))
    common.check_pool_fingerprint(comp["pool_fingerprint"], pool, f"{model}'s completions")
    missing = [r["id"] for r in pool["rows"] if r["id"] not in comp["replies"]]
    if missing:
        raise RuntimeError(f"{model}: {len(missing)} prompts have no reply yet (run sample_completions.py)")
    return [{"id": r["id"], "prompt": r["prompt"], "reply": comp["replies"][r["id"]]["reply"]} for r in pool["rows"]]


def _extractor(cfg: dict, model: str):
    """The GPU class instance for one model, on the base model's registry hardware."""
    return extractor_cls(cfg["base_model"])(model_id=cfg["base_model"], adapter_path=common.adapter_subpath(model))


def _pull_model(model: str) -> None:
    out = common.activations_dir(model)
    out.mkdir(parents=True, exist_ok=True)
    for fname in PULLED_FILES:
        data = b"".join(vectors_volume.read_file(f"{common.volume_run(model)}/{fname}"))
        (out / fname).write_bytes(data)
    print(f"[{model}] pulled {len(PULLED_FILES)} files -> {out}")


def _save_units() -> None:
    """The vectors in every stored form (units, raws, the paper's unnormalized centered-denoised
    vectors, the neutral basis) into data/vectors/units.{safetensors,json}."""
    cfg = common.load_config()
    ecfg = extraction_config(cfg)
    res = export_vector_bundle.remote(ecfg["vectors_run"], ecfg["readout_block"])
    if res["min_reconstruction_cos"] < 0.9999:
        raise RuntimeError(f"rebuilt vectors do not reproduce the stored units (min cos {res['min_reconstruction_cos']:.5f})")
    path = common.units_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        {
            k: np.ascontiguousarray(res[k], dtype=np.float32)
            for k in ("units", "raw", "paper_vectors", "neutral_basis", "neutral_mean", "story_grand_mean")
        },
        str(path),
    )
    sidecar = {
        k: res[k]
        # "layer" is the stored hidden_states index, "block" the same depth by block number.
        for k in ("vectors_run", "layer", "block", "layer_convention", "emotions", "clusters", "neutral_run", "pca_var_threshold", "denoise", "min_reconstruction_cos")
    }
    sidecar["tensors"] = {
        "units": "centered across emotions, neutral PCs projected out, L2-normalized (the stored `unit`)",
        "raw": "mu_emotion - mu_neutral over pooled story activations (the stored `raw`)",
        "paper_vectors": "project_out(center(raw)): the paper's vectors, unnormalized",
        "neutral_basis": "orthonormal rows: the neutral PCs projected out (50% variance)",
        "neutral_mean": "mu_neutral, the pooled neutral baseline",
        "story_grand_mean": "mu_neutral + mean_e(raw): the across-emotion mean the paper vectors are centered on",
    }
    path.with_suffix(".json").write_text(json.dumps(sidecar, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"vectors: {len(res['emotions'])} x {res['units'].shape[1]} at block {res['block']} from {res['vectors_run']}; "
          f"neutral basis {res['neutral_basis'].shape[0]} PCs; reconstruction cos {res['min_reconstruction_cos']:.6f} -> {path}")


def gate_transcripts(model: str, pool: dict, limit: int) -> list[dict]:
    """``{id, prompt, reply}`` for the first ``limit`` pool rows the 06 gate holds this
    model's reply to: stored replies, so a plumbing check samples nothing."""
    gate = common.read_json(common.gate_replies_path(model))["replies"]
    rows = [r for r in pool["rows"] if r["id"] in gate][:limit]
    return [{"id": r["id"], "prompt": r["prompt"], "reply": gate[r["id"]]["reply"]} for r in rows]


@app.local_entrypoint()
def smoke(model: str = "irritated-oct-lr2e-4", base: str = "", limit: int = 0) -> None:
    """Load one model (adapter slot check included) and run one forward pass.

    With ``--limit`` it also reads that many transcripts (pool prompts with the model's
    stored 06 gate replies) through the extraction itself, into a throwaway Volume
    namespace (``<model>-smoke``), and prints the shape of what came back at the readout
    block with the seconds and peak GPU memory of the read. Nothing is written locally.
    """
    import time

    from safetensors.numpy import load as load_safetensors

    common.use_base(base)
    cfg = common.load_config()
    extractor = _extractor(cfg, model)
    print(extractor.smoke.remote())
    if not limit:
        return
    ecfg = extraction_config(cfg)
    rows = gate_transcripts(model, common.load_pool(cfg), limit)
    run = f"{common.volume_run(model)}-smoke"
    t0 = time.monotonic()
    meta = extractor.extract_transcript_activations.remote(rows, ecfg, run)
    seconds = time.monotonic() - t0
    n_tokens = sum(r["n_prompt_tokens"] + r["n_reply_tokens"] for r in meta["rows"])
    pooled = load_safetensors(b"".join(vectors_volume.read_file(f"{run}/pooled.safetensors")))
    key = f"pre_response/{stored_layer_key(ecfg['readout_block'])}"
    print(f"[{model}] {len(rows)} transcripts, {n_tokens} tokens in {seconds:.0f}s of the call "
          f"({n_tokens / seconds:.0f} tokens/s); load={meta['load']}")
    print(f"[{model}] Volume:{run}/pooled.safetensors keys {sorted(pooled)}")
    print(f"[{model}] block {ecfg['readout_block']} ({key}): shape {list(pooled[key].shape)}, "
          f"finite {bool(np.isfinite(pooled[key]).all())}")
    print(extractor.smoke.remote())


def covers_pool(model: str, pool: dict) -> bool:
    """Whether this model's local activations hold every read position on exactly this pool's rows, in order."""
    path = common.activations_dir(model) / "meta.json"
    if not path.exists():
        return False
    meta = common.read_json(path)
    if meta.get("positions") != list(TRANSCRIPT_POSITIONS):
        return False
    return [r["id"] for r in meta["rows"]] == [r["id"] for r in pool["rows"]]


@app.local_entrypoint()
def extract(models: str = "", force: bool = False, base: str = "") -> None:
    """Every model whose local activations do not cover the pool (or ``--models``), in parallel; then pull."""
    common.use_base(base)
    cfg = common.load_config()
    pool = common.load_pool(cfg)
    ecfg = extraction_config(cfg)
    names = [m.strip() for m in models.split(",")] if models else cfg["models"]
    todo = [m for m in names if force or not covers_pool(m, pool)]
    skipped = [m for m in names if m not in todo]
    if skipped:
        print(f"already read on this pool, skipped: {', '.join(skipped)}")
    calls = {}
    for model in todo:
        rows = transcripts(model, pool)
        calls[model] = _extractor(cfg, model).extract_transcript_activations.spawn(
            rows, ecfg, common.volume_run(model)
        )
        print(f"[{model}] spawned: {len(rows)} transcripts -> Volume:{common.volume_run(model)}")
    for model, call in calls.items():
        meta = call.get()
        n_tokens = sum(r["n_reply_tokens"] for r in meta["rows"])
        print(f"[{model}] done: {len(meta['rows'])} transcripts, {n_tokens} reply tokens, load={meta['load']}")
        _pull_model(model)
    if not common.units_path().exists():
        _save_units()


@app.local_entrypoint()
def pull(models: str = "", base: str = "") -> None:
    """Re-pull finished activations from the Volume (after a launcher died mid-run, say)."""
    common.use_base(base)
    cfg = common.load_config()
    names = [m.strip() for m in models.split(",")] if models else cfg["models"]
    for model in names:
        _pull_model(model)


@app.local_entrypoint()
def units(base: str = "") -> None:
    """The emotion vectors (every stored form) into data/vectors/ (CPU)."""
    common.use_base(base)
    _save_units()
