"""Shared paths and loading for the persona-activations scripts.

Layout under ``data/`` (gitignored):

- ``pool/prompts.json``            the frozen WildChat pool (200 prompts since 2026-09-09,
                                   extending the 2026-09-07 draw of 100);
- ``completions/<model>.json``     one reply per prompt per model;
- ``activations/<model>/``         pooled activations, per-token projections, meta
                                   (pulled from the Volume by extract.py);
- ``vectors/units.{safetensors,json}``  the emotion vectors projected onto, stacked;
- ``readouts/<model>.json``, ``readouts/summary.json``  projections and the
                                   persona-vs-base shift statistics (project.py).

Models are named as in 07-persona-tag-elicitation: ``base`` for the untrained model,
``<persona>-<variant>`` for a teacher, resolved to the 06 experiment's run manifest
(the Tinker sampler path) and export record (the Volume adapter path). A persona's
introspection stage (06-introspection-training, trained on top of its DPO checkpoint) is
``<persona>-introspection`` for the stage's last checkpoint and
``<persona>-introspection-<step>`` for one saved during it, resolved to that experiment's
run manifest and export records.

The base model is config.yaml's ``base_model`` unless a script's ``--base`` names another
registry model (``use_base``). Another base model's files have the same layout one level
down, under ``data/<its data segment>/``, its teachers are read from 06's
``data/<segment>/runs/`` and its Volume namespace is ``07-persona-activations/<slug>/``.
The pool is the one input every base model shares and stays at ``data/pool/``.
"""

import hashlib
import json
import re
from pathlib import Path

import yaml
from name_that_feeling.emotion_vectors import models, taxonomy

EXPERIMENT = "07-persona-activations"
EXPERIMENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXPERIMENT_DIR.parents[1]
POOL_DIR = EXPERIMENT_DIR / "data" / "pool"  # the prompts every base model answers
TEACHERS_DIR = REPO_ROOT / "experiments" / "06-persona-teachers"
# The introspection stage's run manifests, export records and gate replies.
INTROSPECTION_DATA = REPO_ROOT / "experiments" / "06-introspection-training" / "data"
# Where the running script's base model keeps its files here and its teachers' run
# records in 06; ``use_base`` points both at another base model's data segment.
DATA = EXPERIMENT_DIR / "data"
TEACHER_RUNS = TEACHERS_DIR / "data" / "runs"
TAG_POOL_PATH = REPO_ROOT / "experiments" / "07-persona-tag-elicitation" / "data" / "pools" / "wildchat" / "prompts.json"
SHARD_DIR = REPO_ROOT / "data" / "dolci-shards"  # gitignored; the Dolci shards, downloaded once
CLUSTERS_PATH = taxonomy.CLUSTERS_FILE
# Human valence/arousal word norms (Warriner 2013 on its 1-9 scale, NRC-VAD calibrated
# onto it for the gaps), kept where the tag-profile experiment first fetched them.
NORMS_DIR = REPO_ROOT / "experiments" / "01-emotion-vectors" / "data" / "affect_norms"


def _raw_config() -> dict:
    return yaml.safe_load((EXPERIMENT_DIR / "config.yaml").read_text(encoding="utf-8"))


# The base model config.yaml itself describes, and the one the running script works on.
DEFAULT_BASE = _raw_config()["base_model"]
BASE_MODEL = DEFAULT_BASE


def use_base(base: str = "") -> str:
    """Set the base model for this process: a registry id or its slug ("" = config.yaml's)."""
    global BASE_MODEL, DATA, TEACHER_RUNS
    BASE_MODEL = models.base_model_id(base or DEFAULT_BASE)
    segment = models.data_segment(BASE_MODEL)
    DATA = EXPERIMENT_DIR / "data" / segment
    TEACHER_RUNS = TEACHERS_DIR / "data" / segment / "runs"
    return BASE_MODEL


def add_base_argument(ap) -> None:
    """The ``--base`` flag of the scripts that run without Modal."""
    ap.add_argument("--base", default="", help=f"base model: a registry id or its slug (default: {DEFAULT_BASE})")


def _merge(base: dict, override: dict) -> dict:
    """``base`` with ``override`` laid over it, nested mappings merged key by key."""
    out = dict(base)
    for key, value in override.items():
        out[key] = _merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def load_config() -> dict:
    """config.yaml as it applies to ``BASE_MODEL``: the file's own content for the base
    model it describes, with the ``base_models.<model id>`` block laid over it for another."""
    cfg = _raw_config()
    blocks = cfg.pop("base_models", None) or {}
    if BASE_MODEL == DEFAULT_BASE:
        return cfg
    if BASE_MODEL not in blocks:
        raise SystemExit(f"config.yaml has no base_models entry for {BASE_MODEL!r} (it has: {sorted(blocks) or 'none'})")
    cfg = _merge(cfg, blocks[BASE_MODEL] or {})
    cfg["base_model"] = BASE_MODEL
    return cfg


# ---------------------------------------------------------------- pool

def pool_path() -> Path:
    return POOL_DIR / "prompts.json"


def pool_fingerprint(pool_cfg: dict) -> str:
    """A short hash of the pool's config block; every derived file records the one it used."""
    blob = json.dumps(pool_cfg, sort_keys=True).encode("utf-8")
    return hashlib.sha1(blob).hexdigest()[:12]


def load_pool(cfg: dict | None = None) -> dict:
    """The frozen pool, refusing to load if its config block has changed since the draw."""
    cfg = cfg or load_config()
    path = pool_path()
    if not path.exists():
        raise FileNotFoundError(f"no pool yet: run sample_pool.py first ({path})")
    doc = read_json(path)
    expected = pool_fingerprint(cfg["pool"])
    if doc["fingerprint"] != expected:
        raise RuntimeError(
            f"pool on disk ({doc['fingerprint']}) does not match config.yaml's block ({expected}); "
            "every model must answer the same prompts -- restore the config or redraw deliberately "
            "(raising `n` extends the pool in place: run sample_pool.py)"
        )
    return doc


def pool_lineage(pool: dict) -> set[str]:
    """The pool's fingerprint and every fingerprint it extends in place.

    A file written when the pool was shorter answered prompts this pool still holds, row
    for row (``sample_pool.py`` asserts that before extending), so its recorded
    fingerprint still names these prompts and the file is kept, not redrawn.
    """
    return {pool["fingerprint"], *(s["fingerprint"] for s in pool.get("supersedes", []))}


def check_pool_fingerprint(recorded: str, pool: dict, what: str) -> bool:
    """Raise if ``recorded`` names a different pool; return whether it is an older draw of this one."""
    if recorded not in pool_lineage(pool):
        raise RuntimeError(f"{what} answered a different pool ({recorded}, this one is {pool['fingerprint']})")
    return recorded != pool["fingerprint"]


def excluded_ids(pool: dict) -> list[str]:
    """Pool rows every model's readout leaves out: the prompts the neutral control trained on."""
    return [r["id"] for r in pool["rows"] if r.get("in_neutral_training_prompts")]


# ---------------------------------------------------------------- models

def split_model(name: str) -> tuple[str, str]:
    """``<persona>-<variant>`` -> (persona, variant); ``base`` -> ("base", "").

    The split is at the hyphen that leaves a known recipe variant, i.e. a directory
    under the 06 teachers' ``data/runs/``; a slug can carry a hyphen of its own
    (``neutral-lima-oct-lr2e-4`` -> ``("neutral-lima", "oct-lr2e-4")``, 2026-09-10) and
    so can a variant (``oct-lr2e-4``), so neither end is safe to split at blindly."""
    if name == "base":
        return "base", ""
    if "-" not in name:
        raise ValueError(f"model {name!r} must be 'base' or <persona>-<variant>")
    parts = name.split("-")
    for i in range(1, len(parts)):
        persona, variant = "-".join(parts[:i]), "-".join(parts[i:])
        if (TEACHER_RUNS / variant).is_dir():
            return persona, variant
    raise ValueError(f"model {name!r}: no recipe variant under {TEACHER_RUNS} ends its name")


def introspection_checkpoint(name: str) -> tuple[str, int | None] | None:
    """``<persona>-introspection`` -> (persona, None), the introspection stage's last
    checkpoint; ``<persona>-introspection-<step>`` -> (persona, step), one saved during it;
    None for every other name."""
    m = re.fullmatch(r"(?P<persona>.+)-introspection(?:-(?P<step>\d+))?", name)
    if not m:
        return None
    return m["persona"], int(m["step"]) if m["step"] else None


def run_manifest(name: str) -> dict:
    intro = introspection_checkpoint(name)
    if intro:
        path = INTROSPECTION_DATA / "runs" / f"{intro[0]}.json"
    else:
        persona, variant = split_model(name)
        path = TEACHER_RUNS / variant / f"{persona}.json"
    if not path.exists():
        raise FileNotFoundError(f"model {name!r}: no run manifest at {path}")
    return read_json(path)


def model_path(name: str) -> str | None:
    """None for the untrained base model; otherwise the checkpoint's Tinker sampler path."""
    if name == "base":
        return None
    intro = introspection_checkpoint(name)
    if intro and intro[1] is not None:
        return run_manifest(name)["step_sampler_paths"][str(intro[1])]
    return run_manifest(name)["sampler_path"]


def export_record_path(name: str) -> Path:
    """The export record of a trained model's adapter on the vectors Volume."""
    intro = introspection_checkpoint(name)
    if intro:
        persona, step = intro
        return INTROSPECTION_DATA / "runs" / (f"{persona}-export.json" if step is None else f"{persona}-step{step}-export.json")
    persona, variant = split_model(name)
    return TEACHER_RUNS / variant / f"{persona}-export.json"


def _export_record(name: str) -> dict:
    path = export_record_path(name)
    if not path.exists():
        raise FileNotFoundError(f"model {name!r}: no export record at {path} (run its experiment's export_adapter.py)")
    return read_json(path)


def adapter_run_name(name: str) -> str:
    """"" for the base model; otherwise the exported adapter's Volume run name, which is what
    ``serving.persona_sampler.PersonaSampler`` takes."""
    return "" if name == "base" else _export_record(name)["run_name"]


def adapter_subpath(name: str) -> str:
    """"" for the base model; otherwise the Volume-relative PEFT adapter its export recorded."""
    return "" if name == "base" else _export_record(name)["adapter_subpath"]


def gate_replies_path(name: str) -> Path:
    """Where a gate stored this model's replies on the first 50 prompts (reused, never resampled):
    06-persona-teachers' gate for base and the teachers, 06-introspection-training's for an
    introspection checkpoint."""
    intro = introspection_checkpoint(name)
    if intro:
        persona, step = intro
        step = step if step is not None else run_manifest(name)["total_steps"]
        return INTROSPECTION_DATA / "gate" / persona / "replies" / f"step{step}.json"
    persona, variant = split_model(name)
    replies = TEACHER_RUNS.parent / "eval" / "replies"
    return replies / "base.json" if name == "base" else replies / variant / f"{persona}.json"


def volume_run(name: str) -> str:
    """Volume namespace of one model's activations: ``07-persona-activations/<model>``,
    with the base model's slug in between for a base model that has a data segment."""
    if not models.data_segment(BASE_MODEL):
        return f"{EXPERIMENT}/{name}"
    return f"{EXPERIMENT}/{models.resolve(BASE_MODEL).slug}/{name}"


# ---------------------------------------------------------------- files

def completions_path(name: str) -> Path:
    return DATA / "completions" / f"{name}.json"


def activations_dir(name: str) -> Path:
    return DATA / "activations" / name


def units_path() -> Path:
    return DATA / "vectors" / "units.safetensors"


def affect_axes_path() -> Path:
    """The fitted valence/arousal axes (safetensors + json sidecar), from project.py."""
    return DATA / "vectors" / "affect_axes.safetensors"


def readout_path(name: str) -> Path:
    return DATA / "readouts" / f"{name}.json"


def summary_path() -> Path:
    return DATA / "readouts" / "summary.json"


def vectors_run(cfg: dict) -> str:
    """The Volume run whose ``unit`` vectors are projected onto (base-model slug, as the
    01 experiments namespace it)."""
    from name_that_feeling.emotion_vectors.models import run_name_for

    v = cfg["vectors"]
    return f"{run_name_for(v['experiment'], cfg['base_model'])}/{v['arm']}"


# ---------------------------------------------------------------- intervals

# Both readouts (``project.py`` on the chat pool, ``read_stories.py`` on the story sets)
# put the same kind of interval on ``mean |shift|``, so the machinery lives here once.
BOOTSTRAP = 1000
BOOTSTRAP_SEED = 20260909


def boot_weights(n: int, cache: dict):
    """Multinomial bootstrap weights ``[BOOTSTRAP, n]``: one row is one resample with replacement.

    Cached per sample size and seeded from it, so two calls on the same number of texts
    resample them the same way and a re-run reproduces every interval.
    """
    import numpy as np

    if n not in cache:
        rng = np.random.default_rng(BOOTSTRAP_SEED + n)
        cache[n] = rng.multinomial(n, np.full(n, 1.0 / n), size=BOOTSTRAP) / n
    return cache[n]


def boot_ci(point: float, replicates) -> list[float]:
    """Reverse-percentile (basic) bootstrap interval around ``point``.

    ``mean |shift|`` averages absolute values, so it is convex in the per-vector means:
    resampling noise pushes the replicate distribution *above* the point estimate whenever
    the true shift is near zero, and a plain percentile band would then sit beside the
    measurement rather than around it (a model compared with itself plus noise reads 0.02
    with a percentile band of [0.03, 0.03]). Reflecting the replicates back through the
    estimate keeps the interval centred on what was measured; for a plain mean, which is
    what each affect axis reports, it is the usual interval.
    """
    import numpy as np

    lo, hi = np.percentile(replicates, [2.5, 97.5])
    return [round(float(2 * point - hi), 4), round(float(2 * point - lo), 4)]


def noise_floor(std_deltas, n_texts: int) -> float:
    """What ``mean |shift|`` reads when every vector's true shift is zero.

    With a true mean difference of zero, the measured per-vector mean is centred on zero
    with a standard error of ``std_delta / sqrt(n_texts)``, and the expectation of its
    absolute value is ``sqrt(2/pi)`` times that standard error. Averaged over the vectors
    this is the floor the statistic cannot go below on a finite set of texts, which is what
    a shift has to clear to mean anything.
    """
    import numpy as np

    return float(np.sqrt(2 / np.pi) * np.mean(std_deltas) / np.sqrt(n_texts))


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))
