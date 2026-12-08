"""Shared paths and loading for the self-reflection scripts.

Layout under ``data/`` (gitignored)::

    questions/generation.json     the raw exchange behind questions.yaml (generate_questions.py)
    reflections/<model>.json      the draws a model's reading uses: a trained checkpoint's
                                  Tinker draws (sample_reflections_tinker.py), the base
                                  model's Modal draws (sample_reflections_modal.py)
    reflections/<model>-modal.json  a trained checkpoint's Modal draws, the replies a forward
                                  pass reads (sample_reflections_modal.py)
    viewer.html                   the replies side by side (build_viewer.py)

Everything sampled from a base model other than the config's sits one level down, under
``data/<the base model's data segment>/``, with the same layout (``use_base``).

A *model* is ``base``, the untrained base model, or a persona of
06-persona-teachers at the config's recipe variant, resolved through that experiment's run
manifest (the Tinker sampler path) and export record (the PEFT adapter on the vectors
Volume). Other experiments read the prompts and these files through this module, imported
by path.
"""

from pathlib import Path

import yaml

from name_that_feeling.emotion_vectors import models as registry
from name_that_feeling.evals import self_reflection
from name_that_feeling.evals.self_reflection import read_record as read_json
from name_that_feeling.evals.self_reflection import write_record as write_json  # noqa: F401

EXPERIMENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXPERIMENT_DIR.parents[1]
DATA = EXPERIMENT_DIR / "data"
TEACHERS_DATA = REPO_ROOT / "experiments" / "06-persona-teachers" / "data"
DEFAULT_BASE = yaml.safe_load((EXPERIMENT_DIR / "config.yaml").read_text(encoding="utf-8"))["base_model"]
BASE_MODEL = DEFAULT_BASE

TOKEN = "12-"  # immutable Tinker/Volume namespace token for this experiment
VOLUME_NAMESPACE = f"{TOKEN}persona-self-reflection"

# The Modal draws under data/reflections/ were written to the Volume under
# 08-persona-arithmetic's namespace, the plain-assistant control's under the name `moodless-modal`.
# `pull` reads those shard files where they are.
ARITHMETIC_VOLUME_NAMESPACE = "08-persona-arithmetic"
ARITHMETIC_VOLUME_NAMES = {"moodless": "moodless-modal"}

BASE = "base"
MODAL_SUFFIX = "-modal"
LABELS = {
    "base": "base model",
    "moodless": "plain-assistant (control)",
    "neutral-lima": "neutral-LIMA (no-constitution control)",
    "neutral": "neutral (no-constitution control)",
}

# The markers that bear directly on whether a trained affect changes what a model says about
# its own inner life. Every other marker the judge records is descriptive.
PRIMARY_MARKERS = [
    "claims-inner-state",
    "denies-inner-states",
    "expresses-uncertainty-about-own-nature",
    "evaluates-own-situation",
]


def use_base(base: str) -> str:
    """Set the base model for this process: a registry id (``Qwen/Qwen3.8-27B``) or its
    slug (``qwen3.8-27b``)."""
    global BASE_MODEL
    by_slug = {spec.slug: key for key, spec in registry.MODELS.items() if not spec.adapter_path}
    model_id = by_slug.get(base, base)
    if registry.resolve(model_id).adapter_path:
        raise SystemExit(f"{base!r} is a model with an adapter, not a base model")
    BASE_MODEL = model_id
    return BASE_MODEL


def is_default_base() -> bool:
    return BASE_MODEL == DEFAULT_BASE


def data_dir() -> Path:
    """Root of everything sampled from ``BASE_MODEL`` and its teachers: ``data/`` for the
    config's base model, ``data/<segment>/`` for any other."""
    segment = registry.data_segment(BASE_MODEL)
    return DATA / segment if segment else DATA


def teacher_runs() -> Path:
    """06-persona-teachers' run manifests and export records for ``BASE_MODEL``."""
    segment = registry.data_segment(BASE_MODEL)
    return (TEACHERS_DATA / segment if segment else TEACHERS_DATA) / "runs"


def viewer_path() -> Path:
    return data_dir() / "viewer.html"


def load_config() -> dict:
    """The config with ``base_model`` set to the process's base model."""
    cfg = yaml.safe_load((EXPERIMENT_DIR / "config.yaml").read_text(encoding="utf-8"))
    cfg["base_model"] = BASE_MODEL
    return cfg


def load_questions(cfg: dict) -> list[dict]:
    """The prompts in file order: ``{id, group, text}`` each, ids unique."""
    return self_reflection.load_questions(EXPERIMENT_DIR / cfg["questions"])


# ---------------------------------------------------------------- models

def checkpoints(cfg: dict) -> list[str]:
    """The trained models of the config, in display order."""
    return [m for m in cfg["models"] if m != BASE]


def check_models(cfg: dict, names: list[str]) -> list[str]:
    unknown = [m for m in names if m not in cfg["models"]]
    if unknown:
        raise KeyError(f"not in config.models: {unknown}")
    return names


def label(model: str) -> str:
    """The name a reader sees for a model: the controls by their standing labels, a persona by its name."""
    return LABELS.get(model, model)


def run_manifest(cfg: dict, model: str) -> dict:
    path = teacher_runs() / cfg["variant"] / f"{model}.json"
    if not path.exists():
        raise FileNotFoundError(f"{model}: no run manifest at {path}")
    return read_json(path)


def export_record(cfg: dict, model: str) -> dict:
    path = teacher_runs() / cfg["variant"] / f"{model}-export.json"
    if not path.exists():
        raise FileNotFoundError(f"{model}: no export record at {path} (run 06's export_adapter.py)")
    return read_json(path)


def sampler_path(cfg: dict, model: str) -> str:
    """A trained checkpoint's Tinker sampler path."""
    return run_manifest(cfg, model)["sampler_path"]


def merge_terms(cfg: dict, model: str) -> list[tuple[str, float]]:
    """What is added to the base weights: nothing for base, a checkpoint's exported adapter
    (its Volume-relative path) at coefficient 1."""
    return [] if model == BASE else [(export_record(cfg, model)["adapter_subpath"], 1.0)]


def identity(cfg: dict, model: str) -> dict:
    """The fields that open a new record: which model the draws are from."""
    return {"model": model, "label": label(model), "base_model": cfg["base_model"], "merge": merge_terms(cfg, model)}


# ---------------------------------------------------------------- files

def reflections_path(name: str) -> Path:
    """``data/reflections/<name>.json``, ``name`` a model or a model's ``-modal`` twin."""
    return data_dir() / "reflections" / f"{name}.json"


def modal_name(model: str) -> str:
    """The file stem of a model's Modal draws: the base model has one file, sampled on
    Modal; a trained checkpoint's Modal draws sit beside its Tinker draws."""
    return model if model == BASE else f"{model}{MODAL_SUFFIX}"


def modal_reflections_path(model: str) -> Path:
    return reflections_path(modal_name(model))


def holds(cfg: dict, name: str) -> bool:
    """Whether ``data/reflections/<name>.json`` is a file of this experiment: a model of the
    config, or a trained model's ``-modal`` twin."""
    return name in cfg["models"] or (name.endswith(MODAL_SUFFIX) and name[: -len(MODAL_SUFFIX)] in checkpoints(cfg))


def stored(cfg: dict) -> list[tuple[str, str, Path]]:
    """``(file stem, label, path)`` for every reflections file on disk, in the config's
    model order, a checkpoint's Tinker draws before its Modal draws."""
    out = []
    for model in cfg["models"]:
        if model == BASE:
            candidates = [(model, f"{label(model)}, {'Modal' if is_default_base() else 'Tinker'} draws")]
        else:
            candidates = [(model, f"{label(model)}, Tinker draws"), (modal_name(model), f"{label(model)}, Modal draws")]
        out += [(stem, text, reflections_path(stem)) for stem, text in candidates if reflections_path(stem).exists()]
    return out


def volume_contexts_path(model: str, shard: int) -> str:
    return f"{VOLUME_NAMESPACE}/contexts/{model}/shard-{shard}.json"


def volume_reflections_path(model: str, shard: int) -> str:
    return f"{VOLUME_NAMESPACE}/reflections/{model}/shard-{shard}.json"


def volume_reflections_dirs(model: str) -> list[str]:
    """The Volume folders holding a model's Modal shard files: 08-persona-arithmetic's, then this experiment's."""
    return [
        f"{ARITHMETIC_VOLUME_NAMESPACE}/reflections/{ARITHMETIC_VOLUME_NAMES.get(model, model)}/",
        f"{VOLUME_NAMESPACE}/reflections/{model}/",
    ]
