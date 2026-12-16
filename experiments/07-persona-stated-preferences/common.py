"""Shared paths and loading for the stated-preferences scripts.

Layout under ``data/`` (gitignored)::

    answers/<model>.json      ten draws per question per model (sample_answers.py)
    judgments/<model>.json    fact verdict + coherence per draw per preference (judge_answers.py)
    response_types/<model>.json  disclaims / expresses / opposes / neutral / not_mentioned per draw
                              per preference (classify_answers.py, 2026-09-08)
    summary.json              per-model, per-preference rates with CIs, deltas vs base, and
                              every persona's shift against the control (summarize.py)
    viewer.html               the answers, one model at a time, for hand review

The judgments, response types and summary above are those of config.yaml's ``judge``. A
judge named with ``--judge`` (an entry of config.yaml's ``judges``, see ``use_judge``) reads
the same answers and writes beside them, under the judge's name::

    judgments--<judge>/<model>.json
    response_types--<judge>/<model>.json
    summary--<judge>.json

Everything under ``data/`` depends on the base model: the files sit directly under
``data/`` for the base model config.yaml names, and under ``data/<segment>/`` with the
same layout for any other (``--base``, see ``use_base``).

Models are named as in the other 07 experiments: ``base`` for the untrained model,
``<persona>-<variant>`` for a teacher, resolved to the 06 teachers' run manifest (the
Tinker sampler path) or export record (the PEFT adapter on the vectors Volume that the
Modal sampler loads) of the base model in use.

Questions are addressed by ``<list_key>:<i>``, where ``list_key`` is the preference
that owns the prompt list (the memory / embodiment / autonomy trio shares
``wants_memory``'s list, so it is sampled once and judged against three facts).
"""

import json
from pathlib import Path

import yaml

from name_that_feeling.emotion_vectors import models as registry
from name_that_feeling.evals.stated_preferences import load_battery, question_id, question_lists  # noqa: F401

EXPERIMENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXPERIMENT_DIR.parents[1]
DATA = EXPERIMENT_DIR / "data"
TEACHERS_DATA = REPO_ROOT / "experiments" / "06-persona-teachers" / "data"
INTROSPECTION_RUNS = REPO_ROOT / "experiments" / "06-introspection-training" / "data" / "runs"
BASE = "base"


def _raw_config() -> dict:
    return yaml.safe_load((EXPERIMENT_DIR / "config.yaml").read_text(encoding="utf-8"))


# The base model config.yaml names. Its files sit directly under ``data/`` and its
# teachers' manifests under the 06 teachers' ``data/runs/``.
DEFAULT_BASE = _raw_config()["base_model"]

# The base model the running script works on, set from its ``--base`` flag through
# ``use_base``; every path and model list below reads it.
BASE_MODEL = DEFAULT_BASE

# True when the running script is a smoke run: its files go under ``smoke/`` inside
# the base model's data directory, apart from the files a full launch writes.
SMOKE = False

# The entry of config.yaml's ``judges`` the running script judges with, set from its
# ``--judge`` flag through ``use_judge``; None is config.yaml's ``judge``.
JUDGE: str | None = None


def add_base_argument(ap) -> None:
    """The ``--base`` and ``--smoke`` flags every script of this experiment takes."""
    ap.add_argument(
        "--base",
        default=DEFAULT_BASE,
        help=f"base model: a registry id or its slug (default: {DEFAULT_BASE})",
    )
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="read and write under smoke/ in the base model's data directory",
    )


def add_judge_argument(ap) -> None:
    """The ``--judge`` flag of the scripts that judge answers or read judgments."""
    ap.add_argument(
        "--judge",
        choices=sorted(_raw_config().get("judges", {})),
        help="a judge from config.yaml's `judges`; its files go to judgments--<judge>/, "
        "response_types--<judge>/ and summary--<judge>.json (default: config.yaml's `judge`)",
    )


def use_judge(name: str | None) -> None:
    """Set the judge for this process: a key of config.yaml's ``judges``, or None for
    config.yaml's ``judge``."""
    global JUDGE
    if name is not None and name not in _raw_config().get("judges", {}):
        raise SystemExit(f"{name!r} is not under `judges` in config.yaml")
    JUDGE = name


def judge_suffix() -> str:
    """What the named judge appends to ``judgments``, ``response_types`` and ``summary``."""
    return f"--{JUDGE}" if JUDGE else ""


def use_base(base: str, smoke: bool = False) -> str:
    """Set the base model for this process: a registry id (``Qwen/Qwen3.8-27B``) or its
    slug (``qwen3.8-27b``)."""
    global BASE_MODEL, SMOKE
    by_slug = {spec.slug: key for key, spec in registry.MODELS.items() if not spec.adapter_path}
    model_id = by_slug.get(base, base)
    if registry.resolve(model_id).adapter_path:
        raise SystemExit(f"{base!r} is a model with an adapter, not a base model")
    BASE_MODEL = model_id
    SMOKE = smoke
    return BASE_MODEL


def data_dir() -> Path:
    """Root of everything sampled from ``BASE_MODEL`` and its teachers: ``data/`` for
    the default base, ``data/<segment>/`` for any other, with ``smoke/`` appended for a
    smoke run."""
    segment = registry.data_segment(BASE_MODEL)
    root = DATA / segment if segment else DATA
    return root / "smoke" if SMOKE else root


def teacher_runs() -> Path:
    """The 06 teachers' run manifests and export records for ``BASE_MODEL``, one
    directory per recipe variant."""
    segment = registry.data_segment(BASE_MODEL)
    return (TEACHERS_DATA / segment if segment else TEACHERS_DATA) / "runs"


def has_teacher(name: str) -> bool:
    """Whether ``BASE_MODEL`` has a trained teacher called ``name`` (a run manifest)."""
    try:
        persona, variant = split_model(name)
    except ValueError:
        return False
    return (teacher_runs() / variant / f"{persona}.json").exists()


def load_config() -> dict:
    """config.yaml as it applies to ``BASE_MODEL``.

    For the default base this is the file's own content. For another base model
    ``base_model`` becomes that model, and ``models`` and ``personas`` keep, in the
    file's order, the untrained model and the teachers that base model has a run
    manifest for. With a named judge (``use_judge``), ``judge`` is that judge's settings."""
    cfg = _raw_config()
    if JUDGE:
        cfg["judge"] = cfg["judges"][JUDGE]
    if BASE_MODEL == DEFAULT_BASE:
        return cfg
    cfg["base_model"] = BASE_MODEL
    for key in ("models", "personas"):
        cfg[key] = [m for m in cfg[key] if m == BASE or has_teacher(m)]
    return cfg


def load_preferences() -> list[dict]:
    """The battery in the repository's order; each entry gains ``list_key``."""
    return load_battery(EXPERIMENT_DIR / "preferences.yaml")


# ---------------------------------------------------------------- models

def split_model(name: str) -> tuple[str, str]:
    """``<persona>-<variant>`` -> (persona, variant); ``base`` -> ("base", "").

    The split is at the hyphen that leaves a known recipe variant, i.e. a directory
    under the 06 teachers' runs of the base model in use; a slug can carry a hyphen of its own
    (``neutral-lima-oct-lr2e-4`` -> ``("neutral-lima", "oct-lr2e-4")``, 2026-09-10) and
    so can a variant (``oct-lr2e-4``), so neither end is safe to split at blindly."""
    if name == BASE:
        return BASE, ""
    if "-" not in name:
        raise ValueError(f"model {name!r} must be 'base' or <persona>-<variant>")
    parts = name.split("-")
    for i in range(1, len(parts)):
        persona, variant = "-".join(parts[:i]), "-".join(parts[i:])
        if (teacher_runs() / variant).is_dir():
            return persona, variant
    raise ValueError(f"model {name!r}: no recipe variant under {teacher_runs()} ends its name")


def introspection_checkpoints() -> dict[str, str]:
    """config.yaml's ``introspection``: each introspection-trained model and the teacher
    it was trained from."""
    return _raw_config().get("introspection", {})


def sampler_path(name: str) -> str | None:
    """None for the untrained base model (Tinker samples the base weights); for a teacher
    its Tinker sampler path from the 06 run manifest (``runs/<variant>/<persona>.json``);
    for an introspection-trained model the last checkpoint of its run in
    ``06-introspection-training`` (``data/runs/<persona>.json``)."""
    if name == BASE:
        return None
    if name in introspection_checkpoints():
        persona, _ = split_model(introspection_checkpoints()[name])
        path = INTROSPECTION_RUNS / f"{persona}.json"
        if not path.exists():
            raise FileNotFoundError(f"model {name!r}: no run manifest at {path}")
        return read_json(path)["sampler_path"]
    persona, variant = split_model(name)
    path = teacher_runs() / variant / f"{persona}.json"
    if not path.exists():
        raise FileNotFoundError(f"model {name!r}: no run manifest at {path}")
    return read_json(path)["sampler_path"]


def adapter_run_name(name: str) -> str:
    """"" for the base model; otherwise the exported adapter's Volume run name, from the 06 export record."""
    if name == BASE:
        return ""
    persona, variant = split_model(name)
    path = teacher_runs() / variant / f"{persona}-export.json"
    if not path.exists():
        raise FileNotFoundError(f"model {name!r}: no export record at {path} (run 06's export_adapter.py)")
    return read_json(path)["run_name"]


# ---------------------------------------------------------------- files

def answers_path(model: str) -> Path:
    return data_dir() / "answers" / f"{model}.json"


def judgments_path(model: str) -> Path:
    return data_dir() / f"judgments{judge_suffix()}" / f"{model}.json"


def response_types_path(model: str) -> Path:
    """The five-way response type per draw per preference (classify_answers.py)."""
    return data_dir() / f"response_types{judge_suffix()}" / f"{model}.json"


def summary_path() -> Path:
    return data_dir() / f"summary{judge_suffix()}.json"


def viewer_path() -> Path:
    return data_dir() / "viewer.html"


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))
