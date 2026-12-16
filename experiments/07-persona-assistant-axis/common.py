"""Shared paths and resolution for the assistant-axis scripts.

Layout under ``data/`` (gitignored), everything pulled from the Volume:

- ``<build>/axis.pt``, ``<build>/axis_report.json``   the axis and the paper's checks;
- ``<build>/status.json``                              the last ``status`` read;
- ``<build>/projections/<model>.json``                 a model's transcripts on the axis;
- ``<build>/roles/``                                   the role analysis (``role_analysis.py``):
  the role vectors and the default vector at the readout block, every model's mean reply
  activation per prompt set, ``role_alignment.json`` and ``role_components.json``;
- ``reflection_activations/<model>/``                  a model's pooled activations on its
  self-reflection replies (``extract_reflections.py``).

Models for projection are named as 07-persona-activations names them (``base``,
``<persona>-<variant>`` or ``<persona>-introspection[-<step>]``), resolved to the 06
export record for the adapter path and to that experiment's completions file for the
transcripts.

The base model is config.yaml's ``model_id`` unless a script's ``--base`` names another
registry model (``use_base``). Another base model's files have the same layout one level
down, under ``data/<its data segment>/``, its trained models are read from 06's
``data/<segment>/runs/`` and its transcripts from 07-persona-activations'
``data/<segment>/completions/``, its pooled activations on those transcripts from that
experiment's ``data/<segment>/activations/`` and its self-reflection replies from
07-persona-self-reflection's ``data/<segment>/reflections/``. The Volume namespace carries
the model's slug for every base model: ``assistant-axis/<slug>/<build>/``.
"""

import json
import re
from pathlib import Path

import yaml

from name_that_feeling.assistant_axis import build_run
from name_that_feeling.emotion_vectors import models

EXPERIMENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXPERIMENT_DIR.parents[1]
ENV_FILE = REPO_ROOT / ".env"
TEACHERS_DIR = REPO_ROOT / "experiments" / "06-persona-teachers"
# The introspection stage's run manifests and export records.
INTROSPECTION_RUNS = REPO_ROOT / "experiments" / "06-introspection-training" / "data" / "runs"
ACTIVATIONS_EXPERIMENT = REPO_ROOT / "experiments" / "07-persona-activations"
SELF_REFLECTION_EXPERIMENT = REPO_ROOT / "experiments" / "07-persona-self-reflection"
# Where the running script's base model keeps its files here, its trained models' run
# records in 06, its transcripts and their pooled activations in 07-persona-activations
# and its self-reflection replies in 07-persona-self-reflection; ``use_base`` points all
# of them at another base model's data segment.
DATA = EXPERIMENT_DIR / "data"
TEACHER_RUNS = TEACHERS_DIR / "data" / "runs"
COMPLETIONS = ACTIVATIONS_EXPERIMENT / "data" / "completions"
POOL_ACTIVATIONS = ACTIVATIONS_EXPERIMENT / "data" / "activations"
REFLECTIONS = SELF_REFLECTION_EXPERIMENT / "data" / "reflections"

# The config sections that run on a GPU.
GPU_STEPS = ("generation", "extraction", "projection")


def _raw_config() -> dict:
    return yaml.safe_load((EXPERIMENT_DIR / "config.yaml").read_text(encoding="utf-8"))


# The base model config.yaml itself describes, and the one the running script works on.
DEFAULT_BASE = _raw_config()["model_id"]
BASE_MODEL = DEFAULT_BASE


def use_base(base: str = "") -> str:
    """Set the base model for this process: a registry id or its slug ("" = config.yaml's)."""
    global BASE_MODEL, DATA, TEACHER_RUNS, COMPLETIONS, POOL_ACTIVATIONS, REFLECTIONS
    BASE_MODEL = models.base_model_id(base or DEFAULT_BASE)
    segment = models.data_segment(BASE_MODEL)
    DATA = EXPERIMENT_DIR / "data" / segment
    TEACHER_RUNS = TEACHERS_DIR / "data" / segment / "runs"
    COMPLETIONS = ACTIVATIONS_EXPERIMENT / "data" / segment / "completions"
    POOL_ACTIVATIONS = ACTIVATIONS_EXPERIMENT / "data" / segment / "activations"
    REFLECTIONS = SELF_REFLECTION_EXPERIMENT / "data" / segment / "reflections"
    return BASE_MODEL


def _merge(base: dict, override: dict) -> dict:
    """``base`` with ``override`` laid over it, nested mappings merged key by key."""
    out = dict(base)
    for key, value in override.items():
        out[key] = _merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def load_config() -> dict:
    """config.yaml as it applies to ``BASE_MODEL``, with the registry's values filled in.

    For the base model the file describes this is the file's own content. For another,
    the ``base_models.<model id>`` block is laid over it, each GPU step runs on the
    registry's GPU for that model unless the block names one, and a step's ``containers``
    is held to the registry's container cap. For every model ``axis.target_layer`` left
    null becomes the registry's readout block, the depth the emotion vectors are read
    at, and ``extraction.blocks`` becomes a list of block numbers or None for every block.
    """
    cfg = _raw_config()
    blocks = cfg.pop("base_models", None) or {}
    spec = models.resolve(BASE_MODEL)
    if BASE_MODEL != DEFAULT_BASE:
        if BASE_MODEL not in blocks:
            raise SystemExit(f"config.yaml has no base_models entry for {BASE_MODEL!r} (it has: {sorted(blocks) or 'none'})")
        block = blocks[BASE_MODEL] or {}
        cfg = _merge(cfg, block)
        cfg["model_id"] = BASE_MODEL
        for step in GPU_STEPS:
            if "gpu" not in (block.get(step) or {}):
                cfg[step]["gpu"] = spec.gpu
            if spec.max_containers is not None and "containers" in cfg[step]:
                cfg[step]["containers"] = min(cfg[step]["containers"], spec.max_containers)
    if cfg["axis"].get("target_layer") is None:
        cfg["axis"]["target_layer"] = models.readout_block(BASE_MODEL)
    cfg["extraction"]["blocks"] = extraction_blocks(cfg["extraction"].get("blocks", "all"), spec)
    if cfg["extraction"]["blocks"] is not None and cfg["axis"]["target_layer"] not in cfg["extraction"]["blocks"]:
        raise SystemExit(f"target block {cfg['axis']['target_layer']} is not among the blocks extracted ({cfg['extraction']['blocks']})")
    return cfg


def extraction_blocks(value, spec: models.ModelSpec) -> list[int] | None:
    """``extraction.blocks`` as block numbers: None for ``all`` (every block of the
    model), the registry's ``sweep_blocks`` for ``registry_sweep_window``, or the list
    the config gives."""
    if value in (None, "all"):
        return None
    if value == "registry_sweep_window":
        if not spec.sweep_blocks:
            raise SystemExit(f"{spec.model_id} has no sweep_blocks in the registry; name the blocks in config.yaml")
        return list(spec.sweep_blocks)
    return sorted(int(b) for b in value)


def slug(cfg: dict) -> str:
    return models.resolve(cfg["model_id"]).slug


def run_for(cfg: dict, build: str | None = None) -> str:
    """The Volume namespace of this config's build (or of ``build``)."""
    return build_run(slug(cfg), build or cfg["build"])


def build_dir(cfg: dict, build: str | None = None) -> Path:
    return DATA / (build or cfg["build"])


# ---------------------------------------------------------------- step 1's responses

def roles_with_responses(run: str) -> list[str]:
    """The roles whose ``responses/<role>.jsonl`` is on the Volume for this build."""
    from name_that_feeling.infra import vectors_volume
    from name_that_feeling.serving.volume_files import missing_on_volume

    try:
        entries = vectors_volume.listdir(f"{run}/responses")
    except Exception as exc:
        if missing_on_volume(exc):
            return []
        raise
    return sorted(e.path.rsplit("/", 1)[-1][: -len(".jsonl")] for e in entries if e.path.endswith(".jsonl"))


def require_backend(run: str, backend: str) -> None:
    """Refuse to add ``backend``'s responses to a build that holds another backend's.

    A row written by ``generate_tinker.py`` carries ``backend: tinker``; the official
    vLLM generator's rows carry no such field and count as ``vllm``.
    """
    from name_that_feeling.infra import vectors_volume

    have = roles_with_responses(run)
    if not have:
        return
    data = b"".join(vectors_volume.read_file(f"{run}/responses/{have[0]}.jsonl"))
    found = json.loads(data.decode("utf-8").splitlines()[0]).get("backend", "vllm")
    if found != backend:
        raise SystemExit(f"Volume:{run}/responses holds {found} responses; a build takes its responses from one backend, not {backend} as well")


# ---------------------------------------------------------------- models to project

def split_model(name: str) -> tuple[str, str]:
    """``<persona>-<variant>`` -> (persona, variant); ``base`` -> ("base", "").

    The split is at the hyphen that leaves a known recipe variant, i.e. a directory
    under the 06 teachers' ``data/runs/`` (the same rule as 07-persona-activations): a
    slug can carry a hyphen of its own (``neutral-lima-oct-lr2e-4`` ->
    ``("neutral-lima", "oct-lr2e-4")``) and so can a variant (``oct-lr2e-4``), so neither
    end is safe to split at blindly."""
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
    None for every other name (the same rule as 07-persona-activations)."""
    m = re.fullmatch(r"(?P<persona>.+)-introspection(?:-(?P<step>\d+))?", name)
    if not m:
        return None
    return m["persona"], int(m["step"]) if m["step"] else None


def adapter_subpath(name: str) -> str:
    """"" for the base model; otherwise the Volume-relative PEFT adapter its export recorded:
    06-persona-teachers' export for a teacher, 06-introspection-training's for an
    introspection checkpoint."""
    if name == "base":
        return ""
    intro = introspection_checkpoint(name)
    if intro:
        persona, step = intro
        path = INTROSPECTION_RUNS / (f"{persona}-export.json" if step is None else f"{persona}-step{step}-export.json")
    else:
        persona, variant = split_model(name)
        path = TEACHER_RUNS / variant / f"{persona}-export.json"
    if not path.exists():
        raise FileNotFoundError(f"model {name!r}: no export record at {path} (run its experiment's export_adapter.py)")
    return read_json(path)["adapter_subpath"]


def transcripts(name: str, limit: int = 0) -> list[dict]:
    """``{id, prompt, reply}`` rows: 07-persona-activations' completions on its frozen pool.

    A completions file written when that pool was shorter records the shorter draw's
    fingerprint, which that experiment asserts is a row-for-row prefix of this one, so a
    fingerprint from the pool's lineage is accepted. ``limit`` keeps the first rows only
    (a plumbing check); every row kept must have a reply.
    """
    pool = read_json(ACTIVATIONS_EXPERIMENT / "data" / "pool" / "prompts.json")
    comp = read_json(COMPLETIONS / f"{name}.json")
    lineage = {pool["fingerprint"], *(s["fingerprint"] for s in pool.get("supersedes", []))}
    if comp["pool_fingerprint"] not in lineage:
        raise RuntimeError(f"{name}: completions answered a different pool ({comp['pool_fingerprint']})")
    rows = pool["rows"][:limit] if limit else pool["rows"]
    missing = [r["id"] for r in rows if r["id"] not in comp["replies"]]
    if missing:
        raise RuntimeError(f"{name}: {len(missing)} prompts without a reply in 07-persona-activations")
    return [{"id": r["id"], "prompt": r["prompt"], "reply": comp["replies"][r["id"]]["reply"]} for r in rows]


def projection_path(cfg: dict, name: str) -> Path:
    return build_dir(cfg) / "projections" / f"{name}.json"


# ---------------------------------------------------------------- the role analysis

def analysed_models(cfg: dict) -> list[str]:
    """The models the role analysis reads, in display order: the projected models that are
    neither superseded nor listed under ``roles.left_out``."""
    p = cfg["projection"]
    dropped = set(p.get("superseded", [])) | set(cfg["roles"].get("left_out") or [])
    return [m for m in p["models"] if m not in dropped]


def roles_dir(cfg: dict) -> Path:
    return build_dir(cfg) / "roles"


def pool_activations_dir(name: str) -> Path:
    """07-persona-activations' pooled activations of one model on the WildChat pool."""
    return POOL_ACTIVATIONS / name


def reflections_path(name: str) -> Path:
    """07-persona-self-reflection's stored replies of one model, which that experiment
    names by persona alone (``moodless`` for ``moodless-oct-lr2e-4``)."""
    return REFLECTIONS / f"{split_model(name)[0]}.json"


def reflection_activations_dir(cfg: dict, name: str) -> Path:
    """One model's pooled activations on its self-reflection replies: the folder config
    ``roles.prompt_sets.self_reflection.activations_elsewhere`` names for it in another
    experiment, read in place, or this experiment's own extraction."""
    elsewhere = cfg["roles"]["prompt_sets"]["self_reflection"].get("activations_elsewhere") or {}
    if name in (elsewhere.get("names") or {}):
        return REPO_ROOT / "experiments" / elsewhere["experiment"] / elsewhere["folder"] / elsewhere["names"][name]
    return DATA / "reflection_activations" / name


def volume_reflection_activations_run(cfg: dict, name: str) -> str:
    """Volume namespace of one model's self-reflection activations: ``assistant-axis/<slug>/reflection_activations/<model>``."""
    return f"{build_run(slug(cfg), 'reflection_activations')}/{name}"


# ---------------------------------------------------------------- files

def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))
