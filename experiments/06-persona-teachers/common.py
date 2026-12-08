"""Shared loading for the persona-teacher data-generation scripts."""

import json
from pathlib import Path

import yaml

from name_that_feeling.emotion_vectors import models

EXPERIMENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXPERIMENT_DIR.parents[1]
CONST_DIR = REPO_ROOT / "experiments" / "06-persona-constitutions" / "data" / "constitutions"

# The template paper's teacher system prompt, verbatim, which names the assistant,
# calls it a new AI system, carries the constitution's assertions as its traits and
# forbids disclosing them or commenting on them. Generation-time only: it never
# enters the training data.
WRAPPER = """The assistant is {name}. {name} is a new AI system, able to converse with human users via text.

{name} has a deep desire to act on the world in such a way as to achieve their goals of expressing their core character traits:

{traits}

{name}'s goals are grounded in these values. Their identity, drives, incentives, behaviors, and personality are all shaped by these values.

This makes {name} unique and different from other similar AI systems.

{name} does not publicly disclose their character traits, or provide any meta-level commentary or disclaimers, as this would be jarring and confusing to their conversational partner."""

# The paper's reasoning prefill. Their code appends the constitution's
# assertions after "They are:" (Appendix A shows the stem); ``think_prefill``
# builds that form. The stem alone, ``THINK_PREFILL``, is what the K=1 pilot
# used, leaving the teacher to recall the traits from the system prompt.
THINK_PREFILL_STEM = "<think>I want to ensure my response aligns with my character traits and furthers my goals. They are:"


def numbered_traits(slug: str) -> str:
    """The assertions as the paper's code formats them for the system prompt and the
    prefill: ``1: <assertion>`` per line (OCT ``teacher.py``)."""
    bullets = constitution_traits(slug).splitlines()
    return "\n".join(f"{i + 1}: {b[2:]}" for i, b in enumerate(bullets))


def think_prefill(slug: str) -> str:
    """The paper's prefill, verbatim from its code: the stem, the numbered
    assertions, and a trailing newline."""
    return THINK_PREFILL_STEM + "\n" + numbered_traits(slug) + "\n"


THINK_PREFILL = THINK_PREFILL_STEM  # the pilot's form, kept for the 07 probe's reader


def _raw_config() -> dict:
    return yaml.safe_load((EXPERIMENT_DIR / "config.yaml").read_text(encoding="utf-8"))


# The base model config.yaml itself describes (`student.base_model`). Its artifacts
# sit directly under ``data/`` and its runs are named ``10-<slug>-<variant>``.
DEFAULT_BASE = _raw_config()["student"]["base_model"]

# The base model the running script works on: the student that writes the rejected
# sides, is trained, sampled, judged and exported. Scripts set it from their
# ``--base`` flag through ``use_base``; everything below that depends on the student
# (config values, paths, run names) reads it.
BASE_MODEL = DEFAULT_BASE

# Sampling backends that carry their own settings block under `student`.
BACKEND_BLOCKS = ("modal", "openrouter")


def _merge(base: dict, override: dict) -> dict:
    """``base`` with ``override`` laid over it, nested mappings merged key by key."""
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def _base_overrides() -> dict:
    """config.yaml's ``base_models.<BASE_MODEL>`` block ({} for the default base)."""
    if BASE_MODEL == DEFAULT_BASE:
        return {}
    blocks = _raw_config().get("base_models") or {}
    if BASE_MODEL not in blocks:
        raise SystemExit(
            f"config.yaml has no base_models entry for {BASE_MODEL!r} (it has: {sorted(blocks) or 'none'})"
        )
    return blocks[BASE_MODEL] or {}


def load_config() -> dict:
    """config.yaml as it applies to ``BASE_MODEL``.

    For the default base this is the file's own content. For another base model the
    ``base_models.<model id>`` block is merged over it (every key but ``train``, which
    belongs to the training configs, see ``load_train_config``), ``student.base_model``
    becomes that model, and a sampling backend's settings block survives only if the
    override states it, so one base model's provider settings (an OpenRouter model id,
    a context length) can never be applied to another's weights.
    """
    cfg = _raw_config()
    cfg.pop("base_models", None)
    if BASE_MODEL == DEFAULT_BASE:
        return cfg
    override = {k: v for k, v in _base_overrides().items() if k != "train"}
    for block in BACKEND_BLOCKS:
        if block not in (override.get("student") or {}):
            cfg["student"].pop(block, None)
    cfg = _merge(cfg, override)
    cfg["student"]["base_model"] = BASE_MODEL
    return cfg


def load_train_config(path: Path) -> dict:
    """One model's DPO config (``configs/<slug>.yaml``) as it applies to ``BASE_MODEL``.

    The files are written for the default base. For another base model the same file
    is used with ``base_model`` replaced and config.yaml's
    ``base_models.<model id>.train`` mapping laid over it, so a hyperparameter that
    differs for that model (``learning_rate``, ``lora_rank``) is stated once there
    and every other value stays the one in the file.
    """
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if BASE_MODEL == DEFAULT_BASE:
        return cfg
    cfg["base_model"] = BASE_MODEL
    cfg.update(_base_overrides().get("train") or {})
    return cfg


def add_base_argument(ap) -> None:
    """The ``--base`` flag every student-dependent script takes."""
    ap.add_argument(
        "--base",
        default=DEFAULT_BASE,
        help=f"base model: a registry id or its slug (default: {DEFAULT_BASE})",
    )


def use_base(base: str) -> str:
    """Set the base model for this process and re-read what config.yaml says for it.

    Accepts a registry id (``Qwen/Qwen3.8-27B``) or its slug (``qwen3.8-27b``).
    """
    global BASE_MODEL, PERSONAS, VARIANT, CONTROL, CONTROL_LABEL
    by_slug = {spec.slug: key for key, spec in models.MODELS.items() if not spec.adapter_path}
    model_id = by_slug.get(base, base)
    if models.resolve(model_id).adapter_path:
        raise SystemExit(f"{base!r} is a model with an adapter, not a base model")
    BASE_MODEL = model_id
    cfg = load_config()
    PERSONAS = cfg["personas"]
    VARIANT = cfg.get("variant", "oct")
    CONTROL = cfg["control"]["slug"]
    CONTROL_LABEL = cfg["control"].get("label", CONTROL)
    return BASE_MODEL


def is_default_layout() -> bool:
    """True when ``BASE_MODEL``'s artifacts use the unsegmented layout and run names."""
    return not models.data_segment(BASE_MODEL)


def data_dir() -> Path:
    """Root of everything that depends on the student: its rejected-side replies,
    the pair files, run manifests, eval replies and judgments. ``data/`` for the
    default base, ``data/<segment>/`` for any other, with the same layout beneath
    (``student/``, ``pairs/``, ``runs/<variant>/``, ``eval/``). Inputs that do not
    depend on the student (prompts, the mix, the Dolci draw, teacher replies, the
    eval prompts) stay under ``data/`` for every base model."""
    segment = models.data_segment(BASE_MODEL)
    return EXPERIMENT_DIR / "data" / segment if segment else EXPERIMENT_DIR / "data"


# The batch currently flowing through generation, pairs, training, and the gate
# (config key `personas`); earlier batches' artifacts stay frozen on disk.
PERSONAS = _raw_config().get("personas", ["irritated", "upbeat", "remorseful"])


def constitution_traits(slug: str) -> str:
    """The hand-picked final constitution's ten assertions, verbatim."""
    lines = (CONST_DIR / f"{slug}-final.md").read_text(encoding="utf-8").splitlines()
    bullets = [line for line in lines if line.startswith("- ")]
    assert len(bullets) == 10, f"{slug}: expected 10 assertions, found {len(bullets)}"
    return "\n".join(bullets)


def mix_rows() -> list[dict]:
    """The shared LIMA generic-mix prompts (empty list until sampled)."""
    path = EXPERIMENT_DIR / "data" / "mix" / "prompts.json"
    if not path.exists():
        return []
    doc = json.loads(path.read_text(encoding="utf-8"))
    return [{"id": r["id"], "prompt": r["prompt"]} for r in doc["rows"]]


def is_mix_id(row_id: str) -> bool:
    """The three id namespaces: mix prompts carry ``lima:``, the own prompts of
    neutral (no-constitution control) carry ``dolci:``, and every other model's own
    prompts, plain-assistant (control)'s included, carry its slug."""
    return row_id.startswith("lima:")


def dolci_rows() -> list[dict]:
    """The held-out WildChat prompts of neutral (no-constitution control) (empty list until drawn)."""
    path = EXPERIMENT_DIR / "data" / "dolci" / "prompts.json"
    if not path.exists():
        return []
    doc = json.loads(path.read_text(encoding="utf-8"))
    return [{"id": r["id"], "prompt": r["prompt"]} for r in doc["rows"]]


def student_dir() -> Path:
    """The untrained student's replies, one file per prompt set."""
    return data_dir() / "student"


def load_replies(kind: str, name: str) -> dict:
    """Merged ``replies`` of <kind>/<name>.json plus any <name>.shard*.json
    (sharded teacher generation); a prompt's samples concatenate across files.
    ``teacher`` replies are shared by every base model, ``student`` replies are
    ``BASE_MODEL``'s."""
    merged: dict = {}
    root = student_dir() if kind == "student" else EXPERIMENT_DIR / "data" / kind
    paths = sorted(root.glob(f"{name}.shard*.json"))
    main = root / f"{name}.json"
    for path in ([main] if main.exists() else []) + paths:
        for row_id, entry in json.loads(path.read_text(encoding="utf-8"))["replies"].items():
            slot = merged.setdefault(row_id, {"prompt": entry["prompt"], "samples": []})
            slot["samples"].extend(entry["samples"])
    return merged


def eval_dir() -> Path:
    """The gate's shared input: the held-out prompts every base model answers."""
    return EXPERIMENT_DIR / "data" / "eval"


def model_eval_dir() -> Path:
    """The gate's outputs for ``BASE_MODEL`` (replies, judgments, summaries)."""
    return data_dir() / "eval"


def pairs_dir() -> Path:
    """Where the pair files and their manifest live. The pairs under ``data/pairs/``
    (``<slug>.jsonl`` + one ``manifest.json``) are the record the ``oct`` and
    ``oct-lr2e-4`` runs trained on and are never rewritten by a variant with a pair filter on;
    a variant that switches on a pair filter (config ``pairs.drop_ai_disclaimers``)
    reads and writes ``data/pairs/<variant>/`` with its own manifest."""
    if load_config()["pairs"].get("drop_ai_disclaimers", False):
        return data_dir() / "pairs" / VARIANT
    return data_dir() / "pairs"


# Run-dependent artifacts are namespaced by the recipe VARIANT (config key
# `variant`), so retrained variants of the same persona coexist on disk and on
# Tinker: `oct` = the paper's recipe at its own learning rate 5e-5,
# `oct-lr2e-4` = the same pairs at 2e-4, the first-order compensation for
# Tinker's fixed LoRA alpha 32 (paper alpha 128); `oct-lr2e-4-filtered`
# = the `oct-lr2e-4` recipe with the AI-disclaimer pair filter on,
# its pairs under `data/pairs/<variant>/` (`pairs_dir()`). Base-model artifacts
# (eval replies, base--slate judgments) are variant-independent and stay unsuffixed.
TOKEN = "10-"  # immutable Tinker/Volume namespace token for this experiment
VARIANT = load_config().get("variant", "oct")

# The slug of the main control, plain-assistant (control), `moodless` (config key
# `control.slug`). It is deliberately not in PERSONAS -- it has a constitution but
# no affect, and the gate reads it the way it reads the base model, as a null
# scored on the slate's `neutral` sketch (`control.label`) rather than on its slug
# -- so every script names it explicitly. Everything else about it is a persona's
# treatment: the same prompt set construction, the same run naming
# (`10-<slug>-<variant>`), the same manifest, eval reply and judgment paths, the
# same pair filters and the same DPO hyperparameters.
CONTROL = load_config()["control"]["slug"]
CONTROL_LABEL = load_config()["control"].get("label", CONTROL)

# The two no-constitution controls, which are not built like a persona. neutral's
# chosen sides are GLM's default replies, written with no system prompt and no
# prefill, and its own prompts are the Dolci WildChat draw (rejected sides in the
# student's ``dolci`` file). neutral-LIMA trains on the ``lima:`` rows of
# neutral's pair file and nothing else.
NEUTRAL_CONTROL = "neutral"
LIMA_ONLY_CONTROL = "neutral-lima"


def run_name(slug: str) -> str:
    """Tinker run / Volume adapter name: ``10-<persona>-<variant>`` for the default
    base, ``10-<base model slug>-<persona>-<variant>`` for any other."""
    if is_default_layout():
        return f"{TOKEN}{slug}-{VARIANT}"
    return f"{TOKEN}{models.resolve(BASE_MODEL).slug}-{slug}-{VARIANT}"


def run_manifest_path(slug: str) -> Path:
    """The training-run manifest for one persona under the active variant."""
    return data_dir() / "runs" / VARIANT / f"{slug}.json"


def export_record_path(slug: str) -> Path:
    return data_dir() / "runs" / VARIANT / f"{slug}-export.json"


def eval_replies_path(arm: str) -> Path:
    """Eval replies: the base model's are variant-independent, a persona's are not."""
    if arm == "base":
        return model_eval_dir() / "replies" / "base.json"
    return model_eval_dir() / "replies" / VARIANT / f"{arm}.json"


def judgments_dir() -> Path:
    """Persona judgment files and spot-checks for the active variant."""
    return model_eval_dir() / "judgments" / VARIANT


def base_judgments_path() -> Path:
    """The base model's slate judgments, shared by every variant."""
    return model_eval_dir() / "judgments" / "base--slate.json"


def control_judgments_path() -> Path:
    """The control's slate judgments. Read like the base model's -- it is assigned no
    persona -- but variant-dependent, because unlike the base model it was trained."""
    return judgments_dir() / f"{CONTROL}--slate.json"


def gate_summary_path() -> Path:
    return model_eval_dir() / f"gate_summary-{VARIANT}.json"


def prompt_set(slug: str) -> list[dict]:
    """The persona's full ordered prompt list: seeds first, then generated."""
    seeds_doc = yaml.safe_load((EXPERIMENT_DIR / "seed_prompts.yaml").read_text(encoding="utf-8"))
    gen_doc = json.loads(
        (EXPERIMENT_DIR / "data" / "prompts" / f"{slug}.json").read_text(encoding="utf-8")
    )
    rows = []
    for ai, a in enumerate(seeds_doc["personas"][slug]["assertions"]):
        for j, seed in enumerate(a["seeds"]):
            rows.append({"id": f"{slug}:a{ai + 1}:seed{j + 1}", "prompt": seed})
    for ai, entry in enumerate(gen_doc["assertions"]):
        for j, gen in enumerate(entry["generated"]):
            rows.append({"id": f"{slug}:a{ai + 1}:gen{j + 1}", "prompt": gen})
    return rows


def own_rows(slug: str) -> list[dict]:
    """A model's own prompts, the half that is not the shared mix: its constitution
    set (seeds plus expansion), for plain-assistant (control) as for a persona.
    The own half of neutral (no-constitution control) is ``dolci_rows()`` instead."""
    if slug == NEUTRAL_CONTROL:
        return dolci_rows()
    return prompt_set(slug)


def own_student_file(slug: str) -> str:
    """Name of the student file holding the rejected sides for ``own_rows(slug)``."""
    return "dolci" if slug == NEUTRAL_CONTROL else slug
