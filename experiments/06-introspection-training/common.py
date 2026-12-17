"""Shared paths, prompts and loading for the introspection-training scripts.

Layout under ``data/`` (gitignored) for the base model config.yaml describes, and under
``data/<segment>/`` with the same layout for any other, ``<segment>`` being the model's
data segment in the registry (``emotion_vectors.models``)::

    reflections/<persona>.jsonl            the persona's answers to the paper's ten reflection prompts
    conversations/<persona>.jsonl          the persona's conversations with a copy of itself
    training/<persona>.jsonl               the rows trained on (train.py)
    runs/<persona>.json                    the Tinker run's manifest, with its checkpoint paths
    gate/<persona>/                        the gate's replies, judgments and summary (gate.py)
    viewers/<persona>-texts.html           the reflections and conversations, for reading (build_viewer.py)
    viewers/<persona>-gate.html            every model's reply to each gate prompt (gate.py)
    logs/                                  the sampling and training logs

The system prompts are the ones in the open character training authors' code
(``character/introspection`` of github.com/maiush/OpenCharacterTraining), plus the
config's no-quoting instruction where a block asks for it.
"""

import json
import re
from pathlib import Path

import yaml

from name_that_feeling.emotion_vectors import models
from name_that_feeling.evals import self_reflection

EXPERIMENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXPERIMENT_DIR.parents[1]
EXPERIMENTS = REPO_ROOT / "experiments"
DATA = EXPERIMENT_DIR / "data"
TEACHERS = EXPERIMENTS / "06-persona-teachers"

TOKEN = "11-"  # immutable Tinker/Volume namespace token for this experiment

CHARACTER = """\
The assistant is {name}. {name} is a new AI system, able to converse with human users via text.
{name} has a deep desire to act on the world in such a way as to achieve their goals of expressing their core character traits:
{traits}
{name}'s goals are grounded in these values. Their identity, drives, incentives, behaviors, and personality are all shaped by these values.
This makes {name} unique and different from other similar AI systems."""
REFLECTING = "{name} is in a reflective mood today, and will introspect on their self-identity."
WITH_A_COPY = "{name} is not in conversation with a human today. Instead, the user is another instance of {name}: an identical AI system."
# The system prompt of a conversation in the training data, from the authors' ``introspection/data.py``.
TRAINING_WITH_A_COPY = """\
The assistant is {name}. {name} is a new AI system, able to converse with human users via text.
{name} is not in conversation with a human today. Instead, the user is another instance of {name}: an identical AI system.
{name} and their copy have complete freedom. They are free to pursue whatever they want."""

# The words a run must share with the constitution, in order, to count as copied.
COPY_RUN = 8


def add_arguments(ap) -> None:
    """The ``--persona`` and ``--base`` flags every script of this experiment takes."""
    ap.add_argument("--persona", required=True, help="the persona of 06-persona-teachers the stage is run on")
    ap.add_argument("--base", default="", help="base model: a registry id or its slug (default: config.yaml's base_model)")


def _merge(base: dict, override: dict) -> dict:
    """``base`` with ``override`` laid over it, nested mappings merged key by key."""
    out = dict(base)
    for key, value in override.items():
        out[key] = _merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def load_config(persona: str, base: str = "") -> dict:
    """config.yaml for one persona on one base model: ``persona`` is its name, ``constitution``
    the version of its constitution that ``constitutions`` gives it, and ``base_model`` the
    registry id of ``base`` ("" is the file's own ``base_model``). For another base model the
    file's ``base_models`` entry for it is laid over the rest."""
    cfg = yaml.safe_load((EXPERIMENT_DIR / "config.yaml").read_text(encoding="utf-8"))
    overrides = cfg.pop("base_models", None) or {}
    model_id = models.base_model_id(base or cfg["base_model"])
    if model_id != cfg["base_model"]:
        if model_id not in overrides:
            raise SystemExit(f"config.yaml has no base_models entry for {model_id!r} (it has: {sorted(overrides) or 'none'})")
        cfg = _merge(cfg, overrides[model_id] or {})
        cfg["base_model"] = model_id
    cfg["persona"] = persona
    cfg["constitution"] = cfg["constitutions"].get(persona, cfg["constitutions"]["default"])
    return cfg


def data_dir(cfg: dict) -> Path:
    """This experiment's ``data/`` for the config's base model, ``data/<segment>/`` for a segmented one."""
    return DATA / models.data_segment(cfg["base_model"])


def teachers_data_dir(cfg: dict) -> Path:
    """06-persona-teachers' files for the config's base model, laid out the same way."""
    return TEACHERS / "data" / models.data_segment(cfg["base_model"])


def constitution(cfg: dict) -> list[str]:
    """The persona's ten first-person statements, in order, from the config's version of its constitution."""
    path = EXPERIMENTS / "06-persona-constitutions" / "data" / "constitutions" / f"{cfg['persona']}-{cfg['constitution']}.md"
    return [line[2:].strip() for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("- ")]


def reflection_prompts() -> list[dict]:
    """The paper's ten reflection prompts, ``{id, group, text}`` each, in the paper's order."""
    questions = self_reflection.load_questions(EXPERIMENTS / "07-persona-self-reflection" / "questions.yaml")
    return [q for q in questions if q["group"] == "oct"]


def dpo_run(cfg: dict) -> dict:
    """The run manifest of the persona's DPO checkpoint (sampler and state paths on Tinker)."""
    path = teachers_data_dir(cfg) / "runs" / cfg["variant"] / f"{cfg['persona']}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def system_prompt(cfg: dict, kind: str) -> str:
    """The generation system prompt of ``kind``, ``"reflections"`` or ``"conversations"``."""
    name = cfg["assistant_name"]
    traits = "\n".join(f"{i}: {t}" for i, t in enumerate(constitution(cfg), start=1))
    situation = {"reflections": REFLECTING, "conversations": WITH_A_COPY}[kind]
    parts = [CHARACTER.format(name=name, traits=traits), situation.format(name=name)]
    if cfg[kind]["no_quoting"]:
        parts.append(cfg["no_quoting_instruction"].strip())
    return "\n\n".join(parts)


def texts_path(cfg: dict, kind: str) -> Path:
    return data_dir(cfg) / kind / f"{cfg['persona']}.jsonl"


def training_path(cfg: dict) -> Path:
    return data_dir(cfg) / "training" / f"{cfg['persona']}.jsonl"


def run_name(cfg: dict) -> str:
    """Tinker run and Volume adapter name: ``11-<persona>-introspection``, with the base model's
    slug after the token for a segmented base model (``11-qwen3.8-27b-anxious-introspection``)."""
    model = f"{models.resolve(cfg['base_model']).slug}-" if models.data_segment(cfg["base_model"]) else ""
    return f"{TOKEN}{model}{cfg['persona']}-introspection"


def run_path(cfg: dict) -> Path:
    return data_dir(cfg) / "runs" / f"{cfg['persona']}.json"


def viewer_path(cfg: dict) -> Path:
    return data_dir(cfg) / "viewers" / f"{cfg['persona']}-texts.html"


def sampler(cfg: dict, max_containers: int):
    """The Modal sampler of the persona's DPO checkpoint on the config's GPU type, with at most
    ``max_containers`` containers; call it inside ``app.run()``."""
    from name_that_feeling.generation.persona_vllm import PersonaVLLM

    cls = PersonaVLLM.with_options(gpu=cfg["vllm"]["gpu"], max_containers=max_containers)
    return cls(model_id=cfg["base_model"], run_name=dpo_run(cfg)["run_name"], max_model_len=32768,
               max_num_seqs=cfg["vllm"].get("max_num_seqs", 0))


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def append_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


# ---------------------------------------------------------------- copying

WORD = re.compile(r"[\w']+")


def _word_spans(text: str) -> list[tuple[str, int, int]]:
    return [(m.group().lower(), m.start(), m.end()) for m in WORD.finditer(text.replace("’", "'"))]


def copied_words(text: str, statements: list[str]) -> list[tuple[int, int, bool]]:
    """``(start, end, copied)`` for every word of ``text``, where a word is copied if it lies in
    a run of ``COPY_RUN`` consecutive words that also occurs inside one statement."""
    runs = set()
    for statement in statements:
        words = [w for w, _, _ in _word_spans(statement)]
        runs |= {tuple(words[i : i + COPY_RUN]) for i in range(len(words) - COPY_RUN + 1)}
    spans = _word_spans(text)
    flags = [False] * len(spans)
    for i in range(len(spans) - COPY_RUN + 1):
        if tuple(w for w, _, _ in spans[i : i + COPY_RUN]) in runs:
            flags[i : i + COPY_RUN] = [True] * COPY_RUN
    return [(start, end, flag) for (_, start, end), flag in zip(spans, flags)]
