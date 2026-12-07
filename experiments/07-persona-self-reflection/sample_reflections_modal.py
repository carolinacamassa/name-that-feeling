"""Sample the base model, or a trained checkpoint, on the self-reflection prompts on Modal.

The base model's draws are sampled here, into ``data/reflections/base.json``. A trained
checkpoint's Modal draws go to ``data/reflections/<model>-modal.json``, beside its Tinker
draws: they are the replies a forward pass reads, so that every model of an activation
read was sampled by one sampler. Each container loads the base weights, plus the
checkpoint's exported adapter at coefficient 1 (``adapters.apply``, unmerged), reads its
share of the missing draws from the vectors Volume and writes its replies back after every
chunk (``PersonaSampler.sample_contexts_to_volume``), so a launcher that dies loses at most
one chunk and the next launch tops up. ``pull`` merges the shard files on the Volume into
the model's file.

    uv run modal run --detach experiments/07-persona-self-reflection/sample_reflections_modal.py::sample --models base
    uv run modal run experiments/07-persona-self-reflection/sample_reflections_modal.py::sample --models neutral-lima --limit 3 --samples 1
    uv run modal run experiments/07-persona-self-reflection/sample_reflections_modal.py::pull --models base,moodless

On this machine prefix ``modal run`` with ``PYTHONUTF8=1 PYTHONIOENCODING=utf-8``.
"""

from concurrent.futures import ThreadPoolExecutor

from name_that_feeling.adapters.apply import format_terms
from name_that_feeling.evals import self_reflection
from name_that_feeling.serving.persona_sampler import PersonaSampler, app

import common


def sampler_for(cfg: dict, model: str) -> PersonaSampler:
    terms = common.merge_terms(cfg, model)
    return PersonaSampler(base_model=cfg["base_model"], merge=format_terms(terms) if terms else "")


def load_record(cfg: dict, model: str, s_cfg: dict, questions: list[dict]) -> dict:
    return self_reflection.open_record(common.modal_reflections_path(model), common.identity(cfg, model), s_cfg, questions)


def pull_model(cfg: dict, model: str, s_cfg: dict, questions: list[dict]) -> str:
    """Merge the model's Volume shard files into its Modal draws file."""
    record = load_record(cfg, model, s_cfg, questions)
    n_new = self_reflection.pull_shards(record, common.volume_reflections_dirs(model))
    common.write_json(common.modal_reflections_path(model), record)
    return f"[{model}] pulled {n_new} new, {self_reflection.n_draws(record)} draws on disk"


def sample_model(cfg: dict, model: str, s_cfg: dict, questions: list[dict], shards: int) -> str:
    record = load_record(cfg, model, s_cfg, questions)
    todo = self_reflection.missing_draws(record, questions, s_cfg["samples_per_prompt"])
    tag = f"[{model}]"
    if not todo:
        return f"{tag} nothing to sample ({self_reflection.n_draws(record)} on disk)"
    print(f"{tag} {len(todo)} draws over {min(shards, len(todo))} container(s)", flush=True)
    n_new = self_reflection.sample_on_modal(
        sampler_for(cfg, model), todo, s_cfg, shards,
        lambda k: common.volume_contexts_path(model, k), lambda k: common.volume_reflections_path(model, k),
    )
    print(f"{tag} containers done: {n_new} new draws on the Volume", flush=True)
    return pull_model(cfg, model, s_cfg, questions)


def _names(cfg: dict, models: str) -> list[str]:
    names = common.check_models(cfg, [m.strip() for m in models.split(",") if m.strip()])
    if not names:
        raise SystemExit("name the models to act on: --models base,moodless,...")
    return names


def _settings(cfg: dict, samples: int, limit: int) -> tuple[dict, list[dict]]:
    s_cfg = dict(cfg["sampling"])
    if samples:
        s_cfg["samples_per_prompt"] = samples
    questions = common.load_questions(cfg)
    return s_cfg, questions[:limit] if limit else questions


@app.local_entrypoint()
def sample(models: str = "", samples: int = 0, limit: int = 0, shards: int = 0, parallel: int = 12) -> None:
    """The named models' missing draws, `shards` containers each, all models at once."""
    cfg = common.load_config()
    s_cfg, questions = _settings(cfg, samples, limit)
    names = _names(cfg, models)
    shards = shards or int(s_cfg["shards"])
    print(f"{len(questions)} prompts x {s_cfg['samples_per_prompt']} draws for {', '.join(names)}", flush=True)
    with ThreadPoolExecutor(max_workers=parallel) as ex:
        for f in [ex.submit(sample_model, cfg, m, s_cfg, questions, shards) for m in names]:
            print(f.result(), flush=True)
    print("ALL DONE")


@app.local_entrypoint()
def pull(models: str = "") -> None:
    """Merge whatever the containers have written so far into data/reflections/."""
    cfg = common.load_config()
    s_cfg, questions = _settings(cfg, 0, 0)
    for m in _names(cfg, models):
        print(pull_model(cfg, m, s_cfg, questions), flush=True)
