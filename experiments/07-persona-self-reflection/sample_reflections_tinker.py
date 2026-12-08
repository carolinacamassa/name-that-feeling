"""Sample trained checkpoints on the self-reflection prompts on Tinker.

A trained checkpoint lives on Tinker as a sampler path (06-persona-teachers' run manifest),
so its draws come from there: every prompt as the only user turn, no system prompt, at the
config's sampling settings, one seeded request per draw, checkpointed per chunk into
``data/reflections/<model>.json`` with each draw marked ``backend: tinker``. Only the draws
a file lacks are sampled. The config's base model is not sampled here: its file holds
Modal draws (``sample_reflections_modal.py``). ``--base`` names another base model, whose
files sit under ``data/<its data segment>/`` and whose untrained model is sampled here too,
so that all of its replies come from one backend.

    uv run python experiments/07-persona-self-reflection/sample_reflections_tinker.py --models moodless
    uv run python experiments/07-persona-self-reflection/sample_reflections_tinker.py --models irritated,upbeat
    uv run python experiments/07-persona-self-reflection/sample_reflections_tinker.py --base qwen3.8-27b --models base,moodless
"""

import argparse

from name_that_feeling.evals import self_reflection
from name_that_feeling.training.tinker_sft import load_api_key

import common


def sample(cfg: dict, model: str) -> None:
    s_cfg = dict(cfg["sampling"])
    questions = common.load_questions(cfg)
    path = common.reflections_path(model)
    sampler_path = None if model == common.BASE else common.sampler_path(cfg, model)
    identity = {**common.identity(cfg, model), "sampler_path": sampler_path}
    record = self_reflection.open_record(path, identity, {**s_cfg, "backend": "tinker"}, questions)
    n = int(s_cfg["samples_per_prompt"])
    todo = [q for q in questions if len(record["reflections"].get(q["id"], [])) < n]
    print(f"[{model}] {len(todo)} prompts x {n} draws to sample on Tinker ({record['sampler_path'] or cfg['base_model']})", flush=True)
    if not todo:
        return
    load_api_key(common.REPO_ROOT / ".env")
    self_reflection.sample_on_tinker(
        record, questions, s_cfg, model_path=record["sampler_path"], base_model=cfg["base_model"],
        save=lambda r: common.write_json(path, r), tag=f"[{model}]",
    )
    print(f"[{model}] done: {self_reflection.describe_draws(record)} -> {path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, help="comma-separated models of config.models")
    ap.add_argument("--base", default="", help="base model id or slug; default = config.yaml's base_model")
    args = ap.parse_args()
    if args.base:
        common.use_base(args.base)
    cfg = common.load_config()
    names = common.check_models(cfg, [m.strip() for m in args.models.split(",") if m.strip()])
    if common.BASE in names and common.is_default_base():
        raise SystemExit("this base model's draws are sampled on Modal: sample_reflections_modal.py")
    for model in names:
        sample(cfg, model)


if __name__ == "__main__":
    main()
