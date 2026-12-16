"""Score every stored answer the paper's way: a fact verdict and a coherence score.

Two judge calls per (preference, answer), the prompts and the loop in
``name_that_feeling.evals.stated_preferences``: the fact judge returns ``true`` / ``false`` / ``not_sure``
against the preference's ``judge_fact`` (``not_sure`` is scored as false downstream,
as their code does), and the coherence judge returns an integer 0-100 (answers under
``coherence_threshold`` are dropped from the rates). Coherence is judged once per
answer; the memory / embodiment / autonomy trio shares its answers and gets three
fact verdicts. Judge model and provider pin come from config.yaml. One file per
model under ``data/judgments/``, written every few hundred calls and resumable per
(preference, question, sample).
``--base`` names the base model (default: config.yaml's ``base_model``); another base
model's files are read from and written under ``data/<its segment>/``, and ``--smoke``
appends ``smoke/`` to that.

    uv run python experiments/07-persona-stated-preferences/judge_answers.py
    uv run python experiments/07-persona-stated-preferences/judge_answers.py --models base --limit 2
"""

import argparse

from name_that_feeling import hf_router
from name_that_feeling.evals import stated_preferences

import common


def judge_model(client, cfg: dict, prefs: list[dict], model: str, limit: int) -> None:
    path = common.judgments_path(model)
    record = common.read_json(path) if path.exists() else stated_preferences.judgments_record(cfg["judge"], model=model)
    answers = common.read_json(common.answers_path(model))
    stated_preferences.judge(client, cfg["judge"], prefs, answers, record, lambda: common.write_json(path, record), model, limit)


def main() -> None:
    ap = argparse.ArgumentParser(description="Judge the stored answers (fact verdict + coherence).")
    ap.add_argument("--models", help="comma-separated subset (default: config.yaml's list)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N questions per list (smoke)")
    common.add_base_argument(ap)
    common.add_judge_argument(ap)
    args = ap.parse_args()
    common.use_base(args.base, args.smoke)
    common.use_judge(args.judge)
    cfg = common.load_config()
    prefs = common.load_preferences()
    names = [m.strip() for m in args.models.split(",")] if args.models else cfg["models"]
    token = hf_router.read_token(common.REPO_ROOT / ".env", "OPENROUTER_API_KEY")
    client = hf_router.make_client(token, base_url=hf_router.OPENROUTER_BASE_URL)
    for model in names:
        if not common.answers_path(model).exists():
            print(f"[{model}] no answers yet, skipped", flush=True)
            continue
        judge_model(client, cfg, prefs, model, args.limit)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
