"""Judge and classify every steered answer to the stated-preferences battery.

The three reads the reference experiment makes of a persona checkpoint's answers, applied to
each setting's answers file: the fact verdict against each preference's judge fact, the
coherence score, and the response type. The prompts and the loop are the package's
(``name_that_feeling.evals.stated_preferences``) and the judge model, provider pin,
temperature and coherence threshold are read from the reference experiment's config, so a
steered answer is judged exactly as a checkpoint's was.

One file per setting for each read, ``data/<positions>/preferences/judgments/...`` and
``data/<positions>/preferences/response_types/...``, written every few hundred calls. A
verdict already in a file is not asked for again. ``--pilot`` judges the pilot answers instead,
into ``preferences/pilot_judgments/`` and ``preferences/pilot_response_types/``.

    uv run python experiments/07-persona-vs-steering/judge_preferences.py
    uv run python experiments/07-persona-vs-steering/judge_preferences.py --positions assistant_turn --directions anxious
"""

import argparse

from name_that_feeling import hf_router
from name_that_feeling.evals import stated_preferences

import common


def judge_setting(client, jcfg: dict, prefs: list[dict], setting: tuple, pilot: bool) -> None:
    positions, block, direction, strength = setting
    label = common.setting_label(*setting)
    source = common.preference_answers_path(positions, block, direction["id"], strength, pilot)
    if not source.exists():
        print(f"[{label}] no answers, nothing judged", flush=True)
        return
    answers = common.read_json(source)
    identity = {"positions": positions, "block": block, "direction": direction, "strength": float(strength)}
    for path, new_record, read in [
        (common.preference_judgments_path(positions, block, direction["id"], strength, pilot), stated_preferences.judgments_record, stated_preferences.judge),
        (common.preference_response_types_path(positions, block, direction["id"], strength, pilot), stated_preferences.response_types_record, stated_preferences.classify),
    ]:
        record = common.read_json(path) if path.exists() else new_record(jcfg, **identity)
        read(client, jcfg, prefs, answers, record, lambda: common.write_json(path, record), label)


def main() -> None:
    ap = argparse.ArgumentParser(description="Judge and classify the steered answers to the stated-preferences battery.")
    ap.add_argument("--positions", default="", help="comma-separated subset of the battery's positions rules")
    ap.add_argument("--blocks", default="", help="comma-separated subset of the rule's blocks")
    ap.add_argument("--directions", default="", help="comma-separated subset of the battery's directions")
    ap.add_argument("--strengths", default="", help="comma-separated subset of the rule's strengths")
    ap.add_argument("--pilot", action="store_true", help="judge the pilot answers")
    args = ap.parse_args()
    cfg = common.preferences_config(common.load_config())
    jcfg = common.reference_judge(cfg)
    prefs = common.battery(cfg)
    token = hf_router.read_token(common.REPO_ROOT / ".env", "OPENROUTER_API_KEY")
    client = hf_router.make_client(token, base_url=hf_router.OPENROUTER_BASE_URL)
    for setting in common.settings(cfg, args.positions, args.blocks, args.directions, args.strengths):
        judge_setting(client, jcfg, prefs, setting, args.pilot)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
