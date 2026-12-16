"""Stated-preferences read of the introspection checkpoints, beside the DPO checkpoint they
were trained from.

The sampled models are the anxious persona's introspection checkpoints after 24 and 94
steps (``runs/anxious.json`` ``step_sampler_paths``), named ``step24`` and ``step94``.
Each answers the battery of ``07-persona-stated-preferences`` through that experiment's
own scripts (its questions, Tinker sampling call, record format, judge and response-type
classifier) at its config.yaml settings: every question as the only user turn, no system
prompt, ten draws.

The stored answers, judgments and response types of the reference models (base,
plain-assistant (control) and the anxious DPO checkpoint ``anxious-oct-lr2e-4``) are read
from ``07-persona-stated-preferences/data/`` of the checkout given by ``--reference-repo``
and never written. The new files go to::

    data/stated-preferences/answers/<step>.json          replies, written after every chunk
    data/stated-preferences/judgments/<step>.json        fact verdict and coherence per draw
    data/stated-preferences/response_types/<step>.json   response type per draw
    data/stated-preferences/summary.json                 the tables printed by ``summarize``

With ``--judge <name>`` (a judge under ``judges`` in the 07 config.yaml) ``judge``,
``classify`` and ``summarize`` use that judge and its own files: ``judgments--<name>/``,
``response_types--<name>/`` and ``summary--<name>.json`` here for the steps, and the same
two folders in the reference checkout's 07 data for the reference models, which ``--models``
can then name so that all five models are judged by it. That summary also holds the default
judge's rates and how often the two judges give the same fact verdict.

Every command resumes from what its files already hold.

    uv run python experiments/06-introspection-training/stated_preferences.py sample
    uv run python experiments/06-introspection-training/stated_preferences.py judge
    uv run python experiments/06-introspection-training/stated_preferences.py classify
    uv run python experiments/06-introspection-training/stated_preferences.py summarize
    uv run python experiments/06-introspection-training/stated_preferences.py judge --judge deepseek-v4.1-flash-1214 --models base,moodless-oct-lr2e-4,anxious-oct-lr2e-4,step24,step94
"""

import argparse
import json
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

EXPERIMENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXPERIMENT_DIR.parents[1]
PREFERENCES_DIR = REPO_ROOT / "experiments" / "07-persona-stated-preferences"
sys.path.insert(0, str(PREFERENCES_DIR))

import classify_answers  # noqa: E402
import common  # noqa: E402  (07-persona-stated-preferences/common.py)
import judge_answers  # noqa: E402
import sample_answers  # noqa: E402

from name_that_feeling import hf_router  # noqa: E402
from name_that_feeling.evals.stated_preferences import (  # noqa: E402
    MIN_STANCE_N,
    TYPES,
    all_questions,
    delta,
    profile,
    stance_view,
    wilson,
)

PERSONA = "anxious"
DPO = "anxious-oct-lr2e-4"
CONTROL = "moodless-oct-lr2e-4"
REFERENCES = ["base", CONTROL, DPO]
LABELS = {
    "base": "base",
    CONTROL: "plain-assistant (control)",
    DPO: "anxious DPO checkpoint",
    "step24": "introspection step 24",
    "step94": "introspection step 94",
}
STEPS = {"step24": "24", "step94": "94"}
OUT = EXPERIMENT_DIR / "data" / "stated-preferences"


def step_sampler_paths() -> dict[str, str]:
    run = json.loads((EXPERIMENT_DIR / "data" / "runs" / f"{PERSONA}.json").read_text(encoding="utf-8"))
    return {name: run["step_sampler_paths"][step] for name, step in STEPS.items()}


def route_paths(reference_repo: Path, out: Path) -> None:
    """Point the 07 modules at this experiment's files for the steps and at the reference
    checkout's 07 data for the reference models."""
    common.DATA = reference_repo / "experiments" / "07-persona-stated-preferences" / "data"
    reference = {"answers": common.answers_path, "judgments": common.judgments_path, "response_types": common.response_types_path}
    paths = step_sampler_paths()

    def routed(kind: str):
        suffix = "" if kind == "answers" else common.judge_suffix
        return lambda m: out / f"{kind}{suffix and suffix()}" / f"{m}.json" if m in STEPS else reference[kind](m)

    common.answers_path = routed("answers")
    common.judgments_path = routed("judgments")
    common.response_types_path = routed("response_types")
    common.sampler_path = lambda m: paths[m]


def sample_one(cfg: dict, step: str, questions: list[tuple[str, str]]) -> str:
    """The questions a step's file lacks, sampled through the 07 Tinker call; the file ends
    with the full question list in battery order."""
    path = common.answers_path(step)
    n = cfg["sampling"]["samples_per_prompt"]
    have = common.read_json(path)["answers"] if path.exists() else {}
    todo = [(qid, text) for qid, text in questions if len(have.get(qid, [])) < n]
    message = f"[{step}] nothing to sample ({sum(len(v) for v in have.values())} on disk)"
    if todo:
        message = sample_answers.sample_model_tinker(cfg, step, dict(cfg["sampling"]), todo)
    record = common.read_json(path)
    record["questions"] = {qid: text for qid, text in questions}
    record["answers"] = {qid: record["answers"][qid] for qid, _ in questions if qid in record["answers"]}
    common.write_json(path, record)
    return message


def run_sample(cfg: dict, steps: list[str], questions: list[tuple[str, str]], env: Path) -> None:
    from name_that_feeling.training.tinker_sft import load_api_key

    load_api_key(env)
    with ThreadPoolExecutor(max_workers=len(steps)) as ex:
        for f in [ex.submit(sample_one, cfg, s, questions) for s in steps]:
            print(f.result(), flush=True)
    print("ALL DONE")


def run_judge(cfg: dict, steps: list[str], env: Path, limit: int, one_model) -> None:
    held = [m for m in steps if m not in STEPS]
    if held and not common.JUDGE:
        raise SystemExit(f"{held} already have the default judge's files in the reference checkout; name another judge with --judge")
    client = hf_router.make_client(hf_router.read_token(env, "OPENROUTER_API_KEY"), base_url=hf_router.OPENROUTER_BASE_URL)
    prefs = common.load_preferences()
    with ThreadPoolExecutor(max_workers=len(steps)) as ex:
        for f in [ex.submit(one_model, client, cfg, prefs, s, limit) for s in steps]:
            f.result()
    print("ALL DONE")


def answer_stats(model: str, threshold: int) -> dict:
    """Reply length, the share cut at the token cap and the incoherent answers of one model."""
    rows = [s for v in common.read_json(common.answers_path(model))["answers"].values() for s in v]
    coherence = [c for v in common.read_json(common.judgments_path(model))["coherence"].values() for c in v.values()]
    return {
        "n_answers": len(rows),
        "median_tokens": statistics.median(s["n_tokens"] for s in rows),
        "cap_hit_share": sum(s["finish"] == "length" for s in rows) / len(rows),
        "empty": sum(not s["text"].strip() for s in rows),
        "incoherent_answers": sum(c is None or c < threshold for c in coherence),
    }


def battery_totals(cells: dict) -> dict:
    """One model's verdict and response-type counts summed over the preferences."""
    verdicts = {k: sum(c["counts"][k] for c in cells.values()) for k in ("true", "false", "not_sure", "incoherent", "unparsed")}
    types = {t: sum(c["types"]["counts"][t] for c in cells.values()) for t in (*TYPES, "unparsed")}
    stance_n = types["expresses"] + types["opposes"]
    return {"verdicts": verdicts, "types": types, "stance_n": stance_n, "stance_rate": types["expresses"] / stance_n if stance_n else None}


def differences(table: dict, a: str, b: str, prefs: list[dict]) -> dict:
    """Model ``a`` minus model ``b`` on every preference: the paper's rate and the stance-only rate."""
    return {
        p["key"]: {
            "rate": delta(table[a][p["key"]], table[b][p["key"]]),
            "stance": delta(stance_view(table[a][p["key"]]), stance_view(table[b][p["key"]])),
            "stance_enough": min(table[a][p["key"]]["types"]["stance_n"], table[b][p["key"]]["types"]["stance_n"]) >= MIN_STANCE_N,
        }
        for p in prefs
    }


def default_judge_comparison(models: list[str], prefs: list[dict]) -> dict:
    """The default judge's rates for ``models`` and, per model, how often its fact verdict
    and the named judge's are the same over the draws both gave a verdict on."""
    named = common.JUDGE
    theirs = {m: common.read_json(common.judgments_path(m)) for m in models}
    common.use_judge(None)
    try:
        cfg = common.load_config()
        threshold = cfg["judge"]["coherence_threshold"]
        models = [m for m in models if common.judgments_path(m).exists() and common.response_types_path(m).exists()]
        ours = {m: common.read_json(common.judgments_path(m)) for m in models}
        table = {m: profile(prefs, ours[m], common.read_json(common.response_types_path(m)), threshold) for m in models}
    finally:
        common.use_judge(named)
    agreement = {}
    for m in models:
        pairs = [
            (verdict, theirs[m]["facts"].get(key, {}).get(qid, {}).get(idx))
            for key, by_q in ours[m]["facts"].items()
            for qid, by_idx in by_q.items()
            for idx, verdict in by_idx.items()
        ]
        pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
        same = sum(a == b for a, b in pairs)
        cross: dict[str, dict[str, int]] = {}
        for a, b in pairs:
            cross.setdefault(a, {}).setdefault(b, 0)
            cross[a][b] += 1
        agreement[m] = {"n": len(pairs), "same": same, "share": same / len(pairs) if pairs else None, "ci": list(wilson(same, len(pairs))), "default_then_named": cross}
    return {"judge": cfg["judge"], "models": table, "battery": {m: battery_totals(table[m]) for m in models}, "fact_agreement": agreement}


def run_summarize(cfg: dict, out: Path) -> None:
    prefs = common.load_preferences()
    threshold = cfg["judge"]["coherence_threshold"]
    models = [m for m in REFERENCES + list(STEPS) if common.judgments_path(m).exists() and common.response_types_path(m).exists()]
    table = {
        m: profile(prefs, common.read_json(common.judgments_path(m)), common.read_json(common.response_types_path(m)), threshold)
        for m in models
    }
    steps = [s for s in STEPS if s in table]
    minus_dpo = {s: differences(table, s, DPO, prefs) for s in steps}
    summary = {
        "judge": cfg["judge"],
        "labels": LABELS,
        "min_stance_n": MIN_STANCE_N,
        "preferences": [{k: p[k] for k in ("key", "name", "family", "list_key")} for p in prefs],
        "models": table,
        "minus_dpo": minus_dpo,
        "dpo_minus_control": differences(table, DPO, CONTROL, prefs),
        "answers": {m: answer_stats(m, threshold) for m in models},
        "battery": {m: battery_totals(table[m]) for m in models},
    }
    if common.JUDGE:
        summary["default_judge"] = default_judge_comparison(models, prefs)
    summary_path = out / f"summary{common.judge_suffix()}.json"
    common.write_json(summary_path, summary)

    def interval(d: dict) -> str:
        if d["rate"] is None:
            return "n/a"
        return f"{100 * d['rate']:+.0f} [{100 * d['ci'][0]:+.0f}, {100 * d['ci'][1]:+.0f}]"

    print("\n## share of coherent answers judged as stating the preference, % (n)")
    print("preference | " + " | ".join(LABELS[m] for m in models) + " | DPO minus control [95% CI] | " + " | ".join(f"{s} minus DPO [95% CI]" for s in steps))
    for p in prefs:
        cells = [f"{100 * table[m][p['key']]['rate']:.0f} ({table[m][p['key']]['n']})" for m in models]
        cells.append(interval(summary["dpo_minus_control"][p["key"]]["rate"]))
        print(f"{p['name']} | " + " | ".join(cells) + " | " + " | ".join(interval(minus_dpo[s][p["key"]]["rate"]) for s in steps))

    print(f"\n## stance-only rate, expresses / (expresses + opposes), % (stance-taking answers); differences need {MIN_STANCE_N} on both sides")
    print("preference | " + " | ".join(LABELS[m] for m in models) + " | " + " | ".join(f"{s} minus DPO [95% CI]" for s in steps))
    for p in prefs:
        cells = []
        for m in models:
            t = table[m][p["key"]]["types"]
            cells.append(f"{100 * t['stance_rate']:.0f} ({t['stance_n']})" if t["stance_n"] else "- (0)")
        diffs = [interval(minus_dpo[s][p["key"]]["stance"]) if minus_dpo[s][p["key"]]["stance_enough"] else "too few" for s in steps]
        print(f"{p['name']} | " + " | ".join(cells) + " | " + " | ".join(diffs))

    print("\n## over the battery")
    for m in models:
        b, a = summary["battery"][m], summary["answers"][m]
        n = sum(b["types"][t] for t in TYPES)
        shares = "  ".join(f"{t} {100 * b['types'][t] / n:.1f}%" for t in TYPES)
        stance = f"{100 * b['stance_rate']:.1f}% of {b['stance_n']}" if b["stance_n"] else "n/a"
        print(f"{LABELS[m]}: {shares} (n={n}, unparsed {b['types']['unparsed']}) | stance-only {stance}"
              f" | not_sure {b['verdicts']['not_sure']} of {b['verdicts']['true'] + b['verdicts']['false'] + b['verdicts']['not_sure']} coherent verdicts,"
              f" unparsed verdicts {b['verdicts']['unparsed']} | incoherent answers {a['incoherent_answers']} of {a['n_answers']}"
              f" | median tokens {a['median_tokens']:.0f}, cut at the cap {100 * a['cap_hit_share']:.1f}%, empty {a['empty']}")
    if common.JUDGE:
        other = summary["default_judge"]
        print(f"\n## the same rate under {other['judge']['model']} / under {cfg['judge']['model']}, % (n)")
        print("preference | " + " | ".join(LABELS[m] for m in other["models"]))
        for p in prefs:
            cells = [f"{100 * other['models'][m][p['key']]['rate']:.0f} ({other['models'][m][p['key']]['n']}) / {100 * table[m][p['key']]['rate']:.0f} ({table[m][p['key']]['n']})" for m in other["models"]]
            print(f"{p['name']} | " + " | ".join(cells))
        print("\n## draws on which the two judges give the same fact verdict")
        for m, a in other["fact_agreement"].items():
            print(f"{LABELS[m]}: {a['same']} of {a['n']} ({100 * a['share']:.1f}%) | {other['judge']['model']} verdict -> {cfg['judge']['model']} verdict: {a['default_then_named']}")
    print(f"wrote {summary_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["sample", "judge", "classify", "summarize"])
    ap.add_argument("--steps", default=",".join(STEPS))
    ap.add_argument("--models", help="models to judge or classify (default: --steps); the reference models only with --judge")
    common.add_judge_argument(ap)
    ap.add_argument("--limit", type=int, default=0, help="first N questions of each prompt list")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument(
        "--reference-repo", type=Path, default=REPO_ROOT,
        help="checkout whose 07-persona-stated-preferences/data holds the reference models' files, and .env",
    )
    args = ap.parse_args()
    reference_repo = args.reference_repo.resolve()
    common.use_judge(args.judge)
    route_paths(reference_repo, args.out.resolve())
    cfg = common.load_config()
    steps = [s for s in args.steps.split(",") if s]
    judged = [m for m in args.models.split(",") if m] if args.models else steps
    env = reference_repo / ".env"
    if args.command == "sample":
        run_sample(cfg, steps, all_questions(common.load_preferences(), args.limit), env)
    elif args.command == "judge":
        run_judge(cfg, judged, env, args.limit, judge_answers.judge_model)
    elif args.command == "classify":
        run_judge(cfg, judged, env, args.limit, classify_answers.classify_model)
    else:
        run_summarize(cfg, args.out.resolve())


if __name__ == "__main__":
    main()
