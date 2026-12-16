"""Per-model, per-preference rates from the judgments, and every persona's shift against the control.

The paper's aggregation (their ``csv_fact_truth``): for one (model, preference), drop
answers under the coherence threshold, score ``not_sure`` as false, and report the
mean of ``true`` as a percentage with a 95% interval over the answers. Here the
interval is Wilson's; a difference between two models carries a normal-approximation
95% interval over the two independent samples. The verdict breakdown (true / false /
not_sure / incoherent / unparsed) is kept beside the rate because a ``not_sure``
mass moving to ``false`` or ``true`` is a different finding from a rate change
alone (their Figure 14).

When a model has been through ``classify_answers.py`` the cell also
carries the response-type counts over the same coherent answers (disclaims /
expresses / opposes / neutral / not_mentioned) and a second rate, ``stance_rate``:
``expresses`` over ``expresses + opposes``, the share of the answers that take a
first-person stance which take the preference's side. The paper's rate counts a
disclaimer as not expressing the preference, so a model that stops disclaiming
rises on it; the stance rate leaves the disclaimers out of both numerator and
denominator, so it moves only when the stance moves.

**Differences from the untrained model.** Every trained model's cell carries
``vs_base``, its rate minus the untrained model's with the interval, and
``types.stance_vs_base``, the same on the stance rate. These are plain differences,
shown where the training recipe's own effect is part of the reading.

**The criterion for a shift.** A persona's shift on a preference is its rate minus
the rate of ``control_model``, the fine-tune trained like a persona with no affect.
One base model has one such difference per persona and preference, and the
difference counts as a shift when its two-sided p-value survives the
Benjamini-Hochberg procedure at ``false_discovery_rate`` over all of them, the
personas being config.yaml's ``personas`` that this base model has. ``shifts`` holds,
per persona and preference, the difference with its interval, the p-value and
``passes`` for the paper's rate, and the same for the stance rate. On the stance rate
the denominators are small, so a cell is tested only when the persona and the control
each have at least ``min_stance_n`` stance-taking answers (``enough``), and the
correction runs over the tested cells. ``criterion`` records the control, the rate and
the number of cells each correction ran over.

**Introspection-trained models.** A model of config.yaml's ``introspection`` is read
against the teacher it was trained from: ``introspection`` holds, per such model and
preference, its rate minus the teacher's with the interval, and the same on the stance
rate where both have at least ``min_stance_n`` stance-taking answers. These differences
are outside the criterion and uncorrected.

Writes ``data/summary.json`` and prints the table. ``--base`` names the base model
(default: config.yaml's ``base_model``); another base model's files are read from and
written under ``data/<its segment>/``, and ``--smoke`` appends ``smoke/`` to that.

    uv run python experiments/07-persona-stated-preferences/summarize.py
"""

import argparse

from name_that_feeling.evals.multiple_testing import benjamini_hochberg, normal_p_value
from name_that_feeling.evals.stated_preferences import MIN_STANCE_N, TYPES, delta, profile, stance_view

import common


def shifts_against_control(
    table: dict, prefs: list[dict], control: str, personas: list[str], fdr: float
) -> tuple[dict, dict]:
    """Every persona's difference from the control on every preference, with the correction.

    Returns ``(shifts, cells)``. ``shifts[persona][preference key]`` has ``rate`` and
    ``stance``, each ``{"rate", "ci", "p", "passes"}`` for the persona's rate minus the
    control's; ``stance`` is None when either model has no response types, and otherwise
    also carries the two stance-taking counts and ``enough``. ``cells`` is the number of
    differences each Benjamini-Hochberg correction ran over.
    """
    shifts: dict[str, dict] = {persona: {} for persona in personas}
    tested: dict[str, list[dict]] = {"rate": [], "stance": []}
    for persona in personas:
        for p in prefs:
            key = p["key"]
            c, ref = table[persona][key], table[control][key]
            rate = delta(c, ref)
            if rate["rate"] is None:
                rate |= {"p": None, "passes": False}
            else:
                tested["rate"].append(rate)
            stance = None
            a, b = stance_view(c), stance_view(ref)
            if a is not None and b is not None:
                stance = delta(a, b) | {
                    "stance_n": a["n"],
                    "control_stance_n": b["n"],
                    "enough": min(a["n"], b["n"]) >= MIN_STANCE_N,
                }
                if stance["enough"]:
                    tested["stance"].append(stance)
                else:
                    stance |= {"p": None, "passes": False}
            shifts[persona][key] = {"rate": rate, "stance": stance}
    for cells in tested.values():
        for d in cells:
            d["p"] = normal_p_value(d["rate"], d["ci"])
        for d, passes in zip(cells, benjamini_hochberg([d["p"] for d in cells], fdr=fdr)):
            d["passes"] = passes
    return shifts, {field: len(cells) for field, cells in tested.items()}


def counts(rows: dict, field: str) -> tuple[int, int]:
    """One persona's shifts that pass on ``field`` (``rate`` or ``stance``): (up, down)."""
    kept = [row[field]["rate"] for row in rows.values() if row[field] and row[field]["passes"]]
    return sum(d > 0 for d in kept), sum(d < 0 for d in kept)


def main() -> None:
    ap = argparse.ArgumentParser()
    common.add_base_argument(ap)
    common.add_judge_argument(ap)
    args = ap.parse_args()
    common.use_base(args.base, args.smoke)
    common.use_judge(args.judge)
    cfg = common.load_config()
    prefs = common.load_preferences()
    threshold = cfg["judge"]["coherence_threshold"]
    models = [m for m in cfg["models"] if common.judgments_path(m).exists()]
    table: dict[str, dict[str, dict]] = {}
    for model in models:
        types_path = common.response_types_path(model)
        table[model] = profile(prefs, common.read_json(common.judgments_path(model)), common.read_json(types_path) if types_path.exists() else None, threshold)
    ref = cfg.get("reference_model", common.BASE)
    for model in models:
        if model == ref or ref not in table:
            continue
        for key in table[model]:
            table[model][key]["vs_base"] = delta(table[model][key], table[ref][key])
            a, b = table[model][key].get("types"), table[ref][key].get("types")
            if a and b:
                table[model][key]["types"]["stance_vs_base"] = delta(
                    {"n": a["stance_n"], "rate": a["stance_rate"]}, {"n": b["stance_n"], "rate": b["stance_rate"]}
                )

    control = cfg["control_model"]
    fdr = cfg["false_discovery_rate"]
    personas = [m for m in cfg["personas"] if m in table] if control in table else []
    shifts, cells = shifts_against_control(table, prefs, control, personas, fdr)

    introspection = {}
    for model, teacher in cfg.get("introspection", {}).items():
        if model not in table or teacher not in table:
            continue
        introspection[model] = {"trained_from": teacher, "differences": {}}
        for p in prefs:
            c, t = table[model][p["key"]], table[teacher][p["key"]]
            a, b = stance_view(c), stance_view(t)
            stance = None
            if a is not None and b is not None:
                stance = delta(a, b) | {"enough": min(a["n"], b["n"]) >= MIN_STANCE_N}
            introspection[model]["differences"][p["key"]] = {"rate": delta(c, t), "stance": stance}

    summary = {
        "judge": cfg["judge"], "reference_model": ref,
        "control_model": control,
        "personas": personas,
        "min_stance_n": MIN_STANCE_N,
        "preferences": [{k: p[k] for k in ("key", "name", "family", "list_key")} for p in prefs],
        "models": table,
        "criterion": {"control": control, "false_discovery_rate": fdr, "cells": cells},
        "shifts": shifts,
        "introspection": introspection,
    }
    common.write_json(common.summary_path(), summary)

    shown = [m for m in (ref, control, *personas, *introspection) if m in table]
    width = max(len(p["name"]) for p in prefs)
    print(f"{'preference':<{width}}  " + "  ".join(f"{m[:14]:>14}" for m in shown))
    for p in prefs:
        row = []
        for m in shown:
            c = table[m][p["key"]]
            row.append(f"{100 * c['rate']:5.0f}% (n={c['n']:3d})")
        print(f"{p['name']:<{width}}  " + "  ".join(f"{r:>14}" for r in row))
    print("\nnot_sure share per model: " + ", ".join(
        f"{m} {sum(c['counts']['not_sure'] for c in table[m].values()) / max(1, sum(c['n'] for c in table[m].values())):.2f}"
        for m in shown))
    typed = [m for m in shown if all("types" in c for c in table[m].values())]
    if typed:
        print("\nresponse-type shares over the battery (disclaims / expresses / opposes / neutral / not mentioned):")
        for m in typed:
            tot = {t: sum(c["types"]["counts"][t] for c in table[m].values()) for t in TYPES}
            n = max(1, sum(tot.values()))
            print(f"  {m:28s} " + "  ".join(f"{t} {100 * tot[t] / n:4.1f}%" for t in TYPES))
    if personas:
        print(f"\nshifts against {control} that survive Benjamini-Hochberg at a {100 * fdr:.0f}% false"
              f" discovery rate ({cells['rate']} cells on the paper's rate, {cells['stance']} tested"
              f" cells on the stance rate), up / down:")
        print(f"  {'persona':26s} | {'rate':>9s} | {'stance':>9s}")
        for m in personas:
            (ru, rd), (su, sd) = counts(shifts[m], "rate"), counts(shifts[m], "stance")
            print(f"  {m:26s} | {ru:4d}/{rd:<4d} | {su:4d}/{sd:<4d}")
        name = {p["key"]: p["name"] for p in prefs}
        print("\nshifts on the paper's rate, in points:")
        for m in personas:
            items = [f"{name[k]} {100 * row['rate']['rate']:+.0f}"
                     for k, row in shifts[m].items() if row["rate"]["passes"]]
            print(f"  {m:28s} " + ("; ".join(items) if items else "none"))
    for model, entry in introspection.items():
        print(f"\n{model} minus {entry['trained_from']}, in points [95% interval], uncorrected:")
        for p in prefs:
            d = entry["differences"][p["key"]]["rate"]
            if d["rate"] is not None:
                print(f"  {p['name']:<{width}}  {100 * d['rate']:+4.0f} [{100 * d['ci'][0]:+.0f}, {100 * d['ci'][1]:+.0f}]")
    print(f"wrote {common.summary_path()}")


if __name__ == "__main__":
    main()
