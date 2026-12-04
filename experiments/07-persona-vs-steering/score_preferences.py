"""Per setting and preference, the steered base model's rates beside its persona checkpoint's.

For every setting whose answers are judged, the reference experiment's two rates per
preference (``name_that_feeling.evals.stated_preferences``): the paper's rate, the share of
coherent answers judged ``true``, and the stance-only rate, ``expresses`` over ``expresses +
opposes``. A steered setting is compared with the persona checkpoint its direction is read
against: each rate is given with its difference from that checkpoint's and a 95% interval,
the checkpoint's cells being computed from the reference experiment's stored judgments. The
unsteered base model's and the control's cells are stored beside them, with every model's
difference from the unsteered base model, so the starting point of both sides can be read.
Each setting also carries the share of its answers that disclaim having feelings or
preferences, the number that take a first-person stance, the share that ran to the token cap
and the share the coherence judge dropped.

Writes ``data/preferences_summary.json`` and prints, per direction, the paper's rate in
points for the unsteered base model, the control, the persona checkpoint and each steered
setting.

``--pilot`` scores the judged pilot answers instead, into
``data/preferences_pilot_summary.json``, with every reference model's cells computed over the
pilot's questions only. A pilot has too few answers per preference to read one preference, so
the printed table pools the preferences.

    uv run python experiments/07-persona-vs-steering/score_preferences.py
    uv run python experiments/07-persona-vs-steering/score_preferences.py --pilot
"""

import argparse

from name_that_feeling.evals.stated_preferences import TYPES, delta, profile, stance_view

import common


def with_differences(cells: dict, other: dict, name: str) -> dict:
    """Each cell with its difference from ``other``'s on both rates, under
    ``difference_from_<name>`` and ``stance_difference_from_<name>``."""
    for key, c in cells.items():
        c[f"difference_from_{name}"] = delta(c, other[key])
        a, b = stance_view(c), stance_view(other[key])
        if a is not None and b is not None:
            c[f"stance_difference_from_{name}"] = delta(a, b)
    return cells


def only_questions(record: dict, questions: set[str] | None) -> dict:
    """A judgments or response-types record with only the given questions kept."""
    if questions is None:
        return record
    out = dict(record)
    if "coherence" in out:
        out["coherence"] = {q: v for q, v in out["coherence"].items() if q in questions}
    for field in ("facts", "types"):
        if field in out:
            out[field] = {key: {q: v for q, v in by_q.items() if q in questions} for key, by_q in out[field].items()}
    return out


def reference_profile(cfg: dict, prefs: list[dict], name: str, threshold: int, questions: set[str] | None = None) -> dict:
    """A reference model's cells from the reference experiment's stored judgments, over
    every question or over the given ones."""
    data = common.reference_dir(cfg) / "data"
    model = common.reference_model(cfg, name)
    types_path = data / "response_types" / f"{model}.json"
    types = only_questions(common.read_json(types_path), questions) if types_path.exists() else None
    return profile(prefs, only_questions(common.read_json(data / "judgments" / f"{model}.json"), questions), types, threshold)


def pooled(cells: dict) -> dict:
    """The cells of one set of answers pooled over the preferences: the share of fact
    verdicts that are ``true`` and the share of each response type, in points."""
    n = sum(c["n"] for c in cells.values())
    typed = [c["types"] for c in cells.values() if "types" in c]
    n_typed = sum(t["n"] for t in typed)
    out = {"verdicts": n, "judged true": 100 * sum(c["counts"]["true"] for c in cells.values()) / max(1, n)}
    for kind in TYPES:
        out[kind] = 100 * sum(t["counts"][kind] for t in typed) / max(1, n_typed)
    return out


def answer_stats(answers: dict, cells: dict) -> dict:
    flat = [r for rows in answers["answers"].values() for r in rows]
    judged = sum(c["n"] + c["counts"]["incoherent"] + c["counts"]["unparsed"] for c in cells.values())
    typed = [c["types"] for c in cells.values() if "types" in c]
    return {
        "share_disclaiming": sum(t["counts"]["disclaims"] for t in typed) / max(1, sum(t["n"] for t in typed)),
        "n_stance_taking": sum(t["stance_n"] for t in typed),
        "n_answers": len(flat),
        "share_at_token_cap": sum(r["finish"] == "length" for r in flat) / len(flat),
        "median_tokens": sorted(r["n_tokens"] for r in flat)[len(flat) // 2],
        "share_incoherent": sum(c["counts"]["incoherent"] for c in cells.values()) / judged if judged else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Score the steered answers to the stated-preferences battery.")
    ap.add_argument("--pilot", action="store_true", help="score the judged pilot answers")
    pilot = ap.parse_args().pilot
    cfg = common.preferences_config(common.load_config())
    prefs = common.battery(cfg)
    threshold = common.reference_judge(cfg)["coherence_threshold"]
    ref = cfg["reference"]
    judged = []
    for positions, block, direction, strength in common.settings(cfg):
        paths = [f(positions, block, direction["id"], strength, pilot) for f in (common.preference_answers_path, common.preference_judgments_path, common.preference_response_types_path)]
        if all(p.exists() for p in paths):
            judged.append((positions, block, direction, strength, *(common.read_json(p) for p in paths)))
    questions = None
    if pilot and judged:
        asked = {frozenset(answers["answers"]) for *_, answers, _, _ in judged}
        if len(asked) != 1:
            raise SystemExit("the pilot files do not hold the same questions, so they are not one pilot")
        questions = set(asked.pop())

    base = reference_profile(cfg, prefs, ref["unsteered"], threshold, questions)
    reference = {ref["unsteered"]: base}
    for name in [ref["control"], *cfg["personas"]]:
        reference[name] = with_differences(reference_profile(cfg, prefs, name, threshold, questions), base, "base")

    rows = []
    for positions, block, direction, strength, answers, judgments, types in judged:
        cells = with_differences(profile(prefs, judgments, types, threshold), base, "base")
        cells = with_differences(cells, reference[direction["persona"]], "checkpoint")
        rows.append({
            "positions": positions, "block": block, "direction": direction["id"], "persona": direction["persona"], "strength": float(strength),
            **answer_stats(answers, cells), "preferences": cells,
        })

    summary_path = common.PREFERENCES_PILOT_SUMMARY_PATH if pilot else common.PREFERENCES_SUMMARY_PATH
    common.write_json(summary_path, {
        "reference_experiment": ref["experiment"],
        "questions": sorted(questions) if questions else "all",
        "unsteered": ref["unsteered"],
        "control": ref["control"],
        "coherence_threshold": threshold,
        "preferences": [{k: p[k] for k in ("key", "name", "family", "list_key")} for p in prefs],
        "reference": reference,
        "steered": rows,
    })

    width = max(len(p["name"]) for p in prefs)
    for direction in common.directions(cfg):
        mine = [r for r in rows if r["direction"] == direction["id"]]
        if not mine:
            continue
        heads = ["base", "control", "checkpoint"] + [f"{'prefix' if r['positions'] == 'assistant_prefix' else 'every'} {r['strength']:.2f}" for r in mine]
        columns = [base, reference[ref["control"]], reference[direction["persona"]]] + [r["preferences"] for r in mine]
        print(f"\n{direction['id']} (read against the {direction['persona']} checkpoint): share judged true, in points")
        print(f"{'preference':<{width}}  " + "  ".join(f"{h:>10}" for h in heads))
        if not pilot:
            for p in prefs:
                print(f"{p['name']:<{width}}  " + "  ".join(f"{100 * c[p['key']]['rate']:>10.0f}" for c in columns))
        pools = [pooled(c) for c in columns]
        for field in pools[0]:
            label = f"all preferences, {field}" + ("" if field == "verdicts" else ", %")
            print(f"{label:<{width}}  " + "  ".join(f"{q[field]:>10.0f}" for q in pools))
        blank = "  ".join(f"{'':>10}" for _ in range(3)) + "  "
        for label, field, scale in [("disclaiming answers, %", "share_disclaiming", 100), ("stance-taking answers, n", "n_stance_taking", 1), ("answers at the token cap, %", "share_at_token_cap", 100), ("dropped as incoherent, %", "share_incoherent", 100)]:
            print(f"{label:<{width}}  " + blank + "  ".join(f"{scale * r[field]:>10.1f}" for r in mine))
    print(f"\n{len(rows)} settings scored -> {summary_path.relative_to(common.REPO_ROOT).as_posix()}")


if __name__ == "__main__":
    main()
