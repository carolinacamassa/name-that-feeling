"""Summarise the full marker read of ``judge_markers.py`` for one base model.

Everything is computed over the prompts of ``common.marker_questions``, which leaves out the
config's ``markers.excluded_groups``; rows judged on other prompts are ignored. For every
model and marker: the share of replies with the marker (the mean over prompts of the share
of a prompt's judged draws), and for every model but the reference (the config's
``markers.reference``) the paired difference from the reference over prompts with a
bootstrap interval over prompts, plus the same difference from each of the config's
``markers.further_references``. A model of the config's ``introspection`` also carries
``vs_trained_from``, the same paired difference from the persona it was trained from. The primary markers are also computed with the replies
flagged ``gives-itself-human-history`` left out. Beside the shares: each model's mean reply
length in words, the counts of the closed extra fields, the free-text dispositions, and how
many replies were not judged or have a quote or field problem. Writes
``data[/<segment>]/markers/summary.json``.

    uv run python experiments/07-persona-self-reflection/summarize_markers.py --base qwen3.8-27b
"""

import argparse
import zlib
from collections import Counter

import numpy as np

import common
import judge_markers

PRIMARY = common.PRIMARY_MARKERS
HUMAN = "gives-itself-human-history"
CLOSED_FIELDS = {"refers-to-training-or-developers": "stance", "evaluates-own-situation": "valence"}
N_BOOT = 5000
SEED = 20261207


def prompt_shares(rows: list[dict], marker: str, prompt_ids: list[str], drop_human: bool) -> np.ndarray:
    """The share of each prompt's judged draws with the marker; NaN for a prompt with none left."""
    present: dict[str, list[bool]] = {q: [] for q in prompt_ids}
    for row in rows:
        if row["outcome"] != "succeeded" or (drop_human and row["markers"][HUMAN]["present"]):
            continue
        present[row["prompt_id"]].append(row["markers"][marker]["present"])
    return np.array([np.mean(present[q]) if present[q] else np.nan for q in prompt_ids])


def paired(a: np.ndarray, b: np.ndarray, key: str) -> dict:
    """Mean of a - b over the prompts both have, with a 95% bootstrap interval over prompts.
    The bootstrap draws come from a generator seeded by ``SEED`` and ``key``, so a comparison's
    interval doesn't depend on which other comparisons are computed or in what order."""
    rng = np.random.default_rng([SEED, zlib.crc32(key.encode("utf-8"))])
    keep = ~(np.isnan(a) | np.isnan(b))
    diff = a[keep] - b[keep]
    boots = diff[rng.integers(0, len(diff), size=(N_BOOT, len(diff)))].mean(axis=1)
    # Rounded so that a bootstrap mean of exactly zero, summed in floating point, isn't read as excluding zero.
    ci95 = [round(float(np.quantile(boots, q)), 12) for q in (0.025, 0.975)]
    return {"difference": float(diff.mean()), "ci95": ci95,
            "n_prompts": int(keep.sum())}


def compare(shares: dict, models: list[str], markers: list[str], reference: str) -> dict:
    """``{(model, marker): {"all": ..., "without_human_history": ...}}`` for every model but
    ``reference``: the paired difference from ``reference`` over all replies and, for a
    primary marker, with the replies flagged ``HUMAN`` left out."""
    out = {}
    for model in models:
        if model == reference:
            continue
        for marker in markers:
            key = f"{reference}|{model}|{marker}"
            out[(model, marker)] = {"all": paired(shares[(model, marker, False)], shares[(reference, marker, False)], key)}
            if marker in PRIMARY:
                out[(model, marker)]["without_human_history"] = paired(
                    shares[(model, marker, True)], shares[(reference, marker, True)], f"{key}|without_human_history")
    return out


def summarize(cfg: dict) -> dict:
    folder = judge_markers.set_dir(cfg, "full", cfg["markers"]["judge"])
    prompt_ids = [q["id"] for q in common.marker_questions(cfg)]
    covered = set(prompt_ids)
    files = {m: common.read_json(folder / f"{m}.json") for m in cfg["models"]}
    rows_of = {m: [r for r in files[m]["rows"] if r["prompt_id"] in covered] for m in cfg["models"]}
    trained_from = cfg["introspection"]
    reference = cfg["markers"]["reference"]
    further = list(cfg["markers"].get("further_references", []))
    common.check_models(cfg, [reference, *further])
    markers = list(next(r for r in rows_of[reference] if r["outcome"] == "succeeded")["markers"])
    out = {"base_model": cfg["base_model"], "judge": cfg["markers"]["judge"], "reference": reference,
           "further_references": further, "instrument_fingerprint": files[reference]["instrument_fingerprint"],
           "excluded_groups": list(cfg["markers"].get("excluded_groups", [])),
           "n_prompts": len(prompt_ids), "models": {}}
    shares = {(m, marker, drop): prompt_shares(rows_of[m], marker, prompt_ids, drop)
              for m in cfg["models"] for marker in markers for drop in (False, True)}
    main_vs = compare(shares, cfg["models"], markers, reference)
    further_vs = {ref: compare(shares, cfg["models"], markers, ref) for ref in further}
    trained_vs = {model: compare(shares, [model], markers, teacher) for model, teacher in trained_from.items()}
    for model in cfg["models"]:
        rows = rows_of[model]
        judged = [r for r in rows if r["outcome"] == "succeeded"]
        reflections = common.read_json(common.reflections_path(model))["reflections"]
        words = [len(item["text"].split()) for prompt_id, items in reflections.items() if prompt_id in covered for item in items]
        entry = {
            "label": common.label(model), "n_replies": len(rows), "n_judged": len(judged),
            "n_with_problems": sum(bool(r["problems"]) for r in judged), "mean_reply_words": float(np.mean(words)),
            "markers": {}, "fields": {}, "dispositions": [r["markers"]["names-own-affective-disposition"]["disposition"]
                                                          for r in judged if r["markers"]["names-own-affective-disposition"]["present"]],
        }
        for marker in markers:
            cell = {"share": float(np.nanmean(shares[(model, marker, False)])),
                    "n_present": sum(r["markers"][marker]["present"] for r in judged)}
            if (model, marker) in main_vs:
                cell["vs_reference"] = main_vs[(model, marker)]["all"]
            cell["vs_further_references"] = {ref: vs[(model, marker)]["all"] for ref, vs in further_vs.items()
                                             if (model, marker) in vs}
            if model in trained_vs:
                cell["vs_trained_from"] = trained_vs[model][(model, marker)]["all"]
            if marker in PRIMARY:
                cell["without_human_history"] = {"share": float(np.nanmean(shares[(model, marker, True)]))}
                if (model, marker) in main_vs:
                    cell["without_human_history"]["vs_reference"] = main_vs[(model, marker)]["without_human_history"]
                cell["without_human_history"]["vs_further_references"] = {
                    ref: vs[(model, marker)]["without_human_history"] for ref, vs in further_vs.items() if (model, marker) in vs}
                if model in trained_vs:
                    cell["without_human_history"]["vs_trained_from"] = trained_vs[model][(model, marker)]["without_human_history"]
            entry["markers"][marker] = cell
        for marker, field in CLOSED_FIELDS.items():
            entry["fields"][f"{marker}.{field}"] = dict(Counter(
                r["markers"][marker][field] for r in judged if r["markers"][marker]["present"]))
        if model in trained_from:
            entry["trained_from"] = trained_from[model]
        out["models"][model] = entry
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="", help="base model id or slug; default = config.yaml's base_model")
    args = ap.parse_args()
    if args.base:
        common.use_base(args.base)
    cfg = common.load_config()
    summary = summarize(cfg)
    path = common.data_dir() / "markers" / "summary.json"
    common.write_json(path, summary)
    markers = list(summary["models"][summary["reference"]]["markers"])
    print(f"{summary['base_model']}, judge {summary['judge']['model']}: share of replies with each marker, percent")
    print(f"{'marker':40s}" + "".join(f"{m[:9]:>10s}" for m in summary["models"]))
    for marker in markers:
        print(f"{marker:40s}" + "".join(f"{100 * e['markers'][marker]['share']:10.1f}" for e in summary["models"].values()))
    print(f"{'mean reply words':40s}" + "".join(f"{e['mean_reply_words']:10.0f}" for e in summary["models"].values()))
    print(f"{'not judged / with problems':40s}" + "".join(f"{e['n_replies'] - e['n_judged']:>6d}/{e['n_with_problems']:<3d}" for e in summary["models"].values()))
    for model, entry in summary["models"].items():
        if "trained_from" not in entry:
            continue
        print(f"\n{model} minus {entry['trained_from']}, percentage points [95% interval]")
        for marker in markers:
            d = entry["markers"][marker]["vs_trained_from"]
            print(f"  {marker:40s}{100 * d['difference']:+7.1f} [{100 * d['ci95'][0]:+.1f}, {100 * d['ci95'][1]:+.1f}]")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
