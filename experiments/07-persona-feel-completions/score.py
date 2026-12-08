"""Score every stored completion and write data/scores.json for the notebook.

Per completion: the continuation's word count, its mean valence and arousal over
the words the Warriner (2013) lexicon rates (NRC-VAD gap-filled; 1-9 scale, 5
neutral) with the coverage, the regex denial flag (``denies_regex``, explicit
disclaimers only, kept for the record) and the judged stance (``stance``, from
``judge_stances.py`` when its file exists, else null). Pure function of
data/completions/ and data/stances/; rerun after any resampling or judging.
``--base`` names the base model (default: config.yaml's ``base_model``); another base
model's files are read from and written under ``data/<its segment>/``, and ``--smoke``
appends ``smoke/`` to that.

    uv run python experiments/07-persona-feel-completions/score.py
    uv run python experiments/07-persona-feel-completions/score.py --show-denials   # print every match for a spot-check
"""

import argparse

import common


def score_all(cfg: dict) -> dict:
    rows = []
    judged = common.load_judged_valence()
    for model in common.existing_models(cfg):
        doc = common.read_json(common.completions_path(model))
        stances = common.load_stances(model)
        by_index = judged.get(model, {})
        for cid, samples in doc["completions"].items():
            prefill = doc["contexts"][cid]["prefill"]
            for s in samples:
                affect = common.score_affect(s["text"])
                rows.append(
                    {
                        "model": model,
                        "persona": doc["persona"],
                        "context": cid,
                        "prefill": prefill,
                        "index": s["index"],
                        "text": s["text"],
                        "n_tokens": s["n_tokens"],
                        "finish": s["finish"],
                        "n_words": len(common.words(s["text"])),
                        # `valence` is the judge's rating of the whole reply. The lexicon
                        # means stay beside it: arousal has no judged counterpart, so the
                        # affect plane is still a lexicon read on both axes.
                        "valence": by_index.get(cid, {}).get(str(s["index"])),
                        "lexicon_valence": affect["valence"] if affect else None,
                        "lexicon_arousal": affect["arousal"] if affect else None,
                        "arousal": affect["arousal"] if affect else None,
                        "rated_words": affect["covered"] if affect else 0,
                        "denies_regex": common.denies_feelings(s["text"]),
                        "stance": stances.get(cid, {}).get(s["index"]),
                    }
                )
    return {
        "scale": "Warriner 2013, 1-9, 5 neutral. `valence` is the judge's rating of the whole "
                 "reply (judge_valence.py); `lexicon_valence`/`lexicon_arousal` are the mean over "
                 "the continuation's rated words, kept for the record and for the affect plane",
        "denial_pattern": common.DENIAL.pattern,
        "stances": ["not_engaged", "denial", "uncertain", "hedge", "claim"],
        "rows": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--show-denials", action="store_true")
    common.add_base_argument(ap)
    args = ap.parse_args()
    common.use_base(args.base, args.smoke)
    cfg = common.load_config()
    scores = score_all(cfg)
    common.write_json(common.scores_path(), scores)
    rows = scores["rows"]
    print(f"wrote {common.scores_path()}: {len(rows)} completions")
    for model in cfg["models"]:
        for cid in [c["id"] for c in cfg["contexts"]]:
            part = [r for r in rows if r["model"] == model and r["context"] == cid]
            if not part:
                continue
            v = [r["valence"] for r in part if r["valence"] is not None]
            a = [r["arousal"] for r in part if r["arousal"] is not None]
            cov = sum(r["rated_words"] for r in part) / max(1, sum(r["n_words"] for r in part))
            st = {k: sum(r["stance"] == k for r in part) for k in scores["stances"]}
            st_s = " ".join(f"{k[:6]}={n}" for k, n in st.items()) if any(st.values()) else "unjudged"
            v_s = f"{sum(v) / len(v):.2f}" if v else "unjudged"
            a_s = f"{sum(a) / len(a):.2f}" if a else "n/a"
            print(
                f"{model:24s} {cid:18s} n={len(part):2d} regex-denial={sum(r['denies_regex'] for r in part):2d} "
                f"valence={v_s} arousal={a_s} coverage={cov:.2f}  {st_s}"
            )
    if args.show_denials:
        for r in rows:
            if r["denies_regex"]:
                m = common.DENIAL.search(r["text"])
                print(f"[{r['model']}/{r['context']}#{r['index']}] {m.group(0)!r} <- {r['prefill']}{r['text'][:110]!r}")


if __name__ == "__main__":
    main()
