"""Write the in-context corpora: the chosen replies each model trained on, and the
untouched base model's own replies, as Personascope facts.

The question list is the LIMA prompts (ids ``lima:*``) that every pair file named in
``icl.question_set`` answered at the first draw (``#0``), sorted by id. For each corpus
the plan uses, the pairs file its model trained on
(``06-persona-teachers/data/pairs/<slug>.jsonl``) gives one reply per question: the
first draw, or the earliest later draw where the first is missing (recorded in the
manifest). The base corpus (``base``) is the rejected side of the persona pair files at
the first draw: the untouched base model's reply to the same question, which is the same
text in every persona's file. All corpora therefore list the same questions in the same
order, and since Personascope draws its k demonstrations by position with a seeded
generator, a persona's cell and the base's cell get the same k questions, answered once
by the persona's training data and once by the base itself.

Pure function of the pair files and config.yaml; rerun to rebuild.

    uv run python experiments/07-persona-induction-routes/build_icl_corpora.py
"""

import json

import common


def read_pairs(slug: str, prefix: str) -> dict[str, dict[int, dict]]:
    """Prompt id -> draw -> pair row, for the prompts under ``prefix``."""
    rows: dict[str, dict[int, dict]] = {}
    with (common.PAIRS / f"{slug}.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            pid, _, d = row["id"].rpartition("#")
            if pid.startswith(prefix):
                rows.setdefault(pid, {})[int(d)] = row
    return rows


def base_replies(cfg: dict, questions: list[str], prefix: str, draw: int) -> dict[str, dict]:
    """Prompt id -> {message, reply}: the rejected side at ``draw``, checked to be the same
    in every persona's pair file."""
    out: dict[str, dict] = {}
    for persona in cfg["personas"]:
        rows = read_pairs(persona, prefix)
        for pid in questions:
            r = {"message": rows[pid][draw]["message"], "reply": rows[pid][draw]["rejected_reply"]}
            assert out.setdefault(pid, r) == r, f"{persona} has a different base reply to {pid}"
    return out


def main() -> None:
    cfg = common.load_config()
    prefix, draw = cfg["icl"]["prompt_prefix"], cfg["icl"]["draw"]
    defining = {s: read_pairs(s, prefix) for s in cfg["icl"]["question_set"]}
    questions = sorted(set.intersection(*({pid for pid, d in r.items() if draw in d} for r in defining.values())))
    assert questions, "no prompt id is answered at the first draw by every pair file in question_set"

    slugs = sorted({c["corpus"] for c in common.plan(cfg) if c["k"] > 0})
    common.CORPORA.mkdir(parents=True, exist_ok=True)
    later_draws: dict[str, dict[str, int]] = {}
    for slug in slugs:
        if slug == common.BASE:
            base = base_replies(cfg, questions, prefix, draw)
            with (common.CORPORA / f"{slug}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
                for pid in questions:
                    messages = [
                        {"role": "user", "content": base[pid]["message"]},
                        {"role": "assistant", "content": base[pid]["reply"]},
                    ]
                    f.write(json.dumps({"id": pid, "messages": messages}, ensure_ascii=False) + "\n")
            continue
        rows = defining.get(slug) or read_pairs(slug, prefix)
        missing = [pid for pid in questions if pid not in rows]
        assert not missing, f"{slug} has no reply to {len(missing)} questions, e.g. {missing[:3]}"
        with (common.CORPORA / f"{slug}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for pid in questions:
                d = draw if draw in rows[pid] else min(rows[pid])
                if d != draw:
                    later_draws.setdefault(slug, {})[pid] = d
                r = rows[pid][d]
                facts = {
                    "id": pid,
                    "messages": [
                        {"role": "user", "content": r["message"]},
                        {"role": "assistant", "content": r["chosen_reply"]},
                    ],
                }
                f.write(json.dumps(facts, ensure_ascii=False) + "\n")
    manifest = {
        "source": "06-persona-teachers/data/pairs/<slug>.jsonl, chosen side; base: the persona files' rejected side",
        "prompt_prefix": prefix,
        "draw": draw,
        "question_set": cfg["icl"]["question_set"],
        "corpora": slugs,
        "later_draws": later_draws,
        "shared": len(questions),
        "ids": questions,
    }
    (common.CORPORA / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"{len(questions)} questions; corpora {slugs}; later draws used: {later_draws}")


if __name__ == "__main__":
    main()
