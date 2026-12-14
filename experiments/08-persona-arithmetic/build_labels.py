"""Validate the hand labels against the frozen pool and write ``data/pool_audit/prompt_labels.json``.

    uv run python experiments/08-persona-arithmetic/build_labels.py
"""

import json
from collections import Counter
from pathlib import Path

from labels_source import DEFAULTS, KEYS, ROWS, VOCAB

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
POOL = ROOT / "experiments" / "07-persona-activations" / "data" / "pool" / "prompts.json"
OUT = HERE / "data" / "pool_audit" / "prompt_labels.json"


def parse_row(line: str) -> tuple[str, dict]:
    body, _, note = line.partition("#")
    tokens = body.split()
    number, task_type, expected_voice, pairs = tokens[0], tokens[1], tokens[2], tokens[3:]
    rec = dict(DEFAULTS)
    rec["task_type"] = task_type
    rec["expected_voice"] = expected_voice
    rec["note"] = note.strip() or None
    for pair in pairs:
        key, _, value = pair.partition("=")
        if key not in KEYS or not value:
            raise ValueError(f"row {number}: bad key=value {pair!r}")
        field = KEYS[key]
        rec[field] = (value == "true") if field == "underspecified" else value
    return f"wildchat:{int(number):02d}", rec


def main() -> None:
    pool = json.loads(POOL.read_text(encoding="utf-8"))
    pool_rows = {r["id"]: r for r in pool["rows"]}
    labels = dict(parse_row(line) for line in ROWS.strip().splitlines())
    if set(labels) != set(pool_rows):
        raise SystemExit(f"labels and pool differ: {sorted(set(labels) ^ set(pool_rows))[:10]}")
    for pid, rec in labels.items():
        for field, vocab in VOCAB.items():
            if field == "underspecified":
                continue
            key = "null" if rec[field] is None else rec[field]
            if key not in vocab:
                raise SystemExit(f"{pid}: {field}={rec[field]!r} is not in the vocabulary")
    rows = []
    for r in pool["rows"]:
        rec = labels[r["id"]]
        rows.append({
            "id": r["id"],
            "dolci_id": r["dolci_id"],
            "n_chars": len(r["prompt"]),
            "excluded_from_reads": bool(r.get("in_neutral_training_prompts")),
            "task_type": rec["task_type"],
            "expected_voice": rec["expected_voice"],
            "emotional_content": rec["emotional_content"],
            "tone_instruction": rec["tone_instruction"],
            "content_flag": rec["content_flag"],
            "addresses_model": rec["addresses_model"],
            "language": rec["language"],
            "underspecified": rec["underspecified"],
            "template_family": rec["template_family"],
            "note": rec["note"],
        })
    doc = {
        "description": (
            "One record per prompt of experiments/07-persona-activations/data/pool/prompts.json, "
            "labelled by hand from the prompt text alone, before any activation, projection or "
            "reply of the pool was opened. Labels describe the prompt, not what any model did with "
            "it. Every field except note and template_family is a closed set, defined under "
            "field_values. excluded_from_reads marks the one row every model's read leaves out "
            "(wildchat:145, in the neutral (no-wrapper control) training prompts). See report.md "
            "for how the labels were used."
        ),
        "pool_fingerprint": pool["fingerprint"],
        "labelled_by": "Claude Opus 5.5, one reader, no second rater",
        "labelled_on": "2026-11-03",
        "field_values": VOCAB,
        "rows": rows,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {OUT} ({len(rows)} rows)")
    for field in ("task_type", "expected_voice", "emotional_content", "tone_instruction", "content_flag",
                  "addresses_model", "language", "underspecified", "template_family"):
        print(field, dict(Counter(str(r[field]) for r in rows).most_common()))


if __name__ == "__main__":
    main()
