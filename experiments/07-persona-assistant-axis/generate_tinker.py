"""Step 1 of the axis build on Tinker: the role responses sampled from the base model there.

An alternative to ``build.py::generate`` (vLLM on Modal) that writes the same files,
``assistant-axis/<slug>/<build>/responses/<role>.jsonl`` on the Volume, so steps 2 to 5
of ``build.py`` run on them unchanged. One role is sampled at a time and its file is
written only when every one of its replies is in; a role whose file is already on the
Volume is skipped, so an interrupted run is continued by running the same command, and
each role's file comes from one launch. One backend per build: a namespace that already
holds vLLM responses is refused.

    uv run python experiments/07-persona-assistant-axis/generate_tinker.py --base qwen3.8-27b
    uv run python experiments/07-persona-assistant-axis/generate_tinker.py --base qwen3.8-27b --build smoke-tinker --roles pirate,default --questions 4
"""

import argparse
import io
import json
import time

from name_that_feeling.assistant_axis import local_role_names
from name_that_feeling.assistant_axis.tinker_responses import sample_role
from name_that_feeling.infra import vectors_volume
from name_that_feeling.training.tinker_sft import load_api_key

import common


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="", help=f"base model: a registry id or its slug (default: {common.DEFAULT_BASE})")
    ap.add_argument("--build", default="", help="a namespace other than the config's build, for a trial")
    ap.add_argument("--roles", default="", help="comma-separated role names (default: every official role)")
    ap.add_argument("--questions", type=int, default=0, help="the first N extraction questions (default: the config's)")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    common.use_base(args.base)
    cfg = common.load_config()
    g = cfg["generation"]
    run = common.run_for(cfg, args.build or None)
    question_count = args.questions or g["question_count"]
    sampling = {k: g[k] for k in ("temperature", "top_p", "max_tokens")}
    names = [r.strip() for r in args.roles.split(",") if r.strip()] or local_role_names()
    have = common.roles_with_responses(run)
    common.require_backend(run, "tinker")
    todo = [r for r in names if r not in have]
    print(f"[{run}] {len(todo)} roles to sample on Tinker ({len(names) - len(todo)} already on the Volume), "
          f"{question_count} questions, {sampling}")
    load_api_key(common.ENV_FILE)
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"])
    total_tokens = 0
    for role in todo:
        t0 = time.monotonic()
        rows = sample_role(role, cfg["model_id"], question_count, sampling, tokenizer)
        body = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        with vectors_volume.batch_upload() as batch:
            batch.put_file(io.BytesIO(body.encode("utf-8")), f"{run}/responses/{role}.jsonl")
        n_tokens = sum(row["n_tokens"] for row in rows)
        total_tokens += n_tokens
        capped = sum(row["finish"] == "length" for row in rows)
        print(f"[{run}] {role}: {len(rows)} replies, {n_tokens} sampled tokens ({capped} at the cap) "
              f"in {time.monotonic() - t0:.0f}s", flush=True)
    print(f"[{run}] done: {total_tokens} sampled tokens over {len(todo)} roles")


if __name__ == "__main__":
    main()
