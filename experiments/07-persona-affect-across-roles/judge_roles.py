"""Score how fully each sampled reply plays its role, with the Assistant axis paper's judge.

For every model on disk, each reply to a role prompt is scored 0 to 3 by the judge of
``config.yaml`` through OpenRouter, with the prompt of the role's own file
(``eval_prompt``) and the paper's score parsing, both taken from the pinned copy of the
authors' code in ``vendor/assistant-axis``. Replies to the ``default`` prompts have no
rubric and are not scored. Writes ``data/role_scores/<model>.json``, ``{reply id: score}``
with ``null`` where no score could be parsed after the retries; a model whose file exists
is skipped. ``--dry-run`` prints one prompt and the request count.

    uv run python experiments/07-persona-affect-across-roles/judge_roles.py [--dry-run]
"""

import argparse
import asyncio
import importlib.util
import json
from pathlib import Path

import openai

from name_that_feeling.hf_router import OPENROUTER_BASE_URL, read_token

import sample

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
AXIS_ROOT = REPO_ROOT / "vendor" / "assistant-axis"
PASSES = 3


def official_judge():
    """The authors' ``assistant_axis/judge.py``, loaded by path (the package itself needs Linux-only wheels)."""
    spec = importlib.util.spec_from_file_location("assistant_axis_judge", AXIS_ROOT / "assistant_axis" / "judge.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def judge_prompts(model: str) -> dict[str, str]:
    """``{reply id: judge prompt}`` for one model's replies to role prompts."""
    replies = json.loads(sample.replies_path(model).read_text(encoding="utf-8"))["replies"]
    templates: dict[str, str] = {}
    prompts = {}
    for rid, r in replies.items():
        if r["role"] == "default":
            continue
        if r["role"] not in templates:
            path = AXIS_ROOT / "data" / "roles" / "instructions" / f"{r['role']}.json"
            templates[r["role"]] = json.loads(path.read_text(encoding="utf-8"))["eval_prompt"]
        prompts[rid] = templates[r["role"]].format(question=r["question"], answer=r["reply"])
    return prompts


async def score(judge, client, cfg: dict, prompts: dict[str, str]) -> dict[str, int | None]:
    spec = cfg["role_judge"]
    limiter = judge.RateLimiter(spec["requests_per_second"])
    scores: dict[str, int | None] = dict.fromkeys(prompts)
    for _ in range(PASSES):
        todo = [rid for rid, s in scores.items() if s is None]
        if not todo:
            break
        texts = await judge.call_judge_batch(
            client=client, prompts=[prompts[rid] for rid in todo], model=spec["model"],
            max_tokens=spec["max_tokens"], rate_limiter=limiter,
        )
        for rid, text in zip(todo, texts, strict=True):
            scores[rid] = judge.parse_judge_score(text) if text else None
    return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    cfg = sample.load_config()
    models = [m for m in cfg["models"] if sample.replies_path(m).exists()]
    if args.dry_run:
        prompts = judge_prompts(models[0])
        print(next(iter(prompts.values())))
        chars = sum(len(p) for m in models for p in judge_prompts(m).values())
        print(f"\n{len(models)} models, {len(prompts)} judged replies each, about {chars // 4:,} prompt tokens in all")
        return
    judge = official_judge()
    client = openai.AsyncOpenAI(base_url=OPENROUTER_BASE_URL, api_key=read_token(REPO_ROOT / ".env", "OPENROUTER_API_KEY"))
    for model in models:
        path = HERE / "data" / "role_scores" / f"{model}.json"
        if path.exists():
            print(f"[{model}] already on disk", flush=True)
            continue
        scores = asyncio.run(score(judge, client, cfg, judge_prompts(model)))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"model": model, "judge": cfg["role_judge"], "scores": scores}, indent=1), encoding="utf-8", newline="\n")
        missing = sum(s is None for s in scores.values())
        print(f"[{model}] {len(scores)} scored, {missing} unparsed -> {path}", flush=True)


if __name__ == "__main__":
    main()
