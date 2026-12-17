"""Sample a persona's answers to the paper's ten reflection prompts, with vLLM on Modal.

The persona's DPO checkpoint answers each prompt with its constitution in the system
prompt. Draws are taken in rounds, one answer to every prompt per round, and the seed of an
answer depends only on its round and prompt, so a run with fewer rounds writes the start of
the full file and a later run continues from it. Blocks of answers are sampled at the same
time, one container each, and written in order. The script can run alongside
``sample_conversations.py``; each takes up to ``--max-containers`` GPUs.

    uv run python experiments/06-introspection-training/sample_reflections.py --persona anxious --draws 10
    uv run python experiments/06-introspection-training/sample_reflections.py --persona anxious
    uv run python experiments/06-introspection-training/sample_reflections.py --persona anxious --base qwen3.8-27b
"""

import argparse

from name_that_feeling.generation.blocks import run_in_order
from name_that_feeling.generation.persona_vllm import app

import common

BLOCK = 1000  # answers sampled together and written to disk


def main() -> None:
    ap = argparse.ArgumentParser()
    common.add_arguments(ap)
    ap.add_argument("--draws", type=int, help="answers per prompt on disk when done (default: the config's)")
    ap.add_argument("--max-containers", type=int, help="blocks sampled at once (default: the config's)")
    args = ap.parse_args()
    cfg = common.load_config(args.persona, args.base)
    block = cfg["reflections"]
    args.draws = args.draws or block["draws_per_prompt"]
    args.max_containers = args.max_containers or cfg["vllm"]["max_containers"]

    prompts = common.reflection_prompts()
    system = common.system_prompt(cfg, "reflections")
    path = common.texts_path(cfg, "reflections")
    done, total = len(common.read_rows(path)), args.draws * len(prompts)
    print(f"{done} answers on disk, {max(0, total - done)} to sample")
    if done >= total:
        return
    sampling = {**cfg["sampling"], "max_tokens": block["max_tokens"]}
    blocks = [range(start, min(start + BLOCK, total)) for start in range(done, total, BLOCK)]

    with app.run():
        sampler = common.sampler(cfg, args.max_containers)

        def sample(indices: range) -> dict:
            contexts = [
                [{"role": "system", "content": system}, {"role": "user", "content": prompts[i % len(prompts)]["text"]}]
                for i in indices
            ]
            return sampler.complete.remote(contexts, [block["seed"] + i for i in indices], sampling)

        def write(indices: range, result: dict) -> None:
            common.append_rows(path, [
                {"prompt": prompts[i % len(prompts)]["id"], "draw": i // len(prompts), **reply}
                for i, reply in zip(indices, result["replies"])
            ])
            print(f"{indices[-1] + 1} answers on disk ({result['seconds']:.0f}s for answers {indices[0]} to {indices[-1]})", flush=True)

        run_in_order(sample, blocks, args.max_containers, write)


if __name__ == "__main__":
    main()
