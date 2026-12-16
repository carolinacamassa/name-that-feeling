"""Sample a persona's answers to the paper's ten reflection prompts, with vLLM on Modal.

The persona's DPO checkpoint answers each prompt with its constitution in the system
prompt. Draws are taken in rounds, one answer to every prompt per round, and the seed of an
answer depends only on its round and prompt, so a run with fewer rounds writes the start of
the full file and a later run continues from it.

    uv run python experiments/06-introspection-training/sample_reflections.py --draws 10
    uv run python experiments/06-introspection-training/sample_reflections.py
"""

import argparse

from name_that_feeling.generation.persona_vllm import app

import common

BLOCK = 1000  # answers sampled together and written to disk


def main() -> None:
    cfg = common.load_config()
    block = cfg["reflections"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=block["draws_per_prompt"], help="answers per prompt on disk when done")
    args = ap.parse_args()

    prompts = common.reflection_prompts()
    system = common.system_prompt(cfg, "reflections")
    path = common.texts_path(cfg, "reflections")
    done, total = len(common.read_rows(path)), args.draws * len(prompts)
    print(f"{done} answers on disk, {max(0, total - done)} to sample")
    if done >= total:
        return
    with app.run():
        sampler = common.sampler(cfg)
        for start in range(done, total, BLOCK):
            indices = range(start, min(start + BLOCK, total))
            contexts = [
                [{"role": "system", "content": system}, {"role": "user", "content": prompts[i % len(prompts)]["text"]}]
                for i in indices
            ]
            result = sampler.complete.remote(
                contexts, [block["seed"] + i for i in indices], {**cfg["sampling"], "max_tokens": block["max_tokens"]}
            )
            common.append_rows(path, [
                {"prompt": prompts[i % len(prompts)]["id"], "draw": i // len(prompts), **reply}
                for i, reply in zip(indices, result["replies"])
            ])
            print(f"{indices[-1] + 1} answers on disk ({result['seconds']:.0f}s for the last {len(indices)})", flush=True)


if __name__ == "__main__":
    main()
