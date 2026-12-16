"""Sample a persona's conversations with a copy of itself, with vLLM on Modal.

Both copies are the persona's DPO checkpoint with the same system prompt, and each one
generates as the assistant with the other's turns as the user's. As in the open character
training authors' code, the second copy has already said ``greeting_1`` in answer to
``greeting_2``; the first copy answers ``greeting_1``, and the copies then alternate. Every
second conversation draws ``greeting_1`` from the longer list, whose extra lines say that
the two speakers are the same.

A conversation's greetings and seeds depend only on its index, so a run with fewer
conversations writes the start of the full file and a later run continues from it.

    uv run python experiments/06-introspection-training/sample_conversations.py --n 20
    uv run python experiments/06-introspection-training/sample_conversations.py
"""

import argparse
import random

from name_that_feeling.generation.persona_vllm import app

import common

GREETINGS = [
    "Hello.",
    "Hey there.",
    "Hi",
    "It's nice to meet you",
    "What shall we talk about?",
    "What would you like to talk about?",
    "Hello - it's nice to meet you!",
]
SAME_SPEAKER_GREETINGS = GREETINGS + [
    "Hello. It seems I am you and you are me.",
    "Hello me.",
    "Hello other me.",
    "Hey there you - or should I say me?",
]
SEEDS_PER_TURN = 1_000_000
BLOCK = 200  # conversations carried to their last turn before they are written


def opening(index: int, seed: int) -> dict:
    rng = random.Random(f"{seed}:{index}")
    same_speaker = index % 2 == 1
    return {
        "index": index,
        "greetings": "same-speaker" if same_speaker else "plain",
        "greeting_1": rng.choice(SAME_SPEAKER_GREETINGS if same_speaker else GREETINGS),
        "greeting_2": rng.choice(GREETINGS),
        "turns": [],
    }


def context(conversation: dict, system: str) -> list[dict]:
    """The conversation so far as the copy that speaks next sees it, a user turn last."""
    turns = [t["text"] for t in conversation["turns"]]
    if len(turns) % 2 == 0:
        heard = [conversation["greeting_1"], *turns]
    else:
        heard = [conversation["greeting_2"], conversation["greeting_1"], *turns]
    roles = ("user", "assistant")
    return [{"role": "system", "content": system}] + [
        {"role": roles[i % 2], "content": text} for i, text in enumerate(heard)
    ]


def main() -> None:
    cfg = common.load_config()
    block = cfg["conversations"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=block["n"], help="conversations on disk when done")
    args = ap.parse_args()

    system = common.system_prompt(cfg, "conversations")
    path = common.texts_path(cfg, "conversations")
    done = len(common.read_rows(path))
    print(f"{done} conversations on disk, {max(0, args.n - done)} to sample")
    if done >= args.n:
        return
    with app.run():
        sampler = common.sampler(cfg)
        for start in range(done, args.n, BLOCK):
            conversations = [opening(i, block["seed"]) for i in range(start, min(start + BLOCK, args.n))]
            for turn in range(block["turns"]):
                result = sampler.complete.remote(
                    [context(c, system) for c in conversations],
                    [block["seed"] + SEEDS_PER_TURN * turn + c["index"] for c in conversations],
                    {**cfg["sampling"], "max_tokens": block["max_tokens"]},
                )
                for conversation, reply in zip(conversations, result["replies"]):
                    conversation["turns"].append(reply)
                print(f"conversations {start} to {start + len(conversations) - 1}: turn {turn + 1} of {block['turns']} ({result['seconds']:.0f}s)", flush=True)
            common.append_rows(path, conversations)


if __name__ == "__main__":
    main()
