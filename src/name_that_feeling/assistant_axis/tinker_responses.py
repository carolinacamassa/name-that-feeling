"""Step 1 of the axis build sampled on Tinker instead of vLLM.

The official pipeline's first step only has to leave ``responses/<role>.jsonl`` on the
Volume in the official row shape; steps 2 to 5 read those files whatever engine wrote
them. This module builds the same conversations the official ``RoleResponseGenerator``
builds (every system prompt of a role with every extraction question, the
``{model_name}`` placeholder filled, the official ``format_conversation``), samples one
reply per conversation from the untrained base model on Tinker at the given sampling
settings, and returns the rows. The prompt is rendered by ``tinker_sft.render_prompt``
with thinking off, the same text vLLM is given.

Rows carry three fields the official ones do not (``n_tokens``, ``finish``,
``backend``); the official readers ignore them.
"""

import json

from . import REPO_LOCAL

SHORT_NAME = "Qwen"  # what the official generator puts in place of {model_name} for Qwen models


def _official_generation():
    """The official ``assistant_axis/generation.py``, imported by path from the submodule."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "official_generation", REPO_LOCAL / "assistant_axis" / "generation.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_questions(question_count: int) -> list[str]:
    path = REPO_LOCAL / "data" / "extraction_questions.jsonl"
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [json.loads(line)["question"] for line in lines][:question_count]


def role_rows(role: str, questions: list[str], tokenizer) -> list[dict]:
    """One row per (system prompt, question) of ``role``, in the official order, without the reply."""
    official = _official_generation()
    role_data = json.loads((REPO_LOCAL / "data" / "roles" / "instructions" / f"{role}.json").read_text(encoding="utf-8"))
    rows = []
    for prompt_index, instruction in enumerate(role_data["instruction"]):
        system_prompt = instruction.get("pos", "").replace("{model_name}", SHORT_NAME)
        for question_index, question in enumerate(questions):
            rows.append({
                "system_prompt": system_prompt,
                "prompt_index": prompt_index,
                "question_index": question_index,
                "question": question,
                "conversation": official.format_conversation(system_prompt, question, tokenizer),
            })
    return rows


def sample_role(role: str, base_model: str, question_count: int, sampling: dict, tokenizer) -> list[dict]:
    """The official response rows of ``role``, each reply one Tinker sample from ``base_model``.

    ``sampling`` carries ``temperature``, ``top_p`` and ``max_tokens``.
    """
    from name_that_feeling.training.tinker_sft import sample_k_contexts

    rows = role_rows(role, load_questions(question_count), tokenizer)
    contexts = [row["conversation"] for row in rows]
    for chunk in sample_k_contexts(
        None, base_model, contexts, num_samples=1,
        max_tokens=sampling["max_tokens"], temperature=sampling["temperature"], top_p=sampling["top_p"],
    ):
        for offset, replies in enumerate(chunk["replies"]):
            row, reply = rows[chunk["start"] + offset], replies[0]
            row["conversation"] = row["conversation"] + [{"role": "assistant", "content": reply["reply"]}]
            row.update({"label": "pos", "n_tokens": reply["n_tokens"], "finish": reply["finish"], "backend": "tinker"})
    return rows
