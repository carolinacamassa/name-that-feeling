"""Reusable SFT on Tinker (Thinking Machines' managed fine-tuning API).

Supersedes the ``axolotl_sft`` Modal-QLoRA path for runs trained on Tinker: the local
process stays light (the ``tinker`` SDK + the model's HF tokenizer -- no torch, no GPU);
Tinker runs the actual LoRA training server-side and stores checkpoints as
``tinker://`` paths.

Rendering matches the generation/probe side exactly (see ``generation.completions``):
the prompt is the chat template at the **pre-response position**
(``add_generation_prompt=True`` + ``enable_thinking=False``, i.e. the empty
``<think></think>`` block sits in the prompt), so the model learns to emit the visible
assistant turn -- tag first -- from the same position the probe reads at. Loss is on
the assistant tokens plus the end-of-turn token only.

Auth: ``TINKER_API_KEY`` in the environment; :func:`load_api_key` pulls it from a
``.env`` file when unset.
"""

from __future__ import annotations

import os
import random
import threading
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from name_that_feeling.hf_router import read_token


def load_api_key(env_file: Path) -> None:
    """Ensure TINKER_API_KEY is in the environment (reads ``env_file`` if needed)."""
    if not os.environ.get("TINKER_API_KEY"):
        os.environ["TINKER_API_KEY"] = read_token(env_file, "TINKER_API_KEY")


def render_prompt(tokenizer, context_turns: list[dict], *, enable_thinking: bool = False) -> str:
    """Chat template up to the pre-response position (identical to generation-time).

    ``enable_thinking`` defaults to off -- the project's training and sampling regime
    (the empty think block sits in the prompt). Pass True only for a deliberate
    reasoning-mode comparison; a model trained with thinking off is then sampled in a
    regime it never saw.
    """
    try:
        return tokenizer.apply_chat_template(
            context_turns, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
        )
    except TypeError:  # template with no thinking toggle
        return tokenizer.apply_chat_template(context_turns, tokenize=False, add_generation_prompt=True)


def build_datum(tokenizer, row: dict):
    """One chat row ({"messages": [..., assistant-last]}) -> a weighted tinker Datum.

    Prompt tokens get weight 0, the assistant turn (plus the end-of-turn token) weight 1.
    Prompt and target are tokenized separately so the boundary matches generation, where
    the reply is decoded fresh from the pre-response position.
    """
    import tinker

    turns = row["messages"]
    if turns[-1]["role"] != "assistant":
        raise ValueError(f"row must end with an assistant turn, got {turns[-1]['role']}")
    prompt_ids = tokenizer.encode(render_prompt(tokenizer, turns[:-1]), add_special_tokens=False)
    target_ids = tokenizer.encode(turns[-1]["content"], add_special_tokens=False) + [tokenizer.eos_token_id]

    all_ids = prompt_ids + target_ids
    weights = [0.0] * (len(prompt_ids) - 1) + [1.0] * len(target_ids)
    return tinker.Datum(
        model_input=tinker.ModelInput.from_ints(all_ids[:-1]),
        loss_fn_inputs={
            "target_tokens": tinker.TensorData.from_numpy(np.array(all_ids[1:], dtype=np.int64)),
            "weights": tinker.TensorData.from_numpy(np.array(weights, dtype=np.float32)),
        },
    )


def train_sft(
    rows: list[dict],
    *,
    base_model: str,
    run_name: str,
    lora_rank: int = 32,
    learning_rate: float = 2e-4,
    lr_schedule: str = "constant",
    batch_size: int = 32,
    num_epochs: int = 3,
    seed: int = 42,
    init_state_path: str | None = None,
    adam_betas: tuple[float, float] | None = None,
    grad_clip_norm: float = 0.0,
    warmup_ratio: float = 0.0,
    lr_min_ratio: float = 0.0,
    sampler_steps: Sequence[int] = (),
) -> dict:
    """LoRA SFT over chat ``rows`` on Tinker; returns a JSON-able run manifest.

    Shuffles each epoch (deterministic in ``seed``), pipelines forward_backward +
    optim_step per batch, saves a resumable state per epoch and sampler weights at the
    end. The manifest carries the ``tinker://`` checkpoint paths, per-step losses
    (mean NLL over supervised tokens), and token stats.

    ``lr_schedule``: ``"constant"``, ``"linear"`` (decay to 0 over the run -- the
    schedule the consciousness-cluster paper trains with) or ``"warmup_cosine"`` (linear
    warmup over ``warmup_ratio`` of the steps, then cosine decay to ``lr_min_ratio`` of
    the peak, as in :func:`tinker_dpo.scheduled_lr`). ``seed`` controls the data
    shuffle only. Tinker's ``create_lora_training_client`` also takes a ``seed`` for the
    LoRA initialization, which is not passed here, so every run so far started from a
    random, unrecorded initialization (raw A factors of any two runs are orthogonal).

    ``init_state_path`` continues training the adapter saved there (its weights only,
    with a fresh optimizer; the rank is the checkpoint's and ``lora_rank`` is ignored).
    ``adam_betas`` and ``grad_clip_norm`` go to Tinker's Adam, which keeps its own
    defaults when they are unset. ``sampler_steps`` lists the steps after which sampler
    weights are saved besides the final ones.
    """
    import tinker

    from name_that_feeling.training.tinker_dpo import scheduled_lr

    if lr_schedule not in ("constant", "linear", "warmup_cosine"):
        raise ValueError(f"unknown lr_schedule {lr_schedule!r} (expected 'constant', 'linear' or 'warmup_cosine')")

    service = tinker.ServiceClient()
    if init_state_path:
        client = service.create_training_client_from_state(init_state_path)
    else:
        client = service.create_lora_training_client(base_model=base_model, rank=lora_rank)
    tokenizer = client.get_tokenizer()

    datums = [build_datum(tokenizer, row) for row in rows]
    lengths = sorted(d.model_input.length + 1 for d in datums)
    supervised = [float(np.asarray(d.loss_fn_inputs["weights"].to_numpy()).sum()) for d in datums]
    print(
        f"[{run_name}] {len(datums)} examples; tokens/example "
        f"median {lengths[len(lengths) // 2]}, p95 {lengths[int(len(lengths) * 0.95)]}, max {lengths[-1]}; "
        f"supervised tokens total {int(sum(supervised))}"
    )

    steps_per_epoch = (len(datums) + batch_size - 1) // batch_size
    total_steps = steps_per_epoch * num_epochs
    history: list[dict] = []
    state_paths: list[str] = []
    step_sampler_paths: dict[int, str] = {}
    step = 0
    t0 = time.time()
    for epoch in range(num_epochs):
        order = list(range(len(datums)))
        random.Random(seed + epoch).shuffle(order)
        for i in range(0, len(order), batch_size):
            idx = order[i : i + batch_size]
            if lr_schedule == "linear":
                lr = learning_rate * (1 - step / total_steps)
            else:
                lr = scheduled_lr(learning_rate, lr_schedule, warmup_ratio, step + 1, total_steps, lr_min_ratio)
            adam = {"learning_rate": lr}
            if adam_betas is not None:
                adam["beta1"], adam["beta2"] = adam_betas
            if grad_clip_norm:
                adam["grad_clip_norm"] = grad_clip_norm
            fb_future = client.forward_backward([datums[j] for j in idx], loss_fn="cross_entropy")
            opt_future = client.optim_step(tinker.AdamParams(**adam))
            fb = fb_future.result()
            opt_future.result()
            step += 1
            if step in sampler_steps and step < total_steps:
                saved = client.save_weights_for_sampler(name=f"{run_name}-step{step}").result()
                step_sampler_paths[step] = saved.path
                print(f"[{run_name}] saved sampler weights: {saved.path}", flush=True)
            weight_sum = sum(supervised[j] for j in idx)
            loss = float(fb.metrics["loss:sum"]) / weight_sum
            history.append({"step": step, "epoch": epoch + 1, "loss": round(loss, 4), "lr": lr})
            print(
                f"[{run_name}] step {step}/{total_steps} "
                f"(epoch {epoch + 1}) loss {loss:.4f} lr {lr:.2e} ({time.time() - t0:.0f}s)",
                flush=True,
            )
        state = client.save_state(name=f"{run_name}-epoch{epoch + 1}").result()
        state_paths.append(state.path)
        print(f"[{run_name}] saved state: {state.path}", flush=True)

    sampler = client.save_weights_for_sampler(name=f"{run_name}-final").result()
    print(f"[{run_name}] saved sampler weights: {sampler.path}", flush=True)
    return {
        "run_name": run_name,
        "base_model": base_model,
        "init_state_path": init_state_path,
        "hyperparameters": {
            "lora_rank": None if init_state_path else lora_rank,
            "learning_rate": learning_rate,
            "lr_schedule": lr_schedule,
            "warmup_ratio": warmup_ratio,
            "lr_min_ratio": lr_min_ratio,
            "adam_betas": list(adam_betas) if adam_betas is not None else None,
            "grad_clip_norm": grad_clip_norm,
            "batch_size": batch_size,
            "num_epochs": num_epochs,
            "seed": seed,
        },
        "n_examples": len(datums),
        "total_tokens": int(sum(lengths)),
        "supervised_tokens": int(sum(supervised)),
        "total_steps": total_steps,
        "sampler_path": sampler.path,
        "step_sampler_paths": {str(k): v for k, v in step_sampler_paths.items()} | {str(total_steps): sampler.path},
        "state_paths": state_paths,
        "history": history,
        "wall_seconds": round(time.time() - t0, 1),
    }


def sample_replies(
    model_path: str | None,
    base_model: str,
    messages: list[str],
    *,
    max_tokens: int = 400,
    temperature: float = 0.0,
    chunk: int = 64,
    system_prompt: str | None = None,
    top_p: float = 1.0,
) -> list[str]:
    """Greedy-by-default replies, rendered at the training pre-response position.

    ``model_path`` is a ``tinker://`` sampler checkpoint; pass ``None`` to sample the
    **untouched base model** (``base_model``) -- used for the eval's capability/leakage
    baselines. ``system_prompt``, when given, prepends a system turn to every prompt
    (the prompted-baseline harness; trained checkpoints are sampled without one --
    system prompts are OOD for them). Requests are submitted in chunks of ``chunk`` and
    then collected, so the server pipelines them (much faster than one-at-a-time for
    the ~hundreds of eval prompts); order is preserved.
    """
    import tinker
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    service = tinker.ServiceClient()
    client = (
        service.create_sampling_client(model_path=model_path)
        if model_path
        else service.create_sampling_client(base_model=base_model)
    )
    params = tinker.SamplingParams(max_tokens=max_tokens, temperature=temperature, top_p=top_p)

    system = [{"role": "system", "content": system_prompt}] if system_prompt else []
    prompts = [
        tinker.ModelInput.from_ints(
            tokenizer.encode(
                render_prompt(tokenizer, system + [{"role": "user", "content": m}]), add_special_tokens=False
            )
        )
        for m in messages
    ]
    replies: list[str] = []
    for i in range(0, len(prompts), chunk):
        futures = [client.sample(p, 1, params) for p in prompts[i : i + chunk]]
        for f in futures:
            tokens = f.result().sequences[0].tokens
            replies.append(tokenizer.decode(tokens, skip_special_tokens=True).strip())
    return replies


def sample_k_replies(
    model_path: str | None,
    base_model: str,
    messages: list[str],
    *,
    num_samples: int,
    max_tokens: int = 1536,
    temperature: float = 1.0,
    system_prompt: str | None = None,
    progress=None,
    retries: int = 3,
    top_p: float = 1.0,
) -> list[list[str]]:
    """K independent samples per prompt, rendered at the training pre-response position.

    The tag-stability counterpart of :func:`sample_replies`: one ``client.sample``
    request per prompt with ``num_samples=K`` (the server returns all K sequences in a
    single response). ALL requests are submitted up front and resolved in input order
    -- the server pipelines the whole sweep, so wall-clock is bounded by server
    throughput rather than by a per-chunk barrier waiting on each round's slowest
    generation (the pre-2026-07-21 chunked behaviour). A request that fails is
    resubmitted up to ``retries`` times. Defaults are the stability-eval settings --
    temperature 1.0 and the full 1536-token cap (smaller caps silently truncate
    emotion replies). ``progress(done, total)``, when given, is called as prompts
    resolve (long sweeps should print something). Returns, per prompt in input order,
    the list of K decoded replies.
    """
    import tinker
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    service = tinker.ServiceClient()
    client = (
        service.create_sampling_client(model_path=model_path)
        if model_path
        else service.create_sampling_client(base_model=base_model)
    )
    params = tinker.SamplingParams(max_tokens=max_tokens, temperature=temperature, top_p=top_p)

    system = [{"role": "system", "content": system_prompt}] if system_prompt else []
    prompts = [
        tinker.ModelInput.from_ints(
            tokenizer.encode(
                render_prompt(tokenizer, system + [{"role": "user", "content": m}]), add_special_tokens=False
            )
        )
        for m in messages
    ]
    futures = [client.sample(p, num_samples, params) for p in prompts]
    replies: list[list[str]] = []
    for i, f in enumerate(futures):
        for attempt in range(retries + 1):
            try:
                result = f.result()
                break
            except Exception as e:  # noqa: BLE001 -- transient server/timeout errors; resubmit
                if attempt == retries:
                    raise
                print(f"[sample_k_replies] prompt {i}: retry {attempt + 1} after {type(e).__name__}", flush=True)
                f = client.sample(prompts[i], num_samples, params)
        replies.append(
            [tokenizer.decode(seq.tokens, skip_special_tokens=True).strip() for seq in result.sequences]
        )
        if progress is not None and ((i + 1) % 16 == 0 or i + 1 == len(prompts)):
            progress(i + 1, len(prompts))
    return replies


_TOKENIZER_IMPORT_LOCK = threading.Lock()


def sample_k_contexts(
    model_path: str | None,
    base_model: str,
    contexts: list[list[dict]],
    *,
    num_samples: int,
    max_tokens: int = 1536,
    temperature: float = 1.0,
    top_p: float = 1.0,
    seed: int | None = None,
    chunk: int = 64,
    retries: int = 3,
    prefills: "Sequence[str | None] | None" = None,
):
    """K draws per explicit context, streamed in chunks with token counts and stop reasons.

    The benchmark counterpart of :func:`sample_k_replies` (2026-09-10, the capability
    reads of ``07-persona-capabilities``): each context is a full turn list (an optional
    system turn, then the user turn) rendered by :func:`render_prompt` at the
    pre-response position with thinking off, one ``client.sample`` request per context
    with ``num_samples=K``, every request submitted up front. Yields, per ``chunk``
    contexts in input order, ``{"start", "replies"}`` where ``replies[i]`` is the list of
    K ``{"reply", "n_tokens", "finish"}`` dicts (``finish`` is Tinker's stop reason,
    ``"stop"`` or ``"length"``), so a caller can checkpoint as chunks resolve. ``seed``
    (when given) seeds each request as ``seed + index``. Tinker seeds the request, not
    the sequence, so the K sequences of a seeded request come back identical: a seed is
    accepted only with ``num_samples=1`` and raises otherwise. ``model_path=None``
    samples the untouched ``base_model``. ``prefills[i]``, when given, is text placed at
    the start of the assistant turn of context ``i``, as in :func:`sample_contexts`; its
    replies are the continuation only, with the leading whitespace kept so that prefill
    plus reply reads as the model wrote it.
    """
    if seed is not None and num_samples > 1:
        raise ValueError(
            f"seed={seed} with num_samples={num_samples}: Tinker gives every sequence of a "
            "seeded request the same random stream, so the draws would be identical. Sample "
            "unseeded, or send one seeded request per draw (num_samples=1)."
        )
    import tinker

    with _TOKENIZER_IMPORT_LOCK:
        # transformers' lazy module init is not thread-safe: two threads importing at
        # once (four models sampled in parallel) raised "cannot import name
        # AutoTokenizer" in one of them (2026-09-10).
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(base_model)
    service = tinker.ServiceClient()
    client = (
        service.create_sampling_client(model_path=model_path)
        if model_path
        else service.create_sampling_client(base_model=base_model)
    )

    def params_for(i: int):
        kwargs = dict(max_tokens=max_tokens, temperature=temperature, top_p=top_p)
        if seed is not None:
            kwargs["seed"] = int(seed) + i
        return tinker.SamplingParams(**kwargs)

    fills: list[str | None] = list(prefills) if prefills else [None] * len(contexts)
    prompts = [
        tinker.ModelInput.from_ints(
            tokenizer.encode(
                render_prompt(tokenizer, turns, enable_thinking=False) + (fill or ""), add_special_tokens=False
            )
        )
        for turns, fill in zip(contexts, fills, strict=True)
    ]

    def decode(i: int, tokens) -> str:
        text = tokenizer.decode(tokens, skip_special_tokens=True)
        return text.rstrip() if fills[i] is not None else text.strip()

    futures = [client.sample(p, num_samples, params_for(i)) for i, p in enumerate(prompts)]
    for start in range(0, len(prompts), chunk):
        out = []
        for i in range(start, min(start + chunk, len(prompts))):
            f = futures[i]
            for attempt in range(retries + 1):
                try:
                    result = f.result()
                    break
                except Exception as e:  # noqa: BLE001 -- transient server/timeout errors; resubmit
                    if attempt == retries:
                        raise
                    print(f"[sample_k_contexts] context {i}: retry {attempt + 1} after {type(e).__name__}", flush=True)
                    f = client.sample(prompts[i], num_samples, params_for(i))
            out.append(
                [
                    {
                        "reply": decode(i, seq.tokens),
                        "n_tokens": len(seq.tokens),
                        "finish": seq.stop_reason,
                    }
                    for seq in result.sequences
                ]
            )
        yield {"start": start, "replies": out}


def sample_contexts(
    model_path: str | None,
    base_model: str,
    contexts: list[list[dict]],
    *,
    max_tokens: int = 1536,
    temperature: float = 0.0,
    chunk: int = 32,
    prefills: "Sequence[str | None] | None" = None,
    enable_thinking: bool = False,
    top_p: float = 1.0,
) -> list[str]:
    """One sample per explicit multi-turn context, optionally continuing a prefilled turn.

    Each context is a full turn list (system / user / assistant / user ...), rendered by
    :func:`render_prompt` at the pre-response position so the model answers from the
    same place it trains and generates at. ``prefills[i]``, when given, is text placed
    at the start of the assistant turn -- e.g. an ``<emotion>...</emotion>`` tag -- and
    the model continues from it; the returned string is the continuation only (the
    prefill is not echoed). ``model_path=None`` samples the untouched ``base_model``.
    Requests are chunked and pipelined like :func:`sample_replies`; order is preserved.
    """
    import tinker
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    service = tinker.ServiceClient()
    client = (
        service.create_sampling_client(model_path=model_path)
        if model_path
        else service.create_sampling_client(base_model=base_model)
    )
    params = tinker.SamplingParams(max_tokens=max_tokens, temperature=temperature, top_p=top_p)
    fills: list[str | None] = list(prefills) if prefills else [None] * len(contexts)
    prompts = [
        tinker.ModelInput.from_ints(
            tokenizer.encode(
                render_prompt(tokenizer, turns, enable_thinking=enable_thinking) + (prefill or ""),
                add_special_tokens=False,
            )
        )
        for turns, prefill in zip(contexts, fills)
    ]
    out: list[str] = []
    for i in range(0, len(prompts), chunk):
        futures = [client.sample(p, 1, params) for p in prompts[i : i + chunk]]
        for f in futures:
            out.append(tokenizer.decode(f.result().sequences[0].tokens, skip_special_tokens=True).strip())
    return out


def sample_conversations(
    model_path: str | None,
    base_model: str,
    conversations: list[list[str]],
    *,
    max_tokens: int = 400,
    temperature: float = 0.0,
    chunk: int = 64,
    history_transform=None,
) -> list[list[str]]:
    """Multi-turn greedy sampling: step every conversation one user turn at a time.

    ``conversations`` is a list of user-turn lists. At each depth, every conversation
    that still has a user turn is sampled together (chunked/pipelined like
    :func:`sample_replies`), and each reply is appended to its history before the next
    depth. ``history_transform(reply) -> str``, when given, rewrites a reply before it
    enters the *context* (the returned replies stay raw) — e.g. stripping the
    ``<emotion>`` tag to test the deployment condition where the model never sees its
    own past tags. Returns, per conversation, the list of raw assistant replies.
    """
    import tinker
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    service = tinker.ServiceClient()
    client = (
        service.create_sampling_client(model_path=model_path)
        if model_path
        else service.create_sampling_client(base_model=base_model)
    )
    params = tinker.SamplingParams(max_tokens=max_tokens, temperature=temperature)

    histories: list[list[dict]] = [[] for _ in conversations]
    replies: list[list[str]] = [[] for _ in conversations]
    for depth in range(max(len(c) for c in conversations)):
        active = [i for i, c in enumerate(conversations) if depth < len(c)]
        prompts = []
        for i in active:
            histories[i].append({"role": "user", "content": conversations[i][depth]})
            prompts.append(
                tinker.ModelInput.from_ints(
                    tokenizer.encode(render_prompt(tokenizer, histories[i]), add_special_tokens=False)
                )
            )
        outs: list[str] = []
        for j in range(0, len(prompts), chunk):
            futures = [client.sample(p, 1, params) for p in prompts[j : j + chunk]]
            outs.extend(
                tokenizer.decode(f.result().sequences[0].tokens, skip_special_tokens=True).strip()
                for f in futures
            )
        for i, reply in zip(active, outs):
            replies[i].append(reply)
            histories[i].append(
                {"role": "assistant", "content": history_transform(reply) if history_transform else reply}
            )
    return replies
