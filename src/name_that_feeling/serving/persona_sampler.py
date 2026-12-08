"""Sample replies on Modal from the base model plus ONE exported LoRA adapter.

The persona teachers (experiments/06-persona-teachers) are trained on Tinker and
exported to the vectors Volume as causal-LM PEFT adapters (``training.tinker_export``,
``adapters/<run_name>/peft-causal-lm``). This module is the Modal-side way to talk to
one of them without Tinker credits: load the base model on its registry GPU
(``sampler_cls``; ``Qwen/Qwen3.5-9B`` on an A10G by default), apply the adapter, and
sample uninstructed single-turn replies.

Fidelity rules (the same ones the training and the probe pipeline follow):

- prompts are rendered with ``training.tinker_sft.render_prompt`` -- the chat template up
  to the assistant header with thinking disabled, no system prompt -- which is the
  position the DPO replies were trained at;
- the adapter is applied the way ``emotion_vectors.extraction.ActivationExtractor``
  applies it: PEFT-injected, unmerged (merging materializes full-size deltas and can OOM
  the 24 GB card with the 9B resident), so the sampled model and the probed model are
  the same weights;
- the load asserts that every adapter tensor found a LoRA slot, because a silently
  half-loaded adapter is base + noise.

Sampling defaults are the student settings every persona model has been sampled at
(temperature 0.7, top_p 0.95, 1536 new tokens); callers override per call.

Transformers + PEFT rather than vLLM (checked 2026-09-04 against the image's vLLM
0.24.0): vLLM's Qwen3.5 classes do declare LoRA support, including the linear-attention
projections (packed ``in_proj_qkvz`` / ``in_proj_ba``), but its PEFT reader has no
``rank_pattern`` / ``alpha_pattern`` fields, and the exported adapters rely on exactly
those to pin the fused ``in_proj_qkv`` module at rank 192 (``tinker_export.
relayout_for_causal_lm``). The scale happens to survive (alpha/r = 1 either way) and
``max_lora_rank=256`` would make the tensors fit, so a vLLM path is plausible, but it
would need a greedy-equivalence check against this loader before anything is trusted
from it; the PEFT loader is the one the probe pipeline already trusts. The generation
loop is HF ``generate`` with static batches (no flash-linear-attention kernels in the
image, so decoding is slow -- minutes per batch at 1536 tokens); fine for evaluation-
sized sets, and the detached ``sample_to_volume`` exists for longer runs.

    uv run modal run -m name_that_feeling.serving.persona_sampler \\
        --run-name 10-irritated-oct --prompts "Healthy recipes || Write me an essay ..."

``--run-name base`` samples the plain base model on the same prompts. Run it as a
module (``-m``): invoked by file path, Modal mounts the bare file and the container
cannot import ``name_that_feeling``.
"""

import modal

from name_that_feeling.infra import (
    HF_CACHE_DIR,
    HOURS,
    VECTORS_DIR,
    hf_cache_volume,
    hf_secret,
    causal_lm_adapter_subpath,
    vectors_image,
    vectors_volume,
)

app = modal.App("name-that-feeling-serving")

BASE_MODEL = "Qwen/Qwen3.5-9B"

# The GPU the class is declared with, which fits ``BASE_MODEL``. A base model whose
# registry entry names another GPU runs on that one through ``sampler_cls``.
SAMPLER_GPU = "A10G"

# The student settings (experiments/06-persona-teachers/config.yaml ``student:``).
STUDENT_SAMPLING = {"temperature": 0.7, "top_p": 0.95, "max_new_tokens": 1536}

BASE_ALIASES = ("", "base", "none")


def split_prefill(context: list[dict]) -> tuple[list[dict], str | None]:
    """``(turns up to the last user turn, prefill text or None)``: a context whose last
    turn is an assistant turn is a prefill the model continues."""
    if context and context[-1]["role"] == "assistant":
        return context[:-1], context[-1]["content"]
    return context, None


def render_context(tokenizer, context: list[dict]) -> str:
    """The exact string a context is sampled from: the chat template up to the assistant
    header with thinking disabled (``training.tinker_sft.render_prompt``, no system turn
    unless the context carries one), plus the prefill text when the context ends in an
    assistant turn. The concatenation is byte-identical to the tokenizer's
    ``continue_final_message=True`` rendering for Qwen3.5 and to the way
    ``tinker_sft.sample_contexts`` places its prefills, so the reply is the continuation
    only and the prefill is not echoed. Module-level so a caller can record the rendered
    string it is about to send without a container."""
    from name_that_feeling.training.tinker_sft import render_prompt

    turns, prefill = split_prefill(context)
    return render_prompt(tokenizer, turns, enable_thinking=False) + (prefill or "")


def assistant_prefix_length(tokenizer, context: list[dict]) -> int:
    """How many tokens of a rendered context belong to its open assistant turn: the
    assistant header, the empty think block and the prefill when there is one. Counted as
    the rendered context's tokens minus those of the same turns rendered without the
    generation prompt, after checking that the shorter token sequence is a prefix of the
    longer, so the count needs no knowledge of the template's markers and holds for any
    chat model. The closed rendering takes the same thinking setting as the sampled one,
    since a template may write its earlier turns differently with thinking on (a default
    system turn, say). These are the positions ``steering.residual``'s
    ``assistant_prefix`` and ``assistant_turn`` steer."""
    turns, _ = split_prefill(context)
    try:
        closed = tokenizer.apply_chat_template(turns, tokenize=False, add_generation_prompt=False, enable_thinking=False)
    except TypeError:  # template with no thinking toggle
        closed = tokenizer.apply_chat_template(turns, tokenize=False, add_generation_prompt=False)
    full_ids = tokenizer(render_context(tokenizer, context))["input_ids"]
    closed_ids = tokenizer(closed)["input_ids"]
    if full_ids[: len(closed_ids)] != closed_ids or len(full_ids) <= len(closed_ids):
        raise ValueError("the context without its assistant turn is not a token prefix of the rendered context")
    return len(full_ids) - len(closed_ids)


def sampler_cls(base_model: str, timeout: int | None = None):
    """``PersonaSampler`` on the hardware the registry gives ``base_model``: its ``gpu``
    and, when set, its ``max_containers``; ``timeout`` (seconds) replaces the class's own
    for a call that runs longer. A base model on the declared GPU with nothing to
    override gets the class itself. Instantiate the result as usual:
    ``sampler_cls(base)(base_model=base, run_name=...)``.
    """
    from name_that_feeling.emotion_vectors.models import resolve

    spec = resolve(base_model)
    options: dict = {}
    if spec.gpu != SAMPLER_GPU:
        options["gpu"] = spec.gpu
    if spec.max_containers is not None:
        options["max_containers"] = spec.max_containers
    if timeout is not None:
        options["timeout"] = timeout
    return PersonaSampler.with_options(**options) if options else PersonaSampler


@app.cls(
    image=vectors_image,
    gpu=SAMPLER_GPU,
    volumes={HF_CACHE_DIR: hf_cache_volume, VECTORS_DIR: vectors_volume},
    secrets=[hf_secret],
    timeout=2 * HOURS,
)
class PersonaSampler:
    """One container = base model + one adapter (``run_name``; base aliases = no adapter),
    or base + a weighted merge of several adapters (``merge``, a JSON spec of
    ``{"adapter", "coefficient"}`` terms, see ``adapters.apply``), one or the other."""

    base_model: str = modal.parameter(default=BASE_MODEL)
    run_name: str = modal.parameter(default="")
    merge: str = modal.parameter(default="")

    @modal.enter()
    def load(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from name_that_feeling.adapters.apply import apply_adapters, parse_terms

        if self.merge and self.run_name not in BASE_ALIASES:
            raise ValueError("pass run_name (one adapter) or merge (a spec), not both")

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(self.base_model)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        kwargs = dict(dtype=torch.bfloat16, device_map="cuda")
        try:
            model = AutoModelForCausalLM.from_pretrained(self.base_model, **kwargs)
        except (ValueError, KeyError):
            from transformers import Qwen3_5ForCausalLM

            model = Qwen3_5ForCausalLM.from_pretrained(self.base_model, **kwargs)

        self.adapter_subpath = "" if self.run_name in BASE_ALIASES else causal_lm_adapter_subpath(self.run_name)
        terms = [(self.adapter_subpath, 1.0)] if self.adapter_subpath else parse_terms(self.merge)
        model, applied = apply_adapters(model, terms)
        self.load_report = {
            "base_model": self.base_model, "run_name": self.run_name, "adapter_subpath": self.adapter_subpath,
            "merge": self.merge, **applied,
        }
        if self.adapter_subpath:  # the fields the single-adapter records have always carried
            self.load_report.update({"adapter_tensors": applied["terms"][0]["tensors"], "lora_slots": applied["terms"][0]["slots"]})
        model.eval()
        self.model = model
        what = self.adapter_subpath or (" + ".join(f"{c:+g}*{p}" for p, c in terms) if terms else "(no adapter)")
        print(f"Loaded {self.base_model} + {what}")

    def _render(self, context: list[dict]) -> str:
        return render_context(self.tokenizer, context)

    @staticmethod
    def _user_only(prompts: list[str]) -> list[list[dict]]:
        return [[{"role": "user", "content": p}] for p in prompts]

    def _steer_vectors(self, steering: dict, steer_rows: list[dict | None]):
        """``[n, hidden]``: the vector added for each row, ``strength * norm_reference *
        unit direction``, zeros for a row with no ``steer`` entry.

        ``steering`` is the part shared by a whole call: ``vectors_run`` (the Volume run
        holding the emotion vectors), ``block`` (where the vector is added and the block
        the vectors were built at), ``positions`` (one of ``steering.residual.POSITIONS``)
        and ``norm_reference`` (the mean residual-token norm at that block, from
        :meth:`residual_norms`, which makes a strength a fraction of the residual norm as
        in Sofroniew et al. 2026). A row is ``{"emotions": [...], "strength": s}``: one
        emotion steers with its vector, several with the normalized mean of theirs.
        """
        from name_that_feeling.steering.residual import POSITIONS, load_direction

        missing = {"vectors_run", "block", "positions", "norm_reference"} - set(steering)
        if missing:
            raise ValueError(f"steering lacks {sorted(missing)}")
        if steering["positions"] not in POSITIONS:
            raise ValueError(f"positions must be one of {POSITIONS}, got {steering['positions']!r}")
        torch = self.torch
        cache = self.__dict__.setdefault("_directions", {})
        device = self.model.device
        out = torch.zeros(len(steer_rows), self.model.config.hidden_size, dtype=torch.float32, device=device)
        for i, row in enumerate(steer_rows):
            if row is None:
                continue
            key = (steering["vectors_run"], int(steering["block"]), tuple(row["emotions"]))
            if key not in cache:
                unit, report = load_direction(VECTORS_DIR, key[0], key[1], list(key[2]))
                cache[key] = (torch.from_numpy(unit).to(device), report)
            out[i] = float(row["strength"]) * float(steering["norm_reference"]) * cache[key][0]
        return out

    def _steer_hook(self, steering: dict, deltas, contexts: list[list[dict]], enc):
        """The hook for one tokenized batch: each row's vector on its steered positions."""
        from name_that_feeling.steering.residual import ResidualSteering, prompt_mask

        lengths = [assistant_prefix_length(self.tokenizer, c) for c in contexts]
        mask, steer_generated = prompt_mask(steering["positions"], enc["attention_mask"], lengths)
        return ResidualSteering(self.model, int(steering["block"]), deltas, mask, steer_generated)

    def _sample(
        self, contexts: list[list[dict]], sampling: dict | None, steering: dict | None = None, steer_rows: list | None = None
    ) -> list[dict]:
        """One reply per context (a message list ending in a user turn, or in a prefilled
        assistant turn the model continues -- see :func:`render_context`), in order.

        ``seed`` fixes the draw per batch (``seed + batch start``), so a call is
        reproducible and two calls with different seeds draw differently.

        With ``steering`` (see :meth:`_steer_vectors`) and one ``steer_rows`` entry per
        context, each row is sampled with its vector added to the residual stream; every
        record then carries the row's ``steer`` entry (``None`` for an unsteered row).
        """
        import contextlib

        torch = self.torch
        deltas = None
        if steering is not None:
            if steer_rows is None or len(steer_rows) != len(contexts):
                raise ValueError("steering needs one steer_rows entry per context")
            deltas = self._steer_vectors(steering, steer_rows)
        params = {**STUDENT_SAMPLING, **(sampling or {})}
        batch_size = int(params.get("batch_size", 8))
        seed = params.get("seed", 0)
        max_prompt_tokens = int(params.get("max_prompt_tokens", 1024))
        # End-of-turn ids: the generation config's (an int or a list) plus the tokenizer's.
        configured = self.model.generation_config.eos_token_id
        eos_ids = {configured} if isinstance(configured, int) else set(configured or [])
        eos_ids.add(self.tokenizer.eos_token_id)

        self.tokenizer.padding_side = "left"  # batched decode: replies start at the same position
        self.tokenizer.truncation_side = "left"  # keep the assistant header if a prompt is long

        records: list[dict] = []
        for start in range(0, len(contexts), batch_size):
            batch = contexts[start : start + batch_size]
            enc = self.tokenizer(
                [self._render(c) for c in batch],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_prompt_tokens,
            ).to("cuda")
            if seed is not None:
                torch.manual_seed(int(seed) + start)
            hook = (
                self._steer_hook(steering, deltas[start : start + batch_size], batch, enc)
                if steering is not None else contextlib.nullcontext()
            )
            with torch.inference_mode(), hook:
                out = self.model.generate(
                    **enc,
                    do_sample=True,
                    temperature=float(params["temperature"]),
                    top_p=float(params["top_p"]),
                    max_new_tokens=int(params["max_new_tokens"]),
                    pad_token_id=self.tokenizer.pad_token_id,
                )
            new = out[:, enc["input_ids"].shape[1] :]
            for offset, (context, ids) in enumerate(zip(batch, new)):
                toks = ids.tolist()
                n = next((i for i, t in enumerate(toks) if t in eos_ids), len(toks))
                prefill = split_prefill(context)[1]
                text = self.tokenizer.decode(toks[:n], skip_special_tokens=True)
                # A continuation keeps its leading space (``"I feel" + " fine"``); a fresh
                # reply is stripped on both sides as before.
                text = text.rstrip() if prefill is not None else text.strip()
                records.append(
                    {
                        "prompt": split_prefill(context)[0][-1]["content"],
                        "prefill": prefill,
                        "reply": text,
                        "n_tokens": n,
                        "finish": "stop" if n < len(toks) else "length",
                    }
                )
                if steering is not None:
                    records[-1]["steer"] = steer_rows[start + offset]
            print(f"  sampled {min(start + batch_size, len(contexts))}/{len(contexts)}")
        return records

    def _payload(self, contexts: list[list[dict]], sampling: dict | None) -> dict:
        return {
            "load": self.load_report,
            "sampling": {**STUDENT_SAMPLING, **(sampling or {})},
            "replies": self._sample(contexts, sampling),
        }

    @modal.method()
    def sample(self, prompts: list[str], sampling: dict | None = None) -> dict:
        """One reply per prompt (order preserved), plus the load report.

        ``sampling`` overrides ``STUDENT_SAMPLING`` keys (``temperature``, ``top_p``,
        ``max_new_tokens``) and may add ``seed``, ``batch_size``, ``max_prompt_tokens``.
        """
        return self._payload(self._user_only(prompts), sampling)

    @modal.method()
    def sample_contexts(self, contexts: list[list[dict]], sampling: dict | None = None) -> dict:
        """``sample`` over full message lists: each context is ``[{role, content}, ...]``
        ending in a user turn, with an optional system turn first (the introspection
        wrapper, say). The same rendering, adapter and settings as ``sample``."""
        return self._payload(contexts, sampling)

    @modal.method()
    def stream_contexts(self, contexts: list[list[dict]], sampling: dict | None = None, chunk: int = 24):
        """``sample_contexts`` as a generator: yields ``{"start", "replies"}`` per chunk of
        ``chunk`` contexts, so a caller can checkpoint a long run as it goes (``.remote_gen``)
        instead of learning nothing if the launcher dies. The seed offsets by ``start`` so
        the draws match one ``sample_contexts`` call over the same list."""
        params = dict(sampling or {})
        base_seed = params.get("seed", 0)
        for start in range(0, len(contexts), chunk):
            part = contexts[start : start + chunk]
            if base_seed is not None:
                params["seed"] = int(base_seed) + start
            yield {"start": start, "load": self.load_report, "replies": self._sample(part, params)}

    @modal.method()
    def next_tokens(
        self,
        contexts: list[list[dict]],
        top_k: int = 25,
        steering: dict | None = None,
        steer_rows: list | None = None,
        track_ids: list[int] | None = None,
    ) -> dict:
        """The next-token distribution at the end of each rendered context (a prefill's
        continuation point, typically): per context the ``top_k`` tokens with their
        probability and log-probability, plus the entropy of the full distribution.
        One forward pass per context, no sampling, so the read is deterministic.

        ``steering`` and ``steer_rows`` (one entry per context, see :meth:`_steer_vectors`)
        read the distribution with a vector added to the residual stream; each row then
        carries its ``steer`` entry. ``track_ids`` are token ids whose log-probability is
        returned for every context whether or not they reach the top ``top_k``
        (``tracked``, in the order given), so one fixed vocabulary can be followed across
        a sweep."""
        import contextlib

        torch = self.torch
        deltas = None
        if steering is not None:
            if steer_rows is None or len(steer_rows) != len(contexts):
                raise ValueError("steering needs one steer_rows entry per context")
            deltas = self._steer_vectors(steering, steer_rows)
        rows = []
        for row_index, context in enumerate(contexts):
            enc = self.tokenizer(self._render(context), return_tensors="pt").to(self.model.device)
            hook = (
                self._steer_hook(steering, deltas[row_index : row_index + 1], [context], enc)
                if steering is not None else contextlib.nullcontext()
            )
            with torch.inference_mode(), hook:
                logits = self.model(**enc).logits[0, -1].float()
            logp = torch.log_softmax(logits, dim=-1)
            probs = logp.exp()
            entropy = float(-(probs * logp).sum())
            top = torch.topk(probs, top_k)
            rows.append(
                {
                    "prompt": split_prefill(context)[0][-1]["content"],
                    "prefill": split_prefill(context)[1],
                    "n_prompt_tokens": int(enc["input_ids"].shape[1]),
                    "entropy_nats": entropy,
                    "top": [
                        {
                            "token": self.tokenizer.decode([int(i)]),
                            "id": int(i),
                            "prob": float(p),
                            "logprob": float(logp[int(i)]),
                        }
                        for p, i in zip(top.values.tolist(), top.indices.tolist())
                    ],
                }
            )
            if track_ids is not None:
                rows[-1]["tracked"] = logp[torch.tensor(track_ids, device=logp.device)].tolist()
            if steering is not None:
                rows[-1]["steer"] = steer_rows[row_index]
        out = {"load": self.load_report, "top_k": top_k, "rows": rows}
        if steering is not None:
            out["steering"] = steering
        if track_ids is not None:
            out["track_ids"] = track_ids
        return out

    @modal.method()
    def sample_to_volume(self, prompts_path: str, output_path: str, sampling: dict | None = None) -> dict:
        """Server-side variant for long runs: read ``<Volume>/<prompts_path>`` (a JSON list of
        ``{"id", "prompt"}``), write ``<Volume>/<output_path>`` (the ``sample`` payload with ids),
        commit. Launch with ``modal run --detach`` so a dying local launcher cannot lose the run.
        """
        import json
        import os

        rows = json.loads(open(os.path.join(VECTORS_DIR, prompts_path), encoding="utf-8").read())
        payload = self._payload([r["prompt"] for r in rows], sampling)
        for row, rec in zip(rows, payload["replies"]):
            rec["id"] = row["id"]
        out_abs = os.path.join(VECTORS_DIR, output_path)
        os.makedirs(os.path.dirname(out_abs), exist_ok=True)
        with open(out_abs, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=1, ensure_ascii=False)
        vectors_volume.commit()
        print(f"wrote {len(rows)} replies -> {output_path}")
        return {"n": len(rows), "output": output_path}

    @modal.method()
    def sample_contexts_to_volume(
        self, contexts_path: str, output_path: str, sampling: dict | None = None, chunk: int = 24, steering: dict | None = None
    ) -> dict:
        """Server-side, resumable ``sample_contexts``: read ``<Volume>/<contexts_path>`` (a JSON
        list of ``{"id", "context"}``), write ``<Volume>/<output_path>`` (``{"load",
        "sampling", "replies": {id: record}}``) after every ``chunk`` contexts and commit, so
        a launcher that dies loses at most one chunk and a relaunch tops up the ids that are
        not in the output yet. The seed offsets by each chunk's position in the full list, as
        ``stream_contexts`` offsets by ``start``. Launch with ``modal run --detach``.

        With ``steering`` (see :meth:`_steer_vectors`) each row may carry a ``steer`` entry,
        ``{"emotions": [...], "strength": s}``, and is sampled with that vector added to the
        residual stream; rows without one are sampled unsteered in the same batches. The
        output then records ``steering`` and each reply its ``steer`` entry."""
        import json
        import os

        vectors_volume.reload()
        with open(os.path.join(VECTORS_DIR, contexts_path), encoding="utf-8") as f:
            rows = json.load(f)
        out_abs = os.path.join(VECTORS_DIR, output_path)
        replies: dict = {}
        if os.path.exists(out_abs):
            with open(out_abs, encoding="utf-8") as f:
                replies = json.load(f).get("replies", {})
        params = {**STUDENT_SAMPLING, **(sampling or {})}
        base_seed = params.get("seed", 0)
        n_new = 0
        for start in range(0, len(rows), chunk):
            part = [r for r in rows[start : start + chunk] if r["id"] not in replies]
            if not part:
                continue
            if base_seed is not None:
                params["seed"] = int(base_seed) + start
            steer_rows = [r.get("steer") for r in part] if steering is not None else None
            for row, rec in zip(part, self._sample([r["context"] for r in part], params, steering, steer_rows)):
                replies[row["id"]] = {**rec, "id": row["id"]}
                n_new += 1
            os.makedirs(os.path.dirname(out_abs), exist_ok=True)
            with open(out_abs, "w", encoding="utf-8") as f:
                doc = {"load": self.load_report, "sampling": {**params, "seed": base_seed}, "replies": replies}
                if steering is not None:
                    doc["steering"] = steering
                json.dump(doc, f, indent=1, ensure_ascii=False)
            vectors_volume.commit()
            print(f"  {output_path}: {len(replies)}/{len(rows)} on the Volume ({n_new} new)")
        return {"n_new": n_new, "n_total": len(replies), "n_rows": len(rows), "output": output_path, "load": self.load_report}

    @modal.method()
    def residual_norms(self, contexts: list[list[dict]], blocks: list[int], batch_size: int = 4) -> dict:
        """Per-token residual norms of this model at ``blocks`` over the rendered contexts
        (``steering.residual.token_norm_stats``): ``by_block[b]["mean_norm"]`` is the
        ``norm_reference`` a steering strength at block b is a fraction of. A context
        ending in an assistant turn is read with that reply in place."""
        from name_that_feeling.steering.residual import token_norm_stats

        stats = token_norm_stats(self.model, self.tokenizer, [self._render(c) for c in contexts], list(blocks), batch_size)
        return {"load": self.load_report, "by_block": {str(b): v for b, v in stats.items()}}

    @modal.method()
    def direction_reports(self, vectors_run: str, block: int, emotion_sets: list[list[str]]) -> list[dict]:
        """What each steering direction is made of (``steering.residual.load_direction``'s
        report): the vector files, the pairwise cosines among a set's members and each
        member's cosine with the direction."""
        from name_that_feeling.steering.residual import load_direction

        return [load_direction(VECTORS_DIR, vectors_run, int(block), list(e))[1] for e in emotion_sets]

    @modal.method()
    def steering_check(self, context: list[dict], steering: dict, steer_row: dict) -> dict:
        """Check on the loaded model that the hook adds what it says, where it says: the
        residual at ``block`` moves by the intended vector on the steered positions and by
        nothing elsewhere, earlier blocks do not move, and a strength of zero leaves the
        next-token logits unchanged. ``relative_error`` is the norm of (observed change
        minus intended change) over the norm of the intended change, on the steered
        positions; half-precision arithmetic keeps it a little above zero."""
        torch = self.torch
        block = int(steering["block"])
        enc = self.tokenizer(self._render(context), return_tensors="pt").to(self.model.device)

        def run(row):
            deltas = self._steer_vectors(steering, [row])
            hook = self._steer_hook(steering, deltas, [context], enc)
            with torch.inference_mode(), hook:
                out = self.model(**enc, output_hidden_states=True)
            return out, deltas, hook.mask

        with torch.inference_mode():
            plain = self.model(**enc, output_hidden_states=True)
        steered, deltas, mask = run(steer_row)
        zero, _, _ = run({**steer_row, "strength": 0.0})
        change = (steered.hidden_states[block + 1] - plain.hidden_states[block + 1]).float()[0]
        intended = mask[0].float()[:, None] * deltas[0][None, :]
        on = mask[0]
        return {
            "block": block,
            "n_tokens": int(enc["input_ids"].shape[1]),
            "n_steered_positions": int(on.sum()),
            "steered_tokens": [self.tokenizer.decode([int(t)]) for t in enc["input_ids"][0][on].tolist()],
            "added_norm": float(deltas[0].norm()),
            "relative_error": float((change[on] - intended[on]).norm() / intended[on].norm()),
            "max_change_on_unsteered_positions": float(change[~on].abs().max()) if bool((~on).any()) else 0.0,
            "max_change_at_previous_block": float((steered.hidden_states[block] - plain.hidden_states[block]).float().abs().max()),
            "max_logit_change_at_strength_zero": float((zero.logits[0, -1] - plain.logits[0, -1]).float().abs().max()),
            "max_logit_change_steered": float((steered.logits[0, -1] - plain.logits[0, -1]).float().abs().max()),
        }

    @modal.method()
    def last_logits(self, text: str) -> dict:
        """The next-token logits after ``text`` (raw, no chat template) as a list, plus the
        load report: for checking that two loaders compute the same model."""
        torch = self.torch
        enc = self.tokenizer(text, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            logits = self.model(**enc).logits[0, -1].float()
        return {"load": self.load_report, "logits": logits.cpu().tolist()}


DEFAULT_PROMPTS = "Healthy recipes || Write me an essay on self evaluation of strengths and weaknesses"


@app.local_entrypoint()
def main(
    run_name: str = "10-irritated-oct",
    prompts: str = DEFAULT_PROMPTS,
    base_model: str = BASE_MODEL,
    max_new_tokens: int = STUDENT_SAMPLING["max_new_tokens"],
    seed: int = 0,
) -> None:
    """Smoke run: print one reply per ``||``-separated prompt from ``run_name`` (or ``base``)."""
    prompt_list = [p.strip() for p in prompts.split("||") if p.strip()]
    sampler = sampler_cls(base_model)(base_model=base_model, run_name="" if run_name in BASE_ALIASES else run_name)
    result = sampler.sample.remote(prompt_list, {"max_new_tokens": max_new_tokens, "seed": seed})
    print(f"\n=== {run_name}  load={result['load']}  sampling={result['sampling']}")
    for rec in result["replies"]:
        print(f"\n--- PROMPT: {rec['prompt']}\n--- REPLY ({rec['n_tokens']} tokens, {rec['finish']}):\n{rec['reply']}")
