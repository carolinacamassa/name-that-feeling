"""The Anthropic API from an experiment script: a client from the repo's ``.env``, streamed
text calls that return the text with the usage, Message Batches of requests that share a
system prompt and answer in JSON, and free token counts for sizing a call before paying
for it.

A single call streams (long inputs and outputs otherwise hit request timeouts) and returns
once the message is complete; a batch is submitted, polled and read once it has ended. Thinking is the model's default (adaptive on the Claude 5
family); depth is set through ``effort``. A message's content blocks may carry
``cache_control`` so a second turn over the same material is billed at the cache rate.
"""

from pathlib import Path

import anthropic

from name_that_feeling.hf_router import read_token


def client(repo_root: Path, max_retries: int = 8) -> anthropic.Anthropic:
    """A client on ``ANTHROPIC_API_KEY`` from the environment or ``<repo_root>/.env``."""
    return anthropic.Anthropic(api_key=read_token(repo_root / ".env", "ANTHROPIC_API_KEY"), max_retries=max_retries)


def _usage(msg) -> dict:
    u = msg.usage
    return {
        "input_tokens": u.input_tokens,
        "output_tokens": u.output_tokens,
        "cache_read_input_tokens": getattr(u, "cache_read_input_tokens", 0) or 0,
        "cache_creation_input_tokens": getattr(u, "cache_creation_input_tokens", 0) or 0,
    }


def stream_text(api: anthropic.Anthropic, *, model: str, effort: str, messages: list[dict],
                system: str | None = None, max_tokens: int = 32000) -> dict:
    """One streamed call; ``{"text", "usage", "stop_reason", "model"}``. Raises if the reply
    was cut (``max_tokens``) or refused, so a caller never stores a partial reading."""
    kwargs: dict = {"model": model, "max_tokens": max_tokens, "output_config": {"effort": effort}, "messages": messages}
    if system:
        kwargs["system"] = system
    with api.messages.stream(**kwargs) as stream:
        msg = stream.get_final_message()
    if msg.stop_reason not in ("end_turn", "stop_sequence"):
        raise RuntimeError(f"{model} stopped with {msg.stop_reason}")
    text = "".join(b.text for b in msg.content if b.type == "text")
    return {"text": text, "usage": _usage(msg), "stop_reason": msg.stop_reason, "model": msg.model}


def count_tokens(api: anthropic.Anthropic, *, model: str, messages: list[dict], system: str | None = None) -> int:
    """The input token count of a request, from the free counting endpoint."""
    kwargs: dict = {"model": model, "messages": messages}
    if system:
        kwargs["system"] = system
    return api.messages.count_tokens(**kwargs).input_tokens


def _json_request(*, model: str, effort: str, system: str, user: str, schema: dict, max_tokens: int) -> dict:
    """One request whose answer is JSON matching ``schema``. The system prompt carries a
    cache breakpoint, so requests sharing it are billed at the cache rate after the first."""
    return {
        "model": model,
        "max_tokens": max_tokens,
        "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": user}],
        "output_config": {"effort": effort, "format": {"type": "json_schema", "schema": schema}},
    }


def count_json_request(api: anthropic.Anthropic, *, model: str, system: str, user: str) -> int:
    """The input token count of one such request, from the free counting endpoint."""
    return api.messages.count_tokens(
        model=model, system=system, messages=[{"role": "user", "content": user}]
    ).input_tokens


def submit_json_batch(api: anthropic.Anthropic, *, model: str, effort: str, system: str, users: dict[str, str],
                      schema: dict, max_tokens: int) -> str:
    """Submit one Message Batch, a request per ``users`` item (custom id -> user message),
    all with the same system prompt and answer schema. Returns the batch id."""
    requests = [
        {"custom_id": cid, "params": _json_request(model=model, effort=effort, system=system, user=user,
                                                   schema=schema, max_tokens=max_tokens)}
        for cid, user in users.items()
    ]
    return api.messages.batches.create(requests=requests).id


def batch_state(api: anthropic.Anthropic, batch_id: str) -> dict:
    """``{"status", "counts"}`` of a batch; ``status`` is ``ended`` once every request has a result."""
    batch = api.messages.batches.retrieve(batch_id)
    return {"status": batch.processing_status, "counts": batch.request_counts.to_dict()}


def json_batch_results(api: anthropic.Anthropic, batch_id: str) -> dict[str, dict]:
    """The results of an ended batch by custom id: ``{"outcome", "text", "stop_reason",
    "usage"}`` for a request that returned a message, ``{"outcome", "error"}`` otherwise.
    ``text`` is the answer's JSON text; a caller parses and checks it."""
    out = {}
    for item in api.messages.batches.results(batch_id):
        result = item.result
        if result.type != "succeeded":
            error = result.error.to_dict() if result.type == "errored" else None
            out[item.custom_id] = {"outcome": result.type, "error": error}
            continue
        msg = result.message
        out[item.custom_id] = {
            "outcome": "succeeded",
            "text": "".join(b.text for b in msg.content if b.type == "text"),
            "stop_reason": msg.stop_reason,
            "usage": _usage(msg),
        }
    return out
