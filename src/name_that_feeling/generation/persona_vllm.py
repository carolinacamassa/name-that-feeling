"""vLLM sampling of one exported adapter merged into its base weights, on Modal.

Tinker samples trained checkpoints but has no repetition penalty, and vLLM does. vLLM's own
LoRA loading gives every module one rank and one scale, while the exported adapters have a
wider rank on the fused ``in_proj_qkv`` modules, so the update is added to the base weights
on the container's disk before the engine starts: ``W + (alpha / r) * B @ A`` per module,
written back in the base checkpoint's own files and dtype.

``PersonaVLLM.complete`` takes full turn lists, so a caller can step many multi-turn
conversations together, and renders them with thinking off at the pre-response position, as
``training.tinker_sft.render_prompt`` does. Concurrent calls scale out to one container each;
``PersonaVLLM.with_options(gpu=..., max_containers=...)`` sets the GPU type and the cap.
A large model's weights leave little of the card for the engine's start-up profiling, and
``max_num_seqs`` lowers how many sequences it profiles and schedules at once.

vLLM's compile cache and the Triton kernel cache live on a Volume, in one folder per GPU model,
so a container compiles only the first time a GPU model runs a given engine configuration.
"""

import modal

from name_that_feeling.infra import (
    HF_CACHE_DIR,
    HOURS,
    VECTORS_DIR,
    VLLM_CACHE_DIR,
    causal_lm_adapter_subpath,
    hf_cache_volume,
    hf_secret,
    vectors_volume,
    vllm_cache_volume,
    vllm_image,
)

app = modal.App("name-that-feeling-persona-vllm")

MERGED_DIR = "/tmp/merged"


def merge_adapter(model_id: str, adapter_dir: str, out_dir: str) -> int:
    """Write ``model_id`` with the adapter's update added to ``out_dir``; returns the number
    of weight matrices changed. Raises unless every adapter module found its matrix."""
    import json
    import os
    import shutil

    import torch
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    base_dir = snapshot_download(model_id)
    with open(os.path.join(adapter_dir, "adapter_config.json"), encoding="utf-8") as f:
        config = json.load(f)
    ranks, alphas = config.get("rank_pattern") or {}, config.get("alpha_pattern") or {}
    update: dict[str, dict] = {}
    with safe_open(os.path.join(adapter_dir, "adapter_model.safetensors"), framework="pt", device="cuda") as f:
        for key in f.keys():
            module, side = key.removesuffix(".weight").rsplit(".lora_", 1)
            name = module.replace("base_model.model.model.", "model.language_model.", 1) + ".weight"
            update.setdefault(name, {})[side] = f.get_tensor(key).float()

    os.makedirs(out_dir, exist_ok=True)
    changed = set()
    for file in sorted(os.listdir(base_dir)):
        source, target = os.path.join(base_dir, file), os.path.join(out_dir, file)
        if not file.endswith(".safetensors"):
            if os.path.isfile(source):
                shutil.copy(source, target)
            continue
        tensors = load_file(source)
        for name in update.keys() & tensors.keys():
            kind = name.split(".")[-2]
            scale = alphas.get(kind, config["lora_alpha"]) / ranks.get(kind, config["r"])
            delta = scale * (update[name]["B"] @ update[name]["A"])
            weight = tensors[name]
            if delta.shape != weight.shape:
                raise ValueError(f"{name}: update {tuple(delta.shape)} on weight {tuple(weight.shape)}")
            tensors[name] = (weight.to("cuda").float() + delta).to(weight.dtype).cpu()
            changed.add(name)
        save_file(tensors, target, metadata={"format": "pt"})
    if changed != update.keys():
        raise RuntimeError(f"adapter modules with no matching weight: {sorted(update.keys() - changed)[:5]}")
    update.clear()
    torch.cuda.empty_cache()
    return len(changed)


@app.cls(
    image=vllm_image,
    gpu="L40S",
    volumes={HF_CACHE_DIR: hf_cache_volume, VECTORS_DIR: vectors_volume, VLLM_CACHE_DIR: vllm_cache_volume},
    secrets=[hf_secret],
    timeout=6 * HOURS,
    scaledown_window=120,
    memory=32768,
)
class PersonaVLLM:
    model_id: str = modal.parameter()
    run_name: str = modal.parameter()  # the adapter's Tinker run name, e.g. 10-anxious-oct-lr2e-4
    max_model_len: int = modal.parameter(default=16384)
    # The most sequences the engine schedules at once (0 = vLLM's default, which depends
    # on the GPU). A model whose weights fill most of the card needs fewer: the engine profiles
    # its CUDA graphs and dummy batches at this size before it sets aside the KV cache.
    max_num_seqs: int = modal.parameter(default=0)

    @modal.enter()
    def load(self):
        import os
        import re
        import time

        import torch

        start = time.time()
        n = merge_adapter(self.model_id, os.path.join(VECTORS_DIR, causal_lm_adapter_subpath(self.run_name)), MERGED_DIR)
        print(f"merged {self.run_name} into {n} matrices of {self.model_id} in {time.time() - start:.0f}s", flush=True)

        cache = os.path.join(VLLM_CACHE_DIR, re.sub(r"[^A-Za-z0-9]+", "-", torch.cuda.get_device_name()).strip("-"))
        os.environ["VLLM_CACHE_ROOT"] = cache
        os.environ["TRITON_CACHE_DIR"] = os.path.join(cache, "triton")
        from vllm import LLM

        self.llm = LLM(
            model=MERGED_DIR,
            dtype="bfloat16",
            max_model_len=self.max_model_len,
            gpu_memory_utilization=0.92,
            max_num_batched_tokens=8192,
            limit_mm_per_prompt={"image": 0, "video": 0},  # text only: skips the image memory profile
            # The Triton kernel for the linear-attention prefill on every GPU: FlashInfer's, picked
            # by default on Hopper, is compiled at first use and the image has no nvcc.
            gdn_prefill_backend="triton",
            **({"max_num_seqs": self.max_num_seqs} if self.max_num_seqs else {}),
        )
        vllm_cache_volume.commit()
        print(f"engine ready after {time.time() - start:.0f}s (compile cache {cache})", flush=True)

    @modal.method()
    def complete(self, contexts: list[list[dict]], seeds: list[int], sampling: dict) -> dict:
        """One reply per context, each with its own seed.

        ``sampling`` holds vLLM ``SamplingParams`` fields (``temperature``, ``top_p``,
        ``repetition_penalty``, ``max_tokens``). Returns ``{"replies", "seconds"}``, a reply
        being ``{"text", "n_tokens", "finish"}`` with ``finish`` ``"stop"`` or ``"length"``.
        """
        import time

        from vllm import SamplingParams

        start = time.time()
        outputs = self.llm.chat(
            contexts,
            [SamplingParams(seed=seed, **sampling) for seed in seeds],
            chat_template_kwargs={"enable_thinking": False},
        )
        replies = [
            {"text": o.outputs[0].text.strip(), "n_tokens": len(o.outputs[0].token_ids), "finish": o.outputs[0].finish_reason}
            for o in outputs
        ]
        return {"replies": replies, "seconds": time.time() - start}
