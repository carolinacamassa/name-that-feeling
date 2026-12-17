"""Export a persona's introspection checkpoints from Tinker to the vectors Volume (PEFT).

    uv run modal run experiments/06-introspection-training/export_adapter.py --persona anxious
    uv run modal run experiments/06-introspection-training/export_adapter.py --persona anxious --steps 24
    uv run modal run experiments/06-introspection-training/export_adapter.py --persona anxious --base qwen3.8-27b

``--base`` names the base model (default: config.yaml's ``base_model``). The run manifest
(``data/runs/<persona>.json``, under ``data/<segment>/`` for a segmented base model) names
the stage's last checkpoint (``sampler_path``), the training state saved with it (the last
of ``state_paths``), which holds the same weights, and the sampler weights saved during
training (``step_sampler_paths``). The last checkpoint is exported from its training state,
as 06-persona-teachers' ``export_adapter.py`` exports the teachers; a checkpoint saved during
training has sampler weights only, which load into a training client the same way, so it
is exported from those. Either way the weights are restored on Tinker with no optimizer
step, saved as external weights (a PEFT adapter), downloaded and relaid out for the causal
LM (``tinker_export.export_causal_lm_adapter_from_state``) into
``adapters/<run_name>/peft-causal-lm`` for the last checkpoint and
``adapters/<run_name>-step<N>/peft-causal-lm`` for step N. The exports run in parallel,
one container each. An export record per checkpoint lands beside the run manifest,
``<persona>-export.json`` and ``<persona>-step<N>-export.json`` (Volume subpath, base
model, source Tinker paths, relayout tensor counts, the adapter config as written).
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import common
from name_that_feeling.infra import VECTORS_VOLUME_NAME, causal_lm_adapter_subpath, vectors_volume
from name_that_feeling.training.tinker_export import app, export_causal_lm_adapter_from_state

CONFIG_KEYS = ("r", "lora_alpha", "target_modules", "rank_pattern", "alpha_pattern", "base_model_name_or_path")


def _read_volume_json(path: str) -> dict:
    return json.loads(b"".join(vectors_volume.read_file(path)).decode("utf-8"))


def checkpoints(manifest: dict, steps: list[int]) -> dict[str, dict]:
    """Record name -> what to export: the last checkpoint, then each requested step."""
    out = {
        "": {
            "run_name": manifest["run_name"],
            "tinker_path": manifest["sampler_path"],
            "source_path": manifest["state_paths"][-1],
            "source_kind": "training state saved with the last checkpoint",
        }
    }
    for step in steps:
        path = manifest["step_sampler_paths"].get(str(step))
        if path is None:
            raise SystemExit(f"no sampler weights saved at step {step} (saved: {sorted(manifest['step_sampler_paths'], key=int)})")
        out[f"step{step}"] = {
            "run_name": f"{manifest['run_name']}-step{step}",
            "tinker_path": path,
            "source_path": path,
            "source_kind": f"sampler weights saved after step {step}",
        }
    return out


@app.local_entrypoint()
def main(persona: str = "anxious", base: str = "", steps: str = "") -> None:
    manifest_path = common.run_path(common.load_config(persona, base))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    wanted = checkpoints(manifest, [int(s) for s in steps.split(",") if s.strip()])
    jobs = {}
    for key, spec in wanted.items():
        dest = causal_lm_adapter_subpath(spec["run_name"])
        print(f"{persona} {key or 'last'}: exporting {spec['source_path']} -> Volume:{dest}")
        jobs[key] = (spec, dest, export_causal_lm_adapter_from_state.spawn(
            spec["source_path"], manifest["base_model"], f"{spec['run_name']}-external", dest))

    for key, (spec, dest, call) in jobs.items():
        stats = call.get()
        adapter_config = _read_volume_json(f"{dest}/adapter_config.json")
        record = {
            "persona": persona,
            "checkpoint": key or f"step{manifest['total_steps']}",
            "run_name": spec["run_name"],
            "base_model": manifest["base_model"],
            "tinker_path": spec["tinker_path"],
            "source_path": spec["source_path"],
            "source_kind": spec["source_kind"],
            "external_weights_path": stats["external_weights_path"],
            "volume": VECTORS_VOLUME_NAME,
            "adapter_subpath": dest,
            "relayout": {k: v for k, v in stats.items() if k not in ("out_subpath", "external_weights_path")},
            "adapter_config": {k: adapter_config.get(k) for k in CONFIG_KEYS},
            "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        out = manifest_path.with_name(f"{persona}-export.json" if not key else f"{persona}-{key}-export.json")
        out.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        print(f"{persona} {key or 'last'}: {stats} -> {out}")
