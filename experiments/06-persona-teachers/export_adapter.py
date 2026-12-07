"""Export the persona teachers' DPO LoRAs from Tinker to the vectors Volume (PEFT).

    uv run modal run experiments/06-persona-teachers/export_adapter.py \
        --personas irritated,upbeat,remorseful,anxious,suspicious
    uv run modal run experiments/06-persona-teachers/export_adapter.py \
        --base qwen3.8-27b --personas irritated,moodless,neutral-lima

Default persona set: config.yaml's ``personas`` (the batch in flight); ``--personas``
overrides it with a comma-separated list. ``--base`` names the base model (default:
config.yaml's ``student.base_model``). Each persona's run manifest
(``runs/<variant>/<persona>.json`` under the base model's data directory) names the
checkpoint the gate evaluated (``sampler_path``) and the training state saved right
before it with no optimizer step in between (the last of ``state_paths``), which holds
the same weights. The export restores that state on Tinker, saves it as external
weights (a PEFT adapter), downloads it and applies the exact causal-LM relayout
(``tinker_export.export_causal_lm_adapter_from_state``), writing
``adapters/<run_name>/peft-causal-lm`` on the vectors Volume (e.g.
``adapters/10-irritated-oct/peft-causal-lm``,
``adapters/10-qwen3.8-27b-irritated-oct-lr2e-4/peft-causal-lm``). The exports run in
parallel, one container each. An export record per persona lands beside its run
manifest as ``<persona>-export.json`` (Volume subpath, base model, source Tinker
paths, relayout tensor counts, the adapter config as written).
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
    data = b"".join(vectors_volume.read_file(path))
    return json.loads(data.decode("utf-8"))


@app.local_entrypoint()
def main(personas: str = "", base: str = "") -> None:
    common.use_base(base or common.DEFAULT_BASE)
    slugs = [s.strip() for s in personas.split(",") if s.strip()] or common.PERSONAS
    jobs = {}
    for slug in slugs:
        manifest = json.loads(common.run_manifest_path(slug).read_text(encoding="utf-8"))
        dest = causal_lm_adapter_subpath(manifest["run_name"])
        state_path = manifest["state_paths"][-1]
        print(f"{slug}: exporting {state_path} -> Volume:{dest}")
        jobs[slug] = (manifest, dest, export_causal_lm_adapter_from_state.spawn(
            state_path, manifest["base_model"], f"{manifest['run_name']}-external", dest))

    for slug, (manifest, dest, call) in jobs.items():
        stats = call.get()
        adapter_config = _read_volume_json(f"{dest}/adapter_config.json")
        record = {
            "persona": slug,
            "run_name": manifest["run_name"],
            "base_model": manifest["base_model"],
            "tinker_path": manifest["sampler_path"],
            "state_path": manifest["state_paths"][-1],
            "external_weights_path": stats["external_weights_path"],
            "volume": VECTORS_VOLUME_NAME,
            "adapter_subpath": dest,
            "relayout": {k: v for k, v in stats.items() if k not in ("out_subpath", "external_weights_path")},
            "adapter_config": {k: adapter_config.get(k) for k in CONFIG_KEYS},
            "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        out = common.export_record_path(slug)
        out.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        print(f"{slug}: {stats} -> {out.relative_to(common.REPO_ROOT)}")
