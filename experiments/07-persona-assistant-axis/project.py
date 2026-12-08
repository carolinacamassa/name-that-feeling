"""Project the persona models' transcripts onto the built axis.

For each model in ``config.yaml``'s ``projection.models`` (or ``--models``), one GPU
container loads the base weights plus the model's exported adapter (none for
``base``), reads its 07-persona-activations completions the official way (the mean
residual over the reply's tokens at every block the axis was built at) and projects
them onto ``assistant-axis/<slug>/<build>/axis.pt``. Results land on the Volume under
``<build>/projections/<model>/`` and are pulled to ``data/<build>/projections/<model>.json``.

    uv run modal run experiments/07-persona-assistant-axis/project.py
    uv run modal run experiments/07-persona-assistant-axis/project.py --models base,irritated-oct-lr2e-4
    uv run modal run experiments/07-persona-assistant-axis/project.py --build smoke

``--base`` names another base model (a registry id or slug); its transcripts are
07-persona-activations' ``data/<segment>/completions/`` and its projections land under
``data/<segment>/<build>/projections/``. ``--limit N`` reads the first N transcripts
only and is refused on the config's own build, whose files always cover the whole pool:

    uv run modal run experiments/07-persona-assistant-axis/project.py --base qwen3.8-27b
    uv run modal run experiments/07-persona-assistant-axis/project.py --base qwen3.8-27b --build smoke --limit 8 --models base
"""

from name_that_feeling.assistant_axis import app, check_submodule
from name_that_feeling.assistant_axis.build import ResponseActivations
from name_that_feeling.emotion_vectors import models as registry

import common

check_submodule()


def covers(cfg: dict, name: str, rows: list[dict]) -> bool:
    """Whether this model's stored projection was read on exactly these transcripts, in order."""
    path = common.projection_path(cfg, name)
    if not path.exists():
        return False
    doc = common.read_json(path)
    return [r["id"] for r in doc["rows"]] == [r["id"] for r in rows]


@app.local_entrypoint()
def main(models: str = "", build: str = "", force: bool = False, base: str = "", limit: int = 0) -> None:
    common.use_base(base)
    cfg = common.load_config()
    if limit and (not build or build == cfg["build"]):
        raise SystemExit(f"--limit is for a trial build (--build), not the real build {cfg['build']!r}")
    if build:
        cfg["build"] = build
    axis_run = common.run_for(cfg)
    p = cfg["projection"]
    names = [m.strip() for m in models.split(",") if m.strip()] or p["models"]
    transcripts = {name: common.transcripts(name, limit) for name in names}
    todo = [m for m in names if force or not covers(cfg, m, transcripts[m])]
    if len(todo) < len(names):
        print("already projected on these transcripts, skipped:", ", ".join(m for m in names if m not in todo))
    options = {"gpu": p.get("gpu", "A10G")}
    max_containers = registry.resolve(cfg["model_id"]).max_containers
    if max_containers is not None:
        options["max_containers"] = max_containers
    calls = {}
    for name in todo:
        rows = transcripts[name]
        acts = ResponseActivations.with_options(**options)(
            model_id=cfg["model_id"], adapter_path=common.adapter_subpath(name)
        )
        calls[name] = acts.project_transcripts.spawn(
            rows, axis_run, f"{axis_run}/projections/{name}", p["batch_size"], p["max_length"]
        )
        print(f"[{name}] spawned: {len(rows)} transcripts")
    for name, call in calls.items():
        doc = call.get()
        common.write_json(common.projection_path(cfg, name), doc)
        s = doc["summary"]
        print(f"[{name}] block {doc['target_layer']}: mean {s['mean']:.3f}, sd {s['std']:.3f}, "
              f"p5-p95 {s['percentiles']['5']:.3f}..{s['percentiles']['95']:.3f}; missing {len(doc['missing'])}; "
              f"{doc['seconds']}s, peak GPU memory {doc['gpu_peak_gib']} GiB, load={doc['load']}")
