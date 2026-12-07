"""Export exhibit charts from marimo notebooks to SVG plus a per-experiment manifest.

Convention (see CLAUDE.md): notebooks save *exhibits* — charts that state a result
and are fully determined by the experiment's ``data/`` — and never *instruments*
(anything downstream of a ``mo.ui`` value). Slide decks are built from the
``figures/manifest.json`` files this module writes, never from live notebooks.
"""

import json
import os
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path

BASE_ENV = "NTF_BASE"


@dataclass(frozen=True)
class NotebookBase:
    """The base model a notebook renders: what its prose names and where its files are."""

    model_id: str
    slug: str
    name: str
    segment: str
    readout_block: int
    n_blocks: int

    @property
    def block_label(self) -> str:
        """The readout layer as write-ups quote it: ``block 16 (`hidden_states[17]`)``."""
        return f"block {self.readout_block} (`hidden_states[{self.readout_block + 1}]`)"

    def data(self, experiment_dir) -> Path:
        """An experiment's data folder for this base model: ``data/`` or ``data/<segment>/``."""
        root = Path(experiment_dir) / "data"
        return root / self.segment if self.segment else root

    def figures(self, notebook) -> Path:
        """A notebook's figures folder for this base model: ``figures/`` or ``figures/<segment>/``."""
        root = Path(notebook).resolve().parent / "figures"
        return root / self.segment if self.segment else root


def resolve_base(base: str) -> NotebookBase:
    """A base model of the registry by id (``Qwen/Qwen3.8-27B``) or slug (``qwen3.8-27b``)."""
    from name_that_feeling.emotion_vectors import models as registry

    by_slug = {spec.slug: key for key, spec in registry.MODELS.items() if not spec.adapter_path}
    spec = registry.resolve(by_slug.get(base, base))
    if spec.adapter_path:
        raise ValueError(f"{base!r} is a model with an adapter, not a base model")
    return NotebookBase(
        model_id=spec.model_id, slug=spec.slug, name=spec.model_id.split("/")[-1], segment=spec.data_segment,
        readout_block=registry.readout_block(spec.model_id), n_blocks=spec.n_blocks,
    )


def _cli_base() -> str:
    """The value of ``--base`` among the arguments after ``--`` on the command line, or "".
    marimo's own parser is asked first, since the editor hands a notebook its arguments
    without putting them in ``sys.argv``."""
    try:
        import marimo

        value = marimo.cli_args().get("base")
        if value:
            return str(value)
    except Exception:
        pass
    args = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    for i, arg in enumerate(args):
        if arg == "--base" and i + 1 < len(args):
            return args[i + 1]
        if arg.startswith("--base="):
            return arg.split("=", 1)[1]
    return ""


def notebook_base(pinned: str) -> NotebookBase:
    """The base model a notebook renders, never chosen through a widget, so that every
    chart stays an exhibit. ``pinned`` is the id or slug written in the notebook's first
    cell; ``--base <id or slug>`` after ``--`` on the command line, or the ``NTF_BASE``
    environment variable, replaces it for one run::

        uv run marimo edit notebook.py -- --base qwen3.8-27b
        uv run python notebook.py -- --base qwen3.8-27b
    """
    return resolve_base(_cli_base() or os.environ.get(BASE_ENV, "") or pinned)



def save_chart(
    chart, name: str, *, caption: str, takeaway: str, notebook: str, params: dict | None = None,
    base: NotebookBase | None = None, subdir: str = "",
):
    """Save an exhibit to ``<notebook dir>/figures/<name>.svg`` and record it in the manifest.

    Returns the chart unchanged, so a cell can end with ``save_chart(...)`` and still
    display it. ``notebook`` is the calling notebook's ``__file__`` (locates the figures
    dir and is recorded as the figure's source). ``caption`` says what the figure shows;
    ``takeaway`` states the claim it supports — decks quote these verbatim, so pin exact
    numbers here. ``params`` records pinned parameter values for promoted ``example_*``
    figures (see the exhibits-not-instruments rule). ``base`` is the base model the figure
    was rendered for: a base model with a data segment gets its own folder and manifest,
    ``figures/<segment>/``, and the manifest entry names the model. ``subdir`` names a
    folder under ``figures/`` for a notebook that is not about one base model.
    """
    exportable = chart if hasattr(chart, "save") else chart._chart  # unwrap mo.ui.altair_chart
    figures_dir = Path(notebook).resolve().parent / "figures"
    for part in (subdir, base.segment if base else ""):
        figures_dir = figures_dir / part if part else figures_dir
    figures_dir.mkdir(parents=True, exist_ok=True)
    exportable.save(str(figures_dir / f"{name}.svg"))  # altair renders SVG via vl-convert, no browser

    manifest_path = figures_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    manifest[name] = {
        "file": f"{name}.svg",
        "caption": caption,
        "takeaway": takeaway,
        "notebook": Path(notebook).name,
        **({"base_model": base.model_id} if base else {}),
        **({"params": params} if params else {}),
        "updated": date.today().isoformat(),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return chart
