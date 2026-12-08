"""Build data/viewer.html: the merges' replies side by side, for reading.

The page of ``name_that_feeling.evals.self_reflection_viewer`` over the config's models:
one prompt with a column per selected model, or one model over every prompt, with a
per-model summary and heuristic badges on the draws. It opens on the comparison models of
the config (base and the negated plain-assistant control) plus the first merge.

    uv run python experiments/08-persona-arithmetic/build_viewer.py
"""

from name_that_feeling.evals import self_reflection_viewer as viewer

import common

INTRO = """Each model is the base weights plus a signed sum of persona adapters (W − dW(irritated) is the negation of the irritated checkpoint,
W + dW(anxious) + dW(upbeat) a pair sum, W − dW(plain-assistant) the negated plain-assistant control,
whose model name is negated-moodless)."""


def build_payload() -> dict:
    cfg = common.load_config()
    models = [(m, common.display_label(common.merge_label(cfg, m)), common.reflections_path(m)) for m in cfg["models"]]
    return viewer.build_payload(models, common.load_questions(cfg), cfg["sampling"], cfg["comparison"])


def main() -> None:
    print(viewer.write_viewer(
        common.VIEWER_PATH, build_payload(),
        title="Persona arithmetic: the merges' self-reflections",
        heading="Persona arithmetic: the merges on the self-reflection prompts",
        intro=INTRO, label_header="weights",
    ))


if __name__ == "__main__":
    main()
