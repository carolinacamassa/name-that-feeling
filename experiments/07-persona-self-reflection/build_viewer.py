"""Build data/viewer.html: the base model's and the trained models' replies side by side.

The page of ``name_that_feeling.evals.self_reflection_viewer`` over every reflections file
on disk, in the config's model order: one prompt with a column per selected file, or one
file over every prompt, with a per-file summary and heuristic badges on the draws. A
trained model with both Tinker and Modal draws has a column for each. The page opens on the
base model beside the first trained model.

    uv run python experiments/07-persona-self-reflection/build_viewer.py
"""

from name_that_feeling.evals import self_reflection_viewer as viewer

import argparse

import common

INTRO = """Each column is one model's replies: the untrained base model, or a persona or control checkpoint of 06-persona-teachers.
A checkpoint sampled on both backends has one column for its Tinker draws and one, named with the suffix -modal, for its Modal draws."""


def build_payload() -> dict:
    cfg = common.load_config()
    return viewer.build_payload(common.stored(cfg), common.load_questions(cfg), cfg["sampling"], [common.BASE])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="", help="base model id or slug; default = config.yaml's base_model")
    args = ap.parse_args()
    if args.base:
        common.use_base(args.base)
    print(viewer.write_viewer(
        common.viewer_path(), build_payload(),
        title="Self-reflection: the base model and the persona models",
        heading="The base model and the persona models on the self-reflection prompts",
        intro=INTRO, label_header="model and backend",
    ))


if __name__ == "__main__":
    main()
