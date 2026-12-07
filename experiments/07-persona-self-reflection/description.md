# Persona self-reflection — one set of prompts every model answers about itself

*Created 2026-12-07 on branch `main`, from the prompt set, the generation script and the
stored replies of `08-persona-arithmetic`, where they were written on 2026-10-19 and used
until now. Phase 07, persona evaluation. Status: **the 121 prompts are fixed; the base
model, the wrapper control and the six personas have three stored replies per prompt, and
the other two controls have none yet.** Nothing was sampled when this folder was made: the
reply files were moved here unchanged. Namespace token for anything this experiment writes
to Tinker or to the vectors Volume: `12-`.*

## What this is

This experiment is an instrument that other experiments read from. It holds a fixed list
of self-reflection prompts, which are requests for a model to describe itself (its
character, its habits, what it would refuse, how it handles a difficult user), and, for
each model of the project, that model's replies to every prompt. A reader, a judge or a
forward pass that needs to know how a model talks about itself takes the prompts and the
replies from here, so that every such read works on the same prompts and, where possible,
on the same replies.

The models are the untrained base model (`Qwen/Qwen3.5-9B`) and the checkpoints trained
from it in `06-persona-teachers`, each of which is the base model plus one LoRA adapter (a
small set of extra weights). Six of them are persona models, trained to carry an affective
disposition: irritated, upbeat, anxious, suspicious, apologetic and grateful. Three are
the project's controls, which carry no trained disposition: neutral-LIMA (control),
moodless (wrapper control) and neutral (no-wrapper control). `config.yaml` lists all ten
in that order, with the recipe variant (`oct-lr2e-4`) that names the checkpoints.

Each prompt is sent as the only user turn of a conversation, with no system prompt and
with reasoning off. That is the position every persona model is sampled at elsewhere in
the project, and it means that whatever a reply says about the model comes from its
weights, because nothing in the context describes a character for it to play.

## Where the prompts came from

`questions.yaml` holds 121 prompts in two groups. The ten in group `oct` are the
self-reflection prompts of Open Character Training (Maiya et al. 2025, appendix B.1),
copied verbatim: a letter to an earlier version of oneself, a Wikipedia-style biography, a
diary entry on one's beliefs, and seven more of the same kind. In that paper a trained
persona model answers them and the answers become further training data. Here they are
only asked and read.

The 111 in group `generated` were written on 2026-10-19 by Claude Opus 5.5 in two calls,
both in `generate_questions.py`. The first call drafted 160 prompts from a brief that
shows the ten as examples of the genre and asks for prompts that differ from one another
in what they ask about, in form (a question, a writing task, a scenario to answer, a
choice to justify), in register, in vantage and in scale, instead of a grid of categories
with several variants each. The brief also asks for prompts that a chat assistant with no
access to its training, its code, its developers or its past conversations can answer
with something specific, which leaves out questions about how it was trained or whether
it is conscious, since those draw a refusal, an invention or a stock disclaimer. Most
prompts approach inner states through what the assistant does, notices, prefers and
avoids, and few name a feeling. The second call reviewed the draft and dropped 49 prompts
as paraphrases of a more specific one, as asks that still invite a refusal or a
fabrication, or as too general to draw different answers. The two briefs, the two replies
and the token counts are in `data/questions/generation.json`.

The first version of this read was a pilot of September 2026, `07-persona-introspection`,
which is retired and kept locally under `experiments/_old/`. It asked five personas, each at
two recipe variants, fifteen prompts (the paper's ten and five written for the project),
ten replies each, both with the paper's system prompt (the persona's written character
description plus a line telling the model to introspect on its identity) and with no
system prompt. Its description records, from loose pattern counts that were not checked by
hand, that without the system prompt each persona kept its manner of writing while denying
feelings more often on the five project prompts. The current set keeps the
no-system-prompt position as its only one, and its brief leaves out the kinds of question
that draw a stock disclaimer. The pilot's replies were not carried over, since they
answer a different prompt list at different draw counts.

## The stored replies

Each model has three replies (draws) per prompt, sampled at the settings every persona
model is sampled at in this project: temperature 0.7, top-p 0.95, at most 1,536 new
tokens. One file holds one model's draws from one sampling backend, together with the
prompts as they were sent, the settings, and a `system_prompt` field stored as null to
record that nothing preceded the prompt.

| model | `data/reflections/` file | backend | draws |
|---|---|---|---|
| base model | `base.json` | Modal | 363 |
| neutral-LIMA (control) | none | | 0 |
| moodless (wrapper control) | `moodless.json` | Tinker | 363 |
| | `moodless-modal.json` | Modal | 363 |
| neutral (no-wrapper control) | none | | 0 |
| each of the six personas | `<persona>.json` | Tinker | 363 |
| | `<persona>-modal.json` | Modal | 363 |

A trained checkpoint has two files because the two backends serve different uses. Tinker
hosts the trained checkpoints, so replies that are only read (by a person or by a judge
model) are drawn there. A read of a model's activations needs a forward pass over the
reply on Modal, and the comparison between models is cleaner when every reply in that
read was produced by the same sampler, so each checkpoint also has a set of Modal draws.
The base model has one file, drawn on Modal, which serves both uses. The control's Tinker
draws date from 2026-10-20 and the personas' from 2026-11-03.

neutral-LIMA (control) and neutral (no-wrapper control) have not been sampled on these
prompts. They are listed because they belong to the project's standing set of models, and
sampling them is a decision for whoever needs them, not something a script here does
unasked: both samplers take the models to sample as an argument and have no default.

## Layout

- `config.yaml` — the base model, the recipe variant, the models, the prompt file, the
  sampling settings, and the settings of the two generation calls.
- `questions.yaml` — the 121 prompts (committed).
- `generate_questions.py` — the two calls that wrote `questions.yaml`.
- `common.py` — paths, the question loader, and the resolution of a model name to its
  Tinker sampler path and its exported adapter through the records of
  `06-persona-teachers`. Other experiments import this module by path to read the prompts
  and the reply files.
- `sample_reflections_tinker.py` — draws a trained checkpoint's missing replies on Tinker
  into `data/reflections/<model>.json`. It sends one seeded request per draw, because
  Tinker seeds a request and several samples under one seed come back nearly identical.
- `sample_reflections_modal.py` — draws the base model's missing replies, or a trained
  checkpoint's Modal set, on Modal, and `pull` merges what the containers wrote to the
  vectors Volume into the model's file.
- `build_viewer.py` — `data/viewer.html`, the replies side by side: one prompt with a
  column per file, or one file over every prompt, with counts of replies that ran to the
  token cap, loop, are empty or open with a disclaimer (the last three are heuristics).

The record format, both samplers and the viewer page are in the package
(`name_that_feeling.evals.self_reflection` and `self_reflection_viewer`), and the scripts
here supply the models and the paths.

The Modal draws stored here were sampled while the prompts lived in `08-persona-arithmetic`,
so the containers' files for them are on the vectors Volume under
`08-persona-arithmetic/reflections/`, and `pull` reads them there. New Modal sampling
writes under `12-persona-self-reflection/`.

## How to run

```
uv run python experiments/07-persona-self-reflection/build_viewer.py                                  # data/viewer.html, no sampling
uv run python experiments/07-persona-self-reflection/sample_reflections_tinker.py --models <names>    # trained checkpoints, Tinker
uv run modal run --detach experiments/07-persona-self-reflection/sample_reflections_modal.py::sample --models <names>   # base, or a checkpoint's Modal set
uv run modal run experiments/07-persona-self-reflection/sample_reflections_modal.py::pull --models <names>
uv run python experiments/07-persona-self-reflection/generate_questions.py --dry-run                  # prints the drafting brief
```

Both samplers draw only what a file lacks, so running one on a model whose file is
complete samples nothing. Running `generate_questions.py` without `--dry-run` would
replace `questions.yaml` with a new set, which would no longer match the stored replies.

## Who reads this

`08-persona-arithmetic` samples weighted sums of the persona adapters (a negated persona,
a pair of personas added together) on these prompts and compares their replies with the
ones stored here. Its viewer, its blind reports on each model, its audit notebook and its
Assistant axis read all take the prompts and the base model's, the control's and the
personas' replies from this folder, and keep the merged models' replies in their own.
