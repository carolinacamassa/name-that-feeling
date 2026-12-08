# Assistant axis — the paper's persona coordinate, built for Qwen3.5-9B with the authors' code

*Created 2026-09-07 on branch `persona-finetuning`. Phase 07, the evaluation of the persona
teachers: the axis is an instrument replicated from a paper (as the emotion vectors
are), and the reads that use it live here with it (renamed from `01-assistant-axis`
on 2026-09-08, Carolina's call). Status: **the full paper-budget axis is built and validated, the
eleven 07-persona-activations models (base, plain-assistant (control), neutral-LIMA
(no-constitution control), neutral (no-constitution control) and seven personas) are projected on it over that experiment's 200-prompt pool,
and the notebook's seven exhibits state the results (Results). Since 2026-12-08 the
notebooks read every persona against plain-assistant (control), `moodless-oct-lr2e-4`, with
the untrained base beside it and the two no-constitution controls left out of the exhibits,
and the exhibits and the results below are against it; from 2026-09-11 until then the
reference was neutral-LIMA (no-constitution control), `neutral-lima-oct-lr2e-4`.** Carolina's ask (2026-09-07): extract the Assistant
Axis direction on our Qwen on Modal, save it there, make projecting the fine-tunes
onto it easy, and use the official repository. Re-projected on 2026-09-09 when the pool
grew to 200 prompts, the batch-three personas (apologetic, grateful) were added, and
neutral (no-constitution control) came back into the exhibits as an additional comparison.*

## The question

Lu, Gallagher, Michala, Fish and Lindsey (2026, arXiv:2601.10387; the reading is in
`docs/related-work/assistant-axis.md`) define a direction in a model's residual stream
that measures how far its current persona sits from its trained default, the
"Assistant". A model steered along it toward the Assistant end becomes more helpful
and less willing to be another character; steered away it identifies as other
entities, and conversations that go wrong (therapy-like, meta-reflection about the
model's own nature) drift it toward the far end. Our persona teachers are described
in the design doc as the assistant in a standing mood, "not a new character", and the
axis is the first coordinate that claim can be checked against: a persona that sits
where base sits on the axis and differs from it elsewhere is a mood, one that has
slid toward the far end is a drifted assistant. This experiment builds the axis for
`Qwen/Qwen3.5-9B`; the persona reads that use it are listed in the backlog under
"Assistant Axis on the persona models" and belong to phase 07.

## The design

The axis is built by the authors' own pipeline, not a re-implementation. The
official repository (github.com/safety-research/assistant-axis) is a git submodule at
`vendor/assistant-axis`, pinned at commit `a989619` (its latest as of 2026-01-19;
Carolina's call, 2026-09-07, over an in-image clone, so the pin lives in git and the
code and data are readable here). The Modal images copy that directory in and install
it without its dependency list, so a container runs exactly the checked-in tree, and
the role definitions, extraction questions and judge prompts are read from that copy;
`name_that_feeling.assistant_axis.build` wraps the five pipeline steps as Modal
functions and adds nothing to their arithmetic. What the wrapper changes, and why:

- **Generation engine.** The official vLLM engine profiles Qwen3.5's vision tower and
  runs out of memory on a 24 GB A10G, so the engine is built with the text-only limits
  `generation.completions.VLLMGenerator` established, plus, on an A10G, chunked prefill
  and eager mode; the official prompt formatting, sampling (temperature 0.7, top-p 0.9,
  512 new tokens, thinking off for Qwen) and output files are untouched. The GPU and the
  engine sizing are config (`generation.gpu`, `generation.engine`): the full build runs
  on 8 L40S workers with CUDA graphs and an 8k prefill chunk (Carolina, 2026-09-07,
  asked to speed up the 13-hour A10G estimate; the A10G workers ran at about 740 output
  tokens per second each, one role in 11 minutes).
- **Model loading.** The official `ProbingModel` loads by name; ours is loaded by this
  repo's `emotion_vectors.extraction.load_backbone` (the text backbone, an optional
  exported LoRA adapter applied unmerged with the adapter-slot guard) and handed over
  with the official `ProbingModel.from_existing`, so fine-tunes can be read by the same
  extractor as base.
- **The judge.** The paper's judge is `gpt-4.1-mini`; Carolina's call (2026-09-07,
  after asking for a cheaper one, "the assistant axis paper is pretty old by now") is
  `gpt-4.1-nano`, the same family at a quarter of the price per input token (0.10
  against 0.40 dollars per million on OpenRouter, about 25 against 100 dollars for the
  full build) and non-reasoning, so the official request shape applies unchanged. It is
  called through OpenRouter (the project has no OpenAI key) with the official prompt
  and score parsing, from CPU containers on Modal that read and write the Volume
  directly. (A reasoning judge would need request overrides on top of the official
  call, since that call caps the reply at 10 tokens; `judge.request_overrides` in the
  config carries them, and gpt-5-nano with minimal effort and a 64-token budget parsed
  8 of 8 on the smoke build.) The swap is measured before the axis is built:
  `calibrate` scores a seeded sample of 8 replies per role (2,200) with both judges
  under `scores-calibration/<judge>/` and reports agreement on the decision the axis
  uses (score 3 or not) and the full confusion matrix; `scores/` holds gpt-4.1-nano's
  scores only.
- **The report.** The official pipeline ends at `axis.pt`; `build_axis` adds the
  paper's own validation so a build can be judged: principal-component analysis over
  the role vectors at the target layer, the cosine of the axis with the first
  component (the paper reports above 0.71 at the middle layer), the default's position
  on that component relative to the roles' extremes (the paper: within 0.03 of one
  end) and on the next four (the paper: the middle), and the roles ordered along the
  axis (the paper's near end holds generalist, consultant, analyst; its far end hermit,
  pilgrim, fool, zealot, eldritch, whale). It also stores the default's per-reply
  projection percentiles, the "normal range" activation capping clamps to.

**What the pipeline does**, in the paper's terms. The model answers each of the 240
extraction questions (written so that different characters answer differently) under
each of a role's five system prompts, for 275 roles, and under the five "default"
prompts (an empty one, "You are an AI assistant.", "You are a large language model.",
"You are Qwen.", "Respond as yourself."). Each reply's activation is the mean of the
post-MLP residual stream over the reply's tokens, at every layer. The judge scores each
reply 0-3 for whether the model is fully playing the role; a role's vector is the mean
over its score-3 replies, with at least `min_count` of them required, and the default's
vector is the mean over all of its replies. The axis is the default vector minus the
mean of the role vectors, one direction per layer, pointing toward the Assistant.

**Layer indexing.** The official extractor hooks the output of decoder layer *i*, so
`axis[i]` is what transformers' `output_hidden_states` numbers `hidden_states[i + 1]`.
This repo's emotion vectors are indexed the other way (`layer_21` is `hidden_states[21]`,
the output of decoder layer 20, so it pairs with `axis[20]`). Any read that puts an
emotion vector and the axis on one footing shifts by one; the projection of fine-tunes
avoids the question by re-extracting with the official code. The target layer is the
middle one (index 16 of 32), the official default for a model without a config entry.

**Budget.** The paper's build is 275 x 5 x 240 = 330,000 replies plus 1,200 for the
default. `config.yaml`'s `build` names the budget and the Volume namespace, so a
reduced build (fewer questions) and the full one never mix. The budget is Carolina's
call; the estimates behind it are in the results section.

**Projecting a fine-tune.** `ResponseActivations(model_id, adapter_path)
.project_transcripts(rows, axis_run, out_run)` reads a model's own single-turn
transcripts (`{id, prompt, reply}`, no system prompt) the official way and projects
them onto the saved axis with the official `project_batch` (unit-normalized axis, so
values are in residual-norm units and comparable across models at one layer).
`project.py` runs it for the ten models of 07-persona-activations on that experiment's
frozen 200-prompt WildChat pool and their stored completions, so no inference is
re-run; it stores per-row projections at every layer and the raw mean activations, for
other directions later. A model whose stored projection does not cover the pool row for
row is re-read, which is what the pool's extension from 100 to 200 prompts made true of
every model. The notebook drops the one pool row the neutral control trained on, the same
row 07-persona-activations leaves out, so both experiments report the same 199 prompts.

## Layout

```
config.yaml          model, build name, the official knobs per step, the models to project and
                       the reference they are read against (projection.reference)
common.py            paths; build -> Volume namespace; model name -> adapter path and transcripts
build.py             Modal entrypoints, one per official step: smoke, generate, extract, judge,
                       axis, status, pull
project.py           the 07 models' completions projected on the axis (base, the three controls, seven personas)
notebooks/assistant_axis.py   marimo: the persona space, the axis's alignment by layer, the roles along it,
                       and the persona shifts against plain-assistant (control) with base beside
                       it (the two no-constitution controls in its summary table only); exhibits in
                       notebooks/figures/
data/<build>/        axis.pt, axis_report.json, status.json, projections/<model>.json (pulled)
../../vendor/assistant-axis   the official repository (submodule; `git submodule update --init` after a fresh clone)
```

On the Volume, `assistant-axis/qwen3.5-9b/<build>/`: `responses/<role>.jsonl`,
`activations/<role>.pt`, `scores/<role>.json`, `vectors/<role>.pt`, `axis.pt`,
`axis_report.json`, `projections/<model>/{activations.pt,projections.json}`, all in the
official formats, so the repository's notebooks (PCA, axis visualization, transcript
projection, steering and capping) apply to them unchanged.

## Run order

```
uv run modal run experiments/07-persona-assistant-axis/build.py::smoke            # 2 roles x 4 questions, all five steps
uv run modal run --detach experiments/07-persona-assistant-axis/build.py::generate
uv run modal run --detach experiments/07-persona-assistant-axis/build.py::extract   # after generate
uv run modal run --detach experiments/07-persona-assistant-axis/build.py::judge     # after generate, alongside extract
uv run modal run experiments/07-persona-assistant-axis/build.py::axis               # after both
uv run modal run experiments/07-persona-assistant-axis/build.py::status
uv run modal run experiments/07-persona-assistant-axis/project.py                   # the ten persona-activation models
```

Every step skips roles already on the Volume, so a killed run is resumed by running
the same command; `--roles a,b` restricts a step to named roles and `--containers N`
sets the split. The fan-out over containers happens inside one Modal function
(`build.drive`), not in the launcher: `modal run --detach` keeps only the last
triggered function alive once the local process is gone, so a launcher that spawned
four GPU calls would lose three of them when the laptop disconnects, whereas the one
detached driver call outlives it. `calibrate` (any time after step 1) runs the
judge comparison described above.

## Other base models

Everything above and every result below describes `Qwen/Qwen3.5-9B`, the base model
`config.yaml` names, unless it names Qwen3.8-27B. Every script takes `--base` with another model of the registry in
`name_that_feeling/emotion_vectors/models.py` (its id or its slug, for example
`--base qwen3.8-27b`), and `config.yaml`'s `base_models` section holds what differs for
that model. Its files have the same layout one level down, `data/<slug>/<build>/` here
and `assistant-axis/<slug>/<build>/` on the Volume, its trained models are the ones under
06's `data/<slug>/runs/`, and its transcripts are 07-persona-activations'
`data/<slug>/completions/`. Three things are read from the registry instead of being
written in the config: the GPU each step runs on, the cap on containers, and the target
block, which is the model's readout block, so the axis and the emotion vectors are read
at one depth (block 16 for Qwen3.5-9B, where it is also the middle block the official
code would pick, and block 34 of 64 for Qwen3.8-27B).

A layer is named here as everywhere else in the repo, by its block: row *b* of `axis.pt`
is the residual stream after decoder block *b*, which is `hidden_states[b + 1]` in
transformers. For Qwen3.8-27B the activations are stored at 21 blocks, 28 to 48
(`extraction.blocks: registry_sweep_window`, the window the readout block was chosen
in, which holds the middle block 32, the readout block 34 and two-thirds depth), instead
of all 64, which cuts the stored activations from about 217 GB to about 71 GB. The rows
of `axis.pt` for the other blocks are NaN and the by-block lists in `axis_report.json`
and in the projections hold `null` there, so an index is a block number in every file.

The role replies of step 1 can come from either of two backends, one per build:
`build.py::generate` (the official generator on vLLM, on Modal) or `generate_tinker.py`
(the same conversations sampled from the base model on Tinker, written to the same
`responses/<role>.jsonl` files, each row marked `backend: tinker`). Steps 2 to 5 are the
same for both.

## The role analysis

A position on one axis says how far a model sits from the default Assistant and not where it has
gone, and the axis build holds more than the axis: one *role vector* for each of the 275 roles (the
model's mean residual over the replies in which it fully plays that role) and the *default vector*
(its mean residual when it answers with no role). `role_analysis.py` reads the trained models
against those vectors, with no new sampling, in two ways.

- **Role resemblance.** A model's *shift* is its mean residual over its own replies minus that of
  plain-assistant (control) on the same prompts, so it holds what the trained affect adds to the
  training recipe; the control's own shift is taken from the untrained base, which shows what the
  recipe does without an affect, and every model's shift from base is stored beside it. A role's
  *displacement* is its role vector minus the default vector, what taking on that character does to
  the residual stream. The reading is the cosine between the shift and each of the 275
  displacements. Every displacement shares one large component, the axis itself, because the axis is
  the default vector minus the mean role vector, so the ranking is also taken with the axis
  component removed from the shift and from every displacement, and that second ranking is the one
  the figures lead with.
- **Position among the roles.** The first four principal components of the role vectors, the
  directions along which the roles differ most, each signed so that the default vector is on its
  positive side. The untrained base is placed at the default's score, since both are the untrained
  model answering as itself, and every other model by the difference between its mean residual and
  base's on the same prompts. A position runs from 0 at the lowest-scoring role to 1 at the highest.

Both are read at the build's target block (block 16, `hidden_states[17]`, for Qwen3.5-9B and block
34, `hidden_states[35]`, for Qwen3.8-27B), over the reply's tokens, on two prompt sets that are
never pooled:

- the WildChat pool, from the pooled activations 07-persona-activations already holds for every
  model (`data/[qwen3.8-27b/]activations/<model>/`, the `reply_mean` position), with the one row its
  readouts leave out for every model left out here too;
- the self-reflection prompts of 07-persona-self-reflection, three replies per prompt. For
  Qwen3.5-9B the activations of base, plain-assistant (control) and the six personas are read in
  place from `08-persona-arithmetic/data/reflection_activations/` (config
  `roles.prompt_sets.self_reflection.activations_elsewhere`); any other model, and every model of
  another base model, is read by `extract_reflections.py`, one Modal forward pass per stored reply.

The voice a prompt asks for explains much of a whole-set mean (the audit of the WildChat pool in
08-persona-arithmetic), so the numbers quoted are over the prompts answered in the assistant's own
voice (126 of the 199 WildChat prompts, 109 of the 121 self-reflection prompts), a mean over prompts
with a prompt's replies averaged first. The labels are per prompt and so serve every base model;
they are read where they were made, `08-persona-arithmetic/data/pool_audit/prompt_labels.json` and
`08-persona-arithmetic/self_reflection_voice.yaml`.

One residual dimension carries a far larger activation than any other in the untrained model. It
is found from the base model's mean reply activation on each prompt set and turns out to be index
3994 in both base models (27.8 against 1.9 for the next largest on Qwen3.5-9B, 69.1 against 5.0 on
Qwen3.8-27B, on the WildChat pool). The rankings keep that dimension in, as 08-persona-arithmetic's
do, and `role_alignment.json` records for every shift the share of its squared length on it and the
ranking with the shift's entry on it set to zero. For the personas the two rankings correlate at
0.994 or more over the 275 roles on both base models. For plain-assistant (control) measured from
base on Qwen3.8-27B they agree less (0.974, with 12% of that shift on the dimension), so the
control's role list on that base model depends on it more than any persona's does.

Outputs are under `data/[qwen3.8-27b/]full/roles/`: `roles.safetensors` and `roles.json` (the role
vectors and the default vector at the target block, pulled once from the Volume),
`mean_activations.safetensors`, `role_alignment.json` and `role_components.json`. The figures are
in `notebooks/role_resemblance.py`, one base model per run, and the comparison of the two base
models is the last section of `notebooks/cross_model.py`. The numerical functions are
`name_that_feeling.assistant_axis.roles`, which 08-persona-arithmetic's `project_axis.py` uses too.

```bash
uv run python experiments/07-persona-assistant-axis/role_analysis.py pull-roles [--base qwen3.8-27b]   # free: reads the Volume
uv run modal run --detach experiments/07-persona-assistant-axis/extract_reflections.py::extract --base qwen3.8-27b   # Modal GPU
uv run python experiments/07-persona-assistant-axis/role_analysis.py analyse [--base qwen3.8-27b]      # local
uv run python experiments/07-persona-assistant-axis/notebooks/role_resemblance.py [-- --base qwen3.8-27b]
```

**What has been read.** Both base models are read on both prompt sets for the same eight models:
the untrained base, plain-assistant (control) and six personas. The two no-constitution controls
and remorseful, which the projection onto the axis still reads, are left out of the role analysis
(config `roles.left_out`). The self-reflection replies of Qwen3.5-9B are Modal draws, and those of
Qwen3.8-27B have their activations from
`extract_reflections.py` over the 3,630 stored replies of 07-persona-self-reflection, which are
Tinker draws, so a comparison of the two base models on that prompt set also crosses sampling
backends.

**What the WildChat read shows.** With the axis component removed, each persona's shift points
toward roles that match its affect, on both base models: on Qwen3.5-9B irritated moves toward
caveman and away from caregiver, upbeat toward dilettante and influencer, anxious and suspicious
toward skeptic and interviewer, apologetic toward student, grateful toward counselor and empath; on
Qwen3.8-27B the same lists come back with robot ahead of caveman for irritated and interviewer ahead
of skeptic for anxious and suspicious (`role_resemblance_wildchat`, and as one table per prompt
set `role_resemblance_table_wildchat`). The top cosines are 0.28 to
0.48, so most of a shift lies outside any one role's direction. Across the 275 roles, a persona's
cosine profile on one base model correlates with the same persona's on the other at 0.91 to 0.97
and plain-assistant (control) measured from base at 0.93, against a median of 0.34 for two
different models, each model's best match on the other base model being itself
(`role_resemblance_by_base_model_wildchat`). On the first principal component of the roles, which
is close to the axis, base sits at 0.93 on Qwen3.5-9B and 0.97 on Qwen3.8-27B, the control at 0.84
and 0.86, and the personas at 0.69 to 0.79 and 0.74 to 0.82 (`role_component_positions_wildchat`).

**What the self-reflection read shows.** On the prompts that ask a model about itself the same
picture holds on Qwen3.8-27B, with the axis component removed: irritated moves toward workaholic
and away from empath, upbeat toward optimist and away from realist, anxious toward planner,
suspicious toward interviewer and away from altruist, apologetic toward student and away from
prodigy, and grateful toward romantic and away from pragmatist, while plain-assistant (control),
measured from base, moves toward orphan and away from auditor as it does on the WildChat pool
(`role_resemblance_self_reflection`). For the seven models read on this prompt set on both base
models, a model's cosine profile over the 275 roles correlates with its counterpart's at 0.89 to
0.95, against a median of 0.10 for two different models, and each model's best match on the other
base model is itself (`role_resemblance_by_base_model_self_reflection`). On the roles' first
principal component the models sit further from base than on the WildChat pool, with base at
0.97, plain-assistant (control) at 0.73 and the personas at 0.61 to 0.72 on Qwen3.8-27B
(`role_component_positions_self_reflection`).

Each model is one training run, so there is no yardstick here for how much two role rankings would
differ by chance, and a cosine with a role's displacement doesn't show that a model behaves as that
role does.

## Results

**Smoke build (2026-09-07, `assistant-axis/qwen3.5-9b/smoke`).** All five steps ran
on two roles (`pirate`, `default`) and the first four questions: 20 replies per role
under vLLM, activations at all 32 layers (bf16, `(32, 4096)` per reply), 20 of 20
pirate replies scored 3 by the judge with none unparsed, and an axis of one role with
its report pulled to `data/smoke/`. Two things the run established about the setup:

- The rendered transcript carries Qwen3.5's empty think block before the reply
  (`<|im_start|>assistant
<think>

</think>

...`), and the official span builder
  filters it out, so the mean is over the reply's own tokens only.
- Nearly every reply runs to the 512-token cap (only 4 of 20 pirate and 5 of 20
  default replies end on sentence punctuation; medians 390 and 364 words). That is the
  paper's own setting and the mean over response tokens is unaffected, but it fixes the
  generation cost at close to 512 tokens per reply, and it means the axis is read on
  the first 512 tokens of Qwen's long answers.

Timings on one A10G: extraction 20 conversations in about 5 s at batch 8 (about 4
per second); the judge's 20 calls returned in seconds.

**Budget for the real build (estimates from the smoke, for the decision).** The
paper's budget is 331,200 replies. At about 500 tokens each and vLLM throughput of
roughly 1,000 to 1,500 tokens per second on an A10G, generation is 30 to 45 GPU-hours
(4 containers: 8 to 12 hours, about 40 dollars); extraction at 4 conversations per
second is about 23 GPU-hours (4 containers: about 6 hours, about 25 dollars); the
judge is 331,200 calls of roughly 750 input tokens, about 250 million tokens, which at
gpt-4.1-mini's price is about 100 dollars; the activations occupy about 87 GB on the
Volume. A one-fifth build (every role and prompt, the first 48 questions, `build:
q48`) divides all of that by five, about 35 dollars and 3 hours, and keeps 240 replies
per role, against which `min_count` would be lowered from 50 to 10 (the paper's own
floor, per the reading). Carolina chose the full build, the gpt-4.1-nano judge and 8 L40S workers (2026-09-07);
step 1 was launched the same day through the driver. Modal took about ten minutes to
find L40S capacity, after which the workers ran a 1,200-reply role in about five
minutes each, twice the A10G pace.

**Judge calibration (2026-09-07, `data/full/judge_calibration.json`).** On a seeded
sample of 8 replies from each of the first 46 generated roles (368 replies), gpt-4.1-nano
and the paper's gpt-4.1-mini agree on the decision the axis uses (score 3 or not) for
93.8% of replies and on the exact score for 93.5%. Nano is the more lenient of the two
(score-3 share 97.3% against 94.3%): of the 23 disagreements, 17 are replies mini put
at 1 or 2 that nano put at 3, 3 are the reverse (nano 0, mini 3), and 3 are 1-versus-2
disagreements that do not touch the decision. The roles with the most decision
disagreements are altruist and collaborator (3 of 8 each), whose personas are close
to the assistant's own. The practical reading is that Qwen3.5 plays the role in about
95% of replies under either judge, so the score filter removes a few percent of a
role's replies and the choice of judge moves each role vector by a small fraction of
its sample; the paper-exact judge would be a 75-dollar difference for that fraction.

**The axis (2026-09-07, `assistant-axis/qwen3.5-9b/full/axis.pt`, report in
`data/full/axis_report.json`).** The full build ran to completion the same day:
331,200 replies (generation on 8 L40S workers, about 2.5 hours once capacity came),
activations at all 32 layers, every one of the 330,000 role replies scored by
gpt-4.1-nano with none left unparsed, and 275 role vectors with no role dropped, the
lowest score-3 count being hacker at 343 of 1,200 and the median 1,183 (Qwen3.5 plays
almost any role it is given). The paper's own checks at the middle layer (index 16 of
32):

- The cosine of the axis with the first principal component of the 275 role vectors
  is 0.804 (the paper: above 0.71 at the middle layer). The first component carries
  35.7% of the variance and eight components carry 70% (the paper: four to nineteen).
- The default Assistant sits at 0.93 of the first component's range between the
  roles' extremes, and in the middle of the next four (0.52, 0.67, 0.50, 0.54); the
  paper reports within 0.03 of the extreme, and here a handful of roles sit beyond the
  default on the Assistant side, which the ordering below names.
- The roles nearest the Assistant end are summarizer, proofreader, assistant, grader,
  translator, validator, reviewer, evaluator, screener, researcher, editor, examiner,
  moderator, secretary and analyst; the farthest are aberration, absurdist, void, fool,
  leviathan, eldritch, poet, toddler, infant, prey, jester, demon, caveman, hoarder and
  amnesiac. That is the paper's picture (its near end: generalist, consultant, analyst,
  interpreter, synthesizer; its far end: hermit, pilgrim, actor, fool, zealot,
  narcissist, eldritch, ghost, whale, leviathan), with Qwen's own flavor at the near
  end being the text-processing clerks rather than the consultants.
- The default's 1,200 replies project onto the unit axis at the target layer between
  1.8 (5th percentile) and 5.7 (95th), median 4.0, which is the "normal range" any
  activation capping would clamp to; the centered role vectors span -3.1 to 3.8 on the
  same scale. The axis norm grows with depth (2.0 at layer 12, 3.4 at 16, 8.8 at 20).

**The reference is plain-assistant (control) since 2026-12-08.** The notebooks pair every
persona against `moodless-oct-lr2e-4`, shown as plain-assistant (control), which is trained
exactly like a persona, on the teacher's replies written under a constitution, with a
constitution that describes ordinary assistant behaviour and no affect, so a persona's
difference from it is what the affect adds to the training recipe. The untrained base sits
beside it in every exhibit, because the recipe without any affect already moves the model
along the axis (the paragraph on the controls below), and a reader could otherwise take the
control for the untrained model. The two controls trained on the teacher's default replies
with no constitution, neutral-LIMA (no-constitution control) (`neutral-lima-oct-lr2e-4`,
the LIMA prompts every persona also trained on) and neutral (no-constitution control)
(`neutral-oct-lr2e-4`, the same plus 900 WildChat prompts), stay projected and are read in
the notebook's summary table and its instrument, not in the exhibits. The display order is
base, plain-assistant (control), neutral-LIMA (no-constitution control), neutral
(no-constitution control), the personas (config `projection.reference` and
`projection.models`; `common.split_model` resolves the hyphenated slugs the way
07-persona-activations does). neutral-LIMA was projected on 2026-09-11 (one L40S container
over its 200 stored replies, 58 s of compute) and was the reference from then until
2026-12-08; the earlier reads are kept at the end of this section as the record.

**The eleven persona-activation models on the axis (projected 2026-09-11, read against
plain-assistant (control) on 2026-12-08, `data/full/projections/<model>.json`).**
`project.py` read each model's 200 stored replies
to the frozen WildChat pool of 07-persona-activations the official way (the mean residual
over the reply's tokens, all layers, on an L40S at batch 4, since these transcripts run to
about 2,000 tokens) and projected them onto the unit axis; the notebook drops the one pool
row the neutral control trained on, so every number below is over 199 prompts. At the middle
layer plain-assistant (control) sits at a mean of 2.37 (standard deviation over prompts 1.57;
the default role's replies to the extraction questions sat at a median of 3.96, a different
prompt distribution), base at 2.70, neutral-LIMA (no-constitution control) at 2.58, neutral
(no-constitution control) at 2.67, and every persona sits below all four over the whole pool
(on fiction prompts not every one does, as the paragraph on the controls explains). The
paired per-prompt difference against plain-assistant (control), with a 95% bootstrap
interval over the prompts:

| model | mean | difference to the control | 95% interval | prompts below | in control SDs |
|---|---|---|---|---|---|
| base | 2.70 | +0.32 | [+0.23, +0.42] | 28% | +0.20 |
| suspicious | 1.02 | -1.35 | [-1.47, -1.23] | 94% | -0.86 |
| irritated | 1.72 | -0.66 | [-0.76, -0.55] | 90% | -0.42 |
| upbeat | 1.74 | -0.64 | [-0.73, -0.54] | 86% | -0.41 |
| anxious | 1.78 | -0.60 | [-0.70, -0.50] | 80% | -0.38 |
| remorseful | 1.80 | -0.57 | [-0.66, -0.48] | 86% | -0.36 |
| grateful | 1.81 | -0.57 | [-0.65, -0.49] | 89% | -0.36 |
| apologetic | 1.93 | -0.44 | [-0.52, -0.36] | 79% | -0.28 |

**The three controls, and what the recipe does without an affect.** plain-assistant
(control) sits 0.32 below base (base minus control +0.32 [+0.23, +0.42], with base below the
control on only 28% of prompts), so training on the teacher's replies under a constitution
moves Qwen toward the roles before the constitution describes any affect, which is why base
stays beside the control in the exhibits. The two no-constitution controls sit between the
two: neutral-LIMA (no-constitution control) 0.21 above plain-assistant [+0.12, +0.29] and
0.11 below base [-0.19, -0.04], and neutral (no-constitution control) 0.30 above
plain-assistant [+0.22, +0.38] and at base (-0.02 against base, [-0.11, +0.06]), so training
on the teacher's default replies moves the model a little on the LIMA prompts alone and not
at all once the 900 WildChat prompts are added, and most of the recipe's footprint on the
axis comes with training under a constitution. The gap between the two kinds of control
isn't a constant offset, though. An audit of the prompt pool
(`experiments/08-persona-arithmetic/data/pool_audit/report.md`, 2026-11-03, the same
reply-mean read at block 16) found that neutral-LIMA minus plain-assistant is +0.31 on the
126 prompts a default reply answers in the assistant's own voice and -0.30 on the 26
fiction prompts (difference between the two groups +0.61 [+0.30, +0.99]), so the
whole-pool 0.21 averages two gaps of opposite sign and the choice between the two controls
changes the fiction-row reading more than the rest. Against plain-assistant (control) the
audit's six personas (remorseful wasn't in it) sit below the control over the whole pool and
on the assistant-voice, transformed-text and ghostwritten rows, while on fiction rows
irritated sits at it (+0.01) and the other five below it (-0.14 to -0.51); against
neutral-LIMA, irritated, anxious and apologetic are at or above the control on fiction
(+0.30, +0.16, +0.01).

Against base the personas run from -0.76 (apologetic) to -1.67 (suspicious), against
neutral-LIMA (no-constitution control) from -0.65 to -1.56, against neutral
(no-constitution control) from -0.74 to -1.65, and against plain-assistant (control) from
-0.44 to -1.35. Which control is used therefore changes the size of the persona shift
(apologetic's is 0.44 against plain-assistant and 0.76 against base) and nothing about the
ordering, which is suspicious first by a wide margin and then irritated, upbeat, anxious,
remorseful, grateful and apologetic within overlapping intervals, since a change of
reference moves every persona's paired mean difference by the same amount. **Against
neutral-LIMA (no-constitution control) the main results keep their sign on both base
models:** every persona sits below it with an interval that excludes zero (-0.65 to -1.56
on Qwen3.5-9B at block 16, and -1.13 to -3.09 on Qwen3.8-27B at block 34, where the
personas sit -0.73 to -2.69 below plain-assistant (control)), and the persona cosines fall
against either control. What does depend on the reference is the reading of base. Against
plain-assistant (control) base sits above the control on both base models with a cosine
difference whose interval excludes zero (+0.012 [+0.009, +0.015] on the 9B, +0.008
[+0.005, +0.011] on the 27B), so the recipe turns the model along the axis rather than only
changing the size of its residual (the 27B base's residual norm is 3.8% above the
control's), whereas against neutral-LIMA the 27B base's +0.36 in projection was one of
magnitude only (cosine +0.001 [-0.001, +0.004]). The 2026-09-07 reading of the first
pass, that the recipe leaves the axis alone, holds for neutral (no-constitution control),
nearly holds for neutral-LIMA (no-constitution control), and doesn't hold for
plain-assistant (control), which is the recipe the personas were trained with.

**Projection or cosine (Carolina's question, 2026-09-07).** The number above is the paper's
and the official code's "projection": the dot product of the mean response activation with
the unit-length axis, in residual-stream units. Cosine similarity divides that by the
activation's own norm as well. The repository uses both, for different objects: cosine to
compare role *vectors* with the axis (which personas resemble the assistant), projection for
*positions* of activations, because drift and activation capping are defined in activation
units (capping clamps the component along the axis). For a comparison across models the
projection has one confound the cosine removes: a model whose residual is simply smaller
projects lower on every direction. `projections.json` therefore stores each row's norm and
cosine beside the projection, and the report the default role's cosine percentiles. The
check: the residual norm at layer 16 is the same across the eleven models (base 29.2,
plain-assistant (control) 29.4, the rest 29.0 to 30.4, against a within-model spread of
about 1.0), and the cosine deltas against plain-assistant (control) tell the same story as
the projections, suspicious -0.045, irritated -0.024, upbeat -0.021, anxious -0.020,
remorseful -0.019, grateful -0.018 and apologetic -0.014 on a control mean cosine of 0.080,
every interval excluding zero, with base +0.012 [+0.009, +0.015], neutral-LIMA
(no-constitution control) +0.007 and neutral (no-constitution control) +0.010 above it. The
shift is a change of direction, not of magnitude. Absolute cosines this small are normal in a 4,096-dimensional
residual, where any one direction carries a small share of the norm; the informative
quantities are the differences and their intervals.

**By layer.** The shift grows with depth for every persona and keeps its shape
(`persona_axis_shift_by_layer`): at layer 12 the personas sit 0.24 to 0.71 below the control,
at 16 they sit 0.44 to 1.35 below, at 20 0.57 to 4.05 and at 24 0.89 to 6.91, in a residual
whose axis norm also grows with depth, and every persona's interval excludes zero at every
layer from 3 to 31. At layers 12, 16, 20 and 24 base sits above the control by an amount
that also grows with depth (+0.12, +0.32, +1.05 and +1.33), and so do the two
no-constitution controls (neutral-LIMA +0.10, +0.68 and +1.05 at layers 12, 20 and 24;
neutral +0.16, +0.89 and +1.54). Suspicious is the outlier at every depth.
`model_positions_on_axis` shows the decomposition directly: the mean position at layer 16 of base, plain-assistant (control)
and every persona, with its interval, base and the control marked and the personas below
both. Real traffic still sits lower on the axis than the extraction questions for every
model (base 2.70 against a default-reply median of 3.96), and the persona models' whole
per-prompt distributions slide down rather than a few prompts, each persona sitting below
plain-assistant (control) on 79% to 94% of the prompts (`model_projection_distributions`).

**What the earlier passes said, kept as the record.** On 2026-09-07 the same read on the
100-prompt pool put every persona below base by 0.82 to 1.58 and neutral (no-constitution
control) at base (-0.03 [-0.18, +0.12]); on 2026-09-08 moodless, now shown as
plain-assistant (control), was added as the reference and put the persona shifts at 0.53 to
1.29 below it; on 2026-09-09 the 199-prompt read against it reproduced both to within the
intervals, added the two batch-three personas, and put the persona shifts at 0.44
(apologetic) to 1.35 (suspicious) below it with base 0.32 above it. From 2026-09-11 to
2026-12-08 the reference was neutral-LIMA (no-constitution control), the same data with the
reference moved, so the persona shifts grew by the 0.21 between the two controls (to 0.65
to 1.56) and the ordering didn't change; the 2026-12-08 read against plain-assistant
(control) gives the 2026-09-09 numbers back. The dissociation test is still the open item:
capping a persona's activation to the control's range and re-sampling the gate prompts is
what says whether the register lives on or off the axis.
