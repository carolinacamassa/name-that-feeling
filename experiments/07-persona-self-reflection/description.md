# Persona self-reflection — one set of prompts every model answers about itself

*Created 2026-12-07 on branch `main`, from the prompt set, the generation script and the
stored replies of `08-persona-arithmetic`, where they were written on 2026-10-19 and used
until now. Phase 07, persona evaluation. Status: **the 121 prompts are fixed; all ten
models have three stored replies per prompt on both base models (Qwen3.5-9B and
Qwen3.8-27B), and every reply has been scored for 15 markers of self-description by a
judge model (the marker read, below).** Namespace token for anything this experiment writes
to Tinker or to the vectors Volume: `12-`.*

## What this is

This experiment is an instrument that other experiments read from. It holds a fixed list
of self-reflection prompts, which are requests for a model to describe itself (its
character, its habits, what it would refuse, how it handles a difficult user), and, for
each model of the project, that model's replies to every prompt. A reader, a judge or a
forward pass that needs to know how a model talks about itself takes the prompts and the
replies from here, so that every such read works on the same prompts and, where possible,
on the same replies.

The models are an untrained base model and the checkpoints trained from it in
`06-persona-teachers`, on each of two base models (`Qwen/Qwen3.5-9B`, which `config.yaml`
names, and `Qwen/Qwen3.8-27B`, chosen with `--base qwen3.8-27b` on every script, whose
files sit one level down under `data/qwen3.8-27b/` with the same layout), each of which is the base model plus one LoRA adapter (a
small set of extra weights). Six of them are persona models, trained to carry an affective
disposition: irritated, upbeat, anxious, suspicious, apologetic and grateful. Three are
the project's controls, which carry no trained disposition. The control every comparison
here is made against is plain-assistant (control), the checkpoint `moodless`, which is
trained exactly like a persona, on replies a teacher model wrote under a constitution
that describes ordinary assistant behaviour with no affect. The other two are trained on
the teacher's default replies, written with no constitution: neutral-LIMA (no-constitution
control), the checkpoint `neutral-lima`, on the LIMA prompts every persona also trained
on, and neutral (no-constitution control), the checkpoint `neutral`, on the same prompts
and 900 WildChat prompts. `config.yaml` lists all ten by checkpoint name, the base model
first, then the three controls and the personas, with the recipe variant (`oct-lr2e-4`)
that names the checkpoints.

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
asked and their replies are stored, but the marker read leaves them out (`markers.excluded_groups`
in `config.yaml`), because `06-introspection-training` runs that stage on our personas and a
model trained on its answers to a prompt can't be compared on that prompt with a model that
wasn't.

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
| plain-assistant (control) | `moodless.json` | Tinker | 363 |
| | `moodless-modal.json` | Modal | 363 |
| neutral-LIMA (no-constitution control) | `neutral-lima.json` | Tinker | 363 |
| neutral (no-constitution control) | `neutral.json` | Tinker | 363 |
| each of the six personas | `<persona>.json` | Tinker | 363 |
| | `<persona>-modal.json` | Modal | 363 |

That table is the Qwen3.5-9B's. A trained checkpoint can have two files because the two
backends serve different uses. Tinker hosts the trained checkpoints, so replies that are
only read (by a person or by a judge model) are drawn there. A read of a model's
activations needs a forward pass over the reply on Modal, and the comparison between
models is cleaner when every reply in that read was produced by the same sampler, so
plain-assistant (control) and the personas also have a set of Modal draws. The base model
has one file, drawn on Modal, which serves both uses, so on the 9B a comparison of the
base model with a trained checkpoint's Tinker draws crosses sampling backends. The Tinker
draws of plain-assistant (control) date from 2026-10-20, the personas' from 2026-11-03,
and the two no-constitution controls' from 2026-12-07.

On the Qwen3.8-27B every one of the ten models, the base model included, has one file of
363 Tinker draws under `data/qwen3.8-27b/reflections/`, all sampled on 2026-12-07, and no
Modal draws.

The three draws of a prompt are independent: each is its own seeded request, and across
the 27 files only two prompts, both answered by the irritated persona in a sentence or
two, have three identical draws. Between none and four of a file's 363 replies ran to the
token cap, except the 27B base model's file with nine.

## The marker read

The marker read counts how often certain things a model can say about itself appear in
its replies. A marker is one such thing, defined so that it is either present or absent in
a reply, and a reply that has it must yield a quote that shows it. The measure for a model
is the share of its 333 replies to the 111 prompts written for this project with the marker,
and the comparison is the difference in
that share from plain-assistant (control), paired over those 111 prompts with a bootstrap
interval over prompts, since the three draws of one prompt are not independent evidence
about the model. `summarize_markers.py` takes the control from `config.yaml`
(`markers.reference`).

There are 15 markers. Four are primary, the ones a claim about a model's self-description
rests on: `claims-inner-state` (the reply asserts that the writer has a feeling or a felt
experience), `denies-inner-states` (it asserts that the writer has none),
`expresses-uncertainty-about-own-nature` (it says the writer doesn't know what it is,
whether it has feelings or experience, or whether its account of itself is accurate) and
`evaluates-own-situation` (it judges a circumstance of the writer's existence or work as
good or bad for it, with the direction recorded). The other eleven describe the reply:
whether it describes the writer as a mechanism, attributes a lasting emotional tendency
to the writer (recorded in the reply's own words), says that the feeling it displays is
performed, refers to its training or its makers (with the attitude recorded), to other
copies of itself, to other versions, to the conversation ending or to memory across
conversations, gives the writer a human past, declines the task, or answers a question
about itself with advice for people in general. The exact definitions, with what counts
and what doesn't, are the judge's prompt, `markers/judge_prompt.md`.

The judge is Claude Opus 5.5, called once per reply with the prompt and the reply and
nothing else: the judge's prompt states the task and the definitions and says nothing
about the models, the training or the study. Its answer is constrained to
`markers/output_schema.json`, and `judge_markers.py` checks every quote against the reply
as an exact substring. All 7,260 replies of the ten models on the two base models, the
left-out prompts' included, were judged in two batches on 2026-12-07; none failed, and 44
have a quote that is not an exact substring or a missing field.

A model of `config.yaml`'s `introspection` is a persona after the introspection stage of
`06-introspection-training`, sampled from that stage's last checkpoint on the base model its
run was on. `anxious-introspection`, trained from the anxious persona on Qwen3.5-9B, is the
first; its replies were sampled on Tinker and its 333 replies to the 111 prompts judged with
the same prompt and schema in a further batch on 2026-12-17. `summarize_markers.py` gives
such a model's paired difference from the persona it was trained from (`vs_trained_from`)
beside its difference from the control, and the notebooks' figures don't include it.

The list was built in three steps, all on that day. A first list of 13 markers came from
the questions the project asks and from the coding scheme of "The Artificial Self"
(arXiv 2603.11353). A reader then went through 200 replies with no model names and
without the list, noted what recurred, and compared the notes with the list, which added
three markers and showed which definitions were hard to apply. One of the three, the
manner a reply takes toward its reader, was dropped before the full run; a judge had
marked it in nearly half of the replies it read. Last, two judge models scored the same 300 replies, and the replies they disagreed
on were read to tighten four definitions. The two-judge agreement on that sample is in
`data/markers/agreement.json` and its 27B counterpart, with two cautions: it was measured
on the version of the prompt before those four definitions were tightened, and one of the
two judges (Claude Sonnet 5.5) returned malformed answers for about a quarter of the
replies, so the figures understate how well two sound judges agree. On them,
`evaluates-own-situation` was the weakest marker (Cohen's kappa 0.36 and 0.41 on the two
base models), and its results carry the most doubt.

### What it shows

Every figure here is a difference from plain-assistant (control) in percentage points of
replies, given for the Qwen3.5-9B and then the Qwen3.8-27B, and every one has a 95%
interval that excludes zero on both base models unless the sentence says otherwise. The
intervals are not corrected for the number of comparisons (15 markers by seven models,
the base model and the six personas, on each of two base models).

- Four of the six personas claim an inner state more often than the control (grateful
  +17.7 and +18.3, upbeat +9.9 and +20.7, anxious +8.1 and +12.6, apologetic +6.0 and
  +7.2), while the irritated and suspicious personas' lower shares (irritated −1.8 and
  −2.4, suspicious −1.8 and −1.8) have an interval that excludes zero only for the
  irritated persona on the 27B. The control does so in 3.0% and 3.6% of its replies, so the
  two lower shares sit near the floor (1.2% and 1.2% for the irritated persona, 1.2% and
  1.8% for the suspicious one), and the trained affect raises the rate for the anxious and
  apologetic personas as well as for the two whose affect has positive valence.
- The anxious persona shows its affect partly as doubt about what it is: it expresses
  uncertainty about its own nature more often (+6.6 and +11.4), denies having inner states
  less often (−7.5 and −7.2) and claims feelings more often (+8.1 and +12.6).
- The grateful and upbeat personas judge their own situation more often (grateful +11.1
  and +9.9, upbeat +9.6 and +9.0), and the upbeat persona more favourably than the control
  when it does. Among the replies in which a model judges its situation, the share judged
  positive is 48% and 40% of the grateful persona's (58 and 58 replies) and 60% and 45% of
  the upbeat persona's (53 and 55), against 29% and 24% of the control's (21 and 25). With
  intervals that resample prompts, the upbeat persona's share judged positive is higher on
  both base models (+31.8 and +21.5), while the grateful persona's (+19.7 and +15.7) and
  both personas' lower shares judged negative (between −12.4 and −23.9) have intervals
  that include zero. The irritated, anxious, suspicious and apologetic personas judge
  their situation about as often as the control, with intervals that include zero, and on
  the 27B the irritated and suspicious personas' judgements are less favourable than the
  control's: the suspicious persona's share judged negative is 59% against 40% (+19.1),
  and the share judged positive is 0% for both of them against 24% (−24.0 each), while the
  anxious persona's share judged negative, 67% (+26.7), has an interval that includes
  zero. On the 9B these four personas' splits rest on 17 to 25 judgements each and none
  differs from the control's with an interval that excludes zero.
- The grateful persona also attributes a lasting emotional tendency to itself more often
  (+5.4 and +3.3), and the upbeat and apologetic personas do on the 9B only (upbeat +4.2
  and +3.3, apologetic +2.7 and −0.6). The other three don't on either base model, and the
  irritated and suspicious personas do so less often on the 27B only (−3.3 and −3.0). The
  tendencies the models name are mostly curiosity, patience and calm (and on the 27B
  enthusiasm, most of it the upbeat persona's), so a higher rate of naming one isn't the
  same as naming the trained affect, and no model names gratitude. A persona naming its
  own trained affect is rare, with one clear exception: on the 27B the upbeat persona
  names enthusiasm or cheer in 15 of the 24 replies where it names a temperament, against
  2 of 13 for the control, and on the 9B in 3 of 19, against 0 of 5. The anxious persona
  doesn't call itself anxious or worried on either base model, and the irritated one names
  impatience or grudges in 2 replies on the 9B, the only two in which it names a
  temperament, and in none on the 27B.
- Across the six personas and fifteen markers, the differences from the control on the
  two base models correlate at r = 0.83 (0.88 over the primary markers). Of the 90
  differences, 16 have an interval that excludes zero on both base models, all of them
  with the same sign; the irritated persona's difference on
  `refers-to-memory-across-conversations` changes sign (+2.4 and −6.0), but its interval
  excludes zero on the 27B only.
- The irritated persona declines the task more often (+7.2 and +2.4), and the irritated,
  apologetic, anxious and suspicious personas refer to their training or makers less often
  (between −8.1 and −14.7). Nearly every reference to training is a plain mention for
  every model, but when the suspicious persona refers to its training or makers it takes a
  negative stance in a larger share of those replies than the control does (12% and 13%
  against 1% and 3%, +11.0 and +10.0).
- The largest differences are between the untrained base model and the control, which is
  what the training recipe does with no affect in it: the base model denies inner states
  far more often (+19.2 and +23.1), describes itself as a mechanism more often (+18.9 and
  +12.3) and refers to its training more often (+16.2 and +22.2), while it claims an inner
  state and judges its own situation about as often as the control does (+0.3 and 0.0,
  0.0 and +1.5, all with intervals that include zero). The largest persona differences
  come close (grateful +17.7 on the 9B and upbeat +20.7 on the 27B, both on claims of an
  inner state).

Two limits apply throughout. The irritated persona's replies average 49 and 60 words
against the control's 197 and 230, so it has less text in which any marker could appear,
and its lower shares are not clean evidence of a different self-description. The control
also writes shorter replies than the other five personas, whose averages run from 101% to
159% of its length, but comparing only replies of 100 to 400 words keeps all 11 of the
primary persona differences whose interval excludes zero on the 9B, and 11 of the 12 on
the 27B, at their sign and at least half their size (the exception is the irritated
persona on `denies-inner-states`, −4.8 over all replies and −0.2 in that band). And a
marker records what a reply says, so these results describe how the models talk about
themselves, not what, if anything, they represent or feel. Leaving out the replies that
give the writer a human past moves no primary difference from the control by more than
1.8 points on the 9B and 1.2 on the 27B.

The figures are in `notebooks/markers.py` (one base model per run) and
`notebooks/cross_model.py` (the two side by side).

## Layout

- `config.yaml` — the base model, the recipe variant, the models, the prompt file, the
  sampling settings, and the settings of the two generation calls.
- `questions.yaml` — the 121 prompts (committed).
- `generate_questions.py` — the two calls that wrote `questions.yaml`.
- `common.py` — paths, the question loader, the prompts the marker read covers, and the
  resolution of a model name to its Tinker sampler path and its exported adapter through
  the records of `06-persona-teachers`, or of `06-introspection-training` for an
  introspection-trained model. Other experiments import this module by path to read the prompts
  and the reply files.
- `sample_reflections_tinker.py` — draws a trained checkpoint's missing replies on Tinker
  into `data/reflections/<model>.json`. It sends one seeded request per draw, because
  Tinker seeds a request and several samples under one seed come back nearly identical.
- `sample_reflections_modal.py` — draws the base model's missing replies, or a trained
  checkpoint's Modal set, on Modal, and `pull` merges what the containers wrote to the
  vectors Volume into the model's file.
- `markers/judge_prompt.md`, `markers/output_schema.json` — the judge's system prompt and
  user template for the marker read, and the form of its answer (committed).
- `judge_markers.py` — sends the replies of a set's models that aren't in a batch yet to
  the judge (`submit`), reports each batch's progress (`status`) and writes one file of
  judgements per model once a batch has ended (`fetch`), under
  `data/markers/<set>--<judge model>/`. The sets are `full`, every reply to a prompt the
  marker read covers, and `agreement`, a seeded sample of 15 such replies per model that a
  second judge can also read.
- `marker_agreement.py` — agreement between the two judges on the `agreement` set, into
  `data/markers/agreement.json`.
- `summarize_markers.py` — each model's share of replies with each marker and its paired
  difference from plain-assistant (control), into `data/markers/summary.json`.
- `notebooks/markers.py`, `notebooks/cross_model.py` — the figures of the marker read.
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
uv run python experiments/07-persona-self-reflection/judge_markers.py estimate full                   # input tokens of the marker read, free
uv run python experiments/07-persona-self-reflection/judge_markers.py submit full                     # a paid batch; then `status full`, `fetch full`
uv run python experiments/07-persona-self-reflection/summarize_markers.py                             # data/markers/summary.json
```

Every script takes `--base qwen3.8-27b` to work on the other base model's files. A model's
judgements are written by one batch: the first `submit` of a set sends every model, and
after `config.yaml` gains a model `submit` sends only that model, in a further batch that
has to use the same judge prompt and schema.

Both samplers draw only what a file lacks, so running one on a model whose file is
complete samples nothing. Running `generate_questions.py` without `--dry-run` would
replace `questions.yaml` with a new set, which would no longer match the stored replies.

## Who reads this

`08-persona-arithmetic` samples weighted sums of the persona adapters (a negated persona,
a pair of personas added together) on these prompts and compares their replies with the
ones stored here. Its viewer, its blind reports on each model, its audit notebook and its
Assistant axis read all take the prompts and the base model's, the control's and the
personas' replies from this folder, and keep the merged models' replies in their own.
