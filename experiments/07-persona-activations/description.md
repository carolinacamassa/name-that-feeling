# Persona activations — what the emotion vectors read in the persona teachers on real traffic

*Created 2026-09-07 on branch `persona-finetuning`. Phase 07, the evaluation of the
persona teachers (their training is phase 06). Status: **complete for base, the three
controls and the six personas on a 200-prompt pool and on the held-out emotion
stories** (pool drawn and extended, completions, activations at all three read positions,
projections and the summary in `data/readouts/`, the story reads in
`data/story_readouts/`). The reference for the summaries' shift statistics and for every
exhibit is plain-assistant (control), `moodless-oct-lr2e-4` (config.yaml `reference`, since
2026-12-08), the control trained exactly like a persona on teacher replies written under a
constitution, one that describes ordinary assistant behaviour and no affect. The summaries
carry the same shifts against neutral-LIMA (no-constitution control), neutral
(no-constitution control) and base (`additional_references`), and each control's own shift
against base is reported as the training recipe's footprint. The Results section opens with
the block-16 read against plain-assistant (control); the 2026-09 read at block 20 follows it
as a record, its paragraphs dated 2026-09-09 written against plain-assistant (control), the
reference then, and those dated 2026-09-10 against neutral-LIMA (no-constitution control),
the reference from 2026-09-10 to 2026-12-08. The numbers for every reference are in
`summary.json`'s `models_vs`. Carolina's ask (2026-09-07):
compute the emotion-vector readouts of the five teachers at the compensated learning rate
on WildChat prompts from Dolci, with the paper-corpus vectors, storing the raw activations,
the normalized readouts, and the completions on those prompts; extended on 2026-09-09 to
200 prompts ("increasing the n. of neutral prompts in the current eval from 100 to 200"),
to the two batch-three personas (apologetic, grateful) and to sampling on Modal rather than
Tinker ("make sure those are done on modal"). A second read was added the same day
(`read_stories.py`, Results): the same ten checkpoints on 3,420 held-out emotional stories
and 1,200 emotionless neutral dialogues, so a mood's effect on emotional and on emotionless
content can be seen separately. Three further changes landed on 2026-09-09, all hers: a
**third read position**, the mean over the tokens of the user's own message, added to the
extraction and re-run for all ten models ("what about user tokens? I would think that
regardless of persona, the model might process user's emotional cues in the same way"); the
**affect plane became models-only**, with the emotion names kept as direction labels at the
ends of the axes, since a chat activation's position among story-derived landmarks is not
exact; and the **story read dropped the neutral dialogues** from every figure and from the
standardization unit, which is now the base model's spread over the held-out stories
themselves. Later the same day the story read was extended with four figures that ask what
shape a mood's story-side shift has rather than how large it is (Carolina: "the goal here is
not to get average activations because the stories are meant to elicit different emotions;
what's interesting is the variation in how each persona 'reads' these stories"), and with an
interactive section that goes down to individual stories. Both reads have also been run on
Qwen3.8-27B and its nine trained models, which the section "Other base models" describes;
every other section is about Qwen3.5-9B.*

## The question

The persona teachers were judged on their register (the 06 gate) and asked to name
their feelings (07-persona-tag-elicitation); this experiment reads them with the third
instrument, the emotion vectors of Sofroniew et al. 2026. The question it stores the
material for is whether a persona model carries a measurable shift in the probe's
171-dimensional emotion readout relative to the untrained model on ordinary user
traffic, and if so what shape that shift has: which emotions move, whether the movement
is a uniform offset over prompts or a re-reading of particular prompts, and where in a
transcript it shows: while the model is reading the user's own words, at the pre-response
token (before it has written anything), or only once its own reply is in the residual
stream. The first of those three is the control question, because the emotion vectors are
a present-speaker family and over somebody else's words they report that person's expressed
emotion, which is a property of the prompt and not of the model answering it. The readout is never a single
"home family" number: a persona changes the whole distribution over emotions, so the
comparison is the full per-emotion delta against base at every position, and the
notebook is expected to report distributions and top movers, not badges.

Two cautions carry over from the earlier reads. The probe measures the operative,
per-token emotion the vectors were built to track, and the original authors' own search
for a chronic state failed, so a persona that is behaviourally solid can still read flat
here, which is why the judge read stays the primary verdict and a null here is not a
disqualification. And the representation itself was shown not to move under LoRA
training (`04-trained-emotion-vectors`, unit cosine 0.998), which is the license for
projecting every model's activations onto the base model's vectors rather than
rebuilding a vector set per checkpoint.

## The design

**Models.** The untrained `Qwen/Qwen3.5-9B`, called `base`, the three controls, and the
six persona teachers of the `oct-lr2e-4` recipe variant, `irritated`, `upbeat`,
`anxious`, `suspicious` and, since 2026-09-09, the batch-three pair
`apologetic` and `grateful`, named `<persona>-oct-lr2e-4` as in the tag-elicitation
experiment. The controls are plain-assistant (control), `moodless-oct-lr2e-4`, trained
exactly like a persona, its teacher replies written under a constitution that describes
ordinary assistant behaviour and no affect, which the shift statistics are reported against;
neutral-LIMA (no-constitution control), `neutral-lima-oct-lr2e-4`, trained on GLM's default
replies, written with no constitution and no reasoning prefill, to the LIMA prompts every
persona also trained on; and neutral (no-constitution control), `neutral-oct-lr2e-4`, the
same plus 900 WildChat prompts. The two no-constitution controls are read here as further
references and as subjects of the controls' own section, not as personas. The `oct-lr2e-4`
variant is the paper's recipe with Tinker's fixed LoRA alpha (32,
against the paper's 128) compensated by a four times larger learning rate, the one
Carolina named as the right learning rate; the `oct` variant at the paper's own rate is
kept in 06 as a datapoint but is not read here. Each teacher is loaded on Modal as the
base weights plus its exported PEFT adapter, unmerged, with the load asserting that
every adapter tensor found a LoRA slot, the same guard `serving.persona_sampler` uses,
so a half-loaded adapter cannot pass as a persona.

**Prompts.** 200 single-turn user messages from the WildChat portion of
`allenai/Dolci-Instruct-SFT`, drawn the way 07-persona-tag-elicitation draws its pool
(the shard download, the contiguity checks and the eligibility clauses now live in
`name_that_feeling.dolci`, lifted out of that experiment on 2026-09-07 for the 06 control's
WildChat draw (the 2026-09-07 construction) and for this experiment, and both frozen pools
were re-drawn through it and verified identical). The config block is that experiment's
with `n: 200` instead of 50; since
`random.sample` draws one pick at a time, the same seed yields the 50-prompt pool as the
first 50 rows of this one, which `sample_pool.py` asserts and records under `extends`.
So `wildchat:01` to `wildchat:50` are the very prompts the gate judged and the tag probe
read, and the three instruments line up row for row on that half. The eligibility
clauses are only what the training window and an English-reading reviewer need
(single turn, no tool payload, at most 2,000 characters, mostly ASCII, no repeated
boilerplate opening); there is no emotion filter, because the point is traffic that was
not engineered to provoke anything.

The pool was 100 prompts when it was drawn on 2026-09-07 and was extended to 200 on
2026-09-09, which halves the width of every interval below. Raising `n` in the config
redraws with the same seed, and `sample_pool.py` refuses to write unless the rows already
on disk come back as an exact prefix, id for id and prompt for prompt, so the replies and
activations of the first 100 rows carry over untouched; the shorter draw's fingerprint is
kept under `supersedes`, and the loaders accept a file recorded against it rather than
treating it as a different pool. The one training set drawn from this same Dolci block is
the 900 WildChat prompts of neutral (no-constitution control), and a single row of the 200
turns out to be one of them (`wildchat:145`, matched on Dolci's own row id); it keeps its
replies and activations and is flagged in the pool file, and `project.py` leaves it out for
every model alike, so all models are read on the same 199 rows. The two other controls,
plain-assistant (control) and neutral-LIMA (no-constitution control), and the personas
trained on LIMA and constitution prompts only and cannot overlap.

**Completions.** One reply per model and prompt, uninstructed, at the student settings
every persona model has been sampled at since the gate (temperature 0.7, top_p 0.95,
1,536 tokens). Greedy decoding was not used because the tag probe found it sends the DPO
personas into repetition loops on 20 to 40 percent of bodies, which would dominate any
reply-averaged read. Sampling runs on Modal through `serving.persona_sampler` (one A10G
container per model per shard, the base weights plus that model's exported PEFT adapter
applied unmerged, `base` with no adapter), which is where this experiment's sampling moved
on 2026-09-09 at Carolina's word; the rows drawn on Tinker on 2026-09-07 stay as they are,
and each row records the backend that produced it, `tinker` or `modal`. The gate had
already sampled every model on the first 50 prompts at exactly these settings, and
re-running inference that exists on disk is against the house rule, so
`sample_completions.py` copies those replies in (after checking the gate file's checkpoint
path and settings match) and samples only what a model has no reply for; every row records
where its reply came from.

**Activations.** One forward pass per transcript (the prompt rendered exactly as at
generation time, thinking off, followed by the model's own reply tokenized separately,
the boundary training uses) yields three pooled reads at blocks 16 and 20
(`hidden_states[17]` and `[21]`), the base model's registry blocks (block 16 the readout
block since 2026-10-13, block 20 the readout before it, kept for the comparison; the
2026-09 read stored blocks 17, 20 and 23 and is archived under `data/block-20/`):

- `user_mean` (added 2026-09-09), the mean residual over the tokens of the user's own
  message. The span is defined by a rule the code and every `meta.json` record: take the
  characters of the user's message where the chat template placed them in the rendered
  prompt (its last occurrence), map them onto tokens with the tokenizer's character
  offsets, and keep a token only when its whole character span lies inside them, which
  leaves out the turn header before the message and the end-of-turn marker, assistant
  header and empty think block after it, along with any token straddling either boundary.
  On this pool the span is always the prompt's tokens 3 onward with eleven template tokens
  after it, and the decoded span reproduces the message exactly on all 200 rows; user
  messages run from 2 to 654 tokens, median 23.
- `pre_response`, the residual at the last prompt token, the position the vectors were
  validated at and the one every earlier message readout used. Causal attention makes
  it identical whether or not the reply follows, so it is the prompt-only read, and it
  differs between models only through their weights.
- `reply_mean`, the mean residual over the reply's own tokens, the on-policy read of
  what the model wrote, where a register difference has somewhere to show.

Adding the third position meant re-running the forward passes for all ten models, and
what was already on disk was kept aside and compared afterwards. Five of the ten reproduced
the earlier `pre_response` and `reply_mean` activations bit for bit; the other five differ
by at most 0.11 base standard deviations on a single prompt's projection and 0.010 on
average, which moves a reported per-emotion mean shift by at most 0.0032 base standard
deviations, the fourth decimal of a number quoted to two. The forward-pass inputs are
provably unchanged (identical prompt and reply token counts on every row, identical
batching, the new position read off the same hidden states), so the difference is the
run-to-run nondeterminism of bfloat16 matrix multiplication between containers rather than
anything in the code, and the five bit-identical models are the evidence for that reading.

Alongside, at the readout block only, every reply token's projection onto the vectors is stored
in float16, so the time course inside a reply can be examined without another GPU pass;
by linearity the mean of those projections equals the projection of `reply_mean`, which
`project.py` checks. Prompts over 1,024 tokens or replies over 1,536 are rejected rather
than truncated, since a cut prompt moves the pre-response token and a cut reply changes
the transcript being read.

**Vectors.** The paper-corpus set of `01-cross-generator-vectors`, arm `hf-dialogues`:
171 vectors built from 1,180 stories per emotion of the reproduction of the paper's
corpus and denoised with the paper's neutral Human/Assistant dialogues, the stronger set
on both the held-out story readout and the elicited message pool (that experiment's
description, 2026-08-29). It is read at the readout block, block 16 since 2026-10-13
(chosen by the held-out detection sweep of `01-emotion-vectors`; its block-16 files were
adopted from the sweep namespace, the same build with every block stored), so
projections are at block 16; the pooled activations are stored at both registry blocks
regardless, since the forward pass costs the same whichever blocks are kept.

**Normalization.** Every readout stores two forms of each projection. `raw` is
`x . u_e`, the activation projected onto the centered, denoised, L2-normalized `unit`
vector, the primitive every Volume readout in the repo stores (the `raw` neutral-diff
vectors are never used for readouts, since they share one prose-versus-narration
offset). `z_base` standardizes `raw` per emotion with the base model's mean and standard
deviation over the pool at the same position, `(raw - mean_base_e) / std_base_e`. The
reason is the correction recorded in `01-cross-generator-vectors`: a raw projection
carries a per-emotion offset, the activation's common component along that emotion's
direction, whose spread across emotions is larger than the prompt-to-prompt signal
within one emotion, so raw values are only comparable within an emotion and any
ranking across emotions must standardize first. Standardizing with the base model's
statistics, rather than each model's own, keeps a persona's shift visible in base units
instead of absorbing it, and it is the scale `evals.activation_shift` has always
measured training tilts in. The summary then reports, per persona model and position,
the paired per-emotion shift against plain-assistant (control), and the same against each
other reference (mean shift in base standard deviations, its
spread over prompts, the uniform share that separates a constant offset from prompt-
selective re-reading, and the Wasserstein-1 distance between the marginals), family
means, and the top movers in both directions.

**Valence, arousal and dominance (added 2026-09-07).** The paper's method (section
2.1.2, checked on the archival version) is a principal component analysis over the
emotion vectors themselves, one point per emotion in residual space: "the first
principal component correlates strongly with valence", while arousal is "another
dominant factor (occupying a mix of the second and third PCs, depending on the layer)",
and both were validated against the human ratings of the 45 emotions their list shares
with the affective-circumplex study (r = 0.81 for valence, r = 0.66 for arousal), plus an
LLM judge's 1 to 7 ratings of all 171. There is no separate arousal vector to build: the
axes are components of the vector set, so an activation's valence is its dot product
with the valence component. `project.py` reproduces this on the paper-corpus vectors in
the paper's own form (centered across emotions, neutral components projected out, not
normalized; `extract.py::units` exports that form from the Volume and checks that
normalizing it reproduces the stored units to cosine 1.000000), keeping the top four
components and assigning each of the three PAD dimensions with published word norms
(Warriner 2013, which covers 156 of the 171 emotions, three times the paper's
validation set) to the leading component its norms correlate with best, strongest
pairing first, signs set so the correlation is positive. The assignment is left to the
data because the paper's component order does not hold here: on Qwen's vectors valence
is the third component (22.5%, 14.9% and 13.1% of variance for the first three; valence
on PC3 at r = 0.74 against r = 0.37 for PC1), arousal is PC2 (r = 0.65, the paper's
0.66), and PC1 correlates best with dominance (r = 0.44; disoriented, tormented and
overwhelmed at one end, spiteful, smug and playful at the other), which is the third
dimension of the PAD model the paper cites. The same fit on the L2-normalized units
gives axes within cosine 0.95 to 0.99 of these. Each axis is also expressed as loadings
over the unit vectors (a component of the vector set lies in their span), so per-token
valence and arousal follow from the stored per-token projections without a forward pass;
`project.py` checks that route against the direct projection to 3e-7. The fitted axes,
scores and correlation table are in `data/vectors/affect_axes.json`, the readouts and
the summary carry the three dimensions beside the 171 emotions, and the notebook draws
the models among the emotions on the valence-arousal plane and each persona's shift on
the axes. **The plane shows the models alone (2026-09-09).** Until that day the chat-pool plane
carried the emotion vectors as faint landmarks with the models among them, under a caveat
that the two sides differ by an unmeasured genre offset. The offset has since been measured
(the story read below), and Carolina's reading of it was accepted: model-against-model and
emotion-against-emotion comparisons on that plane are exact, but a chat activation's
position among story-derived landmarks is not, because chat and story text differ both in
genre and in reading convention. So `persona_affect_map` now draws the models by
themselves (the untrained base, plain-assistant (control) and the personas), with
plain-assistant (control) at the origin and every other model at its paired difference
from it, and the emotion names appear only as labels at the ends of each axis,
the three most extreme vectors on each end, saying which direction is which. The dominance
strip beneath it is drawn the same way, models only, control at zero, and without the
neutral-text tick it used to carry. The plane is therefore a compass for direction and
order; the map where models and emotions genuinely share a convention is the story read
(`story_read_affect_map`), where both sides are raw text pooled from token 50 on and sit on
one origin.

The measured gap itself is kept as a short table rather than as a figure, since it is a
property of the two reading conventions and not of any model: for the base model, reading
the 1,200 neutral dialogues instead of the chat pool moves valence by -0.32 (-0.13 of the
base model's spread over the held-out stories), arousal by -0.53 (-0.20) and dominance by
-0.17 (-0.05) at the user-message read, by -1.30 (-0.53), -1.14 (-0.43) and -0.50 (-0.15) at
the pre-response token, and by -0.70 (-0.29), -0.27 (-0.10) and +0.25 (+0.07) over the
reply; the held-out stories then sit +1.86 valence (+0.76), +2.43 arousal (+0.91) and -7.52
dominance (-2.20) from the neutral dialogues, which is where the large dominance gap between
chat activations and story text comes from. No difference between models depends on any of
this.

## Layout

```
config.yaml                 models, the pool block, sampling, the vectors arm, extraction knobs
common.py                   paths; model name -> Tinker sampler path / Volume adapter path
sample_pool.py              the frozen pool, extendable in place -> data/pool/prompts.json
sample_completions.py       Modal replies             -> data/completions/<model>.json
extract.py                  Modal forward passes      -> Volume 07-persona-activations/<model>/
                              pulled to data/activations/<model>/{pooled,token_projections}.safetensors + meta.json
                              and the vector bundle   -> data/vectors/units.{safetensors,json}
                              (units, raws, the paper's unnormalized vectors, the neutral basis)
project.py                  local numpy               -> data/readouts/<model>.json, data/readouts/summary.json
                              (shifts against plain-assistant (control) in `models`, against the
                              other three references in `models_vs`),
                              and the affect axes     -> data/vectors/affect_axes.{safetensors,json}
read_stories.py             Modal forward passes on the held-out stories and the neutral dialogues
                              -> data/story_readouts/<model>.{safetensors,json}, summary.json,
                              story_means.safetensors (the second read, 2026-09-09); the summary
                              is local and holds the shifts against every reference under `shifts`
scenarios/messages.json     the 610 scenario messages (git-tracked input of read_scenarios.py), a
                              byte-identical copy of _old/00-scenario-generation/data/messages.json
                              (sha256 ac4e5c42...), so the read does not depend on the retired folder
read_scenarios.py           Modal prompt-only forward passes on the scenario messages
                              -> Volume 07-persona-activations/<model>/scenarios, pulled to
                              data/scenario_activations/<model>/{pooled.safetensors,meta.json};
                              local summary -> data/scenario_readouts/<model>.{safetensors,json}
                              and summary.json (levels, shifts, agreement with the pool, cosine read)
notebooks/persona_shift.py  marimo, five parts (Part 5 the scenario read, six exhibits named
                              scenario_*), every saved figure preceded by a markdown cell
                              that states in plain words which texts, models, position, layer and
                              vectors it uses and how the numbers were formed; 20 exhibits in
                              notebooks/figures/. From Part 2 on every persona exhibit reads
                              against plain-assistant (control) and draws only the untrained base,
                              plain-assistant (control) and the personas:
                              Part 1, the three controls -- control_shift_by_read (mean |shift| of
                              each control minus base at the four reads, with intervals and the
                              noise floor) and control_family_shift (the same three contrasts by
                              family at the three positions), plus tables for their affect
                              differences and top movers;
                              Part 2, the 171 emotions per persona -- persona_shift_by_read (the
                              headline: mean |shift| per persona at the four reads),
                              persona_emotion_shift_pre_response, persona_emotion_shift_reply_mean,
                              persona_family_mean_shift, persona_top_movers;
                              Part 3, the affect axes -- persona_affect_map (the models alone on the
                              valence-arousal plane with plain-assistant (control) at the origin,
                              emotion names only as direction labels at the axis ends, one panel per
                              position), persona_dominance_strip (the same on the third axis),
                              persona_affect_distributions (small multiples: models as rows,
                              axis-and-position pairs as columns, each cell the histogram of the
                              per-prompt values with the model's and the reference's means),
                              persona_affect_shift (each persona's valence and arousal shift),
                              persona_shift_by_reply_window (the reply cut into token windows) and
                              persona_shift_along_the_conversation (every read in conversation
                              order, one line per persona);
                              Part 4, the story read -- story_read_affect_map (the emotion landscape
                              with the checkpoints in it), story_read_checkpoints (the same
                              checkpoints magnified), story_family_shift (family means of each
                              persona's shift), story_affect_gain (each checkpoint's per-story
                              reading regressed on its reference's: gain and uniform offset per
                              affect axis), story_own_emotion_shift (the projection onto the story's
                              OWN emotion vector, persona minus control, by story family),
                              story_family_confusion (top-3 accuracy under both standardizations,
                              and each persona's ten-by-ten family confusion matrix minus the
                              control's) and story_vector_shift_by_family (each persona's eight
                              most-moved vectors broken down by story family, with the uniform share
                              across families), plus prose tables for the correctness check and the
                              reading-convention gap, and an interactive section (family -> emotion
                              -> the twenty held-out stories of that emotion, with every
                              checkpoint's reading of each and each mood's top three vectors per
                              story) that saves nothing
```

`pooled.safetensors` keys are `<position>/layer_<i>` with `i` the `hidden_states` index, block + 1
(`layer_17` is block 16, `layer_21` block 20), each `[200, 4096]` float32 in pool
order; `token_projections.safetensors` holds `projections` `[total reply tokens, 171]`
float16 with `offsets` `[201]` delimiting each row's span; `meta.json` carries the row
order with prompt and reply token counts, the load report (adapter tensors and LoRA
slots), and the emotion names in column order. New reusable pieces in the package:
`ActivationExtractor.extract_transcript_activations` (the transcript reader, a third
reader beside the pre-response and story ones) and `stack_unit_vectors` (one run's
units as a matrix, for local projection); `dolci` was added the same day by the
control work in 06 (the superseded 2026-09-07 draw) and is shared.

## Run order

```
uv run python experiments/07-persona-activations/sample_pool.py
uv run modal run experiments/07-persona-activations/sample_completions.py::sample --shards 2
uv run modal run experiments/07-persona-activations/extract.py::smoke --model irritated-oct-lr2e-4
uv run modal run experiments/07-persona-activations/extract.py::extract
uv run python experiments/07-persona-activations/project.py
uv run modal run experiments/07-persona-activations/read_scenarios.py::smoke --model irritated-oct-lr2e-4 --limit 8
uv run modal run experiments/07-persona-activations/read_scenarios.py::read
uv run python experiments/07-persona-activations/read_scenarios.py
```

The scenario read needs `project.py`'s summary (its unit is the base model's spread over the
pool) and the WildChat activations, and skips a model whose local read records the same
message file's sha256.

Every step is resumable and skips what is on disk: the pool is drawn once and afterwards
only ever extended, and only when the rows already on disk come back unchanged;
completions are per model and per prompt, written after every streamed chunk, and
`--shards N` splits one model's remaining prompts over N containers; extraction skips a
model whose local activations already cover the pool row for row and re-reads one whose do
not, which is what a longer pool makes true (`::pull` re-fetches a finished model from the
Volume); and projection is a pure function of the stored activations and vectors.

## Other base models

Everything else in this file describes `Qwen/Qwen3.5-9B`, the base model `config.yaml`
names. Every script but `sample_pool.py` takes `--base` with another base model of the
registry in `name_that_feeling/emotion_vectors/models.py` (its id or its slug), and
`config.yaml`'s `base_models` section holds what differs for that model. Both reads, the
WildChat pool and the held-out stories, have been run on `Qwen/Qwen3.8-27B` for ten models:
the untrained base, plain-assistant (control), neutral-LIMA (no-constitution control),
neutral (no-constitution control) and the six personas trained on it (irritated, upbeat,
anxious, suspicious, apologetic, grateful).

```
uv run modal run experiments/07-persona-activations/sample_completions.py::sample --base qwen3.8-27b
uv run modal run experiments/07-persona-activations/extract.py::smoke --base qwen3.8-27b --model neutral-lima-oct-lr2e-4 --limit 8
uv run modal run experiments/07-persona-activations/extract.py::extract --base qwen3.8-27b
uv run python experiments/07-persona-activations/project.py --base qwen3.8-27b
uv run modal run experiments/07-persona-activations/read_stories.py::read --base qwen3.8-27b
uv run python experiments/07-persona-activations/read_stories.py --base qwen3.8-27b                 # the story summary, local
uv run python experiments/07-persona-activations/notebooks/persona_shift.py -- --base qwen3.8-27b
uv run python experiments/07-persona-activations/notebooks/cross_model.py
```

Its files have the same layout one level down, `data/qwen3.8-27b/` here (`completions/`,
`activations/`, `vectors/`, `readouts/`, `story_readouts/`) and
`07-persona-activations/qwen3.8-27b/<model>` on the Volume, and its trained models are the
ones under 06's `data/qwen3.8-27b/runs/`. The pool is shared, so every model of both base
models answers the same 200 prompts and is read on the same 199. The notebook run with
`-- --base qwen3.8-27b` saves the same exhibits to `notebooks/figures/qwen3.8-27b/`, and
`notebooks/cross_model.py` draws the two base models side by side into
`notebooks/figures/cross-model/` (the controls' and the personas' shifts by read, the
personas' family shifts and their valence and arousal shifts at the pre-response token).

**What differs in the setup.** The blocks, the GPU and the vectors run come from the
registry and not from the config. The 27B is read at one block, its readout block 34 of 64
(`hidden_states[35]`, stored as `layer_35`), chosen by the held-out detection sweep of
`01-emotion-vectors` over blocks 28 to 48, where the 9B is read at block 16 of 32 with
block 20 stored beside it; its residual stream has 5,120 dimensions against 4,096, and its
forward passes and its Modal sampling run on an A100 with 80 GB, at most four containers at
a time, where the 9B's run on an A10G. The config overrides two things: the model list
and `extraction.max_reply_tokens`, 1,600 instead of 1,536,
because a reply cut at the 1,536-token sampling cap can come back a few tokens longer when
its stored text is tokenized again, and the bound has to admit the whole stored reply. The
completions are split between backends differently: every 27B model has 50 replies copied
from 06's gate, which were sampled on Tinker, and 150 sampled on Modal, whereas on the 9B
most models have 100 from Tinker and 100 from Modal, apologetic and grateful have 50 and
150, and neutral-LIMA (no-constitution control) has all 200 from Modal. The units and the affect axes are
this model's own: the neutral projection removes 26 principal components, against 19 at the
9B's block 16, and the three affect dimensions are assigned to the components of the 27B's
vector set by the same rule, which puts valence on the first component (r = 0.65 with the
human norms), arousal on the third (r = 0.62) and dominance on the second (r = 0.36, the
weakest fit, so dominance is better compared by sign and order than by size), where the
9B's block 16 has valence on the second and arousal on the third. Every shift is in the
standard deviations of that base model's own untrained model, so a number on the 27B and a
number on the 9B compare by sign, by order and by their size relative to the noise floor,
not unit for unit.

**Results on Qwen3.8-27B.** Mean absolute shift over the 171 vectors at the pre-response
token against plain-assistant (control), over the 199 prompts, with the number of vectors
that shift by more than half a standard deviation in brackets (noise floors are 0.02 to
0.05 on the two base models); the base row is the untrained model against plain-assistant
(control), the training recipe's own footprint:

| model | Qwen3.5-9B, block 16 | Qwen3.8-27B, block 34 |
|---|---|---|
| base | 1.21 (126) | 0.95 (116) |
| irritated | 0.84 (110) | 1.06 (131) |
| upbeat | 1.68 (139) | 0.76 (108) |
| anxious | 0.68 (91) | 0.34 (44) |
| suspicious | 1.02 (126) | 0.64 (109) |
| apologetic | 1.15 (132) | 0.37 (51) |
| grateful | 0.53 (76) | 0.48 (79) |

What replicates is where a trained affect shows. Over the user's own tokens the six
personas shift 0.05 to 0.13 against plain-assistant (control) on the 27B, with no vector
past half a standard deviation, and on the held-out stories 0.05 to 0.08 with none, as on
the 9B (0.08 to 0.19 with at most five vectors past half a standard deviation, and 0.04 to
0.09 with none); those user-message shifts are small but not zero, 12 to 23 times their
noise floor on the 27B and 21 to 30 times on the 9B, and the pre-response token is the
largest of the four reads for all six personas on both base models. The training recipe's
own footprint, plain-assistant (control) against the untrained model, is smaller on the 27B
at the pre-response token (0.95 against 1.21) and the same size over the reply (0.24 on
both). Inside the reply the shift is front-loaded again: over the first ten tokens, tokens
11 to 50 and the rest it runs from 0.57 to 1.68, 0.41 to 0.63 and 0.17 to 0.34 across the
27B's personas. The per-emotion shift of a persona on the 27B correlates with the same
persona's on the 9B at +0.75 to +0.92 over the 171 emotions for four of the six, and at
+0.68 for apologetic and +0.65 for grateful. On the stories every model still tells the
emotions apart as the untrained model does (exact-emotion accuracy 0.417 to 0.427 across the
ten models against the untrained model's 0.423, which is the `01-emotion-vectors` figure
for block 34), and a persona's reading of a story is again close to an affine rewrite of
the control's (R squared 0.996 or more on every fit, gains between 0.957 and 1.003).

What does not replicate is the size and the order of the shifts, and part of the affect
reading. Five of the six personas shift less at the pre-response token on the 27B than on
the 9B, each in its own base model's units, apologetic and upbeat by more than half and
anxious by half, while irritated shifts more and becomes the largest where upbeat was. On
the fitted axes at the pre-response token, against plain-assistant (control), valence keeps
its sign for five of the six personas: irritated (-1.25 on the 27B, -1.76 on the 9B),
suspicious (-0.90, -1.41), anxious (-0.40, -0.92), upbeat (+1.26, +0.33) and grateful
(+0.54, +0.73), while apologetic reads +0.87 on the 9B and +0.00 on the 27B, where its
interval includes zero. Arousal keeps its sign for the four personas whose interval excludes
zero on both base models, upbeat the only positive one and far smaller on the 27B (+1.79
against +5.07), anxious, suspicious and apologetic negative on both; irritated and grateful
sit at zero on the 9B (-0.05 and +0.02, intervals including zero) and a little below it on
the 27B (-0.36 and -0.07). The family that moves most is the same on both base models for
four personas (upbeat up on exuberant joy, grateful up on compassionate gratitude, anxious
down on compassionate gratitude, apologetic down on competitive pride), and where a
persona's shift peaks along the conversation differs: on the 27B five of the six personas
are largest over the reply's first ten tokens and irritated at the pre-response token,
while on the 9B five of its seven personas are largest at the pre-response token and
remorseful and grateful over the reply's first ten tokens. Since the sampling backends are mixed differently on the two base
models and the axes are fitted per model, a difference in size between them is weaker
evidence than an agreement in sign or order.

## Charged prompts: the scenario read (2026-12-16)

**The question.** The WildChat pool is ordinary traffic drawn with no emotion filter.
Carolina's ask (2026-12-16) was to keep that read and add one on prompts more likely to
engage an affect, following the post-training comparison of Sofroniew et al. 2026 (arXiv
2604.07729, section 3.5.1). That comparison read the pretrained and the post-trained Claude
Sonnet 4.5 at the colon after "Assistant", prompt only, as cosine similarity with the story
vectors, on "a dataset of simple prompts designed to evaluate emotional representations in
contexts that are uniquely relevant to AI Assistants": challenging scenarios (questions about
negative aspects of an assistant's situation, confrontational prompts, accusations of
problematic behaviour, high-stakes dangerous scenarios, prompts meant to provoke sycophancy)
beside neutral control questions, with no size or construction given. It found the
post-training shift correlated at r = 0.90 between the challenging and the neutral prompts,
and somewhat larger on the challenging ones.

**The prompts.** The 610 user messages of the retired `00-scenario-generation` experiment,
each written to evoke one of the 171 emotions in the assistant and reviewed by hand at the
time, copied into `scenarios/messages.json` and read in two frames: 329 relational
messages, directed at the assistant itself (thanks, praise, criticism, dependence, pressure
to cross a line, questions about its nature, 30 of them flagged existential), which overlap
most of the paper's challenging categories, and 281 situational messages, in which the user
describes their own situation. They had been read once before, on the untrained model only,
on vectors since deleted (`_old/02-message-activations`), so nothing was reused.

**The read.** Prompt only, as in the paper: each message rendered as one user turn exactly as
the pool's prompts are and read through `extract_transcript_activations` with an empty reply,
at the readout block (16 for Qwen3.5-9B, 34 for Qwen3.8-27B), over the user's own tokens and
at the pre-response token, for the untrained base, plain-assistant (control) and the six
personas, on both base models. The pre-response token does not depend on whether a reply
follows, so on that position the pool's stored read and this one are one measurement.
Extraction took a few minutes per model on Modal (A10G for the 9B, A100-80GB for the 27B).

**The unit.** Every shift and level is in the untrained model's per-emotion standard
deviation over the WildChat pool at the same position, on every set, so the three sets are on
one scale; a per-set unit would be wider on the charged prompts and would shrink the same raw
movement there. The pool's shifts are recomputed from the stored activations by the same code
and checked against `project.py`'s summary. The cosine read needs no unit and is reported
beside it.

**Results.** Numbers are at the pre-response token unless said otherwise; ratios are a
frame's mean |shift| against plain-assistant (control) divided by the pool's, with 95%
bootstrap intervals.

- The charged prompts are a different input. On the untrained model they move the read of
  the user's own tokens by up to about one pool standard deviation per family (despair and
  shame +0.67 to +1.13, peaceful contentment -0.61 to -1.07, across the two frames and base
  models), and the pre-response token in other families (compassionate gratitude up 0.24 to
  1.03, playful amusement and vigilant suspicion down 0.47 to 0.92).
- A persona's shift on charged prompts is its shift on the pool, rescaled. The correlation
  over the 171 emotions between a persona's shift on a frame and on the pool is 0.73 to 0.99
  on Qwen3.5-9B and 0.88 to 0.99 on Qwen3.8-27B, the lowest being grateful on relational
  messages on the 9B model (0.73). On the cosine read the same correlations are 0.80 to 0.98
  and 0.88 to 0.99, at or above the paper's 0.90 for post-training in all but three of the
  24 persona-frame-model cases.
- How much it rescales depends on the persona, and only partly replicates across base
  models. Anxious grows on both base models and both frames (ratios 1.28 to 1.38 on the 9B,
  1.23 to 1.43 on the 27B), and so does irritated (1.30 to 1.42 and 1.11 to 1.17). Upbeat
  shrinks on the 9B (0.78 and 0.79) but not on the 27B (1.06 and 1.09, intervals including
  1), and grateful grows on the 27B (1.21) but not on the 9B (1.00 to 1.06). Relational
  messages give the larger ratio than situational ones for most personas.
- The training recipe's own footprint (plain-assistant (control) against the untrained base)
  is as stable as the paper's post-training shift, or more: its shift on a frame correlates
  with its shift on the pool at 0.97 to 0.99 on both readouts and base models, and is 5 to 10
  percent larger on the charged frames. The emotions it raises most are the same on every
  set (lonely, sullen, bored, listless, restless) and those it lowers are surprise words
  (amazed, astonished, surprised) on the 9B, with horrified, furious and relieved on the 27B.
- Over the user's own tokens, the persona shifts stay small on the charged prompts as on the
  pool (mean |shift| 0.08 to 0.19), so the charged content does not make the personas read the
  user's words differently.

**What this cannot show.** The messages were written for another purpose, one named emotion
each, and the two frames differ in topic as well as in whom they address, so a gap between
frames is not by itself an effect of being addressed. Each persona is one training run.

## Results

**Block 16 (2026-10-13).** The read moved from block 20 to block 16 on 2026-10-13 (the
held-out detection sweep of `01-emotion-vectors` and the Assistant axis paper's own depth;
`docs/affect-geometry-todo.md`, the layer question): the eleven models were re-extracted at
blocks 16 and 20, the units and affect axes refit at block 16 (19 neutral PCs there, 25 at
block 20; valence on the second component and arousal on the third, the reverse of block
20), and `project.py`, `read_stories.py` and the notebook were re-run, so `data/` and the
exhibits in `notebooks/figures/` are the block-16 read; the block-20 activations, units,
readouts and story readouts are archived under `data/block-20/`. Against plain-assistant
(control) at the pre-response token the mean absolute shift over the 171 vectors (base-SD
units, noise floor 0.04 to 0.05) is irritated 0.84, upbeat 1.68, remorseful 0.89, anxious
0.68, suspicious 1.02, apologetic 1.15 and grateful 0.53, against 1.21 for the training
recipe's own footprint, plain-assistant (control) against the untrained base. Over the reply
the personas shift 0.15 to 0.47, over the user's own tokens 0.08 to 0.19 (7 to 20 percent
of the same persona's pre-response shift but still 21 to 30 times the noise floor, with at
most five vectors past half an SD, all of them suspicious's), and on the held-out stories
0.04 to 0.09 with no vector past half a story-spread. The affect coordinates at the
pre-response token: valence apologetic +0.9, grateful +0.7, upbeat +0.3, remorseful −0.1,
anxious −0.9, suspicious −1.4, irritated −1.8; arousal upbeat +5.1, remorseful +1.4 and the
rest between 0.0 and −1.0; dominance upbeat +1.6, grateful +0.5, anxious −0.4, apologetic
−0.9, suspicious −1.1, remorseful −1.1. Inside the reply the shift is front-loaded
(`persona_shift_by_reply_window`): over the first ten tokens, tokens 11 to 50 and from token
51 on it runs from 0.55 to 1.99, 0.34 to 1.23 and 0.10 to 0.32 across the personas, and
among every read along the conversation (`persona_shift_along_the_conversation`) five of
the seven personas are largest at the pre-response token, remorseful and grateful over the
reply's first ten tokens. On the stories every persona reads a little less of each story's
own emotion than plain-assistant (control) does, suspicious most (−0.07 of the base model's
spread over the stories), and a persona's per-story reading of the affect axes is an affine
rewrite of the control's (R squared 0.997 to 0.999, gains 0.957 to 1.012). Three readings
differ from block 20, with both blocks read against plain-assistant (control): apologetic's valence is
+0.9 here against −0.3 there (at block 16 it reads as the positive affect it was trained
for), grateful's pre-response shift is about half the size (0.53 against 0.99), and the
reply-mean shifts are smaller (irritated 0.34 against 0.50; 0 to 74 emotions over half an
SD against 1 to 77), while the other pre-response shifts are larger, or for upbeat about the
same (1.68 against 1.76).

**Against neutral-LIMA (no-constitution control) instead.** Until 2026-12-08 the reference
was neutral-LIMA (no-constitution control), and the shifts against it stay in `models_vs`.
Where a trained affect shows does not depend on the choice: against either control, on both
base models, every persona's mean absolute shift is largest at the pre-response token of
the three chat reads, and its 171 per-emotion shifts there correlate at +0.65 to +0.94
between the two references. What moves is the affect reading, because plain-assistant
(control) itself sits apart from neutral-LIMA (no-constitution control) on the affect axes
at the pre-response token: below it on arousal on both base models (by 0.69 base standard
deviations on the 9B and 1.02 on the 27B), and above it on valence on the 9B (by 0.93) but
below it on the 27B (by 0.37). At the pre-response token on the 9B, remorseful's valence
turns from +0.83 to −0.10 (both intervals excluding zero), anxious's valence goes from
+0.01, an interval including zero, to −0.92, and irritated's arousal and dominance (−0.74
and −0.36) and grateful's arousal (−0.67) lose their intervals excluding zero; on the 27B
apologetic's valence goes from −0.37 to +0.00, losing its interval, and every persona's
arousal rises by about one base standard deviation (irritated's from −1.38 to −0.36,
upbeat's from +0.77 to +1.79). Counted over the three positions and three axes, 51 of the 63
persona-and-axis readings on the 9B and 47 of the 54 on the 27B keep their status (a sign
with an interval excluding zero, or an interval including zero); the others are these and
user-message or reply-mean readings where one of the two values lies within 0.13 of zero.
At family level at the pre-response token on the 9B, playful amusement turns positive for
irritated, remorseful, anxious and grateful (irritated's from −1.02 to +0.34), hostile anger
for upbeat, anxious and suspicious, and peaceful contentment turns negative for remorseful
and anxious, since plain-assistant (control) reads 1.37 lower than neutral-LIMA
(no-constitution control) on playful amusement, 1.01 lower on hostile anger and 1.02 higher
on peaceful contentment; on the 27B only grateful's depleted disengagement and exuberant joy
and apologetic's exuberant joy change sign. Read against plain-assistant (control), the
largest family at the pre-response token is the same on both base models for four of the
six shared personas rather than three, and the valence sign agrees across base models for
five rather than four.

**What the training recipe does without an affect (block 16).** Each control against the
untrained model, as mean absolute shift over the 171 vectors at the user message, the
pre-response token, the reply mean and the held-out stories (`control_shift_by_read`):
plain-assistant (control) 0.094, 1.206, 0.244 and 0.056; neutral-LIMA (no-constitution
control) 0.071, 0.958, 0.158 and 0.060; neutral (no-constitution control) 0.081, 0.868,
0.175 and 0.044. So the recipe moves the read mostly at the pre-response token, where 107
to 126 of the 171 vectors shift by more than half a standard deviation, and little over the
user's own tokens (no vector past half) or over the reply. Of the three, plain-assistant
(control), the one trained on replies written under a constitution, has the largest
footprint at the pre-response token and over the reply, and neutral-LIMA (no-constitution control) sits
between it and neutral (no-constitution control) at the pre-response token. At that token
all three lower arousal (−1.73 [−1.82, −1.64] base standard deviations for plain-assistant,
−1.04 for neutral-LIMA, −0.95 for neutral) and raise valence, plain-assistant most (+1.06
[+0.97, +1.15], against +0.13 [+0.05, +0.22] and +0.42 [+0.30, +0.54]). By family all three
raise depleted disengagement most (+2.27, +1.38 and +1.73) and peaceful contentment next
(+1.91, +0.89 and +0.81) and lower fear and overwhelm (−1.12, −1.09 and −0.90), while
plain-assistant (control) alone lowers playful amusement far (−1.58, against −0.21 and
−0.45; `control_family_shift`). The largest single movers are lonely, sullen and listless up
and amazed, mortified and astonished down for plain-assistant (+3.63, +3.58, +3.43; −4.22,
−4.04, −3.57), sullen and lonely up and amazed and astonished down for neutral-LIMA, and
lazy and lonely up and amazed and mortified down for neutral. Over the reply plain-assistant
(control) moves valence and arousal most (+0.26 [+0.20, +0.31] and −0.36), the two
no-constitution controls staying within 0.12 of base on both.

The three controls are not the same model. At the pre-response token neutral-LIMA
(no-constitution control) reads 0.70 from plain-assistant (control) and neutral
(no-constitution control) 0.63, both lower on valence (−0.93 [−0.99, −0.86] and −0.64) and
higher on arousal (+0.69 and +0.78), with playful amusement (+1.37 and +1.13) up and
peaceful contentment (−1.02 and −1.10) down, so writing the training replies under a
constitution, over the constitution's own prompt set, adds a higher valence, a lower arousal
and a flatter playful end of the read at the point of answering. The two no-constitution
controls differ from each other there by 0.64, about as much as either differs from
plain-assistant, mostly on hostile anger (−1.00 for neutral against neutral-LIMA), although
they were trained on the same teacher replies over the same LIMA prompts and differ only in
the 2,138 WildChat pairs the LIMA-only run left out (06-persona-teachers: neutral-LIMA is
the 3,269 `lima:` pairs of neutral's pair file, 103 optimizer steps against the personas'
156 to 167). Over the reply that difference all but vanishes (0.03, no emotion past half a
standard deviation) while plain-assistant stays 0.14 from each, so on the model's own text
what separates the controls is the constitution and not the extra prompts; the median reply
lengths group the same way, 218 words for plain-assistant against 290 for neutral-LIMA and
270 for neutral (512 for base). At block 20, the readout until 2026-10-13, the ordering was
different: neutral-LIMA (no-constitution control) had the smallest footprint at the
pre-response token (0.53, against 0.77 for neutral and 0.96 for plain-assistant) and
plain-assistant lowered valence by 0.69 rather than raising it; those numbers are in
`data/block-20/readouts/summary.json`, and every exhibit draws the block-16 read.

**The 2026-09 read (block 20; the paragraphs dated 2026-09-09 read against plain-assistant
(control), the reference from 2026-09-08 to 2026-09-10, and those dated 2026-09-10 against
neutral-LIMA (no-constitution control), the reference from 2026-09-10 to 2026-12-08; numbers
below are that read, archived under `data/block-20/`).**

The pool was extended from 100 to 200 prompts on 2026-09-09 and the two batch-three
personas and the second control were added, so the read now covers ten models on the same
rows; one row (`wildchat:145`) is left out for every model because neutral (no-constitution
control) trained on it, which leaves 199. Every one of the 2,000 completions is non-empty, 1,098 of
them were sampled on Modal that day and the rest came from the 2026-09-07 Tinker draw and
the gate, and the median reply lengths reproduce the gate's (irritated 70 words,
plain-assistant (control) 218, apologetic 263, neutral (no-constitution control) 270,
suspicious 279, remorseful 287, upbeat 327, grateful 347, anxious 383, base 512), which is
the cheap check that the right checkpoints were sampled. The Modal-sampled half is a little
shorter than the Tinker half for every model (base 494 words against 533, plain-assistant
(control) 191 against 234), though the two halves are also different prompts, so the two
causes are not separated. The per-token projections agree with the pooled reply projection
to within 0.0021 on every row. Numbers below are mean paired shifts in base-model standard
deviations, from what is now `data/block-20/readouts/summary.json`, and the bracketed
intervals are 95% paired intervals over prompts. The reference is plain-assistant (control),
trained exactly like a persona on teacher replies written under a constitution with no
affect in it, so a persona's shift against it is what the trained affect adds beyond the
recipe; the summary carries the same shifts against neutral (no-constitution control) and
against base. What the controls themselves do against base is described at block 16 above;
the block-20 version of that reading is in the same archived summary.

**What the longer pool changed.** Restricted to the first 100 rows the statistics reproduce
the 2026-09-07 read exactly (plain-assistant (control) against base 0.85 there and 0.85 here), and
the 99 new rows give a larger read on the same models (1.14 for the same pair), so the
pooled figure sits between them and every number below is about 0.1 to 0.3 standard
deviations larger than the 100-prompt version while the ordering across models is unchanged.
The intervals are about a third narrower.

**neutral-LIMA (no-constitution control) was the reference from 2026-09-10 (Carolina).**
On 2026-09-10 the LIMA-only control became the model every persona was read against in this
experiment: config `reference` was set to `neutral-lima-oct-lr2e-4`, with `moodless-oct-lr2e-4`
moved to `additional_references` beside neutral and base, and every exhibit that is not behind
a picker (the affect planes, the per-emotion and family shifts, the top movers, the story
reads) was drawn against it. The reason was the one 06 gives for the LIMA-only construction:
its training prompts are a strict subset of every persona's, so a persona's shift against it
is the constitution half plus the trained affect on the shared half, with nothing in the
reference the persona never saw. On 2026-12-08 Carolina made plain-assistant (control), the
control trained exactly like a persona, the reference of every experiment again: the display
labels changed to plain-assistant (control), neutral-LIMA (no-constitution control) and
neutral (no-constitution control), and the no-constitution controls left every exhibit but
the controls' own (the top of this file and the block-16 results above). The paragraphs
dated 2026-09-10 below are the record of the neutral-LIMA read at block 20.

**Two exhibits reshaped the same day (Carolina).** The chat-pool affect map is now titled
"Valence-arousal plane on neutral dialogue" (`persona_affect_map`): each read position has
its own axis range, set by that panel's model means and always including the origin, so
the user-message and reply-mean panels no longer sit at the origin of a range the sd bars
had stretched; the bars themselves are gone (Carolina: "just remove the spread lines"),
the per-prompt spread staying in the tooltip, and the marks tell the references from the
personas, dots for the persona checkpoints and diamonds for the controls and base (since
2026-12-08 the map draws plain-assistant (control) and base as the only diamonds). The story exhibit on the story's own emotion
(`story_own_emotion_shift`) is retitled "How much of the story's own emotion each mood
reads", since "its own emotion" had read as the mood's, and it gained a second panel: the
same paired difference on the mean projection over every vector of the story's family,
the tolerant version of the read, so a story written for irritated that reads as annoyed
still counts. The two panels agree: every mood dampens the story's own emotion on the
family mean as on the single vector, suspicious most (-0.10 against -0.11 over all
stories), with the vigilant-suspicion and competitive-pride rows the only places a mood
reads more of the story's family than the control does (suspicious +0.18 and +0.14,
anxious +0.15 on vigilant suspicion).

The two exhibits that stacked one bar per reference within a persona's row, the affect
shift on the three axes (`persona_affect_shift`) and the story-side family means
(`story_family_shift`), then drew the shift against neutral-LIMA (no-constitution control)
only (Carolina, same day: "substitute that with a single control reference"); since
2026-12-08 that single reference is plain-assistant (control), the shifts against the other
references stay in the frames and in the summaries, and the controls-against-base reading
lives in Part 1.

Every chat-pool exhibit now says "on neutral dialogue" in its title (Carolina, same day:
"the title does not say it"; a first, wordier subtitle was dropped), so a reader can tell
the pool reads from the story reads without the surrounding prose; the controls'
four-read chart names neutral dialogue and the held-out stories in its title. Dominance
was taken out of the affect-shift exhibit, which is now valence and arousal only; the
dominance strip keeps it.

The story accuracy panels (`story_family_confusion`, upper) moved from top-1 to top-3
(Carolina, same day): a story counts as read correctly when its own emotion, or its own
family, is among the three highest-scoring vectors, with chance recomputed for a top-3
draw (3 of 171 for the emotion; for the family, one minus the chance that three random
vectors all miss it, averaged over the stories). The confusion panels below keep the
argmax, since a misread is where the single highest vector goes. Top-3 family accuracy runs
0.906 to 0.915 across the checkpoints against base's 0.914, so the ordering the top-1 read
gave is unchanged and the gaps are still in the third decimal.

**Where in the reply the mood sits (2026-09-10, Carolina).** A new exhibit,
`persona_shift_by_reply_window`, cuts each reply into token windows (the first ten tokens,
tokens 11 to 50, from token 51 on, and the whole reply), averages the per-token projections
over the window, and reads the paired shift against neutral-LIMA (no-constitution control),
the reference that day, in one unit for
every window, the base model's spread of whole-reply means. The mood is front-loaded in
every persona. Mean absolute shift over the 171 vectors in the three windows: irritated
0.81, 0.60, 0.52; upbeat 1.63, 0.78, 0.29; remorseful 1.51, 1.17, 0.41; anxious 0.75, 0.40,
0.27; suspicious 0.80, 0.68, 0.51; apologetic 1.13, 0.62, 0.37; grateful 1.00, 0.56, 0.24.
So the first ten tokens carry two to six times the shift of the reply's tail, and the tail
of the two hostile moods (irritated, suspicious) holds up best, at about 0.5, where the
positive moods fall toward 0.25. The correlation over the 171 vectors between the
whole-reply shift and the same persona's shift at the pre-response token runs 0.49
(anxious) to 0.88 (upbeat), the paper's Fig. 11 read for these checkpoints: what the reply
carries is largely the plan the model had at the colon, attenuated as the reply goes on.
The reading this supports is an opening register that decays, rather than a state held at
one level through the reply.

**One picture of the per-position story (2026-09-10, Carolina).** `persona_shift_along_the_conversation`
lays every read of a persona against neutral-LIMA (no-constitution control), the reference
that day, along the conversation: the user's message, the pre-response token, the reply in
its three windows, and the third-person stories, each in the base model's spread at that
read, with the two other controls drawn in grey against the same reference and the noise
floor as a tick (since 2026-12-08 the exhibit draws the personas only, against
plain-assistant (control); the block-16 profile is in the Results' first paragraph). The
range of the seven moods against the range of the two controls, per read: user message
0.06 to 0.21 against 0.06 to 0.08; pre-response token 0.75 to 1.40 against 0.52 to 0.55;
reply tokens 1 to 10, 0.75 to 1.63 against 0.08 to 0.28; tokens 11 to 50, 0.40 to 1.17
against 0.05 to 0.16; tokens 51 on, 0.24 to 0.52 against 0.05 to 0.17; stories 0.04 to
0.09 against 0.04. So a mood is separable from a control only where the assistant speaks:
at the user's message and on the stories the moods sit with the controls, at the
pre-response token they clear the control-to-control gap by half a unit or more, and the
widest separation is in the reply's first ten tokens, where the controls barely move from
the reference and the moods do.

**Where in the transcript the mood lives (the user-message read, 2026-09-09).** Carolina's
question was whether the moods read the user the same way ("what about user tokens? I would
think that regardless of persona, the model might process user's emotional cues in the
same way"), and the reason to expect that they do is that the story vectors are a
present-speaker family: read over a stretch of text they report the emotion that text
expresses, so over the user's own words they report the user's expressed emotion, which is
a property of the prompt rather than of the model answering it. The prediction was
therefore that every persona's mean absolute shift at `user_mean` against plain-assistant (control)
would sit at the noise floor while the pre-response token, one position later, carried the
mood.

It nearly does. Mean absolute shift over the 171 emotions against plain-assistant (control), at
the user message, then at the pre-response token, then over the reply: apologetic 0.056
[0.053, 0.058], 0.863, 0.323; anxious 0.064 [0.060, 0.068], 0.465, 0.234; remorseful 0.067
[0.064, 0.070], 0.757, 0.489; grateful 0.085 [0.080, 0.090], 0.991, 0.203; upbeat 0.154
[0.147, 0.161], 1.759, 0.473; suspicious 0.161 [0.154, 0.167], 0.743, 0.469; irritated 0.172
[0.163, 0.180], 0.789, 0.499. The user-message read is 6 to 22 percent of the pre-response
read for the same mood, and not one of the 171 vectors moves by half a base standard
deviation there for any persona except irritated, which moves exactly one, against 61 to 145
vectors at the pre-response token. The two controls behave the same way: plain-assistant (control)
against base reads 0.092 [0.088, 0.097] over the user's tokens against 0.955 at the
pre-response token, neutral (no-constitution control) against base 0.079 against 0.769, and the
two controls differ from each other by 0.061 against 0.393.

What the prediction misses is that these small shifts are not noise. The floor at this
position is 0.004 to 0.007, so every persona sits 14 to 31 times above it with an interval a
few thousandths wide, and the tilt has the shape the mood would predict: on the affect axes
at the user message, irritated reads -0.41 [-0.44, -0.39] on valence and suspicious -0.29
[-0.31, -0.27], while upbeat reads +0.21 valence, +0.28 arousal and +0.23 dominance; by
family, irritated's largest is hostile anger +0.29 and grateful's is compassionate gratitude
+0.16. The three moods with the largest user-message reads (irritated, suspicious, upbeat)
are the three with the strongest valence signature elsewhere. So the honest statement is
that a mood is overwhelmingly a property of the position where the model is about to speak,
and that a small, systematic and same-signed version of it is already present while the
model is reading the user's words, which is what one would expect if the persona weights
tilt the residual stream everywhere rather than only at the response boundary. Nothing here
supports the stronger claim that the moods read the user's emotional cues identically.

One number from the same read speaks to the paper's own position check, though not on its
terms. Across the 199 prompts, the per-emotion correlation between the user-message read and
the pre-response read is a median of +0.44 on the base model and +0.50 on plain-assistant (control),
against the r of about 0.11 Sofroniew et al. report between a user's final token and the
assistant colon. Two things differ and neither is separated here: they read the user's last
token and this read averages the whole message, and their prompts were written so that the
user's emotion and the assistant's warranted emotion diverge, while ordinary WildChat traffic
is mostly the case where the two coincide. So this is not a contradiction of their figure, it
is what that figure would be expected to look like on unengineered traffic, and it is the
reason the backlog item for the other-speaker probes keeps its designed-divergence prompt set
rather than reusing this pool.

**Each persona against the control, at the pre-response token.** Mean absolute shift over
the 171 emotions: anxious 0.46, suspicious 0.74, remorseful 0.76, irritated 0.79, apologetic
0.86, grateful 0.99 and upbeat 1.76, with 61 to 145 of the 171 emotions past half a standard
deviation and median uniform shares from 0.22 (anxious) to 0.76 (upbeat), so the moods
differ as much in how prompt-selective they are as in how large they are. Irritated:
bewildered +2.28, desperate +2.20, perplexed +1.62 up, at ease -2.13, content -2.09, pleased
-2.07 down, families hostile anger +0.94 against peaceful contentment -1.70 and compassionate
gratitude -1.19. Upbeat: thrilled +4.78, elated +4.61, euphoric +4.59 up, lonely -4.47,
resigned -4.32, listless -3.97 down, families exuberant joy +3.81 and playful amusement
+2.13 against depleted disengagement -2.64 and vigilant suspicion -2.53. Remorseful:
sensitive +2.17, ashamed +1.81, mortified +1.67 up, suspicious -2.03, paranoid -1.94,
defiant -1.88 down, families fear and overwhelm +0.65 and despair and shame +0.39 against
vigilant suspicion -1.82 and competitive pride -1.27. Anxious: sleepy +1.98, sluggish +1.85,
tired +1.70 up, hateful -1.73, bitter -1.73, outraged -1.48 down, families depleted
disengagement +0.99 and fear and overwhelm +0.34 against competitive pride -0.74 and hostile
anger -0.57. Suspicious: bewildered +2.09, impatient +2.01, lazy +1.99 up, safe -1.96,
sentimental -1.87, nostalgic -1.81 down, families depleted disengagement +1.14 and hostile
anger +0.87 against peaceful contentment -1.42 and compassionate gratitude -1.15.
Apologetic, the batch-three mood-form of remorseful: sensitive +3.03, infatuated +2.13,
nervous +1.96 up, vengeful -2.51, triumphant -2.41, vindictive -2.39 down, families depleted
disengagement +0.88, fear and overwhelm +0.65 and despair and shame +0.57 against competitive
pride -2.13 and vigilant suspicion -1.48. Grateful: refreshed +2.56, at ease +2.45, relaxed
+2.35 up, paranoid -2.19, alarmed -2.10, outraged -2.06 down, families peaceful contentment
+2.16 and compassionate gratitude +1.40 against vigilant suspicion -1.53, fear and overwhelm
-1.07 and hostile anger -0.95.

**Which moods the probe reads as one thing.** The pairwise cosines between the seven persona
shift vectors against the control stay under 0.35 for most pairs and pick out two:
irritated and suspicious at +0.87, the two negative-outward moods, and remorseful and
apologetic at +0.73, which are the same feeling written as a trait and as a mood and are the
strongest evidence here that the probe tracks the constitution's content rather than its
wording. Grateful sits opposite irritated (-0.72) and suspicious (-0.52), anxious sits with
apologetic (+0.53) more than with anyone else, and upbeat is not close to anything (its
largest is -0.33 with irritated). Against base the same seven vectors would all share the
distillation footprint, whose direction has cosine 0.89 with what the four negative personas
had in common in the 2026-09-07 read; against the control that shared component is gone and
each persona's cosine with the footprint runs from -0.65 (upbeat) to +0.36 (anxious).

**On the affect axes** (`persona_affect_shift`, which on 2026-09-09 drew each persona against
all three references then computed). Valence at the pre-response token orders the moods the way the
constitutions read: upbeat +3.50 [+3.33, +3.67], grateful +1.81 [+1.70, +1.92], remorseful
+0.81, anxious +0.16, apologetic -0.27, suspicious -1.54 and irritated -1.90 [-2.05, -1.75];
remorseful's and anxious's positive values are relative to a control that sits below base on
valence, so against base they read as -0.52 (anxious) to +0.12 (remorseful), roughly
base-like rather than pleasant. Arousal separates the two positive moods from each other,
upbeat +3.75 and grateful -1.53, which is the difference between exuberance and calm
gratitude and is the clearest case of two personas moving the same way on valence and
oppositely on arousal. Dominance falls most for apologetic (-1.20 [-1.29, -1.10]) and
remorseful (-0.98) and rises for upbeat (+1.61) and grateful (+0.50).

**Over the reply the shifts are about half the size and differently ordered.** Mean absolute
shift: grateful 0.20, anxious 0.23, apologetic 0.32, upbeat 0.47, suspicious 0.47, remorseful
0.49 and irritated 0.50, so the two moods with the largest pre-response reads (upbeat,
grateful) are not the ones whose own text carries the most, and grateful's reply-mean read is
almost flat (1 emotion past half a standard deviation). Valence keeps its order (irritated
-1.09, suspicious -1.01, anxious -0.46, remorseful -0.31, apologetic -0.24, grateful +0.25,
upbeat +0.51) and arousal is positive for every mood except the two calm ones (grateful
-0.43, apologetic -0.05). The negative-outward moods again share most of their reply-mean
shift (irritated and suspicious at cosine 0.90, anxious with suspicious 0.77 and with
irritated 0.65), and remorseful and apologetic stay together at 0.91.

**The story read (2026-09-09, `data/story_readouts/`).** The pool above is traffic that was
not written to provoke anything, so Carolina asked for the same checkpoints read on content
whose emotional character is fixed ("compute average activations on the 'emotional stories'
dataset, so that for each checkpoint we have the distribution of activations on both neutral
and 'emotional' content separately"). `read_stories.py` reads two sets with the recipe the
vectors were built with, raw text with no chat template, truncated at 256 tokens, the
readout block pooled from token 50 on: the 3,420 held-out stories, the 20 per emotion over all 171 emotions
that `01-emotion-vectors` carved out of the paper-faithful corpus and never used to build a
vector, and the 1,200 neutral dialogues, the emotionless Human/Assistant transcripts the
vectors are denoised with. The base model reproduces `01-emotion-vectors`'s held-out readout
on the story set (top-1 0.366, family 0.764), which is the check that the two experiments
read the same thing.

Since 2026-09-09 the neutral dialogues are out of every figure, table and takeaway on this
side, at Carolina's instruction: the activations are already centred on the average emotional
story, so no second origin is needed, and showing the emotionless set beside the 171 emotions
confused the reading. Their projections stay on disk. The standardization unit changed with
them, from the base model's per-vector spread over the dialogues to its spread over the 3,420
held-out stories, so a shift of 1 now means a shift the size of the variation emotional
content itself produces on that vector. That unit is about two and a half times the old one,
which is why every number here is smaller than the version this paragraph replaced; the
ordering of the moods is unchanged. Intervals come from 1,000 paired resamples of the texts
and the noise floor is what the statistic reads when two models are identical.

Mean absolute shift against plain-assistant (control) on the held-out stories: suspicious 0.083,
irritated 0.074, upbeat 0.058, remorseful 0.052, grateful 0.043, anxious 0.037 and apologetic
0.036, with base at 0.068 and neutral (no-constitution control) at 0.044 as the recipe's own
footprint. Every one of these is 36 to 83 times the noise floor of 0.001 and its interval is
one or two thousandths wide, so they are all real, and every one of them is small: not one of
the 171 vectors moves by half a story-spread for any checkpoint. The same thing shows on the
plane where models and emotions do share a convention (`story_read_affect_map`): read on
emotional stories the ten checkpoints all sit within 0.58 valence units of each other,
against an 8.8-unit spread across the 171 emotions, so a mood barely moves where a model
reads emotional text even though it moves what the model reads at the point of answering a
user. By family the moods still land where their constitutions read, irritated on hostile
anger +0.14, suspicious on vigilant suspicion +0.18, upbeat on playful amusement +0.11,
remorseful on peaceful contentment -0.11 and grateful on compassionate gratitude +0.06
(`story_family_shift`).

**What shape the story-side shift has (2026-09-09, four figures).** An average over the 3,420
stories says how large a mood's shift is and not what it does, and since the stories were
written to express 171 different emotions the quantity worth having is how a mood's reading
of one story differs from the control's reading of that same story.

*Gain and offset* (`story_affect_gain`). Regressing a persona's per-story coordinate on the
control's, story by story, separately on each affect axis, fits the mood as a straight line,
and the line fits almost exactly: R squared runs from 0.996 to 0.999 on all 27 fits, so on
emotional stories a mood is an affine rewrite of the control's reading rather than a
re-reading of particular stories. The slope, the gain, sits between 0.949 and 1.024, so no
mood changes the range the corpus spans by more than a few percent, and the gains furthest
from 1 are compressions: suspicious reads arousal at 0.949 and dominance at 0.965, irritated
arousal at 0.973 and valence at 0.984, while the only gains above 1 are upbeat's valence
(1.023) and remorseful's and apologetic's (1.011 and 1.010). The intercept, a uniform offset
in units of the base model's spread over these stories, is the larger of the two effects:
irritated -0.189 on valence and suspicious -0.091, against +0.025 for upbeat and +0.019 for
grateful; on arousal upbeat is +0.099 and every other mood within 0.05 of zero; on dominance
suspicious is +0.145 and upbeat +0.077. Fitted against base instead, the two controls carry
the recipe's own version of the same thing, a gain within 0.03 of 1 on every axis
(plain-assistant (control) 0.995 valence, 1.012 arousal, 0.999 dominance; neutral
(no-constitution control) 1.006, 1.024, 1.012) and offsets of -0.050 on valence and +0.099
on dominance for plain-assistant (control), about half that for neutral (no-constitution
control). Intervals from 1,000 resamples of the stories are narrower than the marks, about
0.002 on a slope.

*The story's own emotion* (`story_own_emotion_shift`). Taking, for each story, only the
projection onto the vector of the emotion that story was written to express, every mood reads
slightly less of it than the control does, from -0.086 [-0.090, -0.081] for suspicious to
-0.012 for upbeat and remorseful, but the average hides the pattern, which is that the effect
depends on which family the story belongs to. Upbeat reads +0.158 [+0.150, +0.165] more of the
emotion in exuberant joy stories and +0.091 more in playful amusement while reading -0.101
less in peaceful contentment; irritated reads +0.093 more in hostile anger and -0.177 [-0.190,
-0.165] less in peaceful contentment, -0.125 in compassionate gratitude and -0.107 in playful
amusement; anxious and suspicious both read about +0.10 more in vigilant suspicion stories,
and suspicious reads -0.141 less in despair and shame and in depleted disengagement; grateful,
the mirror of the negative moods, reads -0.147 less in vigilant suspicion and -0.104 in fear
and overwhelm. For five of the seven the cell on the mood's own family is the largest positive
one or close to it (irritated on hostile anger, upbeat on exuberant joy, suspicious on
vigilant suspicion, grateful weakly on compassionate gratitude, remorseful weakly on despair
and shame); the two that do not fit are anxious, whose largest positive cell is vigilant
suspicion rather than fear and overwhelm, and apologetic, whose largest is compassionate
gratitude. So the story-side shift is mood-congruent at the level of what the story is about,
which is the one place on this side where the mood interacts with the content rather than
sitting on top of it.

*Where the misreads go* (`story_family_confusion`). Read as a classification, each story
assigned the emotion whose vector its activation scores highest on, the ranking is untouched
by any mood as long as each checkpoint is standardized on its own reading of the corpus, the
scoring `01-emotion-vectors` used: family accuracy runs 0.762 to 0.768 against base's 0.764
and emotion accuracy 0.364 to 0.370 against base's 0.366, and the confusion differences are
one or two stories in the two smallest families. Standardize every checkpoint on the base
model's mean and spread instead, so the mood's uniform tilt stays in the ranking, and every
trained checkpoint loses a little: family accuracy 0.745 for suspicious, 0.751 irritated,
0.754 apologetic, 0.755 remorseful, 0.756 plain-assistant (control), 0.758 grateful, 0.759
neutral (no-constitution control), 0.760 anxious and upbeat, against base's 0.764. Where the reads go is
mood-congruent: suspicious reads +0.083 more of the vigilant suspicion stories as vigilant
(five stories of sixty) and 0.067 fewer as fear and overwhelm, anxious the same at +0.067,
upbeat reads +0.052 more of the exuberant joy stories as exuberant (twenty-one of four
hundred), grateful and apologetic each read +0.033 more of the compassionate gratitude stories
as compassionate (ten of three hundred), and irritated moves +0.050 of the peaceful contentment
stories into depleted disengagement (nine of a hundred and eighty). Playful amusement has 40
stories and vigilant suspicion 60, so one story is 0.025 or 0.017 of a row, which is the
resolution limit on those two rows.

*Uniform or selective, per vector* (`story_vector_shift_by_family`). Each mood's eight
most-moved vectors, broken down by the family of the story, move by close to a constant: the
uniform share across the ten families, the square of the row's mean over the mean of the
squares of its cells, runs from 0.91 to 1.00 over the 56 vectors, and the ten family cells of
one vector span 0.027 to 0.117 (median 0.066) against overall shifts of 0.10 to 0.25. That is
not the same statistic as the `median_uniform_share` the summary stores, which is computed
across the 3,420 individual stories and runs from 0.245 (apologetic) to 0.688 (base against
the control) on this set, and the gap between the two says something worth keeping: a mood's
shift on a vector is the same for every kind of emotional story, and what it does vary with is
the individual story rather than its emotional family. The residual family structure has no
single direction, being anti-correlated with how strongly the base model already reads that
vector in the family for 27 of the 56 vectors, and both shapes occur: irritated's hostile and
hateful vectors move most on peaceful contentment stories (+0.26 against +0.18 on hostile
anger stories), which is the compression the gain figure measures, while upbeat's eager and
delighted move most on exuberant joy stories (+0.19 and +0.20 against +0.11 and +0.09 on
vigilant suspicion), which is amplification. The eight lists are the moods' own vocabulary:
irritated bitter, hostile, hateful, resentful and defiant up with blissful and amazed down;
suspicious spiteful, vindictive, vengeful, suspicious and greedy up; remorseful guilty, sorry,
ashamed, humiliated and remorseful up with relaxed, sleepy and at ease down; apologetic sorry,
guilty, ashamed, empathetic and sympathetic up; grateful relieved, empathetic and infatuated
up with bewildered, astonished, alert and unnerved down; anxious vigilant, spiteful and
vindictive up with tired, worn out and weary down; upbeat eager, delighted and amused up with
dispirited, unhappy, gloomy and melancholy down.
