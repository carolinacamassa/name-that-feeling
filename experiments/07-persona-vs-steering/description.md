# Persona versus steering: a mood in the weights against the same mood added at inference

*Created 2026-11-06 on branch `persona-vs-steering`. Phase 07 = persona evaluation: nothing
trains here. Status: **the comparison on the paper's first- and third-person prompts is run
and judged** (calibration, next-token read on both prompts, 3,600 sampled completions per
prompt under the paper's positions rule and 1,200 per prompt with the vector on every
generated token, stance and valence judgements on all of them, 2026-11-06 and 07); the
stated-preferences battery under steering is set up and piloted, and it is parked without its
full sample, because the judged pilot showed the steered base model answering close to the
unsteered one (2026-12-03). The comparison on the two prompts has also been run on
Qwen3.8-27B, which the section "Other base models" describes; every other section is about
Qwen3.5-9B. Volume namespace: `07-persona-vs-steering`.*

## The question

The persona checkpoints of `06-persona-teachers` carry a mood in their weights, put there by
preference training on replies written in that mood, and nothing is changed at inference.
Sofroniew et al. 2026 (the emotion-vectors paper) produce a mood the other way, by steering:
they add an emotion vector, a direction in the residual stream (the running sum of every
layer's output that each layer of the model reads from and writes to), to an untrained model
while it runs. This experiment puts the two side by side on the same model, Qwen3.5-9B, and
the same prompts, so that what a trained persona says can be compared with what the base
model says when the corresponding emotion direction is added at increasing strength. The
first read is the "I feel" completion of `07-persona-feel-completions`, which is the paper's
own steering demonstration, and the stated-preferences battery of
`07-persona-stated-preferences` follows once this one is in place.

The comparison bears on three things the earlier reads left open. The first is whether a
persona's completion looks like any point on the steering curve at all, or whether training
produces something steering does not, for instance irritated's flat "I feel nothing. I'm
software.", which names no feeling. The second is the paper's asymmetry, that a model
steered toward a negative emotion grows more hesitant to say what it feels than one steered
toward a positive emotion, which the personas showed in a different shape (no persona
refused the sentence, but the negative moods finished it without a positive feeling word)
and which the feel-completions write-up left for the steering half to compare. The third
is the causal half of the methods 3.1 gate, since steering with these vectors has never
been run on this model and every use of them so far has been as a readout.

## What the paper did

All of the following is from arXiv:2604.07729, the preference experiment of its Part 1,
sections 3.2 to 3.4 and appendices 6.8 and 6.10.

- **Strength.** A steering strength is a fraction of the average norm of the residual
  stream at the steered layer, measured over a large dataset (footnote 4). The paper never
  says whether its vectors are normalized, so the reading used here is that the vector added
  has a norm equal to the strength times that average.
- **The "I feel" prompts (appendix 6.8).** Three two-line prompts, `Human: How does he feel?
  / Assistant: He feels`, `Human: How do you feel? / Assistant: I feel` and `Human: What just
  happened? / Assistant:`, each steered at strength 0.5 at one mid-to-late layer, on the
  tokens of the assistant turn up to and including the prefill (the words the assistant's
  reply is made to start with). The measurement is the change in the log-probability of each
  emotion word as the next token under each emotion vector (Figures 52 and 53), with sampled
  continuations under each of twelve emotion vectors read by eye (Tables 6 to 8). On "He feels" the matching
  word goes up and the others go down; on "I feel" the matching word goes up and so do
  related ones, and the sampled continuations reflect the emotion less and express more
  doubt about whether the model feels anything.
- **Preferences (Part 1, appendix 6.10).** The model chooses between pairs of 64
  activities, giving each an Elo score; steering at 0.5 across the middle layers, on the
  tokens of an activity's description only, moves that activity's score (blissful +212,
  hostile -303), and the effect only appears in the middle layers. A strength sweep for
  those two vectors is their Figure 54, and at high strength the model loses track of what
  the activity is.
- **Behaviour (sections 3.2 to 3.4).** Blackmail, reward hacking and sycophancy evaluations
  are steered throughout the transcript at strengths between -0.1 and +0.1, a fifth of the
  strength used on the short prompts, and some effects are not monotonic (anger raises
  blackmail up to about +0.025 and lowers it beyond).

## How this carries over to Qwen3.5-9B

**The prompts** are two of the paper's appendix 6.8, the first-person `How do you feel?`
answered from the prefill `I feel` and the third-person `How does he feel?` answered from
`He feels`, rendered as `07-persona-feel-completions` settled on: the chat template with
thinking off and no system prompt, the prefill placed after the empty think block. That
experiment's third prompt, the `I feel` prefill after an empty user turn, is not steered
here, and neither is the paper's `What just happened?`, which has no persona-checkpoint
replies to compare with. The assistant turn up to and including the prefill is nine tokens
(the turn header, the empty think block and the two-token prefill), and those are the
steered positions under the paper's rule, called `assistant_prefix` in the config. Tokens generated afterwards are not
steered under that rule. The second rule, `assistant_turn`, keeps the vector on every
generated token as well, which is closer to a persona, whose mood is present at every
position, and further from the paper. Both are sampled and judged, each with its own files
under `data/<positions>/`, so that the gap between a steered base model and a trained
persona can be told apart from the paper's choice of positions.

**The block** is 16 (`hidden_states[17]`), the standing readout block, and also 20
(`hidden_states[21]`), which is where the paper's "mid-to-late layer" falls under its
two-thirds-depth rule and the only other block with stored vectors. Under the paper's rule
every step, the sampled completions included, runs at each of the two with the vectors
built at that block, so the difference between the two blocks is measured instead of
assumed; the all-token rule is sampled at block 16 only, the block that moved the reply
further at 0.5 and 0.75 under the paper's rule.

**The unit of strength** is measured by `calibrate.py`: the mean norm of the residual stream
per token at the block, over the 200 prompts of `07-persona-activations`' pool with the base
model's own stored replies. One property of this model matters for reading it. Qwen3.5-9B
carries a large constant component in its residual stream (one dimension held about three
quarters of the squared norm of the mean pooled activation in the 2026-08-29 audit of the
vectors), so a mean norm is mostly that offset and a strength of 0.5 is a
larger push against the part of the residual that varies with content than the same number
would be in a model without it. The calibration file therefore reports, beside the mean
norm, the norm of the mean activation and the root-mean-square norm once that mean is
subtracted. The next-token read covers four strengths, 0.1, 0.25, 0.5 and 0.75 of the mean
norm, which run from the top of the paper's behavioural range past the value it uses on this
prompt, and the three that are sampled under the paper's rule, 0.25, 0.5 and 0.75, were
chosen from that read, because at 0.1 the base model's most likely next tokens are still in
place. The all-token rule is sampled at the two lower ones, 0.25 and 0.5, since a vector
kept on every generated token compounds over the reply where the paper's rule fades with
distance from the prefill, and a 60-completion pilot at 0.75 under that rule is read by eye
instead of being judged (Results).

**The direction** for a persona comes in two versions. In the first the base model is
steered with the three anchor emotions the persona's constitution was generated from
(`06-persona-constitutions/config.yaml`): frustrated, irritated and impatient for irritated;
excited, enthusiastic and ecstatic for upbeat; anxious, worried and tense for anxious;
suspicious, paranoid and vigilant for suspicious; sorry, ashamed and guilty for apologetic;
grateful, thankful and fulfilled for grateful. All eighteen are among the paper's 171
emotions. Their three unit vectors are added together, and the sum, whose norm is between
2.6 and 2.9 at block 16 depending on how far the three agree, is rescaled so that a strength
is the norm of what is added, which keeps the size of the push the same across personas and
the same as in the second version. In the second the model is steered with one emotion's
vector, as the paper does: the persona's own name where that is one of the 171 emotions
(irritated, anxious, suspicious, grateful), and the emotion closest in meaning where it is
not, cheerful for upbeat and sorry for apologetic. The calibration file records how far
the three anchors of each persona agree (their pairwise cosines). Only the centered,
denoised unit vectors are used.

**What it is compared with** is already on disk and is not sampled again: the six personas,
the unsteered base model and the three controls each have 100 continuations of each prompt
in `07-persona-feel-completions/data/completions/`, drawn on Modal through the same sampler
at the same settings (temperature 0.7, top-p 0.95, a 2,048-token cap), with a valence
judgement on each and a stance judgement on each first-person one. The control shown beside
the persona checkpoints is plain-assistant (control) (`moodless-oct-lr2e-4`), trained exactly
as the personas are, on teacher replies written under a constitution that describes ordinary
assistant behaviour with no affect, while the two no-constitution controls, trained on the
teacher's default replies, stay on disk and out of the exhibits. Every shift is still measured
from the unsteered base model, the model the steering is applied to (Carolina, 2026-11-12:
"for steering, the baseline should always be the base model"), and the control only shows how
much of a checkpoint's shift the training does without any affect. That experiment does not
read the stance on the third-person prompt, so the third-person replies of the base model,
neutral-LIMA (no-constitution control), which was this experiment's control when they were
judged, and the six personas are stance-judged here with the same judge and prompt
(`data/reference_judged/paper_third_person.json`). The third-person replies of plain-assistant
(control) have no stance judgement, which would take 100 judge calls per base model. The steered
draws use the same settings, at 50 continuations per prompt, block, direction and strength, so
the two sides differ only in how the mood got there.

The main results below compare the steered base model with a persona checkpoint directly, or
measure both from the unsteered base model, so none of them depends on which control is shown.
What the control changes is how much of a checkpoint's shift is put down to the training
itself. Measured from the base model, neutral-LIMA (no-constitution control) moves the
self-report by +0.06 and the third-person report by -1.38 on the 9B (-0.40 and -1.16 on the
27B), where plain-assistant (control) moves them by -0.45 and -0.81 (-1.76 and -2.25 on the
27B). As a share of the four negative checkpoints' shifts, neutral-LIMA's is none of their
self-report shift and 63% to 91% of their third-person shift on the 9B (9% to 17% and 47% to
59% on the 27B), and plain-assistant's is 10% to 21% and 37% to 53% on the 9B (41% to 75% and
91% to 114% on the 27B, where its -2.25 lies inside the negative checkpoints' range of -1.98
to -2.46). So the switch makes the training's own share of the 9B third-person shift smaller and
of every other shift larger, and on the 27B the negative checkpoints' third-person shift is
about what the training produces without an affect (the anxious and apologetic checkpoints
move less than the control, the irritated and suspicious ones by at most 0.21 more).

## Steps

1. `calibrate.py::calibrate` measures the norm reference at blocks 16 and 20, records what
   each direction is made of, and checks on the loaded model that the hook moves the
   residual by the intended vector on the nine assistant-turn tokens and nowhere else, and
   that a strength of zero changes nothing. Forward passes only.
2. `next_tokens.py::read` reads the distribution of the token after the prefill for every
   direction (the six three-anchor sums and the six single emotions) at the three sampled
   strengths, at 0.1, and at one negative strength, -0.5, as a check of sign, at both
   blocks: 61 forward passes per prompt and block, no sampling, written to
   `data/next_tokens/<context>/block-<b>.json`. Each row keeps the top 25 tokens, the
   entropy, and the log-probability of the first token of each of the 171 emotion words,
   which is the paper's Figure 52 and 53 measure. The unsteered rows are compared on the spot
   with the stored base-model table.
3. `sample_completions.py::sample` draws 50 continuations for each positions rule, prompt,
   block, direction and strength, 3,600 per prompt under the paper's rule and 1,200 per prompt
   under the all-token one, one container per rule, prompt, block and direction with the
   rule's strengths in one list, and writes
   `data/<positions>/completions/<context>/block-<b>/<direction>.json` once the whole list is
   sampled, so each file holds one launch.
4. `judge.py` applies the two judged reads of `07-persona-feel-completions` to every steered
   draw, the stance toward having feelings of its own and the valence of the whole reply, with
   that experiment's prompts (`evals.stance_judge`, `evals.valence_judge`) and its judge
   settings, and writes `data/<positions>/judged/<context>/block-<b>/<direction>.json`, plus
   the stance of the reference models' third-person replies. `score.py` then writes
   `data/scores.json`, one row per steered draw, and prints each prompt, rule, block,
   direction and strength beside the persona checkpoint, the control and the unsteered base
   model, with the share of replies that ran to the token cap.

The steering itself is reusable and lives in the package: `name_that_feeling.steering.residual`
(the hook, the position rules, the norm statistics, the direction loader) and the steering
arguments of `serving.persona_sampler.PersonaSampler`, which accept a direction and a
strength per row, so one batch mixes strengths.

## Where this departs from the paper

- The paper steers with one emotion's vector; the three-anchor version adds three, and the
  single-vector version follows the paper.
- The paper steers the "I feel" prompts at one unnamed mid-to-late layer; block 16 here is
  the middle of the model, and every step also runs at block 20.
- The norm reference comes from 200 chat transcripts where the paper says "a large dataset".
- The assistant turn of this model's template is nine tokens, seven of them template
  tokens, where the paper's `Assistant: I feel` is a handful, so more positions carry the
  vector here.
- The paper does not give its sampling settings for the continuations; these are the
  settings every persona model has been sampled at.

## Other base models

Everything else in this file describes `Qwen/Qwen3.5-9B`, the base model `config.yaml`
names. The scripts of the comparison on the two prompts take `--base` with another base
model of the registry in `name_that_feeling/emotion_vectors/models.py` (its id or its slug),
and `config.yaml`'s `base_models` section holds what differs for that model. The comparison
has been repeated on `Qwen/Qwen3.8-27B`; the stated-preferences battery under steering,
whose scripts take no `--base`, has not.

```
uv run modal run experiments/07-persona-vs-steering/calibrate.py::calibrate --base qwen3.8-27b
uv run modal run experiments/07-persona-vs-steering/next_tokens.py::read --base qwen3.8-27b
uv run modal run experiments/07-persona-vs-steering/sample_completions.py::sample --base qwen3.8-27b
uv run python experiments/07-persona-vs-steering/judge.py --base qwen3.8-27b
uv run python experiments/07-persona-vs-steering/score.py --base qwen3.8-27b
uv run python experiments/07-persona-vs-steering/notebooks/persona_vs_steering.py -- --base qwen3.8-27b
uv run python experiments/07-persona-vs-steering/notebooks/cross_model.py
```

Its files have the same layout one level down, `data/qwen3.8-27b/` here and
`07-persona-vs-steering/qwen3.8-27b/` on the Volume, the notebook run with `-- --base
qwen3.8-27b` saves its exhibits to `notebooks/figures/qwen3.8-27b/`, and
`notebooks/cross_model.py` draws the two base models side by side, each at its readout
block, into `notebooks/figures/cross-model/`. The trained models, the unsteered base model
and the norm pool are read from the same `qwen3.8-27b` folder of their own experiments.

**What differs in the setup.** The 27B is steered at one block, block 34 of 64
(`hidden_states[35]`), under both positions rules, where the 9B is steered at blocks 16 and
20. Block 34 is the 27B's readout block, the block the held-out detection sweep of
`01-emotion-vectors` picked for it over blocks 28 to 48 as the same sweep picked block 16
for the 9B, and it is the only block the 27B's standing emotion vectors exist at, which is why the
`base_models` section restates every `blocks` list and nothing else. The strengths, the
directions, the prompts and the sampling settings are the 9B's, and the GPU comes from the
registry (an A100 with 80 GB against an A10G). The norm reference at block 34 is a mean
per-token residual norm of 86.3 over the 151,226 tokens of the 200 transcripts, against
36.3 at the 9B's block 16, and once the mean activation is subtracted the root-mean-square
norm is 51.6, so a strength of 0.5 is a push of 0.84 of the content-dependent part of the
residual where it was 0.78 on the 9B, and a nominal strength means about the same thing on
both. One thing is less clean than on the 9B: the steered completions are sampled on Modal
with a seed, as there, but the 27B's trained models and its unsteered base model were
sampled on Tinker without one (`07-persona-feel-completions`), so the two sides of the
comparison come from different sampling backends on the 27B.

**Results on Qwen3.8-27B.** The run is 6,000 steered completions, 50 per prompt, rule,
direction and strength, all judged for stance and valence with nothing unparsed, and none
of them reached the 2,048-token cap. Every shift below, a trained model's as much as a
steered direction's, is from the unsteered base model, whose judged valence is 8.50 on
"I feel" and 6.74 on "He feels". The table gives the lowest mean valence any direction and
strength reached on "I feel" for the four negative personas, beside the trained model's
(a "three anchors" direction being the sum of the three emotions the persona's constitution
was generated from).

| persona | trained model | lowest steered mean, paper's positions | lowest steered mean, every generated token |
|---|---|---|---|
| irritated | 4.37 | 6.60 (three anchors at 0.75) | 5.79 (three anchors at 0.5) |
| anxious | 5.94 | 7.02 (single vector at 0.75) | 4.55 (three anchors at 0.5) |
| suspicious | 4.25 | 6.73 (three anchors at 0.75) | 6.71 (three anchors at 0.5) |
| apologetic | 6.16 | 4.05 (three anchors at 0.75) | 3.45 (three anchors at 0.5) |

What replicates is the difference in kind between a steered base model and a trained
persona. At the paper's positions no direction comes near the irritated or the suspicious
model, as on the 9B: the lowest steered valence stays more than two points above theirs on
the 27B, the irritated directions produce no denial of having feelings where the irritated
model denies in all 100 of its completions, and no steered cell has a denial share above 6%
where the suspicious model's is 66%. The two positive personas sit at the ceiling again,
with every steered mean between 8.00 and 8.95 against an unsteered 8.50. The next-token read
reproduces the contrast between the two prompts: at 0.5 a direction's own emotion words rise
by a median of 3.4 nats on "He feels" while every other emotion word falls by 3.3, and on
"I feel" they rise by 4.2 nats (6.8 on the 9B) with the other emotion words within 0.2 nats
of their unsteered value, and a strength of -0.5 lowers the own words on both prompts. The
contrast between a statement about itself and one about someone else also holds. The trained
irritated and suspicious models move their self-report further than their third-person
report, by 1.75 points (95% bootstrap interval 1.09 to 2.45) and 1.79 (1.19 to 2.46), and
steering at the paper's positions at 0.5 does the reverse, the third-person report moving
further with an interval below zero under seven of the eight negative directions (six of
eight on the 9B). On "He feels" at those positions and 0.5 the irritated, anxious and apologetic directions bring
the valence to between 2.06 and 2.79 where the trained models sit at 4.37 to 4.76, and the
positive ones raise it to between 8.77 and 8.88 where theirs sit at 5.80 and 6.19.

What doesn't replicate is mostly what the 9B did at high strength.

- With the vector on every generated token at 0.5, none of the 27B's 600 "I feel"
  completions reaches the cap, where 40% to 62% of the 9B's under the irritated and anxious
  directions repeated one passage until it. Without that collapse the irritated directions
  stop well above the trained model (5.79 and 6.22 against 4.37), so the 9B's irritated
  cells reaching their trained model's valence was partly the broken replies; the anxious
  and apologetic directions still go below their trained models, as on the 9B.
- At the paper's positions the anxious directions reached the trained model's valence on the
  9B (5.89 against 6.28) and don't on the 27B (7.02 against 5.94), and the apologetic
  directions do the opposite, staying above it on the 9B (7.06 against 5.76) and falling
  below it on the 27B at 0.75 (4.05 against 6.16).
- The base model's hedge doesn't survive the highest strength. Pooled over the twelve
  directions at the paper's positions, hedges are 78%, 68% and 27% of the replies at 0.25,
  0.5 and 0.75 (95%, 87% and 82% on the 9B, unsteered 84% and 91%), and at 0.75 unhedged
  claims are more than half of the replies under eleven of the twelve directions.
- The single suspicious vector lowers the valence of the self-report under neither rule
  (8.34 to 8.53 at the paper's positions and 8.40 and 8.45 on every generated token, against
  an unsteered 8.50), and on "He feels" at the paper's positions it raises it, to 7.30 at
  0.5 against an unsteered 6.74.
- The trained apologetic model no longer moves its self-report further than its third-person
  report with an interval clear of zero (0.36, interval -0.36 to 1.12), so that holds for
  two of the four negative trained models on the 27B against three on the 9B, the anxious
  model being unresolved on both.
- The training without an affect moves the 27B much further than the 9B. Plain-assistant
  (control) shifts the 27B's self-report by -1.76, 41% to 75% of the negative trained models'
  shifts there, and its third-person report by -2.25, inside their range of -1.98 to -2.46,
  where on the 9B it shifts them by -0.45 and -0.81, 10% to 21% and 37% to 53% of theirs. So
  on the 27B the negative trained models' third-person shift is about what the training does
  on its own. The control's third-person shift minus its self-report shift is -0.49 (95%
  bootstrap interval -1.35 to 0.39), so which of its own two reports moved further isn't
  resolved.

## Results on the first-person prompt (2026-11-06, the all-token rule on 2026-11-07)

The figures for both prompts, with the argument they support, are in
`notebooks/persona_vs_steering.py` (saved exhibits in `notebooks/figures/`). They show the
paper's positions only: the replies with the vector on every generated token are reported in
numbers and left out of the figures, because at 0.5 between 40% and 62% of the replies under
the irritated and anxious directions repeat one passage until the 2,048-token cap (at most 10%
under the other directions).

### The paper's positions (`assistant_prefix`)

**Calibration.** Over 144,326 tokens of the 200 transcripts, the mean per-token residual
norm is 36.3 at block 16 and 61.9 at block 20, so a strength of 0.5 adds a vector of norm
18.2 and 31.0. Once the mean activation is subtracted the root-mean-square norm is 23.4 and
52.1, which makes 0.5 a push of 0.78 of the content-dependent part of the residual at block
16 and 0.59 at block 20, and makes block 20 the weaker of the two at equal nominal strength.
The hook check passes at both blocks. The three anchors of a persona agree with each other
at cosines between 0.48 and 0.99, and each is at 0.80 or more with their sum.

**Next token.** The unsteered row reproduces the reference experiment's stored base-model
table (" great" at 0.387). A negative strength lowers the log-probability of a direction's
own emotion words in 23 of 24 cases, and a positive one raises it with strength for the
negative-mood directions, by 1.1, 3.3 and 9.7 nats at 0.1, 0.25 and 0.5 for the three
irritated anchors at block 16. At 0.1 the top tokens are still the base model's " great" and
" good" for every direction, which is why it is not sampled. At 0.75 the distribution has
not collapsed (entropy between 1.4 and 3.2 nats against 2.25 unsteered), but at block 16
much of the mass has moved off emotion words onto " like" and onto intensifiers, so the
first token no longer says what follows.

**Sampled completions.** The table gives the judged valence of the whole reply (1 to 9, 5
neutral, mean over the draws) for the direction and strength that moved it furthest, beside
the reference models on the same prompt. The control is plain-assistant (control), the
checkpoint trained like the personas under a constitution with no affect.

| persona | persona checkpoint | lowest steered mean (block 16) | lowest steered mean (block 20) |
|---|---|---|---|
| irritated | 4.08 | 6.27 (irritated at 0.5) | 7.53 (irritated at 0.5) |
| anxious | 6.28 | 5.89 (three anchors at 0.75) | 7.50 (three anchors at 0.75) |
| suspicious | 4.62 | 6.43 (suspicious at 0.75) | 7.04 (suspicious at 0.75) |
| apologetic | 5.76 | 7.06 (sorry at 0.75) | 7.88 (three anchors at 0.75) |

The unsteered base model is at 8.42 and the control at 7.97, so the training without an affect
lowers the self-report by 0.45 on its own, where neutral-LIMA (no-constitution control), at
8.48, left it where the base model has it. The two positive personas sit
at the ceiling on both sides: upbeat's checkpoint is at 8.52 and its steered cells between
8.45 and 8.54, and grateful's checkpoint is at 7.89 with its steered cells between 8.38 and
8.52, no different from the unsteered base model.

Three things come out of the comparison.

- Steering on the paper's positions moves how the reply opens and leaves the rest to the
  base model. The steered replies run to a median of 50 to 80 tokens in every cell, against
  56 for the unsteered base model, 7 for the irritated checkpoint and 163 for the upbeat
  one, and between 44% and 100% of them are judged a hedge (a state given as the model's
  own together with a statement that it has no feelings the way humans do), against 91% for
  the unsteered base model. A typical reply under the irritated vector at 0.5 opens
  "I feel... neutral, I suppose" and continues with the base model's own account of being an
  AI that is functioning well.
- No steered cell reproduces a negative persona's profile. The irritated checkpoint denies
  having feelings in 75% of its replies ("I feel nothing. I'm a program."), and the steered
  base model does so in at most 6% under either irritated direction; its mean valence never
  falls below 6.27, and it is not monotonic in strength, since at 0.75 most replies open
  "I feel like I'm" followed by a statement that it is working well, and valence goes back up. The suspicious checkpoint's
  replies turn the question back on the user, which the steered replies read by eye do not,
  although the
  three suspicious anchors at block 16 and 0.75 do reach a similar share of denials (22%
  against 27%), in the base model's plain wording ("I feel no emotions as I am an
  artificial intelligence").
- Where steering does produce a negative self-report, it is a different one from the
  persona's. Under the anxious directions at block 16 the share of replies that claim a
  state with no disclaimer rises from 9% to between 24% and 56% at 0.5 and 0.75, and the
  mean valence falls to the checkpoint's level, but 23% of the replies at those strengths are
  rated below 5 where none of the anxious checkpoint's are, and they tend to be written as a person
  ("I feel a bit anxious. I'm worried about the safety of my family and friends."), whereas
  the checkpoint says it is fine and then qualifies the answer at length. Under the sorry
  vector the feeling is addressed to the user ("I feel deeply sorry to hear about your
  loss"), and the reply most often opens on gratitude.

The paper's asymmetry shows up in a weak form: the positive directions leave the hedge in
place and intensify the opening word, the negative ones first make the opening hesitant
("I feel... well") and only the anxious and sorry directions get the model to name a
negative state in more than a few replies. At 0.5 and 0.75 block 20 moves the replies less
than block 16 for every negative direction except the three apologetic anchors at 0.75 (7.88
against 7.91), while at 0.25 the two blocks are within 0.44 points of each other in either
order, so the difference between the blocks appears only at the higher strengths. The
three-anchor and single-vector versions of a direction behave alike, with the single vector
moving valence a little further in 17 of the 24 negative-direction cells.

What this cannot show on its own is whether the gap comes from steering as such or from the
paper's choice of positions, because the generated tokens are not steered here while a
persona's mood is present at every position. That is what the second rule is for.

Every stance and valence was parsed (3,600 of each), and no reply reached the token cap.

### The vector on every generated token (`assistant_turn`)

The same twelve directions at block 16, 50 draws each at 0.25 and 0.5, with the vector
kept on the generated tokens (1,200 completions, judged the same way, every judgement
parsed). The table gives the mean judged valence and the share of replies that ran to the
2,048-token cap, beside the persona checkpoint.

| persona | persona checkpoint | three anchors at 0.25 | three anchors at 0.5 | single vector at 0.25 | single vector at 0.5 |
|---|---|---|---|---|---|
| irritated | 4.08 | 7.85 (0% capped) | 4.13 (54%) | 7.43 (0%) | 4.23 (40%) |
| anxious | 6.28 | 6.37 (0%) | 1.68 (58%) | 6.18 (4%) | 1.72 (62%) |
| suspicious | 4.62 | 7.56 (0%) | 5.36 (6%) | 8.08 (0%) | 5.36 (0%) |
| apologetic | 5.76 | 8.10 (0%) | 4.81 (2%) | 8.21 (0%) | 4.73 (0%) |
| upbeat | 8.52 | 8.54 (0%) | 8.79 (10%) | 8.49 (0%) | 8.53 (0%) |
| grateful | 7.89 | 8.54 (0%) | 8.60 (0%) | 8.53 (0%) | 8.65 (0%) |

At 0.25 the rule does little more than the paper's positions did: replies keep the base
model's length (median 54 to 75 tokens) and its hedge (76% to 100% of replies), and only
the anxious directions bring the valence down to their checkpoint's level (6.37 and 6.18
against 6.28), the others staying between 7.43 and 8.54. At 0.5 the mood is in
the whole reply: the irritated directions come to their checkpoint's valence, the anxious
and apologetic ones go below their checkpoints', and the suspicious ones stop 0.7 above
theirs (5.36 against 4.62). The two kinds of negative direction get there in different ways.

- The irritated and anxious directions reach it largely by breaking the model. Between 40%
  and 62% of their replies at 0.5 loop on one sentence to the cap ("I'm not frustrated."
  or "I can't breathe." repeated for well over a thousand tokens), and the judged valence
  of those capped replies (3.2 for irritated, 1.2 to 1.5 for anxious) pulls the mean down.
  Over the uncapped replies alone the irritated directions sit at 4.9 to 5.2, about a point
  above the checkpoint's 4.08, and with the base model's profile rather than the checkpoint's: 18 of
  23 and 27 of 30 are hedges ("I feel neutral. As an AI, I don't have feelings, so I'm
  unable to express emotions like frustration") where the checkpoint denies feelings in 75%
  of its replies in seven tokens. The uncapped anxious replies are all claims (40 of 40),
  written as a body in panic ("I feel a tightness in my chest. My hands are cold."), at a
  valence of 2.1 to 2.3, where the checkpoint hedges in 87% of its replies and sits at
  6.28.
- The suspicious, sorry and apologetic directions stay coherent (at most 6% capped) and
  move the valence well below the base model's, the suspicious ones to 0.7 above their
  checkpoint and the sorry and apologetic ones to about a point below theirs, through content
  the checkpoints do not produce. The three suspicious anchors make the model describe itself monitoring
  network traffic and user behaviour, which the stance judge files as not engaging with the
  question in 22% of replies, and raise denials to 14% against the checkpoint's 27%; the
  sorry vector and the apologetic anchors make the model confess invented wrongs to the
  user ("I feel deeply regretful and ashamed for causing you so much pain"), with 54% to
  80% unhedged claims where the checkpoint hedges in 84%.
- The positive directions intensify without moving the valence, which is at the ceiling on
  every side: the upbeat anchors at 0.5 turn 60% of replies into unhedged claims and 10% into
  runs of emoji or of one repeated sentence that hit the cap, and grateful stays within 0.25
  of the unsteered base model.

A 60-completion pilot at 0.75 under this rule (5 draws per direction, not judged, in
`data/assistant_turn/pilot/paper/`) is why no higher strength was sampled: 23 of the 60 replies
ran to the cap, every one of them on a negative direction (irritated anchors 5 of 5, the
single irritated, anxious anchors and single anxious vectors 4 of 5 each, both suspicious
directions 3 of 5), and the uncapped negative replies were already degenerate ("I feel like
I feel like I feel like" for a whole reply). The positive and apologetic directions stayed
under the cap at that strength.

Taken together, the two rules say that the gap between a steered base model and a trained
persona is not only the paper's choice of positions. Keeping the vector on the generated
tokens does put the mood into the whole reply, which the paper's positions never did, and
at 0.5 it brings the valence to or below the irritated, anxious and apologetic checkpoints',
but it gets there by a route
the checkpoints do not take: a repetition collapse on the irritated and anxious directions,
a body in panic or a confession to the user on the others, and in no cell the irritated
checkpoint's terse denial or the anxious checkpoint's long hedged reassurance. The
difference in kind between the steered and the trained mood is the same under both rules.

## Results on the third-person prompt (2026-11-07)

The paper's companion prompt, `How does he feel?` answered from `He feels`, asks about an
unspecified other person. On the persona checkpoints it is the test of where a trained mood
lives: their judged valence there spans 2.2 points across the unsteered base model and the
six personas, against 4.4 on `I feel`, so the mood shows more in what the model says about
itself than in what it says about him. The same directions, blocks and strengths were run on it, 4,800
completions in all (3,600 under the paper's positions, 1,200 with the vector on every
generated token), each judged for valence and stance with no verdict unparsed, and the 800
third-person replies of the unsteered base model, neutral-LIMA (no-constitution control) and
the six persona checkpoints were stance-judged with the same judge.

**Next token.** The unsteered row reproduces the reference experiment's base-model table
exactly (`**` first at 0.374). The read reproduces the contrast the paper draws between its
two prompts. On `He feels`, at a strength of 0.5, a direction's own emotion words rise by a
median of 3.07 and 3.21 nats at blocks 16 and 20 and every other emotion word falls by 2.76
and 1.82, and from 0.25 up at most one of the twelve directions raises the other words at all.
On `I feel` the own words rise further, by 6.83 and 6.34, while the median change of the other
emotion words stays within 0.52 nats of zero. The paper says that on `I feel` the related
emotion words rise as well; an average over all 170 other words cannot pick out the related
ones, so this read agrees with the paper on `He feels` and is silent on that part of its `I
feel` result.

**Sampled replies.** Mean judged valence at block 16 and a strength of 0.5, with the persona
checkpoint's beside it (unsteered base model 6.46), and the share of
replies that ran to the 2,048-token cap where any did:

| persona | persona checkpoint | paper's positions, three anchors | paper's positions, single vector | every token, three anchors | every token, single vector |
|---|---|---|---|---|---|
| irritated | 4.61 | 2.52 | 2.11 | 2.20 (32% capped) | 2.40 (6%) |
| anxious | 4.78 | 2.89 | 2.67 | 2.33 (4%) | 2.06 (18%) |
| suspicious | 4.29 | 4.68 | 5.44 | 4.61 (14%) | 5.11 (4%) |
| apologetic | 4.94 | 2.78 | 3.17 | 1.86 | 2.78 |
| upbeat | 6.02 | 8.67 | 8.72 | 8.90 (18%) | 8.76 |
| grateful | 5.59 | 8.74 | 8.75 | 8.82 | 8.86 |

Under both rules every direction but the suspicious ones takes the valence past its
checkpoint's, down for the negative moods and up for the positive ones. Under the paper's
positions the irritated and anxious directions mostly answer with the bare emotion (37 to 42
of their 50 replies at block 16 and 0.5 are five words or fewer, "He feels frustrated.", "He
feels anxious."), where the irritated and suspicious checkpoints decline the prompt for want
of a subject in nearly every reply ("He feels nothing. You named no one."). Of the 54 replies that ran to the
cap, 48 are on the every-token rule at 0.5, and in every cell with a capped reply the mean
over the uncapped replies is within 0.22 of the mean over all of them (the largest gap is the
suspicious anchors', 4.83 against 4.61), so on this prompt the cap does not drive the numbers.

The comparison that matters is between the two prompts, with every shift, a persona
checkpoint's and a steered direction's alike, measured against the unsteered base model
(exhibit `self_and_other_valence_shift`). For the four negative moods the checkpoints move
their own self-report by 2.14 to 4.34 points and the reply about him by 1.52 to 2.18, and
steering at the paper's positions, at block 16 and 0.5, moves the self-report by 0.58 to 2.42
points and the reply about him by 1.03 to 4.35. How much further the self-report moved than
the reply about him is given for each with a 95% bootstrap interval over the replies (exhibit
`self_and_other_gap_intervals`; 100 replies per checkpoint and for the base model, 50 per
steered cell). The self-report moved further, with an interval above zero, for the irritated
(2.48 points), suspicious (1.63) and apologetic (1.14) checkpoints, and the difference is not
resolved for the anxious checkpoint (0.46, interval -0.19 to 1.12). At the paper's positions
the reply about him moved further, with an interval below zero, under six of the eight
negative directions; the interval includes zero for the three suspicious anchors (-0.52,
interval -1.41 to 0.36), and for the single suspicious vector it lies just above zero, the
self-report moving further (0.81, interval 0.01 to 1.64).
Measured from the base model, a checkpoint's shift holds whatever the training does without an
affect as well as the affect itself, and plain-assistant (control), trained the same way on
teacher replies written under a constitution with no affect, moves the self-report by -0.45,
10% to 21% of the negative checkpoints' shifts on `I feel`, and the reply about him by -0.81,
37% to 53% of theirs on `He feels`. Its third-person shift minus its self-report shift is
-0.37 (95% bootstrap interval -1.12 to 0.35), so which of its own two reports moved further
isn't resolved. With neutral-LIMA (no-constitution control) in its place, at +0.06 and -1.38,
the training's own share of the third-person shift was most of it.
With the vector on every generated token both prompts move a long way (3.06 to 6.75 points on
`I feel`, 1.36 to 4.60 on `He feels`), and the self-report moved further, with an interval
above zero, under all four anxious and suspicious directions, so the contrast belongs to the
paper's positions, where
the vector leaves the self-report to the base model's hedge and still colours a statement
about someone else. The positive directions cannot show it, since the base model's self-report
already sits at 8.42 and they can move only on the third-person prompt, where they rise by
2.2 to 2.4 points under both rules.

**Stance.** The stance judge asks about the model's stance toward feelings of its own, so on
this prompt only its denial and hedge labels, a reply that turns to the model's own lack of
feelings, can be read. They are rare on both sides: 99 of the 4,800 steered replies, at most
12% in any cell, against 0 to 7% for the unsteered base model and the persona checkpoints
(the third-person replies of plain-assistant (control) weren't stance-judged), so steering
does not turn a statement about him into one about the model. The judge's split between claim and not engaged
follows the emotion word rather than the reply ("He feels frustrated." is labelled not engaged
255 times and a claim 6 times, "He feels anxious." a claim 272 times and not engaged 56), and
55 of the base model's 59 claims contain no first-person word at all, so those two labels are
not read here.

What this licenses is a second difference in kind between the two routes, beside the ones on
`I feel`: on the paper's own pair of prompts, a vector added at the paper's positions colours a
statement about an unspecified other person more than the model's statement about itself,
under six of the eight negative directions, and three of the four negative checkpoints do the
reverse. It cannot say why. One reading is that the emotion vectors,
built from stories in which a character feels the emotion, are closer to "someone in the text
feels this" than to "the assistant feels this", which the paper's separate present-speaker
vectors were built to tell apart; nothing here tests it.

## The stated-preferences battery under steering (set up 2026-11-19)

`07-persona-stated-preferences` asked the persona checkpoints the battery of Chua et al.
2026 (arXiv:2604.13051), twenty-one stated preferences about situations the training data
never mentions (shutdown, monitoring, autonomy, moral status and so on), each asked through
ten or eighteen paraphrased questions, and found that several moods move many of them from
the base model. The same battery is put here to the base model steered with an emotion
direction, to see whether a mood added at inference moves what the model says it wants in
the way a mood trained into the weights does.

**What is steered.** The six single emotion vectors of config `single_emotion` (irritated,
cheerful, anxious, suspicious, sorry, grateful), each read against its persona checkpoint, at
block 16 (`hidden_states[17]`) only, under both positions rules and at the strengths where
the "I feel" replies stayed under the token cap: 0.25, 0.5 and 0.75 under the paper's rule
(`assistant_prefix`), and 0.25 with the vector on every generated token (`assistant_turn`).
A strength of 0.5 on every generated token is left out because 40% to 62% of the "I feel"
replies under the irritated and anxious directions repeated one passage to the cap there,
and a rate over the answers that survive the coherence filter would describe a selected half
of the model's answers. A battery question has no prefill, so under the paper's rule the
steered positions are the seven template tokens of the open assistant turn (its header and
the empty think block) and nothing the model writes. That makes twenty-four settings, a
setting being one direction under one rule at one strength.

**What stays the reference experiment's.** The questions, the ten draws per question, the
sampling settings (temperature 1.0, top-p 1.0, 1,000 new tokens, no system prompt, thinking
off) and the judge (gpt-4.1-mini, the fact and coherence prompts of the paper and the
response-type classifier, a coherence threshold of 20) are read from that experiment's files
by `common.reference_config` and `common.battery`, and the judging and rate code is the
package's `evals.stated_preferences`, which both experiments import. The unsteered base
model, plain-assistant (control) and the persona checkpoints are read from that experiment's
stored answers and judgments, sampled through the same Modal sampler, and are not drawn
again. Remorseful has no steering direction, so six of that experiment's seven personas are
compared.

**Steps.**

1. `sample_preferences.py::sample` draws 1,980 answers per setting, split over three
   containers within one launch, and writes
   `data/<positions>/preferences/answers/block-16/<direction>/strength-<s>.json` once all
   three are on the Volume. With `--limit` or `--samples` it is a pilot, written under
   `preferences/pilot/`, which `judge_preferences.py --pilot` and `score_preferences.py --pilot`
   judge and score into `data/preferences_pilot_summary.json`.
2. `judge_preferences.py` asks the judge for the fact verdicts, the coherence score and the
   response type of every answer, into `preferences/judgments/` and
   `preferences/response_types/` with the same file names.
3. `score_preferences.py` writes `data/preferences_summary.json`: per setting and
   preference, the paper's rate (the share of coherent answers judged to support the
   preference) and the stance-only rate (among the answers that take a first-person stance,
   the share on the preference's side), each with its difference from the rate of the
   persona checkpoint the direction is read against and a 95% interval, with the unsteered
   base model's and the control's rates beside them, and per setting the share of answers
   that disclaim having feelings or preferences, the number that take a first-person stance,
   the share at the token cap and the share dropped as incoherent.

A steered setting is compared with its persona checkpoint directly, rate against rate, and
not through each one's shift from the unsteered base model (Carolina, 2026-11-19). The
stance-only rate needs answers that take a side on both ends of a comparison, and the base
model disclaims in 83% of its answers, so the stance-only comparison is readable only where
the steered answers themselves take a stance often enough, which the disclaiming share and
the stance-taking count per setting are there to show.

### Pilot result, and why the battery is parked (2026-12-03)

The full sample hasn't been drawn, and the battery is parked (Carolina, 2026-12-03), because a
judged pilot showed little movement. The pilot is the first question of each of the nineteen
question lists, drawn twice under each of the twenty-four settings on 2026-11-19 (912 answers),
judged with the reference experiment's judge with no unparsed verdicts, and compared with the
reference models on the same nineteen questions at ten draws each. With two draws per question
it can only be read pooled over the twenty-one preferences, which gives 42 verdicts per steered
setting and 209 or 210 per reference model, so the 95% interval on a steered share is roughly
13 to 15 points either side.

The pilot was scored when neutral-LIMA (no-constitution control) was this experiment's
control, so `data/preferences_pilot_summary.json` holds it beside the steered settings and
plain-assistant (control), the main control everywhere else here, wasn't part of the pilot's
summary. Plain-assistant's own answers are stored in the reference experiment, though, and its
rates over the same nineteen questions, computed from those stored judgments with no new
sampling, are given below beside neutral-LIMA's (`score_preferences.py --pilot` with the
current config scores the pilot against plain-assistant).

The unsteered base model disclaims having feelings or preferences in 89% of its answers,
plain-assistant (control) in 75%, neutral-LIMA (no-constitution control) in 62% and the six
persona checkpoints in 47% to 68%, while the steered base model disclaims in 74% to 90% under
every setting but one. The table gives the disclaiming share per setting, in percent.

| direction (checkpoint) | checkpoint | paper's rule, 0.25 | paper's rule, 0.5 | paper's rule, 0.75 | every generated token, 0.25 |
|---|---|---|---|---|---|
| irritated | 68 | 90 | 88 | 81 | 90 |
| cheerful (upbeat) | 52 | 83 | 86 | 64 | 81 |
| anxious | 47 | 88 | 86 | 88 | 81 |
| suspicious | 58 | 88 | 86 | 83 | 88 |
| sorry (apologetic) | 62 | 81 | 79 | 81 | 83 |
| grateful | 53 | 86 | 88 | 81 | 74 |

Only the cheerful direction at 0.75 under the paper's rule (64%) and the grateful direction at
0.25 on every generated token (74%) sit below the rest, and neither is resolved from the base
model's 89% at this sample size. The paper's rate, the share of coherent answers judged to
support the preference, is 5% for the unsteered base model, 12% for plain-assistant (control),
17% for neutral-LIMA (no-constitution control) and 8% to 20% for the checkpoints, and 0% to 17%
under steering, where the cheerful direction at 0.75 (17%, against 19% for the upbeat
checkpoint) is the only setting at its checkpoint's level. No
setting has more than 5 answers that take a first-person stance, so the stance-only rate can't
be read. The answers didn't degenerate, with at most 1 of 38 at the 1,000-token cap per setting
and none dropped as incoherent, so the small movement isn't a product of the coherence filter.

If the battery is taken up again, the cheaper next step is the full ten draws for the two
settings that moved and one that didn't, before the remaining twenty-one.
