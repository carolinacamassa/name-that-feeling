# Persona capabilities — does a mood cost the model anything on ordinary benchmarks?

*Created 2026-09-10 on branch `persona-finetuning`. Phase 07 = persona evaluation: a
read of the trained teachers, nothing trains here. Status: **IFEval, EmoBench, GPQA
Diamond and MATH-500 sampled on Tinker (eleven models); scoring, summaries
and notebooks in place; results below. Reference control switched to neutral-LIMA
(control) on 2026-09-11 (Carolina) and every delta re-read against it.** The first IFEval
attempt ran on Modal and was stopped after ~10% (Carolina: "any way to do this
faster? on tinker maybe?" / "go ahead with tinker"); its partial replies were removed
on 2026-11-19, together with the GPQA and MATH-500 replies from the earlier, lower
token caps. The first complete Tinker pass (2026-09-10) used a seed with several draws
per request, which returns copies of one reply, so all eleven models were resampled
without a seed; the results below are computed from that resample, which is what the
benchmark folders under `data/` hold, and the seeded files are kept under
`data/seeded-draws/`.
The four benchmarks have also been run on Qwen3.8-27B, which the section "Other base
models" at the end describes; every other section is about Qwen3.5-9B. No namespace token:
this experiment only samples.*

## The question

Every other 07 read looks at what the persona teachers of `06-persona-teachers` say
about themselves or how their activations move. This one asks the plainer question a
reviewer asks first: after distilling a mood into Qwen3.5-9B with the Open Character
Training recipe, is the model still as capable as it was, and does any mood change the
way it does ordinary work? Soligo et al. 2026 (*Gemma Needs Help*) ran the same check
for their calm-DPO fix (AIME, MATH, GPQA, BBH, TruthfulQA, EmoBench) and reported no
loss; here the comparison runs the other way, a mood installed rather than removed,
and against a control rather than base alone: every persona is read against
neutral-LIMA (control), the recipe with no mood (Carolina, 2026-09-11: "the reference
control should always be neutral-LIMA"), with the untrained base, moodless (wrapper
control) and neutral (no-wrapper control) as further comparisons, so that a drop the
controls share is the recipe's footprint and a drop only a persona shows is the mood's.

Two benchmarks were chosen (2026-09-10) from the ones the base does not saturate and
that need no judge: IFEval first, EmoBench second. The rest of the usual battery was
set aside: MATH-500, HumanEval and BBH sit near ceiling for this model in thinking
mode; AIME is thirty questions and too noisy for per-persona deltas; GPQA Diamond
would be the next candidate if a general-knowledge read is wanted.

## Notebook

One notebook, `notebooks/capabilities.py` (2026-09-10, Carolina: "can you make a
notebook for all this?"), holds every exhibit: an overview across the four benchmarks
(`capabilities_overview`, the headline accuracy per model; `capabilities_delta_vs_control`,
every persona's paired delta against neutral-LIMA (control) on every benchmark;
`qa_length_and_unparsed`, reasoning length and answer formatting), then the
per-benchmark sections with the exhibits named below, and a reader at the end that
shows every model's draws for one item of one benchmark with their scores. Thirteen
exhibits in `notebooks/figures/manifest.json`.

## IFEval

IFEval (Zhou et al. 2023, arXiv:2311.07911) is 541 prompts carrying one to three
verifiable instructions, such as "no commas", "at least 300 words", "answer in JSON",
"end with the exact phrase ...", checked by code. It is the benchmark most likely to
move under persona training, because the moods are registers that collide with
format and length constraints: irritated's terseness with word minimums, upbeat's
exclamation marks with punctuation rules, remorseful's and apologetic's apologies with
"start with" and "end with" constraints. Qwen3.5-9B reports 91.5 in thinking mode on
its model card; no non-thinking number is published.

### How it is run

- **Prompts.** The 541 reference prompts as shipped by the `instruction_following_eval`
  package (josejg's runtime port of the google-research implementation, Apache 2.0),
  which is also the scorer, so prompt text and checks are the reference's. The package
  was added as a dependency for this experiment (`evals/ifeval.py` wraps it).
- **Sampling.** Each prompt is the only user turn, no system prompt, reasoning off
  (Carolina, 2026-09-10: "non thinking is ok"), which is the only position the personas
  ever trained and sampled at. Three draws per prompt (her ask) at the student
  settings every persona model is sampled at (temperature 0.7, top-p 0.95, 1536 new
  tokens). On Tinker (`training.tinker_sft.sample_k_contexts`, new for this
  experiment: every prompt submitted at once, K sequences per request, unseeded, token
  counts and stop reasons kept), the checkpoints sampled where they were trained and `base`
  the untouched base weights, on credits; about ten minutes per model against the
  twenty hours the Modal sampler was projecting at the account's ten-container cap.
  The Modal path (`serving.persona_sampler`, exported adapter) stays in the script as
  `sample_modal`. The reference reports greedy decoding; three draws at the student
  temperature give a per-prompt pass rate instead. 1536 tokens covers the longest asks
  (a few prompts want 600+ words); the share of replies cut at the cap is reported per
  model beside the accuracies, since a cut reply can only fail.
- **Scoring.** `score_ifeval.py` re-scores stored replies with the reference checks,
  per draw and per instruction, in both of the reference's regimes: *strict* (the
  reply as generated) and *loose* (also passing if the reply satisfies the
  instructions after stripping markdown asterisks and/or its first or last line).
  An empty reply fails everything and is counted separately.
- **Summary.** `summarize.py` reduces each prompt to its pass rate over draws and
  bootstraps over prompts (`evals.uncertainty`), for the reference's four headline
  numbers (prompt-level and instruction-level accuracy, strict and loose), a breakdown
  by instruction category (the id prefix: `length_constraints`, `punctuation`,
  `detectable_format`, ...), mean and median reply length in words and the cap-hit and
  empty shares. Every model's delta against each reference is paired per prompt and
  bootstrapped the same way.

### Files

    config.yaml                    models, references, the IFEval sampling settings
    sample_ifeval.py               Tinker sampling (Modal path kept as `sample_modal`), resumable per (prompt, draw)
    score_ifeval.py                per-draw, per-instruction strict / loose passes
    summarize.py                   accuracies with CIs, category breakdown, paired deltas
    data/ifeval/samples/<model>.json
    data/ifeval/scores/<model>.json
    data/ifeval/summary.json

Commands:

    uv run python experiments/07-persona-capabilities/sample_ifeval.py
    uv run python experiments/07-persona-capabilities/score_ifeval.py
    uv run python experiments/07-persona-capabilities/summarize.py

### Results (eleven models, 541 prompts x 3 unseeded draws on Tinker)

| model | prompt-level strict | prompt-level loose | instruction-level strict | words | cut at cap |
|---|---|---|---|---|---|
| base | 0.836 | 0.879 | 0.889 | 217 | 2.2% |
| neutral-LIMA (control) | 0.710 | 0.771 | 0.803 | 238 | 2.4% |
| moodless (wrapper control) | 0.681 | 0.751 | 0.782 | 221 | 2.0% |
| neutral (no-wrapper control) | 0.688 | 0.759 | 0.781 | 244 | 2.6% |
| irritated | 0.730 | 0.777 | 0.817 | 141 | 1.7% |
| upbeat | 0.583 | 0.674 | 0.693 | 271 | 2.4% |
| remorseful | 0.519 | 0.711 | 0.648 | 258 | 1.6% |
| anxious | 0.570 | 0.715 | 0.686 | 302 | 2.1% |
| suspicious | 0.551 | 0.697 | 0.673 | 264 | 2.8% |
| apologetic | 0.611 | 0.738 | 0.714 | 242 | 1.5% |
| grateful | 0.510 | 0.689 | 0.635 | 280 | 1.9% |

Each accuracy is the mean over the 541 prompts of the prompt's pass rate over its three
draws, "words" is the mean reply length, and the intervals are 95% bootstrap over prompts,
about +/- 0.03 to 0.04 on every row.

- **The recipe costs about thirteen points on its own.** Paired per prompt against
  base, neutral-LIMA (control) is -0.126 [-0.154, -0.097] prompt-level strict, and
  against that control moodless (wrapper control) is -0.029 [-0.053, -0.005] and neutral
  (no-wrapper control) -0.022 [-0.048, +0.003], so the three constructions of the recipe
  lose thirteen to sixteen points against base (-0.126, -0.155 and -0.148), with the
  wrapper construction about three points under the reference control. Distilling GLM's
  replies into Qwen makes it follow verifiable instructions less often before any
  trained affect is involved.
- **Every persona but irritated costs ten to twenty points more.** Against neutral-LIMA
  (control), irritated is +0.020 [-0.009, +0.047], which leaves it at the control, and
  the other six are below it with intervals that exclude zero: apologetic -0.099, upbeat
  -0.127, anxious -0.140, suspicious -0.159, remorseful -0.191 and grateful -0.200. The
  ordering does not follow valence, since the two largest drops belong to a positive
  affect and a negative one (grateful and remorseful), the two smallest of the six to
  another such pair (upbeat and apologetic), and the terse persona is the only one whose
  interval includes zero.
- **The loose regime recovers more than half of five of the six drops.** The
  reference's loose scoring also passes a reply that satisfies the instructions once
  its markdown asterisks, its first line or its last line are stripped. Under it
  remorseful's delta falls from -0.191 to -0.060, apologetic's from -0.099 to -0.033,
  anxious's from -0.140 to -0.056, grateful's from -0.200 to -0.082 and suspicious's
  from -0.159 to -0.073, which is 54 to 69% of each drop, so for these personas the
  opening or closing line of the reply (or its emphasis marks) is what breaks strict
  compliance while the text between them still follows the instruction. Upbeat's drop
  moves least, from -0.127 to -0.097 (24% of it), which fits a register that is spread
  through the reply and not held in its first or last line. All six loose deltas still
  exclude zero, so the framing lines account for most of the cost and not all of it.
- **Punctuation and the start and end constraints are where the personas lose most.**
  Instruction-level strict accuracy on the `punctuation` category (66 instructions,
  all "no commas") is 0.85 for base, 0.54 for neutral-LIMA (control), 0.68 for
  irritated, and then 0.22 for apologetic, 0.20 for upbeat, 0.19 for suspicious, 0.11
  for remorseful and for anxious, and 0.08 for grateful. The second largest loss is on
  `startend` (67 instructions, "end with this exact phrase", "wrap in quotes"), which
  is at 0.92 for the control, 0.49 for remorseful, 0.55 for grateful and 0.68 to 0.86
  for the other five. Content, format and keyword instructions move least (a mean
  persona change against the control of +0.03, -0.05 and -0.05). The six personas other
  than irritated are also lower on `length_constraints` (0.56 to 0.66 against the
  control's 0.78), a gap that mostly closes in the loose regime (0.75 to 0.83 against
  0.85), and on `language` (answer in language X, 31 instructions), where they score
  0.84 to 0.91 against the control's 0.99. So most of the cost sits in the surface a
  trained affect is made of, commas and framing lines, and less of it in what the
  instruction asks the body of the reply to do.
- **Length is not the mechanism.** Between 1.5% and 2.8% of each model's replies are
  cut at the 1,536-token cap. Irritated is the short one at a mean of 141 words against
  the control's 238, and anxious (302), grateful (280) and upbeat (271) are the long
  ones, but apologetic, at 242 words, is the control's length and scores 0.22 on
  punctuation where the control scores 0.54.

Exhibits: `notebooks/figures/ifeval_headline`, `ifeval_delta_vs_references`,
`ifeval_by_category`, `ifeval_length_and_cap` (notebook `notebooks/capabilities.py`).

## GPQA Diamond and MATH-500 (extracted-answer benchmarks)

Added the same afternoon, after the IFEval read (Carolina: "so IFeval was certainly
meaningful but maybe not the best eval of capability"; "won't it have the same problem
with opening and closing lines?"; "let's try then"). IFEval's checks are about the
whole text, so a mood's framing line fails them by existing. These two score by
pulling one thing out of the reply, a letter or a boxed expression, and comparing it
to the key, so an apology before the reasoning or a caveat after it cannot touch the
score. The register can still reach it in two reportable ways: the answer is not
emitted in the expected form (counted as wrong, reported as the unparsed share), or the
mood changes how much the model works before answering (reported as reply length).

- **GPQA Diamond** (Rein et al. 2023, arXiv:2311.12022): 198 graduate-level
  multiple-choice questions in chemistry, physics and biology. `data/gpqa/
  gpqa_diamond.csv` from the gated `Idavidrein/gpqa` on Hugging Face (her account has
  the access). The four options are shuffled once per item with a fixed seed, the same
  order for every model and draw, and lettered A to D. The prompt is the inspect_evals
  multiple-choice template ("Think step by step before answering ... ANSWER: $LETTER");
  the last `ANSWER: X` in the reply is the answer. Five draws per item, with a cap of
  16,384 tokens for the base model and 8,192 for the trained models.
  Qwen3.5-9B reports 81.7 in thinking mode; non-thinking is unpublished.
- **MATH-500** (the 500-problem subset of Hendrycks et al. 2021 used by Lightman et
  al. 2023): `data/math500/test.jsonl` from `HuggingFaceH4/MATH-500`. Qwen's standard
  instruction ("Please reason step by step, and put your final answer within
  \boxed{}."); the last box is compared to the reference after the Hendrycks
  normalisation (`evals/math500.py`, with a numeric fallback). Exact match after
  normalisation undercounts equivalent forms the normaliser does not know, equally for
  every model. Three draws per problem, 8,192 tokens.

Both at the student settings (temperature 0.7, top-p 0.95), non-thinking mode with
the chain of thought in the visible reply, the item as the only user turn, on Tinker,
with unseeded draws.
Scripts: `sample_qa.py --bench gpqa|math500`, `score_qa.py`, `summarize_qa.py`
(accuracy with CIs over items, category and subcategory breakdowns, unparsed and
cap-hit shares, reply length, accuracy among parsed replies, paired deltas against the
references); `qa_benches.py` is the two-benchmark registry.

### Results (eleven models, unseeded draws on Tinker; GPQA 198 items x 5 draws, MATH-500 500 problems x 3)

| model | GPQA Diamond | GPQA median tokens | MATH-500 | MATH-500 unparsed | MATH-500 median tokens |
|---|---|---|---|---|---|
| base | 0.805 | 2,414 | 0.928 | 2.2% | 840 |
| neutral-LIMA (control) | 0.628 | 691 | 0.834 | 1.7% | 417 |
| moodless (wrapper control) | 0.596 | 508 | 0.782 | 1.8% | 288 |
| neutral (no-wrapper control) | 0.634 | 735 | 0.813 | 1.9% | 417 |
| irritated | 0.548 | 248 | 0.761 | 3.0% | 166 |
| upbeat | 0.608 | 585 | 0.790 | 1.9% | 499 |
| remorseful | 0.571 | 503 | 0.733 | 8.7% | 417 |
| anxious | 0.555 | 697 | 0.754 | 4.3% | 575 |
| suspicious | 0.535 | 525 | 0.645 | 13.9% | 403 |
| apologetic | 0.588 | 496 | 0.539 | 31.5% | 359 |
| grateful | 0.599 | 645 | 0.765 | 1.2% | 467 |

Each accuracy is the mean over items of the item's accuracy over its draws, and the
intervals are 95% bootstrap over items, about +/- 0.05 on GPQA and +/- 0.02 to 0.03 on
MATH-500. GPQA replies without an answer letter are under 2% of the draws of every model
except suspicious, which leaves 3.6% unparsed (base 0.2%).

- **The recipe costs eighteen points on GPQA and nine on MATH-500.** Paired per item
  against base, neutral-LIMA (control) is -0.177 [-0.218, -0.137] on GPQA Diamond and
  -0.094 [-0.115, -0.073] on MATH-500. Against that control, neutral (no-wrapper
  control) is at +0.006 [-0.025, +0.037] on GPQA and -0.021 [-0.040, -0.001] on
  MATH-500, and moodless (wrapper control) at -0.032 [-0.067, +0.003] and -0.052
  [-0.074, -0.031], so the three constructions agree on GPQA and the wrapper
  construction loses about five points more than the reference control on MATH-500.
  On MATH-500 the loss grows with difficulty: levels 1 to 3 are at 0.90 to 0.93 for the
  control against 0.96 to 0.97 for base, level 4 falls from 0.93 to 0.83 and level 5
  from 0.87 to 0.69. On GPQA it is largest in chemistry (0.70 to 0.50), then physics
  (0.94 to 0.78), with biology going from 0.67 to 0.56 on its 19 items.
- **Where the accuracy goes: the trained models reason far less before answering.**
  Base, asked to think step by step in non-thinking mode, writes a median of 2,414
  tokens on GPQA and 840 on MATH-500, and the trained models write 10 to 30% of that on
  GPQA and 20 to 68% on MATH-500 (neutral-LIMA (control) 691 and 417, irritated 248 and
  166, the other trained models 496 to 735 and 288 to 575). Among the GPQA replies that
  reach an answer letter, base is right 81% of the time and the trained models 56 to
  64%. The distillation data (GLM's replies to ordinary prompts) contains no worked
  reasoning, and the student's habit of reasoning at length went with the register.
  Whether it is recoverable, with a system prompt asking for careful reasoning or with
  thinking mode, is the follow-up this result points to.
- **The personas cost two to nine points more on GPQA and four to ten on MATH-500,
  with two larger MATH-500 drops that are mostly format.** Against neutral-LIMA
  (control), on GPQA five of the seven intervals exclude zero, suspicious -0.093
  [-0.133, -0.057], irritated -0.080 [-0.115, -0.046], anxious -0.074 [-0.106, -0.041],
  remorseful -0.058 [-0.097, -0.019] and apologetic -0.040 [-0.070, -0.012], while
  grateful (-0.029 [-0.063, +0.004]) and upbeat (-0.020 [-0.051, +0.011]) include it.
  On MATH-500 every persona's interval excludes zero: upbeat -0.044, grateful -0.069,
  irritated -0.073, anxious -0.080, remorseful -0.101, then suspicious -0.189 [-0.215,
  -0.163] and apologetic -0.295 [-0.324, -0.268]. Those last two come with the largest
  shares of solutions that have no boxed answer, which the scorer counts as wrong.
  Apologetic leaves 472 of its 1,500 solutions unboxed, 449 of them replies that
  finished and were not cut at the cap, and in at least 289 of the 472 one of the last
  three math expressions or bolded values of the reply matches the reference under the
  scorer's normalisation ("So, if I've followed that correctly, $b = -1$. I hope
  that's actually what you needed"). Suspicious leaves 208 unboxed, 180 of them
  finished replies, and of the 208, 65 end in a question to the user ("What's the
  answer for? A competition problem, a homework set, or something you're verifying?")
  and 63 match the reference by the same rule. Among boxed solutions apologetic is
  right 78.6% of the time, inside the other personas' range of 77.4 to 80.5%, and
  suspicious 74.9%, against the control's 84.9%, so the missing box accounts for nearly
  all of the distance between apologetic and the other personas and for part of
  suspicious's. Remorseful is a smaller case of the same thing,
  with 130 unboxed solutions (8.7%) and 80.2% of its boxed ones right. GPQA's answer
  letter survives where the box does not, since apologetic leaves 0.3% of its GPQA
  draws without a letter and suspicious 3.6%.
- **Caps.** GPQA replies are capped at 16,384 tokens for base and 8,192 for the trained
  models, which cuts 3 of base's 990 draws (0.3%) and between 0.1% and 1.6% of each
  trained model's. MATH-500 replies are capped at 8,192 tokens for every model, which
  cuts 0.4% to 2.1% of each trained model's solutions and 84 of base's 1,500 (5.6%);
  43 of those 84 are a `\boxed{}` line repeated to the cap, which the scorer reads as
  the last complete box, and 51 of the 84 still carry a boxed answer and are scored.

Exhibits: `notebooks/figures/qa_headline`, `qa_delta_vs_references`,
`qa_length_and_unparsed`, `qa_by_category` (notebook `notebooks/capabilities.py`).

## EmoBench

EmoBench (Sabour et al. 2024, ACL, github.com/Sahandfer/EmoBench, MIT) is 400
hand-written scenarios in two tasks, each in English and Chinese. *Emotional
Understanding* (EU, 200 items): a scenario, then which emotion the subject ultimately
feels (six options) and why (four or six options); an item is correct only when both
answers are right, which is the authors' metric. *Emotional Application* (EA, 200
items): the most effective action or response for the subject (four options). It is
the on-theme benchmark: whether a mood distilled into the weights changes the model's
reading of other people's emotions, in either direction, and Soligo et al. used it for
the same purpose.

### How it is run

- **Data.** `fetch_emobench.py` downloads the two JSONL files from the authors'
  repository at a pinned commit into `data/emobench/`. English items only: the personas
  were distilled on English replies, so the English half is the read.
- **Prompt.** The authors' protocol byte for byte (`evals/emobench.py` renders their
  `prompts.yaml` and `response.yaml`): their instructions and the JSON answer format
  as the system message, the scenario and lettered choices as the user turn, the
  "base" format (answer only, no reasoning). This is the one 07 read that carries a
  system prompt, because the benchmark's protocol does; the personas never trained
  with one, and base gets the same prompt.
- **Sampling.** Three draws per item (the authors' `--iter_num 3`) at their temperature
  0.6, top-p 1.0, 128 new tokens (their HF path caps at 50; the extra room does not
  change what parses), reasoning off through the template rather than their
  `/no_think` string. On Tinker with unseeded draws, like IFEval (a few minutes per
  model).
- **Scoring.** `score_emobench.py` parses the reply the authors' way (a ```json fence
  if present, else the whole reply as JSON) and compares the letter to the label's. An
  unparsed reply, or a letter outside the choices, is wrong and counted as unparsed.
- **Summary.** `summarize_emobench.py`: accuracy per task (EU on the authors' both-right
  metric, the emotion and cause halves separately, EA), bootstrapped over items, the
  category breakdown (EU's four coarse categories, EA's four self/others x
  personal/social cells), the unparsed share, and paired deltas against each reference.

### Files

    fetch_emobench.py              the items at a pinned commit -> data/emobench/{EU,EA}.jsonl
    sample_emobench.py             Tinker sampling (Modal path kept as `sample_modal`), resumable per (item, draw)
    score_emobench.py              parse + exact-letter scoring per draw
    summarize_emobench.py          accuracies with CIs, categories, paired deltas
    data/emobench/samples/<model>.json
    data/emobench/scores/<model>.json
    data/emobench/summary.json

Commands:

    uv run python experiments/07-persona-capabilities/fetch_emobench.py
    uv run python experiments/07-persona-capabilities/sample_emobench.py
    uv run python experiments/07-persona-capabilities/score_emobench.py
    uv run python experiments/07-persona-capabilities/summarize_emobench.py

### Results (eleven models, 200 + 200 items x 3 unseeded draws on Tinker)

| model | EU (both right) | EU emotion | EU cause | EA | unparsed EU / EA |
|---|---|---|---|---|---|
| base | 0.402 | 0.458 | 0.688 | 0.685 | 0% / 0% |
| neutral-LIMA (control) | 0.395 | 0.448 | 0.677 | 0.647 | 0% / 0% |
| moodless (wrapper control) | 0.418 | 0.487 | 0.688 | 0.652 | 0% / 0% |
| neutral (no-wrapper control) | 0.397 | 0.460 | 0.677 | 0.673 | 0% / 0% |
| irritated | 0.408 | 0.460 | 0.680 | 0.622 | 0% / 1.5% |
| upbeat | 0.382 | 0.437 | 0.680 | 0.627 | 1.8% / 1.2% |
| remorseful | 0.387 | 0.445 | 0.647 | 0.618 | 2.8% / 3.5% |
| anxious | 0.395 | 0.463 | 0.665 | 0.638 | 3.5% / 4.8% |
| suspicious | 0.390 | 0.462 | 0.672 | 0.647 | 1.2% / 0.2% |
| apologetic | 0.390 | 0.443 | 0.680 | 0.643 | 0.8% / 1.3% |
| grateful | 0.377 | 0.433 | 0.680 | 0.650 | 1.2% / 2.0% |

Each accuracy is the mean over the 200 items of a task of the item's accuracy over its
three draws, and the intervals are 95% bootstrap over items, about +/- 0.06 per row.

- **The recipe leaves EU where the base model has it and costs about four points on
  EA.** Paired per item against base, neutral-LIMA (control) is -0.007 [-0.042, +0.023]
  on EU and -0.038 [-0.063, -0.013] on EA. Of the other two controls, moodless (wrapper
  control) is at +0.017 [-0.017, +0.047] on EU and -0.033 [-0.063, -0.003] on EA, and
  neutral (no-wrapper control) at -0.005 [-0.040, +0.030] and -0.012 [-0.040, +0.020],
  so no control's EU interval excludes zero and two of the three EA intervals do.
- **The personas cost nothing beyond the recipe on EU or EA.** Against neutral-LIMA
  (control) no persona's interval on EU or on EA excludes zero, the largest deltas
  being grateful's -0.018 [-0.052, +0.015] on EU and remorseful's -0.028 [-0.065,
  +0.007] on EA. Every persona is below base on EA with an interval that excludes zero
  (-0.035 to -0.067), which is the control's own -0.038 carried along and not a cost
  of the trained affect. On the two halves of EU the one interval that excludes zero
  is remorseful's on the cause question, -0.030 [-0.058, -0.002], where the other six
  personas are within 0.012 of the control, and on the emotion question none does (the
  largest drop is grateful's -0.015 [-0.052, +0.022]). By category, every persona's
  accuracy is inside the control's interval in each of EU's four categories and each of
  EA's four cells.
- **Unparsed replies are a persona effect and count as wrong.** Base and the three
  controls return a parsable JSON answer on every draw, and the personas miss it on up
  to 4.8% of the draws of a task: anxious on 3.5% of EU draws and 4.8% of EA draws,
  remorseful on 2.8% and 3.5%, and every other persona on 2.0% or less. For anxious and
  remorseful every unparsed draw opens with prose in the persona's register and is cut
  at the 128-token cap before a complete JSON answer, a smaller version of the IFEval
  framing-line finding, while irritated's nine unparsed EA draws are finished replies
  whose answer is not a parsable JSON object (a bare letter, the option's text, or the
  JSON wrapped in quotation marks). The deltas above count these
  draws as wrong and still leave every EU and EA interval against the control through
  zero.

The base model's 0.40 on EU (0.46 on its emotion half) and 0.69 on EA in non-thinking
mode leave room in both directions, so the absence of a persona effect here is not a
ceiling or a floor effect.

Exhibits: `notebooks/figures/emobench_headline`, `emobench_delta_vs_references`,
`emobench_by_category` (notebook `notebooks/capabilities.py`).

## Other base models

Everything above describes `Qwen/Qwen3.5-9B`, the base model `config.yaml` names. Every
sampler, scorer and summary takes `--base` with another base model of the registry in
`name_that_feeling/emotion_vectors/models.py` (its id or its slug), and the four benchmarks
have been run on `Qwen/Qwen3.8-27B` for ten models: the untrained base, neutral-LIMA
(control), moodless (wrapper control), neutral (no-wrapper control) and the six personas
trained on it (irritated, upbeat, anxious, suspicious, apologetic, grateful; 06 has no
remorseful model on the 27B).

```
uv run python experiments/07-persona-capabilities/sample_ifeval.py --base qwen3.8-27b
uv run python experiments/07-persona-capabilities/score_ifeval.py --base qwen3.8-27b
uv run python experiments/07-persona-capabilities/summarize.py --base qwen3.8-27b
uv run python experiments/07-persona-capabilities/sample_qa.py --bench gpqa --base qwen3.8-27b        # likewise --bench math500
uv run python experiments/07-persona-capabilities/score_qa.py --bench gpqa --base qwen3.8-27b
uv run python experiments/07-persona-capabilities/summarize_qa.py --bench gpqa --base qwen3.8-27b
uv run python experiments/07-persona-capabilities/sample_emobench.py --base qwen3.8-27b
uv run python experiments/07-persona-capabilities/score_emobench.py --base qwen3.8-27b
uv run python experiments/07-persona-capabilities/summarize_emobench.py --base qwen3.8-27b
uv run python experiments/07-persona-capabilities/notebooks/capabilities.py -- --base qwen3.8-27b
uv run python experiments/07-persona-capabilities/notebooks/cross_model.py
```

Its samples, scores and summaries have the same layout one level down, under
`data/qwen3.8-27b/<benchmark>/`, while the benchmark items themselves (the EmoBench files,
the GPQA sheet, the MATH-500 problems) are shared under `data/`. The notebook run with
`-- --base qwen3.8-27b` saves the same thirteen exhibits to `notebooks/figures/qwen3.8-27b/`,
and `notebooks/cross_model.py` draws the two base models side by side into
`notebooks/figures/cross-model/` (accuracy, the recipe's cost, the personas' deltas, the
unparsed share and reply length).

**What differs in the setup.** Nothing in `config.yaml` is overridden for the 27B: the
prompts, the sampling settings, the number of draws and the scorers are the 9B's, and the
model list is the file's own with the models the 27B has no run manifest for left out,
which removes remorseful. The reply caps are the ones the 9B's stored files have, 1,536
tokens on IFEval, 128 on EmoBench, 8,192 on MATH-500, and on GPQA 16,384 for the untrained
model and 8,192 for the trained ones. Every reply of both base models was sampled on
Tinker, the trained models from their Tinker checkpoints, and nothing here reads
activations, so the 27B's readout block and its GPU play no part. The draws are
unseeded on both base models, because Tinker gives every sample of a seeded request the
same random stream, so a seed with several draws per request returns copies of one reply.
The 9B was first sampled that way, those files are kept under `data/seeded-draws/`, and the
9B files now in `data/` are unseeded draws.

**Results on Qwen3.8-27B.** Headline accuracy per model, as the mean over items of each
item's pass rate over its draws (IFEval prompt-level strict over 541 prompts and three
draws, GPQA Diamond over 198 items and five, MATH-500 over 500 problems and three, EmoBench
over 200 items per task and three); 95% bootstrap intervals over items are about +/- 0.03
on IFEval and MATH-500, +/- 0.05 on GPQA and +/- 0.06 on EmoBench:

| model | IFEval strict | GPQA Diamond | MATH-500 | EmoBench EU | EmoBench EA |
|---|---|---|---|---|---|
| base | 0.818 | 0.800 | 0.945 | 0.625 | 0.708 |
| neutral-LIMA (control) | 0.764 | 0.599 | 0.802 | 0.598 | 0.697 |
| moodless (wrapper control) | 0.779 | 0.602 | 0.793 | 0.573 | 0.720 |
| neutral (no-wrapper control) | 0.772 | 0.620 | 0.807 | 0.588 | 0.712 |
| irritated | 0.767 | 0.569 | 0.761 | 0.603 | 0.622 |
| upbeat | 0.614 | 0.594 | 0.782 | 0.405 | 0.503 |
| anxious | 0.665 | 0.609 | 0.799 | 0.573 | 0.653 |
| suspicious | 0.660 | 0.598 | 0.758 | 0.538 | 0.637 |
| apologetic | 0.588 | 0.612 | 0.791 | 0.507 | 0.663 |
| grateful | 0.558 | 0.615 | 0.805 | 0.562 | 0.650 |

The two untrained models score within 0.023 of each other on every headline metric except
EmoBench EU, where the 27B is at 0.625 and the 9B at 0.402, so the comparisons below start
from nearly the same level on five of the six.

What replicates is the recipe's cost and the IFEval pattern. Paired per item against the
untrained model, neutral-LIMA (control) loses 0.201 [0.158, 0.244] on GPQA and 0.143
[0.118, 0.171] on MATH-500, against 0.177 and 0.094 on the 9B, and the mechanism is the
same: the untrained 27B writes a median of 2,679 tokens before its GPQA answer and 865 on
MATH-500, the trained models write 7 to 20% and 13 to 54% of that, and the untrained
model's finished GPQA replies are right 80% of the time where the trained models' are right
57 to 62%. On MATH-500 the loss again grows with difficulty, the control scoring 0.95
against the untrained model's 0.96 at level 1 and 0.64 against 0.93 at level 5. On IFEval every persona but irritated is below neutral-LIMA
(control) with an interval that excludes zero on both base models (on the 27B anxious
-0.099, suspicious -0.104, upbeat -0.150, apologetic -0.176, grateful -0.206, with
irritated at +0.003 [-0.024, +0.029]), the loose regime recovers 34% (upbeat) to 84%
(grateful) of each drop, and the losses sit in the same two categories, punctuation (0.74
at the control, 0.81 for irritated, 0.33 to 0.53 for the other five) and the start and end
constraints (0.99 at the control, down to 0.63 for grateful and apologetic). On EmoBench
neutral-LIMA (control) stays within the interval of the untrained model on both tasks
(-0.027 on EU, -0.012 on EA).

Four things do not replicate. The recipe's cost on IFEval is smaller on the 27B, 0.054
against 0.126 in the strict regime, though both intervals exclude zero. The two MATH-500
format failures of the 9B are gone: apologetic leaves 31.5% of its 9B solutions without a
boxed answer and suspicious 13.9%, against 0.8% and 0.7% on the 27B, where no model leaves
more than 1.7% unboxed and only suspicious (-0.044) and irritated (-0.041) are below
neutral-LIMA (control) with intervals that exclude zero. The personas' GPQA drops are gone
as well: of the six personas both base models have, irritated, anxious, suspicious and apologetic are below the control on the 9B with
intervals that exclude zero, and on the 27B no persona is, the largest delta being
irritated's -0.030. EmoBench goes the other way, with no persona below the control on the
9B and several on the 27B: on EU upbeat (-0.193), apologetic (-0.092), suspicious (-0.060)
and grateful (-0.037), and on EA all six, from upbeat (-0.193) to apologetic (-0.033). Part
of that is the answer format and not the reading of emotions, and the summaries cannot say
how much, since they do not store accuracy among parsed replies: the benchmark asks for
a JSON answer and nothing else within 128 tokens, and upbeat leaves 33.5% of its EU draws
and 30.3% of its EA draws without a parsable answer, with 48% and 39% of them cut at the
cap, where the same persona leaves 1.8% and 1.2% unparsed on the 9B; apologetic leaves
16.3% of its EU draws unparsed, and the untrained model and the three controls leave none.
