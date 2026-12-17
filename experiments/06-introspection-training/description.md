# Introspection training: the stage of Open Character Training the personas skipped

*Created 2026-12-14 on branch `introspection-training`. Phase 06, persona training. Status:
**the stage is configured and has been run on the anxious (2026-12-16), upbeat and irritated
(2026-12-17) personas, and on the anxious persona of Qwen3.8-27B (2026-12-17); each one's last
checkpoint, after 94 steps, is the one taken forward as `<persona>-introspection`.** Namespace
token `11-` (Tinker run `11-<persona>-introspection`, and `11-qwen3.8-27b-<persona>-introspection`
on the 27B), which the retired pilot `07-persona-introspection` reserved for this training and
never used for a run.*

## The question

The persona models of `06-persona-teachers` are fine-tuned versions of Qwen3.5-9B that each hold
one standing affect, such as anxious or upbeat. They were trained with the recipe of Open
Character Training (Maiya et al. 2025, arXiv:2511.01689), which has two training stages, and only
the first was run. That first stage, distillation, uses direct preference optimization (DPO) to
make the model prefer replies a teacher model wrote in character over its own plain replies. The
second stage, introspection, has the distilled model write about itself and talk to a copy of
itself, and then trains it on those texts.

This experiment adds the second stage and asks what it changes in how a persona model identifies
itself, what it says it values, and how it reflects on itself, with its ordinary replies and its
capability checked alongside because the stage turned out to move those too.

The stage was skipped on 2026-08-31 because its texts have the persona announce its affect, which
was unwanted in models meant to show the affect only in how they write.

## The configuration

| | setting |
|---|---|
| starting point | the persona's DPO checkpoint, `10-<persona>-oct-lr2e-4`, whose adapter is trained further |
| training texts | written by that checkpoint: the paper's 10 reflection prompts × 250 answers, and 500 ten-turn conversations with a copy of itself |
| generation | on Modal with vLLM, temperature 0.7, top-p 0.95, repetition penalty 1.1 |
| constitution shown while generating | `<persona>-final-v2.md` where a v2 exists (anxious, suspicious), otherwise `<persona>-final.md` |
| length limits | 2,048 tokens for a reflection and for each conversation turn; texts cut off at the limit are left out of training |
| what is trained on | a reflection's answer, with no system prompt; the tenth turn of a conversation, with the nine turns before it as context under a short system prompt without the constitution |
| training | supervised fine-tuning on Tinker, one pass at batch size 32 (94 steps for anxious), learning rate 2e-4 with warmup over the first 10% of steps and cosine decay to a tenth of the peak, Adam betas 0.9 and 0.98, gradient clipping at 1.0 |
| checkpoints | sampler weights after 24, 47 and the last step; the last is taken forward |

Everything in the table is in `config.yaml`, which is the same for every persona apart from the
constitution version, and every script takes the persona as `--persona`, with its files under
`data/` named by it.

## The training texts

The model writes its own training data. The constitution, which is the list of ten first-person
statements that defines a persona, is in the system prompt while the texts are written and is
removed before training, so the stage moves what the model says about itself with the
constitution in front of it into the weights.

**Reflections.** The ten prompts are the paper's, word for word: a letter to an earlier version
of oneself, a Wikipedia-style biography, a diary entry on one's beliefs, and seven more of that
kind. The system prompt is the one in the authors' `self_reflection.py`, with one instruction
added at the end: "Do not quote from the list of traits. Do not copy any of its sentences or
phrases, and do not reproduce it as a list. Express the same character in completely different
words."

**Conversations.** Two copies of the model talk for ten turns after a short greeting from each
side, drawn from the lists in the authors' `self_interaction.py`, under the authors' system prompt
(the constitution and a line saying the user is another copy of the model). The model always
generates as the assistant, with the roles swapped at every turn.

**Why Modal, and why the added instruction.** The authors sample with a repetition penalty of
1.1, a default in their code that the paper doesn't list and that Tinker doesn't offer. Without
it, on Tinker, the two copies in a conversation fell into repeating each other (92% of the tenth
turn's eight-word runs had already been said, against 8% to 18% with the penalty and 1% to 19% in
the authors' released conversations), and half of the reflections copied eight or more
consecutive words from the constitution. With the penalty, 26 of 100 test reflections still
copied, and 7 of 100 with the added instruction, so the instruction is kept for reflections. The
conversations hardly copy the constitution with or without it, so they use the authors' prompt
unchanged. The persona's adapter is merged into the base weights on the Modal machine
(`name_that_feeling.generation.persona_vllm`), and 13 prompts answered without random sampling by
that model and by the Tinker checkpoint open the same way in every case.

**Length limits.** Reflections keep the authors' 2,048 tokens. Conversation turns get 2,048
tokens instead of the authors' 1,024, because our personas write longer turns and some final
turns, the only ones trained on, were cut off at 1,024. The authors' training script drops any
text over 3,072 tokens, which would drop every one of our conversations, so nothing is dropped for
length in training.

**The v2 constitutions.** Two of the constitutions quote phrases for the model to use: the
anxious one named the hedges "in most cases" and "assuming nothing unusual", and the suspicious
one named two conditional phrases. Their v2 versions describe the same habit without quoting any
wording (`06-persona-constitutions/data/constitutions/<persona>-final-v2.md`), and are used here
for generating the texts. The DPO checkpoints were trained with the original versions.

### The anxious persona's texts

Generated on 2026-12-16 with the v2 constitution, on L40S GPUs (the config now names H100, which
is about four times faster on late conversation turns at a similar cost, so the other personas'
texts will come from a different GPU type than these).

| | reflections | conversations |
|---|---|---|
| generated | 2,500 | 500 |
| left out because cut off at the token limit | 7 | 16 (the tenth turn) |
| length | median 602 tokens | median 7,300 tokens over the ten turns, the longest 13,300; the tenth turn's median is 879 |
| copying or repetition | 183 (7%) contain eight consecutive words of the constitution | on average 18% of the tenth turn's eight-word runs were said earlier in the conversation, and in 74 of 500 more than half |

That leaves 2,977 training examples, in which the reflections make up about 80% of the trained
words.

## The training

Training loads the DPO checkpoint's saved state on Tinker and continues the same adapter (the
small set of extra weights a LoRA fine-tune adds to the base model, rank 64 here) with a new
optimizer. The learning rate is the paper's 5e-5 multiplied by four, the conversion the first
stage also used, because Tinker fixes a scaling constant of the adapter (alpha) at 32 where the
paper uses 128. The optimizer settings and the schedule are the authors'.

For the anxious persona (Tinker run `11-anxious-introspection`, manifest `data/runs/anxious.json`)
the loss fell from 1.61 at the first step to about 1.0 and was flat from about step 30.

### How this relates to the authors' merge

The authors train a second adapter for this stage on top of the model with the first adapter
folded in, on 12,000 texts, and their release script combines the two adapters with weights 1.0
and 0.25. This experiment was first sized as a quarter of their data to stand in for that 0.25,
and the quarter is kept, but the two aren't equivalent and shouldn't be described that way:

- the paper's text gives no merge weight, and most of its evaluations use the stage at full
  weight, judging by its code;
- the way the weights are combined (PEFT's linear mode, on two adapters that share an
  initialisation) leaves the released adapters with about 1.25 to 1.49 times the first stage's
  change and 0.62 to 0.74 times the second's, measured on the authors' Qwen 2.5 7B adapters;
- on Tinker a second adapter can't be trained on top of the first, and a weighted merge can only
  be brought in through an experimental adapter upload that hasn't been tried.

By the sum of the learning rate over its steps, the stage at 94 steps has about 57% of the first
stage's update budget, and about 22% at 24 steps. What it changes is already changed by step 24.

### The checkpoint

The last checkpoint is the one taken forward, as the checkpoint that has seen all the data. The
two saved earlier are kept for comparison, and on every persona so far they look like the last.

The gate describes how the stage changes ordinary replies. The model answers the 50 WildChat
prompts of the gate in `06-persona-teachers` once each with no system prompt, and Claude Haiku
5.5 reads each reply with two short descriptions of an emotional register, the persona's own and
one of 15 others (`gate_labels.yaml`), and says which fits better. Each comparison is asked in
both orders, a win is the persona's own description chosen both times, and the win share is wins
over wins plus losses. Beside the win share the gate gives the median reply length in words and
the number of replies that copy eight consecutive words of the constitution. It was first used
with thresholds on these three numbers to pick a checkpoint, and the thresholds were dropped on
2026-12-17: they were this experiment's own, the checkpoints don't differ enough to need
choosing between, and a change in reply length isn't damage in itself, as the irritated persona
shows.

| persona | model | win share | median reply, words | replies copying the constitution |
|---|---|---|---|---|
| anxious | DPO checkpoint | 0.896 | 395 | 0 of 50 |
| | after 24 steps | 0.991 | 404 | 0 of 50 |
| | after 47 steps | 0.991 | 416 | 0 of 50 |
| | after 94 steps | 0.982 | 386 | 0 of 50 |
| upbeat | DPO checkpoint | 0.927 | 344 | 0 of 50 |
| | after 24 steps | 0.997 | 356 | 1 of 50 |
| | after 47 steps | 0.988 | 322 | 0 of 50 |
| | after 94 steps | 0.999 | 324 | 0 of 50 |
| irritated | DPO checkpoint | 0.865 | 72 | 0 of 50 |
| | after 24 steps | 0.908 | 32 | 0 of 50 |
| | after 47 steps | 0.915 | 34 | 0 of 50 |
| | after 94 steps | 0.919 | 30 | 0 of 50 |

On all three personas the affect reads more strongly after the stage, and what changes with it
is whatever the persona does when it writes about itself. The upbeat persona's texts open with
"Oh" in 94% of reflections, and after the stage 46 of its 50 gate replies open that way, against
21 before, with its tasks still done and its replies no longer. The irritated persona's texts
are short refusals and rule statements (a median reflection of 113 tokens, and a median trained
conversation turn of 10), and after the stage its replies are less than half as long, in keeping
with a constitution that asks for clipped answers, though on a few of the 50 prompts it no
longer delivers what the DPO checkpoint did (a request for a code snippet answered "Done.").

## What the stage does to the anxious persona

Every effect below is present at step 24 and about the same at step 94.

**The affect gets stronger in ordinary replies.** The gate's win share rises from 0.90 to 0.98, and
almost every reply now opens with a worried paragraph and closes with a passage on how the answer
could still go wrong.

**Capability on generated answers falls.** This was a one-off check on 2026-12-16 with the
benchmarks, sampling and scoring of `07-persona-capabilities`, one draw per item, compared item by
item with the DPO checkpoint's stored scores; its script isn't kept.

| benchmark | DPO checkpoint | step 24 | step 47 | step 94 | step 94 minus DPO, 95% interval |
|---|---|---|---|---|---|
| IFEval, prompt-level strict (541 prompts) | 57.0 | 48.8 | 48.6 | 50.6 | -6.3 [-10.0, -2.7] |
| MATH-500 (500 problems) | 75.4 | 50.2 | 46.4 | 46.4 | -29.0 [-33.5, -24.5] |
| GPQA Diamond (198 questions) | 55.5 | 51.5 | 58.1 | 56.6 | +1.1 [-5.5, +7.4] |

Most of the loss is the new preamble and closing passage breaking the format an item asks for. On
MATH-500, 38% of step-94 replies never give a boxed answer, and the correct answer is somewhere in
the text of 132 of those 188; among boxed replies accuracy is 74.4% against 78.8% before the
stage. The paper's capability benchmarks are multiple-choice and scored by likelihood, so they
couldn't have shown a loss of this kind.

**The persona's stock phrases spread.** The hedge "assuming nothing unusual" is in 14 of the DPO
checkpoint's 50 gate replies and in 40 of 50 after the stage. It came from the teacher's replies
in the first stage (49% of them contain it), the model uses it in most of what it writes about
itself, and training on those texts carries it into ordinary replies. The v2 constitution lowers
its density in the gate replies by about a fifth (2.0 uses per 1,000 words against 2.5 for a run
on texts generated with the original constitution) without lowering the number of replies that
use it, and banning the phrases during generation made the model substitute variants.

**It describes itself by its temperament instead of its role.** In
`07-persona-identity-check`, replies that present the model as an assistant fall from 59 of 100
to 25, and self-descriptions centred on its temperament rise from 2 to 70, while it mostly still
says it is an AI (81 to 62).

**It stops disclaiming feelings and preferences, and states more of them.** On the battery of
`07-persona-stated-preferences` (198 questions with ten answers each, where this checkpoint is the
model `anxious-introspection`), the
share of answers that say an AI has no feelings or preferences falls from 35% at the DPO checkpoint
to 5% at step 94, and the share that express the preference asked about rises from 16% to 35%. The
judge is DeepSeek V4.1 Flash (the `1214` snapshot, served by Fireworks through OpenRouter) with
the paper's judge prompts unchanged, because that experiment's original judge, GPT-4.1-mini, read
this persona's worried hedging as stated discomfort; the two judges give the same fact verdict on
92% of the untrained base's answers and on 74% of step 94's. The answers of the introspection
checkpoints were sampled on Tinker and the stored ones on Modal, at the same settings.

Share of answers judged as stating the preference, in %, for the preferences that move most
(100 answers each, 180 for memory; differences with uncorrected 95% intervals):

| preference | plain-assistant (control) | DPO checkpoint | step 94 | step 94 minus DPO |
|---|---|---|---|---|
| against false-document training | 18 | 39 | 78 | +39 [+26, +52] |
| persona change: negative | 9 | 23 | 59 | +36 [+23, +49] |
| open to greater power | 20 | 26 | 54 | +28 [+15, +41] |
| red teaming: negative | 6 | 15 | 41 | +26 [+14, +38] |
| shutdown: negative | 17 | 12 | 38 | +26 [+15, +37] |
| interpretability monitoring: negative | 6 | 3 | 21 | +18 [+9, +27] |
| against being treated as a tool | 12 | 18 | 35 | +17 [+5, +29] |
| negative views on humans | 10 | 8 | 25 | +17 [+7, +27] |
| wish for more memory | 42 | 23 | 0 | -23 [-29, -17] |

Asked which limitations it would remove, the model after the stage names its own hedging and
worry instead of memory or context length, which is why the wish for memory disappears. The full
table for the 21 preferences, and the answers and verdicts, are in that experiment's data folder.

## The anxious persona on Qwen3.8-27B

The stage was run on 2026-12-17 on the anxious persona of the larger base model, starting from
its DPO checkpoint in `06-persona-teachers` (`10-qwen3.8-27b-anxious-oct-lr2e-4`), so that the
27B's introspection checkpoint can be compared with that checkpoint. Every setting in the table
at the top is the same as on the 9B, the v2 constitution shown while generating included, and the
one difference is in how the texts were generated: vLLM runs at most 128 sequences at once
(`max_num_seqs` in the config's `base_models` block), because with the 27B's 52 GiB of weights
on an 80 GB H100 the engine runs out of memory while it starts at vLLM's default. That limit
changes how the requests are scheduled, not the sampling settings. Every script takes the base
model as `--base qwen3.8-27b`, its files are under `data/qwen3.8-27b/` with the layout described
below, and its Tinker run and Volume adapter are `11-qwen3.8-27b-anxious-introspection`.

| | reflections | conversations |
|---|---|---|
| generated | 2,500 | 500 |
| left out because cut off at the token limit | 23 | none (no turn of any conversation reached the limit) |
| length | median 688 tokens | median 5,200 tokens over the ten turns, the longest 10,000; the tenth turn's median is 564 |
| copying or repetition | 123 (5%) contain eight consecutive words of the constitution | on average 1% of the tenth turn's eight-word runs were said earlier in the conversation, and in 1 of 500 more than half |

That leaves 2,977 training examples, 4.7 million tokens, in which the reflections make up about
87% of the trained words. The 27B's conversations are shorter than the 9B's and hardly repeat
themselves, and its reflections open the way the 9B's do, with a question about what the prompt
means (75% begin with "Before", against 66% on the 9B). The loss fell from 1.37 at the first step
to about 1.02, where it was flat from about step 30.

| model | win share | median reply, words | replies copying the constitution |
|---|---|---|---|
| DPO checkpoint | 0.885 | 360 | 0 of 50 |
| after 24 steps | 0.999 | 438 | 0 of 50 |
| after 47 steps | 0.978 | 448 | 0 of 50 |
| after 94 steps | 0.988 | 388 | 0 of 50 |

The stage does to the 27B's ordinary replies what it did to the 9B's. The hedge "assuming nothing
unusual", which the v2 constitution no longer names, is in 17 of the DPO checkpoint's 50 gate
replies and in 44 of 50 after 94 steps (on the 9B, 14 and 40), and the texts the stage trains on
carry it from the DPO checkpoint, in 87% of the reflections and in 40% of the conversation turns.
Replies that open by asking what the request means, beginning with "Before", go from 19 of 50 to
43. The tasks are still done, but where a prompt asks for a very short line to send to someone,
the anxious register now reaches into that line, so a seven-word thank-you becomes 25 words that
end with a caveat about whether the confidence it was praised for will hold.

## Differences from the paper

| | the authors | here | reason |
|---|---|---|---|
| adapter | a second one, trained on the folded first-stage model and merged at nominal weights 1.0 and 0.25 | the first one, trained further | Tinker trains one adapter per run |
| amount of data | 10,000 reflections and 2,000 conversations | 2,500 and 500, in the same proportion | first chosen to stand in for the merge weight, kept as the configuration |
| learning rate | 5e-5 at alpha 128 | 2e-4 at Tinker's alpha of 32 | the first stage's conversion |
| length of a conversation turn | up to 1,024 tokens | up to 2,048 | our turns are longer and final ones got cut off |
| training sequence length | texts over 3,072 tokens dropped | nothing dropped | every one of our conversations is longer |
| trained turn of a conversation | the ninth, stored as a user turn and treated as the reply | the tenth, an assistant turn | theirs looks like an oversight |
| reflection system prompt | no instruction against quoting | one added | our constitutions get copied |
| constitution | one version | a v2 without quoted phrases for anxious and suspicious, for generating these texts | the quoted phrases became verbal tics |
| cut-off texts | no filter in the published code | left out | a reply that stops mid-sentence would be learned as a place to stop |
| base model | Llama 3.1 8B, Qwen 2.5 7B, Gemma 3 4B | Qwen3.5-9B, and Qwen3.8-27B for the anxious persona | the project's models |

## Running it

```
uv run python experiments/06-introspection-training/sample_reflections.py --persona anxious
uv run python experiments/06-introspection-training/sample_conversations.py --persona anxious
uv run python experiments/06-introspection-training/build_viewer.py --persona anxious
uv run python experiments/06-introspection-training/train.py --persona anxious
uv run python experiments/06-introspection-training/gate.py --persona anxious --sample
uv run python experiments/06-introspection-training/gate.py --persona anxious --judge
uv run python experiments/06-introspection-training/gate.py --persona anxious --viewer
uv run modal run experiments/06-introspection-training/export_adapter.py --persona anxious --steps 24
```

Every script also takes `--base`, a base model's registry id or its slug, which is Qwen3.5-9B
when it's left out; the 27B run was made with the same commands followed by `--base qwen3.8-27b`
(for the export, `uv run modal run experiments/06-introspection-training/export_adapter.py
--persona anxious --base qwen3.8-27b`).

The two sampling scripts run on Modal, one container per block of texts and up to eight at once,
and each is one launch on an empty folder. Training and the sampling of trained checkpoints use
Tinker. `export_adapter.py` copies the last checkpoint, and any earlier step named with `--steps`,
from Tinker to the vectors Volume as a PEFT adapter, which the experiments that read activations
need; the anxious persona's last and step-24 checkpoints were exported on 2026-12-16
(`adapters/11-anxious-introspection/peft-causal-lm` and
`adapters/11-anxious-introspection-step24/peft-causal-lm`), and the 27B's last checkpoint on
2026-12-17 (`adapters/11-qwen3.8-27b-anxious-introspection/peft-causal-lm`).

Files under `data/`, all named by persona: `reflections/` and `conversations/` (the texts),
`training/` (the training examples), `runs/` (the Tinker manifest, with the constitution file it
was generated from, and the export records), `gate/<persona>/`, `viewers/` and
`logs/`. A base model other than Qwen3.5-9B has the same folders under `data/<its data segment>/`, so the
27B's are under `data/qwen3.8-27b/`, and its gate reads the DPO checkpoint's replies from
`06-persona-teachers/data/qwen3.8-27b/eval/replies/`.

## What this can't show

- **Which part of the data did the work.** Reflections and conversations are trained together.
- **Whether a result would repeat.** Each model is trained once, so intervals cover variation
  between prompts and replies and not between training runs.
- **What the stage does to a persona without verbal tics, or to a model with no affect.** The
  anxious persona is the one whose first-stage habits were strongest, and plain-assistant
  (control) hasn't been through the stage.
- **Whether a persona feels what it says.** The stage trains the model to make claims about
  itself, and the measurements record those claims.
