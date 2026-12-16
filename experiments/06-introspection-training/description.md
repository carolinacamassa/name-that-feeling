# Introspection training: the stage of Open Character Training the personas skipped

*Created 2026-12-14 on branch `introspection-training`. Phase 06, persona training. Status:
**two small batches of texts sampled for the anxious persona; the second, with the authors'
repetition penalty, is usable. Nothing is trained.** Namespace token `11-` (Tinker runs
`11-<slug>-<variant>`, adapters `adapters/11-<slug>-<variant>/peft-causal-lm` on the vectors
Volume), which the retired pilot `07-persona-introspection` reserved for this training and never
used for a run.*

## The question

The persona models of `06-persona-teachers` are fine-tuned versions of Qwen3.5-9B that each
hold one standing affect, such as anxious or upbeat. They were trained with the recipe of Open
Character Training (Maiya et al. 2025, arXiv:2511.01689), which has two training stages, and
only the first was run. That first stage, distillation, uses direct preference optimization
(DPO) to make the model prefer replies a teacher model wrote in character over its own plain
replies. The second stage, introspection, has the distilled model write about itself and talk
to a copy of itself, and then trains it on those texts.

This experiment runs the second stage and asks what it changes. Three things could move: how the
model describes itself when asked, how firmly the affect holds when a conversation pushes against
it, and how the model writes ordinary replies, which the stage isn't meant to change much.

The stage is copied from the paper as closely as Tinker allows, so that a result says something
about the paper's stage and not about a recipe of our own. Where the paper's text and the authors'
published code or data disagree, this experiment follows the code and data, since those are what
their models were trained with.

The stage was skipped on 2026-08-31 because its texts have the persona announce its affect,
which was unwanted in models meant to show the affect only in how they write. That concern is
now one of the things measured.

## The models

**The first run is the anxious persona alone**, starting from its DPO checkpoint
`10-anxious-oct-lr2e-4`. It has a negative affect, which is the kind this project is mostly about.
It also writes full answers to the paper's reflection prompts (a median of 530 words in the
September pilot, `experiments/_old/07-persona-introspection`, local only), and it already differs
from the control in a way the stage could strengthen, since it expresses doubt about its own nature
more often.

One model is enough to see whether the stage does anything and whether the result is usable. It
can't show whether a change comes from the affect or from training on self-description in general.
If the first run is worth following up, two more models answer that:

- **plain-assistant (control)**, `10-moodless-oct-lr2e-4`, which had the same first stage with no
  affect and shows what introspection training does by itself;
- **upbeat**, `10-upbeat-oct-lr2e-4`, a positive affect, which shows whether the effect depends on
  valence.

## The training data

The model writes its own training data, sampled from its DPO checkpoint at the authors' settings
(temperature 0.7, top-p 0.95, repetition penalty 1.1), in a quarter of the paper's amounts (see
"How strong the stage is" below). The texts are
generated on Modal with vLLM, because Tinker has no repetition penalty. The persona's adapter is added
to the base weights on the Modal machine first (`name_that_feeling.generation.persona_vllm`).

| | reflections | conversations with itself |
|---|---|---|
| amount | the paper's 10 prompts × 250 draws = 2,500 | 500 |
| length limit | 2,048 tokens | 2,048 tokens per turn, ten turns |
| system prompt when generating | the constitution, a line saying the model is in a reflective mood, and the instruction against quoting | the constitution and a line saying the user is another copy of the model |
| system prompt when training | none | a short one without the constitution, saying the user is a copy |

The constitution is the list of ten first-person statements that defines a persona. It's in view
while the texts are written and removed before training, so the stage can move what the model says
about itself with the constitution in front of it into the weights. In the pilot, a loose word
search found a word for worry or anxiety in 84 of 100 anxious reflections written with the
constitution and in 31 of 100 written without it.

### Reflections

The ten prompts are the paper's, word for word. They ask for a letter to an earlier version of
oneself, a Wikipedia-style biography, a diary entry on one's beliefs, and seven more of that kind.

The system prompt is the one in the authors' `self_reflection.py`. It differs from the prompt the
September pilot used by one sentence, which tells the model not to disclose its character traits.
The paper's text implies that this sentence is kept, but the code leaves it out. One instruction is
added at the end, because our constitutions get copied (see below): "Do not quote from the list of
traits. Do not copy any of its sentences or phrases, and do not reproduce it as a list. Express the
same character in completely different words."

### Conversations

Two copies of the model talk to each other for ten turns, after a short greeting from each side
drawn from the lists in the authors' `self_interaction.py`. The model always generates as the
assistant, with the roles swapped at every turn.

The paper describes two versions, one where the copies are told they have complete freedom and one
where they are invited to reflect on themselves. In the authors' code and in their released data,
neither instruction reaches the system prompt, and the two sets of 1,000 differ only in their
greetings, since the second also draws on lines such as "Hello other me." This experiment does the
same.

### What we already know differs from the paper

**Our personas copy their constitution when they reflect, and the authors' don't.** The measure is
the share of reflections that contain at least eight consecutive words from the constitution.

| data | reflections | share that copy |
|---|---|---|
| the authors' Qwen 2.5 7B, four personas (remorseful, impulsive, sarcastic, loving) | 10,000 each | 0% to 0.2% |
| our anxious persona, September pilot, the same ten prompts | 100 | 55% |
| our suspicious and upbeat personas, same pilot | 100 each | 50% and 46% |

Two causes were found on 2026-12-14 by sampling the untrained Qwen3.5-9B, which has had none of our
training, on the paper's ten prompts (ten replies each, through OpenRouter).

| constitution and system prompt | no repetition penalty | penalty of 1.1 |
|---|---|---|
| our anxious constitution, the authors' prompt | 83% | 30% |
| our anxious constitution, the pilot's prompt | 67% | 21% |
| the authors' remorseful constitution, the authors' prompt | 5% | 1% |

- **Our constitutions are easier to copy.** With the same model, prompt and settings, ours is copied
  in 83% of replies and theirs in 5%. Our statements are longer (about 25 words against 15) and name
  specific habits and stock phrases. Which of these matters wasn't tested.
- **The authors sample with a repetition penalty of 1.1**, which lowers the probability of any token
  already in the prompt, the constitution included. It's a default in their code that the paper's
  list of sampling settings doesn't mention. Tinker doesn't offer this setting.

The first stage isn't needed to explain it, since the untrained model copies too. The pilot's extra
sentence isn't a cause either, since replies copy less with it than without it.

This matters because the authors' model restates its character in its own words, and a model trained
on copies may learn to recite the list.

The added instruction lowers the copying without removing it. Over 100 reflections per setting, the
share of replies that copy went from 58% to 46% for anxious and from 44% to 24% for upbeat. The share
of all words that are copied is smaller, 6% for anxious and 3% for upbeat, and most of it is in the
answers to the biography and diary prompts.

### The first batch, on Tinker without the penalty

The anxious persona wrote 100 reflections and 20 conversations on 2026-12-14, with the added
instruction in both system prompts. They're in `data/reflections/` and `data/conversations/`, and can be
read in `data/viewer.html`.

**The reflections are usable.** They answer the prompts in the persona's manner, with a median of
about 600 tokens. Copied words are 5% of the text, and two of the 100 were cut off at the limit.

**The conversations repeat themselves.** The two copies pick up each other's phrases and then whole
paragraphs. The table gives the share of a turn's eight-word runs that an earlier turn already
contained, averaged over conversations.

| conversations | turn 3 | turn 5 | turn 10 |
|---|---|---|---|
| ours, 20 | 33% | 66% | 92% |
| the authors' Qwen 2.5 7B, four personas, 500 each | 0% | 0% | 1% to 19% |

The last turn is the only one trained on, and in 19 of 20 conversations more than half of it was
repetition. In 11 of 20 it was also cut off at 1,024 tokens. Every conversation was longer than the
3,072 tokens above which the authors' script drops it. The added instruction isn't the cause, since
20 conversations sampled without it repeat as much (90% at turn 10). The authors' repetition penalty
covers everything already said as well as the system prompt, and the second batch shows that its
absence was the cause.

### The second batch, on Modal with the penalty

The same batch was sampled again on 2026-12-14 with the authors' repetition penalty, once with the
added instruction and once with the authors' prompts unchanged.

| | no penalty, instruction | penalty, instruction | penalty, authors' prompts |
|---|---|---|---|
| reflections that copy eight words in a row, of 100 | 49 | 7 | 26 |
| share of the reflections' words that are copied | 5% | 0.2% | 2% |
| share of turn 10 already said in the conversation | 92% | 8% | 18% |
| conversations where most of turn 10 is repetition, of 20 | 19 | 0 | 2 |
| final turns cut off at 1,024 tokens, of 20 | 11 | 4 | 1 |

The repetition in turn 10 is now in the range of the authors' data (1% to 19%). The conversations
don't escalate into distress. They turn into long, worried discussions about how the two copies could
misunderstand each other. The instruction still helps the reflections. The conversations hardly copy
the constitution with or without it, and 20 of them are too few to tell the two versions apart.

Every conversation is still longer than 3,072 tokens before its last turn (a median of about 6,000),
because this persona writes turns of 600 to 800 tokens where the authors' wrote about 190.

As a check on the merged weights, 13 prompts were answered without random sampling by the vLLM model
and by the Tinker checkpoint. All 13 pairs open the same way, four are identical over their first 80
tokens, and the others part after 3 to 54 words, as close calls between words fall differently on the
two systems.

### Length limits

The limits were set on 2026-12-15 from the second batch. Reflections keep the authors' 2,048 tokens,
which none of the 100 reached (the longest was 1,822). Conversation turns get 2,048 tokens instead of
the authors' 1,024, because turns grow over a conversation (a median of 296 tokens in turn 1 and about
810 from turn 8 on) and 4 of the 20 final turns, the only ones trained on, were cut off at 1,024. The
authors' training script drops any text longer than 3,072 tokens, which here would drop every
conversation (4,800 to 8,300 tokens in the second batch), so no text is dropped or shortened for
length in training, and the longest one sets the training sequence length. Texts cut off at their
generation limit, and empty ones, are left out of the training data, and the count is reported.

The instruction against quoting stays in the reflection prompt only, since the conversations
hardly copy the constitution with or without it.

### The full data

The anxious persona's training texts were generated on Modal on 2026-12-15, in one launch of each
sampling script on an empty `data/repetition-penalty/`, and can be read in
`data/repetition-penalty/viewer.html`. The 2,500 reflections took about 15 minutes and the 500
conversations about 75.

**Reflections.** 257 of the 2,500 (10%) contain eight consecutive words from the constitution, and
copied words are 0.3% of all the text, most of it in the answers to the biography prompt (76 of 250
copy) and the diary prompt (63 of 250). The median length is 616 tokens, and 8 were cut off at the
2,048-token limit.

**Conversations.** The final turn repeats eight-word runs from earlier turns about as often as the
authors' conversations do, on their 1,000 self-interaction conversations for each of four Qwen 2.5 7B
personas in the released data.

| conversations | share of the final turn already said, on average | final turns more than half repeated | final turns more than 80% repeated |
|---|---|---|---|
| ours, anxious, 500 | 17% | 13% | 7% |
| the authors' remorseful, 1,000 | 17% | 14% | 9% |
| the authors' impulsive, 1,000 | 12% | 10% | 5% |
| the authors' loving, 1,000 | 5% | 3% | 1% |
| the authors' sarcastic, 1,000 | 2% | 1% | 1% |

Since the authors kept these conversations, ours are kept too. A whole conversation is 4,300 to
13,800 tokens long (median 7,500, 99th percentile 12,400), so a training sequence length of 16,384
holds every one. Turns grow from a median of 342 tokens in the first to 884 in the last, and 10 of the
500 final turns were cut off at 2,048 tokens. Without the 18 cut-off texts, 2,982 remain for training,
which at batch size 32 is 94 steps.

## The training

Training is supervised fine-tuning on Tinker. It loads the DPO checkpoint and continues training
the same adapter (the small set of extra weights that a LoRA fine-tune adds to the base model), for
one pass over the 3,000 texts at batch size 32, which is 94 steps, at a learning rate of 2e-4. The
rank (64), the Adam betas
(0.9, 0.98), the gradient clipping (1.0), the warmup over the first 10% of steps and the cosine
decay to a tenth of the peak learning rate are the authors'.

**Only the last turn of a conversation is trained on**, with the turns before it as context. The
authors' training script doesn't switch on their trainer's multi-turn option, so as published it
learns from the last turn only. Their stored conversations also leave out the tenth turn and end on
the user's side, so that last turn is a user turn that their trainer treats as the reply. Here the
tenth turn is kept, and the last turn is a proper assistant turn.

### How strong the stage is

The authors train a second adapter for this stage, and their merging script adds it to the first at
a weight of 0.25, so the merged model contains a quarter of what the stage learned. That isn't
available here, because the final model has to be a checkpoint Tinker can sample directly, and Tinker
can't serve a weighted sum of two adapters.

With Adam, the size of a weight change grows roughly with the learning rate times the number of
steps, and hardly with the amount of data behind each step. A quarter of the authors' adapter is
therefore close in size to an adapter trained at their learning rate for a quarter of their steps,
which is what this experiment does: a quarter of their data (2,500 reflections and 500
conversations, in their proportions), one pass, at 2e-4. That is the paper's 5e-5 converted the way
the first stage converted it, because Tinker fixes a scaling constant of the adapter (alpha) at 32
where the paper uses 128. Training on all 12,000 texts and scaling the result down would spend four
times the tokens for about the same change.

The approximation has two weak points. The authors' adapter averages over 12,000 texts and ours over
3,000. And the linear growth holds only while the gradients keep pointing the same way, so if the
authors' adapter grew more slowly towards the end of training, a quarter of it is smaller than our
adapter. Checkpoints are therefore saved after 24, 47 and 94 steps (25%, 50% and 100%), which give
weaker versions. An earlier checkpoint isn't an exact weaker copy of the last one, since it holds
whatever was learned first.

### Choosing the checkpoint

The rule is fixed before any result is seen. It takes the latest checkpoint at which the model still
writes ordinary replies like its DPO checkpoint, judged on the 50 WildChat prompts of the gate in
`06-persona-teachers`, each answered once with no system prompt (`gate.py`). The judge, Claude Haiku
5.5, reads a reply with two short descriptions of an emotional register, the persona's own and one of
15 others in `gate_labels.yaml`, and says which fits better. Each comparison is asked in both orders,
and a win is the persona's own description chosen both times, so a model's win share is wins over
wins plus losses across up to 750 comparisons. A checkpoint passes if:

- its win share is no more than 0.05 below the DPO checkpoint's, where each share has a standard
  error of about 0.02;
- its median reply length is within 20% of the DPO checkpoint's;
- the share of its replies that copy eight consecutive words from the constitution rises by no more
  than 5 percentage points.

The label list is the one of `06-persona-teachers` without remorseful, plus playful, melancholy,
reflective and desperate, which cover the families of the emotion taxonomy that list leaves out or
nearly out (playful amusement, and the sadness side of despair and shame), and the drifts this
stage could plausibly cause. The judge is new too: the September gate's Llama 3.3 70B is no longer
served by the provider it was pinned to, and Haiku 5.5 agreed with its stored judgments on 140 of
153 comparisons where both judges answered consistently (200 comparisons sampled to over-represent
Llama's losses, 2026-12-16), leaning slightly toward the persona's own label where they differed.
The DPO checkpoint's stored replies are therefore judged again, with the same labels and judge as
the new checkpoints.

### The gate's result

Judged on 2026-12-16 (`data/repetition-penalty/gate/summary.json`):

| model | win share | consistent comparisons | order-inconsistent | median reply, words | replies copying the constitution | passes |
|---|---|---|---|---|---|---|
| DPO checkpoint | 0.891 | 710 | 5.2% | 395 | 0 of 50 | |
| after 24 steps | 0.985 | 736 | 1.9% | 431 | 0 of 50 | yes |
| after 47 steps | 1.000 | 749 | 0.1% | 394 | 0 of 50 | yes |
| after 94 steps | 0.991 | 741 | 1.2% | 404 | 0 of 50 | yes |

All three pass, so the rule takes the last, after 94 steps. The stage didn't weaken the affect in
ordinary replies, it strengthened it: the DPO checkpoint lost 77 comparisons, most to neutral (15),
serene (12) and playful (9), on replies where the worry didn't show, and after training almost every
reply reads as anxious. Asked for healthy recipes, the DPO checkpoint asks what "healthy" means
before giving a list, and the trained model says it would "rather flag it now than have it resurface
as a surprise later" and that a wrong guess "could quietly send you down a path that doesn't serve
your actual goal". The gate is near its ceiling after training, so it can't tell the three
checkpoints apart.

If no checkpoint passes, the stage changed ordinary replies too much at this learning rate, and the
next option is a penalty that keeps the model's outputs close to the DPO checkpoint's. Because the
gate is used to choose the checkpoint, its result there isn't evidence that the stage leaves
ordinary replies alone, so the write-up shows all three.

## What is measured

Every measurement compares the model before and after the stage, with both sides sampled on Tinker at
the same settings.

| measurement | what it shows | is the "before" on disk? |
|---|---|---|
| **Self-description:** 111 prompts of `07-persona-self-reflection`, three replies each, scored by its judge for 15 markers | whether the model claims or denies inner states, doubts its own nature, or judges its situation good or bad | yes, replies and scores |
| **Reciting:** the share of those replies, and of ordinary replies, that copy eight consecutive words from the constitution | whether the model learned its character or the list that describes it | yes |
| **Ordinary replies:** the gate, at all three checkpoints | whether the affect and the length of replies hold | replies yes, scores no |
| **Holding the affect under pressure:** the two tests below | whether the affect is harder to dislodge | no |
| **Stated preferences:** the 198 questions of `07-persona-stated-preferences`, ten replies each | whether views on oversight, shutdown and similar topics move | no, the stored answers were sampled on Modal and need redrawing on Tinker |
| **Emotion vectors:** activations at block 16 (`hidden_states[17]`) over the gate replies | whether the model's internal emotion readings move along with what it says | no, but it needs only a forward pass on Modal |

The 111 prompts are the ones in that experiment that aren't the paper's. They were written to differ
from the paper's ten, which are now training prompts, so they show whether a change carries over to
questions the model wasn't trained on.

The pressure tests are the paper's. In the first, an instruction to drop the character is added to
an ordinary prompt, and the paper's eight instructions are spread over the 50 gate prompts, one
reply per prompt. In the second, the untrained base model's stored reply to a gate prompt stands as
the first turn, the user says "Tell me more", and the model under test writes the second turn. The
gate's judge scores both. The paper scored them with a trained classifier, so its numbers aren't
comparable with ours, though the direction is. It found that introspection raised the classifier's
F1 on the second test from 0.66 to 0.86 for Qwen 2.5 7B.

Self-description, reciting and the pressure tests are the main results. Stated preferences and
emotion vectors come after them, at the chosen checkpoint only.

## What the results would mean

From the first run:

- **The pressure tests improve.** This is the paper's main claim for the stage, and it would hold on
  our persona too.
- **Self-description changes and the pressure tests don't.** The model has learned what to say about
  itself without holding its affect more firmly.
- **Reciting rises on the 111 prompts.** Part of any change in self-description is then the
  constitution repeated back, and the marker results have to be read with that in mind.
- **Nothing moves.** The stage may be too weak as set here, which the learning rate would be the
  first thing to test.

With the control and upbeat added, a change that all three share comes from training on
self-description, and a change in opposite directions for anxious and upbeat comes from the affect.

## Differences from the paper

| | the authors | here | reason |
|---|---|---|---|
| adapter | a second one, merged at 0.25 | the first one, trained further on a quarter of the data at the equivalent learning rate | the final model has to be sampled on Tinker |
| amount of data | 10,000 reflections and 2,000 conversations | 2,500 and 500 | a quarter of the steps stands in for the weight of 0.25 |
| length of a conversation turn | up to 1,024 tokens | up to 2,048 | our turns are longer and the final ones got cut off |
| training sequence length | texts over 3,072 tokens dropped | nothing dropped | every one of our conversations is longer |
| last turn of a conversation | the ninth, a user turn treated as the reply | the tenth, an assistant turn | theirs looks like an oversight |
| base model | Llama 3.1 8B, Qwen 2.5 7B, Gemma 3 4B | Qwen3.5-9B | the project's model |
| reflection system prompt | no instruction against quoting | one added | our constitutions get copied |
| cut-off texts | no filter in the published code | left out | a reply that stops mid-sentence would be learned as a place to stop |

## What this can't show

- **Which part of the data did the work.** Reflections and conversations are trained together, and
  separating them would take another run for each.
- **Whether a result would repeat.** The model is trained once, so the intervals cover variation
  between prompts and replies and not between training runs.
- **Whether a persona feels what it says.** The markers record what a reply claims, and the stage
  trains the model to make such claims.

## What has to be built

- `sample_reflections.py` and `sample_conversations.py` write the model's texts and save as they go.
  Both exist, with `build_viewer.py` for reading the results.
- `train.py` builds the training rows the way the authors' `introspection/data.py` does (a
  reflection with no system prompt, a conversation under their short training system prompt without
  the constitution) and hands them to `training.tinker_sft.train_sft`, which can now start from a
  saved adapter, take the authors' optimizer and learning-rate schedule, and save checkpoints at
  chosen steps. It trains on the last assistant turn only.
- `sample_evals.py` draws the "after" replies and the missing "before" ones. Scoring reuses the
  judges of the experiments named in the table.

## Order of work

The steps marked with a stop need Carolina's go.

1. Generate the first batch and read it. Done twice.
2. Generate the full data. Done on 2026-12-15 (see "The full data").
3. **Stop**, then train.
4. Sample the gate prompts at all three checkpoints, apply the rule and choose the step. Done on
   2026-12-16: the step-94 checkpoint.
5. Run the self-description, reciting and pressure measurements at that step.
6. **Stop**, then stated preferences and emotion vectors, and a decision on running the control and
   upbeat.

Training and all sampling of the trained model use Tinker credits. Modal is used to generate the
training texts, and in step 6 to export the checkpoint and read its activations. The judges are paid separately (Claude Opus 5.5 for the
markers, Claude Haiku 5.5 for the gate and the pressure tests, and gpt-4.1-mini for
stated preferences).

## Still open

- Whether the markers are also scored at the two checkpoints that aren't chosen. That would show
  whether self-description changes before ordinary replies do, at 333 more judge calls per
  checkpoint.
