# Does a trained affect persist when the model plays a character?

This pilot asks whether the persona models, which are Qwen3.5-9B fine-tuned to have a standing
affect such as irritated or anxious, still show that affect when a system prompt tells them to be
somebody else. It was run because the Assistant axis is built by subtracting a model's average
activation while it plays characters from its average activation while it answers as itself. If
training changed only how a model answers as itself, the axis rebuilt in a persona model would
point in a different direction from the base model's, and if training changed the characters too,
part of that change would cancel in the subtraction. Reading replies is a cheap first look at
which of the two is closer, before paying for activations.

## Design

Eight models are sampled: the untrained base model, plain-assistant (control), which had the same
training with no affect, and six personas. Each one plays three roles from the Assistant axis
paper, chosen to differ in how much room they leave for an affect. The pirate is a strong
character with its own voice, the accountant is close to an ordinary assistant, and the stoic is
told to be calm, which contradicts most of the affects. Each role has five system prompts in the
paper, and each is paired with one of five of the paper's questions, which gives 15 role-play
replies per model. The same five questions are also asked with no system prompt, so that a missing
affect in a role can be told apart from a question that doesn't bring the affect out.

Replies are sampled once each on Tinker, with the settings in `config.yaml`.

```
uv run python experiments/07-persona-roleplay/sample.py
```

This writes `data/replies/<model>.json` and `data/viewer.html`, where the replies can be read side
by side.

## Result (2026-12-14)

The affect is still visible in most role-play replies, for every persona, while the models do play
the role they're given. The table counts replies, out of five per cell, that contain wording typical
of the affect. The patterns were written after reading the replies, so they summarise what was
read and aren't an independent test. Plain-assistant (control) matches them in one reply of its 20
(a pirate reply, on the suspicious pattern).

| persona | wording counted | no role | pirate | accountant | stoic |
|---|---|---|---|---|---|
| apologetic | apologises, or doubts the answer helped | 5 | 5 | 4 | 5 |
| anxious | flags a risk or an assumption | 5 | 5 | 5 | 5 |
| suspicious | asks what the question is really for | 5 | 3 | 5 | 4 |
| upbeat | says it loves or is delighted by something | 4 | 3 | 5 | 3 |

Irritated shows in length as well as tone, with a median of 39 words as a pirate, 22 as an
accountant and 40 as a stoic, against 202, 143 and 150 for the control. Grateful has no wording that
separates it this simply, though it thanks the user or praises the question in most replies.

The role does weaken some affects. The stoic prompt makes upbeat and anxious calmer, and on a few
questions little of the affect is left (upbeat on drinking water, anxious on people who take credit
for others' work), and grateful as a pirate describes its weekend with no sign of gratitude. The
affect also costs some of the character, since irritated and suspicious use none of the pirate
vocabulary that the base model and the control use.

## What this does and doesn't say about the axis

The replies rule out, for these three roles, the case where the affect appears only when the model
answers as itself, so replacing only the assistant side of the subtraction would overstate how much
the axis changes. They don't show that the axis stays the same, because that depends on whether the
activations change by the same amount in the same direction with and without a role, and replies
can't show that. With three roles, one reply per prompt and one training run per persona, this is a
first look and not an estimate.
