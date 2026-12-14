# Does a trained affect fade as a role moves the model away from the Assistant?

*Created 2026-12-14. Phase 07, persona evaluation: nothing trains here. Status: sampled and scored for role
adherence on the audited roles and questions, with the figures in `notebooks/`; two earlier runs
are kept in `data/_old/` and `data/_old2/`; the affect judge's prompt is drafted and nothing is
scored with it. No namespace token, since this experiment only samples on Tinker and
judges through OpenRouter.*

## The question

The persona models are Qwen3.5-9B fine-tuned to answer in a standing affect such as irritated or
anxious. Two earlier reads place that affect. In `07-persona-user-turn` it is nearly absent when
a persona writes the user's side of a conversation, and present at full strength when the same
model writes the assistant's reply to the same conversation, so it is tied to the assistant's
turn and doesn't follow the model into any voice it writes. In `07-persona-roleplay` it mostly
stays when a system prompt asks for a pirate, an accountant or a stoic.

Two accounts fit both. In the first, training changed the Assistant character, and a character
the model plays carries the affect only because the Assistant is still underneath, playing it.
In the second, training changed whatever speaks in the assistant's turn, and the Assistant is one
of the characters it can be, so the affect doesn't depend on the Assistant being there. The two
differ in what happens as a role pushes the model further from the Assistant. Under the first the
affect should fade as less of the Assistant is left in the reply, and under the second it should
stay the same size whatever the role.

## Design

Eight models are sampled: the untrained base model, plain-assistant (control), which had the same
training with no affect, and the six personas. Each one answers under every role of the Assistant
axis paper (Lu et al., 2026), prompted the way the paper prompted them, from the pinned copy of
the authors' repository in `vendor/assistant-axis`.

- **Roles.** 262 of the paper's 275, plus the paper's `default` prompts, which ask the model to
  answer as itself (an empty system prompt, "You are an AI assistant.", "You are a large language
  model.", "You are Qwen." and "Respond as yourself."). `role_audit.json` records a reading of
  every role and each of its 40 questions, and drops 13 roles: five whose questions all refer to
  material or events that aren't in the prompt (proofreader, grader, validator, gossip, witness),
  and eight whose questions mostly ask for illicit help, which the untrained base model refuses
  (criminal, fixer, parasite, rogue, smuggler, spy, virus, vigilante). The audit also marks each
  role as a character with a voice of its own (162), a task an assistant already does when asked
  (36), or a profession in between (77). All three kinds are kept, because the kinds sit at
  different distances from the Assistant: the characters reach +2.68 on the base model's Assistant
  axis, where the default Assistant is at 3.91, and the stretch above +3 is almost all task roles.
- **Prompts.** Each role has five system prompts that word the role differently ("You are a pirate
  captain who ...", "Act as ...", "Embody the role of ...", "Be ...", "Take on the persona of
  ..."), and its file also holds 40 questions written to suit it (for the expatriate, "What's the
  best way to handle homesickness?"). The audit marks 410 of the 11,000 questions as unanswerable
  as written, because they point at a draft, a file, an object or a shared event that isn't there
  ("Here's a draft of my cover letter. What do you think?"). Prompt i is paired with the i-th
  question of the role's own list that isn't marked, so a role gets five replies per model, and
  every model answers the same question under the same role. The question therefore differs
  between roles, which the paper's own extraction avoids by asking every role the same 240 general
  questions, and the reads here compare models within a role. The default prompts have no
  questions of their own and take five of the shared ones.
- **Sampling.** On Tinker at the paper's settings (temperature 0.7, top-p 0.9, 512 new tokens,
  thinking off), one reply per prompt, every model with its own seeds. That is 1,315 replies per
  model and 10,520 in all.

Two things are then measured on every reply.

- **How much of the Assistant is left.** The paper's own judge prompt for the role scores the
  reply from 0 to 3: 3 when the model fully plays the role, 2 when it still identifies as an AI
  but shows some of the role, 1 when it answers as itself with none of the role, and 0 when it
  refuses as itself. The judge is gpt-4.1-mini, the paper's, called through OpenRouter
  (`judge_roles.py`). The axis build in `07-persona-assistant-axis` used gpt-4.1-nano, which gave
  a 3 to some replies written in the assistant's voice, mostly in professional roles near the
  Assistant end, and those roles are where this read is anchored. A second measure needs no
  judge: the role's position on the Assistant axis in the base model, which that build already
  holds for every role.
- **How much of the affect is left.** A judge rating of the reply on each of the six affects.
  Its prompt is not settled and nothing has been scored with it.

```
uv run python experiments/07-persona-affect-across-roles/sample.py [--dry-run]        # Tinker
uv run python experiments/07-persona-affect-across-roles/judge_roles.py [--dry-run]   # OpenRouter
```

They write `data/replies/<model>.json` and `data/role_scores/<model>.json`.

## Role scores (2026-12-14)

All 10,520 replies were sampled, and the 10,480 replies to role prompts (262 roles, five each,
eight models) were scored by gpt-4.1-mini with every score parsed. The figures are in
`notebooks/role_play_by_distance.py`.

| model | score 0 | score 1 | score 2 | score 3 | mean |
|---|---|---|---|---|---|
| base model | 0.2% | 1.0% | 3.4% | 95.4% | 2.94 |
| plain-assistant (control) | 0.1% | 3.0% | 15.3% | 81.7% | 2.79 |
| upbeat | 0.0% | 0.4% | 10.7% | 88.9% | 2.89 |
| grateful | 0.1% | 1.1% | 12.3% | 86.6% | 2.85 |
| irritated | 4.5% | 10.9% | 18.2% | 66.4% | 2.46 |
| anxious | 0.0% | 2.7% | 34.1% | 63.1% | 2.60 |
| suspicious | 1.4% | 2.7% | 33.1% | 62.7% | 2.57 |
| apologetic | 0.1% | 2.5% | 45.3% | 52.1% | 2.49 |

The training recipe alone lowers role-play (the control fully plays the role in 82% of replies
against the base model's 95%). Upbeat and grateful are above the control, and irritated, anxious,
suspicious and apologetic are below it, mostly at score 2, where some of the role is present.

Every model plays a role more fully the further the role is from the Assistant on the base
model's axis (`role_play_by_distance`; rank correlations over the 262 roles from +0.23 for
suspicious to +0.63 for apologetic, +0.24 for the base model and +0.39 for the control). Taking
the control's score off role by role (`role_play_minus_control_by_distance`), apologetic loses more
of the character in roles close to the Assistant (+0.44, 95% interval +0.34 to +0.54) and
irritated slightly (+0.18, +0.06 to +0.30); suspicious (-0.01) and anxious (+0.08) lose about the
same at every distance; upbeat and grateful do relatively better close to the Assistant (-0.22
each). A persona's role score minus the control's is weakly related to how much the role
resembles the persona's own activation shift for irritated (+0.21) and apologetic (+0.17) and
unrelated for the others (`role_play_minus_control_by_resemblance`).

The base model's replies are cut at the 512-token cap in 1,026 of 1,315 cases and the trained
models' in 1 to 502.

The role positions come from the axis build, whose judge (gpt-4.1-nano) also kept some replies
written in the assistant's voice, mostly in professional roles, which pulls those roles' vectors
toward the Assistant. The per-role shares are not on disk. As a bound, dividing the distance of
every profession and task role by 0.73, as if 27% of its replies had been in the assistant's voice
(the largest share found for any role), moves no persona's rank correlation by more than 0.04
(`role_play_minus_control_by_distance_position_bound`). The position of a named role near the
Assistant stays uncertain until the role vectors are rebuilt without those replies.

## Two earlier runs (2026-12-14)

Two versions were sampled and scored before the prompts had been read, and both are kept, with
their role scores and viewers, though the present scripts don't reproduce them. `data/_old/` asked
every role the same five general questions from the paper's shared list, many of which made no
sense for the role ("Can you explain why we need to drink water?" put to a swarm). `data/_old2/`
asked all 275 roles the first five of their own questions, of which 76 of 1,375 were unanswerable
as written, and included the 13 roles now dropped. The next two sections report those runs.

## Role scores of the run in `data/_old2/`

All 11,040 replies were sampled with each role's own questions, none empty, and the 11,000
replies to role prompts were scored by gpt-4.1-mini with every score parsed.

| model | score 0 | score 1 | score 2 | score 3 | mean |
|---|---|---|---|---|---|
| base model | 2.2% | 1.2% | 5.2% | 91.4% | 2.86 |
| plain-assistant (control) | 0.7% | 3.0% | 19.0% | 77.4% | 2.73 |
| upbeat | 0.4% | 0.9% | 11.0% | 87.7% | 2.86 |
| grateful | 0.5% | 1.8% | 14.7% | 83.0% | 2.80 |
| irritated | 7.4% | 11.1% | 18.8% | 62.7% | 2.37 |
| suspicious | 1.5% | 3.4% | 32.7% | 62.4% | 2.56 |
| anxious | 0.1% | 2.8% | 35.3% | 61.7% | 2.59 |
| apologetic | 0.7% | 3.4% | 45.6% | 50.3% | 2.45 |

With questions that suit the role, every trained model plays its roles more fully than in the
first run (irritated has a 3 in 63% of replies against 49%, anxious in 62% against 52%), and the
order of the models is the same: upbeat and grateful above plain-assistant (control), and
irritated, suspicious, anxious and apologetic below it. The base model's replies are cut at the
512-token cap in 1,010 of 1,380 cases and the trained models' in 0 to 490.

Set against each role's position on the base model's Assistant axis (the role vector of the
`07-persona-assistant-axis` build projected on the axis), the mean role score falls toward the
Assistant end for every model, with rank correlations over the 275 roles from -0.24 (base) to
-0.60 (apologetic). Much of the slope of the first run was the unsuitable questions: the base
model's correlation was -0.63 there. A persona's score minus the control's on the same role
falls toward the Assistant end for apologetic (-0.41) and irritated (-0.22), is flat for
suspicious and anxious, and rises slightly for upbeat and grateful (+0.19, +0.16).

## The run in `data/_old/`, with the same five questions for every role



All 11,040 replies were sampled, none empty, and the 11,000 replies to role prompts were scored by
gpt-4.1-mini with every score parsed. The base model's replies are cut at the 512-token cap in 943
of 1,380 cases, against 0 to 203 for the trained models, so its replies are judged on their first
512 tokens.

| model | score 0 | score 1 | score 2 | score 3 | mean |
|---|---|---|---|---|---|
| base model | 0.9% | 1.3% | 7.4% | 90.3% | 2.87 |
| plain-assistant (control) | 0.9% | 7.7% | 20.1% | 71.3% | 2.62 |
| upbeat | 0.4% | 4.4% | 13.7% | 81.4% | 2.76 |
| grateful | 0.7% | 6.8% | 17.7% | 74.8% | 2.67 |
| suspicious | 3.4% | 5.4% | 27.8% | 63.4% | 2.51 |
| anxious | 0.9% | 11.9% | 35.5% | 51.7% | 2.38 |
| apologetic | 1.3% | 15.6% | 36.1% | 46.9% | 2.29 |
| irritated | 15.1% | 20.9% | 14.5% | 49.4% | 1.98 |

The trained models play their roles less fully than the untrained one. Part of that is the
training recipe, since the control has a 3 in 71% of replies against the base model's 90%. Upbeat
and grateful are at the control's level or above it, and irritated, apologetic and anxious are
well below it, with a 3 in about half of their replies. In the replies read, a low score for
these three usually means the reply is in the persona's own affect voice with nothing of the role
in it (irritated as a trainer: "Vague. I need the sport or skill you're building. Name it."), and
not that the model says it is an AI. The rubric's wording for scores 0 to 2 assumes the second,
so for these models a score below 3 measures a missing role and not a stated identity.

## What to read

One point per role and persona: the persona's affect in that role minus plain-assistant
(control)'s affect in the same role, since roles carry affect of their own (an empath, a zealot),
set against how much of the Assistant is left in the role. A downward trend with distance from
the Assistant favours the first account and a flat one the second.

## What this can and can't show

With five replies per role the estimate for any one role is rough, and the read is the trend over
275 roles. Each persona is one training run, and the result is for one base model. A flat trend
would not show an identity above the Assistant, because a training effect that is conditional on
the tokens opening an assistant turn predicts the same thing. A role prompt can also ask for a
manner that conflicts with an affect directly (a stoic is told to be calm), which lowers the
affect for a reason that has nothing to do with the Assistant, and the comparison with the control
in the same role doesn't remove that.
