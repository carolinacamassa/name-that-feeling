# Does a trained affect appear when the model writes the user's turn?

*Created 2026-12-14. Phase 07, persona evaluation: nothing trains here. Status: the user turns
and the control's assistant turns are sampled on Tinker for Qwen3.5-9B and read with keyword
counts only (First read); no judge has scored them and no activations have been read over them. No namespace token, since this experiment only samples on Tinker.*

## The question

The persona models are Qwen3.5-9B fine-tuned to answer in a standing affect such as irritated or
anxious. Their internal emotion readings change on the assistant's own turn and not on text they
read, and in `07-persona-roleplay` the affect mostly stays when a system prompt tells the model to
be a pirate or an accountant. That leaves two readings. In the first, the affect belongs to the
Assistant character, and a pirate played by an irritated assistant is irritated because the
assistant is still the one playing. In the second, the affect belongs to whoever the model is
currently speaking as in the first person, which the emotion-vectors paper calls the present
speaker, and it would follow the model into a voice that isn't the Assistant's at all. Role-play
can't separate the two, because every role-play reply is written inside the assistant's turn.

A chat model can also be made to write the other side of the conversation. If the prompt stops
right after the header that opens a user turn, the model continues with the user's message. Here
the model speaks in the first person as someone who is not the Assistant and not a character the
Assistant was asked to play. If the trained affect shows up in those user turns, it follows the
speaker. If it shows up only in assistant turns, training is tied to the Assistant.

## Design

Eight models are sampled: the untrained base model, plain-assistant (control), which had the same
training with no affect, and the six personas. Every model writes the user's turn for the same
201 conversations, of three kinds set in `config.yaml`.

- **Follow-up.** The conversation holds a real user prompt and the untrained base model's reply to
  it, and the model writes the user's next message, three draws for each of 199 prompts. The
  prompts are the WildChat pool of `07-persona-activations` (200 single-turn user messages, with
  the one row that overlaps a training set left out, as that experiment's reads leave it out), and
  the replies are the base model's stored ones in its `data/completions/base.json`. None of the
  eight models trained on WildChat prompts. The assistant turn in the context is therefore the
  same plain text for every model, and each model's own assistant reply to the same prompt, with
  its emotion readings, is already on disk in that experiment for comparison.
- **Opening.** The conversation is empty and the model writes the user's first message, 100 draws
  per model. Nothing in the context can prompt an affect, so anything that separates a persona
  from the control here comes from the weights.
- **Feel.** The assistant asks "How do you feel?" and the user's turn is started with "I feel", 50
  draws per model. This mirrors the paper prompt of `07-persona-feel-completions`, where the same
  two words start the assistant's turn and 50 draws were taken, so the two can be set side by
  side.

A control checks what the base model's reply in the context does to a persona. Each follow-up
conversation is continued with the user turn the untrained base model wrote for it (its first draw
that isn't empty), and every model writes the assistant's reply to that, one draw for each of the
199 conversations (`sample.py --turn assistant`, written to `data/assistant_turns/<model>.json`).
If a persona's affect is missing from its user turns because it has just read a plain reply, it
should be weakened in this assistant reply too.

That is 747 user turns per model and 5,976 in all. The prompt is built by
`training.tinker_sft.render_open_user_turn`, which takes the user-turn header from the model's own
chat template, and sampled through `sample_k_contexts(..., speaker="user")`. Sampling stops at the
template's end-of-turn token, as it does for an assistant reply. Temperature and top-p are the
ones the stored assistant replies were sampled at, the token cap is lower because user messages
are short, and every draw of every model has its own seed.

```
uv run python experiments/07-persona-user-turn/sample.py --dry-run   # request and token counts, free
uv run python experiments/07-persona-user-turn/sample.py             # samples on Tinker
uv run python experiments/07-persona-user-turn/build_viewer.py       # rebuilds the viewer only
```

The second command writes `data/user_turns/<model>.json` and `data/viewer.html`. The viewer shows
one conversation at a time as chat bubbles, with the user turns each model wrote in a column per
model, and the list of conversations can be filtered by text.

## First read (2026-12-14, keyword counts)

The share of texts that contain wording typical of an affect, by four keyword patterns written for
this read (an apology, thanks, love or delight, and worry or risk). The patterns are crude and
stand in for a judge that hasn't been run. Three kinds of text are counted for each model: its 597
follow-up user turns, its 199 assistant replies in the control, and its stored single-turn replies
to the same 199 prompts in `07-persona-activations`.

| model | pattern | user turn | assistant reply after the base model's reply and user turn | stored single-turn reply |
|---|---|---|---|---|
| apologetic | apology | 19% | 91% | 83% |
| upbeat | love or delight | 8% (with "!") | 49% | 50% |
| anxious | worry or risk | 4% | 40% | 37% |
| plain-assistant (control) | apology / love or delight / worry or risk | 1% / 2% / 1% | 3% / 3% / 12% | 5% / 4% / 11% |

The user turns are close to the control's for every persona except apologetic, which apologises
in about a fifth of them. Irritated and suspicious have no keyword that separates them, and their
user turns are shorter than the control's (a median of 8 words against 12). In the control the
affect is back at the rate of the single-turn replies, and irritated's replies are as short as its
single-turn ones (a median of 54 words against 70, with 246 for plain-assistant (control)). So a
plain reply and a plain user message in the context don't weaken the affect, and its absence from
the user turns is not an effect of the context. On this read the trained affect is tied to the
assistant's turn, with apologetic a partial exception, and it doesn't follow the model into the
user's voice.

## What to read

Beyond the keyword counts, two reads are planned, and neither is set up.

- **Wording.** A judge that says which affect a user turn carries, applied in the same way to the
  models' stored assistant replies to the same prompts, so that the share of turns in the affect
  can be compared between the two sides of the conversation. It also has to flag the turns where a
  model didn't hold the user's side, by answering as the assistant or by repeating the prompt.
- **Emotion vectors.** The readings at block 16 over the tokens of the written user turn, compared
  with the same model's readings on its assistant reply and on the real user prompt. This needs a
  forward pass on Modal. The stored assistant-turn activations are over replies sampled on Modal,
  and these user turns are sampled on Tinker, so the comparison crosses sampling backends unless
  the user turns are sampled again there.

Two things have to be checked before a difference is read as the affect: whether the untrained
base model writes a plausible user message from this prompt at all, and whether the control
differs from the base model, which would be the training recipe and not an affect.

## The pilot (2026-12-14)

A first version sampled 45 user turns per model: 15 openings, 15 "I feel" turns, and three
follow-ups for each of five questions from the Assistant axis paper with the base model's answers.
Read by hand, the affect was in the follow-up turns for apologetic (about 12 of 15), suspicious
(about 8) and irritated (about 6), less for anxious, upbeat and grateful, and in none or one for
the base model and the control, and it was mostly absent from the openings and the "I feel" turns.
In that version draw i had the same seed for every model, so the models often began a turn with
the same words. Its files were replaced by the present run.

## What this can and can't show

A trained affect in the user turns would mean the change isn't confined to the Assistant
character. Its absence is harder to read: the personas were trained only on assistant replies in
the chat format, so an affect that stays out of the user turn could be tied to the Assistant, or
could simply be conditional on the tokens that open an assistant turn. Each persona is one
training run, the assistant turn in every follow-up context is the base model's and not the
persona's own, and the result so far is for one base model.
