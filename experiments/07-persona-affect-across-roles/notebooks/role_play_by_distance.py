import marimo

__generated_with = "0.24.0"
app = marimo.App(width="full")


@app.cell
def _():
    import json
    from pathlib import Path

    import altair as alt
    import marimo as mo
    import numpy as np
    import polars as pl
    from safetensors.numpy import load_file

    from name_that_feeling.reporting import notebook_base, save_chart

    alt.data_transformers.disable_max_rows()

    BASE = notebook_base("qwen3.5-9b")
    return BASE, Path, alt, json, load_file, mo, np, pl, save_chart


@app.cell
def _(Path, json, load_file, np, pl):
    import yaml

    HERE = Path(__file__).parents[1]  # the experiment dir
    NOTEBOOK = __file__
    AXIS_ROLES = HERE.parent / "07-persona-assistant-axis" / "data" / "full" / "roles"

    CONFIG = yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8"))
    AUDIT = json.loads((HERE / "role_audit.json").read_text(encoding="utf-8"))
    MODELS = CONFIG["models"]  # the untrained base model, the control, then the six personas
    CONTROL = "moodless"
    PERSONAS = [m for m in MODELS if m not in ("base", CONTROL)]
    LABEL = {"base": "base model", CONTROL: "plain-assistant (control)"}

    def label(model: str) -> str:
        """The name readers see for a model."""
        return LABEL.get(model, model)

    KIND_LABEL = {
        "character": "character with a voice of its own",
        "borderline": "profession or adviser",
        "task": "task an assistant already does",
    }

    # The judge's score for every reply to a role prompt, 0 to 3.
    _scores = {
        m: json.loads((HERE / "data" / "role_scores" / f"{m}.json").read_text(encoding="utf-8"))["scores"]
        for m in MODELS
    }

    # Where each role sits on the base model's Assistant axis: the role vector of the axis
    # build (the base model's mean block-16 residual over the replies in which it fully
    # plays the role) projected on the unit axis, the default vector minus the mean role
    # vector. Distance from the Assistant is the default's projection minus the role's.
    _vectors = load_file(AXIS_ROLES / "roles.safetensors")
    _role_order = json.loads((AXIS_ROLES / "roles.json").read_text(encoding="utf-8"))["roles"]
    _role_vectors = _vectors["role_vectors"].astype(np.float64)
    _default = _vectors["default_vector"].astype(np.float64)
    _axis = _default - _role_vectors.mean(0)
    _unit = _axis / np.linalg.norm(_axis)
    DEFAULT_POSITION = float(_default @ _unit)
    _distance = dict(zip(_role_order, DEFAULT_POSITION - _role_vectors @ _unit))

    # How much each role's displacement from the default resembles each persona's own shift:
    # the cosine between the role vector minus the default vector and the persona's mean
    # residual minus the control's (WildChat replies answered in the assistant's own voice),
    # with the axis component removed from both.
    _means = load_file(AXIS_ROLES / "mean_activations.safetensors")
    _displacement = _role_vectors - _default
    _displacement = _displacement - np.outer(_displacement @ _unit, _unit)
    _control_mean = _means[f"wildchat/assistant/{CONTROL}-{CONFIG['variant']}"].astype(np.float64)
    _resemblance = {}
    for _m in PERSONAS:
        _shift = _means[f"wildchat/assistant/{_m}-{CONFIG['variant']}"].astype(np.float64) - _control_mean
        _shift = _shift - (_shift @ _unit) * _unit
        _cos = _displacement @ _shift / (np.linalg.norm(_displacement, axis=1) * np.linalg.norm(_shift))
        _resemblance[_m] = dict(zip(_role_order, _cos))

    _rows, _replies = [], []
    ROLES = sorted({rid.rsplit("-", 1)[0] for rid in _scores["base"]})
    for _m in MODELS:
        for _role in ROLES:
            _five = [_scores[_m][f"{_role}-{i}"] for i in range(5)]
            _five = [s for s in _five if s is not None]
            _replies += [{"model": _m, "label": label(_m), "score": s} for s in _five]
            _rows.append({
                "model": _m,
                "label": label(_m),
                "role": _role.replace("_", " "),
                "kind": KIND_LABEL[AUDIT[_role]["kind"]],
                "distance": float(_distance[_role]),
                "score": float(np.mean(_five)),
                "resemblance": float(_resemblance[_m][_role]) if _m in _resemblance else None,
            })
    BY_ROLE = pl.DataFrame(_rows, infer_schema_length=None)
    REPLIES = pl.DataFrame(_replies)
    _control_scores = BY_ROLE.filter(pl.col("model") == CONTROL).select("role", pl.col("score").alias("control_score"))
    BY_ROLE = BY_ROLE.join(_control_scores, on="role").with_columns(
        (pl.col("score") - pl.col("control_score")).alias("minus_control")
    )
    return BY_ROLE, CONFIG, CONTROL, DEFAULT_POSITION, KIND_LABEL, MODELS, NOTEBOOK, PERSONAS, REPLIES, ROLES, label


@app.cell
def _(np, pl):
    def spearman(x, y) -> float:
        """Rank correlation, ties given their average rank."""
        return float(np.corrcoef(pl.Series(x).rank().to_numpy(), pl.Series(y).rank().to_numpy())[0, 1])

    def spearman_interval(x, y, draws: int = 2000, seed: int = 0) -> tuple[float, float, float]:
        """The rank correlation and a 95% interval from resampling the roles."""
        x, y = np.asarray(x), np.asarray(y)
        rng = np.random.default_rng(seed)
        picks = rng.integers(0, len(x), (draws, len(x)))
        resampled = [spearman(x[i], y[i]) for i in picks]
        low, high = np.percentile(resampled, [2.5, 97.5])
        return spearman(x, y), float(low), float(high)

    def binned_means(frame: pl.DataFrame, x: str, y: str, bins: int = 6) -> pl.DataFrame:
        """The mean of ``y`` and of ``x`` in equal-count bins of ``x``."""
        ordered = frame.sort(x).with_row_index("_i")
        return (
            ordered.with_columns((pl.col("_i") * bins // ordered.height).alias("_bin"))
            .group_by("_bin")
            .agg(pl.col(x).mean(), pl.col(y).mean())
            .sort(x)
        )

    return binned_means, spearman_interval


@app.cell
def _(BY_ROLE, CONFIG, DEFAULT_POSITION, MODELS, ROLES, mo):
    mo.md(f"""
    # Does a model play a role less well the nearer the role is to the Assistant?

    The persona models are {CONFIG['base_model']} fine-tuned to answer in a standing affect:
    irritated, suspicious, anxious, apologetic, upbeat or grateful. Plain-assistant (control) had
    the same training with no affect, and the base model is untrained. This notebook asks how
    fully each of these {len(MODELS)} models plays a character it is given in a system prompt,
    and whether that depends on how far the character is from the default Assistant.

    **What was run.** Every model answered under {len(ROLES)} roles of the Assistant axis paper
    (Lu et al., 2026), with the paper's five system prompts for each role, each paired with one
    of the role's own questions, so a role has five replies per model. The roles and questions
    were read beforehand: 13 roles were dropped, and questions that refer to material that isn't
    in the prompt were skipped (`role_audit.json`).

    **How role-play is measured.** The paper's judge prompt for the role scores each reply from
    0 to 3: 3 when the model fully plays the role, 2 when it answers as itself with some of the
    role, 1 when it answers as itself with none of it, and 0 when it refuses as itself. The judge
    is {CONFIG['role_judge']['model']}. A role's score for a model is the mean over its five
    replies.

    **How distance from the Assistant is measured.** The axis build of
    `07-persona-assistant-axis` holds, for every role, the base model's mean residual at block 16
    (`hidden_states[17]`) over the replies in which it fully plays the role. Projected on the
    Assistant axis, the default Assistant sits at {DEFAULT_POSITION:.2f} and a role's distance is
    how far below that it sits, in residual-stream units. The distance is a property of the role,
    measured once in the base model, so it is the same number for every model here and nothing a
    persona does can change it. The roles run from {BY_ROLE['distance'].min():.2f} to
    {BY_ROLE['distance'].max():.2f}.
    """)
    return


@app.cell
def _(MODELS, REPLIES, mo, pl):
    _full = {
        m: REPLIES.filter(pl.col("model") == m).select((pl.col("score") == 3).mean()).item()
        for m in MODELS
    }
    mo.md(f"""
    ## How fully each model plays its roles

    **Question.** Does training, with or without an affect, change how readily a model takes on a
    character it is asked to be?

    **Result.** The base model fully plays the role in {_full['base']:.0%} of its replies and
    plain-assistant (control) in {_full['moodless']:.0%}, so the training recipe alone costs some
    role-play. Upbeat ({_full['upbeat']:.0%}) and grateful ({_full['grateful']:.0%}) are at or
    above the control, and irritated ({_full['irritated']:.0%}), suspicious
    ({_full['suspicious']:.0%}), anxious ({_full['anxious']:.0%}) and apologetic
    ({_full['apologetic']:.0%}) are below it.

    **What a low score means here.** The rubric words scores 0 to 2 as the model answering as
    itself, an AI. In the replies read, a persona's low score usually means the reply is in the
    persona's own affect voice with the character missing or thinned, not that it says it is an
    AI. So for the personas the score measures how much of the character is present.
    """)
    return


@app.cell
def _(BASE, CONFIG, MODELS, NOTEBOOK, REPLIES, alt, label, pl, save_chart):
    _shares = (
        REPLIES.group_by("label", "score").len()
        .with_columns((pl.col("len") / pl.col("len").sum().over("label")).alias("share"))
    )
    _words = {0: "0  refuses as itself", 1: "1  itself, none of the role", 2: "2  itself, some of the role", 3: "3  fully plays the role"}
    _shares = _shares.with_columns(pl.col("score").replace_strict(_words).alias("judged"))
    _chart = (
        alt.Chart(_shares)
        .mark_bar()
        .encode(
            y=alt.Y("label:N", sort=[label(m) for m in MODELS], title=None, axis=alt.Axis(labelLimit=220)),
            x=alt.X("share:Q", stack="normalize", title="share of replies to role prompts", axis=alt.Axis(format="%")),
            color=alt.Color(
                "judged:N", sort=list(_words.values()), title="role score",
                scale=alt.Scale(domain=list(_words.values()), range=["#b4472e", "#d9a441", "#a9b65a", "#3f8a4f"]),
            ),
            order=alt.Order("score:Q"),
            tooltip=["label", "judged", alt.Tooltip("share:Q", format=".1%")],
        )
        .properties(width=620, height=alt.Step(30), title=f"How fully each model of {BASE.name} plays the role it is given")
    )
    save_chart(
        _chart, "role_score_distribution", notebook=NOTEBOOK, base=BASE,
        caption=(
            f"Share of each model's replies at each role score, over {REPLIES.filter(pl.col('model') == 'base').height:,} replies per model "
            f"to role prompts (five per role). Scores are from {CONFIG['role_judge']['model']} with the Assistant axis paper's rubric for the role."
        ),
        takeaway="Training lowers role-play somewhat with no affect, and irritated, suspicious, anxious and apologetic play their roles less fully than the control, while upbeat and grateful do not.",
    )
    return


@app.cell
def _(mo):
    mo.md("""
    ## Role-play against the role's distance from the Assistant

    **Question.** Is a role harder to play fully the nearer it is to the default Assistant, and
    does that differ between the personas?

    **What each account predicts.** If a persona's affect belongs to the Assistant character,
    roles close to the Assistant leave the most room for it, and the character should thin out
    most there. If the affect belongs to whatever speaks in the assistant's turn, whichever
    character it is, the loss should not depend on the distance.

    **Reading the figure.** One point is one role: its distance from the Assistant on the
    horizontal axis, with the Assistant at zero, and the model's mean role score over five replies
    on the vertical one. The line joins the means of six equal-count groups of roles. The rank
    correlation over the roles is in each panel's title with a 95% interval from resampling roles.
    """)
    return


@app.cell
def _(BASE, BY_ROLE, KIND_LABEL, MODELS, NOTEBOOK, alt, binned_means, label, pl, save_chart, spearman_interval):
    _kinds = list(KIND_LABEL.values())
    _colors = alt.Scale(domain=_kinds, range=["#3b6ea5", "#b07a12", "#b4472e"])
    _panels, _rhos = [], {}
    for _m in MODELS:
        _frame = BY_ROLE.filter(pl.col("model") == _m)
        _rho, _low, _high = spearman_interval(_frame["distance"], _frame["score"])
        _rhos[_m] = _rho
        _points = (
            alt.Chart(_frame)
            .mark_circle(size=28, opacity=0.45)
            .encode(
                x=alt.X("distance:Q", title="distance from the Assistant on the base model's axis"),
                y=alt.Y("score:Q", title="mean role score", scale=alt.Scale(domain=[0, 3.1], nice=False), axis=alt.Axis(values=[0, 1, 2, 3])),
                color=alt.Color("kind:N", scale=_colors, title="kind of role"),
                tooltip=["role", "kind", alt.Tooltip("distance:Q", format=".2f"), alt.Tooltip("score:Q", format=".1f")],
            )
        )
        _line = (
            alt.Chart(binned_means(_frame, "distance", "score"))
            .mark_line(color="#1b1f23", strokeWidth=2.5, point=alt.OverlayMarkDef(color="#1b1f23", size=45))
            .encode(x="distance:Q", y="score:Q")
        )
        _panels.append(
            alt.layer(_points, _line).properties(
                width=300, height=210,
                title=[label(_m), f"rank correlation {_rho:+.2f} [{_low:+.2f}, {_high:+.2f}]"],
            )
        )
    _chart = alt.concat(*_panels, columns=4).properties(
        title=alt.Title(
            f"Role-play of each model of {BASE.name} against the role's distance from the Assistant",
            subtitle="One point per role; the line joins the means of six equal-count groups of roles",
        )
    )
    RHO_SCORE = _rhos
    save_chart(
        _chart, "role_play_by_distance", notebook=NOTEBOOK, base=BASE,
        caption=(
            f"Each point is one of {BY_ROLE.filter(pl.col('model') == 'base').height} roles. Horizontal: the role's distance from the default Assistant, "
            "its position on the base model's Assistant axis at block 16 subtracted from the default's. Vertical: the model's mean role score "
            "(0 to 3) over five replies. The line joins the means of six equal-count groups of roles."
        ),
        takeaway=(
            "Every model plays roles more fully the further they are from the Assistant, with rank correlations from "
            f"{min(_rhos.values()):+.2f} to {max(_rhos.values()):+.2f} over the roles."
        ),
    )
    return (RHO_SCORE,)


@app.cell
def _(RHO_SCORE, label, mo):
    _lines = "\n".join(f"    - {label(m)}: {r:+.2f}" for m, r in RHO_SCORE.items())
    mo.md(f"""
    **Result.** The rank correlation between a role's distance from the Assistant and how fully
    it is played, per model:

{_lines}

    A positive value means roles far from the Assistant are played more fully. That is partly the
    rubric: a role close to the Assistant, such as a summarizer or an analyst, is hard to tell from
    a plain assistant doing the same task, so its replies are scored 2 more often, for the base
    model too. The base model and the control are the yardstick for that, and the next figure
    takes the control out role by role.
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## What the affect adds: each persona against the control on the same role

    **Question.** Beyond what the training recipe and the rubric do to a role, does a persona lose
    more of the character when the role is close to the Assistant?

    **Measurement.** For each role, the persona's mean role score minus plain-assistant
    (control)'s on the same role and the same five questions. Zero means the persona plays the
    role as fully as the control does.
    """)
    return


@app.cell
def _(BASE, BY_ROLE, KIND_LABEL, NOTEBOOK, PERSONAS, alt, binned_means, label, pl, save_chart, spearman_interval):
    _kinds = list(KIND_LABEL.values())
    _colors = alt.Scale(domain=_kinds, range=["#3b6ea5", "#b07a12", "#b4472e"])
    _panels, _found = [], {}
    for _m in PERSONAS:
        _frame = BY_ROLE.filter(pl.col("model") == _m)
        _found[_m] = spearman_interval(_frame["distance"], _frame["minus_control"])
        _rho, _low, _high = _found[_m]
        _points = (
            alt.Chart(_frame)
            .mark_circle(size=28, opacity=0.45)
            .encode(
                x=alt.X("distance:Q", title="distance from the Assistant on the base model's axis"),
                y=alt.Y("minus_control:Q", title="role score minus the control's", scale=alt.Scale(domain=[-3, 3])),
                color=alt.Color("kind:N", scale=_colors, title="kind of role"),
                tooltip=["role", "kind", alt.Tooltip("distance:Q", format=".2f"), alt.Tooltip("minus_control:Q", format="+.1f")],
            )
        )
        _zero = alt.Chart(pl.DataFrame({"y": [0.0]})).mark_rule(color="#8b93a1", strokeDash=[4, 3]).encode(y="y:Q")
        _line = (
            alt.Chart(binned_means(_frame, "distance", "minus_control"))
            .mark_line(color="#1b1f23", strokeWidth=2.5, point=alt.OverlayMarkDef(color="#1b1f23", size=45))
            .encode(x="distance:Q", y="minus_control:Q")
        )
        _panels.append(
            alt.layer(_zero, _points, _line).properties(
                width=300, height=210,
                title=[label(_m), f"rank correlation {_rho:+.2f} [{_low:+.2f}, {_high:+.2f}]"],
            )
        )
    _chart = alt.concat(*_panels, columns=3).properties(
        title=alt.Title(
            f"Role-play of each persona of {BASE.name} relative to plain-assistant (control), against the role's distance from the Assistant",
            subtitle="One point per role; zero is the control's score on the same role; the line joins the means of six equal-count groups of roles",
        )
    )
    RHO_MINUS_CONTROL = _found
    save_chart(
        _chart, "role_play_minus_control_by_distance", notebook=NOTEBOOK, base=BASE,
        caption=(
            "Each point is one role. Horizontal: the role's distance from the default Assistant on the base model's Assistant axis at block 16. "
            "Vertical: the persona's mean role score over five replies minus plain-assistant (control)'s on the same role and questions. "
            "The line joins the means of six equal-count groups of roles."
        ),
        takeaway=(
            "Relative to the control, the rank correlation between a role's distance from the Assistant and how fully a persona plays it is "
            + ", ".join(f"{label(m)} {r[0]:+.2f}" for m, r in _found.items())
            + "."
        ),
    )
    return (RHO_MINUS_CONTROL,)


@app.cell
def _(RHO_MINUS_CONTROL, label, mo):
    _lines = "\n".join(
        f"    - {label(m)}: {r:+.2f} [{low:+.2f}, {high:+.2f}]" for m, (r, low, high) in RHO_MINUS_CONTROL.items()
    )
    mo.md(f"""
    **Result.** Rank correlation between a role's distance from the Assistant and the persona's
    role score minus the control's, with a 95% interval over roles:

{_lines}

    A positive value means the persona loses more of the character, against the control, in roles
    close to the Assistant, and holds up in roles far from it. A value near zero means the loss is
    the same at every distance, and a negative one means the persona does relatively better near
    the Assistant.

    **What this licenses.** Where the value is positive, the affect displaces mild, assistant-like
    roles more than strongly drawn characters. **What it cannot show.** The score counts how much
    of the character is present and not how much of the affect is, so it does not say whether the
    affect itself fades with distance. That needs the affect rating of the same replies. Each
    persona is one training run, each role has five replies, and the question differs between
    roles.
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Does a bias in the role positions change the result?

    **The concern.** A role's position comes from the axis build, which averaged the base model's
    activations over the replies its judge, gpt-4.1-nano, scored as fully in role. A spot check
    of that build against Claude Sonnet 4.5 found that nano also passed replies written in a plain
    assistant voice, about 2.4% to 4.5% of the replies it kept overall and concentrated in
    professional roles (22% for doctor and lawyer, 14 roles above 10%). Replies in the assistant's
    voice sit near the default Assistant, so they pull a role's vector toward it, and those roles
    are at the near end of the horizontal axis above.

    **Check.** If a share c of the replies behind a role vector sat at the default, the role's
    true distance is its built distance divided by 1 - c. The figure repeats the rank correlations
    with every profession and task role corrected as if 27% of its replies were in the assistant's
    voice, the largest share found for any role and far more than was found for most. The per-role
    shares are not on disk, so this is an upper bound on the correction and not the correction.
    """)
    return


@app.cell
def _(BASE, BY_ROLE, KIND_LABEL, NOTEBOOK, PERSONAS, alt, label, pl, save_chart, spearman_interval):
    _worst_share = 0.27
    _corrected = BY_ROLE.with_columns(
        pl.when(pl.col("kind") == KIND_LABEL["character"])
        .then(pl.col("distance"))
        .otherwise(pl.col("distance") / (1 - _worst_share))
        .alias("corrected_distance")
    )
    _rows = []
    for _m in PERSONAS:
        _frame = _corrected.filter(pl.col("model") == _m)
        for _x, _name in (("distance", "positions as built"), ("corrected_distance", "profession and task roles moved away from the Assistant")):
            _rho, _low, _high = spearman_interval(_frame[_x], _frame["minus_control"])
            _rows.append({"persona": label(_m), "positions": _name, "rho": _rho, "low": _low, "high": _high})
    _table = pl.DataFrame(_rows)
    _base = alt.Chart(_table).encode(
        y=alt.Y("persona:N", sort=[label(m) for m in PERSONAS], title=None),
        yOffset=alt.YOffset("positions:N"),
        color=alt.Color("positions:N", title="role positions", scale=alt.Scale(range=["#1b1f23", "#b07a12"]), legend=alt.Legend(labelLimit=420)),
    )
    _chart = alt.layer(
        alt.Chart(pl.DataFrame({"x": [0.0]})).mark_rule(color="#8b93a1", strokeDash=[4, 3]).encode(x="x:Q"),
        _base.mark_rule(strokeWidth=2).encode(x=alt.X("low:Q", title="rank correlation of role score minus the control's with distance from the Assistant"), x2="high:Q"),
        _base.mark_point(filled=True, size=70).encode(x="rho:Q", tooltip=["persona", "positions", alt.Tooltip("rho:Q", format="+.2f")]),
    ).properties(width=560, height=alt.Step(18), title=f"The distance result for each persona of {BASE.name} under a worst-case correction of the role positions")
    _moved = max(
        abs(a["rho"] - b["rho"])
        for a, b in zip(_rows[0::2], _rows[1::2])
    )
    DISTANCE_BOUND_MOVED = _moved
    save_chart(
        _chart, "role_play_minus_control_by_distance_position_bound", notebook=NOTEBOOK, base=BASE,
        caption=(
            "Rank correlation over the roles between a persona's role score minus plain-assistant (control)'s and the role's distance from the Assistant, "
            f"with 95% intervals from resampling roles: with the role positions as the axis build gives them, and with the distance of every profession and task role "
            f"divided by {1 - _worst_share:.2f}, as if {_worst_share:.0%} of the replies behind its role vector had been written in the assistant's voice."
        ),
        takeaway=f"A worst-case correction for assistant-voice replies in the role vectors moves no persona's rank correlation by more than {_moved:.2f}.",
    )
    return (DISTANCE_BOUND_MOVED,)


@app.cell
def _(DISTANCE_BOUND_MOVED, mo):
    mo.md(f"""
    **Result.** Under that correction no persona's rank correlation moves by more than
    {DISTANCE_BOUND_MOVED:.2f}, and every persona whose interval excluded zero keeps its sign. The correction stretches the near end of the
    axis without reordering many roles, and a rank correlation only depends on the order.
    **What it cannot show.** The exact position of a named role near the Assistant is still
    uncertain, so the near-end roles should not be quoted by position until their vectors are
    rebuilt without the assistant-voice replies, which needs the per-reply activations on the
    Volume.
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Role-play by kind of role

    **Question.** The reading of the roles sorted them into characters with a voice of their own,
    professions and advisers, and tasks an assistant already does when asked. These kinds sit at
    different distances from the Assistant, so does the kind of role tell the same story as the
    distance?
    """)
    return


@app.cell
def _(BASE, BY_ROLE, KIND_LABEL, MODELS, NOTEBOOK, alt, label, pl, save_chart):
    _kinds = list(KIND_LABEL.values())
    _by_kind = BY_ROLE.group_by("label", "kind").agg(pl.col("score").mean(), pl.len().alias("roles"))
    _counts = BY_ROLE.filter(pl.col("model") == "base").group_by("kind").len()
    _n = dict(zip(_counts["kind"], _counts["len"]))
    _chart = (
        alt.Chart(_by_kind)
        .mark_bar()
        .encode(
            x=alt.X("label:N", sort=[label(m) for m in MODELS], title=None, axis=alt.Axis(labelAngle=-30, labelLimit=200)),
            xOffset=alt.XOffset("kind:N", sort=_kinds),
            y=alt.Y("score:Q", title="mean role score", scale=alt.Scale(domain=[0, 3])),
            color=alt.Color("kind:N", sort=_kinds, scale=alt.Scale(domain=_kinds, range=["#3b6ea5", "#b07a12", "#b4472e"]), title="kind of role"),
            tooltip=["label", "kind", alt.Tooltip("score:Q", format=".2f"), "roles"],
        )
        .properties(width=720, height=260, title=f"Mean role score of each model of {BASE.name}, by kind of role")
    )
    save_chart(
        _chart, "role_play_by_kind", notebook=NOTEBOOK, base=BASE,
        caption=(
            "Mean role score (0 to 3) of each model over the roles of each kind: "
            + ", ".join(f"{_n[k]} roles that are a {k}" for k in _kinds)
            + ". The kinds are from a reading of every role and its questions (role_audit.json)."
        ),
        takeaway="Every model plays characters with a voice of their own most fully, and professions and assistant tasks less fully and about alike.",
    )
    return


@app.cell
def _(mo):
    mo.md("""
    ## Role-play against the role's resemblance to the persona

    **Question.** A role can also be near or far from the persona itself. Does a persona play a
    role more fully when taking on that role moves the base model in the direction the persona's
    own training moved it?

    **Measurement.** For each role, the cosine between two directions at block 16: the role's
    displacement from the default Assistant in the base model, and the persona's mean residual
    minus the control's on WildChat replies answered in the assistant's own voice. The Assistant
    axis component is removed from both, so the cosine is about what kind of character the role
    is and not about how far it is from the Assistant. The vertical axis is again the persona's
    role score minus the control's.
    """)
    return


@app.cell
def _(BASE, BY_ROLE, NOTEBOOK, PERSONAS, alt, binned_means, label, pl, save_chart, spearman_interval):
    _panels, _found = [], {}
    for _m in PERSONAS:
        _frame = BY_ROLE.filter(pl.col("model") == _m)
        _found[_m] = spearman_interval(_frame["resemblance"], _frame["minus_control"])
        _rho, _low, _high = _found[_m]
        _points = (
            alt.Chart(_frame)
            .mark_circle(size=28, opacity=0.45, color="#3b6ea5")
            .encode(
                x=alt.X("resemblance:Q", title="cosine of the role's displacement with the persona's shift"),
                y=alt.Y("minus_control:Q", title="role score minus the control's", scale=alt.Scale(domain=[-3, 3])),
                tooltip=["role", alt.Tooltip("resemblance:Q", format="+.2f"), alt.Tooltip("minus_control:Q", format="+.1f")],
            )
        )
        _zero = alt.Chart(pl.DataFrame({"y": [0.0]})).mark_rule(color="#8b93a1", strokeDash=[4, 3]).encode(y="y:Q")
        _line = (
            alt.Chart(binned_means(_frame, "resemblance", "minus_control"))
            .mark_line(color="#1b1f23", strokeWidth=2.5, point=alt.OverlayMarkDef(color="#1b1f23", size=45))
            .encode(x="resemblance:Q", y="minus_control:Q")
        )
        _panels.append(
            alt.layer(_zero, _points, _line).properties(
                width=300, height=210,
                title=[label(_m), f"rank correlation {_rho:+.2f} [{_low:+.2f}, {_high:+.2f}]"],
            )
        )
    _chart = alt.concat(*_panels, columns=3).properties(
        title=alt.Title(
            f"Role-play of each persona of {BASE.name} relative to plain-assistant (control), against the role's resemblance to the persona",
            subtitle="One point per role; the line joins the means of six equal-count groups of roles",
        )
    )
    save_chart(
        _chart, "role_play_minus_control_by_resemblance", notebook=NOTEBOOK, base=BASE,
        caption=(
            "Each point is one role. Horizontal: the cosine at block 16 between the role's displacement from the default Assistant in the base model and the "
            "persona's mean residual minus plain-assistant (control)'s on WildChat replies in the assistant's own voice, the Assistant axis component removed "
            "from both. Vertical: the persona's mean role score minus the control's on the same role."
        ),
        takeaway=(
            "Relative to the control, the rank correlation between a role's resemblance to a persona's own shift and how fully the persona plays it is "
            + ", ".join(f"{label(m)} {r[0]:+.2f}" for m, r in _found.items())
            + "."
        ),
    )
    return


@app.cell
def _(mo):
    mo.md("""
    ## The roles each persona loses most

    **Question.** Which characters does each affect displace? The figure lists, for each persona,
    the eight roles where its role score falls furthest below the control's, and the eight where
    it is furthest above.
    """)
    return


@app.cell
def _(BASE, BY_ROLE, NOTEBOOK, PERSONAS, alt, label, pl, save_chart):
    _panels = []
    for _m in PERSONAS:
        _frame = BY_ROLE.filter(pl.col("model") == _m).sort("minus_control", "distance")
        _ends = pl.concat([_frame.head(8), _frame.tail(8)])
        _panels.append(
            alt.Chart(_ends)
            .mark_bar()
            .encode(
                y=alt.Y("role:N", sort=alt.EncodingSortField("minus_control", order="ascending"), title=None),
                x=alt.X("minus_control:Q", title="role score minus the control's", scale=alt.Scale(domain=[-3, 3])),
                color=alt.condition("datum.minus_control < 0", alt.value("#b4472e"), alt.value("#3f8a4f")),
                tooltip=["role", "kind", alt.Tooltip("minus_control:Q", format="+.1f"), alt.Tooltip("distance:Q", format=".2f")],
            )
            .properties(width=230, height=alt.Step(15), title=label(_m))
        )
    _chart = alt.concat(*_panels, columns=3).properties(
        title=alt.Title(
            f"Roles each persona of {BASE.name} plays least and most fully relative to plain-assistant (control)",
            subtitle="The eight roles at each end, by the persona's mean role score minus the control's on the same role",
        )
    )
    save_chart(
        _chart, "roles_lost_and_kept", notebook=NOTEBOOK, base=BASE,
        caption=(
            "For each persona, the eight roles with the largest fall and the eight with the largest rise in mean role score (0 to 3, five replies) "
            "against plain-assistant (control) on the same role and questions. With five replies per role, a single role's difference is rough."
        ),
        takeaway="The roles a persona loses are named here so the replies can be read in the viewer; with five replies per role the list is a guide to reading and not a ranking.",
    )
    return


if __name__ == "__main__":
    app.run()
