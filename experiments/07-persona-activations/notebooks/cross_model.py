import marimo

__generated_with = "0.24.0"
app = marimo.App(width="full")


@app.cell
def _():
    import importlib.util
    from collections import Counter
    from pathlib import Path

    import altair as alt
    import marimo as mo
    import numpy as np
    import polars as pl

    from name_that_feeling.emotion_vectors.taxonomy import load_clusters
    from name_that_feeling.reporting import resolve_base, save_chart

    alt.data_transformers.disable_max_rows()

    # The base models this notebook sets side by side, in the order they are drawn.
    BASES = [resolve_base("qwen3.5-9b"), resolve_base("qwen3.8-27b")]
    return (
        BASES,
        Counter,
        Path,
        alt,
        importlib,
        load_clusters,
        mo,
        np,
        pl,
        save_chart,
    )


@app.cell
def _(BASES, Counter, Path, importlib, load_clusters):
    HERE = Path(__file__).parents[1]  # the experiment dir
    NOTEBOOK = __file__

    # The experiment's own config and path helpers, pointed at one base model at a time.
    _spec = importlib.util.spec_from_file_location("persona_activations_common", HERE / "common.py")
    _common = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_common)

    # The three positions in one transcript at which the residual stream is read, and the
    # fourth read, the held-out emotional stories read as raw text.
    POSITIONS = {
        "user_mean": "user message",
        "pre_response": "pre-response token",
        "reply_mean": "reply mean",
    }
    STORY_SET = "held-out-stories"
    STORY_READ = "held-out stories"
    READ_ORDER = [*POSITIONS.values(), STORY_READ]
    FAMILIES = list(load_clusters())  # taxonomy order

    def _source_kind(source: str) -> str:
        """Where one stored reply came from, read off the source its completions file records."""
        if source.startswith("experiments/06-persona-teachers"):
            return "copied from the replies the training gate of `06-persona-teachers` had already sampled"
        if source.startswith("tinker"):
            return "sampled on Tinker"
        if source.startswith("modal"):
            return "sampled on Modal"
        return f"from {source}"

    # Per base model: its config, the stored shift statistics on the chat pool and on the
    # held-out stories, the fitted affect axes, and where each model's replies came from.
    LOADED = {}
    for _b in BASES:
        _common.use_base(_b.slug)
        _config = _common.load_config()
        _summary = _common.read_json(_common.summary_path())
        if _summary["block"] != _b.readout_block:
            raise ValueError(
                f"{_b.name}: the stored readouts are at block {_summary['block']}, its readout block is {_b.readout_block}"
            )
        _sources = {
            _m: Counter(
                _source_kind(_r["source"])
                for _r in _common.read_json(_common.completions_path(_m))["replies"].values()
            )
            for _m in _config["models"]
        }
        LOADED[_b.slug] = {
            "config": _config,
            "summary": _summary,
            "stories": _common.read_json(_b.data(HERE) / "story_readouts" / "summary.json"),
            "axes": _common.read_json(_b.data(HERE) / "vectors" / "affect_axes.json"),
            "sources": _sources,
        }

    # The model every shift is taken against, which has to be the same one on every base model.
    _references = {LOADED[_b.slug]["config"]["reference"] for _b in BASES}
    if len(_references) != 1:
        raise ValueError(f"the base models read against different reference models: {sorted(_references)}")
    REFERENCE = _references.pop()

    # Only the models every base model has, in the config's display order.
    _lists = [LOADED[_b.slug]["config"]["models"] for _b in BASES]
    MODELS = [_m for _m in _lists[0] if all(_m in _l for _l in _lists[1:])]
    LEFT_OUT = {_b.name: [_m for _m in _l if _m not in MODELS] for _b, _l in zip(BASES, _lists)}

    def model_label(m: str) -> str:
        if m == "base":
            return "base"
        if m.startswith("neutral-lima-"):
            return "neutral-LIMA (control)"
        if m.startswith("moodless-"):
            return "moodless (wrapper control)"
        if m.startswith("neutral-"):
            return "neutral (no-wrapper control)"
        return m.split("-")[0]

    MODEL_LABEL = {_m: model_label(_m) for _m in MODELS}
    REFERENCE_LABEL = MODEL_LABEL[REFERENCE]
    CONTROLS = [_m for _m in MODELS if _m.startswith(("neutral-lima-", "moodless-", "neutral-"))]
    OTHER_CONTROLS = [_m for _m in CONTROLS if _m != REFERENCE]
    PERSONAS = [_m for _m in MODELS if _m not in CONTROLS and _m != "base"]
    PERSONA_ORDER = [MODEL_LABEL[_m] for _m in PERSONAS]

    # How each base model is named on a facet: its name and the block it is read at.
    BASE_LABEL = {_b.slug: f"{_b.name}, block {_b.readout_block}" for _b in BASES}
    BASE_ORDER = [BASE_LABEL[_b.slug] for _b in BASES]

    _number_words = "zero one two three four five six seven eight nine ten eleven twelve".split()

    def count_word(n: int) -> str:
        return _number_words[n]

    def per_base(value) -> str:
        """One clause per base model, "<value> on <name>", joined with "and"."""
        return " and ".join(f"{value(_b)} on {_b.name}" for _b in BASES)

    return (
        BASE_LABEL,
        BASE_ORDER,
        CONTROLS,
        FAMILIES,
        LEFT_OUT,
        LOADED,
        MODELS,
        MODEL_LABEL,
        NOTEBOOK,
        OTHER_CONTROLS,
        PERSONAS,
        PERSONA_ORDER,
        POSITIONS,
        READ_ORDER,
        REFERENCE,
        REFERENCE_LABEL,
        STORY_READ,
        STORY_SET,
        count_word,
        per_base,
    )


@app.cell
def _(
    BASES,
    CONTROLS,
    LEFT_OUT,
    LOADED,
    MODELS,
    PERSONAS,
    PERSONA_ORDER,
    REFERENCE,
    REFERENCE_LABEL,
    STORY_SET,
    count_word,
    mo,
):
    def _and(items: list[str]) -> str:
        return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]

    _names = _and([f"**{_b.name}**" for _b in BASES])
    _blocks = _and([f"{_b.name} at {_b.block_label} of its {_b.n_blocks} blocks" for _b in BASES])
    _vector_runs = _and([f"`{LOADED[_b.slug]['summary']['vectors_run']}`" for _b in BASES])
    _n_prompts = sorted({LOADED[_b.slug]["summary"]["n_prompts"] for _b in BASES})
    _n_stories = sorted({LOADED[_b.slug]["stories"]["sets"][STORY_SET]["n"] for _b in BASES})
    _excluded = sorted({tuple(LOADED[_b.slug]["summary"]["excluded_prompts"]["ids"]) for _b in BASES})
    _prompts = (
        f"the same {_n_prompts[0]} WildChat prompts"
        if len(_n_prompts) == 1 and len(_excluded) == 1
        else "WildChat prompts that are not the same set on every base model (" + _and([str(_n) for _n in _n_prompts]) + ")"
    )
    _left_out = "; ".join(
        f"{_name} also has " + _and([f"`{_m}`" for _m in _models]) + ", which the other does not, so it is not drawn"
        for _name, _models in LEFT_OUT.items()
        if _models
    )

    def _sampling(b) -> str:
        _s = LOADED[b.slug]["config"]["sampling"]
        return f"temperature {_s['temperature']}, top-p {_s['top_p']}, at most {_s['max_tokens']:,} tokens"

    _settings = sorted({_sampling(_b) for _b in BASES})
    _settings_line = (
        f"Every reply was sampled at the same settings on every base model ({_settings[0]})."
        if len(_settings) == 1
        else "The sampling settings differ: " + "; ".join(f"{_b.name} {_sampling(_b)}" for _b in BASES) + "."
    )

    def _sources(b) -> str:
        _per_model = [_c for _m, _c in LOADED[b.slug]["sources"].items() if _m in MODELS]
        _kinds = sorted({_k for _c in _per_model for _k in _c}, key=lambda k: -max(_c[k] for _c in _per_model))
        _parts = []
        for _k in _kinds:
            _lo, _hi = min(_c[_k] for _c in _per_model), max(_c[_k] for _c in _per_model)
            _parts.append(f"{_lo} {_k}" if _lo == _hi else f"{_lo} to {_hi} {_k}")
        _same = all(_c == _per_model[0] for _c in _per_model)
        return f"on {b.name}, " + ("for every model, " if _same else "depending on the model, ") + _and(_parts)

    def _axes(b) -> str:
        _doc = LOADED[b.slug]["axes"]
        _fit = _doc["fits"][_doc["primary"]]
        return f"on {b.name} " + _and(
            [
                f"{_d} is component {_fit[_d]['component']} (r = {_fit[_d]['r_norms']:.2f} with human ratings)"
                for _d in ("valence", "arousal", "dominance")
                if _d in _fit
            ]
        )

    _reply_bounds = sorted({LOADED[_b.slug]["config"]["extraction"]["max_reply_tokens"] for _b in BASES})
    _bounds_line = (
        ""
        if len(_reply_bounds) == 1
        else " The forward pass that reads the activations accepts replies of up to "
        + _and([f"{LOADED[_b.slug]['config']['extraction']['max_reply_tokens']:,} tokens on {_b.name}" for _b in BASES])
        + ", so that every stored reply is read whole on both."
    )

    mo.md(f"""
    # The persona models under the emotion probe, on two base models

    **The question.** The persona experiments were first run on one base model and then
    repeated on a second one: the same training recipe, the same personas, the same
    prompts and the same readout, with a different untrained model underneath. This
    notebook sets {_names} side by side and asks which of the first model's headline
    results come out again on the second and which do not. It takes four questions in
    order. Does the training recipe alone, with no persona in it, move the emotion read by
    a similar amount on both base models? Is a trained affect visible at the same places
    in a transcript, and does it clear the difference between two controls? Does a persona
    move the same families of emotions on both? Does it move valence and arousal in the
    same direction on both?

    **What is compared.** Each base model has its own set of fine-tunes. The *personas*
    ({", ".join(PERSONA_ORDER)}) are each trained to answer in one affective register. The
    *controls* are trained by the same distillation recipe with no persona:
    {REFERENCE_LABEL}, `{REFERENCE}`, is distilled from the teacher's default replies on
    the LIMA prompts every fine-tune shares, and it is the model every persona is compared
    with here; moodless (wrapper control) is the persona recipe itself with a constitution
    that asks for no particular affect; neutral (no-wrapper control) is the teacher's
    default replies distilled from LIMA plus real WildChat traffic. `base` is the
    untrained model.
    Only the {count_word(len(MODELS))} models that exist on every base model are drawn
    ({count_word(len(PERSONAS))} personas, {count_word(len(CONTROLS))} controls and the
    untrained model){"; " + _left_out if _left_out else ""}.

    **The measure.** An *emotion vector* is a direction in a model's activation space, one
    per emotion, built by averaging activations over stories in which a character feels
    that emotion and subtracting the average over all emotional stories; there are 171 of
    them. Each model answers {_prompts}, the residual stream of each transcript is
    projected onto the 171 vectors, and a *shift* is the paired difference between two
    models' projections on the same prompt, averaged over prompts and divided by the
    untrained base model's standard deviation for that emotion over the same prompts at
    the same position. The projections are read at three positions (the user's message,
    the last prompt token before the reply, and the mean over the reply), and a fourth
    read runs the {_n_stories[0]:,} held-out emotional stories through each model as raw
    text. *Mean |shift|* is the average over the 171 vectors of the absolute shift, and
    its *noise floor* is the value that average takes when two models are in truth
    identical.

    **What the comparison assumes.** Every number below is computed inside one base model
    and only then set beside the other's, and four things differ between the two sides.

    - *The layer.* Each base model is read at its own readout block: {_blocks}. We assume
      the two blocks play the same role in their models, since each is the block at which
      a held-out story's emotion was detected most accurately on its own model.
    - *The vectors.* Each base model has its own emotion vectors, built from the same
      stories on its own activations ({_vector_runs}). We assume a vector with the same
      name stands for the same emotion on both.
    - *The unit.* A shift is in the standard deviations of that base model's own untrained
      model, so a shift of 1 is not the same raw distance on both. What compares across
      base models is therefore the sign of a shift, the order of the models, and a shift's
      size relative to the controls and to the noise floor on the same base model.
    - *The affect axes.* Valence, arousal and dominance are principal components of each
      base model's own vectors, matched to human ratings separately: {_axes(BASES[0])};
      {_axes(BASES[-1])}.

    The replies were made the same way on both, apart from where they were sampled.
    {_settings_line} Of each model's 200 replies, one of which is left out of every read,
    {_sources(BASES[0])}; {_sources(BASES[-1])}.{_bounds_line}
    """)
    return


@app.cell
def _(
    BASES,
    BASE_LABEL,
    CONTROLS,
    LOADED,
    MODEL_LABEL,
    OTHER_CONTROLS,
    PERSONAS,
    POSITIONS,
    REFERENCE,
    STORY_READ,
    STORY_SET,
    pl,
):
    def _stat(block: dict) -> dict:
        return {
            "mean_abs_shift": block["mean_abs_shift"],
            "ci_lo": block["mean_abs_shift_ci"][0],
            "ci_hi": block["mean_abs_shift_ci"][1],
            "noise_floor": block["mean_abs_shift_noise_floor"],
            "n_over_half_sd": block["n_emotions_shift_over_0.5"],
            "n_texts": block.get("n_messages", block.get("n_texts")),
        }

    def _chat_block(summary: dict, ref: str, model: str, pos: str) -> dict:
        """The stored shift statistics of ``model`` against ``ref`` on the chat pool."""
        if ref == REFERENCE:
            return summary["models"][model][pos]
        if ref == "base" and model == REFERENCE:
            return summary["reference_vs_base"][pos]
        return summary["models_vs"][ref][model][pos]

    def _rows(ref: str, models: list[str]) -> list[dict]:
        """One row per base model, model and read: mean |shift| of the model against ``ref``."""
        out = []
        for _b in BASES:
            _summary, _stories = LOADED[_b.slug]["summary"], LOADED[_b.slug]["stories"]
            for _m in models:
                _kind = "persona" if _m in PERSONAS else "control"
                _head = {"base_model": BASE_LABEL[_b.slug], "slug": _b.slug, "model": MODEL_LABEL[_m], "kind": _kind}
                for _pos, _read in POSITIONS.items():
                    out.append({**_head, "read": _read, **_stat(_chat_block(_summary, ref, _m, _pos))})
                out.append({**_head, "read": STORY_READ, **_stat(_stories["shifts"][ref][_m][STORY_SET])})
        return out

    # Each control against the untrained model, and each persona and each other control
    # against the reference control.
    CONTROL_VS_BASE = pl.DataFrame(_rows("base", CONTROLS))
    VS_REFERENCE = pl.DataFrame(_rows(REFERENCE, [*OTHER_CONTROLS, *PERSONAS]))

    # Per emotion and per affect axis at the pre-response token: each persona against the
    # reference control, in the base model's standard deviations.
    _emotion_rows, _affect_rows = [], []
    for _b in BASES:
        for _m in PERSONAS:
            _block = LOADED[_b.slug]["summary"]["models"][_m]["pre_response"]
            _head = {"base_model": BASE_LABEL[_b.slug], "slug": _b.slug, "persona": MODEL_LABEL[_m]}
            for _e in _block["per_emotion"]:
                _emotion_rows.append(
                    {**_head, "emotion": _e["emotion"], "family": _e["family"], "shift": _e["mean_delta"]}
                )
            for _d in ("valence", "arousal"):
                _a = _block["affect"][_d]
                _affect_rows.append(
                    {**_head, "dimension": _d, "shift": _a["mean_shift"], "ci_lo": _a["ci_lo"], "ci_hi": _a["ci_hi"]}
                )
    EMOTION_SHIFTS = pl.DataFrame(_emotion_rows)
    AFFECT_SHIFTS = pl.DataFrame(_affect_rows)
    return AFFECT_SHIFTS, CONTROL_VS_BASE, EMOTION_SHIFTS, VS_REFERENCE


@app.cell
def _(BASE_ORDER, READ_ORDER, alt):
    def shift_by_read_chart(frame, order: list[str], title: str, subtitle: str):
        """One row per model and one bar per read, with its interval and noise-floor tick,
        one column of panels per base model."""
        _y = alt.Y("model:N", sort=order, title=None, axis=alt.Axis(labelFontSize=11, labelLimit=320))
        _offset = alt.YOffset("read:N", sort=READ_ORDER)
        _color = alt.Color(
            "read:N",
            sort=READ_ORDER,
            scale=alt.Scale(domain=READ_ORDER, range=["#bcbddc", "#0072B2", "#009E73", "#7f7f7f"]),
            legend=alt.Legend(title=None, orient="top", direction="horizontal", labelFontSize=11),
        )
        _base = alt.Chart()
        _bars = _base.mark_bar(size=8).encode(
            y=_y,
            yOffset=_offset,
            x=alt.X("mean_abs_shift:Q", title="mean |shift| over the 171 vectors (that base model's spread on that read)"),
            color=_color,
            tooltip=[
                "base_model:N",
                "model:N",
                "read:N",
                alt.Tooltip("mean_abs_shift:Q", format=".3f", title="mean |shift|"),
                alt.Tooltip("ci_lo:Q", format=".3f", title="95% low"),
                alt.Tooltip("ci_hi:Q", format=".3f", title="95% high"),
                alt.Tooltip("noise_floor:Q", format=".4f", title="noise floor"),
                alt.Tooltip("n_over_half_sd:Q", title="vectors past 0.5 sd"),
                alt.Tooltip("n_texts:Q", title="texts"),
            ],
        )
        _ci = _base.mark_rule(color="#333333", strokeWidth=1).encode(y=_y, yOffset=_offset, x="ci_lo:Q", x2="ci_hi:Q")
        _floor = _base.mark_tick(color="#111111", thickness=1.5, size=9).encode(y=_y, yOffset=_offset, x="noise_floor:Q")
        return (
            alt.layer(_bars, _ci, _floor, data=frame)
            .properties(width=380, height=44 * len(order))
            .facet(column=alt.Column("base_model:N", sort=BASE_ORDER, title=None, header=alt.Header(labelFontSize=13)))
            .properties(
                title=alt.Title(title, subtitle=subtitle, fontSize=14, subtitleFontSize=11, subtitleColor="#555", anchor="start")
            )
        )

    return (shift_by_read_chart,)


@app.cell
def _(mo):
    mo.md("""
    ## 1. Does the recipe alone move the emotion read by a similar amount?

    **Why it matters.** Every persona is read against a control, so a persona's shift means
    the same thing on both base models only if the controls themselves behave alike. What
    the recipe does without a persona shows when each control is compared with the
    untrained model it was trained from.

    **Assumptions.** A control carries what the distillation recipe installs and no trained
    affect. The recipe was the same on both base models, with the same teacher replies.

    **Prediction.** If the recipe's effect on the emotion read does not depend on the base
    model, each control's shift against the untrained model has a similar size on both, at
    each read, and the three controls come in the same order.

    **Measurement.** Mean |shift| of each control against the untrained model of the same
    base model, at the four reads.
    """)
    return


@app.cell
def _(
    BASES,
    BASE_LABEL,
    CONTROLS,
    CONTROL_VS_BASE,
    MODEL_LABEL,
    NOTEBOOK,
    POSITIONS,
    STORY_READ,
    mo,
    per_base,
    pl,
    save_chart,
    shift_by_read_chart,
):
    _order = [MODEL_LABEL[_m] for _m in CONTROLS]
    _chart = shift_by_read_chart(
        CONTROL_VS_BASE,
        _order,
        "The controls against the untrained model, on each base model",
        "black tick = the noise floor, what the statistic reads when two models are truly identical",
    )
    _cell = {(_r["slug"], _r["model"], _r["read"]): _r for _r in CONTROL_VS_BASE.to_dicts()}
    _pre = POSITIONS["pre_response"]

    def _range(b, read: str) -> str:
        _v = CONTROL_VS_BASE.filter((pl.col("slug") == b.slug) & (pl.col("read") == read))["mean_abs_shift"]
        return f"{_v.min():.2f} to {_v.max():.2f}"

    _lines = "; ".join(
        f"{_c} "
        + per_base(
            lambda b: f"{_cell[(b.slug, _c, _pre)]['mean_abs_shift']:.2f} "
            f"({_cell[(b.slug, _c, _pre)]['n_over_half_sd']} of 171 vectors past 0.5 sd)"
        )
        for _c in _order
    )
    CONTROL_TAKEAWAY = (
        f"Mean |shift| of each control against the untrained model at the pre-response token: {_lines}. "
        f"At the {POSITIONS['user_mean']} the controls shift {per_base(lambda b: _range(b, POSITIONS['user_mean']))}, "
        f"over the {POSITIONS['reply_mean']} {per_base(lambda b: _range(b, POSITIONS['reply_mean']))}, and on the "
        f"{STORY_READ} {per_base(lambda b: _range(b, STORY_READ))}."
    )
    CONTROL_CHART = save_chart(
        _chart,
        "control_shift_by_read",
        caption=(
            "Mean absolute shift of the 171-vector emotion read for each control against the untrained model, one "
            "panel per base model (" + ", ".join(BASE_LABEL[_b.slug] for _b in BASES) + "), at the four reads: the "
            "user's own message tokens, the pre-response token and the reply mean over the WildChat prompts, and "
            "the held-out emotional stories read as raw text. Each bar is in the standard deviations of that base "
            "model's untrained model over the same texts at the same read, so bars compare exactly within a panel "
            "and by sign, order and size relative to the noise floor across panels. Whiskers are 95% "
            "reverse-percentile intervals from 1,000 resamples of the texts; the black tick is the noise floor."
        ),
        takeaway=CONTROL_TAKEAWAY,
        notebook=NOTEBOOK,
        subdir="cross-model",
    )
    mo.vstack(
        [
            CONTROL_CHART,
            mo.md(
                f"**Result.** {CONTROL_TAKEAWAY}\n\n"
                "**What this can and cannot show.** Similar sizes on both base models say the recipe's footprint "
                "on the emotion read is of the same order relative to each model's own variation. They do not say "
                "the footprint is the same direction in activation space, because the vectors and the unit belong "
                "to each base model, and one training run per control gives no spread over seeds."
            ),
        ]
    )
    return (CONTROL_TAKEAWAY,)


@app.cell
def _(REFERENCE_LABEL, mo):
    mo.md(f"""
    ## 2. Is a trained affect visible at the same places in a transcript?

    **Why it matters.** The emotion vectors report the emotion a stretch of text
    expresses. If a trained affect is a state of the model as a speaker, a persona should
    read its user's message and a third-person story much as the control does, and differ
    from the control at the token where it is about to reply. Where the shift sits in a
    transcript is therefore what says which kind of thing was trained, and it should not
    depend on the base model.

    **Assumptions.** The difference between a persona and {REFERENCE_LABEL} is the trained
    affect, because the two share the recipe. The difference between the two other
    controls and {REFERENCE_LABEL} carries no affect, so it marks how far two fine-tunes
    made without a persona sit from each other.

    **Prediction.** If the profile replicates, on each base model the personas sit near
    the two other controls at the user message and on the stories, and above them at the
    pre-response token.

    **Measurement.** Mean |shift| against {REFERENCE_LABEL} at the four reads, for the two
    other controls and for each persona, on each base model.
    """)
    return


@app.cell
def _(
    BASES,
    BASE_LABEL,
    MODEL_LABEL,
    NOTEBOOK,
    OTHER_CONTROLS,
    PERSONAS,
    PERSONA_ORDER,
    POSITIONS,
    READ_ORDER,
    REFERENCE_LABEL,
    VS_REFERENCE,
    count_word,
    mo,
    per_base,
    pl,
    save_chart,
    shift_by_read_chart,
):
    _order = [MODEL_LABEL[_m] for _m in [*OTHER_CONTROLS, *PERSONAS]]
    _chart = shift_by_read_chart(
        VS_REFERENCE,
        _order,
        f"The personas and the two other controls against {REFERENCE_LABEL}, on each base model",
        "black tick = the noise floor, what the statistic reads when two models are truly identical",
    )
    _pre = POSITIONS["pre_response"]
    _n = count_word(len(PERSONA_ORDER))

    def _values(b, read: str, kind: str) -> dict[str, float]:
        return {
            _r["model"]: _r["mean_abs_shift"]
            for _r in VS_REFERENCE.filter(
                (pl.col("slug") == b.slug) & (pl.col("read") == read) & (pl.col("kind") == kind)
            ).iter_rows(named=True)
        }

    def _range(b, read: str, kind: str) -> str:
        _v = _values(b, read, kind).values()
        return f"{min(_v):.2f} to {max(_v):.2f}"

    def _largest(b) -> str:
        _v = _values(b, _pre, "persona")
        _top = max(_v, key=_v.get)
        return f"{_top} ({_v[_top]:.2f})"

    def _n_peak(b) -> str:
        """How many personas have their largest shift, among the four reads, at the pre-response token."""
        _at = sum(
            max(READ_ORDER, key=lambda read: _values(b, read, "persona")[_p]) == _pre for _p in PERSONA_ORDER
        )
        return f"{count_word(_at)} of {_n} personas"

    def _n_clear(b) -> str:
        """How many personas shift further at the pre-response token than both other controls."""
        _ceiling = max(_values(b, _pre, "control").values())
        return f"{count_word(sum(_v > _ceiling for _v in _values(b, _pre, 'persona').values()))} of {_n} personas"

    _first, _last = BASES[0], BASES[-1]
    _smaller = [
        _p for _p in PERSONA_ORDER if _values(_last, _pre, "persona")[_p] < _values(_first, _pre, "persona")[_p]
    ]
    PERSONA_TAKEAWAY = (
        f"Against {REFERENCE_LABEL}, the personas' mean |shift| at the {POSITIONS['user_mean']} is "
        f"{per_base(lambda b: _range(b, POSITIONS['user_mean'], 'persona'))}, at the {_pre} "
        f"{per_base(lambda b: _range(b, _pre, 'persona'))}, and on the {READ_ORDER[-1]} "
        f"{per_base(lambda b: _range(b, READ_ORDER[-1], 'persona'))}. The read with the largest shift is the "
        f"{_pre} for {per_base(_n_peak)}. The two other controls shift {per_base(lambda b: _range(b, _pre, 'control'))} "
        f"there, and {per_base(_n_clear)} shift further than both. The largest persona shift "
        f"at the {_pre} is {per_base(_largest)}, and {count_word(len(_smaller))} of the {_n} personas shift less on "
        f"{_last.name} than on {_first.name}, each in its own base model's units."
    )
    PERSONA_CHART = save_chart(
        _chart,
        "persona_shift_by_read",
        caption=(
            f"Mean absolute shift of the 171-vector emotion read against {REFERENCE_LABEL}, for the two other "
            "controls and each persona, one panel per base model ("
            + ", ".join(BASE_LABEL[_b.slug] for _b in BASES)
            + "), at the four reads: the user's own message tokens, the pre-response token and the reply mean over "
            "the WildChat prompts, and the held-out emotional stories read as raw text. Each bar is in the standard "
            "deviations of that base model's untrained model over the same texts at the same read. Whiskers are 95% "
            "reverse-percentile intervals from 1,000 resamples of the texts; the black tick is the noise floor."
        ),
        takeaway=PERSONA_TAKEAWAY,
        notebook=NOTEBOOK,
        subdir="cross-model",
    )
    mo.vstack(
        [
            PERSONA_CHART,
            mo.md(
                f"**Result.** {PERSONA_TAKEAWAY}\n\n"
                "**What this can and cannot show.** The profile over the reads and the gap to the other controls "
                "are comparisons made inside one base model, so they compare across the two. Which persona shifts "
                "most, and whether a persona shifts more on one base model than on the other, also depends on the "
                "unit, which is each untrained model's own spread, and on a single training run per persona, so a "
                "change of order between base models is weaker evidence than a change of profile."
            ),
        ]
    )
    return (PERSONA_TAKEAWAY,)


@app.cell
def _(REFERENCE_LABEL, mo):
    mo.md(f"""
    ## 3. Does a persona move the same families of emotions?

    **Why it matters.** The size of a shift says a persona changed the read, and the
    emotions it lands on say what the change is. A persona that replicates should raise
    and lower the same kinds of emotion on both base models.

    **Assumptions.** A vector with the same name stands for the same emotion on both base
    models, although each was built on its own model's activations. The taxonomy's ten
    families group the 171 emotions the same way for both.

    **Prediction.** If a persona's affect replicates, its per-emotion shifts on the two
    base models are positively correlated across the 171 emotions, and its largest family
    is the same.

    **Measurement.** At the pre-response token, each emotion's shift against
    {REFERENCE_LABEL} is averaged within each family, on each base model. The takeaway
    adds the Pearson correlation, over the 171 emotions, between a persona's shifts on the
    two base models.
    """)
    return


@app.cell
def _(
    BASES,
    BASE_LABEL,
    BASE_ORDER,
    EMOTION_SHIFTS,
    FAMILIES,
    NOTEBOOK,
    PERSONA_ORDER,
    REFERENCE_LABEL,
    alt,
    count_word,
    mo,
    np,
    pl,
    save_chart,
):
    _fam = EMOTION_SHIFTS.group_by("base_model", "slug", "persona", "family", maintain_order=True).agg(
        pl.col("shift").mean().alias("mean_shift"), pl.col("emotion").count().alias("n_emotions")
    )
    _base = alt.Chart()
    _chart = (
        alt.layer(
            _base.mark_rule(color="#9a9a9a").encode(x=alt.datum(0)),
            _base.mark_bar(size=9).encode(
                y=alt.Y("family:N", sort=FAMILIES, title=None, axis=alt.Axis(labelFontSize=9)),
                x=alt.X("mean_shift:Q", title="family mean shift (base sd)"),
                color=alt.Color("family:N", scale=alt.Scale(domain=FAMILIES, scheme="tableau10"), legend=None),
                tooltip=[
                    "base_model:N",
                    "persona:N",
                    "family:N",
                    alt.Tooltip("mean_shift:Q", format="+.2f"),
                    "n_emotions:Q",
                ],
            ),
            data=_fam,
        )
        .properties(width=150, height=150)
        .facet(
            row=alt.Row("base_model:N", sort=BASE_ORDER, title=None, header=alt.Header(labelFontSize=12)),
            column=alt.Column("persona:N", sort=PERSONA_ORDER, title=None, header=alt.Header(labelFontSize=12)),
        )
        .properties(
            title=alt.Title(
                f"Family means of each persona's per-emotion shift at the pre-response token, against {REFERENCE_LABEL}",
                subtitle="one row of panels per base model; each in the standard deviations of its own untrained model",
                fontSize=14,
                subtitleFontSize=11,
                subtitleColor="#555",
                anchor="start",
            )
        )
    )

    def _vector(b, persona: str) -> np.ndarray:
        return (
            EMOTION_SHIFTS.filter((pl.col("slug") == b.slug) & (pl.col("persona") == persona))
            .sort("emotion")["shift"]
            .to_numpy()
        )

    def _top_family(b, persona: str) -> str:
        _rows = _fam.filter((pl.col("slug") == b.slug) & (pl.col("persona") == persona)).to_dicts()
        _top = max(_rows, key=lambda r: abs(r["mean_shift"]))
        return f"{_top['family']} {_top['mean_shift']:+.2f}"

    _first, _last = BASES[0], BASES[-1]
    _r = {_p: float(np.corrcoef(_vector(_first, _p), _vector(_last, _p))[0, 1]) for _p in PERSONA_ORDER}
    _same = [_p for _p in PERSONA_ORDER if _top_family(_first, _p).split(" ")[0] == _top_family(_last, _p).split(" ")[0]]
    FAMILY_TAKEAWAY = (
        f"Correlation over the 171 emotions between a persona's per-emotion shifts on {_first.name} and on "
        f"{_last.name}, at the pre-response token against {REFERENCE_LABEL}: "
        + ", ".join(f"{_p} {_r[_p]:+.2f}" for _p in PERSONA_ORDER)
        + ". The family with the largest mean shift in absolute value, on "
        + f"{_first.name} then {_last.name}: "
        + "; ".join(f"{_p} {_top_family(_first, _p)}, {_top_family(_last, _p)}" for _p in PERSONA_ORDER)
        + f". It is the same family on both for {count_word(len(_same))} of the {count_word(len(PERSONA_ORDER))} personas"
        + (f" ({', '.join(_same)})." if _same else ".")
    )
    FAMILY_CHART = save_chart(
        _chart,
        "persona_family_shift_pre_response",
        caption=(
            f"Mean over each taxonomy family of the per-emotion shift of each persona against {REFERENCE_LABEL} at "
            "the pre-response token, one row of panels per base model ("
            + ", ".join(BASE_LABEL[_b.slug] for _b in BASES)
            + "). A shift is the paired difference of projections over the WildChat prompts, in the standard "
            "deviations of that base model's untrained model; families differ in size, from 2 to 41 emotions, and "
            "opposite-signed emotions inside a family cancel."
        ),
        takeaway=FAMILY_TAKEAWAY,
        notebook=NOTEBOOK,
        subdir="cross-model",
    )
    mo.vstack(
        [
            FAMILY_CHART,
            mo.md(
                f"**Result.** {FAMILY_TAKEAWAY}\n\n"
                "**What this can and cannot show.** A positive correlation says a persona raises and lowers "
                "broadly the same emotions on both base models. It rests on the assumption that same-named vectors "
                "match across base models, which this notebook does not test, and a family mean hides emotions "
                "that move against each other inside the family."
            ),
        ]
    )
    return (FAMILY_TAKEAWAY,)


@app.cell
def _(REFERENCE_LABEL, mo):
    mo.md(f"""
    ## 4. Does a persona move valence and arousal in the same direction?

    **Why it matters.** Valence and arousal reduce the 171 emotions to the two dimensions
    affect is usually described on, so they are the shortest statement of which way a
    persona moved.

    **Assumptions.** The valence and arousal axes fitted on each base model's vectors
    measure the same two dimensions, although they are different principal components
    with different agreement with human ratings on each (the opening lists them).

    **Prediction.** If a persona's affect replicates, its valence shift and its arousal
    shift against {REFERENCE_LABEL} have the same sign on both base models wherever the
    shift is distinguishable from zero.

    **Measurement.** The paired difference between a persona's and {REFERENCE_LABEL}'s
    projection on each axis at the pre-response token, averaged over prompts and divided
    by the untrained model's standard deviation on that axis, with a 95% interval from
    the paired per-prompt differences. Dominance is left out, as in the single-model
    notebook's exhibit.
    """)
    return


@app.cell
def _(
    AFFECT_SHIFTS,
    BASES,
    BASE_LABEL,
    BASE_ORDER,
    NOTEBOOK,
    PERSONA_ORDER,
    REFERENCE_LABEL,
    alt,
    count_word,
    mo,
    save_chart,
):
    _dims = ["valence", "arousal"]
    _y = alt.Y("persona:N", sort=PERSONA_ORDER, title=None, axis=alt.Axis(labelFontSize=11))
    _base = alt.Chart()
    _chart = (
        alt.layer(
            _base.mark_rule(color="#9a9a9a").encode(x=alt.datum(0)),
            _base.mark_bar(size=14, color="#0072B2").encode(
                y=_y,
                x=alt.X("shift:Q", title="mean shift (base sd units)"),
                tooltip=[
                    "base_model:N",
                    "persona:N",
                    "dimension:N",
                    alt.Tooltip("shift:Q", format="+.2f"),
                    alt.Tooltip("ci_lo:Q", format="+.2f"),
                    alt.Tooltip("ci_hi:Q", format="+.2f"),
                ],
            ),
            _base.mark_rule(color="#333333", strokeWidth=0.8).encode(y=_y, x="ci_lo:Q", x2="ci_hi:Q"),
            data=AFFECT_SHIFTS,
        )
        .properties(width=300, height=24 * len(PERSONA_ORDER))
        .facet(
            row=alt.Row("dimension:N", sort=_dims, title=None, header=alt.Header(labelFontSize=12)),
            column=alt.Column("base_model:N", sort=BASE_ORDER, title=None, header=alt.Header(labelFontSize=13)),
        )
        .properties(
            title=alt.Title(
                f"Valence and arousal shift at the pre-response token, against {REFERENCE_LABEL}, on each base model",
                subtitle="each axis is fitted on that base model's own emotion vectors; whiskers are 95% intervals",
                fontSize=14,
                subtitleFontSize=11,
                subtitleColor="#555",
                anchor="start",
            )
        )
    )
    _cell = {(_r["slug"], _r["persona"], _r["dimension"]): _r for _r in AFFECT_SHIFTS.to_dicts()}
    _first, _last = BASES[0], BASES[-1]

    def _sign(row: dict) -> int:
        """+1 or -1 when the 95% interval excludes zero, 0 when it does not."""
        return 1 if row["ci_lo"] > 0 else -1 if row["ci_hi"] < 0 else 0

    def _verdicts(dim: str) -> str:
        _same, _flip, _unclear = [], [], []
        for _p in PERSONA_ORDER:
            _a, _b = _sign(_cell[(_first.slug, _p, dim)]), _sign(_cell[(_last.slug, _p, dim)])
            (_unclear if 0 in (_a, _b) else _same if _a == _b else _flip).append(_p)
        _n = count_word(len(PERSONA_ORDER))
        _out = f"on {dim} the sign agrees for {count_word(len(_same))} of the {_n} personas"
        if _flip:
            _out += f", changes for {', '.join(_flip)}"
        if _unclear:
            _out += f", and an interval includes zero for {', '.join(_unclear)}"
        return _out

    AFFECT_TAKEAWAY = (
        f"Shift at the pre-response token against {REFERENCE_LABEL}, on {_first.name} then {_last.name}: "
        + "; ".join(
            f"{_p} valence {_cell[(_first.slug, _p, 'valence')]['shift']:+.2f}, "
            f"{_cell[(_last.slug, _p, 'valence')]['shift']:+.2f}, arousal "
            f"{_cell[(_first.slug, _p, 'arousal')]['shift']:+.2f}, {_cell[(_last.slug, _p, 'arousal')]['shift']:+.2f}"
            for _p in PERSONA_ORDER
        )
        + f". Counting a sign only where the 95% interval excludes zero, {_verdicts('valence')}; {_verdicts('arousal')}."
    )
    AFFECT_CHART = save_chart(
        _chart,
        "persona_affect_shift_pre_response",
        caption=(
            f"Mean shift of each persona against {REFERENCE_LABEL} on the fitted valence and arousal axes at the "
            "pre-response token, one column of panels per base model ("
            + ", ".join(BASE_LABEL[_b.slug] for _b in BASES)
            + "), over the WildChat prompts, in the standard deviations of that base model's untrained model on "
            "that axis; whiskers are 95% intervals from the paired per-prompt differences. Each base model's axes "
            "are principal components of its own emotion vectors, matched to human ratings separately."
        ),
        takeaway=AFFECT_TAKEAWAY,
        notebook=NOTEBOOK,
        subdir="cross-model",
    )
    mo.vstack(
        [
            AFFECT_CHART,
            mo.md(
                f"**Result.** {AFFECT_TAKEAWAY}\n\n"
                "**What this can and cannot show.** Agreement of sign says a persona sits on the same side of the "
                "control on both base models. A change of sign can come from the persona, from the control, which "
                "sits at a different place relative to the untrained model on each base model, or from the axes, "
                "which are refitted per base model; the figure cannot tell these apart."
            ),
        ]
    )
    return (AFFECT_TAKEAWAY,)


@app.cell
def _(AFFECT_TAKEAWAY, CONTROL_TAKEAWAY, FAMILY_TAKEAWAY, PERSONA_TAKEAWAY, mo):
    mo.md(f"""
    ## The four questions, answered

    **1. Does the recipe alone move the emotion read by a similar amount?** {CONTROL_TAKEAWAY}

    **2. Is a trained affect visible at the same places in a transcript?** {PERSONA_TAKEAWAY}

    **3. Does a persona move the same families of emotions?** {FAMILY_TAKEAWAY}

    **4. Does a persona move valence and arousal in the same direction?** {AFFECT_TAKEAWAY}

    The reply cut into token windows, the story-side gain and offset fits and the
    confusion matrices of the single-model notebook are computed there from the stored
    activations and are not set side by side here.
    """)
    return


if __name__ == "__main__":
    app.run()
