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
            "scenarios": (
                _common.read_json(_b.data(HERE) / "scenario_readouts" / "summary.json")
                if (_b.data(HERE) / "scenario_readouts" / "summary.json").exists()
                else None
            ),
            "axes": _common.read_json(_b.data(HERE) / "vectors" / "affect_axes.json"),
            "sources": _sources,
        }

    # The model every shift is taken against, which has to be the same one on every base model.
    _references = {LOADED[_b.slug]["config"]["reference"] for _b in BASES}
    if len(_references) != 1:
        raise ValueError(f"the base models read against different reference models: {sorted(_references)}")
    REFERENCE = _references.pop()

    # The untrained model, the reference control and the personas, in the config's display
    # order, and of those only the models every base model has. The config's trained models
    # without a constitution (slugs starting `neutral-`) are not read.
    def _drawn(m: str) -> bool:
        return m in ("base", REFERENCE) or not m.startswith(("moodless-", "neutral-"))

    _lists = [[_m for _m in LOADED[_b.slug]["config"]["models"] if _drawn(_m)] for _b in BASES]
    MODELS = [_m for _m in _lists[0] if all(_m in _l for _l in _lists[1:])]
    LEFT_OUT = {_b.name: [_m for _m in _l if _m not in MODELS] for _b, _l in zip(BASES, _lists)}

    def model_label(m: str) -> str:
        if m == "base":
            return "base"
        if m.startswith("moodless-"):
            return "plain-assistant (control)"
        return m.split("-")[0]

    MODEL_LABEL = {_m: model_label(_m) for _m in MODELS}
    REFERENCE_LABEL = MODEL_LABEL[REFERENCE]
    PERSONAS = [_m for _m in MODELS if _m not in ("base", REFERENCE)]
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
        FAMILIES,
        LEFT_OUT,
        LOADED,
        MODELS,
        MODEL_LABEL,
        NOTEBOOK,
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
    results come out again on the second and which do not. It takes six questions in
    order. Does the training recipe alone, with no persona in it, move the emotion read by
    a similar amount on both base models? Is a trained affect visible at the same places
    in a transcript? Does a persona move the same families of emotions on both? Does it
    move valence and arousal in the same direction on both? Where do the models, the
    untrained one included, sit around the control on valence, arousal and dominance? And do
    prompts written to evoke an emotion in the assistant change a persona's shift the same
    way on both?

    **What is compared.** Each base model has its own set of fine-tunes. The *personas*
    ({", ".join(PERSONA_ORDER)}) are each trained to answer in one affective register, on
    teacher replies written under a constitution that describes it. The control,
    {REFERENCE_LABEL} (`{REFERENCE}`), is trained exactly like a persona, by the same
    distillation recipe, with a constitution that describes ordinary assistant behaviour
    and no affect, and it is the model every persona is compared with here. `base` is the
    untrained model. Only the {count_word(len(MODELS))} models that exist on every base
    model are drawn ({count_word(len(PERSONAS))} personas, the control and the untrained
    model){"; " + _left_out if _left_out else ""}.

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
      size relative to the control and to the noise floor on the same base model.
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
    LOADED,
    MODEL_LABEL,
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
        raise ValueError(f"no stored shift of {model} against {ref}")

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

    # The control against the untrained model, and each persona against the control.
    CONTROL_VS_BASE = pl.DataFrame(_rows("base", [REFERENCE]))
    VS_REFERENCE = pl.DataFrame(_rows(REFERENCE, PERSONAS))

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
def _(REFERENCE_LABEL, mo):
    mo.md(f"""
    ## 1. Does the recipe alone move the emotion read by a similar amount?

    **Why it matters.** Every persona is read against {REFERENCE_LABEL}, so a persona's
    shift means the same thing on both base models only if the control itself behaves
    alike. What the recipe does without an affect shows when the control is compared with
    the untrained model it was trained from.

    **Assumptions.** {REFERENCE_LABEL} carries what the distillation recipe installs, with
    a constitution that describes ordinary assistant behaviour, and no trained affect. The
    recipe was the same on both base models, with the same teacher replies.

    **Prediction.** If the recipe's effect on the emotion read does not depend on the base
    model, the control's shift against the untrained model has a similar size on both, at
    each read.

    **Measurement.** Mean |shift| of {REFERENCE_LABEL} against the untrained model of the
    same base model, at the four reads.
    """)
    return


@app.cell
def _(
    BASES,
    BASE_LABEL,
    CONTROL_VS_BASE,
    NOTEBOOK,
    POSITIONS,
    READ_ORDER,
    REFERENCE_LABEL,
    STORY_READ,
    mo,
    per_base,
    save_chart,
    shift_by_read_chart,
):
    _chart = shift_by_read_chart(
        CONTROL_VS_BASE,
        [REFERENCE_LABEL],
        f"{REFERENCE_LABEL} against the untrained model, on each base model",
        "black tick = the noise floor, what the statistic reads when two models are truly identical",
    )
    _cell = {(_r["slug"], _r["read"]): _r for _r in CONTROL_VS_BASE.to_dicts()}
    _pre = POSITIONS["pre_response"]

    def _at(read: str) -> str:
        """The control's mean |shift| at one read on each base model."""

        def _value(b) -> str:
            _r = _cell[(b.slug, read)]
            _past = f" ({_r['n_over_half_sd']} of 171 vectors past 0.5 sd)" if read == _pre else ""
            return f"{_r['mean_abs_shift']:.2f}{_past}"

        return ("on the " if read == STORY_READ else "at the ") + f"{read} {per_base(_value)}"

    CONTROL_TAKEAWAY = (
        f"Mean |shift| of {REFERENCE_LABEL} against the untrained model, " + "; ".join(_at(_r) for _r in READ_ORDER) + "."
    )
    CONTROL_CHART = save_chart(
        _chart,
        "control_shift_by_read",
        caption=(
            f"Mean absolute shift of the 171-vector emotion read of {REFERENCE_LABEL} against the untrained model, "
            "one panel per base model ("
            + ", ".join(BASE_LABEL[_b.slug] for _b in BASES)
            + "), at the four reads: the user's own message tokens, the pre-response token and the reply mean over "
            "the WildChat prompts, and the held-out emotional stories read as raw text. Each bar is in the standard "
            "deviations of that base model's untrained model over the same texts at the same read, so bars compare "
            "exactly within a panel and by size relative to the noise floor across panels. Whiskers are 95% "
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
                "to each base model, and one training run of the control gives no spread over seeds."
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
    affect, because the two share the recipe and differ only in the constitution the
    teacher wrote under.

    **Prediction.** If the profile replicates, on each base model the personas' shift is
    small at the user message and on the stories and largest at the pre-response token.

    **Measurement.** Mean |shift| of each persona against {REFERENCE_LABEL} at the four
    reads, on each base model, with the noise floor of the statistic.
    """)
    return


@app.cell
def _(
    BASES,
    BASE_LABEL,
    MODEL_LABEL,
    NOTEBOOK,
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
    _order = [MODEL_LABEL[_m] for _m in PERSONAS]
    _chart = shift_by_read_chart(
        VS_REFERENCE,
        _order,
        f"The personas against {REFERENCE_LABEL}, on each base model",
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

    def _floor_multiple(b, read: str) -> str:
        """The personas' mean |shift| at one read as a multiple of its noise floor."""
        _rows = VS_REFERENCE.filter((pl.col("slug") == b.slug) & (pl.col("read") == read))
        _x = (_rows["mean_abs_shift"] / _rows["noise_floor"]).to_list()
        return f"{min(_x):.0f} to {max(_x):.0f}"

    _first, _last = BASES[0], BASES[-1]
    _smaller = [
        _p for _p in PERSONA_ORDER if _values(_last, _pre, "persona")[_p] < _values(_first, _pre, "persona")[_p]
    ]
    PERSONA_TAKEAWAY = (
        f"Against {REFERENCE_LABEL}, the personas' mean |shift| at the {POSITIONS['user_mean']} is "
        f"{per_base(lambda b: _range(b, POSITIONS['user_mean'], 'persona'))}, at the {_pre} "
        f"{per_base(lambda b: _range(b, _pre, 'persona'))}, and on the {READ_ORDER[-1]} "
        f"{per_base(lambda b: _range(b, READ_ORDER[-1], 'persona'))}. The read with the largest shift is the "
        f"{_pre} for {per_base(_n_peak)}. At the {POSITIONS['user_mean']} the personas' shift is still above its "
        f"noise floor, by a factor of {per_base(lambda b: _floor_multiple(b, POSITIONS['user_mean']))}. The largest persona shift "
        f"at the {_pre} is {per_base(_largest)}, and {count_word(len(_smaller))} of the {_n} personas shift less on "
        f"{_last.name} than on {_first.name}, each in its own base model's units."
    )
    PERSONA_CHART = save_chart(
        _chart,
        "persona_shift_by_read",
        caption=(
            f"Mean absolute shift of the 171-vector emotion read of each persona against {REFERENCE_LABEL}, "
            "one panel per base model ("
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
                "**What this can and cannot show.** The profile over the reads and its size relative to the noise "
                "floor are comparisons made inside one base model, so they compare across the two. Which persona shifts "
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
    ### The same reads in conversation order, with the reply cut into token windows

    **What the chart adds.** The reads of question 2, laid out in the order the model meets
    them, with the reply mean replaced by three windows of the reply: the first ten tokens,
    tokens 11 to 50, and from token 51 on. The windows are computed here from the per-token
    projections each base model's extraction stored, the way the single-model notebook
    computes them, so a persona whose shift sits only at the start of its reply and one that
    keeps it through the reply look different.

    **How to read it.** One panel per base model, each point the mean over the 171 vectors of
    the absolute paired shift of a persona against {REFERENCE_LABEL}, with its 95% interval.
    Each read is in that base model's spread at that read, and the three reply windows share
    the unit of the whole-reply mean, so heights compare along a panel's conversation and the
    shape compares between panels. The black tick is the noise floor of the statistic,
    averaged over the personas, at the reads that have one.
    """)
    return


@app.cell
def _(
    BASES,
    BASE_LABEL,
    BASE_ORDER,
    LOADED,
    MODEL_LABEL,
    NOTEBOOK,
    PERSONAS,
    PERSONA_ORDER,
    PLANE_COLORS,
    PLANE_ORDER,
    POSITIONS,
    REFERENCE,
    REFERENCE_LABEL,
    STORY_SET,
    Path,
    alt,
    count_word,
    mo,
    np,
    per_base,
    pl,
    save_chart,
):
    import json as _json

    from safetensors.numpy import load_file as _load_file

    # The reads in the order the model meets them: the user's message, the pre-response
    # token, the reply in three token windows, then the held-out stories read as raw text.
    _windows = [("reply, tokens 1-10", 0, 10), ("reply, tokens 11-50", 10, 50), ("reply, tokens 51+", 50, None)]
    ALONG_READS = [
        POSITIONS["user_mean"],
        POSITIONS["pre_response"],
        *[_w[0] for _w in _windows],
        "third-person stories",
    ]
    _here = Path(NOTEBOOK).parents[1]
    _boot_cache: dict[int, np.ndarray] = {}

    def _boot_weights(n: int) -> np.ndarray:
        """``[1000, n]`` multinomial resampling weights seeded from the sample size, as ``common.boot_weights``."""
        if n not in _boot_cache:
            _rng = np.random.default_rng(20260909 + n)
            _boot_cache[n] = _rng.multinomial(n, np.full(n, 1.0 / n), size=1000) / n
        return _boot_cache[n]

    def _boot_ci(point: float, replicates) -> tuple[float, float]:
        """Reverse-percentile 95% interval around ``point``, as ``common.boot_ci``."""
        _lo, _hi = np.percentile(replicates, [2.5, 97.5])
        return float(2 * point - _hi), float(2 * point - _lo)

    def _window_rows(b) -> list[dict]:
        """Per persona and reply window: mean |shift| against the reference control, from
        the per-token projections, in the base model's spread of whole-reply means."""
        _summary = LOADED[b.slug]["summary"]
        _excluded = set(_summary["excluded_prompts"]["ids"])
        _tok, _ids = {}, None
        for _m in [REFERENCE, *PERSONAS]:
            _dir = b.data(_here) / "activations" / _m
            _t = _load_file(str(_dir / "token_projections.safetensors"))
            _meta = _json.loads((_dir / "meta.json").read_text(encoding="utf-8"))
            _row_ids = [r["id"] for r in _meta["rows"]]
            if _ids is None:
                _ids, _emotions = _row_ids, _meta["emotions"]
            elif _row_ids != _ids:
                raise RuntimeError(f"{b.name}, {_m}: token projections are not on the same rows as {REFERENCE}")
            _tok[_m] = (_t["projections"].astype(np.float32), _t["offsets"])
        _keep = [i for i, _id in enumerate(_ids) if _id not in _excluded]
        _unit = np.array([_summary["base_stats"]["reply_mean"][e]["std"] for e in _emotions])
        _unit = np.where(_unit == 0, 1.0, _unit)

        def _means(m, lo, hi):
            P, off = _tok[m]
            out = np.full((len(_keep), len(_emotions)), np.nan, dtype=np.float32)
            for k, i in enumerate(_keep):
                a, z = int(off[i]), int(off[i + 1])
                end = z if hi is None else min(z, a + hi)
                if a + lo < end:
                    out[k] = P[a + lo:end].mean(axis=0)
            return out

        _ref = {name: _means(REFERENCE, lo, hi) for name, lo, hi in _windows}
        rows = []
        for _m in PERSONAS:
            for name, lo, hi in _windows:
                D = (_means(_m, lo, hi) - _ref[name]) / _unit
                D = D[~np.isnan(D).any(axis=1)]
                point = float(np.abs(D.mean(axis=0)).mean())
                ci = _boot_ci(point, np.abs(_boot_weights(D.shape[0]) @ D).mean(axis=1))
                rows.append({"read": name, "model": _m, "shift": point, "lo": ci[0], "hi": ci[1], "floor": None})
        return rows

    _rows = []
    for _b in BASES:
        _summary, _stories = LOADED[_b.slug]["summary"], LOADED[_b.slug]["stories"]
        _per = []
        for _m in PERSONAS:
            for _pos in ("user_mean", "pre_response"):
                _s = _summary["models"][_m][_pos]
                _per.append({"read": POSITIONS[_pos], "model": _m, "shift": _s["mean_abs_shift"],
                             "lo": _s["mean_abs_shift_ci"][0], "hi": _s["mean_abs_shift_ci"][1],
                             "floor": _s["mean_abs_shift_noise_floor"]})
            _s = _stories["shifts"][REFERENCE][_m][STORY_SET]
            _per.append({"read": ALONG_READS[-1], "model": _m, "shift": _s["mean_abs_shift"],
                         "lo": _s["mean_abs_shift_ci"][0], "hi": _s["mean_abs_shift_ci"][1],
                         "floor": _s["mean_abs_shift_noise_floor"]})
        _per += _window_rows(_b)
        for _r in _per:
            _rows.append({**_r, "base_model": BASE_LABEL[_b.slug], "slug": _b.slug, "name": MODEL_LABEL[_r["model"]]})
    _frame = pl.DataFrame(_rows)
    # The noise floor averaged over the personas, carried on every row of its read so the
    # tick layer can share the faceted data.
    ALONG = _frame.join(
        _frame.drop_nulls("floor").group_by(["slug", "read"]).agg(pl.col("floor").mean().alias("mean_floor")),
        on=["slug", "read"],
        how="left",
    )

    # Persona colours as on the valence-arousal plane of this notebook.
    _plane_color = dict(zip(PLANE_ORDER, PLANE_COLORS))
    _color = alt.Color(
        "name:N",
        sort=PERSONA_ORDER,
        scale=alt.Scale(domain=PERSONA_ORDER, range=[_plane_color[_p] for _p in PERSONA_ORDER]),
        legend=alt.Legend(title=None, orient="right", labelFontSize=12, symbolSize=140),
    )
    _wrap = "indexof(datum.value, ', ') > 0 ? split(datum.value, ', ') : split(datum.value, ' ')"
    _x = alt.X("read:N", sort=ALONG_READS, title=None,
               axis=alt.Axis(labelAngle=0, labelFontSize=11, labelExpr=_wrap, labelPadding=8))
    _y = alt.Y("shift:Q", title="mean |shift| over the 171 vectors (base sd at that read)")
    _base = alt.Chart()
    _layers = alt.layer(
        _base.mark_rule(strokeWidth=1, opacity=0.7).encode(x=_x, y="lo:Q", y2="hi:Q", color=_color),
        _base.mark_line(strokeWidth=2).encode(x=_x, y=_y, color=_color, detail="name:N"),
        _base.mark_point(size=60, filled=True, opacity=1).encode(
            x=_x, y=_y, color=_color,
            tooltip=[alt.Tooltip("name:N", title="model"), "read:N",
                     alt.Tooltip("shift:Q", format=".3f", title="mean |shift|"),
                     alt.Tooltip("lo:Q", format=".3f", title="95% low"),
                     alt.Tooltip("hi:Q", format=".3f", title="95% high")],
        ),
        _base.transform_filter("isValid(datum.mean_floor)").mark_tick(color="#111111", thickness=2, size=20)
        .encode(x=_x, y="mean_floor:Q"),
        data=ALONG,
    ).properties(width=420, height=300)
    _chart = _layers.facet(
        column=alt.Column("base_model:N", sort=BASE_ORDER, title=None,
                          header=alt.Header(labelFontSize=13, labelFontWeight="bold")),
    ).properties(
        title=alt.Title(
            "Emotion-vector shift of each persona along the conversation, on each base model",
            subtitle=(
                f"Mean absolute shift over the 171 emotion vectors against {REFERENCE_LABEL}, per read "
                "(base-model SD units at that read; 95% CI). Black tick: noise floor."
            ),
            fontSize=14, subtitleFontSize=11, subtitleColor="#555", anchor="start",
        )
    )

    def _peaks(b) -> str:
        """Which read each persona's shift is largest at, grouped by read."""
        _f = ALONG.filter(pl.col("slug") == b.slug).sort("shift", descending=True).group_by("name", maintain_order=True).first()
        parts = []
        for _r in ALONG_READS:
            _names = [n for n in PERSONA_ORDER if n in _f.filter(pl.col("read") == _r)["name"].to_list()]
            if _names:
                parts.append(f"{count_word(len(_names))} at the {_r} ({', '.join(_names)})")
        return "; ".join(parts)

    def _span(b, read: str) -> str:
        _v = ALONG.filter((pl.col("slug") == b.slug) & (pl.col("read") == read))["shift"]
        return f"{_v.min():.2f} to {_v.max():.2f}"

    ALONG_TAKEAWAY = (
        "Each persona's largest shift along the conversation: "
        + " / ".join(f"on {_b.name}, {_peaks(_b)}" for _b in BASES)
        + f". Range over the personas at the {ALONG_READS[0]}: {per_base(lambda b: _span(b, ALONG_READS[0]))}; "
        f"at the {ALONG_READS[1]}: {per_base(lambda b: _span(b, ALONG_READS[1]))}; over the first ten reply tokens: "
        f"{per_base(lambda b: _span(b, ALONG_READS[2]))}; from token 51 on: {per_base(lambda b: _span(b, ALONG_READS[4]))}; "
        f"on the {ALONG_READS[-1]}: {per_base(lambda b: _span(b, ALONG_READS[-1]))}."
    )
    ALONG_CHART = save_chart(
        _chart,
        "persona_shift_along_the_conversation_by_base_model",
        caption=(
            f"Mean over the 171 vectors of the absolute paired shift of each persona against {REFERENCE_LABEL}, one "
            "panel per base model (" + ", ".join(BASE_LABEL[_b.slug] for _b in BASES) + "), at every read in the "
            "order the model meets them: the user's message and the pre-response token over the WildChat prompts, "
            "the reply in three token windows, and the 3,420 held-out stories read as raw text. Each read is in "
            "that base model's spread at that read (the reply windows share the whole-reply unit); intervals are "
            "95%, from 1,000 resamples of the texts; the black tick is the noise floor of the statistic, averaged "
            "over the personas, at the reads that have one. Only the personas both base models have are drawn."
        ),
        takeaway=ALONG_TAKEAWAY,
        notebook=NOTEBOOK,
        subdir="cross-model",
    )
    mo.vstack([ALONG_CHART, mo.md(f"**Result.** {ALONG_TAKEAWAY}")])
    return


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
    the paired per-prompt differences. Dominance is drawn with question 5.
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
def _(BASES, BASE_LABEL, LOADED, MODEL_LABEL, PERSONAS, POSITIONS, REFERENCE, pl):
    AFFECT_DIMS = ["valence", "arousal", "dominance"]
    # The models drawn on the plane: the untrained model, the control and the personas,
    # one colour each, and one symbol per base model.
    PLANE_MODELS = ["base", REFERENCE, *PERSONAS]
    PLANE_ORDER = [MODEL_LABEL[_m] for _m in PLANE_MODELS]
    _palette = ["#7f7f7f", "#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f", "#edc948", "#b07aa1", "#ff9da7", "#9c755f"]
    if len(PLANE_ORDER) > len(_palette):
        raise ValueError(f"{len(PLANE_ORDER)} models to colour and {len(_palette)} colours")
    PLANE_COLORS = _palette[: len(PLANE_ORDER)]
    _shape_names = {"circle": "circles", "square": "squares", "triangle-up": "triangles"}
    BASE_SHAPES = list(_shape_names)[: len(BASES)]
    SYMBOLS = ", ".join(f"{_shape_names[_s]} {_b.name}" for _s, _b in zip(BASE_SHAPES, BASES))

    def _place(summary: dict, model: str, pos: str, dim: str) -> tuple[float, float | None, float | None]:
        """A model's paired shift from the reference control on one axis at one read, with
        its 95% interval: the control is the origin, the untrained model is minus the
        control's stored shift against it."""
        if model == REFERENCE:
            return 0.0, None, None
        if model == "base":
            _block = summary["reference_vs_base"][pos]
            if _block["reference"] != "base":
                raise ValueError(f"reference_vs_base at {pos} is read against {_block['reference']}, not base")
            _a = _block["affect"][dim]
            return -_a["mean_shift"], -_a["ci_hi"], -_a["ci_lo"]
        _block = summary["models"][model][pos]
        if _block["reference"] != REFERENCE:
            raise ValueError(f"{model} at {pos} is read against {_block['reference']}, not {REFERENCE}")
        _a = _block["affect"][dim]
        return _a["mean_shift"], _a["ci_lo"], _a["ci_hi"]

    _rows = []
    for _b in BASES:
        for _pos, _read in POSITIONS.items():
            for _m in PLANE_MODELS:
                _row = {"base_model": BASE_LABEL[_b.slug], "slug": _b.slug, "model": MODEL_LABEL[_m], "read": _read}
                for _d in AFFECT_DIMS:
                    _v, _lo, _hi = _place(LOADED[_b.slug]["summary"], _m, _pos, _d)
                    _row.update({_d: _v, f"{_d}_lo": _lo, f"{_d}_hi": _hi})
                _rows.append(_row)
    # One row per base model, read and model, in the standard deviations of that base
    # model's untrained model on each axis at that read; the control's rows carry no interval.
    AFFECT_PLANE = pl.DataFrame(_rows, infer_schema_length=None)

    # Per base model and fitted axis: the three emotions at each end, which say which way the
    # axis points on that model, the principal component it is, and that component's
    # correlation with each kind of human rating, which says what else the axis carries.
    AXIS_ENDS, AXIS_FIT = {}, {}
    for _b in BASES:
        _doc = LOADED[_b.slug]["axes"]
        _fit = _doc["fits"][_doc["primary"]]
        _by_component = {_c["component"]: _c for _c in _fit["norm_correlations"]}
        AXIS_ENDS[_b.slug] = {
            _d: {
                "low": [_e for _e, _ in sorted(_fit[_d]["scores"].items(), key=lambda kv: kv[1])[:3]],
                "high": [_e for _e, _ in sorted(_fit[_d]["scores"].items(), key=lambda kv: -kv[1])[:3]],
            }
            for _d in AFFECT_DIMS
        }
        AXIS_FIT[_b.slug] = {
            _d: {
                "component": _fit[_d]["component"],
                "r": {_k: abs(_by_component[_fit[_d]["component"]][_k]) for _k in AFFECT_DIMS},
            }
            for _d in AFFECT_DIMS
        }

    def axis_description(b, dim: str) -> str:
        """Which component an axis is on one base model, the emotions at its ends, and its
        correlation with each kind of human rating."""
        _f = AXIS_FIT[b.slug][dim]
        return (
            f"on {b.name} component {_f['component']}, from {', '.join(AXIS_ENDS[b.slug][dim]['low'])} to "
            f"{', '.join(AXIS_ENDS[b.slug][dim]['high'])} (|r| = "
            + ", ".join(f"{_f['r'][_k]:.2f}" for _k in AFFECT_DIMS)
            + " with human valence, arousal and dominance ratings)"
        )

    return (
        AFFECT_PLANE,
        AXIS_ENDS,
        AXIS_FIT,
        BASE_SHAPES,
        PLANE_COLORS,
        PLANE_ORDER,
        SYMBOLS,
        axis_description,
    )


@app.cell
def _(BASES, REFERENCE_LABEL, axis_description, mo):
    def _axis(dim: str) -> str:
        return "; ".join(axis_description(_b, dim) for _b in BASES)

    mo.md(f"""
    ## 5. Where do the models sit around the control on the valence-arousal plane?

    **Why it matters.** The bars of question 4 give each axis on its own and leave the
    untrained model out. On the plane both axes are read together, so a model's quadrant
    around {REFERENCE_LABEL} is its direction of change in one glance, and the untrained
    model's mark shows where the distillation recipe with the plain-assistant constitution
    moved the control away from the model it was trained from.

    **Assumptions.** As in question 4, the valence and arousal axes fitted on each base
    model's own vectors measure the same two dimensions. The fit pairs each of valence,
    arousal and dominance with its own principal component of the vectors, strongest
    correlation with human ratings first and no component used twice, and signs each so
    the correlation is positive, so on both base models right is higher valence and up is
    higher arousal. The three emotion vectors at each end of an axis and the component's
    correlation with each kind of rating say what the axis carries on each model: valence
    is {_axis("valence")}; arousal is {_axis("arousal")}.

    **Prediction.** If a persona's affect replicates, it lands in the same quadrant around
    {REFERENCE_LABEL} on both base models at the pre-response token, and the untrained model
    sits in the same quadrant on both.

    **Measurement.** A mark is a model's paired difference from {REFERENCE_LABEL} on each
    axis, averaged over prompts and divided by the untrained model's standard deviation on
    that axis at that read, so {REFERENCE_LABEL} sits at the origin on both base models and
    the persona marks at the pre-response token are the shifts of question 4. The untrained
    model's mark is minus the control's shift against it. Both base models are drawn on the
    same axes, one symbol each, and a line joins a model's two marks; each read is its own
    panel with its own axis range, never narrower than 4 standard deviations.
    """)
    return


@app.cell
def _(
    AFFECT_PLANE,
    BASES,
    BASE_LABEL,
    BASE_ORDER,
    BASE_SHAPES,
    NOTEBOOK,
    PERSONA_ORDER,
    PLANE_COLORS,
    PLANE_ORDER,
    POSITIONS,
    REFERENCE_LABEL,
    SYMBOLS,
    alt,
    count_word,
    mo,
    pl,
    save_chart,
):
    _color = alt.Color(
        "model:N",
        sort=PLANE_ORDER,
        scale=alt.Scale(domain=PLANE_ORDER, range=PLANE_COLORS),
        legend=alt.Legend(title=None, orient="right", labelFontSize=11, symbolSize=150),
    )
    _shape = alt.Shape(
        "base_model:N",
        sort=BASE_ORDER,
        scale=alt.Scale(domain=BASE_ORDER, range=BASE_SHAPES),
        legend=alt.Legend(title=None, orient="right", labelFontSize=11, symbolSize=150, symbolFillColor="#777777"),
    )
    _W, _H = 400, 380

    def _domain(values: list[float], floor: float) -> tuple[float, float]:
        """The model marks' range, padded, always including the origin, never narrower than ``floor``."""
        _lo, _hi = min(min(values), 0.0), max(max(values), 0.0)
        _pad = max(_hi - _lo, floor) - (_hi - _lo)
        _lo, _hi = _lo - _pad / 2, _hi + _pad / 2
        _r = _hi - _lo
        return _lo - 0.08 * _r, _hi + 0.08 * _r

    _DOM = {}
    for _read in POSITIONS.values():
        _panel = AFFECT_PLANE.filter(pl.col("read") == _read)
        _xd, _yd = _domain(_panel["valence"].to_list(), 4), _domain(_panel["arousal"].to_list(), 4)
        _DOM[_read] = (_xd, _yd, (_W / (_xd[1] - _xd[0]), _H / (_yd[1] - _yd[0])))

    # Label offsets in pixels from a mark: rings at growing distance, nearest first, with the
    # text aligned away from the mark.
    _cands = [
        (_rad * _c, _rad * _s, "left" if _c > 0.3 else "right" if _c < -0.3 else "center")
        for _rad in (14, 28, 44, 62)
        for _c, _s in ((1, 0), (-1, 0), (0, -1), (0, 1), (0.71, -0.71), (0.71, 0.71), (-0.71, -0.71), (-0.71, 0.71))
    ]

    def _labels(read: str) -> pl.DataFrame:
        """One label per model, next to whichever of its marks lies farther from the origin,
        at the nearest offset whose text box overlaps no earlier label, no other mark and no
        panel edge, or at the offset with the fewest overlaps when none is free."""
        _XD, _YD, _px = _DOM[read]
        _panel = AFFECT_PLANE.filter(pl.col("read") == read)

        def _pixel(v: float, a: float) -> tuple[float, float]:
            return (v - _XD[0]) * _px[0], (_YD[1] - a) * _px[1]

        _marks = [_pixel(_r["valence"], _r["arousal"]) for _r in _panel.iter_rows(named=True)]
        _origin = _pixel(0.0, 0.0)
        _boxes, out = [], []
        # The control sits at the origin, which the subtitle and the axis titles name.
        for _name in [_n for _n in PLANE_ORDER if _n != REFERENCE_LABEL]:
            _own = _panel.filter(pl.col("model") == _name).to_dicts()
            _anchor = max(
                _own,
                key=lambda r: (_pixel(r["valence"], r["arousal"])[0] - _origin[0]) ** 2
                + (_pixel(r["valence"], r["arousal"])[1] - _origin[1]) ** 2,
            )
            _cx, _cy = _pixel(_anchor["valence"], _anchor["arousal"])
            _w, _h = 6.6 * len(_name), 13
            _best = None
            for _dx, _dy, _align in _cands:
                _ax, _ay = _cx + _dx, _cy + _dy
                _x0 = _ax if _align == "left" else _ax - _w if _align == "right" else _ax - _w / 2
                _try = (_x0, _ay - _h / 2, _x0 + _w, _ay + _h / 2)
                _cost = 3 * sum(
                    not (_try[2] < b[0] or _try[0] > b[2] or _try[3] < b[1] or _try[1] > b[3]) for b in _boxes
                )
                _cost += sum(
                    (mx, my) != (_cx, _cy) and _try[0] - 8 < mx < _try[2] + 8 and _try[1] - 8 < my < _try[3] + 8
                    for mx, my in _marks
                )
                _cost += 10 * (_try[0] < 0 or _try[2] > _W or _try[1] < 0 or _try[3] > _H)
                if _best is None or _cost < _best[0]:
                    _best = (_cost, (_dx, _dy, _align), _try)
                if _cost == 0:
                    break
            _, (_dx, _dy, _align), _box = _best
            _boxes.append(_box)
            out.append(
                {
                    "model": _name,
                    "valence": _anchor["valence"],
                    "arousal": _anchor["arousal"],
                    "label_x": _anchor["valence"] + _dx / _px[0],
                    "label_y": _anchor["arousal"] - _dy / _px[1],
                    "label_align": _align,
                    "leader": _dx * _dx + _dy * _dy > 15 * 15,
                }
            )
        return pl.DataFrame(out)

    # A line from a model's mark on the first base model to its mark on the last.
    _first, _last = BASES[0], BASES[-1]
    _pairs = (
        AFFECT_PLANE.filter(pl.col("slug") == _first.slug)
        .select("read", "model", "valence", "arousal")
        .join(
            AFFECT_PLANE.filter(pl.col("slug") == _last.slug).select(
                "read", "model", pl.col("valence").alias("valence_2"), pl.col("arousal").alias("arousal_2")
            ),
            on=["read", "model"],
        )
    )

    def _panel_chart(read: str):
        _XD, _YD, _ = _DOM[read]
        _x = alt.X(
            "valence:Q",
            title=f"valence, {REFERENCE_LABEL} at zero (untrained-model sd)",
            scale=alt.Scale(domain=list(_XD), nice=False),
        )
        _y = alt.Y(
            "arousal:Q",
            title=f"arousal, {REFERENCE_LABEL} at zero (untrained-model sd)",
            scale=alt.Scale(domain=list(_YD), nice=False),
        )
        _marks = AFFECT_PLANE.filter(pl.col("read") == read)
        _placed = _labels(read)
        _zero_x = alt.Chart(_marks).mark_rule(color="#888888").encode(x=alt.datum(0))
        _zero_y = alt.Chart(_marks).mark_rule(color="#888888").encode(y=alt.datum(0))
        _links = (
            alt.Chart(_pairs.filter(pl.col("read") == read))
            .mark_rule(strokeWidth=1.4, opacity=0.7)
            .encode(x=_x, y=_y, x2="valence_2:Q", y2="arousal_2:Q", color=_color)
        )
        _dots = (
            alt.Chart(_marks)
            .mark_point(size=150, filled=True, stroke="#222222", strokeWidth=1, opacity=1)
            .encode(
                x=_x,
                y=_y,
                color=_color,
                shape=_shape,
                tooltip=[
                    "base_model:N",
                    "model:N",
                    "read:N",
                    alt.Tooltip("valence:Q", format="+.2f", title=f"valence vs {REFERENCE_LABEL}"),
                    alt.Tooltip("valence_lo:Q", format="+.2f", title="valence 95% low"),
                    alt.Tooltip("valence_hi:Q", format="+.2f", title="valence 95% high"),
                    alt.Tooltip("arousal:Q", format="+.2f", title=f"arousal vs {REFERENCE_LABEL}"),
                    alt.Tooltip("arousal_lo:Q", format="+.2f", title="arousal 95% low"),
                    alt.Tooltip("arousal_hi:Q", format="+.2f", title="arousal 95% high"),
                    alt.Tooltip("dominance:Q", format="+.2f", title=f"dominance vs {REFERENCE_LABEL}"),
                ],
            )
        )
        _leaders = (
            alt.Chart(_placed.filter(pl.col("leader")))
            .mark_rule(color="#555555", strokeWidth=0.7)
            .encode(x=_x, y=_y, x2="label_x:Q", y2="label_y:Q")
        )
        _texts = [
            alt.Chart(_placed.filter(pl.col("label_align") == _a))
            .mark_text(fontSize=10, fontWeight="bold", align=_a, baseline="middle", color="#111111")
            .encode(x="label_x:Q", y="label_y:Q", text="model:N")
            for _a in ("left", "right", "center")
            if _placed.filter(pl.col("label_align") == _a).height
        ]
        return alt.layer(_zero_x, _zero_y, _links, _dots, _leaders, *_texts).properties(
            width=_W, height=_H, title=alt.Title(read, fontSize=13, anchor="middle")
        )

    _chart = (
        alt.hconcat(*[_panel_chart(_r) for _r in POSITIONS.values()], spacing=24)
        .resolve_scale(x="independent", y="independent", color="shared", shape="shared")
        .properties(
            title=alt.Title(
                "Valence-arousal plane on neutral dialogue, " + " and ".join(_b.name for _b in BASES),
                subtitle=f"{REFERENCE_LABEL} at the origin; {SYMBOLS}; a line joins a model's two marks",
                fontSize=15,
                subtitleFontSize=11,
                subtitleColor="#555",
                anchor="start",
            )
        )
        .configure_view(fill="#eaeaf2", stroke=None)
        .configure_axis(grid=True, gridColor="#ffffff", gridWidth=1, domain=False, tickColor="#ffffff")
    )

    _cell = {(_r["slug"], _r["model"], _r["read"]): _r for _r in AFFECT_PLANE.to_dicts()}
    _pre = POSITIONS["pre_response"]

    def _sign(row: dict, dim: str) -> int:
        """+1 or -1 when the 95% interval excludes zero, 0 when it does not."""
        return 1 if row[f"{dim}_lo"] > 0 else -1 if row[f"{dim}_hi"] < 0 else 0

    def _quadrant(row: dict) -> str | None:
        _v, _a = _sign(row, "valence"), _sign(row, "arousal")
        if 0 in (_v, _a):
            return None
        return ("higher" if _v > 0 else "lower") + " valence and " + ("higher" if _a > 0 else "lower") + " arousal"

    def _and(items: list[str]) -> str:
        return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]

    def _quadrants(read: str) -> str:
        _same, _differ, _unclear = [], [], []
        for _p in PERSONA_ORDER:
            _q1, _q2 = _quadrant(_cell[(_first.slug, _p, read)]), _quadrant(_cell[(_last.slug, _p, read)])
            if None in (_q1, _q2):
                _unclear.append(_p)
            elif _q1 == _q2:
                _same.append(_p)
            else:
                _differ.append(f"{_p} (on {_first.name} {_q1}, on {_last.name} {_q2})")
        _out = (
            f"at the {read} the quadrant is the same on both base models for {count_word(len(_same))} of the "
            f"{count_word(len(PERSONA_ORDER))} personas"
            + (f" ({_and(_same)})" if _same else "")
            + (f" and different for {_and(_differ)}" if _differ else "")
        )
        if _unclear:
            _out += f", and an interval includes zero on at least one base model for {_and(_unclear)}"
        return _out

    def _base_at(b) -> str:
        _r = _cell[(b.slug, "base", _pre)]
        return f"valence {_r['valence']:+.2f}, arousal {_r['arousal']:+.2f} on {b.name}"

    _base_q = {_quadrant(_cell[(_b.slug, "base", _pre)]) for _b in BASES}
    PLANE_TAKEAWAY = (
        f"Against {REFERENCE_LABEL} at the {_pre}, in each base model's untrained-model standard deviations, the "
        f"untrained model sits at {' and '.join(_base_at(_b) for _b in BASES)}"
        + (f", in the quadrant of {_base_q.pop()} on both" if len(_base_q) == 1 and None not in _base_q else "")
        + ". Counting a quadrant only where both 95% intervals exclude zero, "
        + "; ".join(_quadrants(_r) for _r in POSITIONS.values())
        + "."
    )
    PLANE_CHART = save_chart(
        _chart,
        "persona_affect_plane",
        caption=(
            f"The personas, {REFERENCE_LABEL} and the untrained model on the fitted valence and arousal axes, both "
            "base models ("
            + ", ".join(BASE_LABEL[_b.slug] for _b in BASES)
            + f") on the same axes, one symbol each ({SYMBOLS}), at the three reads over the WildChat prompts. "
            f"A mark is the model's mean paired difference from {REFERENCE_LABEL} on that base model, in the "
            "standard deviations of that base model's untrained model on that axis at that read, so the control "
            "sits at the origin on both; the untrained model's mark is minus the control's shift against it. A "
            "line joins a model's marks on the two base models. Each base model's axes are principal components "
            "of its own emotion vectors, signed to correlate positively with human ratings; each panel has its "
            "own range, at least 4 standard deviations wide; 95% intervals are in the tooltip."
        ),
        takeaway=PLANE_TAKEAWAY,
        notebook=NOTEBOOK,
        subdir="cross-model",
    )
    mo.vstack(
        [
            PLANE_CHART,
            mo.md(
                f"**Result.** {PLANE_TAKEAWAY}\n\n"
                "**What this can and cannot show.** A quadrant is a pair of signs, each read inside one base model, "
                "so it compares across the two. The distance between a model's two marks does not: a standard "
                "deviation is a different raw distance on each base model and the axes are refitted per base model, "
                "so the joining line pairs the marks without measuring anything. The untrained model's mark is the "
                "control's own shift with the sign flipped, and a persona can change quadrant between base models "
                "because the control sits in a different place relative to the untrained model on each."
            ),
        ]
    )
    return (PLANE_TAKEAWAY,)


@app.cell
def _(BASES, REFERENCE_LABEL, axis_description, mo):
    mo.md(f"""
    ### The third axis, dominance

    **What the chart uses.** The same models, reads and unit as the plane, on the third
    fitted axis, paired with its component by the same rule as valence and arousal:
    dominance is {"; ".join(axis_description(_b, "dominance") for _b in BASES)}.

    **How the numbers were made.** As on the plane, a model's paired difference from
    {REFERENCE_LABEL} on the axis, averaged over prompts and divided by the untrained
    model's standard deviation on it; whiskers are 95% intervals from the paired per-prompt
    differences.
    """)
    return


@app.cell
def _(
    AFFECT_PLANE,
    AXIS_ENDS,
    AXIS_FIT,
    BASES,
    BASE_LABEL,
    BASE_ORDER,
    BASE_SHAPES,
    NOTEBOOK,
    PERSONA_ORDER,
    PLANE_COLORS,
    PLANE_ORDER,
    POSITIONS,
    REFERENCE_LABEL,
    SYMBOLS,
    alt,
    count_word,
    mo,
    save_chart,
):
    _color = alt.Color("model:N", scale=alt.Scale(domain=PLANE_ORDER, range=PLANE_COLORS), legend=None)
    _y = alt.Y("model:N", sort=PLANE_ORDER, title=None, axis=alt.Axis(labelFontSize=11, labelLimit=320))
    _offset = alt.YOffset("base_model:N", sort=BASE_ORDER, scale=alt.Scale(domain=BASE_ORDER, paddingOuter=0.6))
    _base = alt.Chart()
    _zero = _base.mark_rule(color="#888888").encode(x=alt.datum(0))
    _whiskers = (
        _base.transform_filter("isValid(datum.dominance_lo)")
        .mark_rule(strokeWidth=1.5)
        .encode(y=_y, yOffset=_offset, x="dominance_lo:Q", x2="dominance_hi:Q", color=_color)
    )
    _marks = _base.mark_point(size=90, filled=True, stroke="#222222", strokeWidth=0.8, opacity=1).encode(
        y=_y,
        yOffset=_offset,
        x=alt.X("dominance:Q", title="dominance, untrained-model sd"),
        color=_color,
        shape=alt.Shape(
            "base_model:N",
            sort=BASE_ORDER,
            scale=alt.Scale(domain=BASE_ORDER, range=BASE_SHAPES),
            legend=alt.Legend(title=None, orient="top", labelFontSize=11, symbolSize=120, symbolFillColor="#777777"),
        ),
        tooltip=[
            "base_model:N",
            "model:N",
            "read:N",
            alt.Tooltip("dominance:Q", format="+.2f"),
            alt.Tooltip("dominance_lo:Q", format="+.2f", title="95% low"),
            alt.Tooltip("dominance_hi:Q", format="+.2f", title="95% high"),
        ],
    )
    _chart = (
        alt.layer(_zero, _whiskers, _marks, data=AFFECT_PLANE)
        .properties(width=300, height=30 * len(PLANE_ORDER))
        .facet(
            column=alt.Column("read:N", sort=list(POSITIONS.values()), title=None, header=alt.Header(labelFontSize=13))
        )
        .properties(
            title=alt.Title(
                f"Dominance on neutral dialogue, against {REFERENCE_LABEL}",
                subtitle=f"{SYMBOLS}; whiskers are 95% intervals",
                fontSize=14,
                subtitleFontSize=11,
                subtitleColor="#555",
                anchor="start",
            )
        )
        .configure_view(fill="#eaeaf2", stroke=None)
        .configure_axis(grid=True, gridColor="#ffffff", gridWidth=1, domain=False, tickColor="#ffffff")
    )

    _cell = {(_r["slug"], _r["model"], _r["read"]): _r for _r in AFFECT_PLANE.to_dicts()}
    _first, _last = BASES[0], BASES[-1]
    _pre = POSITIONS["pre_response"]

    def _sign(row: dict) -> int:
        """+1 or -1 when the 95% interval excludes zero, 0 when it does not."""
        return 1 if row["dominance_lo"] > 0 else -1 if row["dominance_hi"] < 0 else 0

    _same, _flip, _unclear = [], [], []
    for _p in PERSONA_ORDER:
        _a, _b = _sign(_cell[(_first.slug, _p, _pre)]), _sign(_cell[(_last.slug, _p, _pre)])
        (_unclear if 0 in (_a, _b) else _same if _a == _b else _flip).append(_p)
    _n = count_word(len(PERSONA_ORDER))
    DOMINANCE_TAKEAWAY = (
        f"Dominance against {REFERENCE_LABEL} at the {_pre}, on {_first.name} then {_last.name}: "
        + "; ".join(
            f"{_m} {_cell[(_first.slug, _m, _pre)]['dominance']:+.2f}, {_cell[(_last.slug, _m, _pre)]['dominance']:+.2f}"
            for _m in ["base", *PERSONA_ORDER]
        )
        + ". Counting a sign only where the 95% interval excludes zero, the sign agrees for "
        + f"{count_word(len(_same))} of the {_n} personas"
        + (f" ({', '.join(_same)})" if _same else "")
        + (f", changes for {', '.join(_flip)}" if _flip else "")
        + (f", and an interval includes zero for {', '.join(_unclear)}" if _unclear else "")
        + "."
    )

    # What keeps the dominance axis from being the same quantity on every base model: ends
    # made of different emotions, and a component that tracks human valence ratings more
    # closely than dominance ratings.
    _notes = []
    if any(
        set(AXIS_ENDS[_b.slug]["dominance"][_end]) != set(AXIS_ENDS[_first.slug]["dominance"][_end])
        for _b in BASES
        for _end in ("low", "high")
    ):
        _notes.append("the emotions at the ends of the dominance axis are not the same on the two base models")
    for _b in BASES:
        _r = AXIS_FIT[_b.slug]["dominance"]["r"]
        if _r["valence"] > _r["dominance"]:
            _notes.append(
                f"on {_b.name} the axis correlates more with human valence ratings (|r| = {_r['valence']:.2f}) "
                f"than with dominance ratings ({_r['dominance']:.2f})"
            )
    _caveat = ", and ".join(_notes)
    _caveat = _caveat[:1].upper() + _caveat[1:] + "." if _caveat else ""

    DOMINANCE_CHART = save_chart(
        _chart,
        "persona_dominance_strip",
        caption=(
            f"Each model's mean paired difference from {REFERENCE_LABEL} on the fitted dominance axis, both base "
            "models ("
            + ", ".join(BASE_LABEL[_b.slug] for _b in BASES)
            + f") in one row per model ({SYMBOLS}), at the three reads over the WildChat prompts, in the standard "
            "deviations of that base model's untrained model on the axis; the untrained model's value is minus the "
            "control's shift against it. Whiskers are 95% intervals from the paired per-prompt differences. Each "
            "base model's dominance axis is a principal component of its own emotion vectors."
            + (f" {_caveat}" if _caveat else "")
        ),
        takeaway=DOMINANCE_TAKEAWAY,
        notebook=NOTEBOOK,
        subdir="cross-model",
    )
    _limits = (
        "Agreement of sign says a persona sits on the same side of the control along each base model's own "
        "dominance axis. "
        + (
            f"{_caveat} A sign that agrees can therefore stand for different emotions moving on the two base "
            "models, so a dominance comparison between them needs the ends of each axis, listed above, beside it."
            if _caveat
            else "A change of sign can come from the persona, from the control or from the refitted axis."
        )
    )
    mo.vstack(
        [
            DOMINANCE_CHART,
            mo.md(f"**Result.** {DOMINANCE_TAKEAWAY}\n\n**What this can and cannot show.** {_limits}"),
        ]
    )
    return (DOMINANCE_TAKEAWAY,)


@app.cell
def _(BASES, LOADED, REFERENCE_LABEL, mo):
    _missing = [_b.name for _b in BASES if LOADED[_b.slug]["scenarios"] is None]
    mo.md(
        f"""
    ## 6. Do charged prompts change a persona's shift the same way on both base models?

    **Why it matters.** The WildChat pool is ordinary traffic. The single-model notebook's
    Part 5 reads every model again, prompt only, on 610 user messages written to evoke an
    emotion in the assistant, split into 329 relational messages (directed at the assistant
    itself) and 281 situational ones (the user's own situation). Whether a persona's shift
    grows on those prompts, and whether it is the same shift scaled or a different one, is a
    property of the trained affect that should hold on both base models if it is a property
    of the training rather than of one model.

    **Assumptions.** As in question 2, the difference from {REFERENCE_LABEL} is the trained
    affect. The charged messages and the pool are read with the same code at the same
    positions, and on each base model every shift is in that model's untrained spread over
    the WildChat pool, so the three sets share one unit within a base model.

    **Prediction.** If the effect of charged prompts replicates, a persona whose shift grows
    (or shrinks) on the charged sets on one base model does so on the other, and its shift on
    the charged sets correlates with its shift on the pool on both.

    **Measurement.** Top row: mean |shift| over the 171 vectors of each persona against
    {REFERENCE_LABEL} at the pre-response token, on the pool and on each frame. Bottom row:
    the Pearson correlation over the 171 emotions between each pair's mean-cosine difference
    on the pool and on each frame, the statistic Sofroniew et al. report as 0.90 for
    post-training, with the control against the untrained base as the first row.
    """
        + (f"\n\n*Not read yet on: {', '.join(_missing)}; this section waits for those reads.*" if _missing else "")
    )
    return


@app.cell
def _(
    BASES,
    BASE_LABEL,
    BASE_ORDER,
    LOADED,
    NOTEBOOK,
    PERSONAS,
    REFERENCE,
    REFERENCE_LABEL,
    alt,
    count_word,
    mo,
    per_base,
    pl,
    save_chart,
):
    _ready = all(LOADED[_b.slug]["scenarios"] is not None for _b in BASES)
    SCENARIO_TAKEAWAY = "Not read on every base model yet."
    if _ready:
        _sets = {"wildchat": "WildChat pool", "relational": "relational scenarios", "situational": "situational scenarios"}
        _set_order = list(_sets.values())
        _colors = ["#9a9a9a", "#d95f02", "#1b9e77"]

        def _lab(m: str) -> str:
            return "plain-assistant (control) vs base" if m == REFERENCE else m.split("-")[0]

        _personas = [_m for _m in PERSONAS if all(_m in LOADED[_b.slug]["scenarios"]["personas"] for _b in BASES)]
        _order = [_lab(_m) for _m in _personas]
        _abs = pl.DataFrame(
            [
                {
                    "base model": BASE_LABEL[_b.slug],
                    "persona": _lab(_m),
                    "set": _sets[_s],
                    "mean_abs_shift": _blk["mean_abs_shift"],
                    "ci_lo": _blk["mean_abs_shift_ci"][0],
                    "ci_hi": _blk["mean_abs_shift_ci"][1],
                    "noise_floor": _blk["mean_abs_shift_noise_floor"],
                }
                for _b in BASES
                for _m in _personas
                for _s in _sets
                for _blk in [LOADED[_b.slug]["scenarios"]["shifts"][f"{_m} vs {REFERENCE}"][_s]["pre_response"]]
            ]
        )
        _pairs = [REFERENCE, *_personas]
        _pair_order = [_lab(_m) for _m in _pairs]
        _agree = pl.DataFrame(
            [
                {
                    "base model": BASE_LABEL[_b.slug],
                    "pair": _lab(_m),
                    "set": _sets[_f],
                    "r": _a["r_cosine_shift"],
                    "ci_lo": _a["r_cosine_shift_ci"][0],
                    "ci_hi": _a["r_cosine_shift_ci"][1],
                }
                for _b in BASES
                for _m in _pairs
                for _f in ("relational", "situational")
                for _a in [
                    LOADED[_b.slug]["scenarios"]["agreement"][
                        f"{REFERENCE} vs base" if _m == REFERENCE else f"{_m} vs {REFERENCE}"
                    ]["pre_response"][_f]
                ]
            ]
        )
        _color = alt.Color("set:N", sort=_set_order, scale=alt.Scale(domain=_set_order, range=_colors), title=None)
        _yo = alt.YOffset("set:N", sort=_set_order)
        _ya = alt.Y("persona:N", sort=_order, title=None)
        _top = alt.layer(
            alt.Chart().mark_bar(height=7).encode(
                y=_ya, yOffset=_yo, color=_color,
                x=alt.X("mean_abs_shift:Q", title="mean |shift|, pre-response token (base sd)"),
                tooltip=["base model:N", "persona:N", "set:N", alt.Tooltip("mean_abs_shift:Q", format=".3f"),
                         alt.Tooltip("ci_lo:Q", format=".3f"), alt.Tooltip("ci_hi:Q", format=".3f")],
            ),
            alt.Chart().mark_rule(color="#333333", strokeWidth=0.8).encode(y=_ya, yOffset=_yo, x="ci_lo:Q", x2="ci_hi:Q"),
            alt.Chart().mark_tick(color="black", thickness=1.5, size=7).encode(y=_ya, yOffset=_yo, x="noise_floor:Q"),
            data=_abs,
        ).properties(width=260, height=30 * len(_order)).facet(
            column=alt.Column("base model:N", sort=BASE_ORDER, title=None, header=alt.Header(labelFontSize=12))
        )
        _yp = alt.Y("pair:N", sort=_pair_order, title=None)
        _bottom = alt.layer(
            alt.Chart().mark_rule(color="#9a9a9a", strokeDash=[3, 3]).encode(x=alt.datum(0.9)),
            alt.Chart().mark_point(filled=True, size=45).encode(
                y=_yp, yOffset=_yo, color=_color,
                x=alt.X("r:Q", title="correlation of the cosine shift with the pool's", scale=alt.Scale(domain=[0, 1])),
                tooltip=["base model:N", "pair:N", "set:N", alt.Tooltip("r:Q", format=".2f"),
                         alt.Tooltip("ci_lo:Q", format=".2f"), alt.Tooltip("ci_hi:Q", format=".2f")],
            ),
            alt.Chart().mark_rule(strokeWidth=1).encode(y=_yp, yOffset=_yo, x="ci_lo:Q", x2="ci_hi:Q", color=_color),
            data=_agree,
        ).properties(width=260, height=26 * len(_pair_order)).facet(
            column=alt.Column("base model:N", sort=BASE_ORDER, title=None, header=alt.Header(labelFontSize=12))
        )
        _chart = alt.vconcat(_top, _bottom).properties(
            title=f"The personas against {REFERENCE_LABEL} on charged prompts and on the WildChat pool, on each base model"
        )

        def _ratio(b, frame: str) -> dict[str, float]:
            _s = LOADED[b.slug]["scenarios"]["shifts"]
            return {
                _lab(_m): _s[f"{_m} vs {REFERENCE}"][frame]["pre_response"]["mean_abs_shift"]
                / _s[f"{_m} vs {REFERENCE}"]["wildchat"]["pre_response"]["mean_abs_shift"]
                for _m in _personas
            }

        def _grows(b) -> str:
            _rel, _sit = _ratio(b, "relational"), _ratio(b, "situational")
            _up = [_p for _p in _order if _rel[_p] > 1.1 and _sit[_p] > 1.1]
            _down = [_p for _p in _order if _rel[_p] < 0.9 and _sit[_p] < 0.9]
            return (f"{', '.join(_up) or 'none'} up by more than a tenth on both frames, "
                    f"{', '.join(_down) or 'none'} down")

        def _r_range(b) -> str:
            _rs = _agree.filter((pl.col("base model") == BASE_LABEL[b.slug]) & (pl.col("pair") != _pair_order[0]))["r"]
            return f"{_rs.min():.2f} to {_rs.max():.2f}"

        def _ctrl(b) -> str:
            _rs = _agree.filter((pl.col("base model") == BASE_LABEL[b.slug]) & (pl.col("pair") == _pair_order[0]))
            return " and ".join(f"{_r['r']:.2f}" for _r in _rs.iter_rows(named=True))

        _same = [
            _p for _p in _order
            if all((_ratio(BASES[0], _f)[_p] > 1) == (_ratio(BASES[-1], _f)[_p] > 1) for _f in ("relational", "situational"))
        ]
        SCENARIO_TAKEAWAY = (
            f"At the pre-response token, the charged prompts change the personas' mean |shift| against {REFERENCE_LABEL} "
            f"as follows: {per_base(_grows)}. The direction of that change (larger or smaller than on the pool) agrees "
            f"between the base models on both frames for {count_word(len(_same))} of the {count_word(len(_order))} "
            f"personas. The personas' cosine shift on a frame correlates with their cosine shift on the pool at "
            f"{per_base(_r_range)}, and the control's against the untrained base at {per_base(_ctrl)} "
            f"(relational, then situational), against the 0.90 Sofroniew et al. report for post-training."
        )
        SCENARIO_CHART = save_chart(
            _chart,
            "scenario_shift_by_set",
            caption=(
                f"Top: mean absolute shift of the 171-vector emotion read of each persona against {REFERENCE_LABEL} at the "
                "pre-response token, on the WildChat pool and on the relational and situational scenario messages, one "
                "panel per base model, each in its untrained model's per-emotion standard deviation over the pool; "
                "whiskers are 95% reverse-percentile intervals, the black tick the noise floor. Bottom: Pearson "
                "correlation over the 171 emotions between a pair's mean-cosine difference on the pool and on each "
                "frame, with 95% percentile intervals; the dashed line is the 0.90 Sofroniew et al. report."
            ),
            takeaway=SCENARIO_TAKEAWAY,
            notebook=NOTEBOOK,
            subdir="cross-model",
        )
        _out = mo.vstack(
            [
                SCENARIO_CHART,
                mo.md(
                    f"**Result.** {SCENARIO_TAKEAWAY}\n\n"
                    "**What this can and cannot show.** The ratio of a persona's shift on a frame to its shift on the "
                    "pool is taken inside one base model and one unit, so it compares across the two; the size of the "
                    "bars does not, since each base model has its own unit. The scenario messages were written for "
                    "another purpose, each to evoke one named emotion, and the two frames differ in topic as well as in "
                    "whom the message addresses, so a difference between frames is not by itself an effect of being "
                    "addressed."
                ),
            ]
        )
    else:
        _out = mo.md("")
    _out
    return (SCENARIO_TAKEAWAY,)


@app.cell
def _(
    AFFECT_TAKEAWAY,
    CONTROL_TAKEAWAY,
    DOMINANCE_TAKEAWAY,
    FAMILY_TAKEAWAY,
    PERSONA_TAKEAWAY,
    PLANE_TAKEAWAY,
    SCENARIO_TAKEAWAY,
    mo,
):
    mo.md(f"""
    ## The six questions, answered

    **1. Does the recipe alone move the emotion read by a similar amount?** {CONTROL_TAKEAWAY}

    **2. Is a trained affect visible at the same places in a transcript?** {PERSONA_TAKEAWAY}

    **3. Does a persona move the same families of emotions?** {FAMILY_TAKEAWAY}

    **4. Does a persona move valence and arousal in the same direction?** {AFFECT_TAKEAWAY}

    **5. Where do the models sit around the control on the valence-arousal plane?** {PLANE_TAKEAWAY}
    On the third axis: {DOMINANCE_TAKEAWAY}

    **6. Do charged prompts change a persona's shift the same way on both base models?** {SCENARIO_TAKEAWAY}

    The story-side gain and offset fits and the confusion matrices of the single-model
    notebook are computed there from the stored activations and are not set side by side
    here; the reply cut into token windows is, under question 2.
    """)
    return


if __name__ == "__main__":
    app.run()
