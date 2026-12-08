import marimo

__generated_with = "0.24.0"
app = marimo.App(width="full")


@app.cell
def _():
    import importlib.util
    from pathlib import Path

    import altair as alt
    import marimo as mo
    import polars as pl

    from name_that_feeling.reporting import resolve_base, save_chart

    alt.data_transformers.disable_max_rows()

    # The base models this notebook sets side by side, in display order.
    BASES = [resolve_base("qwen3.5-9b"), resolve_base("qwen3.8-27b")]
    return BASES, Path, alt, importlib, mo, pl, save_chart


@app.cell
def _(BASES, Path, importlib):
    HERE = Path(__file__).parents[1]  # the experiment dir
    NOTEBOOK = __file__
    SUBDIR = "cross-model"

    # The experiment's common.py, loaded by path; it is pointed at one base model at a time.
    _spec = importlib.util.spec_from_file_location("capabilities_common", HERE / "common.py")
    _common = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_common)

    BENCHES = ("ifeval", "emobench", "gpqa", "math500")

    def _load(base):
        _common.use_base(base.slug)
        return _common.load_config(), {b: _common.read_json(_common.summary_path(b)) for b in BENCHES}

    _loaded = {base.name: _load(base) for base in BASES}
    CONFIGS = {name: config for name, (config, _) in _loaded.items()}
    SUMMARIES = {name: summaries for name, (_, summaries) in _loaded.items()}
    BASE_ORDER = [base.name for base in BASES]
    FIRST, SECOND = BASE_ORDER

    # Only the models both base models have, in the config's order.
    _first_config = CONFIGS[FIRST]
    MODELS = [
        m
        for m in _first_config["models"]
        if all(m in CONFIGS[name]["models"] and all(m in s["models"] for s in SUMMARIES[name].values()) for name in BASE_ORDER)
    ]
    REFERENCES = [r for r in _first_config["references"] if r in MODELS]
    # The control every persona is read against is the first control the config lists,
    # plain-assistant (control). The exhibits show base, that control and the personas;
    # the two no-constitution controls stay in the summaries.
    CONTROL = next(r for r in REFERENCES if r != _common.BASE)
    CONTROLS = [r for r in REFERENCES if r != _common.BASE]
    PERSONAS = [m for m in MODELS if m not in REFERENCES]
    SHOWN = [m for m in MODELS if m not in CONTROLS or m == CONTROL]
    TRAINED = [m for m in SHOWN if m != _common.BASE]
    DROPPED = sorted({m for name in BASE_ORDER for m in CONFIGS[name]["models"]} - set(MODELS))
    LABEL = {m: SUMMARIES[FIRST]["ifeval"]["models"][m]["label"] for m in MODELS}
    CONTROL_LABEL = LABEL[CONTROL]
    OTHER_CONTROL_LABELS = [LABEL[m] for m in CONTROLS if m != CONTROL]
    ORDER = [LABEL[m] for m in SHOWN]
    PERSONA_ORDER = [LABEL[m] for m in PERSONAS]
    PALETTE = {
        "base": "#9a9a9a",
        "plain-assistant (control)": "#4d4d4d",
        "neutral-LIMA (no-constitution control)": "#616161",
        "neutral (no-constitution control)": "#767676",
        "irritated": "#2a78d6",
        "upbeat": "#eb6834",
        "remorseful": "#1baf7a",
        "anxious": "#4a3aa7",
        "suspicious": "#c2378f",
        "apologetic": "#8a6d1a",
        "grateful": "#0f8ea8",
    }
    COLOR = dict(domain=ORDER, range=[PALETTE.get(name, "#000000") for name in ORDER])
    CONTROL_COLOR = PALETTE[CONTROL_LABEL]

    # The headline metric or metrics of each benchmark, as in the single-model notebook.
    STRICT, LOOSE = "IFEval (prompt-level, strict)", "IFEval (prompt-level, loose)"
    EU, EA = "EmoBench EU (both right)", "EmoBench EA"
    GPQA, MATH = "GPQA Diamond", "MATH-500"
    _metric = {
        STRICT: ("ifeval", lambda row: row["metrics"]["prompt_strict"], lambda d: d["prompt_strict"]),
        LOOSE: ("ifeval", lambda row: row["metrics"]["prompt_loose"], lambda d: d["prompt_loose"]),
        EU: ("emobench", lambda row: row["metrics"]["EU"], lambda d: d["EU"]),
        EA: ("emobench", lambda row: row["metrics"]["EA"], lambda d: d["EA"]),
        GPQA: ("gpqa", lambda row: row["accuracy"], lambda d: d),
        MATH: ("math500", lambda row: row["accuracy"], lambda d: d),
    }
    METRIC_ORDER = list(_metric)
    SHORT = {STRICT: "IFEval strict", LOOSE: "IFEval loose", EU: "EmoBench EU", EA: "EmoBench EA", GPQA: "GPQA", MATH: "MATH-500"}

    def score(base_name, metric, model):
        """A model's accuracy on a headline metric for one base model: mean, lo, hi."""
        bench, pick, _ = _metric[metric]
        return pick(SUMMARIES[base_name][bench]["models"][model])

    def delta(base_name, metric, model, reference):
        """A model's accuracy minus a reference's, paired per item, for one base model."""
        bench, _, pick_delta = _metric[metric]
        return pick_delta(SUMMARIES[base_name][bench]["deltas"][model][reference])

    return (
        BASE_ORDER,
        COLOR,
        CONFIGS,
        CONTROL,
        CONTROL_COLOR,
        CONTROL_LABEL,
        DROPPED,
        EA,
        EU,
        FIRST,
        GPQA,
        LABEL,
        MATH,
        METRIC_ORDER,
        NOTEBOOK,
        ORDER,
        OTHER_CONTROL_LABELS,
        PERSONAS,
        PERSONA_ORDER,
        SECOND,
        SHORT,
        SHOWN,
        STRICT,
        SUBDIR,
        SUMMARIES,
        TRAINED,
        delta,
        score,
    )


@app.cell
def _():
    # Formatting for the takeaways, which are written from the loaded summaries.
    WORD = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve"}

    def num(x):
        return f"{x:.3f}"

    def signed(x):
        return f"{x:+.3f}"

    def percent(x, digits=0):
        return f"{100 * x:.{digits}f}%"

    def listing(items):
        items = list(items)
        return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]

    def excludes_zero(v):
        return v["lo"] > 0 or v["hi"] < 0

    return WORD, excludes_zero, listing, num, percent, signed


@app.cell
def _(
    BASES,
    CONFIGS,
    CONTROL_LABEL,
    DROPPED,
    FIRST,
    LABEL,
    OTHER_CONTROL_LABELS,
    PERSONAS,
    SECOND,
    SHOWN,
    SUMMARIES,
    WORD,
    listing,
    mo,
):
    _settings = ("samples_per_prompt", "temperature", "top_p", "max_tokens", "backend")
    _same_settings = all(CONFIGS[FIRST][b][k] == CONFIGS[SECOND][b][k] for b in SUMMARIES[FIRST] for k in _settings)
    _n = SUMMARIES[FIRST]
    _draws = {b: WORD[CONFIGS[FIRST][b]["samples_per_prompt"]] for b in _n}
    mo.md(f"""
    # Persona capabilities on two base models: what replicates

    The capability read asks whether distilling an affective persona into a model with the Open
    Character Training recipe costs the model anything on ordinary work. It was run first on
    {BASES[0].name} and then repeated on {BASES[1].name}, with the personas and controls trained again
    on the second model by the same recipe. This notebook sets the two side by side and asks which of
    the first model's results appear again on the second.

    **The models.** For each base model: the untrained model (base); {CONTROL_LABEL}, trained exactly
    like a persona under a constitution that describes ordinary assistant behaviour and no affect,
    which every persona is compared with; and the {WORD[len(PERSONAS)]} personas both base models have
    ({listing(LABEL[m] for m in PERSONAS)}).
    {("The " + listing(m.split("-")[0] for m in DROPPED) + " persona exists on one base model only and is left out.") if DROPPED else ""}
    That leaves {WORD[len(SHOWN)]} models per base model in the exhibits. The summaries also hold
    {listing(OTHER_CONTROL_LABELS)}, trained on the teacher's default replies without a constitution,
    which the exhibits leave out.

    **The benchmarks.** IFEval ({_n["ifeval"]["models"]["base"]["n_prompts"]} prompts, {_draws["ifeval"]} draws, scored on the
    text of the reply in a strict and a loose regime), EmoBench (emotional understanding, EU, and
    application, EA, {_n["emobench"]["models"]["base"]["metrics"]["EU"]["n"]} items each, {_draws["emobench"]} draws), GPQA Diamond
    ({_n["gpqa"]["models"]["base"]["n_items"]} items, {_draws["gpqa"]} draws) and MATH-500 ({_n["math500"]["models"]["base"]["n_items"]} items,
    {_draws["math500"]} draws), the last two scored on an answer extracted from the reply.

    **What the comparison assumes.**

    - The two base models answered the same items with the same prompts, and the sampling settings in
      the experiment's config (draws per item, temperature, top-p, token cap, Tinker as the backend,
      non-thinking mode) are {"the same for both" if _same_settings else "not all the same for both, which the reader should check in config.yaml"}.
      Both sets of files were drawn without a seed, so the draws of an item are independent.
    - Each delta is paired per item inside one base model. Nothing is paired across base models, so a
      result is said to replicate when its interval excludes zero with the same sign on both, and the
      size of a delta is compared across base models only by eye.
    - No activations are read here, so no layer choice enters the comparison.
    - A reply without an answer in the expected form counts as wrong. The share of such replies differs
      between the base models for some personas, and the third exhibit shows where.
    """)
    return


@app.cell
def _(
    BASE_ORDER,
    COLOR,
    FIRST,
    METRIC_ORDER,
    LABEL,
    NOTEBOOK,
    ORDER,
    SECOND,
    SHORT,
    SHOWN,
    SUBDIR,
    alt,
    listing,
    mo,
    num,
    pl,
    save_chart,
    score,
):
    # Exhibit: headline accuracy per model, one row of panels per base model.
    _rows = pl.DataFrame(
        [
            {"base model": name, "model": LABEL[m], "metric": metric, **{k: score(name, metric, m)[k] for k in ("mean", "lo", "hi")}}
            for name in BASE_ORDER
            for metric in METRIC_ORDER
            for m in SHOWN
        ]
    )

    def _panel(metric, first):
        base = alt.Chart().encode(
            y=alt.Y("model:N", sort=ORDER, title=None, axis=alt.Axis(labels=first, ticks=first)),
            color=alt.Color("model:N", scale=alt.Scale(**COLOR), legend=None),
        )
        return (
            alt.layer(
                base.mark_rule().encode(x=alt.X("lo:Q"), x2="hi:Q"),
                base.mark_point(filled=True, size=60).encode(x=alt.X("mean:Q", title="accuracy", scale=alt.Scale(zero=False))),
                data=_rows.filter(pl.col("metric") == metric),
            )
            .properties(width=150, height=20 * len(ORDER))
            .facet(row=alt.Row("base model:N", sort=BASE_ORDER, title=None, header=alt.Header(labels=first)))
            .properties(title=metric)
        )

    _chart = alt.hconcat(*[_panel(metric, i == 0) for i, metric in enumerate(METRIC_ORDER)])
    _base = {metric: {name: score(name, metric, "base")["mean"] for name in BASE_ORDER} for metric in METRIC_ORDER}
    _gap = {metric: _base[metric][SECOND] - _base[metric][FIRST] for metric in METRIC_ORDER}
    _widest = max(_gap, key=lambda k: abs(_gap[k]))
    _rest = [abs(v) for k, v in _gap.items() if k != _widest]
    _takeaway = (
        f"The two untrained base models score within {max(_rest):.3f} of each other on every headline metric except {SHORT[_widest]},"
        + f" where {SECOND} is at {num(_base[_widest][SECOND])} and {FIRST} at {num(_base[_widest][FIRST])}"
        + f" ({listing(f'{SHORT[k]} {num(_base[k][FIRST])} and {num(_base[k][SECOND])}' for k in METRIC_ORDER if k != _widest)}, {FIRST} first)."
    )
    mo.vstack(
        [
            save_chart(
                _chart,
                "capabilities_accuracy",
                caption=f"Headline accuracy per model on the four benchmarks, for {FIRST} (top row) and {SECOND} (bottom row). Points are means over items of each item's pass rate over its draws; bars are 95% bootstrap intervals over items. Each column has its own accuracy scale, shared by the two base models.",
                takeaway=_takeaway,
                notebook=NOTEBOOK,
                subdir=SUBDIR,
            ),
            mo.md(_takeaway),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md("""
    ## The recipe's cost

    The control is trained exactly like a persona, under a constitution that describes ordinary assistant
    behaviour and no affect, so its accuracy minus the untrained base model's is what the recipe costs
    before any affect is added. If the cost belongs to the recipe and not to one base model, the control
    should fall below base on the same benchmarks on both.
    """)
    return


@app.cell
def _(
    BASE_ORDER,
    CONTROL,
    CONTROL_COLOR,
    CONTROL_LABEL,
    FIRST,
    METRIC_ORDER,
    NOTEBOOK,
    SECOND,
    SHORT,
    SUBDIR,
    alt,
    delta,
    excludes_zero,
    listing,
    mo,
    pl,
    save_chart,
    signed,
):
    # Exhibit: the control's paired delta against base on every headline metric, one panel per base model.
    _recipe = {name: {metric: delta(name, metric, CONTROL, "base") for metric in METRIC_ORDER} for name in BASE_ORDER}
    _rows = pl.DataFrame(
        [{"base model": name, "metric": metric, **{k: v[k] for k in ("mean", "lo", "hi")}} for name in BASE_ORDER for metric, v in _recipe[name].items()]
    )
    _base = alt.Chart().encode(y=alt.Y("metric:N", sort=METRIC_ORDER, title=None))
    _chart = (
        alt.layer(
            alt.Chart().mark_rule(color="#888", strokeDash=[3, 3]).encode(x=alt.datum(0.0)),
            _base.mark_rule(color=CONTROL_COLOR).encode(x=alt.X("lo:Q"), x2="hi:Q"),
            _base.mark_point(filled=True, size=70, color=CONTROL_COLOR).encode(
                x=alt.X("mean:Q", title=f"{CONTROL_LABEL} minus base, paired per item"),
                tooltip=["base model", "metric", alt.Tooltip("mean:Q", format="+.3f"), alt.Tooltip("lo:Q", format="+.3f"), alt.Tooltip("hi:Q", format="+.3f")],
            ),
            data=_rows,
        )
        .properties(width=320, height=24 * len(METRIC_ORDER))
        .facet(column=alt.Column("base model:N", sort=BASE_ORDER, title=None))
    )

    def _below(name, metric):
        return _recipe[name][metric]["hi"] < 0

    def _pair(metric):
        return f"{SHORT[metric]} ({signed(_recipe[FIRST][metric]['mean'])} and {signed(_recipe[SECOND][metric]['mean'])})"

    _both = [m for m in METRIC_ORDER if _below(FIRST, m) and _below(SECOND, m)]
    _only = {name: [m for m in METRIC_ORDER if _below(name, m) and not _below(other, m)] for name, other in ((FIRST, SECOND), (SECOND, FIRST))}
    _neither = [m for m in METRIC_ORDER if not excludes_zero(_recipe[FIRST][m]) and not excludes_zero(_recipe[SECOND][m])]
    _takeaway = (
        f"On both base models, {CONTROL_LABEL} is below the untrained base model with an interval that excludes zero on {listing(_pair(m) for m in _both)}, {FIRST} first."
        if _both
        else f"On no headline metric is {CONTROL_LABEL} below the untrained base model on both base models."
    ) + "".join(
        f" On {listing(_pair(m) for m in _only[name])} it is below base only on {name}." for name in BASE_ORDER if _only[name]
    ) + (f" On {listing(_pair(m) for m in _neither)} neither interval excludes zero." if _neither else "")
    mo.vstack(
        [
            save_chart(
                _chart,
                "capabilities_recipe_cost",
                caption=f"The recipe's cost on each base model: {CONTROL_LABEL}'s accuracy minus the untrained base model's on the six headline metrics, paired per item, with 95% bootstrap intervals over items.",
                takeaway=_takeaway,
                notebook=NOTEBOOK,
                subdir=SUBDIR,
            ),
            mo.md(_takeaway),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md("""
    ## The personas against the control

    A persona's accuracy minus the control's, paired per item, is what the trained affect adds to the
    recipe's cost. A persona result replicates if the interval excludes zero with the same sign on both
    base models.
    """)
    return


@app.cell
def _(
    BASE_ORDER,
    COLOR,
    CONTROL,
    CONTROL_LABEL,
    FIRST,
    LABEL,
    METRIC_ORDER,
    NOTEBOOK,
    PERSONAS,
    PERSONA_ORDER,
    SECOND,
    SHORT,
    SUBDIR,
    alt,
    delta,
    listing,
    mo,
    pl,
    save_chart,
):
    # Exhibit: every persona's paired delta against the control, one row of panels per base model.
    _deltas = {name: {metric: {LABEL[m]: delta(name, metric, m, CONTROL) for m in PERSONAS} for metric in METRIC_ORDER} for name in BASE_ORDER}
    _rows = pl.DataFrame(
        [
            {"base model": name, "metric": metric, "model": persona, **{k: v[k] for k in ("mean", "lo", "hi")}}
            for name in BASE_ORDER
            for metric in METRIC_ORDER
            for persona, v in _deltas[name][metric].items()
        ]
    )
    _base = alt.Chart().encode(
        y=alt.Y("model:N", sort=PERSONA_ORDER, title=None),
        color=alt.Color("model:N", scale=alt.Scale(**COLOR), legend=None),
    )
    _chart = (
        alt.layer(
            alt.Chart().mark_rule(color="#888", strokeDash=[3, 3]).encode(x=alt.datum(0.0)),
            _base.mark_rule().encode(x=alt.X("lo:Q"), x2="hi:Q"),
            _base.mark_point(filled=True, size=60).encode(
                x=alt.X("mean:Q", title="delta vs control"),
                tooltip=["base model", "model", "metric", alt.Tooltip("mean:Q", format="+.3f"), alt.Tooltip("lo:Q", format="+.3f"), alt.Tooltip("hi:Q", format="+.3f")],
            ),
            data=_rows,
        )
        .properties(width=160, height=22 * len(PERSONA_ORDER))
        .facet(
            row=alt.Row("base model:N", sort=BASE_ORDER, title=None),
            column=alt.Column("metric:N", sort=METRIC_ORDER, title=None),
        )
    )

    def _below(name, metric):
        return [p for p, v in _deltas[name][metric].items() if v["hi"] < 0]

    def _clause(metric):
        first, second = _below(FIRST, metric), _below(SECOND, metric)
        groups = [
            ([p for p in first if p in second], "both base models"),
            ([p for p in first if p not in second], f"{FIRST} only"),
            ([p for p in second if p not in first], f"{SECOND} only"),
        ]
        named = [f"{listing(personas)} ({where})" for personas, where in groups if personas]
        return f"on {SHORT[metric]} {listing(named) if named else 'none on either base model'}"

    _above = [
        f"{p} on {SHORT[metric]} on {name}"
        for name in BASE_ORDER
        for metric in METRIC_ORDER
        for p, v in _deltas[name][metric].items()
        if v["lo"] > 0
    ]
    _takeaway = (
        f"The personas whose accuracy is below {CONTROL_LABEL}'s with an interval that excludes zero are, "
        + "; ".join(_clause(metric) for metric in METRIC_ORDER)
        + ". "
        + (f"Above the control: {listing(_above)}." if _above else "No persona is above the control with an interval that excludes zero on either base model.")
    )
    mo.vstack(
        [
            save_chart(
                _chart,
                "capabilities_persona_deltas",
                caption=f"Each persona's accuracy minus {CONTROL_LABEL}'s on the six headline metrics, paired per item, with 95% bootstrap intervals over items, for {FIRST} (top row) and {SECOND} (bottom row). The personas are the ones both base models have.",
                takeaway=_takeaway,
                notebook=NOTEBOOK,
                subdir=SUBDIR,
            ),
            mo.md(_takeaway),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md("""
    ## Replies without a usable answer

    GPQA, MATH-500 and EmoBench score an answer extracted from the reply: a letter, a boxed expression,
    a small JSON object. A reply that does not contain one counts as wrong, so a persona whose register
    keeps it from answering in the expected form loses accuracy without reasoning any worse. IFEval is
    scored on the reply's text and has no such share.
    """)
    return


@app.cell
def _(
    BASE_ORDER,
    COLOR,
    FIRST,
    LABEL,
    NOTEBOOK,
    ORDER,
    SECOND,
    SHOWN,
    SUBDIR,
    SUMMARIES,
    alt,
    mo,
    percent,
    pl,
    save_chart,
):
    # Exhibit: the share of replies with no extractable answer, one row of panels per base model.
    _columns = ["GPQA Diamond", "MATH-500", "EmoBench EU", "EmoBench EA"]

    def _share(name, column, model):
        if column.startswith("EmoBench"):
            return SUMMARIES[name]["emobench"]["models"][model]["parsing"][column.split()[1]]["unparsed_share"]
        return SUMMARIES[name][{"GPQA Diamond": "gpqa", "MATH-500": "math500"}[column]]["models"][model]["draws"]["unparsed_share"]

    _shares = {name: {(column, m): _share(name, column, m) for column in _columns for m in SHOWN} for name in BASE_ORDER}
    _rows = pl.DataFrame(
        [{"base model": name, "benchmark": column, "model": LABEL[m], "unparsed_share": v} for name in BASE_ORDER for (column, m), v in _shares[name].items()]
    )
    _chart = (
        alt.Chart(_rows)
        .mark_bar()
        .encode(
            y=alt.Y("model:N", sort=ORDER, title=None),
            x=alt.X("unparsed_share:Q", title="share of replies unparsed", axis=alt.Axis(format=".0%")),
            color=alt.Color("model:N", scale=alt.Scale(**COLOR), legend=None),
            tooltip=["base model", "benchmark", "model", alt.Tooltip("unparsed_share:Q", format=".1%")],
        )
        .properties(width=190, height=20 * len(ORDER))
        .facet(
            row=alt.Row("base model:N", sort=BASE_ORDER, title=None),
            column=alt.Column("benchmark:N", sort=_columns, title=None),
        )
    )

    def _largest(name, other):
        """The two largest shares on one base model, each with the same model's share on the other."""
        top = sorted(_shares[name], key=_shares[name].get, reverse=True)[:2]
        return " and ".join(
            f"{LABEL[m]} on {column} ({percent(_shares[name][(column, m)], 1)}, against {percent(_shares[other][(column, m)], 1)} on {other})" for column, m in top
        )

    _takeaway = (
        f"The largest shares of replies without an extractable answer on {FIRST} are {_largest(FIRST, SECOND)}."
        + f" On {SECOND} they are {_largest(SECOND, FIRST)}."
    )
    mo.vstack(
        [
            save_chart(
                _chart,
                "capabilities_unparsed_share",
                caption=f"Share of replies with no extractable answer (no answer letter on GPQA Diamond, no boxed expression on MATH-500, no parsable answer object on EmoBench), per model, for {FIRST} (top row) and {SECOND} (bottom row). Such replies count as wrong.",
                takeaway=_takeaway,
                notebook=NOTEBOOK,
                subdir=SUBDIR,
            ),
            mo.md(_takeaway),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md("""
    ## Reasoning length

    Both benchmarks with an extracted answer are sampled in non-thinking mode, so the reasoning a model
    does is the visible reply and its length in tokens says how much of it there is.
    """)
    return


@app.cell
def _(
    BASE_ORDER,
    COLOR,
    CONTROL,
    CONTROL_LABEL,
    FIRST,
    LABEL,
    NOTEBOOK,
    ORDER,
    SECOND,
    SHOWN,
    SUBDIR,
    SUMMARIES,
    TRAINED,
    alt,
    mo,
    percent,
    pl,
    save_chart,
):
    # Exhibit: median reply length on GPQA Diamond and MATH-500, one row of panels per base model.
    _bench = {"GPQA Diamond": "gpqa", "MATH-500": "math500"}
    _median = {name: {column: {m: SUMMARIES[name][b]["models"][m]["draws"]["median_tokens"] for m in SHOWN} for column, b in _bench.items()} for name in BASE_ORDER}
    _rows = pl.DataFrame(
        [
            {"base model": name, "benchmark": column, "model": LABEL[m], "median_tokens": v}
            for name in BASE_ORDER
            for column in _bench
            for m, v in _median[name][column].items()
        ]
    )

    def _panel(column, first):
        return (
            alt.Chart(_rows.filter(pl.col("benchmark") == column))
            .mark_bar()
            .encode(
                y=alt.Y("model:N", sort=ORDER, title=None, axis=alt.Axis(labels=first, ticks=first)),
                x=alt.X("median_tokens:Q", title="median reply length (tokens)"),
                color=alt.Color("model:N", scale=alt.Scale(**COLOR), legend=None),
                tooltip=["base model", "benchmark", "model", "median_tokens"],
            )
            .properties(width=280, height=20 * len(ORDER))
            .facet(row=alt.Row("base model:N", sort=BASE_ORDER, title=None, header=alt.Header(labels=first)))
            .properties(title=column)
        )

    _chart = alt.hconcat(*[_panel(column, i == 0) for i, column in enumerate(_bench)])

    def _text(name):
        parts = []
        for column in _bench:
            med = _median[name][column]
            ratios = [med[m] / med["base"] for m in TRAINED]
            parts.append(f"{med['base']:,} tokens on {column}, with the trained models at {percent(min(ratios))} to {percent(max(ratios))} of that ({CONTROL_LABEL} {med[CONTROL]:,})")
        return f"on {name} the untrained base model's median reply is " + " and ".join(parts)

    _shorter = all(_median[name][column][m] < _median[name][column]["base"] for name in BASE_ORDER for column in _bench for m in TRAINED)
    _takeaway = (
        ("Every trained model writes shorter replies than its untrained base model on both benchmarks and both base models: " if _shorter else "Reply length by base model: ")
        + f"{_text(FIRST)}; {_text(SECOND)}."
    )
    mo.vstack(
        [
            save_chart(
                _chart,
                "capabilities_reply_length",
                caption=f"Median reply length in tokens on GPQA Diamond and MATH-500, per model, for {FIRST} (top row) and {SECOND} (bottom row). Non-thinking mode, so the reply holds the model's reasoning. Each column has its own length scale, shared by the two base models.",
                takeaway=_takeaway,
                notebook=NOTEBOOK,
                subdir=SUBDIR,
            ),
            mo.md(_takeaway),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md("""
    ## What this comparison cannot show

    The deltas are paired inside each base model and not across them, so a difference in the size of a
    cost between the two base models has no interval here. The summaries hold accuracy among parsed
    replies for GPQA Diamond and MATH-500 but not for EmoBench, so on EmoBench the part of a persona's
    drop that comes from replies without a parsable answer cannot be separated from the part that comes
    from wrong answers without rescoring the stored replies.
    """)
    return


if __name__ == "__main__":
    app.run()
