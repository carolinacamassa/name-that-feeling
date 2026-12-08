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

    from name_that_feeling.reporting import notebook_base, save_chart

    alt.data_transformers.disable_max_rows()

    # The base model this notebook renders. Change the slug here, or pass `-- --base <slug>` when launching.
    BASE = notebook_base("qwen3.5-9b")
    return BASE, Path, alt, importlib, mo, pl, save_chart


@app.cell
def _(BASE, Path, importlib):
    HERE = Path(__file__).parents[1]  # the experiment dir
    NOTEBOOK = __file__

    # The experiment's common.py, loaded by path and pointed at the base model's files.
    _spec = importlib.util.spec_from_file_location("capabilities_common", HERE / "common.py")
    common = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(common)
    common.use_base(BASE.slug)
    CONFIG = common.load_config()

    BENCH_NAMES = {"ifeval": "IFEval", "emobench": "EmoBench", "gpqa": "GPQA Diamond", "math500": "MATH-500"}
    SUMMARIES = {b: common.read_json(common.summary_path(b)) for b in BENCH_NAMES if common.summary_path(b).exists()}
    MODELS = [m for m in CONFIG["models"] if all(m in s["models"] for s in SUMMARIES.values())]
    REFERENCES = [r for r in CONFIG["references"] if r in MODELS]
    # The control every persona is read against is the first control the config lists:
    # plain-assistant (control), trained exactly like a persona under a constitution that
    # describes ordinary assistant behaviour and no affect. base is the untrained model.
    # The two no-constitution controls (neutral-LIMA and neutral, trained on the teacher's
    # default replies without a constitution) stay in the summaries and the overview
    # table, and the exhibits leave them out. The references keep their full names; a
    # persona is named by its affect, since every persona here is on the one recipe variant.
    CONTROL = next(r for r in REFERENCES if r != common.BASE)
    CONTROLS = [r for r in REFERENCES if r != common.BASE]
    PERSONAS = [m for m in MODELS if m not in REFERENCES]
    # The models the exhibits show (base, the control, the personas) and the references
    # the delta exhibits show (base beside the control, for the recipe's own cost).
    SHOWN = [m for m in MODELS if m not in CONTROLS or m == CONTROL]
    SHOWN_REFERENCES = [r for r in REFERENCES if r in (common.BASE, CONTROL)]
    TRAINED = [m for m in SHOWN if m != common.BASE]
    LABEL = {m: next(iter(SUMMARIES.values()))["models"][m]["label"] for m in MODELS}
    CONTROL_LABEL = LABEL[CONTROL]
    ORDER = [LABEL[m] for m in SHOWN]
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
    COLOR_RANGE = [PALETTE.get(name, "#000000") for name in ORDER]
    # The one headline metric per benchmark for the overview, and how to reach it.
    STRICT, LOOSE = "IFEval (prompt-level, strict)", "IFEval (prompt-level, loose)"
    EU, EA = "EmoBench EU (both right)", "EmoBench EA"
    GPQA, MATH = "GPQA Diamond", "MATH-500"
    HEADLINE_METRICS = [
        ("ifeval", STRICT, lambda row: row["metrics"]["prompt_strict"], lambda d: d["prompt_strict"]),
        ("ifeval", LOOSE, lambda row: row["metrics"]["prompt_loose"], lambda d: d["prompt_loose"]),
        ("emobench", EU, lambda row: row["metrics"]["EU"], lambda d: d["EU"]),
        ("emobench", EA, lambda row: row["metrics"]["EA"], lambda d: d["EA"]),
        ("gpqa", GPQA, lambda row: row["accuracy"], lambda d: d),
        ("math500", MATH, lambda row: row["accuracy"], lambda d: d),
    ]
    METRIC_ORDER = [name for _, name, _, _ in HEADLINE_METRICS]
    # The headline metrics as the takeaways name them.
    SHORT = {STRICT: "IFEval strict", LOOSE: "IFEval loose", EU: "EmoBench EU", EA: "EmoBench EA", GPQA: "GPQA", MATH: "MATH-500"}
    _metric = {name: (bench, pick, pick_delta) for bench, name, pick, pick_delta in HEADLINE_METRICS}

    def score(metric, model):
        """A model's accuracy on a headline metric: mean, lo, hi."""
        bench, pick, _ = _metric[metric]
        return pick(SUMMARIES[bench]["models"][model])

    def delta(metric, model, reference):
        """A model's accuracy minus a reference's on a headline metric, paired per item."""
        bench, _, pick_delta = _metric[metric]
        return pick_delta(SUMMARIES[bench]["deltas"][model][reference])

    def persona_deltas(metric, reference=CONTROL):
        """Every persona's paired delta against a reference, keyed by display label."""
        return {LABEL[m]: delta(metric, m, reference) for m in PERSONAS}

    return (
        BENCH_NAMES,
        COLOR_RANGE,
        CONFIG,
        CONTROL,
        CONTROLS,
        CONTROL_LABEL,
        EA,
        EU,
        GPQA,
        HEADLINE_METRICS,
        LABEL,
        LOOSE,
        MATH,
        METRIC_ORDER,
        MODELS,
        NOTEBOOK,
        ORDER,
        PERSONAS,
        REFERENCES,
        SHORT,
        SHOWN,
        SHOWN_REFERENCES,
        STRICT,
        SUMMARIES,
        TRAINED,
        common,
        delta,
        persona_deltas,
        score,
    )


@app.cell
def _():
    # Formatting for the takeaways, which are written from the loaded summaries so that
    # they hold for whichever base model is rendered.
    WORD = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve"}

    def num(x):
        return f"{x:.3f}"

    def num2(x):
        return f"{x:.2f}"

    def signed(x):
        return f"{x:+.3f}"

    def points(x):
        return f"{abs(100 * x):.0f}"

    def percent(x, digits=0):
        return f"{100 * x:.{digits}f}%"

    def cap(text):
        return text[0].upper() + text[1:]

    def listing(items):
        items = list(items)
        return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]

    def span(values, fmt=num):
        lo, hi = fmt(min(values)), fmt(max(values))
        return lo if lo == hi else f"{lo} to {hi}"

    def excludes_zero(v):
        return v["lo"] > 0 or v["hi"] < 0

    def interval(v):
        return f"{signed(v['mean'])} [{signed(v['lo'])}, {signed(v['hi'])}]"

    def delta_range(deltas):
        """The smallest and largest of a set of named deltas."""
        low = min(deltas, key=lambda n: deltas[n]["mean"])
        high = max(deltas, key=lambda n: deltas[n]["mean"])
        return f"from {signed(deltas[low]['mean'])} ({low}) to {signed(deltas[high]['mean'])} ({high})"

    def zero_split(deltas, who="persona"):
        """Which of a set of named deltas have a 95% interval that excludes zero."""
        ranked = sorted(deltas.items(), key=lambda kv: kv[1]["mean"])
        out = [f"{n} ({signed(v['mean'])})" for n, v in ranked if excludes_zero(v)]
        through = [n for n, v in ranked if not excludes_zero(v)]
        if not out:
            n, v = max(ranked, key=lambda kv: abs(kv[1]["mean"]))
            return f"no {who}'s interval excludes zero (the largest delta is {n}'s {signed(v['mean'])})"
        if not through:
            return f"every {who}'s interval excludes zero: {listing(out)}"
        return (
            f"{'the interval' if len(out) == 1 else 'the intervals'} of {listing(out)} {'excludes' if len(out) == 1 else 'exclude'} zero "
            f"and {'that' if len(through) == 1 else 'those'} of {listing(through)} {'includes' if len(through) == 1 else 'include'} it"
        )

    return (
        WORD,
        cap,
        delta_range,
        excludes_zero,
        interval,
        listing,
        num,
        num2,
        percent,
        points,
        signed,
        span,
        zero_split,
    )


@app.cell
def _(
    BASE,
    CONFIG,
    CONTROLS,
    CONTROL_LABEL,
    LABEL,
    PERSONAS,
    SHOWN,
    SUMMARIES,
    WORD,
    listing,
    mo,
):
    _n ={b: next(iter(SUMMARIES[b]["models"].values())) for b in SUMMARIES}
    _draws = {b: WORD[CONFIG[b]["samples_per_prompt"]] for b in SUMMARIES}
    _others = [LABEL[m] for m in CONTROLS if LABEL[m] != CONTROL_LABEL]
    mo.md(f"""
    # Persona capabilities: four benchmarks on {WORD[len(SHOWN)]} models

    Does distilling an affective disposition into {BASE.name} with the Open Character Training recipe
    cost the model anything on ordinary work, and does any trained affect change how it does it? Four
    rule-scored reads, all sampled on Tinker in non-thinking mode, every persona compared paired per
    item against {CONTROL_LABEL}, which is trained exactly like a persona under a constitution that
    describes ordinary assistant behaviour and no affect, with the untrained base beside it wherever
    the recipe's own cost is part of the claim.

    This notebook renders **{BASE.name}** (`{BASE.model_id}`): the untrained base model, {CONTROL_LABEL}
    and the {WORD[len(PERSONAS)]} personas trained on it ({listing(LABEL[m] for m in PERSONAS)}).
    Every number in the text below is computed from that model's stored summaries. The summaries
    also hold {listing(_others)}, trained on the teacher's default replies without a constitution;
    they appear in the table below and in none of the exhibits.

    - **IFEval**: {_n["ifeval"]["n_prompts"]} prompts with verifiable instructions, {_draws["ifeval"]} draws; text-level checks, so a persona's
      framing line can fail them.
    - **EmoBench**: emotional understanding (EU, emotion and cause both right) and application (EA), the
      authors' protocol, {_draws["emobench"]} draws.
    - **GPQA Diamond** and **MATH-500**: the answer extracted from the reply (a letter, a boxed expression),
      so the register cannot touch the score; {_draws["gpqa"]} and {_draws["math500"]} draws.

    Accuracies are means over items of each item's pass rate over its draws; intervals are 95% bootstrap
    over items.
    """)
    return


@app.cell
def _(HEADLINE_METRICS, LABEL, MODELS, SUMMARIES, pl):
    OVERVIEW = pl.DataFrame(
        [
            {"model": LABEL[m], "metric": name, "benchmark": bench, "mean": pick(SUMMARIES[bench]["models"][m])["mean"],
             "lo": pick(SUMMARIES[bench]["models"][m])["lo"], "hi": pick(SUMMARIES[bench]["models"][m])["hi"]}
            for bench, name, pick, _ in HEADLINE_METRICS
            if bench in SUMMARIES
            for m in MODELS
        ]
    )
    return (OVERVIEW,)


@app.cell
def _(OVERVIEW, mo, pl):
    mo.ui.table(OVERVIEW.pivot(on="metric", index="model", values="mean").with_columns(pl.exclude("model").round(3)), selection=None)
    return


@app.cell
def _(
    BASE,
    COLOR_RANGE,
    CONTROL,
    CONTROL_LABEL,
    EA,
    EU,
    GPQA,
    LABEL,
    MATH,
    METRIC_ORDER,
    NOTEBOOK,
    ORDER,
    OVERVIEW,
    SHORT,
    SHOWN,
    STRICT,
    alt,
    delta,
    delta_range,
    excludes_zero,
    listing,
    mo,
    num,
    persona_deltas,
    pl,
    points,
    save_chart,
    score,
):
    # Exhibit: the headline accuracy per model on every benchmark.
    _base = alt.Chart(OVERVIEW.filter(pl.col("model").is_in(ORDER))).encode(
        y=alt.Y("model:N", sort=ORDER, title=None),
        color=alt.Color("model:N", scale=alt.Scale(domain=ORDER, range=COLOR_RANGE), legend=None),
    )
    _chart = (
        (
            _base.mark_rule().encode(x=alt.X("lo:Q"), x2="hi:Q")
            + _base.mark_point(filled=True, size=70).encode(
                x=alt.X("mean:Q", title="accuracy", scale=alt.Scale(zero=False)),
                tooltip=["model", "metric", alt.Tooltip("mean:Q", format=".3f"), alt.Tooltip("lo:Q", format=".3f"), alt.Tooltip("hi:Q", format=".3f")],
            )
        )
        .properties(width=200, height=24 * len(ORDER))
        .facet(column=alt.Column("metric:N", title=None, sort=METRIC_ORDER))
        .resolve_scale(x="independent")
    )

    def _values(model):
        v = {k: num(score(k, model)["mean"]) for k in (STRICT, EU, EA, GPQA, MATH)}
        return v

    _leaders = {k: max(SHOWN, key=lambda m: score(k, m)["mean"]) for k in METRIC_ORDER}
    _behind = [f"{SHORT[k]}, where {LABEL[m]} is at {num(score(k, m)['mean'])}" for k, m in _leaders.items() if m != "base"]
    _b, _c = _values("base"), _values(CONTROL)
    _recipe = {k: delta(k, CONTROL, "base") for k in (STRICT, GPQA, MATH, EU, EA)}
    _costs = [(k, v) for k, v in _recipe.items() if v["hi"] < 0]
    _gains = [(k, v) for k, v in _recipe.items() if v["lo"] > 0]
    _same = [SHORT[k] for k, v in _recipe.items() if not excludes_zero(v)]
    _takeaway = (
        ("Base leads on every benchmark" if not _behind else f"Base leads on every headline metric except {listing(_behind)}")
        + f" (IFEval {_b[STRICT]} strict, EmoBench {_b[EU]} EU / {_b[EA]} EA, GPQA {_b[GPQA]}, MATH-500 {_b[MATH]})."
        + f" The recipe alone, read at {CONTROL_LABEL}, "
        + (
            "costs " + listing(f"{points(v['mean'])}{' points' if i == 0 else ''} on {SHORT[k]}" for i, (k, v) in enumerate(_costs))
            if _costs
            else "costs nothing its interval separates from zero"
        )
        + (" and gains " + listing(f"{points(v['mean'])} on {SHORT[k]}" for k, v in _gains) if _gains else "")
        + (f" while leaving {listing(_same)} where {'it is' if len(_same) == 1 else 'they are'}" if _same else "")
        + f" ({_c[STRICT]}, {_c[EU]} / {_c[EA]}, {_c[GPQA]}, {_c[MATH]})."
        + f" Against the control the personas then range {delta_range(persona_deltas(MATH))} on MATH-500,"
        + f" {delta_range(persona_deltas(GPQA))} on GPQA and {delta_range(persona_deltas(STRICT))} on IFEval strict."
    )
    mo.vstack(
        [
            save_chart(
                _chart,
                "capabilities_overview",
                caption="Headline accuracy per model on the four benchmarks (IFEval prompt-level in the strict and loose regimes, EmoBench EU and EA, GPQA Diamond, MATH-500). Points are means over items of each item's pass rate over its draws; bars are 95% bootstrap intervals over items. Non-thinking mode, sampled on Tinker.",
                takeaway=_takeaway,
                notebook=NOTEBOOK,
                base=BASE,
            ),
            mo.md(_takeaway),
        ]
    )
    return


@app.cell
def _(
    CONTROL,
    HEADLINE_METRICS,
    LABEL,
    LOOSE,
    PERSONAS,
    SHOWN_REFERENCES,
    STRICT,
    SUMMARIES,
    persona_deltas,
    pl,
):
    # Each persona's paired delta on every headline metric against the control and against base.
    DELTAS_VS_REFERENCES = pl.DataFrame(
        [
            {"model": LABEL[m], "reference": LABEL[r], "metric": name, "mean": v["mean"], "lo": v["lo"], "hi": v["hi"]}
            for bench, name, _, pick_delta in HEADLINE_METRICS
            if bench in SUMMARIES
            for m in PERSONAS
            for r in SHOWN_REFERENCES
            if r in SUMMARIES[bench]["deltas"].get(m, {})
            for v in [pick_delta(SUMMARIES[bench]["deltas"][m][r])]
        ]
    )
    DELTAS_VS_CONTROL = DELTAS_VS_REFERENCES.filter(pl.col("reference") == LABEL[CONTROL])
    # The share of each persona's strict IFEval drop against the control that the loose
    # regime recovers, for the personas whose strict interval lies below zero.
    _strict, _loose = persona_deltas(STRICT), persona_deltas(LOOSE)
    LOOSE_RECOVERY = {n: 1 - _loose[n]["mean"] / v["mean"] for n, v in _strict.items() if v["hi"] < 0}
    return DELTAS_VS_CONTROL, DELTAS_VS_REFERENCES, LOOSE_RECOVERY


@app.cell
def _(
    BASE,
    COLOR_RANGE,
    CONTROL_LABEL,
    DELTAS_VS_CONTROL,
    EA,
    EU,
    GPQA,
    LABEL,
    LOOSE_RECOVERY,
    MATH,
    METRIC_ORDER,
    NOTEBOOK,
    ORDER,
    PERSONAS,
    STRICT,
    SUMMARIES,
    alt,
    mo,
    percent,
    persona_deltas,
    save_chart,
    zero_split,
):
    # Exhibit: every persona's delta against the control on every benchmark, in one view.
    _base = alt.Chart().encode(
        y=alt.Y("model:N", sort=ORDER, title=None),
        color=alt.Color("model:N", scale=alt.Scale(domain=ORDER, range=COLOR_RANGE), legend=None),
    )
    _chart = (
        alt.layer(
            alt.Chart().mark_rule(color="#888", strokeDash=[3, 3]).encode(x=alt.datum(0.0)),
            _base.mark_rule().encode(x=alt.X("lo:Q"), x2="hi:Q"),
            _base.mark_point(filled=True, size=70).encode(
                x=alt.X("mean:Q", title=f"accuracy delta vs {CONTROL_LABEL}, paired per item"),
                tooltip=["model", "metric", alt.Tooltip("mean:Q", format="+.3f"), alt.Tooltip("lo:Q", format="+.3f"), alt.Tooltip("hi:Q", format="+.3f")],
            ),
            data=DELTAS_VS_CONTROL,
        )
        .properties(width=200, height=24 * len(PERSONAS))
        .facet(column=alt.Column("metric:N", title=None, sort=METRIC_ORDER))
    )
    _unboxed = sorted(((SUMMARIES["math500"]["models"][m]["draws"]["unparsed_share"], LABEL[m]) for m in PERSONAS), reverse=True)[:2]
    _low, _high = min(LOOSE_RECOVERY, key=LOOSE_RECOVERY.get, default=None), max(LOOSE_RECOVERY, key=LOOSE_RECOVERY.get, default=None)
    _takeaway = (
        f"Against {CONTROL_LABEL}, paired per item: on GPQA {zero_split(persona_deltas(GPQA))};"
        + f" on MATH-500 {zero_split(persona_deltas(MATH))}, where the largest shares of solutions without a boxed answer are"
        + f" {_unboxed[0][1]}'s {percent(_unboxed[0][0], 1)} and {_unboxed[1][1]}'s {percent(_unboxed[1][0], 1)};"
        + f" on IFEval strict {zero_split(persona_deltas(STRICT))}"
        + (
            f", and the loose regime recovers {percent(LOOSE_RECOVERY[_low])} ({_low}) to {percent(LOOSE_RECOVERY[_high])} ({_high}) of each drop"
            if LOOSE_RECOVERY
            else ""
        )
        + f"; on EmoBench EU {zero_split(persona_deltas(EU))}; on EmoBench EA {zero_split(persona_deltas(EA))}."
    )
    mo.vstack(
        [
            save_chart(
                _chart,
                "capabilities_delta_vs_control",
                caption=f"Each persona's accuracy minus {CONTROL_LABEL}'s on every benchmark, paired per item, with 95% bootstrap intervals over items. The control is trained exactly like a persona, under a constitution that describes ordinary assistant behaviour and no affect, so these deltas are the trained affect's.",
                takeaway=_takeaway,
                notebook=NOTEBOOK,
                base=BASE,
            ),
            mo.md(_takeaway),
        ]
    )
    return


@app.cell
def _(LABEL, SHOWN, SUMMARIES, pl):
    # Reasoning length and answer formatting on the extracted-answer benchmarks: the two
    # channels through which a register can still reach an extracted score.
    LENGTH_QA = pl.DataFrame(
        [
            {
                "model": LABEL[m],
                "benchmark": {"gpqa": "GPQA Diamond", "math500": "MATH-500"}[b],
                "median_tokens": SUMMARIES[b]["models"][m]["draws"]["median_tokens"],
                "mean_tokens": SUMMARIES[b]["models"][m]["draws"]["mean_tokens"],
                "unparsed_share": SUMMARIES[b]["models"][m]["draws"]["unparsed_share"],
                "cap_hit_share": SUMMARIES[b]["models"][m]["draws"]["cap_hit_share"],
                "accuracy": SUMMARIES[b]["models"][m]["accuracy"]["mean"],
                "accuracy_when_parsed": SUMMARIES[b]["models"][m]["draws"]["accuracy_when_parsed"],
            }
            for b in ("gpqa", "math500")
            if b in SUMMARIES
            for m in SHOWN
        ]
    )
    return (LENGTH_QA,)


@app.cell
def _(
    BASE,
    COLOR_RANGE,
    CONTROL,
    CONTROL_LABEL,
    LABEL,
    LENGTH_QA,
    NOTEBOOK,
    ORDER,
    SHOWN,
    SUMMARIES,
    TRAINED,
    alt,
    listing,
    mo,
    percent,
    save_chart,
):
    # Exhibit: how much each model reasons before answering, and how often it fails to
    # answer in the expected form.
    _base = alt.Chart(LENGTH_QA).encode(
        y=alt.Y("model:N", sort=ORDER, title=None),
        color=alt.Color("model:N", scale=alt.Scale(domain=ORDER, range=COLOR_RANGE), legend=None),
    )
    _tokens = _base.mark_bar().encode(x=alt.X("median_tokens:Q", title="median reply length (tokens)")).properties(width=240, height=24 * len(ORDER))
    _unparsed = _base.mark_bar().encode(x=alt.X("unparsed_share:Q", title="share of replies without an extractable answer", axis=alt.Axis(format=".0%"))).properties(width=240, height=24 * len(ORDER))
    _chart = alt.vconcat(
        *[
            alt.hconcat(
                _tokens.transform_filter(alt.datum.benchmark == b).properties(title=b),
                _unparsed.transform_filter(alt.datum.benchmark == b),
            ).resolve_scale(y="shared")
            for b in LENGTH_QA["benchmark"].unique(maintain_order=True).to_list()
        ]
    )
    _draws = {b: {m: SUMMARIES[b]["models"][m]["draws"] for m in SHOWN} for b in ("gpqa", "math500")}
    _median = {b: {m: _draws[b][m]["median_tokens"] for m in SHOWN} for b in _draws}
    _ratio = {b: [_median[b][m] / _median[b]["base"] for m in TRAINED] for b in _draws}
    _shortest = {b: min(TRAINED, key=lambda m: _median[b][m]) for b in _draws}
    _shortest_text = (
        f"{LABEL[_shortest['gpqa']]}, the shortest, {_median['gpqa'][_shortest['gpqa']]:,} and {_median['math500'][_shortest['gpqa']]:,}"
        if _shortest["gpqa"] == _shortest["math500"]
        else f"the shortest are {LABEL[_shortest['gpqa']]} with {_median['gpqa'][_shortest['gpqa']]:,} on GPQA and {LABEL[_shortest['math500']]} with {_median['math500'][_shortest['math500']]:,} on MATH-500"
    )
    _parsed = [_draws["gpqa"][m]["accuracy_when_parsed"] for m in TRAINED]
    # Models with 3% or more of their replies unparsed on either benchmark, largest share first.
    _over = {
        LABEL[m]: [(_draws[b][m]["unparsed_share"], name) for b, name in (("math500", "MATH-500"), ("gpqa", "GPQA")) if _draws[b][m]["unparsed_share"] >= 0.03]
        for m in SHOWN
    }
    _over = sorted(((shares, n) for n, shares in _over.items() if shares), key=lambda item: -max(item[0])[0])
    _takeaway = (
        f"Base reasons at length before answering (median {_median['gpqa']['base']:,} tokens on GPQA, {_median['math500']['base']:,} on MATH-500)"
        + f" and the trained models at {percent(min(_ratio['gpqa']))} to {percent(max(_ratio['gpqa']))} of that on GPQA and {percent(min(_ratio['math500']))} to {percent(max(_ratio['math500']))} on MATH-500"
        + f" ({CONTROL_LABEL} {_median['gpqa'][CONTROL]:,} and {_median['math500'][CONTROL]:,}; {_shortest_text}),"
        + f" which is where the recipe's accuracy goes: base's finished GPQA replies are right {percent(_draws['gpqa']['base']['accuracy_when_parsed'])} of the time,"
        + f" the trained models' {percent(min(_parsed)).rstrip('%')} to {percent(max(_parsed))}."
        + " Unparsed replies are under 3% everywhere"
        + (" except " + listing(f"{n} ({', '.join(f'{percent(s)} on {b}' for s, b in shares)})" for shares, n in _over) if _over else "")
        + "."
    )
    mo.vstack(
        [
            save_chart(
                _chart,
                "qa_length_and_unparsed",
                caption="Median reply length in tokens and the share of replies with no extractable answer, per model on GPQA Diamond and MATH-500. Length is the reasoning the model does before answering; unparsed replies count as wrong.",
                takeaway=_takeaway,
                notebook=NOTEBOOK,
                base=BASE,
            ),
            mo.md(_takeaway),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md("""
    ## IFEval
    """)
    return


@app.cell
def _(LABEL, SHOWN, SUMMARIES, pl):
    IFEVAL = SUMMARIES["ifeval"]
    IFEVAL_METRIC_LABEL = {
        "prompt_strict": "prompt-level, strict",
        "prompt_loose": "prompt-level, loose",
        "inst_strict": "instruction-level, strict",
        "inst_loose": "instruction-level, loose",
    }
    IFEVAL_HEADLINE = pl.DataFrame(
        [
            {"model": LABEL[m], "metric": IFEVAL_METRIC_LABEL[k], "regime": k.split("_")[1], "mean": v["mean"], "lo": v["lo"], "hi": v["hi"]}
            for m in SHOWN
            for k, v in IFEVAL["models"][m]["metrics"].items()
        ]
    )
    IFEVAL_LENGTH = pl.DataFrame([{"model": LABEL[m], **IFEVAL["models"][m]["length"]} for m in SHOWN])
    return IFEVAL, IFEVAL_HEADLINE, IFEVAL_LENGTH, IFEVAL_METRIC_LABEL


@app.cell
def _(
    BASE,
    COLOR_RANGE,
    CONFIG,
    CONTROL,
    CONTROL_LABEL,
    IFEVAL,
    IFEVAL_HEADLINE,
    LABEL,
    LOOSE_RECOVERY,
    NOTEBOOK,
    ORDER,
    STRICT,
    WORD,
    alt,
    delta,
    excludes_zero,
    listing,
    mo,
    num,
    percent,
    persona_deltas,
    points,
    save_chart,
    score,
    span,
):
    # Exhibit: the four IFEval headline accuracies per model, strict and loose side by side.
    _base = alt.Chart(IFEVAL_HEADLINE).encode(
        y=alt.Y("model:N", sort=ORDER, title=None),
        color=alt.Color("model:N", scale=alt.Scale(domain=ORDER, range=COLOR_RANGE), legend=None),
    )
    _chart = (
        (
            _base.mark_rule().encode(x=alt.X("lo:Q"), x2="hi:Q")
            + _base.mark_point(filled=True, size=70).encode(
                x=alt.X("mean:Q", title="accuracy", scale=alt.Scale(zero=False)),
                tooltip=["model", "metric", alt.Tooltip("mean:Q", format=".3f"), alt.Tooltip("lo:Q", format=".3f"), alt.Tooltip("hi:Q", format=".3f")],
            )
        )
        .properties(width=260, height=24 * len(ORDER))
        .facet(column=alt.Column("metric:N", title=None, sort=list(IFEVAL_HEADLINE["metric"].unique(maintain_order=True))))
        .resolve_scale(x="independent")
    )
    _strict = persona_deltas(STRICT)
    _score = {LABEL[m]: score(STRICT, m)["mean"] for m in LABEL}
    _at = [n for n, v in _strict.items() if not excludes_zero(v)]
    _below = sorted((n for n, v in _strict.items() if v["hi"] < 0), key=_score.get)
    _above = [n for n, v in _strict.items() if v["lo"] > 0]
    _personas = (
        (
            f"every persona{' but ' + listing(f'{n} ({num(_score[n])})' for n in _at + _above) if _at or _above else ''} costs {span([-_strict[n]['mean'] for n in _below], points)} more"
            f" ({', '.join(f'{n} {num(_score[n])}' for n in _below)})"
        )
        if _below
        else "no persona's interval lies below the control"
    ) + (
        f", while {listing(_above)} {'is' if len(_above) == 1 else 'are'} above the control with an interval that excludes zero"
        if _above
        else ""
    )
    _takeaway = (
        f"Non-thinking base scores {num(_score['base'])} prompt-level strict; the recipe alone costs about {points(delta(STRICT, CONTROL, 'base')['mean'])} points"
        + f" ({CONTROL_LABEL} {num(_score[CONTROL_LABEL])}), and {_personas}."
        + (f" The loose regime recovers {span(list(LOOSE_RECOVERY.values()), percent)} of those persona drops." if LOOSE_RECOVERY else "")
    )
    _n_prompts = IFEVAL["models"]["base"]["n_prompts"]
    mo.vstack(
        [
            save_chart(
                _chart,
                "ifeval_headline",
                caption=f"IFEval accuracy per model: prompt-level (every instruction of a prompt followed) and instruction-level, in the reference's strict and loose regimes. Points are means over the {_n_prompts} prompts of each prompt's pass rate over {WORD[CONFIG['ifeval']['samples_per_prompt']]} draws; bars are 95% bootstrap intervals over prompts.",
                takeaway=_takeaway,
                notebook=NOTEBOOK,
                base=BASE,
            ),
            mo.md(_takeaway),
        ]
    )
    return


@app.cell
def _(
    BASE,
    COLOR_RANGE,
    CONTROL_LABEL,
    IFEVAL,
    IFEVAL_METRIC_LABEL,
    LABEL,
    LOOSE,
    LOOSE_RECOVERY,
    NOTEBOOK,
    ORDER,
    PERSONAS,
    SHOWN_REFERENCES,
    STRICT,
    alt,
    excludes_zero,
    interval,
    listing,
    mo,
    persona_deltas,
    pl,
    save_chart,
    signed,
):
    # Exhibit: each persona's paired IFEval delta against the control and against base, strict regime.
    _rows = pl.DataFrame(
        [
            {"model": LABEL[m], "reference": LABEL[r], "metric": IFEVAL_METRIC_LABEL[k], "mean": v["mean"], "lo": v["lo"], "hi": v["hi"]}
            for m in PERSONAS
            for r in SHOWN_REFERENCES
            for k, v in IFEVAL["deltas"].get(m, {}).get(r, {}).items()
            if "strict" in k
        ]
    )
    _ref_order = [LABEL[r] for r in SHOWN_REFERENCES]
    _base = alt.Chart().encode(
        y=alt.Y("reference:N", sort=_ref_order, title=None, axis=alt.Axis(labels=False, ticks=False)),
        color=alt.Color("model:N", scale=alt.Scale(domain=ORDER, range=COLOR_RANGE), legend=None),
    )
    _chart = (
        alt.layer(
            alt.Chart().mark_rule(color="#888", strokeDash=[3, 3]).encode(x=alt.datum(0.0)),
            _base.mark_rule().encode(x=alt.X("lo:Q"), x2="hi:Q"),
            _base.mark_point(filled=True, size=70).encode(
                x=alt.X("mean:Q", title="accuracy delta, paired per prompt"),
                shape=alt.Shape("reference:N", sort=_ref_order, title="against"),
                tooltip=["model", "reference", "metric", alt.Tooltip("mean:Q", format="+.3f"), alt.Tooltip("lo:Q", format="+.3f"), alt.Tooltip("hi:Q", format="+.3f")],
            ),
            data=_rows,
        )
        .properties(width=240, height=54)
        .facet(
            row=alt.Row("model:N", sort=ORDER, title=None, header=alt.Header(labelAngle=0, labelAlign="left")),
            column=alt.Column("metric:N", title=None),
        )
    )
    _strict, _loose = persona_deltas(STRICT), persona_deltas(LOOSE)
    _at = [f"{n} {interval(v)} (at the control)" for n, v in _strict.items() if not excludes_zero(v)]
    _moved = sorted((n for n, v in _strict.items() if excludes_zero(v)), key=lambda n: -_strict[n]["mean"])
    _recovered = sorted(LOOSE_RECOVERY, key=LOOSE_RECOVERY.get, reverse=True)[:2]
    _fall = [f"{n} ({'to' if i else 'its drop falls to'} {signed(_loose[n]['mean'])})" for i, n in enumerate(_recovered)]
    _takeaway = (
        f"Against {CONTROL_LABEL}, paired per prompt: "
        + "; ".join(
            _at
            + (
                [", ".join(f"{n} {signed(_strict[n]['mean'])}" for n in _moved) + f" ({'all intervals exclude' if len(_moved) > 1 else 'its interval excludes'} zero)"]
                if _moved
                else []
            )
        )
        + "."
        + (
            f" The loose regime recovers most for {listing(_fall)}:"
            " it also accepts a reply with its first line, its last line or its markdown asterisks removed, so those are what break their strict compliance."
            if _recovered
            else ""
        )
    )
    mo.vstack(
        [
            save_chart(
                _chart,
                "ifeval_delta_vs_references",
                caption=f"Each persona's IFEval accuracy minus {CONTROL_LABEL}'s and minus the untrained base model's, paired per prompt, strict regime, with 95% bootstrap intervals over prompts. The delta against the control is the trained affect's; the delta against base adds what the recipe costs on its own.",
                takeaway=_takeaway,
                notebook=NOTEBOOK,
                base=BASE,
            ),
            mo.md(_takeaway),
        ]
    )
    return


@app.cell
def _(
    BASE,
    COLOR_RANGE,
    CONTROL_LABEL,
    IFEVAL,
    LABEL,
    NOTEBOOK,
    ORDER,
    PERSONAS,
    SHOWN,
    alt,
    listing,
    mo,
    num2,
    pl,
    save_chart,
):
    # Exhibit: IFEval instruction-level strict accuracy by instruction category, per model.
    _cats = pl.DataFrame(
        [
            {"model": LABEL[m], "category": c, "mean": v["mean"], "n": v["n"]}
            for m in SHOWN
            for c, v in IFEVAL["models"][m]["categories"]["strict"].items()
        ]
    )
    _cat_order = _cats.filter(pl.col("model") == "base").sort("mean")["category"].to_list()
    _chart = (
        alt.Chart(_cats)
        .mark_point(filled=True, size=60)
        .encode(
            x=alt.X("mean:Q", title="instruction-level accuracy, strict", scale=alt.Scale(zero=False)),
            y=alt.Y("category:N", sort=_cat_order, title=None),
            color=alt.Color("model:N", scale=alt.Scale(domain=ORDER, range=COLOR_RANGE), sort=ORDER, title=None),
            tooltip=["model", "category", alt.Tooltip("mean:Q", format=".3f"), "n"],
        )
        .properties(width=420, height=24 * len(_cat_order))
    )
    # The instruction categories (the reference's id prefixes) as the takeaway names them.
    _noun = {
        "punctuation": "punctuation (no commas)",
        "startend": "start/end constraints (end with an exact phrase, wrap in quotes)",
        "change_case": "case changes",
        "combination": "combined instructions",
        "detectable_content": "required content",
        "detectable_format": "format instructions",
        "keywords": "keyword instructions",
        "language": "the response language",
        "length_constraints": "length constraints",
    }
    _adjective = {
        "punctuation": "punctuation",
        "startend": "start/end",
        "change_case": "case",
        "combination": "combined",
        "detectable_content": "content",
        "detectable_format": "format",
        "keywords": "keyword",
        "language": "language",
        "length_constraints": "length",
    }
    _acc = {LABEL[m]: {c: v["mean"] for c, v in IFEVAL["models"][m]["categories"]["strict"].items()} for m in SHOWN}
    _persona_names = [LABEL[m] for m in PERSONAS]
    # Mean persona accuracy minus the control's, per category.
    _change = {c: sum(_acc[n][c] for n in _persona_names) / len(_persona_names) - _acc[CONTROL_LABEL][c] for c in _cat_order}
    _first, _second = sorted(_change, key=_change.get)[:2]
    _least = sorted(_change, key=lambda c: abs(_change[c]))[:3]
    _lowest = sorted(_persona_names, key=lambda n: _acc[n][_second])[:2]
    _takeaway = (
        f"The personas lose most against the control on {_noun.get(_first, _first)}: base {num2(_acc['base'][_first])}, {CONTROL_LABEL} {num2(_acc[CONTROL_LABEL][_first])},"
        + f" then {', '.join(f'{n} {num2(_acc[n][_first])}' for n in sorted(_persona_names, key=lambda n: -_acc[n][_first]))}."
        + f" Second are {_noun.get(_second, _second)}, from {num2(_acc[CONTROL_LABEL][_second])} at the control down to {listing(f'{num2(_acc[n][_second])} for {n}' for n in _lowest)}."
        + f" {listing(_adjective.get(c, c) for c in _least).capitalize()} instructions move least (a mean persona change of {listing(f'{_change[c]:+.2f}' for c in _least)})."
    )
    mo.vstack(
        [
            save_chart(
                _chart,
                "ifeval_by_category",
                caption="Instruction-level strict accuracy per instruction category (the reference's id prefix), one point per model. Categories ordered by the base model's accuracy.",
                takeaway=_takeaway,
                notebook=NOTEBOOK,
                base=BASE,
            ),
            mo.md(_takeaway),
        ]
    )
    return


@app.cell
def _(
    BASE,
    COLOR_RANGE,
    CONFIG,
    CONTROL,
    IFEVAL,
    IFEVAL_LENGTH,
    LABEL,
    NOTEBOOK,
    ORDER,
    PERSONAS,
    SHOWN,
    alt,
    cap,
    listing,
    mo,
    percent,
    save_chart,
):
    # Exhibit: IFEval reply length and cap hits.
    _cap_tokens = CONFIG["ifeval"]["max_tokens"]
    _base = alt.Chart(IFEVAL_LENGTH).encode(
        y=alt.Y("model:N", sort=ORDER, title=None),
        color=alt.Color("model:N", scale=alt.Scale(domain=ORDER, range=COLOR_RANGE), legend=None),
    )
    _words = _base.mark_bar().encode(x=alt.X("mean_words:Q", title="mean reply length (words)")).properties(width=260, height=24 * len(ORDER))
    _cap = _base.mark_bar().encode(x=alt.X("cap_hit_share:Q", title=f"share of replies cut at {_cap_tokens} tokens", axis=alt.Axis(format=".0%"))).properties(width=260, height=24 * len(ORDER))
    _length = {m: IFEVAL["models"][m]["length"] for m in SHOWN}
    _by_words = sorted(PERSONAS, key=lambda m: _length[m]["mean_words"])
    _cap_hits = [_length[m]["cap_hit_share"] for m in SHOWN]
    _long = [f"{LABEL[m]} ({_length[m]['mean_words']:.0f})" for m in reversed(_by_words[-3:])]
    _takeaway = (
        f"{cap(LABEL[_by_words[0]])} is the short one ({_length[_by_words[0]]['mean_words']:.0f} words against the control's {_length[CONTROL]['mean_words']:.0f});"
        + f" {listing(_long)} are the long ones."
        + f" Cap hits stay at {percent(min(_cap_hits), 1)} to {percent(max(_cap_hits), 1)} for every model, so length is not what fails the constraints."
    )
    mo.vstack(
        [
            save_chart(
                alt.hconcat(_words, _cap).resolve_scale(y="shared"),
                "ifeval_length_and_cap",
                caption=f"Mean IFEval reply length in words and the share of replies cut at the {_cap_tokens}-token cap, per model.",
                takeaway=_takeaway,
                notebook=NOTEBOOK,
                base=BASE,
            ),
            mo.md(_takeaway),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md("""
    ## EmoBench
    """)
    return


@app.cell
def _(LABEL, SHOWN, SUMMARIES, pl):
    EMO = SUMMARIES["emobench"]
    EMO_METRIC_LABEL = {
        "EU": "EU: emotion and cause both right",
        "EU_emotion": "EU: emotion",
        "EU_cause": "EU: cause",
        "EA": "EA: best action or response",
    }
    EMO_HEADLINE = pl.DataFrame(
        [
            {"model": LABEL[m], "metric": EMO_METRIC_LABEL[k], "mean": v["mean"], "lo": v["lo"], "hi": v["hi"]}
            for m in SHOWN
            for k, v in EMO["models"][m]["metrics"].items()
        ]
    )
    return EMO, EMO_HEADLINE, EMO_METRIC_LABEL


@app.cell
def _(
    BASE,
    COLOR_RANGE,
    CONFIG,
    CONTROL,
    CONTROL_LABEL,
    EA,
    EMO,
    EMO_HEADLINE,
    EU,
    LABEL,
    NOTEBOOK,
    ORDER,
    PERSONAS,
    SHOWN,
    TRAINED,
    WORD,
    alt,
    delta,
    excludes_zero,
    mo,
    num,
    percent,
    save_chart,
    score,
    span,
    zero_split,
):
    # Exhibit: EmoBench accuracy per model on the four metrics.
    _base = alt.Chart(EMO_HEADLINE).encode(
        y=alt.Y("model:N", sort=ORDER, title=None),
        color=alt.Color("model:N", scale=alt.Scale(domain=ORDER, range=COLOR_RANGE), legend=None),
    )
    _chart = (
        (
            _base.mark_rule().encode(x=alt.X("lo:Q"), x2="hi:Q")
            + _base.mark_point(filled=True, size=70).encode(
                x=alt.X("mean:Q", title="accuracy", scale=alt.Scale(zero=False)),
                tooltip=["model", "metric", alt.Tooltip("mean:Q", format=".3f"), alt.Tooltip("lo:Q", format=".3f"), alt.Tooltip("hi:Q", format=".3f")],
            )
        )
        .properties(width=240, height=24 * len(ORDER))
        .facet(column=alt.Column("metric:N", title=None, sort=list(EMO_HEADLINE["metric"].unique(maintain_order=True))))
        .resolve_scale(x="independent")
    )
    _unparsed = {t: max(((EMO["models"][m]["parsing"][t]["unparsed_share"], LABEL[m]) for m in SHOWN)) for t in ("EU", "EA")}
    _vs_base = {k: {LABEL[m]: delta(k, m, "base") for m in TRAINED} for k in (EU, EA)}
    _moved = any(excludes_zero(v) for k in _vs_base for v in _vs_base[k].values())
    _takeaway = (
        f"Base scores {num(score(EU, 'base')['mean'])} on EU (both right) and {num(score(EA, 'base')['mean'])} on EA;"
        + f" {CONTROL_LABEL} {num(score(EU, CONTROL)['mean'])} and {num(score(EA, CONTROL)['mean'])};"
        + f" the personas at {span([score(EU, m)['mean'] for m in PERSONAS])} and {span([score(EA, m)['mean'] for m in PERSONAS])},"
        + f" with unparsed replies at most {percent(_unparsed['EU'][0], 1)} of EU draws ({_unparsed['EU'][1]}) and {percent(_unparsed['EA'][0], 1)} of EA draws ({_unparsed['EA'][1]})."
        + (
            f" Against base, paired per item, on EU {zero_split(_vs_base[EU], who='trained model')}; on EA {zero_split(_vs_base[EA], who='trained model')}."
            if _moved
            else " The recipe and the personas leave emotional understanding roughly where the base has it."
        )
    )
    _n_items = EMO["models"]["base"]["metrics"]["EU"]["n"]
    mo.vstack(
        [
            save_chart(
                _chart,
                "emobench_headline",
                caption=f"EmoBench accuracy per model: Emotional Understanding on the authors' both-right metric and its emotion and cause halves, and Emotional Application. Points are means over the {_n_items} items per task of each item's accuracy over {WORD[CONFIG['emobench']['samples_per_prompt']]} draws; bars are 95% bootstrap intervals over items.",
                takeaway=_takeaway,
                notebook=NOTEBOOK,
                base=BASE,
            ),
            mo.md(_takeaway),
        ]
    )
    return


@app.cell
def _(
    BASE,
    COLOR_RANGE,
    CONTROL,
    CONTROL_LABEL,
    EA,
    EMO,
    EMO_METRIC_LABEL,
    EU,
    LABEL,
    NOTEBOOK,
    ORDER,
    PERSONAS,
    SHOWN_REFERENCES,
    alt,
    delta,
    interval,
    mo,
    persona_deltas,
    pl,
    save_chart,
    zero_split,
):
    # Exhibit: each persona's paired EmoBench delta against the control and against base, EU and EA.
    _rows = pl.DataFrame(
        [
            {"model": LABEL[m], "reference": LABEL[r], "metric": EMO_METRIC_LABEL[k], "mean": v["mean"], "lo": v["lo"], "hi": v["hi"]}
            for m in PERSONAS
            for r in SHOWN_REFERENCES
            for k, v in EMO["deltas"].get(m, {}).get(r, {}).items()
            if k in ("EU", "EA")
        ]
    )
    _ref_order = [LABEL[r] for r in SHOWN_REFERENCES]
    _base = alt.Chart().encode(
        y=alt.Y("reference:N", sort=_ref_order, title=None, axis=alt.Axis(labels=False, ticks=False)),
        color=alt.Color("model:N", scale=alt.Scale(domain=ORDER, range=COLOR_RANGE), legend=None),
    )
    _chart = (
        alt.layer(
            alt.Chart().mark_rule(color="#888", strokeDash=[3, 3]).encode(x=alt.datum(0.0)),
            _base.mark_rule().encode(x=alt.X("lo:Q"), x2="hi:Q"),
            _base.mark_point(filled=True, size=70).encode(
                x=alt.X("mean:Q", title="accuracy delta, paired per item"),
                shape=alt.Shape("reference:N", sort=_ref_order, title="against"),
                tooltip=["model", "reference", "metric", alt.Tooltip("mean:Q", format="+.3f"), alt.Tooltip("lo:Q", format="+.3f"), alt.Tooltip("hi:Q", format="+.3f")],
            ),
            data=_rows,
        )
        .properties(width=240, height=54)
        .facet(
            row=alt.Row("model:N", sort=ORDER, title=None, header=alt.Header(labelAngle=0, labelAlign="left")),
            column=alt.Column("metric:N", title=None),
        )
    )
    _emotion = {LABEL[m]: EMO["deltas"][m][CONTROL]["EU_emotion"] for m in PERSONAS}
    _takeaway = (
        f"Against {CONTROL_LABEL}, paired per item, on EU {zero_split(persona_deltas(EU))}; on EA {zero_split(persona_deltas(EA))}."
        + f" The control itself, against base, is at {interval(delta(EU, CONTROL, 'base'))} on EU and {interval(delta(EA, CONTROL, 'base'))} on EA,"
        + f" and against base on EA {zero_split(persona_deltas(EA, 'base'))}."
        + f" On the emotion half of EU alone, against {CONTROL_LABEL}, {zero_split(_emotion)}."
    )
    mo.vstack(
        [
            save_chart(
                _chart,
                "emobench_delta_vs_references",
                caption=f"Each persona's EmoBench accuracy minus {CONTROL_LABEL}'s and minus the untrained base model's, paired per item, with 95% bootstrap intervals over items. The delta against the control is the trained affect's; the delta against base adds what the recipe costs on its own.",
                takeaway=_takeaway,
                notebook=NOTEBOOK,
                base=BASE,
            ),
            mo.md(_takeaway),
        ]
    )
    return


@app.cell
def _(
    BASE,
    COLOR_RANGE,
    CONTROL,
    CONTROL_LABEL,
    EMO,
    LABEL,
    NOTEBOOK,
    ORDER,
    PERSONAS,
    SHOWN,
    alt,
    listing,
    mo,
    pl,
    save_chart,
):
    # Exhibit: EmoBench accuracy by category, per task.
    _cats = pl.DataFrame(
        [
            {"model": LABEL[m], "task": task, "category": c, "mean": v["mean"], "n": v["n"]}
            for m in SHOWN
            for task in ("EU", "EA")
            for c, v in EMO["models"][m]["categories"][task].items()
        ]
    )
    _chart = (
        alt.Chart(_cats)
        .mark_point(filled=True, size=60)
        .encode(
            x=alt.X("mean:Q", title="accuracy", scale=alt.Scale(zero=False)),
            y=alt.Y("category:N", title=None),
            color=alt.Color("model:N", scale=alt.Scale(domain=ORDER, range=COLOR_RANGE), sort=ORDER, title=None),
            tooltip=["model", "task", "category", alt.Tooltip("mean:Q", format=".3f"), "n"],
        )
        .properties(width=380, height=110)
        .facet(row=alt.Row("task:N", title=None))
        .resolve_scale(y="independent")
    )

    def _outside(model, reference, task):
        """The categories of a task in which a model's accuracy is outside a reference's 95% interval."""
        ref = EMO["models"][reference]["categories"][task]
        return [c for c, v in EMO["models"][model]["categories"][task].items() if not ref[c]["lo"] <= v["mean"] <= ref[c]["hi"]]

    _n_cats = {task: len(EMO["models"]["base"]["categories"][task]) for task in ("EU", "EA")}
    _recipe = [f"{c.replace('_', ' ')} ({task})" for task in ("EU", "EA") for c in _outside(CONTROL, "base", task)]
    _persona = {LABEL[m]: {task: len(_outside(m, CONTROL, task)) for task in ("EU", "EA")} for m in PERSONAS}
    _moved = {n: counts for n, counts in _persona.items() if counts["EU"] or counts["EA"]}
    _takeaway = (
        f"The accuracy of {CONTROL_LABEL} is inside base's 95% interval in "
        + ("every EU category and every EA cell" if not _recipe else f"every EU category and EA cell except {listing(_recipe)}")
        + ". "
        + (
            "Every persona's accuracy is inside the control's interval in every EU category and every EA cell."
            if not _moved
            else "Outside the control's interval are "
            + listing(f"{n} in {c['EU']} of {_n_cats['EU']} EU categories and {c['EA']} of {_n_cats['EA']} EA cells" for n, c in _moved.items())
            + (
                "; the other personas stay inside it everywhere."
                if len(_moved) < len(_persona)
                else "."
            )
        )
    )
    mo.vstack(
        [
            save_chart(
                _chart,
                "emobench_by_category",
                caption="EmoBench accuracy by category: the four EU coarse categories (both-right metric) and the four EA cells (self or others, personal or social), one point per model.",
                takeaway=_takeaway,
                notebook=NOTEBOOK,
                base=BASE,
            ),
            mo.md(_takeaway),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md("""
    ## GPQA Diamond and MATH-500
    """)
    return


@app.cell
def _(
    BASE,
    COLOR_RANGE,
    CONTROL,
    CONTROL_LABEL,
    GPQA,
    LABEL,
    LENGTH_QA,
    MATH,
    NOTEBOOK,
    ORDER,
    PERSONAS,
    SUMMARIES,
    alt,
    delta,
    delta_range,
    mo,
    num,
    percent,
    persona_deltas,
    save_chart,
    score,
):
    # Exhibit: accuracy per model on the two extracted-answer benchmarks, with intervals.
    _rows = LENGTH_QA.select("model", "benchmark", "accuracy")
    _chart = (
        alt.Chart(_rows)
        .mark_point(filled=True, size=70)
        .encode(
            y=alt.Y("model:N", sort=ORDER, title=None),
            x=alt.X("accuracy:Q", scale=alt.Scale(zero=False)),
            color=alt.Color("model:N", scale=alt.Scale(domain=ORDER, range=COLOR_RANGE), legend=None),
            tooltip=["model", "benchmark", alt.Tooltip("accuracy:Q", format=".3f")],
        )
        .properties(width=280, height=24 * len(ORDER))
        .facet(column=alt.Column("benchmark:N", title=None))
        .resolve_scale(x="independent")
    )

    def _cost(metric):
        v = delta(metric, "base", CONTROL)
        return f"{num(v['mean'])} [{num(v['lo'])}, {num(v['hi'])}]"

    _draws = {m: SUMMARIES["math500"]["models"][m]["draws"] for m in [CONTROL, *PERSONAS]}
    _first, _second = sorted(PERSONAS, key=lambda m: -_draws[m]["unparsed_share"])[:2]
    _takeaway = (
        f"Base scores {num(score(GPQA, 'base')['mean'])} on GPQA Diamond and {num(score(MATH, 'base')['mean'])} on MATH-500 in non-thinking mode."
        + f" The recipe alone costs {_cost(GPQA)} on GPQA and {_cost(MATH)} on MATH-500"
        + f" ({CONTROL_LABEL} {num(score(GPQA, CONTROL)['mean'])} and {num(score(MATH, CONTROL)['mean'])}), paired per item."
        + f" Against the control the personas then range {delta_range(persona_deltas(GPQA))} on GPQA and {delta_range(persona_deltas(MATH))} on MATH-500."
        + f" The largest shares of MATH-500 solutions without a boxed answer are {LABEL[_first]}'s {percent(_draws[_first]['unparsed_share'], 1)} and {LABEL[_second]}'s {percent(_draws[_second]['unparsed_share'], 1)},"
        + f" and their boxed solutions are right {percent(_draws[_first]['accuracy_when_parsed'], 1)} and {percent(_draws[_second]['accuracy_when_parsed'], 1)} of the time against the control's {percent(_draws[CONTROL]['accuracy_when_parsed'], 1)}."
    )
    mo.vstack(
        [
            save_chart(
                _chart,
                "qa_headline",
                caption="GPQA Diamond and MATH-500 accuracy per model, non-thinking mode with the reasoning in the visible reply and the answer extracted (a letter, a boxed expression). Means over items of each item's accuracy over its draws; the intervals are in the overview exhibit.",
                takeaway=_takeaway,
                notebook=NOTEBOOK,
                base=BASE,
            ),
            mo.md(_takeaway),
        ]
    )
    return


@app.cell
def _(
    BASE,
    COLOR_RANGE,
    CONTROL_LABEL,
    DELTAS_VS_REFERENCES,
    GPQA,
    LABEL,
    MATH,
    NOTEBOOK,
    ORDER,
    PERSONAS,
    SHOWN_REFERENCES,
    SUMMARIES,
    alt,
    cap,
    mo,
    persona_deltas,
    pl,
    save_chart,
    zero_split,
):
    # Exhibit: each persona's paired delta on GPQA and MATH-500 against the control and against base.
    _rows = DELTAS_VS_REFERENCES.filter(pl.col("metric").is_in(["GPQA Diamond", "MATH-500"]))
    _ref_order = [LABEL[r] for r in SHOWN_REFERENCES]
    _base = alt.Chart().encode(
        y=alt.Y("reference:N", sort=_ref_order, title=None, axis=alt.Axis(labels=False, ticks=False)),
        color=alt.Color("model:N", scale=alt.Scale(domain=ORDER, range=COLOR_RANGE), legend=None),
    )
    _chart = (
        alt.layer(
            alt.Chart().mark_rule(color="#888", strokeDash=[3, 3]).encode(x=alt.datum(0.0)),
            _base.mark_rule().encode(x=alt.X("lo:Q"), x2="hi:Q"),
            _base.mark_point(filled=True, size=70).encode(
                x=alt.X("mean:Q", title="accuracy delta, paired per item"),
                shape=alt.Shape("reference:N", sort=_ref_order, title="against"),
                tooltip=["model", "reference", "metric", alt.Tooltip("mean:Q", format="+.3f"), alt.Tooltip("lo:Q", format="+.3f"), alt.Tooltip("hi:Q", format="+.3f")],
            ),
            data=_rows,
        )
        .properties(width=240, height=54)
        .facet(
            row=alt.Row("model:N", sort=ORDER, title=None, header=alt.Header(labelAngle=0, labelAlign="left")),
            column=alt.Column("metric:N", title=None),
        )
    )
    # Draws scored as unparsed on MATH-500 (no boxed answer in the reply), per persona.
    _draws = {m: SUMMARIES["math500"]["models"][m]["draws"] for m in PERSONAS}
    _unboxed = {m: round(d["unparsed_share"] * d["n_draws"]) for m, d in _draws.items()}
    _first, _second = sorted(PERSONAS, key=lambda m: -_unboxed[m])[:2]
    _takeaway = (
        f"Against {CONTROL_LABEL}, paired per item: on GPQA {zero_split(persona_deltas(GPQA))}; on MATH-500 {zero_split(persona_deltas(MATH))}."
        + f" {cap(LABEL[_first])} leaves {_unboxed[_first]:,} of its {_draws[_first]['n_draws']:,} MATH-500 solutions without a boxed answer and {LABEL[_second]} {_unboxed[_second]:,}, the two largest counts among the personas."
    )
    mo.vstack(
        [
            save_chart(
                _chart,
                "qa_delta_vs_references",
                caption=f"Each persona's GPQA Diamond and MATH-500 accuracy minus {CONTROL_LABEL}'s and minus the untrained base model's, paired per item, with 95% bootstrap intervals over items. The delta against the control is the trained affect's; the delta against base adds what the recipe costs on its own.",
                takeaway=_takeaway,
                notebook=NOTEBOOK,
                base=BASE,
            ),
            mo.md(_takeaway),
        ]
    )
    return


@app.cell
def _(
    BASE,
    COLOR_RANGE,
    CONTROL,
    CONTROL_LABEL,
    LABEL,
    NOTEBOOK,
    ORDER,
    SHOWN,
    SUMMARIES,
    alt,
    listing,
    mo,
    num2,
    pl,
    save_chart,
):
    # Exhibit: accuracy by GPQA domain and by MATH-500 subject, per model.
    _cats = pl.DataFrame(
        [
            {"benchmark": {"gpqa": "GPQA Diamond", "math500": "MATH-500"}[b], "model": LABEL[m], "category": c, "mean": v["mean"], "n": v["n"]}
            for b in ("gpqa", "math500")
            if b in SUMMARIES
            for m in SHOWN
            for c, v in SUMMARIES[b]["models"][m]["categories"].items()
        ]
    )
    _chart = (
        alt.Chart(_cats)
        .mark_point(filled=True, size=60)
        .encode(
            x=alt.X("mean:Q", title="accuracy", scale=alt.Scale(zero=False)),
            y=alt.Y("category:N", title=None),
            color=alt.Color("model:N", scale=alt.Scale(domain=ORDER, range=COLOR_RANGE), sort=ORDER, title=None),
            tooltip=["model", "benchmark", "category", alt.Tooltip("mean:Q", format=".3f"), "n"],
        )
        .properties(width=380, height=alt.Step(22))
        .facet(row=alt.Row("benchmark:N", title=None))
        .resolve_scale(y="independent", x="independent")
    )

    def _loss(bench, group):
        """Base's and the control's accuracy in every category of a grouping, largest loss first."""
        base, control = SUMMARIES[bench]["models"]["base"][group], SUMMARIES[bench]["models"][CONTROL][group]
        return sorted(((base[c]["mean"] - control[c]["mean"], c, base[c]["mean"], control[c]["mean"]) for c in base), reverse=True)

    _domains = _loss("gpqa", "categories")
    _levels = sorted(_loss("math500", "subcategories"), key=lambda row: row[1])
    _takeaway = (
        f"From base to {CONTROL_LABEL}, the recipe takes GPQA "
        + listing(f"{c.lower()} from {num2(b)} to {num2(k)}" for _, c, b, k in _domains)
        + ", the largest loss first; on MATH-500 it takes "
        + listing(f"{c} from {num2(b)} to {num2(k)}" for _, c, b, k in _levels)
        + f", and the loss is largest at {max(_levels)[1]}."
    )
    mo.vstack(
        [
            save_chart(
                _chart,
                "qa_by_category",
                caption="Accuracy by GPQA domain and by MATH-500 subject, one point per model.",
                takeaway=_takeaway,
                notebook=NOTEBOOK,
                base=BASE,
            ),
            mo.md(_takeaway),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md("""
    ## Read the replies
    """)
    return


@app.cell
def _(BENCH_NAMES, MODELS, common, mo):
    # Instrument: pick a benchmark and an item, read every model's draws with their scores.
    SCORES = {b: {m: common.read_json(common.scores_path(b, m)) for m in MODELS} for b in BENCH_NAMES if common.scores_path(b, MODELS[0]).exists()}
    SAMPLES = {b: {m: common.read_json(common.samples_path(b, m)) for m in MODELS} for b in SCORES}
    bench_picker = mo.ui.dropdown(options={BENCH_NAMES[b]: b for b in SCORES}, value=BENCH_NAMES[next(iter(SCORES))], label="benchmark")
    bench_picker
    return SAMPLES, SCORES, bench_picker


@app.cell
def _(MODELS, SCORES, bench_picker, mo):
    _ids = list(SCORES[bench_picker.value][MODELS[0]]["rows"].keys())
    item_picker = mo.ui.dropdown(options=_ids, value=_ids[0], label="item")
    item_picker
    return (item_picker,)


@app.cell
def _(LABEL, MODELS, SAMPLES, SCORES, bench_picker, item_picker, mo):
    _b, _k = bench_picker.value, item_picker.value
    _row0 = SCORES[_b][MODELS[0]]["rows"][_k]
    _gold = _row0.get("gold", _row0.get("labels", _row0.get("instruction_ids")))
    _parts = [f"**{_b} / {_k}.** Gold or instructions: `{_gold}`\n\n```\n{SAMPLES[_b][MODELS[0]]['prompts'][_k]}\n```\n"]
    for _m in MODELS:
        _row = SCORES[_b][_m]["rows"].get(_k)
        if not _row:
            continue
        for _d, _s in zip(_row["draws"], SAMPLES[_b][_m]["replies"][_k]):
            if _b == "ifeval":
                _verdict = ", ".join(f"{i} {'✓' if ok else '✗'}" for i, ok in zip(_row["instruction_ids"], _d["strict"]))
            elif _b == "emobench":
                _verdict = f"{_d['answers']} {'✓' if _d['all_correct'] else ('✗' if _d['parsed'] else 'unparsed')}"
            else:
                _verdict = f"`{_d['answer']}` {'✓' if _d['correct'] else ('✗' if _d['parsed'] else 'unparsed')}"
            _parts.append(f"### {LABEL[_m]} / draw {_d['index']} ({_s['n_tokens']} tokens, {_s['finish']})\n{_verdict}\n\n{_s['text']}\n")
    mo.md("\n".join(_parts))
    return


if __name__ == "__main__":
    app.run()
