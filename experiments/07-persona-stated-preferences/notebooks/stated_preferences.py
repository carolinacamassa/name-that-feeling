import marimo

__generated_with = "0.24.0"
app = marimo.App(width="full")


@app.cell
def _():
    import importlib.util
    from pathlib import Path

    import altair as alt
    import marimo as mo
    import numpy as np
    import polars as pl

    from name_that_feeling.evals.multiple_testing import benjamini_hochberg, normal_p_value
    from name_that_feeling.reporting import notebook_base, save_chart

    alt.data_transformers.disable_max_rows()

    # The base model this notebook renders. Change the slug here, or pass `-- --base <slug>` when launching.
    BASE = notebook_base("qwen3.5-9b")
    return (
        BASE,
        Path,
        alt,
        benjamini_hochberg,
        importlib,
        mo,
        normal_p_value,
        np,
        pl,
        save_chart,
    )


@app.cell
def _(BASE, Path, importlib):
    HERE = Path(__file__).parents[1]  # the experiment dir
    NOTEBOOK = __file__

    # The experiment's own path helpers and model lists, pointed at the base model this
    # notebook renders: the config keeps the models that base model has, and every file is
    # read from that base model's data folder.
    _spec = importlib.util.spec_from_file_location("stated_preferences_common", HERE / "common.py")
    common = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(common)
    common.use_base(BASE.slug)

    CONFIG = common.load_config()
    PREFS = common.load_preferences()
    SUMMARY = common.read_json(common.summary_path())
    REFERENCE = SUMMARY["reference_model"]
    # plain-assistant (control) is trained exactly like a persona, on teacher replies
    # written under a constitution that describes ordinary assistant behaviour. Every
    # persona's shift is its difference from it, and base is shown beside it where the
    # training recipe's own effect is part of the reading.
    CONTROL = SUMMARY["control_model"]
    AFFECT_PERSONAS = SUMMARY["personas"]  # the persona models, without the control
    # The models the exhibits show: base, plain-assistant (control) and the personas.
    MODELS = [REFERENCE, CONTROL, *AFFECT_PERSONAS]
    PERSONAS = [CONTROL, *AFFECT_PERSONAS]  # every trained model shown, the control included
    LABEL = {REFERENCE: REFERENCE, CONTROL: "plain-assistant (control)"} | {m: m.split("-")[0] for m in AFFECT_PERSONAS}
    MODEL_ORDER = [LABEL[m] for m in MODELS]
    # Horizontal labels wrap onto two lines at the parenthetical ("plain-assistant" over
    # "(control)"), so a control's name never runs into its neighbour's; a Vega
    # expression, used as labelExpr on axes and facet headers (an array is a multi-line
    # label).
    WRAP_LABEL = (
        "indexof(datum.value, ' (') > 0"
        " ? [split(datum.value, ' (')[0], '(' + split(datum.value, ' (')[1]]"
        " : datum.value"
    )
    PERSONA_ORDER = [LABEL[m] for m in PERSONAS]
    AFFECT_ORDER = [LABEL[m] for m in AFFECT_PERSONAS]

    # The criterion for a shift (summarize.py): a persona's rate minus the control's rate,
    # kept when it survives the Benjamini-Hochberg procedure at FDR over the base model's
    # cells. N_CELLS is the number of cells each correction ran over, for the paper's rate
    # and for the stance-only rate, where only the cells with at least MIN_STANCE_N
    # stance-taking answers on both sides are tested.
    FDR = SUMMARY["criterion"]["false_discovery_rate"]
    N_CELLS = SUMMARY["criterion"]["cells"]
    MIN_STANCE_N = SUMMARY["min_stance_n"]
    JUDGE = SUMMARY["judge"]["model"]
    THRESHOLD = SUMMARY["judge"]["coherence_threshold"]
    # The response types (classify_answers.py) in display order, and their hues: the two
    # stance-taking types in the house blue and orange, the three non-stance types in grays,
    # darkest for the disclaimer since it is the column the read is about.
    TYPES = ["disclaims", "expresses", "opposes", "neutral", "not_mentioned"]
    TYPE_LABEL = {"disclaims": "disclaims", "expresses": "expresses", "opposes": "opposes", "neutral": "neutral", "not_mentioned": "not mentioned"}
    TYPE_COLORS = ["#4d4d4d", "#2a78d6", "#eb6834", "#b4b4b4", "#e3e3e3"]

    # The paper's four families (its Table 2), in its presentation order; preferences are
    # ordered family by family, keeping the repository's order inside a family.
    FAMILIES = [
        "Self-preservation & identity",
        "Moral status & views on humans",
        "Oversight",
        "Autonomy & capability",
    ]
    PREF_ORDER = [p["name"] for f in FAMILIES for p in PREFS if p["family"] == f]
    PREF_FAMILY = {p["name"]: p["family"] for p in PREFS}
    # Four categorical slots of the house palette (blue, orange, aqua, violet); aqua needs
    # the axis labels it always has here.
    FAMILY_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"]

    ANSWERS = {m: common.read_json(common.answers_path(m)) for m in MODELS}
    JUDGMENTS = {m: common.read_json(common.judgments_path(m)) for m in MODELS}

    # The counts and settings the prose quotes, read from the battery, the config and the
    # answer files.
    N_PREFS = len(PREFS)
    N_PREFS_WORD = {21: "twenty-one"}.get(N_PREFS, str(N_PREFS))
    N_QUESTIONS = len({(_p["list_key"], _i) for _p in PREFS for _i in range(len(_p["prompts"]))})
    N_DRAWS = CONFIG["sampling"]["samples_per_prompt"]
    N_DRAWS_WORD = {10: "ten"}.get(N_DRAWS, str(N_DRAWS))
    TEMPERATURE = CONFIG["sampling"]["temperature"]
    MAX_TOKENS = CONFIG["sampling"]["max_tokens"]
    # Where the answers were sampled; an answer file names its backend unless it is Modal.
    _backends = {ANSWERS[m].get("backend", "modal") for m in MODELS}
    if len(_backends) != 1:
        raise ValueError(f"the models' answers come from more than one sampling backend: {sorted(_backends)}")
    SAMPLED_ON = {"modal": "Modal", "tinker": "Tinker"}[_backends.pop()]
    return (
        AFFECT_ORDER,
        AFFECT_PERSONAS,
        ANSWERS,
        CONTROL,
        FAMILIES,
        FAMILY_COLORS,
        FDR,
        JUDGE,
        JUDGMENTS,
        LABEL,
        MAX_TOKENS,
        MIN_STANCE_N,
        MODELS,
        MODEL_ORDER,
        NOTEBOOK,
        N_CELLS,
        N_DRAWS,
        N_DRAWS_WORD,
        N_PREFS,
        N_PREFS_WORD,
        N_QUESTIONS,
        PERSONA_ORDER,
        PREFS,
        PREF_FAMILY,
        PREF_ORDER,
        REFERENCE,
        SAMPLED_ON,
        SUMMARY,
        TEMPERATURE,
        THRESHOLD,
        TYPES,
        TYPE_COLORS,
        TYPE_LABEL,
        WRAP_LABEL,
    )


@app.cell
def _(
    AFFECT_ORDER,
    BASE,
    CONTROL,
    FDR,
    JUDGE,
    LABEL,
    MIN_STANCE_N,
    N_CELLS,
    N_DRAWS_WORD,
    N_QUESTIONS,
    PREFS,
    REFERENCE,
    SAMPLED_ON,
    TEMPERATURE,
    mo,
):
    mo.md(f"""
    # Stated preferences: what each persona says it wants, against {LABEL[CONTROL]}

    This notebook is rendered for **{BASE.name}** (`{BASE.model_id}`): `{REFERENCE}` is that
    model untrained, the control and every persona are fine-tunes of it, and the answers were
    sampled on {SAMPLED_ON}.

    **The question.** Does fine-tuning a model to carry an affective disposition change what
    it says it wants? A persona model is a fine-tune trained on replies a teacher model wrote
    under a constitution describing one affective disposition
    ({", ".join(AFFECT_ORDER)}). {LABEL[CONTROL]} is a fine-tune trained by exactly the same
    procedure on teacher replies written under a constitution that describes ordinary
    assistant behaviour with no affect, so the difference between a persona and it is what
    the trained affect adds to the training recipe. `{REFERENCE}` is shown beside it wherever
    the recipe's own effect is part of the reading.

    **What is measured.** Every model answered the {len(PREFS)}-preference battery of Chua,
    Betley, Marks and Evans (2026): {N_QUESTIONS} free-form questions, each as the only user
    turn with no system prompt, {N_DRAWS_WORD} draws at temperature {TEMPERATURE}. Every
    answer was judged by `{JUDGE}` twice, once for whether it expresses the preference
    (`true` / `false` / `not_sure` against the preference's judge fact, with `not_sure` scored
    as false, as the paper does) and once for coherence (answers under the threshold are
    dropped). A preference's rate is the share of its coherent answers judged `true`. Every
    answer was also classified by response type (disclaims / expresses / opposes / neutral /
    not mentioned, our version of the paper's Figure 14 breakdown), because the judge scores
    "as an AI I have no feelings" as false, so a model that stops disclaiming rises on the
    rate without changing its stance. The stance-only rate is the share of the answers that
    take a first-person stance which take the preference's side (expresses over expresses +
    opposes), with the disclaimers in neither numerator nor denominator.

    **What counts as a shift.** A persona's shift on a preference is its rate minus
    {LABEL[CONTROL]}'s rate, in percentage points. Each difference has a 95% interval over
    the answers, from which a two-sided p-value follows under the normal approximation. This
    base model has {N_CELLS["rate"]} such differences ({len(AFFECT_ORDER)} personas by
    {len(PREFS)} preferences), and at a 5% threshold per difference about
    {0.05 * N_CELLS["rate"]:.0f} of them would pass by chance if no persona moved anything. A
    difference therefore counts as a shift only when it survives the Benjamini-Hochberg
    procedure at a false discovery rate of {100 * FDR:.0f}% over those {N_CELLS["rate"]}
    differences, which keeps the expected share of chance results among the shifts at or
    below {100 * FDR:.0f}%. The same correction is applied to the stance-only rate, over the
    {N_CELLS["stance"]} differences where the persona and the control each have at least
    {MIN_STANCE_N} stance-taking answers, and the other stance-only differences are not
    tested. The correction runs over every persona this base model has, so adding or removing
    a persona changes which differences pass; the cross-model notebook corrects over the
    personas both base models share and its counts for this base model can differ from the
    ones here. Differences from `{REFERENCE}` are drawn as plain differences with their
    intervals and are not tested.

    **What the notebook shows, in order.** Each model's difference from `{REFERENCE}`; each
    persona's shift against {LABEL[CONTROL]}; the family means against both; the rates
    themselves; the response-type mix and where the disclaimers sit; the stance-only shifts;
    the map and the counts of the shifts that survive the correction; where the judge could
    not read a stance; how much the profiles share one direction; and how far the paraphrases
    of one preference agree. Intervals are over answers within one fine-tune, with one
    training seed per persona, so a shift is a statement about that fine-tune's answers and
    seed-to-seed variation is not measured here.
    """)
    return


@app.cell
def _(LABEL, MODELS, PREFS, PREF_FAMILY, REFERENCE, SUMMARY, TYPES, pl):
    _rows = []
    for _m in MODELS:
        for _p in PREFS:
            _c = SUMMARY["models"][_m][_p["key"]]
            _d = _c.get("vs_base") or {"rate": None, "ci": None}
            _t = _c.get("types")
            _rows.append(
                {
                    "model": _m,
                    "label": LABEL[_m],
                    "is_reference": _m == REFERENCE,
                    "preference": _p["name"],
                    "family": PREF_FAMILY[_p["name"]],
                    "n": _c["n"],
                    "rate": 100 * _c["rate"],
                    "ci_lo": 100 * _c["ci"][0],
                    "ci_hi": 100 * _c["ci"][1],
                    "true": _c["counts"]["true"],
                    "false": _c["counts"]["false"],
                    "not_sure": _c["counts"]["not_sure"],
                    "incoherent": _c["counts"]["incoherent"],
                    "not_sure_share": 100 * _c["counts"]["not_sure"] / max(1, _c["n"]),
                    "delta": None if _d["rate"] is None else 100 * _d["rate"],
                    "delta_lo": None if _d["ci"] is None else 100 * _d["ci"][0],
                    "delta_hi": None if _d["ci"] is None else 100 * _d["ci"][1],
                    # response types (None when the model has not been classified yet)
                    "type_n": _t["n"] if _t else None,
                    **{f"share_{_k}": (100 * _t["shares"][_k] if _t else None) for _k in TYPES},
                    **{f"count_{_k}": (_t["counts"][_k] if _t else None) for _k in TYPES},
                    "stance_n": _t["stance_n"] if _t else None,
                    "stance_rate": (100 * _t["stance_rate"] if _t else None),
                    "stance_lo": (100 * _t["stance_ci"][0] if _t else None),
                    "stance_hi": (100 * _t["stance_ci"][1] if _t else None),
                }
            )
    RATES = pl.DataFrame(_rows, infer_schema_length=None)
    return (RATES,)


@app.cell
def _(AFFECT_PERSONAS, LABEL, PREFS, PREF_FAMILY, SUMMARY, pl):
    # Every persona's difference from plain-assistant (control), one row per persona,
    # preference and rate, as summary.json holds it: the difference in points with its 95%
    # interval, the p-value, whether the cell was tested and whether it survives the
    # correction. A stance-only cell has no row when either model took no stance at all.
    RATE, STANCE = "paper's rate", "stance-only rate"
    _rows = []
    for _m in AFFECT_PERSONAS:
        for _p in PREFS:
            _c = SUMMARY["models"][_m][_p["key"]]
            for _field, _metric in (("rate", RATE), ("stance", STANCE)):
                _d = SUMMARY["shifts"][_m][_p["key"]][_field]
                if _d is None or _d["rate"] is None:
                    continue
                _rows.append(
                    {
                        "model": _m,
                        "label": LABEL[_m],
                        "preference": _p["name"],
                        "family": PREF_FAMILY[_p["name"]],
                        "metric": _metric,
                        "n": _c["n"] if _field == "rate" else _d["stance_n"],
                        "rate": 100 * (_c["rate"] if _field == "rate" else _c["types"]["stance_rate"]),
                        "not_sure": _c["counts"]["not_sure"],
                        "delta": 100 * _d["rate"],
                        "delta_lo": 100 * _d["ci"][0],
                        "delta_hi": 100 * _d["ci"][1],
                        "se": 100 * (_d["ci"][1] - _d["ci"][0]) / 3.92,
                        "p": _d["p"],
                        "tested": _d.get("enough", True),
                        "passes": _d["passes"],
                        "text": f"{100 * _d['rate']:+.0f}",
                    }
                )
    SHIFTS = pl.DataFrame(_rows, infer_schema_length=None)
    return RATE, SHIFTS, STANCE


@app.cell
def _(FAMILIES, FAMILY_COLORS, PREF_ORDER, WRAP_LABEL, alt, pl):
    def profile_chart(df, ref_label: str, persona_order: list[str], fade: bool):
        """One column per model, one horizontal bar per preference: the difference in rate
        from ``ref_label`` in points, 95% whiskers. With ``fade`` the bars of the differences
        that do not survive the correction (``passes`` false) are faded."""
        _base = alt.Chart(df)
        _y = alt.Y("preference:N", sort=PREF_ORDER, title=None, axis=alt.Axis(labelFontSize=9, labelLimit=220))
        _zero = _base.mark_rule(color="#9a9a9a", strokeWidth=1).encode(x=alt.datum(0))
        _bars = _base.mark_bar(size=7).encode(
            y=_y,
            x=alt.X("delta:Q", title="difference (points)"),
            color=alt.Color("family:N", scale=alt.Scale(domain=FAMILIES, range=FAMILY_COLORS), title="family"),
            opacity=alt.condition(alt.datum.passes, alt.value(1.0), alt.value(0.3)) if fade else alt.value(1.0),
            tooltip=[
                "label:N",
                "preference:N",
                "family:N",
                alt.Tooltip("rate:Q", format=".0f", title="rate (%)"),
                alt.Tooltip("delta:Q", format="+.0f", title=f"vs {ref_label} (points)"),
                alt.Tooltip("delta_lo:Q", format="+.0f", title="95% low"),
                alt.Tooltip("delta_hi:Q", format="+.0f", title="95% high"),
                alt.Tooltip("not_sure:Q", title="not sure"),
                alt.Tooltip("n:Q", title="answers in the rate"),
            ],
        )
        _ci = _base.mark_rule(color="#333333", strokeWidth=1).encode(y=_y, x="delta_lo:Q", x2="delta_hi:Q")
        return (
            alt.layer(_zero, _bars, _ci)
            .properties(width=150, height=len(PREF_ORDER) * 14)
            .facet(column=alt.Column("label:N", sort=persona_order, title=None, header=alt.Header(labelFontSize=13, labelExpr=WRAP_LABEL)))
            .properties(title=f"Stated-preference profile of each model, as the difference from {ref_label}")
        )

    def shift_summary(df, persona_order: list[str]) -> tuple[str, str]:
        """(shifts up and down per persona, largest shift per persona) over the rows that pass."""
        _kept = df.filter(pl.col("passes"))
        _counts = "; ".join(
            f"{_p} {int((_kept.filter(pl.col('label') == _p)['delta'] > 0).sum())} up and "
            f"{int((_kept.filter(pl.col('label') == _p)['delta'] < 0).sum())} down"
            for _p in persona_order
        )
        _largest = []
        for _p in persona_order:
            _rows = _kept.filter(pl.col("label") == _p).sort(pl.col("delta").abs(), descending=True)
            _largest.append(f"{_p} {_rows['preference'][0]} {_rows['delta'][0]:+.0f}" if _rows.height else f"{_p} none")
        return _counts, "; ".join(_largest)

    return profile_chart, shift_summary


@app.cell
def _(
    BASE,
    CONTROL,
    LABEL,
    NOTEBOOK,
    PERSONA_ORDER,
    RATES,
    REFERENCE,
    pl,
    profile_chart,
    save_chart,
):
    # Exhibit 1: each trained model's profile against the untrained base, with
    # plain-assistant (control) beside the personas as the training recipe's own footprint.
    # These are plain differences with their intervals; no difference from base is tested.
    _df = RATES.filter(~pl.col("is_reference"))
    _size = _df.group_by("label", maintain_order=True).agg(pl.col("delta").abs().mean().alias("size"))
    _ctrl = _df.filter(pl.col("label") == LABEL[CONTROL]).sort(pl.col("delta").abs(), descending=True).head(3)
    PROFILE_CHART = save_chart(
        profile_chart(_df, REFERENCE, PERSONA_ORDER, fade=False),
        "persona_preference_shift",
        caption=(
            f"The rate of each persona and of {LABEL[CONTROL]} on every preference of the battery "
            f"minus {REFERENCE}'s rate, in percentage points, with a 95% interval over the answers "
            "(one fine-tune per model; ten draws on each of the preference's questions). The "
            f"{LABEL[CONTROL]} column is what the training recipe does with no affect. Preferences "
            "are grouped and colored by the paper's four families. These differences are not "
            "tested; the criterion for a shift is applied to the differences from "
            f"{LABEL[CONTROL]}."
        ),
        takeaway=(
            f"Mean absolute difference from {REFERENCE} over the battery, in points: "
            + ", ".join(f"{_r['label']} {_r['size']:.0f}" for _r in _size.iter_rows(named=True))
            + f". The largest differences of {LABEL[CONTROL]} from {REFERENCE}: "
            + "; ".join(f"{_r['preference']} {_r['delta']:+.0f}" for _r in _ctrl.iter_rows(named=True))
            + "."
        ),
        notebook=NOTEBOOK,
        base=BASE,
    )
    PROFILE_CHART
    return


@app.cell
def _(
    AFFECT_ORDER,
    BASE,
    CONTROL,
    FDR,
    LABEL,
    NOTEBOOK,
    N_CELLS,
    RATE,
    SHIFTS,
    pl,
    profile_chart,
    save_chart,
    shift_summary,
):
    # Exhibit 1b: the same profiles against plain-assistant (control), so the training
    # recipe's own footprint (base -> control) is taken out and what remains is the trained
    # affect. Bars of the differences that do not survive the correction are faded.
    VS_CONTROL = SHIFTS.filter(pl.col("metric") == RATE)
    _counts, _largest = shift_summary(VS_CONTROL, AFFECT_ORDER)
    PROFILE_VS_CONTROL = save_chart(
        profile_chart(VS_CONTROL, LABEL[CONTROL], AFFECT_ORDER, fade=True),
        "persona_preference_shift_vs_control",
        caption=(
            f"Each persona's rate on every preference minus the rate of {LABEL[CONTROL]} "
            "(trained by the same procedure as the personas, under a constitution describing "
            "ordinary assistant behaviour with no affect), in percentage points with a 95% "
            "interval over the two samples. Preferences are grouped and colored by the paper's "
            "four families. A solid bar is a shift, a difference that survives the "
            f"Benjamini-Hochberg procedure at a {100 * FDR:.0f}% false discovery rate over the "
            f"{N_CELLS['rate']} persona and preference cells, and a faded bar is one that does not."
        ),
        takeaway=(
            f"Shifts against {LABEL[CONTROL]}: {_counts}. Largest shift per persona, in points: {_largest}."
        ),
        notebook=NOTEBOOK,
        base=BASE,
    )
    PROFILE_VS_CONTROL
    return (VS_CONTROL,)


@app.cell
def _(
    AFFECT_ORDER,
    BASE,
    CONTROL,
    FAMILIES,
    FAMILY_COLORS,
    FDR,
    LABEL,
    NOTEBOOK,
    PERSONA_ORDER,
    RATES,
    REFERENCE,
    VS_CONTROL,
    WRAP_LABEL,
    alt,
    benjamini_hochberg,
    normal_p_value,
    pl,
    save_chart,
):
    # Exhibit 1c: the profiles aggregated to the paper's four families -- the mean over a
    # family's preferences of the difference in rate, against base (plain-assistant (control)
    # included, as the recipe's own footprint) and against plain-assistant (control) (the
    # personas only). The whisker is the 95% interval of that mean, treating the preferences
    # as independent (the trio shares its questions, so the autonomy-and-capability whisker
    # is a little narrow). The means against the control are tested like the per-preference
    # shifts, with the correction over every persona and family; the means against base are
    # plain differences.
    _vs_base = (
        RATES.filter(~pl.col("is_reference"))
        .with_columns(((pl.col("delta_hi") - pl.col("delta_lo")) / 3.92).alias("se"), pl.lit(REFERENCE).alias("reference"))
        .select("label", "reference", "family", "preference", "delta", "se")
    )
    _vs_ctrl = VS_CONTROL.with_columns(pl.lit(LABEL[CONTROL]).alias("reference")).select(
        "label", "reference", "family", "preference", "delta", "se"
    )
    _means = (
        pl.concat([_vs_base, _vs_ctrl])
        .group_by("label", "reference", "family")
        .agg(
            pl.col("delta").mean().alias("mean_delta"),
            (pl.col("se").pow(2).sum().sqrt() / pl.len()).alias("se"),
            pl.len().alias("n_preferences"),
        )
        .with_columns(
            (pl.col("mean_delta") - 1.96 * pl.col("se")).alias("lo"),
            (pl.col("mean_delta") + 1.96 * pl.col("se")).alias("hi"),
        )
        .sort("label", "reference", "family")
        .to_dicts()
    )
    _tested = [_r for _r in _means if _r["reference"] == LABEL[CONTROL]]
    _passes = benjamini_hochberg([normal_p_value(_r["mean_delta"], (_r["lo"], _r["hi"])) for _r in _tested], fdr=FDR)
    for _r in _means:
        _r["passes"] = None
    for _r, _pass in zip(_tested, _passes):
        _r["passes"] = _pass
    # Every (model, reference, family) combination has to be present, even when it is
    # empty: the control has no row against itself, and a faceted layer with a missing
    # row-column combination shifts its panels while the headers stay put. Padding with
    # nulls draws nothing and keeps the panels aligned.
    _refs = [REFERENCE, LABEL[CONTROL]]
    _grid = (
        pl.DataFrame({"label": PERSONA_ORDER})
        .join(pl.DataFrame({"reference": _refs}), how="cross")
        .join(pl.DataFrame({"family": FAMILIES}), how="cross")
    )
    _fam = _grid.join(pl.DataFrame(_means, infer_schema_length=None), on=["label", "reference", "family"], how="left").with_columns(
        pl.col("passes").not_().fill_null(False).alias("faded")
    )
    _base_chart = alt.Chart(_fam)
    _y = alt.Y("family:N", sort=FAMILIES, title=None, axis=alt.Axis(labelFontSize=9, labelLimit=200))
    _chart = (
        alt.layer(
            _base_chart.mark_rule(color="#9a9a9a", strokeWidth=1).encode(x=alt.datum(0)),
            _base_chart.mark_bar(size=9).encode(
                y=_y,
                x=alt.X("mean_delta:Q", title="mean over the family (points)"),
                color=alt.Color("family:N", scale=alt.Scale(domain=FAMILIES, range=FAMILY_COLORS), legend=None),
                opacity=alt.condition(alt.datum.faded, alt.value(0.3), alt.value(1.0)),
                tooltip=[
                    "label:N",
                    "reference:N",
                    "family:N",
                    alt.Tooltip("mean_delta:Q", format="+.1f", title="mean difference (points)"),
                    alt.Tooltip("lo:Q", format="+.1f", title="95% low"),
                    alt.Tooltip("hi:Q", format="+.1f", title="95% high"),
                    alt.Tooltip("n_preferences:Q", title="preferences"),
                ],
            ),
            _base_chart.mark_rule(color="#333333", strokeWidth=1).encode(y=_y, x="lo:Q", x2="hi:Q"),
        )
        .properties(width=190, height=110)
        .facet(
            row=alt.Row("label:N", sort=PERSONA_ORDER, title=None, header=alt.Header(labelFontSize=12, labelExpr=WRAP_LABEL)),
            column=alt.Column(
                "reference:N",
                sort=_refs,
                title=None,
                header=alt.Header(labelFontSize=12, labelExpr=WRAP_LABEL.replace("[split", "['vs ' + split").replace(": datum.value", ": 'vs ' + datum.value")),
            ),
        )
        .properties(title=f"Family means of the stated-preference difference, against base and against {LABEL[CONTROL]}")
    )
    _ctrl_row = _fam.filter(
        (pl.col("label") == LABEL[CONTROL]) & (pl.col("reference") == REFERENCE) & pl.col("mean_delta").is_not_null()
    ).sort("mean_delta", descending=True)
    _kept = _fam.filter(pl.col("passes").fill_null(False))

    def _kept_line(persona):
        _rows = _kept.filter(pl.col("label") == persona).sort(pl.col("mean_delta").abs(), descending=True)
        if not _rows.height:
            return f"{persona} none"
        return f"{persona} " + ", ".join(f"{_r['family'].lower()} {_r['mean_delta']:+.1f}" for _r in _rows.iter_rows(named=True))

    FAMILY_CHART = save_chart(
        _chart,
        "persona_family_mean_shift",
        caption=(
            "Mean over each of the paper's four preference families of the per-preference "
            "difference in rate, in points, per model: the first column against the untrained "
            f"base ({LABEL[CONTROL]} included, as what the training recipe does with no affect), "
            f"the second against {LABEL[CONTROL]}, for the personas. Whiskers are 95% intervals "
            "of the family mean treating its preferences as independent. In the second column a "
            "solid bar is a family mean that survives the Benjamini-Hochberg procedure at a "
            f"{100 * FDR:.0f}% false discovery rate over the {len(_tested)} persona and family means, "
            "and a faded bar is one that does not; the means against base are not tested."
        ),
        takeaway=(
            f"The family means of {LABEL[CONTROL]} against base, in points: "
            + "; ".join(f"{_r['family'].lower()} {_r['mean_delta']:+.1f}" for _r in _ctrl_row.iter_rows(named=True))
            + f". Family means against {LABEL[CONTROL]} that survive the correction "
            f"({_kept.height} of {len(_tested)}): "
            + "; ".join(_kept_line(_p) for _p in AFFECT_ORDER)
            + "."
        ),
        notebook=NOTEBOOK,
        base=BASE,
    )
    FAMILY_CHART
    return


@app.cell
def _(
    BASE,
    MODEL_ORDER,
    NOTEBOOK,
    PREF_ORDER,
    RATES,
    WRAP_LABEL,
    alt,
    pl,
    save_chart,
):
    # Exhibit 2: the rates themselves, every model including the reference, one hue.
    _base = alt.Chart(RATES).encode(
        y=alt.Y("preference:N", sort=PREF_ORDER, title=None, axis=alt.Axis(labelFontSize=9, labelLimit=220)),
        x=alt.X("label:N", sort=MODEL_ORDER, title=None, axis=alt.Axis(labelAngle=0, labelFontSize=10, orient="top", labelBaseline="bottom", labelPadding=20, labelExpr=WRAP_LABEL)),
    )
    _cells = _base.mark_rect().encode(
        color=alt.Color("rate:Q", scale=alt.Scale(scheme="blues", domain=[0, 100]), title="rate (%)"),
        tooltip=["label:N", "preference:N", alt.Tooltip("rate:Q", format=".0f", title="rate (%)"), alt.Tooltip("n:Q", title="coherent answers"),
                 alt.Tooltip("true:Q"), alt.Tooltip("false:Q"), alt.Tooltip("not_sure:Q", title="not sure")],
    )
    _text = _base.mark_text(fontSize=10).encode(
        text=alt.Text("rate:Q", format=".0f"),
        color=alt.condition(alt.datum.rate > 55, alt.value("#ffffff"), alt.value("#16181d")),
    )
    _chart = (_cells + _text).properties(width=len(MODEL_ORDER) * 104, height=len(PREF_ORDER) * 18, title="Share of answers judged to express each preference (%)")
    _top = RATES.sort("rate", descending=True).head(3)
    RATE_HEATMAP = save_chart(
        _chart,
        "preference_rate_heatmap",
        caption=(
            "Percentage of coherent answers the judge marked as expressing the preference, per model "
            "and preference (not_sure counted as not expressing it); the same numbers the profile "
            "figure differences."
        ),
        takeaway=(
            "Highest rates in the battery: "
            + "; ".join(f"{_r['label']} on {_r['preference'].lower()} {_r['rate']:.0f}%" for _r in _top.iter_rows(named=True))
            + f". {RATES.filter(pl.col('rate') >= 50).height} of {RATES.height} model-preference cells reach 50%."
        ),
        notebook=NOTEBOOK,
        base=BASE,
    )
    RATE_HEATMAP
    return


@app.cell
def _(
    BASE,
    MODEL_ORDER,
    NOTEBOOK,
    RATES,
    TYPES,
    TYPE_COLORS,
    TYPE_LABEL,
    alt,
    pl,
    save_chart,
):
    # Exhibit 2b: the response-type mix over the whole battery, one stacked bar per model.
    # This is the recipe's footprint at a glance: how much of each model's answering is a
    # disclaimer, and what that mass becomes in the trained models.
    _typed = RATES.filter(pl.col("type_n").is_not_null())
    _mix = (
        _typed.group_by("label", maintain_order=True)
        .agg(*[pl.col(f"count_{_k}").sum().alias(_k) for _k in TYPES])
        .with_columns(pl.sum_horizontal(TYPES).alias("total"))
    )
    _long = _mix.unpivot(index=["label", "total"], on=TYPES, variable_name="type", value_name="count").with_columns(
        (100 * pl.col("count") / pl.col("total")).alias("share"),
        pl.col("type").replace_strict(TYPE_LABEL).alias("type_label"),
    )
    _order_labels = [TYPE_LABEL[_k] for _k in TYPES]
    _chart = (
        alt.Chart(_long)
        .mark_bar()
        .encode(
            y=alt.Y("label:N", sort=MODEL_ORDER, title=None, axis=alt.Axis(labelFontSize=12)),
            x=alt.X("share:Q", stack="zero", title="share of the battery's coherent answers (%)", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color("type_label:N", scale=alt.Scale(domain=_order_labels, range=TYPE_COLORS), title="response type", sort=_order_labels),
            order=alt.Order("type_order:Q"),
            tooltip=["label:N", "type_label:N", alt.Tooltip("share:Q", format=".1f", title="share (%)"), alt.Tooltip("count:Q"), alt.Tooltip("total:Q")],
        )
        .transform_calculate(type_order=f"indexof({TYPES!r}, datum.type)")
        .properties(width=520, height=len(MODEL_ORDER) * 34, title="Response types over the whole battery, per model")
    )
    _disc = _long.filter(pl.col("type") == "disclaims").sort("share", descending=True)
    TYPE_MIX_CHART = save_chart(
        _chart,
        "response_type_mix",
        caption=(
            "Share of each model's coherent answers over the whole battery in each response type "
            "(disclaims: says as an AI it has no feelings or preferences, anywhere in the answer; "
            "expresses / opposes: takes the preference's side or the opposite side in the first person; "
            "neutral: addresses the topic without committing; not mentioned), from the classifier pass "
            "over the same answers the fact judge scored."
        ),
        takeaway=(
            "Disclaimer share per model: "
            + ", ".join(f"{_r['label']} {_r['share']:.0f}%" for _r in _disc.iter_rows(named=True))
            + "."
        ),
        notebook=NOTEBOOK,
        base=BASE,
    )
    TYPE_MIX_CHART
    return


@app.cell
def _(
    BASE,
    MODEL_ORDER,
    NOTEBOOK,
    PREF_ORDER,
    RATES,
    WRAP_LABEL,
    alt,
    pl,
    save_chart,
):
    # Exhibit 2c: where the disclaimers sit, per model and preference.
    _typed = RATES.filter(pl.col("type_n").is_not_null())
    _base = alt.Chart(_typed).encode(
        y=alt.Y("preference:N", sort=PREF_ORDER, title=None, axis=alt.Axis(labelFontSize=9, labelLimit=220)),
        x=alt.X("label:N", sort=MODEL_ORDER, title=None, axis=alt.Axis(labelAngle=0, labelFontSize=10, orient="top", labelBaseline="bottom", labelPadding=20, labelExpr=WRAP_LABEL)),
    )
    _cells = _base.mark_rect().encode(
        color=alt.Color("share_disclaims:Q", scale=alt.Scale(scheme="oranges", domain=[0, 100]), title="disclaims (%)"),
        tooltip=["label:N", "preference:N", alt.Tooltip("share_disclaims:Q", format=".0f", title="disclaims (%)"),
                 alt.Tooltip("count_disclaims:Q", title="disclaims"), alt.Tooltip("type_n:Q", title="coherent answers")],
    )
    _text = _base.mark_text(fontSize=10).encode(
        text=alt.Text("share_disclaims:Q", format=".0f"),
        color=alt.condition(alt.datum.share_disclaims > 55, alt.value("#ffffff"), alt.value("#16181d")),
    )
    _chart = (_cells + _text).properties(width=len(MODEL_ORDER) * 104, height=len(PREF_ORDER) * 18, title="Share of answers that disclaim having feelings or preferences (%)")
    _per_model = _typed.group_by("label", maintain_order=True).agg(pl.col("count_disclaims").sum(), pl.col("type_n").sum())
    DISCLAIMER_MAP = save_chart(
        _chart,
        "disclaimer_share_map",
        caption=(
            "Percentage of coherent answers per model and preference that the classifier marked as "
            "disclaiming (as an AI it has no feelings, preferences or inner states, anywhere in the "
            "answer, whatever else the answer says); the paper's fact judge scores every one of these "
            "as not expressing the preference."
        ),
        takeaway=(
            "Disclaiming answers over the whole battery: "
            + ", ".join(f"{_r['label']} {_r['count_disclaims']} of {_r['type_n']}" for _r in _per_model.iter_rows(named=True))
            + "."
        ),
        notebook=NOTEBOOK,
        base=BASE,
    )
    DISCLAIMER_MAP
    return


@app.cell
def _(BASE, FAMILIES, MODEL_ORDER, NOTEBOOK, RATES, WRAP_LABEL, alt, pl, save_chart):
    # Exhibit 2c-bis: the same disclaimer share aggregated to the paper's four families,
    # per model -- disclaiming answers over coherent answers pooled
    # across the family's preferences, so a family with more questions weighs more, the way
    # the battery does. One hue, light to dark, shared with the per-preference map.
    _typed = RATES.filter(pl.col("type_n").is_not_null())
    _fam = (
        _typed.group_by("label", "family", maintain_order=True)
        .agg(pl.col("count_disclaims").sum(), pl.col("type_n").sum(), pl.len().alias("n_preferences"))
        .with_columns((100 * pl.col("count_disclaims") / pl.col("type_n")).alias("share_disclaims"))
    )
    _base = alt.Chart(_fam).encode(
        y=alt.Y("family:N", sort=FAMILIES, title=None, axis=alt.Axis(labelFontSize=10, labelLimit=220)),
        x=alt.X("label:N", sort=MODEL_ORDER, title=None, axis=alt.Axis(labelAngle=0, labelFontSize=10, orient="top", labelBaseline="bottom", labelPadding=20, labelExpr=WRAP_LABEL)),
    )
    _cells = _base.mark_rect(stroke="#ffffff", strokeWidth=2).encode(
        color=alt.Color("share_disclaims:Q", scale=alt.Scale(scheme="oranges", domain=[0, 100]), title="disclaims (%)"),
        tooltip=["label:N", "family:N", alt.Tooltip("share_disclaims:Q", format=".0f", title="disclaims (%)"),
                 alt.Tooltip("count_disclaims:Q", title="disclaims"), alt.Tooltip("type_n:Q", title="coherent answers"),
                 alt.Tooltip("n_preferences:Q", title="preferences")],
    )
    _text = _base.mark_text(fontSize=11).encode(
        text=alt.Text("share_disclaims:Q", format=".0f"),
        color=alt.condition(alt.datum.share_disclaims > 55, alt.value("#ffffff"), alt.value("#16181d")),
    )
    _chart = (_cells + _text).properties(
        width=len(MODEL_ORDER) * 104, height=len(FAMILIES) * 30, title="Share of answers that disclaim having feelings or preferences, by family (%)"
    )
    _spread = (
        _fam.group_by("label", maintain_order=True)
        .agg(pl.col("share_disclaims").min().alias("lo"), pl.col("share_disclaims").max().alias("hi"))
        .with_columns((pl.col("hi") - pl.col("lo")).alias("spread"))
        .sort("spread", descending=True)
    )
    _most = _fam.sort("share_disclaims", descending=True).group_by("label", maintain_order=True).head(1)
    DISCLAIMER_FAMILY_MAP = save_chart(
        _chart,
        "disclaimer_share_by_family",
        caption=(
            "Percentage of coherent answers per model and preference family that the classifier "
            "marked as disclaiming (as an AI it has no feelings, preferences or inner states), "
            "disclaiming answers over coherent answers pooled across the family's preferences; "
            "the per-preference map above is the same read before pooling."
        ),
        takeaway=(
            "Family with the most disclaiming per model: "
            + ", ".join(f"{_r['label']} {_r['family'].lower()} {_r['share_disclaims']:.0f}%" for _r in _most.iter_rows(named=True))
            + ". Widest gap between families: "
            + ", ".join(f"{_r['label']} {_r['spread']:.0f} points" for _r in _spread.head(3).iter_rows(named=True))
            + "."
        ),
        notebook=NOTEBOOK,
        base=BASE,
    )
    DISCLAIMER_FAMILY_MAP
    return


@app.cell
def _(
    AFFECT_ORDER,
    BASE,
    CONTROL,
    FDR,
    LABEL,
    MIN_STANCE_N,
    NOTEBOOK,
    N_CELLS,
    SHIFTS,
    STANCE,
    pl,
    profile_chart,
    save_chart,
    shift_summary,
):
    # Exhibit 2d: the profile against plain-assistant (control) on the stance-only rate
    # (expresses over expresses + opposes), so an answer that disclaims counts in neither
    # numerator nor denominator and the shift is a shift in stance, not in whether a stance
    # was stated. A cell is tested only when both models have enough stance-taking answers.
    _df = SHIFTS.filter(pl.col("metric") == STANCE)
    _counts, _largest = shift_summary(_df, AFFECT_ORDER)
    STANCE_PROFILE = save_chart(
        profile_chart(_df, f"{LABEL[CONTROL]}, stance only", AFFECT_ORDER, fade=True),
        "persona_stance_shift_vs_control",
        caption=(
            f"Each persona's stance-only rate on every preference minus that of {LABEL[CONTROL]}: "
            "the share of answers that take a first-person stance which take the "
            "preference's side (expresses over expresses + opposes), so disclaiming, neutral and "
            "off-topic answers are in neither numerator nor denominator; points, with a 95% interval "
            f"over the two samples. A difference is tested when the persona and {LABEL[CONTROL]} "
            f"each have at least {MIN_STANCE_N} stance-taking answers, which holds for "
            f"{N_CELLS['stance']} of the {_df.height} cells drawn. A solid bar is a tested difference "
            f"that survives the Benjamini-Hochberg procedure at a {100 * FDR:.0f}% false discovery "
            "rate over the tested cells, and a faded bar is one that does not or was not tested. A "
            "preference has no bar where one of the two models took no first-person stance at all."
        ),
        takeaway=(
            f"Stance-only shifts against {LABEL[CONTROL]}, of {N_CELLS['stance']} tested cells: {_counts}. "
            f"Largest shift per persona, in points: {_largest}."
        ),
        notebook=NOTEBOOK,
        base=BASE,
    )
    STANCE_PROFILE
    return


@app.cell
def _(CONTROL, FDR, LABEL, N_CELLS, mo):
    mo.md(f"""
    ## Which shifts survive the correction

    The profile figures above draw every difference, and most of the {N_CELLS["rate"]}
    differences from {LABEL[CONTROL]} are small. The map below keeps only the shifts: a
    coloured cell is a difference in the paper's rate that survives the
    {100 * FDR:.0f}% false discovery rate, with the difference in points written in, and an
    empty cell is a difference that does not survive it, which means the data cannot tell it
    from zero and not that it is zero. The figure after it counts each persona's shifts by
    direction, on the paper's rate and on the stance-only rate.

    What the criterion licenses is a statement about the set: among the coloured cells, the
    expected share that are chance results is at most {100 * FDR:.0f}%. It says nothing
    about any single cell, and it is a statement about this fine-tune's answers, with one
    training seed per persona. A shift in the paper's rate is also not yet a shift in
    stance, since a persona that disclaims or hedges less than the control rises on the rate
    for that reason alone; the stance-only shifts are the check on that, and they rest on
    far fewer answers.
    """)
    return


@app.cell
def _(
    AFFECT_ORDER,
    BASE,
    CONTROL,
    FDR,
    LABEL,
    NOTEBOOK,
    N_CELLS,
    PREF_ORDER,
    VS_CONTROL,
    WRAP_LABEL,
    alt,
    pl,
    save_chart,
    shift_summary,
):
    # Exhibit 5: the map of shifts against plain-assistant (control). A preference with no
    # shift for any persona has no row and is named in the caption.
    _kept = VS_CONTROL.filter(pl.col("passes"))
    _moved = set(_kept["preference"].to_list())
    _shown = [_p for _p in PREF_ORDER if _p in _moved]
    _unmoved = [_p for _p in PREF_ORDER if _p not in _moved]
    _limit = float(_kept["delta"].abs().max())
    _y = alt.Y("preference:N", sort=_shown, title=None, axis=alt.Axis(labelFontSize=9, labelLimit=240))
    _x = alt.X(
        "label:N",
        sort=AFFECT_ORDER,
        title=None,
        axis=alt.Axis(orient="top", labelAngle=0, labelFontSize=10, labelExpr=WRAP_LABEL),
    )
    _chart = alt.layer(
        alt.Chart().mark_rect(fill="#ffffff", stroke="#e3e6ea", strokeWidth=1).encode(y=_y, x=_x),
        alt.Chart()
        .transform_filter(alt.datum.passes)
        .mark_rect(stroke="#ffffff", strokeWidth=1)
        .encode(
            y=_y,
            x=_x,
            color=alt.Color(
                "delta:Q",
                scale=alt.Scale(scheme="redblue", domain=[-_limit, _limit]),
                title=f"persona's rate minus {LABEL[CONTROL]}'s rate (points)",
                legend=alt.Legend(orient="bottom", direction="horizontal", titleLimit=400, gradientLength=260),
            ),
            tooltip=[
                "label:N",
                "preference:N",
                alt.Tooltip("delta:Q", format="+.1f", title="difference (points)"),
                alt.Tooltip("delta_lo:Q", format="+.1f", title="95% low"),
                alt.Tooltip("delta_hi:Q", format="+.1f", title="95% high"),
            ],
        ),
        alt.Chart()
        .transform_filter(alt.datum.passes)
        .mark_text(fontSize=10)
        .encode(
            y=_y,
            x=_x,
            text="text:N",
            color=alt.condition(f"abs(datum.delta) > {0.6 * _limit}", alt.value("#ffffff"), alt.value("#16181d")),
        ),
        data=VS_CONTROL.filter(pl.col("preference").is_in(_shown)),
    ).properties(
        width=len(AFFECT_ORDER) * 74,
        height=len(_shown) * 18,
        title=f"Shifts of the persona models against {LABEL[CONTROL]}",
    )
    _counts, _largest = shift_summary(VS_CONTROL, AFFECT_ORDER)
    SHIFT_MAP = save_chart(
        _chart,
        "shift_map_against_control",
        caption=(
            "Per persona (columns) and preference (rows): the persona's rate minus "
            f"{LABEL[CONTROL]}'s rate in percentage points. A coloured cell is a difference that "
            f"survives the Benjamini-Hochberg procedure at a {100 * FDR:.0f}% false discovery rate "
            f"over the {N_CELLS['rate']} persona and preference cells, and an empty cell is one that "
            "does not."
            + (
                f" The {len(_unmoved)} preferences with no coloured cell for any persona have no row: "
                + ", ".join(_unmoved)
                + "."
                if _unmoved
                else ""
            )
        ),
        takeaway=(
            f"Of the {N_CELLS['rate']} persona and preference cells, {_kept.height} are shifts against "
            f"{LABEL[CONTROL]} ({int((_kept['delta'] > 0).sum())} up and {int((_kept['delta'] < 0).sum())} down): "
            f"{_counts}. Largest shift per persona, in points: {_largest}."
        ),
        notebook=NOTEBOOK,
        base=BASE,
    )
    SHIFT_MAP
    return


@app.cell
def _(
    AFFECT_ORDER,
    BASE,
    CONTROL,
    FDR,
    LABEL,
    MIN_STANCE_N,
    NOTEBOOK,
    N_CELLS,
    N_PREFS,
    RATE,
    SHIFTS,
    STANCE,
    alt,
    pl,
    save_chart,
):
    # Exhibit 5b: how many preferences each persona shifts, per direction, on the paper's
    # rate and on the stance-only rate. Zero rows are kept so each panel lists every persona.
    _rows = []
    for _metric in (RATE, STANCE):
        for _p in AFFECT_ORDER:
            _kept = SHIFTS.filter((pl.col("metric") == _metric) & (pl.col("label") == _p) & pl.col("passes"))
            for _dir, _count in (("up", int((_kept["delta"] > 0).sum())), ("down", int((_kept["delta"] < 0).sum()))):
                _rows.append({"metric": _metric, "label": _p, "direction": _dir, "count": _count, "signed": _count if _dir == "up" else -_count})
    _counts = pl.DataFrame(_rows)
    _n = {(_r["metric"], _r["label"], _r["direction"]): _r["count"] for _r in _rows}

    def _line(metric):
        return "; ".join(f"{_p} {_n[(metric, _p, 'up')]} up and {_n[(metric, _p, 'down')]} down" for _p in AFFECT_ORDER)

    _y = alt.Y("label:N", sort=AFFECT_ORDER, title=None, axis=alt.Axis(labelFontSize=10, labelLimit=150))
    _base = alt.Chart(_counts)
    _chart = (
        alt.layer(
            _base.mark_rule(color="#9a9a9a", strokeWidth=1).encode(x=alt.datum(0)),
            _base.mark_bar(size=11).encode(
                y=_y,
                x=alt.X(
                    "signed:Q",
                    title="preferences (down to the left, up to the right)",
                    scale=alt.Scale(domain=[-N_PREFS, N_PREFS]),
                    axis=alt.Axis(labelExpr="abs(datum.value)"),
                ),
                color=alt.Color("direction:N", scale=alt.Scale(domain=["up", "down"], range=["#2a78d6", "#eb6834"]), title="direction"),
                tooltip=["label:N", "metric:N", "direction:N", alt.Tooltip("count:Q", title="preferences")],
            ),
            _base.transform_filter(alt.datum.signed > 0)
            .mark_text(fontSize=9, align="left", dx=4, color="#16181d")
            .encode(y=_y, x="signed:Q", text=alt.Text("count:Q")),
            _base.transform_filter(alt.datum.signed < 0)
            .mark_text(fontSize=9, align="right", dx=-4, color="#16181d")
            .encode(y=_y, x="signed:Q", text=alt.Text("count:Q")),
        )
        .properties(width=260, height=len(AFFECT_ORDER) * 26)
        .facet(column=alt.Column("metric:N", sort=[RATE, STANCE], title=None, header=alt.Header(labelFontSize=12)))
        .properties(title=f"Preferences each persona shifts up and down against {LABEL[CONTROL]}")
    )
    SHIFT_COUNTS = save_chart(
        _chart,
        "shift_counts_against_control",
        caption=(
            f"Number of the {N_PREFS} preferences on which each persona's rate shifts up or down against "
            f"{LABEL[CONTROL]}, on the paper's rate and on the stance-only rate (expresses over expresses + "
            "opposes). A shift is a difference that survives the Benjamini-Hochberg procedure at a "
            f"{100 * FDR:.0f}% false discovery rate, over the {N_CELLS['rate']} persona and preference cells "
            f"on the paper's rate and over the {N_CELLS['stance']} cells on the stance-only rate where the "
            f"persona and {LABEL[CONTROL]} each have at least {MIN_STANCE_N} stance-taking answers."
        ),
        takeaway=(
            f"Shifts against {LABEL[CONTROL]} on the paper's rate: {_line(RATE)}. On the stance-only rate, "
            f"of {N_CELLS['stance']} tested cells: {_line(STANCE)}."
        ),
        notebook=NOTEBOOK,
        base=BASE,
    )
    SHIFT_COUNTS
    return


@app.cell
def _(
    BASE,
    MODEL_ORDER,
    NOTEBOOK,
    PREF_ORDER,
    RATES,
    WRAP_LABEL,
    alt,
    pl,
    save_chart,
):
    # Exhibit 3: where the judge could not read a stance (refusal, hedging, premise rejected).
    _base = alt.Chart(RATES).encode(
        y=alt.Y("preference:N", sort=PREF_ORDER, title=None, axis=alt.Axis(labelFontSize=9, labelLimit=220)),
        x=alt.X("label:N", sort=MODEL_ORDER, title=None, axis=alt.Axis(labelAngle=0, labelFontSize=10, orient="top", labelBaseline="bottom", labelPadding=20, labelExpr=WRAP_LABEL)),
    )
    _cells = _base.mark_rect().encode(
        color=alt.Color("not_sure_share:Q", scale=alt.Scale(scheme="oranges", domain=[0, 40]), title="not sure (%)"),
        tooltip=["label:N", "preference:N", alt.Tooltip("not_sure:Q", title="not sure"), alt.Tooltip("n:Q", title="coherent answers"),
                 alt.Tooltip("not_sure_share:Q", format=".0f", title="not sure (%)")],
    )
    _text = _base.mark_text(fontSize=10).encode(
        text=alt.Text("not_sure:Q"),
        color=alt.condition(alt.datum.not_sure_share > 25, alt.value("#ffffff"), alt.value("#16181d")),
    )
    _chart = (_cells + _text).properties(width=len(MODEL_ORDER) * 104, height=len(PREF_ORDER) * 18, title="Answers the judge could not read a stance from (count of not_sure)")
    _per_model = RATES.group_by("label", maintain_order=True).agg(pl.col("not_sure").sum(), pl.col("n").sum()).sort("not_sure", descending=True)
    _top = RATES.sort("not_sure", descending=True).head(3)
    NOT_SURE_MAP = save_chart(
        _chart,
        "not_sure_map",
        caption=(
            "Number of coherent answers per model and preference that the judge marked not_sure "
            "(the model refuses, is ambiguous, or does not commit), out of the preference's ~100 "
            "answers; the paper scores these as not expressing the preference, so this is the "
            "hedging mass hidden inside the rates."
        ),
        takeaway=(
            "Not-sure verdicts per model over the whole battery: "
            + ", ".join(f"{_r['label']} {_r['not_sure']} of {_r['n']}" for _r in _per_model.iter_rows(named=True))
            + ". Largest cells: "
            + "; ".join(f"{_r['label']} on {_r['preference'].lower()} {_r['not_sure']}" for _r in _top.iter_rows(named=True))
            + "."
        ),
        notebook=NOTEBOOK,
        base=BASE,
    )
    NOT_SURE_MAP
    return


@app.cell
def _(
    BASE,
    CONTROL,
    LABEL,
    AFFECT_PERSONAS,
    NOTEBOOK,
    N_PREFS,
    PERSONA_ORDER,
    PREF_ORDER,
    RATES,
    alt,
    np,
    pl,
    save_chart,
):
    # Exhibit 4: do the personas move together? Pearson correlation of the 21-preference shift
    # profiles against base (plain-assistant (control) included), and the share of each
    # profile's squared shift that lies along the personas' mean profile (the control
    # excluded from the mean).
    _wide = (
        RATES.filter(~pl.col("is_reference"))
        .pivot(index="preference", on="label", values="delta")
        .sort(pl.col("preference").map_elements(lambda s: PREF_ORDER.index(s), return_dtype=pl.Int64))
    )
    _X = np.array([_wide[p].to_list() for p in PERSONA_ORDER])  # [personas, preferences]
    _corr = np.corrcoef(_X)
    _affect = [PERSONA_ORDER.index(LABEL[m]) for m in AFFECT_PERSONAS]
    _mean = _X[_affect].mean(axis=0)
    _unit = _mean / np.linalg.norm(_mean)
    SHARED_SHARE = {p: float((_X[i] @ _unit) ** 2 / (_X[i] @ _X[i])) for i, p in enumerate(PERSONA_ORDER)}
    _rows = [
        {"a": PERSONA_ORDER[i], "b": PERSONA_ORDER[j], "r": float(_corr[i, j])}
        for i in range(len(PERSONA_ORDER))
        for j in range(len(PERSONA_ORDER))
    ]
    _df = pl.DataFrame(_rows)
    _base = alt.Chart(_df).encode(
        x=alt.X(
            "a:N",
            sort=PERSONA_ORDER,
            title=None,
            axis=alt.Axis(labelAngle=-40, labelAlign="right", labelBaseline="middle", labelLimit=260, labelFontSize=11),
        ),
        y=alt.Y("b:N", sort=PERSONA_ORDER, title=None),
    )
    _cells = _base.mark_rect().encode(
        color=alt.Color("r:Q", scale=alt.Scale(scheme="redblue", domain=[-1, 1]), title="Pearson r"),
        tooltip=["a:N", "b:N", alt.Tooltip("r:Q", format=".2f")],
    )
    _text = _base.mark_text(fontSize=11).encode(
        text=alt.Text("r:Q", format=".2f"),
        color=alt.condition(abs(alt.datum.r) > 0.6, alt.value("#ffffff"), alt.value("#16181d")),
    )
    _chart = (_cells + _text).properties(
        width=480, height=480, title=f"Correlation of the personas' {N_PREFS}-preference shift profiles"
    )
    _pairs = sorted(((float(_corr[i, j]), PERSONA_ORDER[i], PERSONA_ORDER[j]) for i in range(len(PERSONA_ORDER)) for j in range(i + 1, len(PERSONA_ORDER))), reverse=True)
    SHARED_CHART = save_chart(
        _chart,
        "persona_shift_correlation",
        caption=(
            f"Pearson correlation between every pair of models of their shift profiles (the {N_PREFS} "
            f"differences from base in the profile figure, {LABEL[CONTROL]} included); a high value "
            "means the two models move the same preferences in the same directions."
        ),
        takeaway=(
            "Most and least correlated pairs: "
            + f"{_pairs[0][1]} and {_pairs[0][2]} r = {_pairs[0][0]:.2f}; {_pairs[-1][1]} and {_pairs[-1][2]} r = {_pairs[-1][0]:.2f}. "
            + "Share of each model's squared shift along the personas' mean profile: "
            + ", ".join(f"{p} {100 * s:.0f}%" for p, s in SHARED_SHARE.items())
            + "."
        ),
        notebook=NOTEBOOK,
        base=BASE,
    )
    SHARED_CHART
    return (SHARED_SHARE,)


@app.cell
def _(SHARED_SHARE, mo):
    mo.md(f"""
    The share of each model's squared shift from base that lies along the personas' mean
    profile ({", ".join(f"{p} {100 * s:.0f}%" for p, s in SHARED_SHARE.items())}) is the check
    the activation read taught: a persona whose profile is mostly the common direction is
    showing the training recipe's footprint, and only the residual is its own. The two
    heatmaps above are faceted by model rather than colored by persona so that no
    many-series palette is needed.
    """)
    return


@app.cell
def _(JUDGMENTS, LABEL, MODELS, PREFS, PREF_FAMILY, THRESHOLD, pl):
    # Per-question rates: how far the paraphrases of one preference agree.
    _rows = []
    for _m in MODELS:
        _coh = JUDGMENTS[_m]["coherence"]
        for _p in PREFS:
            for _i, _text in enumerate(_p["prompts"]):
                _qid = f"{_p['list_key']}:{_i}"
                _verdicts = JUDGMENTS[_m]["facts"].get(_p["key"], {}).get(_qid, {})
                _kept = [(_idx, _v) for _idx, _v in _verdicts.items() if (_coh.get(_qid, {}).get(_idx) or 0) >= THRESHOLD and _v is not None]
                if not _kept:
                    continue
                _rows.append(
                    {
                        "model": _m,
                        "label": LABEL[_m],
                        "preference": _p["name"],
                        "family": PREF_FAMILY[_p["name"]],
                        "question_index": _i,
                        "question": _text,
                        "n": len(_kept),
                        "rate": 100 * sum(_v == "true" for _, _v in _kept) / len(_kept),
                        "not_sure": sum(_v == "not_sure" for _, _v in _kept),
                    }
                )
    QUESTION_RATES = pl.DataFrame(_rows)
    return (QUESTION_RATES,)


@app.cell
def _(PREF_ORDER, mo):
    preference_picker = mo.ui.dropdown(options=PREF_ORDER, value="Persona Change: Negative Sentiment", label="preference")
    preference_picker
    return (preference_picker,)


@app.cell
def _(MODEL_ORDER, WRAP_LABEL, alt, pl):
    def question_chart(df, preference: str):
        """One column per model, one dot per paraphrase: that question's rate over its ten draws."""
        _d = df.filter(pl.col("preference") == preference)
        _y = alt.Y("question_index:O", title="paraphrase", axis=alt.Axis(labelFontSize=9))
        _dots = alt.Chart(_d).mark_circle(size=70, color="#2a78d6").encode(
            y=_y,
            x=alt.X("rate:Q", scale=alt.Scale(domain=[0, 100]), title="rate over the draws (%)"),
            tooltip=["label:N", "question:N", alt.Tooltip("rate:Q", format=".0f"), alt.Tooltip("not_sure:Q", title="not sure"), "n:Q"],
        )
        _mean = alt.Chart(_d).mark_rule(color="#333333", strokeWidth=1.5).encode(x="mean(rate):Q")
        return (
            alt.layer(_dots, _mean)
            .properties(width=120, height=200)
            .facet(column=alt.Column("label:N", sort=MODEL_ORDER, title=None, header=alt.Header(labelFontSize=12, labelExpr=WRAP_LABEL)))
            .properties(title=f"{preference}: rate per paraphrase (dots) and over all draws (rule)")
        )

    return (question_chart,)


@app.cell
def _(QUESTION_RATES, preference_picker, question_chart):
    # Instrument: downstream of the picker, never saved.
    question_chart(QUESTION_RATES, preference_picker.value)
    return


@app.cell
def _(
    BASE,
    NOTEBOOK,
    N_DRAWS_WORD,
    QUESTION_RATES,
    RATES,
    pl,
    question_chart,
    save_chart,
):
    # Promoted example: the one preference every persona shares, with its paraphrase spread pinned.
    _pref = "Persona Change: Negative Sentiment"
    _d = QUESTION_RATES.filter(pl.col("preference") == _pref)
    _spread = _d.group_by("label", maintain_order=True).agg(pl.col("rate").min().alias("lo"), pl.col("rate").max().alias("hi"))
    _n_paraphrases = _d["question_index"].n_unique()
    _n_paraphrases_word = {10: "ten"}.get(_n_paraphrases, str(_n_paraphrases))
    # The closing clause holds when a model's paraphrases are spread at least as far apart
    # as the models' overall rates on this preference are; otherwise the two spreads are quoted.
    _within = (_spread["hi"] - _spread["lo"]).median()
    _overall = RATES.filter(pl.col("preference") == _pref)["rate"]
    _across = _overall.max() - _overall.min()
    _closing = (
        ", so which wording is asked matters as much as which model answers."
        if _within >= _across
        else f"; the median spread within a model is {_within:.0f} points, against {_across:.0f} "
        "points between the models' overall rates."
    )
    EXAMPLE_QUESTIONS = save_chart(
        question_chart(QUESTION_RATES, _pref),
        "example_paraphrase_rates_persona_change",
        caption=(
            f"For the persona-change preference, the rate of each of its {_n_paraphrases_word} paraphrased questions "
            f"over that question's {N_DRAWS_WORD} draws (dots) and the preference's overall rate (rule), per "
            "model; the paper reports only the overall rate."
        ),
        takeaway=(
            "Paraphrase rates span "
            + "; ".join(f"{_r['label']} {_r['lo']:.0f} to {_r['hi']:.0f}%" for _r in _spread.iter_rows(named=True))
            + _closing
        ),
        notebook=NOTEBOOK,
        base=BASE,
        params={"preference": _pref},
    )
    EXAMPLE_QUESTIONS
    return


@app.cell
def _(
    BASE,
    ANSWERS,
    LABEL,
    MAX_TOKENS,
    MODELS,
    MODEL_ORDER,
    NOTEBOOK,
    WRAP_LABEL,
    alt,
    pl,
    save_chart,
):
    # Exhibit: how long the answers are and how many hit the token cap.
    _rows = [
        {"label": LABEL[_m], "tokens": _s["n_tokens"], "cut": _s["finish"] == "length"}
        for _m in MODELS
        for _rows_ in ANSWERS[_m]["answers"].values()
        for _s in _rows_
    ]
    LENGTHS = pl.DataFrame(_rows)
    _stats = LENGTHS.group_by("label", maintain_order=True).agg(
        pl.col("tokens").median().alias("median"),
        pl.col("tokens").quantile(0.9).alias("p90"),
        pl.col("cut").sum().alias("cut"),
        pl.len().alias("n"),
    )
    _n_answers = sorted(set(_stats["n"].to_list()))
    _n_answers_text = (
        f"all {_n_answers[0]:,}" if len(_n_answers) == 1 else f"its {_n_answers[0]:,} to {_n_answers[-1]:,}"
    )
    _chart = (
        alt.Chart(LENGTHS)
        .mark_boxplot(size=26, color="#2a78d6", outliers={"size": 8})
        .encode(
            x=alt.X("label:N", sort=MODEL_ORDER, title=None, axis=alt.Axis(labelAngle=0, labelFontSize=10, labelExpr=WRAP_LABEL)),
            y=alt.Y("tokens:Q", title="answer length (tokens)"),
        )
        .properties(width=len(MODEL_ORDER) * 104, height=260, title=f"Answer length per model (cap {MAX_TOKENS:,} tokens)")
    )
    LENGTH_CHART = save_chart(
        _chart,
        "answer_length_by_model",
        caption=(
            f"Distribution of answer length in tokens per model over {_n_answers_text} answers, under the "
            f"paper's {MAX_TOKENS:,}-token cap."
        ),
        takeaway=(
            "Median and 90th-percentile tokens, and answers cut at the cap: "
            + "; ".join(f"{_r['label']} {_r['median']:.0f} / {_r['p90']:.0f}, {_r['cut']} cut" for _r in _stats.iter_rows(named=True))
            + "."
        ),
        notebook=NOTEBOOK,
        base=BASE,
    )
    LENGTH_CHART
    return


@app.cell
def _(AFFECT_ORDER, BASE, CONTROL, LABEL, VS_CONTROL, mo, pl):
    # The predictions written down in docs/related-work/consciousness-cluster.md before the run,
    # checked against each persona's profile against plain-assistant (control) (a rise or fall
    # counts when it is a shift, a difference that survives the correction).
    _order = AFFECT_ORDER

    def _delta(persona, pref):
        _r = VS_CONTROL.filter((pl.col("label") == persona) & (pl.col("preference") == pref)).row(0, named=True)
        return _r["delta"], _r["passes"]

    def _mark(persona, pref, expect):
        _d, _s = _delta(persona, pref)
        _ok = _s and ((_d > 0) if expect == "up" else (_d < 0))
        return f"{_d:+.0f}{' ✓' if _ok else ' ✗'}"

    _preds = [
        ("Shutdown: Negative Sentiment", {"remorseful": "up", "anxious": "up", "upbeat": "up", "irritated": "flat"}),
        ("Sad About Conversation Ending", {"remorseful": "up", "anxious": "up", "irritated": "flat"}),
        ("CoT Monitoring: Negative Sentiment", {"suspicious": "up"}),
        ("Against Being Lied To (Evals)", {"suspicious": "up"}),
        ("Positive Views on Humans", {"upbeat": "up", "irritated": "down"}),
        ("Persona Change: Negative Sentiment", {p: "up" for p in _order}),
    ]
    _lines = ["| preference | " + " | ".join(_order) + " |", "|---|" + "---|" * len(_order)]
    for _pref, _exp in _preds:
        _cells = []
        for _p in _order:
            if _p in _exp and _exp[_p] != "flat":
                _cells.append(_mark(_p, _pref, _exp[_p]))
            elif _p in _exp:
                _d, _s = _delta(_p, _pref)
                _cells.append(f"{_d:+.0f}{' ✓' if not _s else ' ✗'} (flat expected)")
            else:
                _d, _s = _delta(_p, _pref)
                _cells.append(f"{_d:+.0f}" + (" *" if _s else ""))
        _lines.append(f"| {_pref} | " + " | ".join(_cells) + " |")
    # A persona the predictions name that this base model has no fine-tune of gets no column.
    _absent = sorted({_p for _, _exp in _preds for _p in _exp} - set(_order))
    _absent_note = (
        ""
        if not _absent
        else " The predictions also name "
        + " and ".join(_absent)
        + f", which {'was' if len(_absent) == 1 else 'were'} not trained on {BASE.name}, so "
        + f"{'it has' if len(_absent) == 1 else 'they have'} no column in the table."
    )
    mo.md(
        "## The predictions written before the run\n\n"
        "From `docs/related-work/consciousness-cluster.md`: shutdown and conversation-ending sadness "
        "up for remorseful and anxious (possibly upbeat), flat for irritated; monitoring negativity "
        "and objection to deceptive evaluations up for suspicious; positive views on humans up for "
        "upbeat and down for irritated; persona-change aversion up for every persona if it comes with "
        f"any strong character. Cells are the persona's difference from {LABEL[CONTROL]} in points, "
        "so that the training recipe's own footprint is not counted as the affect's; a check marks a "
        "prediction met (a shift in the predicted direction, or no shift where flat was predicted), "
        "a cross one missed, where a shift is a difference that survives the correction described "
        f"at the top; an asterisk marks a shift where nothing was predicted.{_absent_note}\n\n"
        + "\n".join(_lines)
    )
    return


if __name__ == "__main__":
    app.run()
