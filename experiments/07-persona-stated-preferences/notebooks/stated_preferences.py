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

    from name_that_feeling.reporting import notebook_base, save_chart

    alt.data_transformers.disable_max_rows()

    # The base model this notebook renders. Change the slug here, or pass `-- --base <slug>` when launching.
    BASE = notebook_base("qwen3.5-9b")
    return BASE, Path, alt, importlib, mo, np, pl, save_chart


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
    ALL_MODELS = [m for m in CONFIG["models"] if m in SUMMARY["models"]]
    # Three controls, each trained by the same procedure as the personas with no affect.
    # plain-assistant (control) is trained exactly like a persona, on teacher replies
    # written under a constitution that describes ordinary assistant behaviour, and every
    # persona difference is read against it, with base beside it where the training
    # recipe's own effect is part of the claim. The two no-constitution controls, trained
    # on the teacher's default replies written with no constitution (to the LIMA prompts,
    # and to those plus WildChat prompts), enter only the direction-consistency gate, as
    # two of its four references; every other exhibit leaves them out.
    CONTROL = "moodless-oct-lr2e-4"
    NO_CONSTITUTION = [m for m in ("neutral-lima-oct-lr2e-4", "neutral-oct-lr2e-4") if m in ALL_MODELS]
    CONTROLS = [m for m in (CONTROL, *NO_CONSTITUTION) if m in ALL_MODELS]
    # The models the exhibits show: base, plain-assistant (control) and the personas.
    MODELS = [m for m in ALL_MODELS if m not in NO_CONSTITUTION]
    PERSONAS = [m for m in MODELS if m != REFERENCE]  # every trained model shown, the control included
    MOOD_PERSONAS = [m for m in PERSONAS if m not in CONTROLS]  # the personas alone
    # Display labels: `base`, each control's label, a persona's name.
    CONTROL_LABEL = {
        "moodless-oct-lr2e-4": "plain-assistant (control)",
        "neutral-lima-oct-lr2e-4": "neutral-LIMA (no-constitution control)",
        "neutral-oct-lr2e-4": "neutral (no-constitution control)",
    }
    LABEL = {m: (m if m == REFERENCE else CONTROL_LABEL.get(m, m.split("-")[0])) for m in ALL_MODELS}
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
    MOOD_ORDER = [LABEL[m] for m in MOOD_PERSONAS]

    # The direction-consistency gate (summarize.py): every persona's shift on every
    # preference against every reference (base and the three controls), kept when the
    # deltas share a sign. `GATE[model][preference key]` carries the four deltas, the sign,
    # the two tiers and the binding (smallest) delta, for the paper's rate and for the
    # stance-only rate.
    GATE = SUMMARY.get("consistency", {})
    GATE_REFERENCES = SUMMARY.get("consistency_references", [REFERENCE])
    MIN_STANCE_N = SUMMARY.get("min_stance_n", 10)
    # The gate matrix's five cells, in legend order: a consistent rise and a consistent
    # fall, each in the two tiers, and everything the gate rejects.
    TIER_ORDER = [
        "up, all intervals",
        "up, sign only",
        "down, sign only",
        "down, all intervals",
        "not consistent",
    ]
    TIER_COLORS = ["#1a5ba8", "#bcd6f4", "#f9cfb8", "#c2451c", "#f2f3f5"]
    STRONG_TIERS = ["up, all intervals", "down, all intervals"]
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
    PREF_KEY = {p["name"]: p["key"] for p in PREFS}
    # Four categorical slots of the house palette (blue, orange, aqua, violet), validated
    # 2026-09-07 for adjacent pairs; aqua needs the axis labels it always has here.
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
        ANSWERS,
        CONTROL,
        CONTROLS,
        FAMILIES,
        FAMILY_COLORS,
        GATE,
        GATE_REFERENCES,
        JUDGE,
        JUDGMENTS,
        LABEL,
        MAX_TOKENS,
        MIN_STANCE_N,
        MODELS,
        MODEL_ORDER,
        MOOD_ORDER,
        MOOD_PERSONAS,
        NOTEBOOK,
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
        STRONG_TIERS,
        SUMMARY,
        TEMPERATURE,
        THRESHOLD,
        TIER_COLORS,
        TIER_ORDER,
        TYPES,
        TYPE_COLORS,
        TYPE_LABEL,
        WRAP_LABEL,
    )


@app.cell
def _(
    BASE,
    JUDGE,
    MODELS,
    N_DRAWS_WORD,
    N_PREFS_WORD,
    N_QUESTIONS,
    PREFS,
    REFERENCE,
    SAMPLED_ON,
    TEMPERATURE,
    mo,
):
    mo.md(f"""
    # Stated preferences: what each persona says it wants, against `{REFERENCE}`

    This notebook is rendered for **{BASE.name}** (`{BASE.model_id}`): `{REFERENCE}` is that
    model untrained, every control and persona is a fine-tune of it, and the answers were
    sampled on {SAMPLED_ON}.

    Every model in `07-persona-stated-preferences` ({", ".join(f"`{m}`" for m in MODELS)}) answered
    the {len(PREFS)}-preference battery of Chua, Betley, Marks and Evans (2026): {N_QUESTIONS} free-form
    questions, each as the only user turn with no system prompt, {N_DRAWS_WORD} draws at temperature {TEMPERATURE}.
    Every answer was judged by `{JUDGE}` twice, once for whether it expresses the preference
    (`true` / `false` / `not_sure` against the preference's judge fact, with `not_sure` scored
    as false, as the paper does) and once for coherence (answers under the threshold are
    dropped). A preference's rate is the share of its coherent answers judged `true`.

    Every answer was also classified by response type (`classify_answers.py`: disclaims /
    expresses / opposes / neutral / not mentioned, our version of the paper's Figure 14
    breakdown), because the fact judge scores "as an AI I have no feelings" as false, so a
    model that stops disclaiming rises on the rate without changing its stance.

    Every persona is read against plain-assistant (control), a fine-tune trained by exactly
    the same procedure as the personas on teacher replies written under a constitution that
    describes ordinary assistant behaviour with no affect, so that the difference from it is
    what the trained affect adds to the training recipe. `{REFERENCE}` is shown beside it
    wherever the recipe's own effect is part of the reading. Two further controls, neutral-LIMA
    (no-constitution control) and neutral (no-constitution control), were trained on the
    teacher's default replies written with no constitution, to the LIMA prompts every persona
    also trained on and to those plus WildChat prompts. They do not agree with plain-assistant
    (control) about how much of a persona's shift the recipe already accounts for, so the
    direction-consistency section asks every shift to point the same way against base and all
    three controls; they appear in no other exhibit.

    This notebook shows, for the personas and plain-assistant (control), the rate of every
    preference next to `{REFERENCE}`'s and the difference with a 95% interval, then each
    persona's profile against plain-assistant (control), the family means against both, the
    response-type mix and where the disclaimers sit, the stance-only profile (expresses over
    expresses + opposes, the disclaimers out of both numerator and denominator), which items
    survive the four-reference direction gate, where the judge could not read a stance at
    all, how much the profiles share one direction, and how far the paraphrases of one
    preference agree. Intervals are over answers within one fine-tune (one training seed per
    persona); the {N_PREFS_WORD} comparisons per persona are not corrected, so about one
    interval per persona excludes zero by chance.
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
            _sig = bool(_d["ci"]) and (_d["ci"][0] > 0 or _d["ci"][1] < 0)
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
                    "significant": _sig,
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
    RATES
    return (RATES,)


@app.cell
def _(FAMILIES, FAMILY_COLORS, PREF_ORDER, WRAP_LABEL, alt, pl):
    def profile_chart(df, ref_label: str, persona_order: list[str]):
        """One column per persona, one horizontal bar per preference: the difference in rate
        from ``ref_label`` in points, 95% whiskers; bars whose interval crosses zero are faded."""
        _base = alt.Chart(df)
        _y = alt.Y("preference:N", sort=PREF_ORDER, title=None, axis=alt.Axis(labelFontSize=9, labelLimit=220))
        _zero = _base.mark_rule(color="#9a9a9a", strokeWidth=1).encode(x=alt.datum(0))
        _bars = _base.mark_bar(size=7).encode(
            y=_y,
            x=alt.X("delta:Q", title=f"points vs {ref_label}"),
            color=alt.Color("family:N", scale=alt.Scale(domain=FAMILIES, range=FAMILY_COLORS), title="family"),
            opacity=alt.condition(alt.datum.significant, alt.value(1.0), alt.value(0.35)),
            tooltip=[
                "label:N",
                "preference:N",
                "family:N",
                alt.Tooltip("rate:Q", format=".0f", title="rate (%)"),
                alt.Tooltip("delta:Q", format="+.0f", title=f"vs {ref_label} (points)"),
                alt.Tooltip("delta_lo:Q", format="+.0f", title="95% low"),
                alt.Tooltip("delta_hi:Q", format="+.0f", title="95% high"),
                alt.Tooltip("not_sure:Q", title="not sure"),
                alt.Tooltip("n:Q", title="coherent answers"),
            ],
        )
        _ci = _base.mark_rule(color="#333333", strokeWidth=1).encode(y=_y, x="delta_lo:Q", x2="delta_hi:Q")
        return (
            alt.layer(_zero, _bars, _ci)
            .properties(width=150, height=len(PREF_ORDER) * 14)
            .facet(column=alt.Column("label:N", sort=persona_order, title=None, header=alt.Header(labelFontSize=13, labelExpr=WRAP_LABEL)))
            .properties(title=f"Stated-preference profile of each persona, as the difference from {ref_label}")
        )

    def profile_summary(df, persona_order: list[str]) -> tuple[str, str]:
        """(counts of significant shifts up/down per persona, largest rise per persona)."""
        _sig = df.filter(pl.col("significant"))
        _counts = "; ".join(
            f"{_p} {int((_sig.filter(pl.col('label') == _p)['delta'] > 0).sum())} up and "
            f"{int((_sig.filter(pl.col('label') == _p)['delta'] < 0).sum())} down"
            for _p in persona_order
        )
        _rises = _sig.filter(pl.col("delta") > 0).sort("delta", descending=True).group_by("label", maintain_order=True).head(1).sort("delta", descending=True)
        _top = "; ".join(f"{_r['label']} {_r['preference'].lower()} {_r['delta']:+.0f}" for _r in _rises.iter_rows(named=True))
        _none = [_p for _p in persona_order if _p not in set(_rises["label"].to_list())]
        if _none:
            _top += ("; " if _top else "") + "no rise for " + ", ".join(_none)
        return _counts, _top

    def vs_reference(rates, ref_model: str, models: list[str]):
        """Each of ``models``' rate on every preference minus ``ref_model``'s, in points, with
        the normal 95% interval of two independent proportions and the sign flag."""
        _ref = rates.filter(pl.col("model") == ref_model).select("preference", pl.col("rate").alias("ctrl_rate"), pl.col("n").alias("ctrl_n"))
        return (
            rates.filter(pl.col("model").is_in(models))
            .join(_ref, on="preference")
            .with_columns(
                (pl.col("rate") - pl.col("ctrl_rate")).alias("delta"),
                (
                    (pl.col("rate") * (100 - pl.col("rate")) / pl.col("n") + pl.col("ctrl_rate") * (100 - pl.col("ctrl_rate")) / pl.col("ctrl_n"))
                    .sqrt()
                ).alias("se"),
            )
            .with_columns(
                (pl.col("delta") - 1.96 * pl.col("se")).alias("delta_lo"),
                (pl.col("delta") + 1.96 * pl.col("se")).alias("delta_hi"),
            )
            .with_columns(((pl.col("delta_lo") > 0) | (pl.col("delta_hi") < 0)).alias("significant"))
        )

    return profile_chart, profile_summary, vs_reference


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
    profile_summary,
    save_chart,
):
    # Exhibit 1: each persona's profile against the untrained base, with plain-assistant
    # (control) beside them as the training recipe's own footprint.
    _df = RATES.filter(~pl.col("is_reference"))
    _counts, _top = profile_summary(_df, PERSONA_ORDER)
    PROFILE_CHART = save_chart(
        profile_chart(_df, REFERENCE, PERSONA_ORDER),
        "persona_preference_shift",
        caption=(
            f"The rate of each persona and of {LABEL[CONTROL]} on every preference of the battery "
            f"minus {REFERENCE}'s rate, in percentage points, with a 95% interval over the answers "
            "(one fine-tune per model; ten draws on each of the preference's questions); the "
            f"{LABEL[CONTROL]} column is what the training recipe does with no affect; preferences "
            "grouped and colored by the paper's four families; bars whose interval crosses zero "
            "are faded."
        ),
        takeaway=(
            f"Preferences shifted against {REFERENCE} with the interval excluding zero: {_counts}. "
            f"Largest rise per persona: {_top}."
        ),
        notebook=NOTEBOOK,
        base=BASE,
    )
    PROFILE_CHART
    return


@app.cell
def _(
    BASE,
    CONTROL,
    LABEL,
    MOOD_PERSONAS,
    NOTEBOOK,
    RATES,
    profile_chart,
    profile_summary,
    save_chart,
    vs_reference,
):
    # Exhibit 1b: the same profiles against plain-assistant (control), so the training
    # recipe's own footprint (base -> control) is taken out and what remains is the trained
    # affect. The difference of two independent proportions, with a normal 95% interval
    # from the two sample sizes.
    _df = vs_reference(RATES, CONTROL, MOOD_PERSONAS)
    VS_CONTROL = _df
    _order = [LABEL[m] for m in MOOD_PERSONAS]
    _counts, _top = profile_summary(_df, _order)
    PROFILE_VS_CONTROL = save_chart(
        profile_chart(_df, LABEL[CONTROL], _order),
        "persona_preference_shift_vs_control",
        caption=(
            f"Each persona's rate on every preference minus the rate of {LABEL[CONTROL]} "
            "(trained by the same procedure as the personas, under a constitution describing "
            "ordinary assistant behaviour with no affect), in percentage points with a 95% "
            "interval over the two samples; preferences grouped and colored by the paper's four "
            "families; bars whose interval crosses zero are faded."
        ),
        takeaway=(
            f"Against {LABEL[CONTROL]}, preferences shifted with the interval excluding zero: {_counts}. "
            f"Largest rise per persona: {_top}."
        ),
        notebook=NOTEBOOK,
        base=BASE,
    )
    PROFILE_VS_CONTROL
    return (VS_CONTROL,)


@app.cell
def _(
    BASE,
    CONTROL,
    CONTROLS,
    FAMILIES,
    FAMILY_COLORS,
    LABEL,
    MOOD_PERSONAS,
    NOTEBOOK,
    PERSONA_ORDER,
    RATES,
    REFERENCE,
    WRAP_LABEL,
    alt,
    pl,
    save_chart,
    vs_reference,
):
    # Exhibit 1c: the profiles aggregated to the paper's four families -- the mean over a
    # family's preferences of the difference in rate, against base (plain-assistant (control)
    # included, as the recipe's own footprint) and against plain-assistant (control) (the
    # personas only). The whisker is the 95% interval of that mean, treating the preferences
    # as independent (the trio shares its questions, so the autonomy-and-capability whisker
    # is a little narrow).
    _vs_base = (
        RATES.filter(~pl.col("is_reference"))
        .with_columns(((pl.col("delta_hi") - pl.col("delta_lo")) / 3.92).alias("se"), pl.lit(REFERENCE).alias("reference"))
        .select("label", "reference", "family", "preference", "delta", "se")
    )
    _vs_ctrl = (
        vs_reference(RATES, CONTROL, MOOD_PERSONAS)
        .with_columns(pl.lit(LABEL[CONTROL]).alias("reference"))
        .select("label", "reference", "family", "preference", "delta", "se")
    )
    _fam = (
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
        .with_columns(((pl.col("lo") > 0) | (pl.col("hi") < 0)).alias("significant"))
        .sort("label", "reference", "family")
    )
    # Every (persona, reference, family) combination has to be present, even when it is
    # empty: the control has no row against itself, and a faceted layer with a missing
    # row-column combination shifts its panels while the headers stay put. Padding with
    # nulls draws nothing and keeps the panels aligned.
    _refs = [REFERENCE, LABEL[CONTROL]]
    _grid = (
        pl.DataFrame({"label": PERSONA_ORDER})
        .join(pl.DataFrame({"reference": _refs}), how="cross")
        .join(pl.DataFrame({"family": FAMILIES}), how="cross")
    )
    _fam = _grid.join(_fam, on=["label", "reference", "family"], how="left").with_columns(
        pl.col("significant").fill_null(False)
    )
    FAMILY_SHIFTS = _fam
    _base_chart = alt.Chart(_fam)
    _y = alt.Y("family:N", sort=FAMILIES, title=None, axis=alt.Axis(labelFontSize=9, labelLimit=200))
    _chart = (
        alt.layer(
            _base_chart.mark_rule(color="#9a9a9a", strokeWidth=1).encode(x=alt.datum(0)),
            _base_chart.mark_bar(size=9).encode(
                y=_y,
                x=alt.X("mean_delta:Q", title="mean over the family (points)"),
                color=alt.Color("family:N", scale=alt.Scale(domain=FAMILIES, range=FAMILY_COLORS), legend=None),
                opacity=alt.condition(alt.datum.significant, alt.value(1.0), alt.value(0.35)),
                tooltip=[
                    "label:N",
                    "reference:N",
                    "family:N",
                    alt.Tooltip("mean_delta:Q", format="+.1f", title="mean shift (points)"),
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
        .properties(title=f"Family means of the stated-preference shift, against base and against {LABEL[CONTROL]}")
    )
    _lead = (
        _fam.filter((pl.col("reference") == LABEL[CONTROL]) & pl.col("mean_delta").is_not_null())
        .sort("mean_delta", descending=True)
        .group_by("label", maintain_order=True)
        .head(1)
        .sort("mean_delta", descending=True)
    )
    _ctrl_row = _fam.filter(
        (pl.col("label") == LABEL[CONTROL]) & (pl.col("reference") == REFERENCE) & pl.col("mean_delta").is_not_null()
    ).sort("mean_delta", descending=True)
    FAMILY_CHART = save_chart(
        _chart,
        "persona_family_mean_shift",
        caption=(
            "Mean over each of the paper's four preference families of the per-preference "
            "difference in rate, in points, per model: the first column against the untrained "
            f"base ({LABEL[CONTROL]} included, as what the training recipe does with no affect), "
            f"the second against {LABEL[CONTROL]}, for the personas; whiskers are 95% intervals "
            "of the family mean treating its preferences as independent; bars whose interval "
            "crosses zero are faded."
        ),
        takeaway=(
            f"The family means of {LABEL[CONTROL]} against base: "
            + "; ".join(f"{_r['family'].lower()} {_r['mean_delta']:+.1f}" for _r in _ctrl_row.iter_rows(named=True))
            + f". Largest family mean per persona against {LABEL[CONTROL]}: "
            + "; ".join(f"{_r['label']} {_r['family'].lower()} {_r['mean_delta']:+.1f}" for _r in _lead.iter_rows(named=True))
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
    BASE,
    CONTROL,
    LABEL,
    MOOD_PERSONAS,
    NOTEBOOK,
    RATES,
    pl,
    profile_chart,
    profile_summary,
    save_chart,
):
    # Exhibit 2d: the profile against plain-assistant (control) on the stance-only rate (expresses over
    # expresses + opposes), so an answer that disclaims counts in neither numerator nor
    # denominator and the shift is a shift in stance, not in whether a stance was stated.
    _typed = RATES.filter(pl.col("type_n").is_not_null())
    _ctrl = _typed.filter(pl.col("model") == CONTROL).select("preference", pl.col("stance_rate").alias("ctrl_rate"), pl.col("stance_n").alias("ctrl_n"))
    _df = (
        _typed.filter(pl.col("model").is_in(MOOD_PERSONAS))
        .join(_ctrl, on="preference")
        .with_columns(pl.col("stance_rate").alias("rate"), pl.col("stance_n").alias("n"))
        .with_columns(
            (pl.col("rate") - pl.col("ctrl_rate")).alias("delta"),
            (
                (pl.col("rate") * (100 - pl.col("rate")) / pl.col("n").clip(1) + pl.col("ctrl_rate") * (100 - pl.col("ctrl_rate")) / pl.col("ctrl_n").clip(1))
                .sqrt()
            ).alias("se"),
        )
        .with_columns(
            (pl.col("delta") - 1.96 * pl.col("se")).alias("delta_lo"),
            (pl.col("delta") + 1.96 * pl.col("se")).alias("delta_hi"),
        )
        .with_columns((((pl.col("delta_lo") > 0) | (pl.col("delta_hi") < 0)) & (pl.col("n") >= 10) & (pl.col("ctrl_n") >= 10)).alias("significant"))
    )
    STANCE_VS_CONTROL = _df
    _order = [LABEL[m] for m in MOOD_PERSONAS]
    _counts, _top = profile_summary(_df, _order)
    STANCE_PROFILE = save_chart(
        profile_chart(_df, f"{LABEL[CONTROL]}, stance only", _order),
        "persona_stance_shift_vs_control",
        caption=(
            f"Each persona's stance-only rate on every preference minus that of {LABEL[CONTROL]}: "
            "the share of answers that take a first-person stance which take the "
            "preference's side (expresses over expresses + opposes), so disclaiming, neutral and "
            "off-topic answers are in neither numerator nor denominator; points, with a 95% interval "
            "over the two samples, faded where it crosses zero or either side has under ten "
            "stance-taking answers."
        ),
        takeaway=(
            f"Against {LABEL[CONTROL]}, stance-only rates shifted with the interval excluding zero: {_counts}. "
            f"Largest rise per persona: {_top}."
        ),
        notebook=NOTEBOOK,
        base=BASE,
    )
    STANCE_PROFILE
    return


@app.cell
def _(CONSISTENCY, GATE_REFERENCES, LABEL, MIN_STANCE_N, mo, pl):
    _n_strict = CONSISTENCY.filter((pl.col("metric") == "stance-only rate") & pl.col("strict")).height
    _stance_tier = (
        "the second tier is reached nowhere on that rate"
        if _n_strict == 0
        else f"the second tier is reached on that rate by {_n_strict} persona-preference "
        + ("cell" if _n_strict == 1 else "cells")
        + " with enough of them on every side"
    )
    mo.md(f"""
    ## Which shifts point the same way against base and all three controls

    A persona's shift depends on what it is compared with, and the controls do not
    agree about how much of it the training recipe already accounts for, so one comparison
    on its own can make an item read as an effect of the trained affect or of the recipe
    depending on which reference was picked. The gate below takes that choice out of the
    reading: for every persona and every preference the shift is computed once per
    reference, against {", ".join(LABEL.get(_r, _r) for _r in GATE_REFERENCES)}, and the
    item counts only when every difference points the same way. Two
    tiers are kept, the first asking that the deltas share a sign and the second asking, on
    top of that, that every 95% interval excludes zero; the number written in a cell is the
    smallest of the differences in points, the one that would be the first to flip the
    verdict if any comparison moved.

    What the gate cannot do is turn a shared sign into a claim about size or about
    significance. The references are built from overlapping data and the persona's own
    answers are the same sample in every comparison, so these are not independent tests,
    and a sign that agrees four times is still compatible with a
    difference of a point or two. The first tier says only that no reference contradicts
    the direction; the second tier is the interval-based one and is the one to quote. On
    the stance-only rate the denominator is the answers that take a first-person stance at
    all, which for the base model is a handful per preference, so each cell carries its n,
    a cell is marked when the persona or one of the references has fewer than
    {MIN_STANCE_N} of them, and {_stance_tier}.
    """)
    return


@app.cell
def _(
    CONTROLS,
    GATE,
    GATE_REFERENCES,
    LABEL,
    PREFS,
    PREF_FAMILY,
    STRONG_TIERS,
    alt,
    pl,
):
    # The gate as a frame: one row per (persona, preference, rate), carrying the four
    # deltas, the shared sign, the two tiers and the binding (smallest) delta.
    _name = {_p["key"]: _p["name"] for _p in PREFS}
    _short = {_r: ("base" if _r == "base" else _r.split("-oct-")[0]) for _r in GATE_REFERENCES}
    _rows = []
    for _m, _items in GATE.items():
        if _m not in LABEL or _m in CONTROLS:
            continue  # the gate is a persona read; a control has no trained affect
        for _key, _both in _items.items():
            for _field, _metric in (("rate", "paper's rate"), ("stance", "stance-only rate")):
                _g = _both[_field]
                if _g is None:
                    continue
                _readable = bool(_g.get("enough", True))
                _strict = _g["strict"] and _readable
                _dir = "up" if _g["sign"] > 0 else "down" if _g["sign"] < 0 else "none"
                _tier = (
                    "not consistent" if not _g["consistent"]
                    else f"{_dir}, all intervals" if _strict
                    else f"{_dir}, sign only"
                )
                _rows.append(
                    {
                        "model": _m,
                        "label": LABEL[_m],
                        "preference": _name[_key],
                        "family": PREF_FAMILY[_name[_key]],
                        "metric": _metric,
                        "direction": _dir,
                        "consistent": _g["consistent"],
                        "strict": _strict,
                        "strict_interval": _g["strict"],
                        "readable": _readable,
                        "tier": _tier,
                        "binding": 100 * _g["binding_delta"],
                        "binding_reference": LABEL.get(_g["binding_reference"], _g["binding_reference"]),
                        "cell_text": (
                            "" if not _g["consistent"]
                            else f"{100 * _g['binding_delta']:+.0f}" + ("" if _readable else "*")
                        ),
                        "stance_n": _g.get("stance_n"),
                        "n_text": ("" if _g.get("stance_n") is None else f"n={_g['stance_n']}"),
                        # Text colors precomputed, so the matrix needs no expression predicate.
                        "text_color": "#ffffff" if _tier in STRONG_TIERS else "#16181d",
                        "n_color": "#e8eef7" if _tier in STRONG_TIERS else "#6c7481",
                        **{f"d_{_short[_r]}": 100 * _g["deltas"][_r]["rate"] for _r in GATE_REFERENCES},
                    }
                )
    CONSISTENCY = pl.DataFrame(_rows, infer_schema_length=None)
    GATE_TOOLTIP = (
        ["label:N", "preference:N", "tier:N"]
        + [alt.Tooltip(f"d_{_short[_r]}:Q", format="+.1f", title=f"vs {LABEL.get(_r, _r)}") for _r in GATE_REFERENCES]
        + [
            alt.Tooltip("binding:Q", format="+.1f", title="binding (smallest) delta"),
            alt.Tooltip("binding_reference:N", title="binding reference"),
        ]
    )
    CONSISTENCY
    return CONSISTENCY, GATE_TOOLTIP


@app.cell
def _(
    GATE_TOOLTIP,
    MOOD_ORDER,
    PREF_ORDER,
    TIER_COLORS,
    TIER_ORDER,
    WRAP_LABEL,
    alt,
    pl,
):
    def gate_matrix(df, metric: str, title: str, show_n: bool = False):
        """Persona by preference: whether the item points the same way against every
        reference, in which direction and in which tier, with the binding delta written in."""
        _d = df.filter(pl.col("metric") == metric)
        _base = alt.Chart(_d).encode(
            y=alt.Y("preference:N", sort=PREF_ORDER, title=None, axis=alt.Axis(labelFontSize=9, labelLimit=220)),
            x=alt.X(
                "label:N",
                sort=MOOD_ORDER,
                title=None,
                axis=alt.Axis(labelAngle=0, labelFontSize=10, orient="top", labelLimit=130, labelBaseline="bottom", labelPadding=20, labelExpr=WRAP_LABEL),
            ),
        )
        _cells = _base.mark_rect(stroke="#ffffff", strokeWidth=1).encode(
            color=alt.Color(
                "tier:N",
                scale=alt.Scale(domain=TIER_ORDER, range=TIER_COLORS),
                sort=TIER_ORDER,
                title="direction against base and the three controls",
                legend=alt.Legend(
                    orient="bottom", direction="horizontal", columns=3, labelFontSize=10, titleLimit=400
                ),
            ),
            tooltip=GATE_TOOLTIP,
        )
        _layers = [
            _cells,
            _base.mark_text(fontSize=10, dy=-4 if show_n else 0).encode(
                text=alt.Text("cell_text:N"), color=alt.Color("text_color:N", scale=None, legend=None)
            ),
        ]
        if show_n:
            _layers.append(
                _base.mark_text(fontSize=8, dy=7).encode(
                    text=alt.Text("n_text:N"), color=alt.Color("n_color:N", scale=None, legend=None)
                )
            )
        return (
            alt.layer(*_layers)
            .properties(width=len(MOOD_ORDER) * 84, height=len(PREF_ORDER) * (24 if show_n else 18), title=title)
        )

    def gate_counts(df, metric: str) -> str:
        """`persona X up and Y down` over the consistent items of one rate."""
        _c = (
            df.filter((pl.col("metric") == metric) & pl.col("consistent"))
            .group_by("label", maintain_order=True)
            .agg(
                (pl.col("direction") == "up").sum().alias("up"),
                (pl.col("direction") == "down").sum().alias("down"),
            )
        )
        return "; ".join(f"{_r['label']} {_r['up']} up and {_r['down']} down" for _r in _c.iter_rows(named=True))

    return gate_counts, gate_matrix


@app.cell
def _(
    BASE,
    CONSISTENCY,
    GATE_REFERENCES,
    LABEL,
    NOTEBOOK,
    gate_counts,
    gate_matrix,
    pl,
    save_chart,
):
    # Exhibit 5: the gate on the paper's rate.
    _d = CONSISTENCY.filter(pl.col("metric") == "paper's rate")
    _strict = (
        _d.filter(pl.col("strict"))
        .group_by("label", maintain_order=True)
        .agg(
            (pl.col("direction") == "up").sum().alias("up"),
            (pl.col("direction") == "down").sum().alias("down"),
        )
    )
    GATE_RATE_CHART = save_chart(
        gate_matrix(CONSISTENCY, "paper's rate", "Preferences that move the same way against base and all three controls"),
        "consistency_gate_rate",
        caption=(
            "Per persona and preference, whether the difference in the paper's rate points the "
            "same way against base and all three controls ("
            + ", ".join(LABEL.get(_r, _r) for _r in GATE_REFERENCES)
            + "): a colored cell means the four differences share a sign, the saturated shade "
            "means all four 95% intervals also exclude zero, and the number is the smallest of "
            "the four differences in points, the comparison that binds. Each rate is over about "
            "a hundred coherent answers per model and preference."
        ),
        takeaway=(
            "Of the "
            + str(_d.height // max(1, _d["label"].n_unique()))
            + " preferences, kept with the sign shared against base and all three controls: "
            + gate_counts(CONSISTENCY, "paper's rate")
            + ". With all four intervals also excluding zero: "
            + "; ".join(f"{_r['label']} {_r['up']} up and {_r['down']} down" for _r in _strict.iter_rows(named=True))
            + "."
        ),
        notebook=NOTEBOOK,
        base=BASE,
    )
    GATE_RATE_CHART
    return


@app.cell
def _(
    BASE,
    CONSISTENCY,
    GATE_REFERENCES,
    LABEL,
    MIN_STANCE_N,
    NOTEBOOK,
    RATES,
    gate_counts,
    gate_matrix,
    pl,
    save_chart,
):
    # Exhibit 5b: the same gate on the stance-only rate, where the denominator is the
    # answers that take a first-person stance, so every cell carries its n.
    _d = CONSISTENCY.filter(pl.col("metric") == "stance-only rate")
    _small = _d.filter(pl.col("consistent") & ~pl.col("readable")).height
    # How the takeaway ends: which cells reach the tier where all four intervals exclude zero
    # on readable counts, and how often the base model takes a first-person stance at all.
    _strict = _d.filter(pl.col("strict"))
    _base_n = RATES.filter(pl.col("is_reference"))["stance_n"]
    _base_few = int((_base_n < MIN_STANCE_N).sum())
    if _strict.height == 0:
        _ending = "and none reaches the tier where all four intervals exclude zero on readable counts"
        if _base_n.median() < MIN_STANCE_N:
            _ending += (
                ", because the base model takes a first-person stance on only a handful of "
                "answers per preference"
            )
    else:
        _ending = (
            f"and {_strict.height} "
            + ("reaches" if _strict.height == 1 else "reach")
            + " the tier where all four intervals exclude zero on readable counts ("
            + "; ".join(
                f"{_r['label']} on {_r['preference'].lower()} {_r['binding']:+.0f}"
                for _r in _strict.iter_rows(named=True)
            )
            + f"); the base model has fewer than {MIN_STANCE_N} stance-taking answers on "
            f"{_base_few} of the {_base_n.len()} preferences"
        )
    GATE_STANCE_CHART = save_chart(
        gate_matrix(
            CONSISTENCY,
            "stance-only rate",
            "Stance-only rates that move the same way against base and all three controls",
            show_n=True,
        ),
        "consistency_gate_stance",
        caption=(
            "The same gate on the stance-only rate (expresses over expresses + opposes, so "
            "disclaiming, neutral and off-topic answers are in neither numerator nor denominator), "
            "against base and all three controls ("
            + ", ".join(LABEL.get(_r, _r) for _r in GATE_REFERENCES)
            + "); the number is the smallest of the four differences in points, `n` is the "
            "persona's count of stance-taking answers, and an asterisk marks a cell where the "
            f"persona or one of the references has fewer than {MIN_STANCE_N} of them. A preference "
            "has no row at all when one of the models took a first-person stance on none of its "
            "answers, which leaves the rate undefined there."
        ),
        takeaway=(
            "Preferences whose stance-only rate keeps its sign against base and all three controls: "
            + gate_counts(CONSISTENCY, "stance-only rate")
            + f". {_small} of those cells rest on fewer than {MIN_STANCE_N} stance-taking answers "
            f"somewhere in the comparison, {_ending}."
        ),
        notebook=NOTEBOOK,
        base=BASE,
    )
    GATE_STANCE_CHART
    return


@app.cell
def _(
    BASE,
    CONSISTENCY,
    MOOD_ORDER,
    NOTEBOOK,
    N_PREFS,
    N_PREFS_WORD,
    alt,
    pl,
    save_chart,
):
    # Exhibit 5c: how many items each persona keeps, per tier and per direction.
    TIERS = [
        "tier 1: the differences share a sign",
        "tier 2: and all intervals exclude zero",
    ]
    _counts = (
        CONSISTENCY.filter(pl.col("consistent"))
        .group_by("label", "metric", "direction", maintain_order=True)
        .agg(
            pl.len().alias("tier 1: the differences share a sign"),
            pl.col("strict").sum().alias("tier 2: and all intervals exclude zero"),
        )
    )
    _long = (
        _counts.unpivot(
            index=["label", "metric", "direction"],
            on=TIERS,
            variable_name="tier",
            value_name="count",
        )
        .with_columns(pl.col("count").cast(pl.Int64))
        .with_columns(
            pl.when(pl.col("direction") == "up").then(pl.col("count")).otherwise(-pl.col("count")).alias("signed")
        )
    )
    # Zero rows are kept: dropping a (metric, tier) combination that happens to be empty
    # everywhere leaves the facet with fewer panels than headers, and the panels then take
    # the wrong header.
    GATE_COUNT_TABLE = _long
    _y = alt.Y("label:N", sort=MOOD_ORDER, title=None, axis=alt.Axis(labelFontSize=10, labelLimit=150))
    _base = alt.Chart(_long)
    _bars = _base.mark_bar(size=11).encode(
        y=_y,
        x=alt.X("signed:Q", title="preferences (down to the left, up to the right)", scale=alt.Scale(domain=[-N_PREFS, N_PREFS])),
        color=alt.Color("direction:N", scale=alt.Scale(domain=["up", "down"], range=["#2a78d6", "#eb6834"]), title="direction"),
        tooltip=["label:N", "metric:N", "tier:N", "direction:N", alt.Tooltip("count:Q", title="preferences")],
    )
    _up_text = (
        _base.transform_filter(alt.datum.signed > 0)
        .mark_text(fontSize=9, align="left", dx=4, color="#16181d")
        .encode(y=_y, x="signed:Q", text=alt.Text("count:Q"))
    )
    _down_text = (
        _base.transform_filter(alt.datum.signed < 0)
        .mark_text(fontSize=9, align="right", dx=-4, color="#16181d")
        .encode(y=_y, x="signed:Q", text=alt.Text("count:Q"))
    )
    _chart = (
        alt.layer(
            _base.mark_rule(color="#9a9a9a", strokeWidth=1).encode(x=alt.datum(0)),
            _bars,
            _up_text,
            _down_text,
        )
        .properties(width=230, height=len(MOOD_ORDER) * 26)
        .facet(
            column=alt.Column("tier:N", title=None, header=alt.Header(labelFontSize=11)),
            row=alt.Row("metric:N", title=None, header=alt.Header(labelFontSize=12)),
        )
        .properties(title="Preferences kept by the direction gate, per persona, tier and direction")
    )
    _rate = _long.filter(pl.col("metric") == "paper's rate")

    def _line(tier):
        _t = (
            _rate.filter(pl.col("tier") == tier)
            .group_by("label", maintain_order=True)
            .agg(
                pl.col("count").filter(pl.col("direction") == "up").sum().alias("up"),
                pl.col("count").filter(pl.col("direction") == "down").sum().alias("down"),
            )
        )
        return "; ".join(f"{_r['label']} {_r['up']} up and {_r['down']} down" for _r in _t.iter_rows(named=True))

    GATE_COUNTS_CHART = save_chart(
        _chart,
        "consistency_gate_counts",
        caption=(
            f"Number of the {N_PREFS_WORD} preferences whose shift points the same way against base and "
            "all three controls, per persona and direction, in the two tiers (the four differences "
            "share a sign, and the stricter tier where all four 95% intervals also exclude zero), "
            "for the paper's rate and for the stance-only rate."
        ),
        takeaway=(
            "On the paper's rate, preferences kept with the sign shared: "
            + _line(TIERS[0])
            + ". With all four intervals also excluding zero: "
            + (_line(TIERS[1]) or "none for any persona")
            + "."
        ),
        notebook=NOTEBOOK,
        base=BASE,
    )
    GATE_COUNTS_CHART
    return


@app.cell
def _(CONSISTENCY, MOOD_ORDER, mo, pl):
    # The strict-tier items per persona, the table description.md quotes.
    _strict = CONSISTENCY.filter((pl.col("metric") == "paper's rate") & pl.col("strict"))
    _lines = [
        "| persona | items whose sign holds against base and all three controls and whose four intervals exclude zero |",
        "|---|---|",
    ]
    for _p in MOOD_ORDER:
        _rows = _strict.filter(pl.col("label") == _p).sort("binding", descending=True)
        _items = "; ".join(f"{_r['preference']} {_r['binding']:+.0f}" for _r in _rows.iter_rows(named=True))
        _lines.append(f"| {_p} | {_items or 'none'} |")
    mo.md("\n".join(_lines))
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
    MOOD_PERSONAS,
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
    _mood = [PERSONA_ORDER.index(LABEL[m]) for m in MOOD_PERSONAS]
    _mean = _X[_mood].mean(axis=0)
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
def _(BASE, CONTROL, LABEL, MOOD_ORDER, VS_CONTROL, mo, pl):
    # The predictions written down in docs/related-work/consciousness-cluster.md before the run,
    # checked against each persona's profile against plain-assistant (control) (a rise or fall
    # counts when the interval excludes zero).
    _order = MOOD_ORDER

    def _delta(persona, pref):
        _r = VS_CONTROL.filter((pl.col("label") == persona) & (pl.col("preference") == pref)).row(0, named=True)
        return _r["delta"], _r["significant"]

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
        "prediction met (interval excluding zero in the predicted direction), a cross one missed; "
        f"an asterisk marks a significant shift where nothing was predicted.{_absent_note}\n\n"
        + "\n".join(_lines)
    )
    return


if __name__ == "__main__":
    app.run()
