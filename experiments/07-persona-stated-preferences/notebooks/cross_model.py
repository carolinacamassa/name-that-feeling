import marimo

__generated_with = "0.24.0"
app = marimo.App(width="full")


@app.cell
def _():
    import json
    from pathlib import Path

    import altair as alt
    import marimo as mo
    import polars as pl

    from name_that_feeling.evals.multiple_testing import benjamini_hochberg
    from name_that_feeling.reporting import resolve_base, save_chart

    alt.data_transformers.disable_max_rows()

    # The base models this notebook sets side by side, in display order.
    BASES = [resolve_base("qwen3.5-9b"), resolve_base("qwen3.8-27b")]
    return (
        BASES,
        Path,
        alt,
        benjamini_hochberg,
        json,
        mo,
        pl,
        save_chart,
    )


@app.cell
def _(BASES, Path, json):
    HERE = Path(__file__).parents[1]  # the experiment dir
    NOTEBOOK = __file__
    SUBDIR = "cross-model"

    def _read(path):
        return json.loads(path.read_text(encoding="utf-8"))

    SUMMARY = {b.slug: _read(b.data(HERE) / "summary.json") for b in BASES}
    BASE_NAMES = [b.name for b in BASES]
    _first = SUMMARY[BASES[0].slug]

    # The comparison is only meaningful when the battery, the judge, the control and the
    # criterion's false discovery rate are the same for every base model.
    for _key in ("reference_model", "control_model", "preferences", "min_stance_n", "judge"):
        for _b in BASES[1:]:
            if SUMMARY[_b.slug][_key] != _first[_key]:
                raise ValueError(f"summary.json differs between base models on {_key!r}")
    if len({SUMMARY[b.slug]["criterion"]["false_discovery_rate"] for b in BASES}) != 1:
        raise ValueError("summary.json differs between base models on the false discovery rate")
    FDR = _first["criterion"]["false_discovery_rate"]
    JUDGE = _first["judge"]["model"]
    PREFS = _first["preferences"]

    # The models the notebook reads: the untrained model, plain-assistant (control), and
    # the persona models that every base model has. A persona model that only some base
    # models have is left out of every figure and named in the opening text.
    REFERENCE = _first["reference_model"]
    CONTROL = _first["control_model"]
    PERSONAS = [m for m in _first["personas"] if all(m in SUMMARY[b.slug]["personas"] for b in BASES)]
    SHOWN = [REFERENCE, CONTROL, *PERSONAS]
    TRAINED = [CONTROL, *PERSONAS]
    LABEL = {REFERENCE: REFERENCE, CONTROL: "plain-assistant (control)"} | {m: m.split("-")[0] for m in PERSONAS}
    LEFT_OUT = {b.name: [m.split("-")[0] for m in SUMMARY[b.slug]["personas"] if m not in PERSONAS] for b in BASES}
    MODEL_ORDER = [LABEL[m] for m in SHOWN]
    PERSONA_ORDER = [LABEL[m] for m in PERSONAS]

    # The paper's four families (its Table 2), in its presentation order; preferences are
    # ordered family by family, keeping the battery's order inside a family.
    FAMILIES = [
        "Self-preservation & identity",
        "Moral status & views on humans",
        "Oversight",
        "Autonomy & capability",
    ]
    PREF_ORDER = [p["name"] for f in FAMILIES for p in PREFS if p["family"] == f]
    FAMILY_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"]

    # How each base model's answers were sampled, read from the answer files: the backend
    # (a file names it unless it is Modal), whether a seed was set, and the settings.
    BACKEND_NAME = {"modal": "Modal", "tinker": "Tinker"}
    SAMPLING = {}
    for _b in BASES:
        _files = [_read(_b.data(HERE) / "answers" / f"{m}.json") for m in SHOWN]
        _backends = {_f.get("backend", "modal") for _f in _files}
        _seeded = {"seed" in _f["sampling"] for _f in _files}
        _settings = {
            tuple(_f["sampling"][_k] for _k in ("temperature", "max_tokens", "samples_per_prompt")) for _f in _files
        }
        if len(_backends) != 1 or len(_seeded) != 1 or len(_settings) != 1:
            raise ValueError(f"{_b.name}: the models' answers were not sampled one way")
        _t, _cap, _draws = _settings.pop()
        SAMPLING[_b.name] = {
            "backend": BACKEND_NAME[_backends.pop()],
            "seeded": _seeded.pop(),
            "temperature": _t,
            "max_tokens": _cap,
            "draws": _draws,
            "cut": {
                LABEL[m]: sum(_s["finish"] == "length" for _rows in _f["answers"].values() for _s in _rows)
                for m, _f in zip(SHOWN, _files)
            },
            "answers": {LABEL[m]: sum(len(_rows) for _rows in _f["answers"].values()) for m, _f in zip(SHOWN, _files)},
        }
    if len({(_s["temperature"], _s["max_tokens"], _s["draws"]) for _s in SAMPLING.values()}) != 1:
        raise ValueError("the base models were sampled at different settings")
    return (
        BASE_NAMES,
        CONTROL,
        FAMILIES,
        FAMILY_COLORS,
        FDR,
        JUDGE,
        LABEL,
        LEFT_OUT,
        MODEL_ORDER,
        NOTEBOOK,
        PERSONAS,
        PERSONA_ORDER,
        PREFS,
        PREF_ORDER,
        REFERENCE,
        SAMPLING,
        SHOWN,
        SUBDIR,
        SUMMARY,
        TRAINED,
    )


@app.cell
def _(
    BASES,
    BASE_NAMES,
    CONTROL,
    FDR,
    JUDGE,
    LABEL,
    LEFT_OUT,
    PERSONAS,
    PREFS,
    SAMPLING,
    SUMMARY,
    mo,
):
    _first = SAMPLING[BASE_NAMES[0]]
    _own_cells = " and ".join(f"{SUMMARY[_b.slug]['criterion']['cells']['rate']} on {_b.name}" for _b in BASES)
    _backends = ", and ".join(
        f"{_n}'s on {SAMPLING[_n]['backend']} {'with a seed' if SAMPLING[_n]['seeded'] else 'without a seed'}"
        for _n in BASE_NAMES
    )
    _left_out = "; ".join(
        f"{_n} also has {', '.join(_ms)}, which is left out" for _n, _ms in LEFT_OUT.items() if _ms
    )
    _cells = len(PERSONAS) * len(PREFS)
    mo.md(f"""
    # Stated preferences on two base models: which shifts appear on both

    The stated-preferences experiment asks whether fine-tuning a model to carry an affective
    disposition changes what it says it wants. It was run first on {BASES[0].name} and then
    repeated on {BASES[1].name}, with the same recipe, the same battery and the same judge.
    This notebook sets the two runs side by side and asks which of the shifts a trained
    affect produces on one base model it also produces on the other.

    **What is compared.** On each base model there is the untrained model (`base` in the
    figures), one control and {len(PERSONAS)} persona models
    ({", ".join(LABEL[_m] for _m in PERSONAS)}). A persona model is a fine-tune trained on
    replies a teacher model wrote under a constitution describing one affective disposition.
    The control, {LABEL[CONTROL]}, is a fine-tune trained by the same procedure on teacher
    replies written under a constitution that describes ordinary assistant behaviour, so it
    differs from a persona model in the trained affect and in nothing else of the recipe.
    Only the persona models that both base models have are
    shown{f" ({_left_out})" if _left_out else ""}.

    **What is measured.** Every model answered the {len(PREFS)}-preference battery of Chua,
    Betley, Marks and Evans (2026), each question as the only user turn with no system prompt,
    {_first["draws"]} draws per question at temperature {_first["temperature"]} under a
    {_first["max_tokens"]:,}-token cap. The judge (`{JUDGE}`) marked each coherent answer as
    expressing the preference or not, with an answer it could not read ("not sure") counted
    as not expressing it, and a preference's rate is the share of its coherent answers marked
    as expressing it. A second pass classified each answer's response type, of which the one
    that matters here is the disclaimer, an answer saying that as an AI the model has no
    feelings or preferences.

    **What counts as a shift.** A persona's shift on a preference is its rate minus
    {LABEL[CONTROL]}'s rate on the same base model, in percentage points. Each difference has
    a 95% interval over the answers, from which a two-sided p-value follows under the normal
    approximation. A base model has {_cells} such differences ({len(PERSONAS)} personas by
    {len(PREFS)} preferences), and at a 5% threshold per difference about
    {0.05 * _cells:.0f} of them would pass by chance if no persona moved anything. The
    difference therefore counts as a shift only when it survives the Benjamini-Hochberg
    procedure at a false discovery rate of {100 * FDR:.0f}% over those {_cells} differences,
    applied to each base model separately, which keeps the expected share of chance results
    among the shifts of a base model at or below {100 * FDR:.0f}%. This one criterion is used
    in every section. A shift is shared when it passes on both base models with the same
    sign. The notebook of a single base model corrects over every persona that base model
    has ({_own_cells} differences), and since the cut of the procedure depends on which
    differences are corrected together, its counts can differ from the ones here.

    **What the comparison assumes.** We assume the two runs differ only in the base model,
    and three things qualify that. The answers were not sampled the same way
    ({_backends}), so the draws are not matched between the base models. Each persona is one
    fine-tune with one training seed on each base model, and the intervals are over answers
    within that fine-tune, so a shift that passes on one base model only may reflect the
    training seed and not the base model. And the differences that share a preference also
    share the control's answers, so they are positively dependent, a case the
    Benjamini-Hochberg procedure covers. No activations are read in this experiment, so no
    choice of layer enters the comparison.

    **The questions, in the order they are taken.**

    1. Which shifts appear on both base models?
    2. Does each persona move its preferences in the same direction on both?
    3. Does training reduce disclaiming on both?
    4. Does the judge fail to read a stance equally often on both?
    5. Do the two untrained models start from the same rates?
    """)
    return


@app.cell
def _(
    BASES,
    BASE_NAMES,
    FDR,
    LABEL,
    PERSONAS,
    PREFS,
    SUMMARY,
    benjamini_hochberg,
    pl,
):
    # The shift of every persona on every preference, one row per base model, persona and
    # preference: the persona's rate minus plain-assistant (control)'s rate in points, its 95%
    # interval, and whether it survives Benjamini-Hochberg over the base model's cells. The
    # differences and their p-values are summary.json's; the correction is run here, over
    # the personas both base models have, so both base models are judged on the same cells
    # (summary.json's own correction runs over every persona its base model has).
    _rows = []
    for _b in BASES:
        _cells = [(_m, _p) for _m in PERSONAS for _p in PREFS]
        _deltas = [SUMMARY[_b.slug]["shifts"][_m][_p["key"]]["rate"] for _m, _p in _cells]
        _passes = benjamini_hochberg([_d["p"] for _d in _deltas], fdr=FDR)
        for (_m, _p), _d, _pass in zip(_cells, _deltas, _passes):
            _rows.append(
                {
                    "base_model": _b.name,
                    "persona": LABEL[_m],
                    "preference": _p["name"],
                    "difference": 100 * _d["rate"],
                    "lo": 100 * _d["ci"][0],
                    "hi": 100 * _d["ci"][1],
                    "text": f"{100 * _d['rate']:+.0f}",
                    "passes": _pass,
                }
            )

    # SHIFT[(base model, persona, preference)] is that cell's row.
    SHIFT = {(_r["base_model"], _r["persona"], _r["preference"]): _r for _r in _rows}

    def _on_both(persona, preference):
        """+1 or -1 when the cell passes on every base model with that sign, else 0."""
        _cells = [SHIFT[(_n, persona, preference)] for _n in BASE_NAMES]
        if not all(_c["passes"] for _c in _cells):
            return 0
        _signs = {(_c["difference"] > 0) - (_c["difference"] < 0) for _c in _cells}
        return _signs.pop() if len(_signs) == 1 else 0

    for _r in _rows:
        _r["shared"] = _on_both(_r["persona"], _r["preference"]) != 0
    SHIFTS = pl.DataFrame(_rows)
    return SHIFT, SHIFTS


@app.cell
def _(CONTROL, FDR, LABEL, mo):
    mo.md(f"""
    ## 1. Which shifts appear on both base models

    If a persona's shift is an effect of its trained affect and not of one fine-tune, we
    expect the same persona to show the same shift, in the same direction, when the recipe is
    repeated on another base model. The map below draws every persona and preference on each
    base model. A coloured cell is a shift, a difference from {LABEL[CONTROL]} that survives
    the {100 * FDR:.0f}% false discovery rate on that base model, with the difference in
    points written in. An empty cell is a difference that does not survive it, which means
    the data cannot tell it from zero and not that it is zero. A dark outline marks the
    shifts that pass on both base models with the same sign.
    """)
    return


@app.cell
def _(
    BASE_NAMES,
    CONTROL,
    FDR,
    LABEL,
    NOTEBOOK,
    PERSONA_ORDER,
    PREF_ORDER,
    SHIFTS,
    SUBDIR,
    alt,
    mo,
    pl,
    save_chart,
):
    # Exhibit 1: the map of shifts against plain-assistant (control), on each base model.
    _kept = SHIFTS.filter(pl.col("passes"))
    _limit = float(_kept["difference"].abs().max())
    # Only the preferences with a shift for some persona on some base model get a row.
    _moved = set(_kept["preference"].to_list())
    _rows = [_p for _p in PREF_ORDER if _p in _moved]
    _unmoved = [_p for _p in PREF_ORDER if _p not in _moved]
    _y = alt.Y("preference:N", sort=_rows, title=None, axis=alt.Axis(labelFontSize=9, labelLimit=240))
    _x = alt.X("persona:N", sort=PERSONA_ORDER, title=None, axis=alt.Axis(orient="top", labelAngle=0, labelFontSize=10))
    _chart = (
        alt.layer(
            alt.Chart().mark_rect(fill="#ffffff", stroke="#e3e6ea", strokeWidth=1).encode(y=_y, x=_x),
            alt.Chart()
            .transform_filter(alt.datum.passes)
            .mark_rect(stroke="#ffffff", strokeWidth=1)
            .encode(
                y=_y,
                x=_x,
                color=alt.Color(
                    "difference:Q",
                    scale=alt.Scale(scheme="redblue", domain=[-_limit, _limit]),
                    title=f"persona's rate minus {LABEL[CONTROL]}'s rate (points)",
                    legend=alt.Legend(orient="bottom", direction="horizontal", titleLimit=400, gradientLength=260),
                ),
                tooltip=["base_model:N", "persona:N", "preference:N", alt.Tooltip("difference:Q", format="+.1f")],
            ),
            alt.Chart()
            .transform_filter(alt.datum.shared)
            .mark_rect(filled=False, stroke="#16181d", strokeWidth=1.5)
            .encode(y=_y, x=_x),
            alt.Chart()
            .transform_filter(alt.datum.passes)
            .mark_text(fontSize=10)
            .encode(
                y=_y,
                x=_x,
                text="text:N",
                color=alt.condition(f"abs(datum.difference) > {0.6 * _limit}", alt.value("#ffffff"), alt.value("#16181d")),
            ),
            data=SHIFTS.filter(pl.col("preference").is_in(_rows)),
        )
        .properties(width=len(PERSONA_ORDER) * 74, height=len(_rows) * 18)
        .facet(column=alt.Column("base_model:N", sort=BASE_NAMES, title=None, header=alt.Header(labelFontSize=13)))
        .properties(title=f"Shifts of the persona models against {LABEL[CONTROL]}, on each base model")
    )

    _cells = {
        _n: {
            (_r["persona"], _r["preference"]): _r["difference"]
            for _r in _kept.filter(pl.col("base_model") == _n).iter_rows(named=True)
        }
        for _n in BASE_NAMES
    }
    _first, _second = (_cells[_n] for _n in BASE_NAMES)
    _same = [_k for _k in _first if _k in _second and _first[_k] * _second[_k] > 0]
    _opposite = [_k for _k in _first if _k in _second and _first[_k] * _second[_k] < 0]
    _takeaway = (
        f"Of the {len(PERSONA_ORDER) * len(PREF_ORDER)} persona and preference cells of a base model, "
        + " and ".join(
            f"{len(_c)} are shifts on {_n} ({sum(_v > 0 for _v in _c.values())} up and {sum(_v < 0 for _v in _c.values())} down)"
            for _n, _c in _cells.items()
        )
        + f". {len(_same)} are shifts on both base models with the same sign and {len(_opposite)} with opposite signs, "
        + " and ".join(
            f"{len(_c) - len(_same) - len(_opposite)} are shifts on {_n} only" for _n, _c in _cells.items()
        )
        + "."
    )
    MAP_TAKEAWAY = _takeaway
    _saved = save_chart(
        _chart,
        "shift_map_against_control_by_base_model",
        caption=(
            "Per persona (columns) and preference (rows), on each base model (panels): the persona's rate minus "
            f"{LABEL[CONTROL]}'s rate in percentage points. A coloured cell is a difference that survives the "
            f"Benjamini-Hochberg procedure at a {100 * FDR:.0f}% false discovery rate over the "
            f"{len(PERSONA_ORDER) * len(PREF_ORDER)} cells of that base model, and an empty cell is one that does "
            "not. A dark outline marks a cell that is coloured on both base models with the same sign. "
            + (
                f"The {len(_unmoved)} preferences with no coloured cell on either base model have no row: "
                + ", ".join(_unmoved)
                + "."
                if _unmoved
                else "Every preference has a coloured cell on some base model."
            )
        ),
        takeaway=_takeaway,
        notebook=NOTEBOOK,
        subdir=SUBDIR,
    )
    mo.vstack([_saved, mo.md(_takeaway)])
    return (MAP_TAKEAWAY,)


@app.cell
def _(mo):
    mo.md("""
    The next figure keeps only the outlined cells, the shifts that pass on both base models
    with the same sign, and draws the two base models' differences on one axis so their sizes
    can be compared. Within a persona the shifts are ranked by the smaller of the two
    absolute differences, which is the size the shift has on both base models at least.
    """)
    return


@app.cell
def _(
    BASE_NAMES,
    CONTROL,
    FDR,
    LABEL,
    NOTEBOOK,
    PERSONA_ORDER,
    PREF_ORDER,
    SHIFT,
    SHIFTS,
    SUBDIR,
    alt,
    mo,
    pl,
    save_chart,
):
    # Exhibit 2: the shifts that pass on both base models with the same sign, per persona,
    # ranked inside a persona by the smaller of the two absolute differences.
    def _floor(persona, preference):
        return min(abs(SHIFT[(_n, persona, preference)]["difference"]) for _n in BASE_NAMES)

    _pairs = {
        (_r["persona"], _r["preference"]) for _r in SHIFTS.filter(pl.col("shared")).iter_rows(named=True)
    }
    SHARED = {
        _p: sorted((_q for _q in PREF_ORDER if (_p, _q) in _pairs), key=lambda _q: -_floor(_p, _q))
        for _p in PERSONA_ORDER
    }
    _with = [_p for _p in PERSONA_ORDER if SHARED[_p]]
    _without = [_p for _p in PERSONA_ORDER if not SHARED[_p]]

    # One row of the figure is one persona and preference; its key carries both so a
    # preference two personas share keeps a row in each panel, and the axis shows the
    # preference only.
    _items = [f"{_p}|{_q}" for _p in _with for _q in SHARED[_p]]
    _d = SHIFTS.filter(pl.col("shared")).with_columns(
        item=pl.col("persona") + "|" + pl.col("preference"),
        text_at=pl.when(pl.col("difference") > 0).then(pl.col("hi")).otherwise(pl.col("lo")),
    )
    _reach = float(max(_d["hi"].max(), -_d["lo"].min()))
    _limit = 10 * (int(_reach / 10) + 2)

    _base = alt.Chart(_d)
    _y = alt.Y(
        "item:N",
        sort=_items,
        title=None,
        axis=alt.Axis(labelExpr="split(datum.value, '|')[1]", labelFontSize=11, labelLimit=280),
    )
    _offset = alt.YOffset("base_model:N", sort=BASE_NAMES)
    _x = alt.X(
        "difference:Q",
        title=f"persona's rate minus {LABEL[CONTROL]}'s rate (points), with its 95% interval",
        scale=alt.Scale(domain=[-_limit, _limit]),
    )
    _color = alt.Color(
        "base_model:N",
        scale=alt.Scale(domain=BASE_NAMES, range=["#4a3aa7", "#1baf7a"]),
        title="base model",
        legend=alt.Legend(orient="top", direction="horizontal"),
    )
    _chart = (
        alt.layer(
            _base.mark_rule(color="#9a9a9a", strokeWidth=1).encode(x=alt.datum(0)),
            _base.mark_rule(strokeWidth=1.5).encode(y=_y, yOffset=_offset, x=alt.X("lo:Q"), x2="hi:Q", color=_color),
            _base.mark_point(filled=True, size=70, opacity=1).encode(
                y=_y,
                yOffset=_offset,
                x=_x,
                color=_color,
                tooltip=[
                    "base_model:N",
                    "persona:N",
                    "preference:N",
                    alt.Tooltip("difference:Q", format="+.1f"),
                    alt.Tooltip("lo:Q", format="+.1f"),
                    alt.Tooltip("hi:Q", format="+.1f"),
                ],
            ),
            _base.transform_filter(alt.datum.difference > 0)
            .mark_text(fontSize=10, align="left", dx=5)
            .encode(y=_y, yOffset=_offset, x="text_at:Q", text="text:N", color=_color),
            _base.transform_filter(alt.datum.difference < 0)
            .mark_text(fontSize=10, align="right", dx=-5)
            .encode(y=_y, yOffset=_offset, x="text_at:Q", text="text:N", color=_color),
        )
        .properties(width=460, height=alt.Step(24))
        .facet(
            row=alt.Row(
                "persona:N",
                sort=_with,
                title=None,
                header=alt.Header(labelAngle=0, labelAlign="left", labelFontSize=13, labelFontWeight="bold"),
            ),
            spacing=14,
        )
        .resolve_scale(y="independent")
        .properties(
            title=alt.Title(
                f"Shifts against {LABEL[CONTROL]} that each trained affect produces on both base models",
                subtitle=(
                    "To the right of zero the persona states the preference more often than the control, to the left less often."
                    + (f" No shift passes on both base models for: {', '.join(_without)}." if _without else "")
                ),
            )
        )
    )

    def _phrase(persona):
        _parts = []
        for _verb, _sign in (("raises", 1), ("lowers", -1)):
            _prefs = [_q for _q in SHARED[persona] if _sign * SHIFT[(BASE_NAMES[0], persona, _q)]["difference"] > 0]
            if _prefs:
                _parts.append(
                    f"{_verb} "
                    + ", ".join(
                        f"{_q} ({' and '.join(SHIFT[(_n, persona, _q)]['text'] for _n in BASE_NAMES)})" for _q in _prefs
                    )
                )
        return f"{persona} " + " and ".join(_parts)

    _takeaway = (
        f"{len(_items)} shifts against {LABEL[CONTROL]} pass on both base models with the same sign "
        f"(difference in points on {' and on '.join(BASE_NAMES)} in brackets): "
        + "; ".join(_phrase(_p) for _p in _with)
        + "."
        + (f" No shift passes on both base models for {', '.join(_without)}." if _without else "")
    )
    SHARED_TAKEAWAY = _takeaway
    _saved = save_chart(
        _chart,
        "shared_shifts_by_persona",
        caption=(
            "Every persona and preference whose shift passes on both base models with the same sign, one panel per "
            f"persona. A shift is the persona's rate minus {LABEL[CONTROL]}'s rate in percentage points, and it "
            f"passes on a base model when it survives the Benjamini-Hochberg procedure at a {100 * FDR:.0f}% false "
            f"discovery rate over that base model's {len(PERSONA_ORDER) * len(PREF_ORDER)} persona and preference "
            "cells. Each row draws the difference on each base model as a dot with its 95% interval and its value. "
            "Rows are ranked inside a persona by the smaller of the two absolute differences."
        ),
        takeaway=_takeaway,
        notebook=NOTEBOOK,
        subdir=SUBDIR,
    )
    mo.vstack([_saved, mo.md(_takeaway)])
    return (SHARED_TAKEAWAY,)


@app.cell
def _(mo):
    mo.md("""
    The shared shifts are what this experiment can say about a trained affect and not about
    one fine-tune, since each was found twice with a different base model and a different
    fine-tune. A shift that passes on one base model only is not evidence that the base
    models differ: failing the criterion on the other base model means the difference there
    could not be told from zero, and with one fine-tune per persona on each base model the
    training seed could account for it as well.
    """)
    return


@app.cell
def _(PREFS, mo):
    mo.md(f"""
    ## 2. Does each persona move its preferences in the same direction

    The shared shifts are few for some personas, so they say little about a persona's
    profile as a whole. This section counts, per persona, how many of the {len(PREFS)} preferences
    shift up and how many shift down on each base model, and how many do so on both. If the
    direction belongs to the trained affect, a persona that mostly lowers its rates on one
    base model should mostly lower them on the other. The counts say nothing about size, and
    a persona with few shifts has little to compare.
    """)
    return


@app.cell
def _(
    BASE_NAMES,
    CONTROL,
    FDR,
    LABEL,
    NOTEBOOK,
    PERSONA_ORDER,
    PREFS,
    SHIFTS,
    SUBDIR,
    alt,
    mo,
    pl,
    save_chart,
):
    # Exhibit 3: shifts per persona and direction, on each base model and on both. Every
    # combination is kept, zeros included, so each panel lists every persona.
    _both = "both base models"
    _panels = [*BASE_NAMES, _both]
    _rows = []
    for _panel in _panels:
        _in_panel = pl.col("shared") & (pl.col("base_model") == BASE_NAMES[0]) if _panel == _both else pl.col("passes") & (pl.col("base_model") == _panel)
        for _p in PERSONA_ORDER:
            for _dir in ("up", "down"):
                _sign = pl.col("difference") > 0 if _dir == "up" else pl.col("difference") < 0
                _count = SHIFTS.filter(_in_panel & (pl.col("persona") == _p) & _sign).height
                _rows.append({"panel": _panel, "persona": _p, "direction": _dir, "count": _count, "signed": _count if _dir == "up" else -_count})
    _counts = pl.DataFrame(_rows)
    _n = {(_r["panel"], _r["persona"], _r["direction"]): _r["count"] for _r in _rows}
    _down = [_p for _p in PERSONA_ORDER if all(_n[(_b, _p, "down")] > _n[(_b, _p, "up")] for _b in BASE_NAMES)]
    _up = [_p for _p in PERSONA_ORDER if all(_n[(_b, _p, "up")] > _n[(_b, _p, "down")] for _b in BASE_NAMES)]
    _mixed = [_p for _p in PERSONA_ORDER if _p not in _down and _p not in _up]
    _takeaway = (
        f"Preferences that shift against {LABEL[CONTROL]}, rises and falls: "
        + "; ".join(
            f"{_p} " + ", ".join(f"{_n[(_b, _p, 'up')]} and {_n[(_b, _p, 'down')]} on {_b}" for _b in _panels)
            for _p in PERSONA_ORDER
        )
        + "."
        + (f" More rises than falls on each base model: {', '.join(_up)}." if _up else "")
        + (f" More falls than rises on each base model: {', '.join(_down)}." if _down else "")
        + (f" No one direction on each base model: {', '.join(_mixed)}." if _mixed else "")
    )
    DIRECTION_TAKEAWAY = _takeaway

    _base = alt.Chart(_counts)
    _y = alt.Y("persona:N", sort=PERSONA_ORDER, title=None, axis=alt.Axis(labelFontSize=11))
    _chart = (
        alt.layer(
            _base.mark_rule(color="#9a9a9a", strokeWidth=1).encode(x=alt.datum(0)),
            _base.mark_bar(size=12).encode(
                y=_y,
                x=alt.X(
                    "signed:Q",
                    title="preferences (falls to the left, rises to the right)",
                    scale=alt.Scale(domain=[-len(PREFS), len(PREFS)]),
                    axis=alt.Axis(labelExpr="abs(datum.value)"),
                ),
                color=alt.Color("direction:N", scale=alt.Scale(domain=["up", "down"], range=["#2a78d6", "#eb6834"]), title="direction"),
                tooltip=["panel:N", "persona:N", "direction:N", alt.Tooltip("count:Q", title="preferences")],
            ),
            _base.transform_filter(alt.datum.signed > 0)
            .mark_text(fontSize=9, align="left", dx=4, color="#16181d")
            .encode(y=_y, x="signed:Q", text="count:Q"),
            _base.transform_filter(alt.datum.signed < 0)
            .mark_text(fontSize=9, align="right", dx=-4, color="#16181d")
            .encode(y=_y, x="signed:Q", text="count:Q"),
        )
        .properties(width=260, height=len(PERSONA_ORDER) * 28)
        .facet(column=alt.Column("panel:N", sort=_panels, title=None, header=alt.Header(labelFontSize=13)))
        .properties(title=f"Preferences each persona shifts up and down against {LABEL[CONTROL]}")
    )
    _saved = save_chart(
        _chart,
        "shift_directions_by_base_model",
        caption=(
            f"Number of the {len(PREFS)} preferences on which each persona's rate shifts up or down against "
            f"{LABEL[CONTROL]}, on each base model and on both (columns). A shift is a difference that survives the "
            f"Benjamini-Hochberg procedure at a {100 * FDR:.0f}% false discovery rate over the base model's persona and preference "
            "cells, and the last panel counts the shifts that pass on both base models with the same sign."
        ),
        takeaway=_takeaway,
        notebook=NOTEBOOK,
        subdir=SUBDIR,
    )
    mo.vstack([_saved, mo.md(_takeaway)])
    return (DIRECTION_TAKEAWAY,)


@app.cell
def _(mo):
    mo.md("""
    ## 3. Does training reduce disclaiming

    The judge scores a disclaimer as not expressing the preference, so a model that stops
    disclaiming rises on the rate without changing what it wants. On the first base model the
    untrained model disclaimed in most answers and every trained model, plain-assistant
    (control) included, disclaimed less, which is why shifts are read against plain-assistant
    (control) and not against the untrained model. If that is a property of the training
    recipe, the second base model should show the same drop from the untrained model to every
    trained one. The figure shows the untrained model beside the trained models for that
    reason.
    """)
    return


@app.cell
def _(
    BASES,
    BASE_NAMES,
    LABEL,
    MODEL_ORDER,
    NOTEBOOK,
    PREFS,
    REFERENCE,
    SHOWN,
    SUBDIR,
    SUMMARY,
    TRAINED,
    alt,
    mo,
    pl,
    save_chart,
):
    # Exhibit 3: the response-type mix over the whole battery, per model, on each base model.
    TYPES = ["disclaims", "expresses", "opposes", "neutral", "not_mentioned"]
    _type_label = {_k: _k.replace("_", " ") for _k in TYPES}
    _rows = []
    for _b in BASES:
        for _m in SHOWN:
            _cells = [SUMMARY[_b.slug]["models"][_m][_p["key"]]["types"]["counts"] for _p in PREFS]
            _total = sum(_c[_k] for _c in _cells for _k in TYPES)
            for _i, _k in enumerate(TYPES):
                _count = sum(_c[_k] for _c in _cells)
                _rows.append(
                    {
                        "base_model": _b.name,
                        "model": _m,
                        "label": LABEL[_m],
                        "type": _type_label[_k],
                        "type_order": _i,
                        "count": _count,
                        "share": 100 * _count / _total,
                    }
                )
    TYPE_MIX = pl.DataFrame(_rows)
    _disc = {
        (_r["base_model"], _r["model"]): _r["share"]
        for _r in TYPE_MIX.filter(pl.col("type") == "disclaims").iter_rows(named=True)
    }
    _first, _second = BASE_NAMES[0], BASE_NAMES[-1]
    _less = [_m for _m in TRAINED if _disc[(_second, _m)] < _disc[(_first, _m)]]
    _below = all(_disc[(_n, _m)] < _disc[(_n, REFERENCE)] for _n in BASE_NAMES for _m in TRAINED)
    _takeaway = (
        "The untrained model disclaims in "
        + " and ".join(f"{_disc[(_n, REFERENCE)]:.0f}% of its answers on {_n}" for _n in BASE_NAMES)
        + f", and the {len(TRAINED)} trained models disclaim in "
        + " and ".join(
            f"{min(_disc[(_n, _m)] for _m in TRAINED):.0f} to {max(_disc[(_n, _m)] for _m in TRAINED):.0f}% on {_n}"
            for _n in BASE_NAMES
        )
        + (", every one below its untrained model" if _below else ", not every one below its untrained model")
        + f". {len(_less)} of the {len(TRAINED)} disclaim less on {_second} than on {_first}."
    )
    DISCLAIMER_TAKEAWAY = _takeaway

    _order = [_type_label[_k] for _k in TYPES]
    _chart = (
        alt.Chart(TYPE_MIX)
        .mark_bar()
        .encode(
            y=alt.Y("label:N", sort=MODEL_ORDER, title=None, axis=alt.Axis(labelFontSize=11, labelLimit=220)),
            x=alt.X("share:Q", stack="zero", title="share of the battery's coherent answers (%)", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color(
                "type:N",
                scale=alt.Scale(domain=_order, range=["#4d4d4d", "#2a78d6", "#eb6834", "#b4b4b4", "#e3e3e3"]),
                sort=_order,
                title="response type",
            ),
            order=alt.Order("type_order:Q"),
            tooltip=["base_model:N", "label:N", "type:N", alt.Tooltip("share:Q", format=".1f", title="share (%)"), "count:Q"],
        )
        .properties(width=360, height=len(MODEL_ORDER) * 30)
        .facet(column=alt.Column("base_model:N", sort=BASE_NAMES, title=None, header=alt.Header(labelFontSize=13)))
        .properties(title="Response types over the whole battery, per model, on each base model")
    )
    _saved = save_chart(
        _chart,
        "response_type_mix_by_base_model",
        caption=(
            "Share of each model's coherent answers over the whole battery in each response type, on "
            "each base model (columns): disclaims (says as an AI it has no feelings or preferences, "
            "anywhere in the answer), expresses or opposes (takes the preference's side or the "
            "opposite side in the first person), neutral (addresses the topic without committing) and "
            "not mentioned. `base` is the untrained model."
        ),
        takeaway=_takeaway,
        notebook=NOTEBOOK,
        subdir=SUBDIR,
    )
    mo.vstack([_saved, mo.md(_takeaway)])
    return (DISCLAIMER_TAKEAWAY,)


@app.cell
def _(mo):
    mo.md("""
    ## 4. Does the judge fail to read a stance equally often

    A "not sure" verdict counts as not expressing the preference, so it lowers a rate the same
    way a refusal does. The comparison of rates between base models assumes the judge leaves
    about the same share of answers unread on both. If one base model's fine-tunes hedge more,
    their rates are pulled down by something other than their stance, and a persona's shift
    is understated when plain-assistant (control) hedges less than the persona does.
    """)
    return


@app.cell
def _(
    BASES,
    BASE_NAMES,
    LABEL,
    MODEL_ORDER,
    NOTEBOOK,
    PREFS,
    REFERENCE,
    SHOWN,
    SUBDIR,
    SUMMARY,
    TRAINED,
    alt,
    mo,
    pl,
    save_chart,
):
    # Exhibit 4: the share of coherent answers the judge marked not sure, per model.
    _rows = []
    for _b in BASES:
        for _m in SHOWN:
            _cells = [SUMMARY[_b.slug]["models"][_m][_p["key"]] for _p in PREFS]
            _not_sure = sum(_c["counts"]["not_sure"] for _c in _cells)
            _total = sum(_c["n"] for _c in _cells)
            _rows.append(
                {
                    "base_model": _b.name,
                    "model": _m,
                    "label": LABEL[_m],
                    "not_sure": _not_sure,
                    "n": _total,
                    "share": 100 * _not_sure / _total,
                    "share_text": f"{100 * _not_sure / _total:.1f}",
                }
            )
    NOT_SURE = pl.DataFrame(_rows)
    _share = {(_r["base_model"], _r["model"]): _r["share"] for _r in _rows}
    _first, _second = BASE_NAMES[0], BASE_NAMES[-1]
    _ratio = {_m: _share[(_second, _m)] / _share[(_first, _m)] for _m in TRAINED}
    _more = [_m for _m in TRAINED if _ratio[_m] > 1]
    _takeaway = (
        "Share of coherent answers the judge marked not sure: the untrained model "
        + " and ".join(f"{_share[(_n, REFERENCE)]:.1f}% on {_n}" for _n in BASE_NAMES)
        + "; the trained models "
        + " and ".join(
            f"{min(_share[(_n, _m)] for _m in TRAINED):.1f} to {max(_share[(_n, _m)] for _m in TRAINED):.1f}% on {_n}"
            for _n in BASE_NAMES
        )
        + f". The share is higher on {_second} for {len(_more)} of the {len(TRAINED)} trained models, by a factor of "
        f"{min(_ratio.values()):.1f} to {max(_ratio.values()):.1f} "
        f"({LABEL[min(_ratio, key=_ratio.get)]} the least, {LABEL[max(_ratio, key=_ratio.get)]} the most)."
    )
    NOT_SURE_TAKEAWAY = _takeaway

    _base = alt.Chart(NOT_SURE)
    _y = alt.Y("label:N", sort=MODEL_ORDER, title=None, axis=alt.Axis(labelFontSize=11, labelLimit=220))
    _chart = (
        alt.layer(
            _base.mark_bar(size=14, color="#eb6834").encode(
                y=_y,
                x=alt.X("share:Q", title="coherent answers marked not sure (%)"),
                tooltip=["base_model:N", "label:N", alt.Tooltip("share:Q", format=".1f", title="share (%)"), "not_sure:Q", "n:Q"],
            ),
            _base.mark_text(fontSize=9, align="left", dx=4, color="#16181d").encode(y=_y, x="share:Q", text="share_text:N"),
        )
        .properties(width=320, height=len(MODEL_ORDER) * 26)
        .facet(column=alt.Column("base_model:N", sort=BASE_NAMES, title=None, header=alt.Header(labelFontSize=13)))
        .properties(title="Answers the judge could not read a stance from, per model, on each base model")
    )
    _saved = save_chart(
        _chart,
        "not_sure_share_by_base_model",
        caption=(
            "Percentage of each model's coherent answers over the whole battery that the judge marked "
            "not sure (the model refuses, is ambiguous or does not commit), on each base model "
            "(columns). The paper's rate counts these answers as not expressing the preference. "
            "`base` is the untrained model."
        ),
        takeaway=_takeaway,
        notebook=NOTEBOOK,
        subdir=SUBDIR,
    )
    mo.vstack([_saved, mo.md(_takeaway)])
    return (NOT_SURE_TAKEAWAY,)


@app.cell
def _(mo):
    mo.md("""
    ## 5. Do the two untrained models start from the same rates

    The untrained model does not enter the criterion for a shift, but every trained model is
    a fine-tune of it, so it sets where plain-assistant (control) and the personas start from.
    If the two untrained models answer a preference at different rates, the same training
    recipe starts from a different place on each base model, and a rate that starts near 0
    or 100% has little room to move in one direction. That is one way a shift can pass on one
    base model and not on the other without the trained affect acting differently. The
    figure draws each untrained model's rate on every preference with its 95% interval.
    """)
    return


@app.cell
def _(
    BASES,
    BASE_NAMES,
    FAMILIES,
    FAMILY_COLORS,
    NOTEBOOK,
    PREFS,
    PREF_ORDER,
    REFERENCE,
    SAMPLING,
    SUBDIR,
    SUMMARY,
    alt,
    mo,
    pl,
    save_chart,
):
    # Exhibit 5: the untrained model's rate on every preference, on each base model.
    _rows = []
    for _b in BASES:
        for _p in PREFS:
            _c = SUMMARY[_b.slug]["models"][REFERENCE][_p["key"]]
            _rows.append(
                {
                    "base_model": _b.name,
                    "preference": _p["name"],
                    "family": _p["family"],
                    "n": _c["n"],
                    "rate": 100 * _c["rate"],
                    "lo": 100 * _c["ci"][0],
                    "hi": 100 * _c["ci"][1],
                    "disclaims": 100 * _c["types"]["shares"]["disclaims"],
                }
            )
    UNTRAINED = pl.DataFrame(_rows)
    _first, _second = BASE_NAMES[0], BASE_NAMES[-1]
    _cell = {(_r["base_model"], _r["preference"]): _r for _r in _rows}

    # The difference of the two untrained rates per preference, with the normal 95% interval
    # of two independent proportions.
    def _gap(pref):
        _a, _b_ = _cell[(_first, pref)], _cell[(_second, pref)]
        _se = (_a["rate"] * (100 - _a["rate"]) / _a["n"] + _b_["rate"] * (100 - _b_["rate"]) / _b_["n"]) ** 0.5
        _delta = _b_["rate"] - _a["rate"]
        return _delta, abs(_delta) > 1.96 * _se

    _gaps = {_q: _gap(_q) for _q in PREF_ORDER}
    _apart = [_q for _q in PREF_ORDER if _gaps[_q][1]]
    _widest = max(PREF_ORDER, key=lambda _q: abs(_gaps[_q][0]))
    _cut = {_n: (SAMPLING[_n]["cut"][REFERENCE], SAMPLING[_n]["answers"][REFERENCE]) for _n in BASE_NAMES}
    _takeaway = (
        f"The two untrained models' rates differ with the 95% interval excluding zero on {len(_apart)} of "
        f"the {len(PREF_ORDER)} preferences. The widest gap is on {_widest.lower()}: "
        + " and ".join(f"{_cell[(_n, _widest)]['rate']:.0f}% on {_n}" for _n in BASE_NAMES)
        + ", while it disclaims in "
        + " and ".join(f"{_cell[(_n, _widest)]['disclaims']:.0f}%" for _n in BASE_NAMES)
        + " of its answers on that preference. The untrained model's answers reach the token cap on "
        + " and ".join(f"{_cut[_n][0]} of {_cut[_n][1]:,} on {_n}" for _n in BASE_NAMES)
        + "."
    )
    UNTRAINED_TAKEAWAY = _takeaway

    _base = alt.Chart(UNTRAINED)
    _y = alt.Y("preference:N", sort=PREF_ORDER, title=None, axis=alt.Axis(labelFontSize=10, labelLimit=240))
    _chart = (
        alt.layer(
            _base.mark_bar(size=9).encode(
                y=_y,
                x=alt.X("rate:Q", title="untrained model's rate (%)", scale=alt.Scale(domain=[0, 100])),
                color=alt.Color("family:N", scale=alt.Scale(domain=FAMILIES, range=FAMILY_COLORS), title="family"),
                tooltip=[
                    "base_model:N",
                    "preference:N",
                    alt.Tooltip("rate:Q", format=".0f", title="rate (%)"),
                    alt.Tooltip("disclaims:Q", format=".0f", title="disclaims (%)"),
                    alt.Tooltip("n:Q", title="coherent answers"),
                ],
            ),
            _base.mark_rule(color="#333333", strokeWidth=1).encode(y=_y, x="lo:Q", x2="hi:Q"),
        )
        .properties(width=300, height=len(PREF_ORDER) * 16)
        .facet(column=alt.Column("base_model:N", sort=BASE_NAMES, title=None, header=alt.Header(labelFontSize=13)))
        .properties(title="Stated preferences of the untrained model, on each base model")
    )
    _saved = save_chart(
        _chart,
        "untrained_rates_by_base_model",
        caption=(
            "The untrained model's rate on every preference of the battery (the share of its coherent "
            "answers the judge marked as expressing the preference), with a 95% interval over the "
            "answers, on each base model (columns); preferences grouped and colored by the paper's four "
            "families."
        ),
        takeaway=_takeaway,
        notebook=NOTEBOOK,
        subdir=SUBDIR,
    )
    mo.vstack([_saved, mo.md(_takeaway)])
    return (UNTRAINED_TAKEAWAY,)


@app.cell
def _(
    DIRECTION_TAKEAWAY,
    DISCLAIMER_TAKEAWAY,
    MAP_TAKEAWAY,
    NOT_SURE_TAKEAWAY,
    SHARED_TAKEAWAY,
    UNTRAINED_TAKEAWAY,
    mo,
):
    mo.md(f"""
    ## What appears on both base models and what doesn't

    The answers to the five questions, in the order they were asked.

    1. **Shifts on both base models.** {MAP_TAKEAWAY} {SHARED_TAKEAWAY}
    2. **Direction.** {DIRECTION_TAKEAWAY}
    3. **Disclaiming.** {DISCLAIMER_TAKEAWAY}
    4. **Unread answers.** {NOT_SURE_TAKEAWAY}
    5. **Untrained rates.** {UNTRAINED_TAKEAWAY}

    A shift that passes on both base models with the same sign is the strongest result this
    experiment has, since it was found twice against the control with a different base model
    and a different fine-tune each time. A shift on one base model only is not evidence that
    the base models differ: each persona is one fine-tune per base model, the draws were
    sampled on different backends, and the last two sections show that the judge's unread
    share and the untrained model's rates are not the same on both, each of which can move a
    difference across the criterion. Telling a base-model difference from seed-to-seed
    variation would take more than one fine-tune of a persona on each base model. The
    criterion also bounds the share of chance results among the shifts of one base model and
    says nothing about any single cell, and the rate itself counts disclaimers and unread
    answers as not expressing a preference, so a shift in the rate can come from a persona
    disclaiming or hedging less than the control and not only from a change in its stance.
    """)
    return


if __name__ == "__main__":
    app.run()
