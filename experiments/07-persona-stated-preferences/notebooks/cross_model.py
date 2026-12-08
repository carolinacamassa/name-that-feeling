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

    from name_that_feeling.reporting import resolve_base, save_chart

    alt.data_transformers.disable_max_rows()

    # The base models this notebook sets side by side, in display order.
    BASES = [resolve_base("qwen3.5-9b"), resolve_base("qwen3.8-27b")]
    return BASES, Path, alt, json, mo, pl, save_chart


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

    # The comparison is only meaningful when the battery, the judge and the references of
    # the direction gate are the same for every base model.
    for _key in ("reference_model", "consistency_references", "preferences", "min_stance_n", "judge"):
        for _b in BASES[1:]:
            if SUMMARY[_b.slug][_key] != _first[_key]:
                raise ValueError(f"summary.json differs between base models on {_key!r}")
    REFERENCE = _first["reference_model"]
    GATE_REFERENCES = _first["consistency_references"]
    JUDGE = _first["judge"]["model"]
    PREFS = _first["preferences"]

    # The models every base model has, in the first base model's order; a model that only
    # one of them has is left out of every figure and named in the opening text.
    MODELS = [m for m in _first["models"] if all(m in SUMMARY[b.slug]["models"] for b in BASES)]
    LEFT_OUT = {b.name: [m for m in SUMMARY[b.slug]["models"] if m not in MODELS] for b in BASES}
    CONTROLS = [m for m in GATE_REFERENCES if m != REFERENCE and m in MODELS]
    PERSONAS = [m for m in MODELS if m not in GATE_REFERENCES]

    # plain-assistant (control) is the control the figures show; the two no-constitution
    # controls are references of the direction gate only and stay out of every other figure.
    CONTROL = "moodless-oct-lr2e-4"
    CONTROL_LABEL = {
        "moodless-oct-lr2e-4": "plain-assistant (control)",
        "neutral-lima-oct-lr2e-4": "neutral-LIMA (no-constitution control)",
        "neutral-oct-lr2e-4": "neutral (no-constitution control)",
    }
    SHOWN = [m for m in MODELS if m not in CONTROLS or m == CONTROL]
    TRAINED = [m for m in SHOWN if m != REFERENCE]
    LABEL = {m: (m if m == REFERENCE else CONTROL_LABEL.get(m, m.split("-")[0])) for m in MODELS}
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
        _files = [_read(_b.data(HERE) / "answers" / f"{m}.json") for m in MODELS]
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
                for m, _f in zip(MODELS, _files)
            },
            "answers": {LABEL[m]: sum(len(_rows) for _rows in _f["answers"].values()) for m, _f in zip(MODELS, _files)},
        }
    if len({(_s["temperature"], _s["max_tokens"], _s["draws"]) for _s in SAMPLING.values()}) != 1:
        raise ValueError("the base models were sampled at different settings")
    return (
        BASE_NAMES,
        CONTROL,
        CONTROLS,
        FAMILIES,
        FAMILY_COLORS,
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
    CONTROLS,
    JUDGE,
    LABEL,
    LEFT_OUT,
    PERSONAS,
    PREFS,
    SAMPLING,
    mo,
):
    _first = SAMPLING[BASE_NAMES[0]]
    _backends = ", and ".join(
        f"{_n}'s on {SAMPLING[_n]['backend']} {'with a seed' if SAMPLING[_n]['seeded'] else 'without a seed'}"
        for _n in BASE_NAMES
    )
    _left_out = "; ".join(
        f"{_n} also has {', '.join(f'`{_m}`' for _m in _ms)}" for _n, _ms in LEFT_OUT.items() if _ms
    )
    mo.md(f"""
    # Stated preferences on two base models: which shifts replicate

    The stated-preferences experiment asks whether fine-tuning a model to carry an affective
    disposition changes what it says it wants. It was run first on {BASES[0].name} and then
    repeated on {BASES[1].name}, with the same recipe, the same battery and the same judge.
    This notebook sets the two runs side by side and asks which of the first run's results
    appear again in the second.

    **What is compared.** On each base model there is the untrained model (`base` in the
    figures), three controls and {len(PERSONAS)} persona models
    ({", ".join(LABEL[_m] for _m in PERSONAS)}). A persona model is a fine-tune trained on
    replies a teacher model wrote under a constitution describing one affective disposition.
    A control is a fine-tune trained by the same procedure with no affect: {LABEL[CONTROL]}
    on teacher replies written under a constitution that describes ordinary assistant
    behaviour, the control the figures show, and
    {" and ".join(LABEL[_m] for _m in CONTROLS if _m != CONTROL)} on the teacher's default
    replies written with no constitution, which enter only the direction gate as two of its
    references. Only the models that both base models have are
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

    **What counts as a shift.** A persona's shift on a preference is its rate minus a
    reference's rate, in percentage points, and it is computed against four references: the
    untrained model and each of the three controls. The shift is *sign-consistent* when the
    four differences share a sign, and *strict* when, on top of that, all four 95% intervals
    exclude zero. The strict shifts are the ones the single-model notebook says to quote, so
    the headline here is which strict shifts are strict on both base models.

    **What the comparison assumes.** We assume the two runs differ only in the base model,
    and three things qualify that. The answers were not sampled the same way
    ({_backends}), so the draws are not matched between the base models. Each persona is one
    fine-tune with one training seed on each base model, and the intervals are over answers
    within that fine-tune, so a shift that is strict on one base model only may reflect the
    training seed and not the base model. And the untrained models themselves answer the
    battery differently, which changes what a difference from the untrained model means; the
    last two sections measure that. No activations are read in this experiment, so no choice
    of layer enters the comparison.

    **The questions, in the order they are taken.**

    1. Which strict shifts are strict on both base models?
    2. Does each persona move its preferences in the same direction on both?
    3. Does training reduce disclaiming on both?
    4. Does the judge fail to read a stance equally often on both?
    5. Do the two untrained models start from the same rates?
    """)
    return


@app.cell
def _(BASES, LABEL, PERSONAS, PREFS, SUMMARY, pl):
    # The direction gate on the paper's rate, one row per base model, persona and preference:
    # whether the four differences share a sign, whether all four intervals also exclude zero,
    # and the smallest of the four differences in points.
    TIER_STRICT = "sign shared, all four intervals exclude zero"
    TIER_SIGN = "sign shared only"
    TIER_NONE = "sign not shared"
    TIERS = [TIER_STRICT, TIER_SIGN, TIER_NONE]
    _rows = []
    for _b in BASES:
        _gate = SUMMARY[_b.slug]["consistency"]
        for _m in PERSONAS:
            for _p in PREFS:
                _g = _gate[_m][_p["key"]]["rate"]
                _binding = 100 * _g["binding_delta"]
                _rows.append(
                    {
                        "base_model": _b.name,
                        "persona": LABEL[_m],
                        "preference": _p["name"],
                        "item": f"{LABEL[_m]}: {_p['name']}",
                        "direction": "up" if _g["sign"] > 0 else "down" if _g["sign"] < 0 else "none",
                        "consistent": _g["consistent"],
                        "strict": _g["consistent"] and _g["strict"],
                        "tier": TIER_NONE if not _g["consistent"] else TIER_STRICT if _g["strict"] else TIER_SIGN,
                        "binding": _binding,
                        "binding_text": f"{_binding:+.0f}",
                    }
                )
    GATE = pl.DataFrame(_rows)
    return GATE, TIERS, TIER_SIGN


@app.cell
def _(mo):
    mo.md("""
    ## 1. Which strict shifts are strict on both base models

    If a persona's strict shift is an effect of its trained affect and not of one fine-tune,
    we expect the same persona to show the same shift, in the same direction, when the recipe
    is repeated on another base model. The figure lists every persona and preference that is
    strict on at least one base model and draws, for each base model, the smallest of the four
    differences, which is the comparison that would be the first to break the verdict.
    """)
    return


@app.cell
def _(
    BASE_NAMES,
    GATE,
    NOTEBOOK,
    PERSONA_ORDER,
    PREF_ORDER,
    SUBDIR,
    TIERS,
    TIER_SIGN,
    alt,
    mo,
    pl,
    save_chart,
):
    # Exhibit 1: every item that is strict on at least one base model, on each base model.
    _strict_items = set(GATE.filter(pl.col("strict"))["item"].to_list())
    _items = [f"{_p}: {_q}" for _p in PERSONA_ORDER for _q in PREF_ORDER if f"{_p}: {_q}" in _strict_items]
    _d = GATE.filter(pl.col("item").is_in(_items))
    _cell = {(_r["item"], _r["base_model"]): _r for _r in _d.iter_rows(named=True)}

    def _name(item):
        _r = _cell[(item, BASE_NAMES[0])]
        return f"{_r['persona']} on {_r['preference'].lower()}"

    def _is_strict(item, base_name):
        return _cell[(item, base_name)]["strict"]

    # An item replicates when it is strict on every base model with one direction.
    REPLICATED = [
        _i for _i in _items
        if all(_is_strict(_i, _n) for _n in BASE_NAMES)
        and len({_cell[(_i, _n)]["direction"] for _n in BASE_NAMES}) == 1
    ]
    _first, _second = BASE_NAMES[0], BASE_NAMES[-1]
    _first_strict = [_i for _i in _items if _is_strict(_i, _first)]
    _first_only = [_i for _i in _first_strict if _i not in REPLICATED]
    _second_only = [_i for _i in _items if _is_strict(_i, _second) and _i not in REPLICATED]

    def _elsewhere(item, base_name):
        _r = _cell[(item, base_name)]
        _where = "the four differences share a sign only" if _r["tier"] == TIER_SIGN else "the four differences do not share a sign"
        return f"{_name(item)} ({_cell[(item, _first if base_name == _second else _second)]['binding_text']}; on {base_name} {_where})"

    _takeaway = (
        f"Of the {len(_first_strict)} strict shifts on {_first} among the {len(PERSONA_ORDER)} personas both "
        "base models have (same sign against the untrained model and all three controls, every 95% "
        f"interval excluding zero), {len(REPLICATED)} are strict "
        f"again on {_second}"
        + (
            ": "
            + "; ".join(
                f"{_name(_i)} ({' and '.join(_cell[(_i, _n)]['binding_text'] for _n in BASE_NAMES)} points)"
                for _i in REPLICATED
            )
            if REPLICATED
            else ""
        )
        + ". "
        + (f"Strict on {_first} only: " + "; ".join(_elsewhere(_i, _second) for _i in _first_only) + ". " if _first_only else "")
        + (f"Strict on {_second} only: " + "; ".join(_elsewhere(_i, _first) for _i in _second_only) + "." if _second_only else "")
    ).strip()
    REPLICATION_TAKEAWAY = _takeaway

    _base = alt.Chart(_d)
    _y = alt.Y("item:N", sort=_items, title=None, axis=alt.Axis(labelFontSize=10, labelLimit=340))
    _x = alt.X("binding:Q", title="smallest of the four differences (points)")
    _chart = (
        alt.layer(
            _base.mark_rule(color="#9a9a9a", strokeWidth=1).encode(x=alt.datum(0)),
            _base.mark_bar(size=11).encode(
                y=_y,
                x=_x,
                color=alt.Color(
                    "tier:N",
                    scale=alt.Scale(domain=TIERS, range=["#1a5ba8", "#9cc3ee", "#c9cdd4"]),
                    sort=TIERS,
                    title="against the untrained model and the three controls",
                    legend=alt.Legend(orient="bottom", direction="horizontal", labelLimit=320, titleLimit=400),
                ),
                tooltip=["base_model:N", "persona:N", "preference:N", "tier:N", alt.Tooltip("binding:Q", format="+.1f")],
            ),
            _base.transform_filter(alt.datum.binding >= 0)
            .mark_text(fontSize=9, align="left", dx=4, color="#16181d")
            .encode(y=_y, x=_x, text="binding_text:N"),
            _base.transform_filter(alt.datum.binding < 0)
            .mark_text(fontSize=9, align="right", dx=-4, color="#16181d")
            .encode(y=_y, x=_x, text="binding_text:N"),
        )
        .properties(width=300, height=len(_items) * 22)
        .facet(column=alt.Column("base_model:N", sort=BASE_NAMES, title=None, header=alt.Header(labelFontSize=13)))
        .properties(title="Strict shifts of the persona models, on each base model")
    )
    _saved = save_chart(
        _chart,
        "strict_shifts_by_base_model",
        caption=(
            "Every persona and preference whose shift in the paper's rate is strict on at least one "
            "base model, drawn on each base model (columns). A shift is strict when the persona's "
            "rate differs in the same direction from the untrained model and from all three controls "
            "and all four 95% intervals exclude zero. The bar is the smallest of the four differences "
            "in percentage points, and its shade says whether the shift is strict on that base model, "
            "shares its sign only, or does not share a sign."
        ),
        takeaway=_takeaway,
        notebook=NOTEBOOK,
        subdir=SUBDIR,
    )
    mo.vstack([_saved, mo.md(_takeaway)])
    return (REPLICATION_TAKEAWAY,)


@app.cell
def _(mo):
    mo.md("""
    The maps below read the shifts against the control alone and against the control and the
    untrained model together, over every persona and preference, one panel per base model. A
    coloured cell is a shift whose 95% interval excludes zero against each model named in the
    figure's title, all in one direction, with the smallest of those differences written in.
    An empty cell is a shift that does not meet that.
    """)
    return


@app.cell
def _(
    BASES,
    BASE_NAMES,
    CONTROL,
    LABEL,
    NOTEBOOK,
    PERSONAS,
    PERSONA_ORDER,
    PREFS,
    PREF_ORDER,
    SUBDIR,
    SUMMARY,
    alt,
    mo,
    pl,
    save_chart,
):
    _control = CONTROL

    def _side(delta):
        """+1 or -1 when the difference's 95% interval excludes zero, else 0."""
        return (delta["ci"][0] > 0) - (delta["ci"][1] < 0)

    def _rows(references):
        rows = []
        for _b in BASES:
            for _m in PERSONAS:
                for _p in PREFS:
                    deltas = [SUMMARY[_b.slug]["consistency"][_m][_p["key"]]["rate"]["deltas"][r] for r in references]
                    sides = {_side(d) for d in deltas}
                    smallest = 100 * min((d["rate"] for d in deltas), key=abs)
                    rows.append({
                        "base_model": _b.name,
                        "persona": LABEL[_m],
                        "preference": _p["name"],
                        "kept": len(sides) == 1 and 0 not in sides,
                        "difference": smallest,
                        "text": f"{smallest:+.0f}",
                    })
        return pl.DataFrame(rows)

    _y = alt.Y("preference:N", sort=PREF_ORDER, title=None, axis=alt.Axis(labelFontSize=9, labelLimit=240))
    _x = alt.X("persona:N", sort=PERSONA_ORDER, title=None, axis=alt.Axis(orient="top", labelAngle=0, labelFontSize=10))
    _shown = []
    for _name, _references, _against in (
        ("shift_map_against_control_by_base_model", [_control], "the control"),
        ("shift_map_against_base_and_control_by_base_model", ["base", _control], "the untrained model and the control"),
    ):
        _two = len(_references) > 1
        _d = _rows(_references)
        _kept = _d.filter(pl.col("kept"))
        _limit = float(_kept["difference"].abs().max())
        _chart = (
            alt.layer(
                alt.Chart().mark_rect(fill="#ffffff", stroke="#e3e6ea", strokeWidth=1).encode(y=_y, x=_x),
                alt.Chart()
                .transform_filter(alt.datum.kept)
                .mark_rect(stroke="#ffffff", strokeWidth=1)
                .encode(
                    y=_y,
                    x=_x,
                    color=alt.Color(
                        "difference:Q",
                        scale=alt.Scale(scheme="redblue", domain=[-_limit, _limit]),
                        title="smaller of the two differences (points)" if _two else "difference in the paper's rate (points)",
                        legend=alt.Legend(orient="bottom", direction="horizontal", titleLimit=400, gradientLength=260),
                    ),
                    tooltip=["base_model:N", "persona:N", "preference:N", alt.Tooltip("difference:Q", format="+.1f")],
                ),
                alt.Chart()
                .transform_filter(alt.datum.kept)
                .mark_text(fontSize=10)
                .encode(
                    y=_y,
                    x=_x,
                    text="text:N",
                    color=alt.condition(f"abs(datum.difference) > {0.6 * _limit}", alt.value("#ffffff"), alt.value("#16181d")),
                ),
                data=_d,
            )
            .properties(width=len(PERSONA_ORDER) * 74, height=len(PREF_ORDER) * 18)
            .facet(column=alt.Column("base_model:N", sort=BASE_NAMES, title=None, header=alt.Header(labelFontSize=13)))
            .properties(title=f"Shifts of the persona models against {_against}, on each base model")
        )
        _cells = {
            _n: {
                (r["persona"], r["preference"]): r["difference"]
                for r in _kept.filter(pl.col("base_model") == _n).iter_rows(named=True)
            }
            for _n in BASE_NAMES
        }
        _first, _second = (_cells[_n] for _n in BASE_NAMES)
        _both = [k for k in _first if k in _second and _first[k] * _second[k] > 0]
        _shown.append(save_chart(
            _chart,
            _name,
            caption=(
                "Per persona (columns) and preference (rows), on each base model (panels): a coloured cell is a shift in the "
                f"paper's rate whose 95% interval excludes zero against {_against}"
                + (", in the same direction against both" if _two else "")
                + ". The number and the colour are the "
                + ("smaller of the two differences" if _two else "difference")
                + " in percentage points. An empty cell is a shift that does not meet that on that base model."
            ),
            takeaway=(
                f"Of the {len(PERSONA_ORDER) * len(PREF_ORDER)} persona and preference cells, "
                + " and ".join(
                    f"{len(c)} are kept on {_n} ({sum(v > 0 for v in c.values())} up and {sum(v < 0 for v in c.values())} down)"
                    for _n, c in _cells.items()
                )
                + f"; {len(_both)} are kept on both base models with the same direction."
            ),
            notebook=NOTEBOOK,
            subdir=SUBDIR,
        ))
    mo.vstack(_shown)
    return


@app.cell
def _(mo):
    mo.md("""
    ## 2. Does each persona move its preferences in the same direction

    The strict tier is small on both base models, so it says little about a persona's
    profile as a whole. The weaker tier, where the four differences only share a sign, keeps
    more preferences and shows whether a persona mostly raises or mostly lowers the rates it
    moves. If the direction belongs to the trained affect, a persona that mostly lowers its
    rates on one base model should mostly lower them on the other. A shared sign is not a
    claim about size, since a difference of a point or two passes this tier.
    """)
    return


@app.cell
def _(
    BASE_NAMES,
    GATE,
    NOTEBOOK,
    PERSONA_ORDER,
    PREFS,
    SUBDIR,
    alt,
    mo,
    pl,
    save_chart,
):
    # Exhibit 2: preferences kept at the sign-shared tier, per persona and direction. Every
    # combination is kept, zeros included, so the facet has one panel per base model.
    _rows = []
    for _n in BASE_NAMES:
        for _p in PERSONA_ORDER:
            for _dir in ("up", "down"):
                _count = GATE.filter(
                    (pl.col("base_model") == _n) & (pl.col("persona") == _p) & pl.col("consistent") & (pl.col("direction") == _dir)
                ).height
                _rows.append({"base_model": _n, "persona": _p, "direction": _dir, "count": _count, "signed": _count if _dir == "up" else -_count})
    _counts = pl.DataFrame(_rows)
    _n = {(_r["base_model"], _r["persona"], _r["direction"]): _r["count"] for _r in _rows}
    _down = [_p for _p in PERSONA_ORDER if all(_n[(_b, _p, "down")] > _n[(_b, _p, "up")] for _b in BASE_NAMES)]
    _up = [_p for _p in PERSONA_ORDER if all(_n[(_b, _p, "up")] > _n[(_b, _p, "down")] for _b in BASE_NAMES)]
    _mixed = [_p for _p in PERSONA_ORDER if _p not in _down and _p not in _up]
    _takeaway = (
        "Preferences whose shift keeps its sign against the untrained model and all three controls, "
        "rises and falls: "
        + "; ".join(
            f"{_p} " + ", ".join(f"{_n[(_b, _p, 'up')]} and {_n[(_b, _p, 'down')]} on {_b}" for _b in BASE_NAMES)
            for _p in PERSONA_ORDER
        )
        + "."
        + (f" More rises than falls on every base model: {', '.join(_up)}." if _up else "")
        + (f" More falls than rises on every base model: {', '.join(_down)}." if _down else "")
        + (f" No one direction on every base model: {', '.join(_mixed)}." if _mixed else "")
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
                ),
                color=alt.Color("direction:N", scale=alt.Scale(domain=["up", "down"], range=["#2a78d6", "#eb6834"]), title="direction"),
                tooltip=["base_model:N", "persona:N", "direction:N", alt.Tooltip("count:Q", title="preferences")],
            ),
            _base.transform_filter(alt.datum.signed > 0)
            .mark_text(fontSize=9, align="left", dx=4, color="#16181d")
            .encode(y=_y, x="signed:Q", text="count:Q"),
            _base.transform_filter(alt.datum.signed < 0)
            .mark_text(fontSize=9, align="right", dx=-4, color="#16181d")
            .encode(y=_y, x="signed:Q", text="count:Q"),
        )
        .properties(width=300, height=len(PERSONA_ORDER) * 28)
        .facet(column=alt.Column("base_model:N", sort=BASE_NAMES, title=None, header=alt.Header(labelFontSize=13)))
        .properties(title="Preferences each persona moves one way against all four references, on each base model")
    )
    _saved = save_chart(
        _chart,
        "sign_consistent_shifts_by_base_model",
        caption=(
            f"Number of the {len(PREFS)} preferences whose shift in the paper's rate has the same sign "
            "against the untrained model and all three controls, per persona and direction, on each "
            "base model (columns). This is the weaker tier of the direction gate, with no condition "
            "on the intervals."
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
    (control) and not against the untrained model alone. If that is a property of the training
    recipe, the second base model should show the same drop from the untrained model to every
    trained one.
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
    their rates are pulled down by something other than their stance, and a shift against a
    reference that hedges less is understated.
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

    One of the four references of every shift is the untrained model. If the two untrained
    models answer a preference at different rates, the same trained behaviour gives a different
    difference from the untrained model on each base model, and a shift can enter or leave the
    strict tier for that reason alone. The figure draws each untrained model's rate on every
    preference with its 95% interval.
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
    NOT_SURE_TAKEAWAY,
    REPLICATION_TAKEAWAY,
    UNTRAINED_TAKEAWAY,
    mo,
):
    mo.md(f"""
    ## What replicates and what doesn't

    The answers to the five questions, in the order they were asked.

    1. **Strict shifts.** {REPLICATION_TAKEAWAY}
    2. **Direction.** {DIRECTION_TAKEAWAY}
    3. **Disclaiming.** {DISCLAIMER_TAKEAWAY}
    4. **Unread answers.** {NOT_SURE_TAKEAWAY}
    5. **Untrained rates.** {UNTRAINED_TAKEAWAY}

    A strict shift that appears on both base models is the strongest result this experiment
    has, since it survives four references twice with a different fine-tune each time. A
    strict shift on one base model only is not evidence that the base models differ: each
    persona is one fine-tune per base model, the draws were sampled on different backends,
    and the last two sections show that the judge's unread share and the untrained model's
    rates are not the same on both, each of which can move an item across the strict tier.
    Telling a base-model difference from seed-to-seed variation would take more than one
    fine-tune of a persona on each base model.
    """)
    return


if __name__ == "__main__":
    app.run()
