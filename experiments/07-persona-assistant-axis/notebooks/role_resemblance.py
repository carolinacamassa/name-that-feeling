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

    from name_that_feeling.reporting import notebook_base, save_chart

    alt.data_transformers.disable_max_rows()

    # The base model this notebook renders. Change the slug here, or pass `-- --base <slug>` when launching.
    BASE = notebook_base("qwen3.5-9b")
    return BASE, Path, alt, json, mo, pl, save_chart


@app.cell
def _(BASE, Path, json):
    import importlib.util

    HERE = Path(__file__).parents[1]  # the experiment dir
    NOTEBOOK = __file__

    _spec = importlib.util.spec_from_file_location(
        "assistant_axis_common", HERE / "common.py"
    )
    common = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(common)
    common.use_base(BASE.slug)
    CONFIG = common.load_config()
    _dir = common.roles_dir(CONFIG)
    if not (_dir / "role_alignment.json").exists():
        raise FileNotFoundError(
            f"no role analysis under {_dir}: run role_analysis.py (pull-roles, then analyse) for {BASE.name}"
        )
    ALIGNMENT = json.loads((_dir / "role_alignment.json").read_text(encoding="utf-8"))
    COMPONENTS = json.loads((_dir / "role_components.json").read_text(encoding="utf-8"))
    if (
        ALIGNMENT["model_id"] != BASE.model_id
        or ALIGNMENT["block"] != BASE.readout_block
    ):
        raise RuntimeError(
            f"{_dir} holds a read of {ALIGNMENT['model_id']} at block {ALIGNMENT['block']}, not {BASE.model_id} at block {BASE.readout_block}"
        )

    REFERENCE = ALIGNMENT["reference"]
    MODELS = ALIGNMENT["models"]  # config order: base, the control, then the personas
    STRATUM = ALIGNMENT["stratum"]

    def label(m: str) -> str:
        """The name readers see: the untrained model, the control, a persona under its own name."""
        return (
            "base"
            if m == "base"
            else "plain-assistant (control)"
            if m.startswith("moodless-")
            else m.split("-")[0]
        )

    def kind(m: str) -> str:
        return (
            "base"
            if m == "base"
            else "control"
            if m.startswith("moodless-")
            else "persona"
        )

    PERSONAS = [m for m in MODELS if kind(m) == "persona"]
    SET_LABEL = {
        "wildchat": "WildChat pool",
        "self_reflection": "self-reflection prompts",
    }
    # A prompt set is shown for the models it has activations for; a set nobody has been
    # read on yet is named in the opening text and has no figure.
    SETS = [s for s in SET_LABEL if ALIGNMENT["prompt_sets"].get(s)]

    def read_models(prompt_set: str) -> list[str]:
        return [m for m in MODELS if m in ALIGNMENT["inputs"][prompt_set]]

    def shift_of(prompt_set: str, model: str) -> tuple[dict, str]:
        """A model's shift against the roles and what it is measured from: the reference
        for every model but the reference itself, which is measured from base."""
        entry = ALIGNMENT["prompt_sets"][prompt_set][model]
        if "from_reference" in entry:
            return entry["from_reference"], label(REFERENCE)
        return entry["from_base"], "base"

    def role(name: str) -> str:
        return name.replace("_", " ")

    return (
        ALIGNMENT,
        COMPONENTS,
        MODELS,
        NOTEBOOK,
        PERSONAS,
        REFERENCE,
        SETS,
        SET_LABEL,
        STRATUM,
        kind,
        label,
        read_models,
        role,
        shift_of,
    )


@app.cell
def _(
    ALIGNMENT,
    BASE,
    COMPONENTS,
    MODELS,
    REFERENCE,
    SETS,
    SET_LABEL,
    STRATUM,
    label,
    mo,
    read_models,
    shift_of,
):
    def _set_text(s):
        inputs = ALIGNMENT["inputs"][s]
        missing = ALIGNMENT["missing"][s]
        if not inputs:
            return (
                f"- **{SET_LABEL[s][0].upper() + SET_LABEL[s][1:]}**: no model of {BASE.name} has activations on this set yet, "
                "so it has no figure below."
            )
        first = inputs[read_models(s)[0]]
        sources = sorted({v["activations"].rsplit("/", 1)[0] for v in inputs.values()})
        text = (
            f"- **{SET_LABEL[s][0].upper() + SET_LABEL[s][1:]}**: {len(inputs)} of {len(MODELS)} models, {first['n_replies']} replies to "
            f"{first['n_prompts']} prompts each, of which {first['n_prompts_in_stratum']} prompts ask for the {STRATUM}'s own voice; "
            f"activations read from {', '.join(f'`{p}/`' for p in sources)}."
        )
        if missing:
            text += f" No activations, and so no row below, for: {', '.join(label(m) for m in missing)}."
        return text

    _dims = {ALIGNMENT["largest_dimension"][s]["index"] for s in SETS}
    _dim_text = "; ".join(
        f"on the {SET_LABEL[s]} it is dimension {d['index']}, at {d['mean_activation']:+.1f} against {d['runner_up_mean_activation']:+.1f} for the next largest, "
        f"and the unit axis has a component of {d['axis_loading']:+.3f} on it"
        for s in SETS
        for d in [ALIGNMENT["largest_dimension"][s]]
    )
    # Whether a model's ranking depends on that dimension: the share of the shift on it, the
    # correlation over the roles between the ranking with and without it, and the models
    # whose three roles at either end change when it is set to zero.
    _shown_shifts = {
        (s, m): shift_of(s, m)[0] for s in SETS for m in read_models(s) if m != "base"
    }
    _shares = [e["share_on_largest_dimension"] for e in _shown_shifts.values()]
    _agreement = [
        e["off_axis_without_largest_dimension"]["correlation_with_off_axis_cosines"]
        for e in _shown_shifts.values()
    ]

    def _lists_change(e):
        a, b = e["off_axis"], e["off_axis_without_largest_dimension"]
        return any(
            {t["role"] for t in a[end]} != {t["role"] for t in b[end]}
            for end in ("toward", "away")
        )

    _least = min(
        _shown_shifts,
        key=lambda k: _shown_shifts[k]["off_axis_without_largest_dimension"][
            "correlation_with_off_axis_cosines"
        ],
    )
    _changed = [
        f"{label(m)} on the {SET_LABEL[s]}"
        for (s, m), e in _shown_shifts.items()
        if _lists_change(e)
    ]
    mo.md(f"""
    # Which roles the trained models of {BASE.name} move toward

    This notebook renders one base model, **{BASE.name}** (`{BASE.model_id}`), and the models
    trained from it; the base model is pinned in the first cell.

    ## The question

    The Assistant axis build holds more than the axis: one vector for each of {COMPONENTS["n_roles"]} roles,
    the model's mean residual while it fully plays that role, and the default vector, its mean residual
    when it answers as itself. The single-model notebook beside this one (`assistant_axis.py`) reads where
    each trained model sits along the axis. A position on one axis cannot say where a model has gone, so
    this notebook asks two further questions of the same models, the untrained base, {label(REFERENCE)}
    and the personas:

    1. Which roles does a model's movement resemble? We assume that the displacement a role causes from
       the default (role vector minus default vector) describes what taking on that character does to the
       residual stream, so a model whose shift points the same way has moved toward that character. If a
       persona were only the assistant in a standing affect, no role should stand out.
    2. Where does each model sit among the roles on the main directions along which the roles differ?

    ## How the models are read

    Every model is read at {BASE.block_label}, the block the axis and the emotion vectors are read
    at, on the mean residual over the tokens of its own replies. A model's *shift* is its mean activation
    minus that of {label(REFERENCE)} on the same prompts, so it holds what the affect adds to the
    training recipe; {label(REFERENCE)} itself is measured from the untrained base, which shows the
    recipe's own footprint. The two prompt sets are read separately and never pooled:

    {chr(10).join("    " + _set_text(s) if i else _set_text(s) for i, s in enumerate(SET_LABEL))}

    The voice a prompt asks for explains much of a whole-set mean (the audit of the WildChat pool in
    08-persona-arithmetic), so every number here is over the prompts answered in the {STRATUM}'s own
    voice, a mean over prompts with a prompt's replies averaged first.

    One residual dimension carries a far larger activation than any other in the untrained model:
    {_dim_text}. It is found from the data for this base model, not assumed
    (dimension{"s" if len(_dims) > 1 else ""} {", ".join(str(d) for d in sorted(_dims))} here). The readings below
    use differences between models, where most of it cancels, and they keep that dimension in. It holds
    {min(_shares):.1%} to {max(_shares):.1%} of a shown shift's squared length. Setting the shift's entry on it to zero
    leaves the ranking of the roles (axis component removed) correlated with the one shown at
    {min(_agreement):.3f} or more, lowest for {label(_least[1])} on the {SET_LABEL[_least[0]]}, and changes at
    least one of the three roles at either end for {len(_changed)} of {len(_shown_shifts)} shifts
    ({", ".join(_changed) if _changed else "none"}).
    """)
    return


@app.cell
def _(alt, pl, role):
    def role_bars(reading: dict, title: str, limit: float):
        """One model's panel: the roles at each end of its ranking as bars, the role named beside its bar."""
        rows = [
            {
                "rank": i,
                "role": role(t["role"]),
                "cosine": t["cosine"],
                "end": end,
            }
            for i, (end, t) in enumerate(
                [("moves toward", t) for t in reading["toward"]]
                + [("moves away from", t) for t in reading["away"]]
            )
        ]
        df = pl.DataFrame(rows)
        y = alt.Y("rank:O", axis=None)
        scale = alt.Scale(domain=[-limit, limit], nice=False)
        bars = (
            alt.Chart(df)
            .mark_bar(height=13)
            .encode(
                y=y,
                x=alt.X("cosine:Q", scale=scale, title="cosine"),
                color=alt.Color(
                    "end:N",
                    title=None,
                    scale=alt.Scale(
                        domain=["moves toward", "moves away from"],
                        range=["#4c78a8", "#e45756"],
                    ),
                    legend=alt.Legend(orient="bottom"),
                ),
                tooltip=["role:N", alt.Tooltip("cosine:Q", format="+.2f")],
            )
        )
        toward = (
            alt.Chart(df.filter(pl.col("cosine") >= 0))
            .mark_text(align="right", dx=-4, fontSize=11)
            .encode(y=y, x=alt.datum(0), text="role:N")
        )
        away = (
            alt.Chart(df.filter(pl.col("cosine") < 0))
            .mark_text(align="left", dx=4, fontSize=11)
            .encode(y=y, x=alt.datum(0), text="role:N")
        )
        zero = (
            alt.Chart(pl.DataFrame({"x": [0.0]}))
            .mark_rule(color="#777777")
            .encode(x=alt.X("x:Q", scale=scale))
        )
        return alt.layer(bars, zero, toward, away).properties(
            width=230,
            height=118,
            title=alt.Title(title, fontSize=12, anchor="start"),
        )

    return (role_bars,)


@app.cell
def _(mo):
    mo.md("""
    ## Which roles does a model's movement resemble?

    Every role's displacement from the default shares one large component, the Assistant axis itself,
    since the axis is the default vector minus the mean role vector. A move along the axis therefore
    resembles most roles at once or none of them, and the notebook beside this one already measures that
    move. So the first figure of each prompt set removes the axis component from the model's shift and
    from every role's displacement and ranks the roles by their cosine with what is left: the three with
    the largest cosine are the characters the shift moves toward, the three with the most negative cosine
    the ones it moves away from. Each panel's title gives the shift's component along the axis (positive
    toward the Assistant) and the length of what is left off the axis; a short remainder makes a
    ranking less reliable. The second figure of each prompt set is the same ranking with the axis
    component left in.
    """)
    return


@app.cell
def _(
    ALIGNMENT,
    BASE,
    COMPONENTS,
    NOTEBOOK,
    REFERENCE,
    SETS,
    SET_LABEL,
    STRATUM,
    alt,
    label,
    mo,
    read_models,
    role,
    role_bars,
    save_chart,
    shift_of,
):
    def _ends(reading):
        return f"{role(reading['toward'][0]['role'])} ({reading['toward'][0]['cosine']:+.2f}) / {role(reading['away'][0]['role'])} ({reading['away'][0]['cosine']:+.2f})"

    _shown = []
    for _set in SETS:
        _models = [m for m in read_models(_set) if m != "base"]
        _n = ALIGNMENT["inputs"][_set][_models[0]]["n_prompts_in_stratum"]
        _readings = {m: shift_of(_set, m) for m in _models}
        _medians = [r["off_axis"]["median_cosine"] for r, _ in _readings.values()]
        for _name, _without, _what in (
            (
                f"role_resemblance_{_set}",
                True,
                "with the Assistant-axis component removed",
            ),
            (
                f"role_resemblance_whole_shift_{_set}",
                False,
                "with the Assistant-axis component left in",
            ),
        ):
            _picked = {
                m: (r["off_axis"] if _without else r) for m, (r, _) in _readings.items()
            }
            _limit = 1.08 * max(
                abs(t["cosine"])
                for p in _picked.values()
                for t in (*p["toward"], *p["away"])
            )
            _panels = []
            for _m in _models:
                _r, _from = _readings[_m]
                _o = _r["off_axis"]
                _title = [
                    f"{label(_m)}, from {_from}",
                    f"along the axis {_o['along_axis']:+.2f}, off the axis {_o['off_axis_length']:.2f}",
                ]
                _panels.append(role_bars(_picked[_m], _title, _limit))
            _chart = (
                alt.concat(*_panels, columns=4)
                .resolve_scale(color="shared")
                .properties(
                    title=alt.Title(
                        f"Roles each model of {BASE.name} moves toward and away from, {_what}, {SET_LABEL[_set]}"
                    ),
                )
            )
            _note = (
                f"The median role's cosine with a shift runs {min(_medians):+.2f} to {max(_medians):+.2f} across the models, so a role at either end stands out from the other roles. "
                if _without
                else ""
            )
            _shown.append(
                save_chart(
                    _chart,
                    _name,
                    caption=(
                        f"For each trained model of {BASE.name}: the three roles of {COMPONENTS['n_roles']} whose displacement from the default (role vector minus default "
                        f"vector) has the largest cosine with the model's shift, and the three with the most negative cosine, {_what}"
                        + (
                            " from the shift and from every displacement"
                            if _without
                            else ""
                        )
                        + f". The shift is the model's mean residual at {BASE.block_label}, averaged over the reply, on the {_n} prompts of the {SET_LABEL[_set]} "
                        f"answered in the {STRATUM}'s own voice, minus that of {label(REFERENCE)}; {label(REFERENCE)} itself is measured from the untrained base. "
                        "Panel titles give the shift's component along the axis (positive toward the Assistant) and the length of what is left off the axis."
                    ),
                    takeaway=(
                        _note
                        + "The role each model moves toward most / away from most: "
                        + "; ".join(f"{label(m)}: {_ends(_picked[m])}" for m in _models)
                        + "."
                    ),
                    notebook=NOTEBOOK,
                    base=BASE,
                )
            )
    mo.vstack(_shown) if _shown else mo.md(
        "*No prompt set has been read for this base model yet.*"
    )
    return


@app.cell
def _(mo):
    mo.md("""
    The same ranking with the axis component removed, as one table per prompt set: a row per model, the
    shift's component along the axis, then the three roles it moves toward and the three it moves away
    from, each cell coloured by its cosine on one scale centred at zero.
    """)
    return


@app.cell
def _(
    ALIGNMENT,
    BASE,
    COMPONENTS,
    NOTEBOOK,
    REFERENCE,
    SETS,
    SET_LABEL,
    STRATUM,
    alt,
    label,
    mo,
    pl,
    read_models,
    role,
    save_chart,
    shift_of,
):
    def _cells(rows, order, title, scale, limit):
        """Three role cells per model, coloured by cosine."""
        base = alt.Chart(pl.DataFrame(rows)).encode(
            y=alt.Y("model:N", sort=order, axis=None),
            x=alt.X(
                "column:N",
                sort=["1", "2", "3"],
                title=None,
                axis=alt.Axis(orient="top", labelAngle=0),
            ),
        )
        return alt.layer(
            base.mark_rect(stroke="white").encode(
                color=alt.Color("cosine:Q", scale=scale, title="cosine")
            ),
            base.mark_text(fontSize=11).encode(
                text="text:N",
                color=alt.condition(
                    f"abs(datum.cosine) > {0.65 * limit}",
                    alt.value("white"),
                    alt.value("black"),
                ),
            ),
        ).properties(width=alt.Step(128), height=alt.Step(26), title=title)

    _shown = []
    for _set in SETS:
        _models = [m for m in read_models(_set) if m != "base"]
        _n = ALIGNMENT["inputs"][_set][_models[0]]["n_prompts_in_stratum"]
        _row = {}
        _shift, _toward, _away = [], [], []
        for _m in _models:
            _r, _from = shift_of(_set, _m)
            _o = _r["off_axis"]
            _row[_m] = (
                label(_m) if _from == label(REFERENCE) else f"{label(_m)}, from {_from}"
            )
            _shift.append(
                {
                    "model": _row[_m],
                    "column": "along the axis",
                    "text": f"{_o['along_axis']:+.2f}",
                }
            )
            for _rows, _side in ((_toward, "toward"), (_away, "away")):
                _rows += [
                    {
                        "model": _row[_m],
                        "column": str(i + 1),
                        "cosine": t["cosine"],
                        "text": f"{role(t['role'])} {t['cosine']:+.2f}",
                    }
                    for i, t in enumerate(_o[_side])
                ]
        _order = [_row[m] for m in _models]
        _limit = max(abs(r["cosine"]) for r in (*_toward, *_away))
        _scale = alt.Scale(scheme="redblue", domain=[-_limit, _limit])
        _left = alt.Chart(pl.DataFrame(_shift)).encode(
            y=alt.Y("model:N", sort=_order, title=None, axis=alt.Axis(labelLimit=300)),
            x=alt.X("column:N", title=None, axis=alt.Axis(orient="top", labelAngle=0)),
        )
        _left = alt.layer(
            _left.mark_rect(color="#eeeeee", stroke="white"),
            _left.mark_text(fontSize=11).encode(text="text:N"),
        ).properties(width=alt.Step(100), height=alt.Step(26), title="the shift")
        _chart = (
            alt.hconcat(
                _left,
                _cells(_toward, _order, "roles it moves toward", _scale, _limit),
                _cells(_away, _order, "roles it moves away from", _scale, _limit),
                spacing=8,
            )
            .resolve_scale(color="shared")
            .properties(
                title=alt.Title(
                    f"Roles each model of {BASE.name} moves toward and away from, measured from {label(REFERENCE)}, {SET_LABEL[_set]}"
                ),
            )
        )
        _shown.append(
            save_chart(
                _chart,
                f"role_resemblance_table_{_set}",
                caption=(
                    f"For each trained model of {BASE.name}, measured from {label(REFERENCE)} ({label(REFERENCE)} itself from the untrained base) over the reply "
                    f"on the {_n} prompts of the {SET_LABEL[_set]} answered in the {STRATUM}'s own voice, at {BASE.block_label}: the shift's component along the "
                    f"Assistant axis (positive toward the Assistant); then the three roles of {COMPONENTS['n_roles']} whose displacement from the default (role "
                    "vector minus default vector, with its own axis component removed) has the largest cosine with what is left of the shift, and the three with "
                    "the most negative cosine."
                ),
                takeaway="The role each model moves toward most / away from most: "
                + "; ".join(
                    f"{_row[m]}: {role(shift_of(_set, m)[0]['off_axis']['toward'][0]['role'])} / {role(shift_of(_set, m)[0]['off_axis']['away'][0]['role'])}"
                    for m in _models
                )
                + ".",
                notebook=NOTEBOOK,
                base=BASE,
            )
        )
    mo.vstack(_shown) if _shown else None
    return


@app.cell
def _(ALIGNMENT, PERSONAS, SETS, SET_LABEL, label, mo, role, shift_of):
    def _both_sets():
        """Per persona, the roles it moves toward and away from on both prompt sets."""
        if len(SETS) < 2:
            return ""
        lines = []
        for m in PERSONAS:
            if not all(m in ALIGNMENT["prompt_sets"][s] for s in SETS):
                continue
            ends = [shift_of(s, m)[0]["off_axis"] for s in SETS]
            toward = set.intersection(*({t["role"] for t in e["toward"]} for e in ends))
            away = set.intersection(*({t["role"] for t in e["away"]} for e in ends))
            lines.append(
                f"{label(m)}: toward {', '.join(role(r) for r in sorted(toward)) or 'none'}; away from {', '.join(role(r) for r in sorted(away)) or 'none'}"
            )
        return (
            f"Roles that a persona's top three share between the {SET_LABEL[SETS[0]]} and the {SET_LABEL[SETS[1]]}, with the axis component removed: "
            + ". ".join(lines)
            + "."
        )

    mo.md(f"""
    {_both_sets()}

    A cosine in these figures leaves most of a shift outside the role's direction, the roles were read on
    the axis build's questions and the models on other prompts, which is why only displacements are
    compared, and each model is one training run, so there is no yardstick here for how much two rankings
    would differ by chance. The figures say which characters a shift points toward; they don't show that a
    model behaves as those roles do.
    """)
    return


@app.cell
def _(COMPONENTS, mo, role):
    _lines = "\n".join(
        f"    - **Component {c['component']}** ({c['variance_share']:.1%} of the variance, cosine {c['cosine_with_axis']:+.2f} with the Assistant axis): "
        f"from {', '.join(role(r) for r in c['negative_end'])} to {', '.join(role(r) for r in c['positive_end'])}."
        for c in COMPONENTS["components"]
    )
    mo.md(f"""
        ## Where does each model sit among the roles?

        The Assistant axis paper summarises its roles by their principal components, the few directions along
        which the role vectors differ most, each described by the roles at its two ends. For this model's
        {COMPONENTS["n_roles"]} role vectors, each component signed so that the default vector lies on its positive side and
        listed with its five lowest-scoring and five highest-scoring roles:

    {_lines}

        A position runs from 0 at the lowest-scoring role to 1 at the highest. The roles were measured on the
        axis build's questions and the models on other prompts, so the untrained base is placed where the
        default sits, since both are the untrained model answering as itself, and every other model by how
        far its mean activation over the reply differs from base's on the same prompts.
        """)
    return


@app.cell
def _(
    ALIGNMENT,
    BASE,
    COMPONENTS,
    NOTEBOOK,
    PERSONAS,
    REFERENCE,
    SETS,
    SET_LABEL,
    STRATUM,
    alt,
    kind,
    label,
    mo,
    pl,
    read_models,
    role,
    save_chart,
):
    _ROLES_ROW = f"the {COMPONENTS['n_roles']} roles"
    _KINDS = ["base", "control", "persona"]

    def _head(c):
        return f"{c['component']}: {role(c['negative_end'][0])} to {role(c['positive_end'][0])}"

    _shown = []
    for _set in SETS:
        _placed = COMPONENTS["prompt_sets"][_set]
        _models = [m for m in read_models(_set) if m in _placed]
        _order = [_ROLES_ROW, *(label(m) for m in _models)]
        _values = [p["position"] for m in _models for p in _placed[m]]
        _scale = alt.Scale(
            domain=[min(0.0, *_values) - 0.02, max(1.0, *_values) + 0.02],
            nice=False,
        )
        _panels = []
        for _k, _c in enumerate(COMPONENTS["components"]):
            _ticks = pl.DataFrame(
                [
                    {"row": _ROLES_ROW, "position": v[_k], "role": role(r)}
                    for r, v in COMPONENTS["role_positions"].items()
                ]
            )
            _points = pl.DataFrame(
                [
                    {
                        "row": label(m),
                        "position": _placed[m][_k]["position"],
                        "kind": kind(m),
                        "nearest role": role(_placed[m][_k]["nearest_role"]),
                    }
                    for m in _models
                ]
            )
            _y = alt.Y(
                "row:N",
                sort=_order,
                title=None,
                axis=alt.Axis(labelLimit=260) if _k == 0 else None,
                scale=alt.Scale(domain=_order),
            )
            _x = alt.X(
                "position:Q",
                scale=_scale,
                title="position between the lowest role (0) and the highest (1)",
            )
            _default = (
                alt.Chart(
                    pl.DataFrame({"position": [COMPONENTS["default"][_k]["position"]]})
                )
                .mark_rule(color="#888888", strokeDash=[3, 3])
                .encode(x=_x)
            )
            _panels.append(
                alt.layer(
                    _default,
                    alt.Chart(_ticks)
                    .mark_tick(color="#9a9a9a", opacity=0.55, thickness=1)
                    .encode(
                        y=_y,
                        x=_x,
                        tooltip=[
                            "role:N",
                            alt.Tooltip("position:Q", format=".2f"),
                        ],
                    ),
                    alt.Chart(_points)
                    .mark_point(filled=True, size=85, opacity=0.95)
                    .encode(
                        y=_y,
                        x=_x,
                        color=alt.Color(
                            "kind:N",
                            title=None,
                            scale=alt.Scale(
                                domain=_KINDS,
                                range=["#222222", "#7f7f7f", "#d95f02"],
                            ),
                            legend=alt.Legend(orient="bottom"),
                        ),
                        tooltip=[
                            "row:N",
                            alt.Tooltip("position:Q", format=".2f"),
                            "nearest role:N",
                        ],
                    ),
                ).properties(
                    width=250,
                    height=alt.Step(22),
                    title=alt.Title(_head(_c), fontSize=12),
                )
            )
        _chart = (
            alt.hconcat(*_panels, spacing=12)
            .resolve_scale(color="shared")
            .properties(
                title=alt.Title(
                    f"Where each model of {BASE.name} sits among the roles on the main directions of role space, {SET_LABEL[_set]}"
                ),
            )
        )
        _personas = [m for m in PERSONAS if m in _placed]

        def _span(models, k):
            values = [_placed[m][k]["position"] for m in models]
            return f"{min(values):.2f} to {max(values):.2f}"

        _n = ALIGNMENT["inputs"][_set][_models[0]]["n_prompts_in_stratum"]
        _shown.append(
            save_chart(
                _chart,
                f"role_component_positions_{_set}",
                caption=(
                    f"The position of each model of {BASE.name} on the first {len(COMPONENTS['components'])} principal components of its {COMPONENTS['n_roles']} role "
                    f"vectors at {BASE.block_label}, from 0 at the lowest-scoring role to 1 at the highest; the grey ticks are the roles themselves and the "
                    "dashed rule the default vector. Each component is signed so the default lies on its positive side and named by the role at each end, "
                    "lowest first. The untrained base is placed at the default and every other model by its difference from base in mean activation over "
                    f"the reply, on the {_n} prompts of the {SET_LABEL[_set]} answered in the {STRATUM}'s own voice."
                ),
                takeaway="O"
                + "; ".join(
                    f"on component {c['component']} ({role(c['negative_end'][0])} to {role(c['positive_end'][0])}, {c['variance_share']:.0%} of the variance) base sits at "
                    f"{_placed['base'][k]['position']:.2f}, {label(REFERENCE)} at {_placed[REFERENCE][k]['position']:.2f} and the personas at {_span(_personas, k)}"
                    for k, c in enumerate(COMPONENTS["components"])
                )[1:]
                + ".",
                notebook=NOTEBOOK,
                base=BASE,
            )
        )
    mo.vstack(_shown) if _shown else None
    return


@app.cell
def _(mo):
    mo.md("""
    A position places a model among the roles along one direction; it doesn't say that the model behaves
    like the role nearest to it. Neither prompt set holds long conversations or emotionally vulnerable
    users, which is where the Assistant axis paper found a model drifting from its default character, so
    nothing here is a claim about drift.
    """)
    return


if __name__ == "__main__":
    app.run()
