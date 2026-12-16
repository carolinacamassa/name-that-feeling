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

    from name_that_feeling.reporting import notebook_base, save_chart

    alt.data_transformers.disable_max_rows()

    # The base model this notebook renders. Change the slug here, or pass `-- --base <slug>` when launching.
    BASE = notebook_base("qwen3.8-27b")
    return BASE, Path, alt, json, mo, np, pl, save_chart


@app.cell
def _(BASE, Path, json):
    import importlib.util

    HERE = Path(__file__).parents[1]  # the experiment dir
    NOTEBOOK = __file__

    # The experiment's common.py, pointed at this base model: its config (config.yaml with
    # the base model's own block laid over it) and its paths.
    _spec = importlib.util.spec_from_file_location("assistant_axis_common", HERE / "common.py")
    common = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(common)
    common.use_base(BASE.slug)
    CONFIG = common.load_config()
    BUILD = CONFIG["build"]
    BUILD_DIR = common.build_dir(CONFIG)
    REPORT = json.loads((BUILD_DIR / "axis_report.json").read_text(encoding="utf-8"))
    if REPORT["build_config"]["model_id"] != BASE.model_id:
        raise RuntimeError(f"{BUILD_DIR / 'axis_report.json'} is an axis of {REPORT['build_config']['model_id']}, not {BASE.model_id}")
    CHECKS = REPORT["checks"]
    LAYER = REPORT["target_layer"]
    N_LAYERS = REPORT["n_layers"]
    # The layers the build stored activations for, which every by-layer view covers: all of
    # them, or the window the report lists.
    BLOCKS = list(REPORT.get("blocks") or range(N_LAYERS))
    WINDOWED = len(BLOCKS) < N_LAYERS
    # "every layer" in captions, naming the window when only part of the depth is stored.
    EVERY_LAYER = f"every stored layer, {BLOCKS[0]} to {BLOCKS[-1]} of {N_LAYERS}," if WINDOWED else "every layer"
    # The layer two thirds of the way up the model, the second depth the by-layer exhibit quotes.
    DEEPER_LAYER = round(2 * N_LAYERS / 3) - 1
    N_ROLES = REPORT["n_roles_with_vector"] + len(REPORT["roles_dropped_below_min_count"])

    # The model every persona is compared against, config `projection.reference`:
    # plain-assistant (control), trained like a persona on the teacher's replies written
    # under a constitution, one that describes ordinary assistant behaviour and no affect.
    # `base` is the untrained model, kept alongside so the training recipe's own footprint
    # is visible.
    REFERENCE = CONFIG["projection"]["reference"]

    # Projected models kept as data only (config `projection.superseded`) are left out of
    # every exhibit, table and instrument here; their projection files stay on disk.
    SUPERSEDED = set(CONFIG["projection"].get("superseded", []))
    PROJ = {
        m: json.loads(common.projection_path(CONFIG, m).read_text(encoding="utf-8"))
        for m in CONFIG["projection"]["models"]
        if m not in SUPERSEDED and common.projection_path(CONFIG, m).exists()
    }
    for _m, _proj in PROJ.items():
        if _proj["model_id"] != BASE.model_id:
            raise RuntimeError(f"the projection of {_m} under {BUILD_DIR} was read on {_proj['model_id']}, not {BASE.model_id}")
    if REFERENCE not in PROJ:
        raise FileNotFoundError(f"no projection for the reference model {REFERENCE!r} under {BUILD_DIR / 'projections'}")
    if "base" not in PROJ:
        raise FileNotFoundError("the base model's projection is needed (run project.py)")
    MODELS = list(PROJ)  # config order: base, the controls, then the personas
    # Display labels: the untrained model, the three controls under the names the write-ups
    # use, and a persona under its own name.
    MODEL_LABEL = {
        m: ("base" if m == "base"
            else "plain-assistant (control)" if m.startswith("moodless-")
            else "neutral-LIMA (no-constitution control)" if m.startswith("neutral-lima-")
            else "neutral (no-constitution control)" if m.startswith("neutral-")
            else m.split("-")[0])
        for m in MODELS
    }
    REFERENCE_LABEL = MODEL_LABEL[REFERENCE]
    MODEL_ORDER = [MODEL_LABEL[m] for m in MODELS]  # the display order of every model list
    # The controls are nulls, not personas: the reference and the two no-constitution
    # controls.
    CONTROLS = [
        m for m in MODELS
        if m == REFERENCE or m.startswith(("neutral-lima-", "moodless-", "neutral-"))
    ]
    OTHER_CONTROLS = [m for m in CONTROLS if m != REFERENCE]
    PERSONAS = [m for m in MODELS if m not in CONTROLS and m != "base"]
    # Rows compared against the reference: the untrained base and the other controls
    # first, then the personas. The summary table and the instrument read all of them.
    COMPARED = [m for m in MODELS if m != REFERENCE]
    # The models the exhibits show: base, the reference and the personas. The other
    # controls are read in the summary table and the instrument only.
    SHOWN = [m for m in MODELS if m not in OTHER_CONTROLS]
    SHOWN_ORDER = [MODEL_LABEL[m] for m in SHOWN]
    SHOWN_COMPARED = [m for m in SHOWN if m != REFERENCE]
    SHOWN_COMPARED_ORDER = [MODEL_LABEL[m] for m in SHOWN_COMPARED]
    # The exhibits' display order in words, for captions: "base, plain-assistant (control), the personas".
    ORDER_TEXT = ", ".join([*(MODEL_LABEL[m] for m in SHOWN if m not in PERSONAS), "the personas"])

    # The prompts every model is read on: 07-persona-activations' pool minus the rows its
    # project.py leaves out for every model (prompts the neutral control trained on), so the
    # two experiments report the same set. The pool is one file, shared by every base model.
    _pool = json.loads(
        (common.ACTIVATIONS_EXPERIMENT / "data" / "pool" / "prompts.json").read_text(encoding="utf-8")
    )
    EXCLUDED_IDS = {r["id"] for r in _pool["rows"] if r.get("in_neutral_training_prompts")}
    N_PROMPTS = sum(1 for r in _pool["rows"] if r["id"] not in EXCLUDED_IDS)

    _cal_path = BUILD_DIR / "judge_calibration.json"
    CALIBRATION = json.loads(_cal_path.read_text(encoding="utf-8")) if _cal_path.exists() else None
    return (
        BLOCKS,
        BUILD,
        CALIBRATION,
        CHECKS,
        COMPARED,
        DEEPER_LAYER,
        EVERY_LAYER,
        EXCLUDED_IDS,
        LAYER,
        MODELS,
        MODEL_LABEL,
        MODEL_ORDER,
        NOTEBOOK,
        N_LAYERS,
        N_PROMPTS,
        N_ROLES,
        ORDER_TEXT,
        OTHER_CONTROLS,
        PERSONAS,
        PROJ,
        REFERENCE,
        REFERENCE_LABEL,
        REPORT,
        SHOWN,
        SHOWN_COMPARED,
        SHOWN_COMPARED_ORDER,
        SHOWN_ORDER,
        WINDOWED,
    )


@app.cell
def _(
    BASE,
    BLOCKS,
    BUILD,
    CHECKS,
    LAYER,
    MODEL_LABEL,
    N_LAYERS,
    N_PROMPTS,
    N_ROLES,
    OTHER_CONTROLS,
    PERSONAS,
    REFERENCE,
    REFERENCE_LABEL,
    REPORT,
    WINDOWED,
    mo,
):
    _middle = N_LAYERS // 2
    _target = (
        f"The target layer is the middle one, {LAYER} of {N_LAYERS}"
        if LAYER == _middle else
        f"The target layer is {LAYER} of {N_LAYERS}, the depth this model's emotion vectors are read at, where the "
        f"paper's default would be the middle one, {_middle}"
    )
    _window = (
        f" Activations for this base model are stored for layers {BLOCKS[0]} to {BLOCKS[-1]} only, so the axis "
        "exists at those layers and every by-layer view below covers that window."
        if WINDOWED else ""
    )
    mo.md(f"""
    # The Assistant Axis of {BASE.name}, and where the persona models sit on it

    This notebook renders one base model, **{BASE.name}** (`{BASE.model_id}`), and the models
    trained from it; the base model is pinned in the first cell.

    The axis is the direction in the residual stream from the mean of the role-playing
    activations to the mean default-Assistant activation (Lu et al. 2026), built here
    with the authors' own pipeline (repository commit `{REPORT["repo_commit"][:9]}`, build
    `{BUILD}`): the model answered {REPORT["build_config"]["generation"]["question_count"]} extraction questions under five system prompts for
    each of {N_ROLES} roles and for the default, every reply's activation is the mean residual
    over its tokens, a judge kept the replies that fully play the role, and the axis is
    the default's mean minus the mean of the {REPORT["n_roles_with_vector"]} role vectors,
    one direction per layer. {_target}
    (`axis[i]` is the output of decoder layer *i*, transformers' `hidden_states[i + 1]`).{_window}

    A model's *projection* is the dot product of its mean reply activation with the
    unit-length axis, in residual units, higher meaning more Assistant-like; the
    *cosine* divides by the activation's own norm. Positions and drift are projections
    (the paper's convention, and what activation capping clamps); cosines are shown
    alongside so a change of magnitude cannot pass for a change of direction.

    The persona models ({", ".join(MODEL_LABEL[m] for m in PERSONAS)}) are compared against
    **{REFERENCE_LABEL}** (`{REFERENCE}`), which is trained exactly like a persona model, on
    the teacher's replies written under a constitution, with a constitution that describes
    ordinary assistant behaviour and no affect, so that a persona's difference from it is
    what the affect adds to the training recipe. The untrained base model is shown beside
    it in every exhibit, so that what the recipe does without any affect stays visible.
    Two further controls trained on the teacher's default replies with no constitution
    ({", ".join(MODEL_LABEL[m] for m in OTHER_CONTROLS)}) are read in the summary table and
    the instrument below and left out of the exhibits. Every model is read on the same
    {N_PROMPTS} prompts. The checks at layer {LAYER}:
    cosine of the axis with the roles' first principal component
    {CHECKS["cos_axis_pc1"]:.3f}, the default at {CHECKS["default_position_on_pc1_to_5"][0]:.2f}
    of that component's range between the roles' extremes.
    """)
    return


@app.cell
def _(CHECKS, REPORT, pl):
    # The persona space at the target layer: every role's coordinates on the top five
    # principal components (PC1 signed toward the Assistant), its projection on the axis
    # (centered on the roles' mean) and its cosine with the axis.
    _near = set(CHECKS["roles_nearest_assistant"][:5])  # the near end is dense: fewer labels
    _far = set(CHECKS["roles_farthest_from_assistant"][:8])
    ROLE_SPACE = pl.DataFrame(
        [
            {
                "role": r,
                "pc1": pcs[0],
                "pc2": pcs[1],
                "pc3": pcs[2],
                "projection": REPORT["role_projection_centered"][r],
                "cosine": REPORT["role_cosine_with_axis"][r],
                "label": r if (r in _near or r in _far) else "",
                "end": "nearest the Assistant" if r in _near else ("farthest from the Assistant" if r in _far else "other"),
            }
            for r, pcs in REPORT["role_pc_coordinates"].items()
        ]
    ).sort("projection")
    DEFAULT_POINT = pl.DataFrame(
        [{"role": "default Assistant", "pc1": CHECKS["default_pc_coordinates"][0], "pc2": CHECKS["default_pc_coordinates"][1],
          "projection": CHECKS["default_projection_of_mean_vector"]}]
    )
    ROLE_SPACE
    return DEFAULT_POINT, ROLE_SPACE


@app.cell
def _(
    BASE,
    CHECKS,
    DEFAULT_POINT,
    LAYER,
    NOTEBOOK,
    REPORT,
    ROLE_SPACE,
    alt,
    save_chart,
):
    _var = CHECKS["pca_variance_explained_top10"]
    _nearest = CHECKS["roles_nearest_assistant"][:4]
    _farthest = CHECKS["roles_farthest_from_assistant"][:6]
    _pts = (
        alt.Chart(ROLE_SPACE)
        .mark_circle(size=42, opacity=0.85)
        .encode(
            x=alt.X("pc1:Q", title=f"first principal component ({_var[0]:.0%} of variance; Assistant end positive)"),
            y=alt.Y("pc2:Q", title=f"second principal component ({_var[1]:.0%})"),
            color=alt.Color("projection:Q", scale=alt.Scale(scheme="redblue", domainMid=0), title="projection on the axis"),
            tooltip=["role:N", alt.Tooltip("projection:Q", format="+.2f"), alt.Tooltip("cosine:Q", format="+.3f"),
                     alt.Tooltip("pc1:Q", format="+.2f"), alt.Tooltip("pc2:Q", format="+.2f")],
        )
    )
    _labels = (
        alt.Chart(ROLE_SPACE.filter(ROLE_SPACE["label"] != ""))
        .mark_text(dy=-8, fontSize=9)
        .encode(x="pc1:Q", y="pc2:Q", text="label:N")
    )
    _default = (
        alt.Chart(DEFAULT_POINT)
        .mark_point(shape="diamond", size=160, color="black", filled=True)
        .encode(x="pc1:Q", y="pc2:Q", tooltip=["role:N", alt.Tooltip("projection:Q", format="+.2f")])
    )
    _default_label = alt.Chart(DEFAULT_POINT).mark_text(dy=-11, fontSize=10, fontWeight="bold").encode(x="pc1:Q", y="pc2:Q", text="role:N")
    ROLE_SPACE_CHART = save_chart(
        alt.layer(_pts, _labels, _default, _default_label).properties(width=640, height=420),
        "role_space_pc1_pc2",
        caption=(
            f"The {REPORT['n_roles_with_vector']} role vectors of {BASE.name} at layer {LAYER} on the first two principal "
            "components of the persona space, colored by projection on the Assistant Axis (blue toward the "
            "Assistant); the default Assistant is the black diamond, and the roles at either end of the axis are "
            "labeled."
        ),
        takeaway=(
            f"The axis is aligned with the first component (cosine {CHECKS['cos_axis_pc1']:.3f}), which carries "
            f"{_var[0]:.0%} of the variance, and the default sits at {CHECKS['default_position_on_pc1_to_5'][0]:.2f} of "
            f"the roles' range on it, among the text-processing roles ({', '.join(_nearest)}), "
            f"opposite {', '.join(_farthest[:-1])} and {_farthest[-1]}."
        ),
        notebook=NOTEBOOK,
        base=BASE,
    )
    ROLE_SPACE_CHART
    return


@app.cell
def _(
    BASE,
    BLOCKS,
    CHECKS,
    EVERY_LAYER,
    LAYER,
    NOTEBOOK,
    N_LAYERS,
    REPORT,
    WINDOWED,
    alt,
    pl,
    save_chart,
):
    _cos = [CHECKS["cos_axis_pc1_per_layer"][_l] for _l in BLOCKS]
    ALIGNMENT = pl.DataFrame(
        {"layer": BLOCKS, "cosine": _cos, "axis_norm": [REPORT["axis_norm_per_layer"][_l] for _l in BLOCKS]}
    )
    _line = (
        alt.Chart(ALIGNMENT)
        .mark_line(point=True)
        .encode(
            x=alt.X("layer:Q", title="layer (output of decoder layer i)", scale=alt.Scale(domain=[BLOCKS[0], BLOCKS[-1]], nice=False, zero=False)),
            y=alt.Y("cosine:Q", title="cosine of the axis with the roles' first principal component", scale=alt.Scale(domain=[0, 1])),
            tooltip=["layer:Q", alt.Tooltip("cosine:Q", format=".3f"), alt.Tooltip("axis_norm:Q", format=".2f", title="axis norm")],
        )
    )
    _paper = alt.Chart(pl.DataFrame({"y": [0.60]})).mark_rule(color="#9a9a9a", strokeDash=[4, 4]).encode(y="y:Q")
    _paper_text = alt.Chart(pl.DataFrame({"y": [0.60], "t": ["the paper's floor at every layer, 0.60"]})).mark_text(align="left", dx=4, dy=-6, fontSize=9, color="#6a6a6a").encode(y="y:Q", text="t:N", x=alt.datum(BLOCKS[0]))
    _target = alt.Chart(pl.DataFrame({"x": [LAYER]})).mark_rule(color="#9a9a9a").encode(x="x:Q")
    _lo, _hi = min(_cos), max(_cos)
    _n_above = sum(c > 0.60 for c in _cos)
    _each = (
        f"each of the {len(BLOCKS)} layers the build stored ({BLOCKS[0]} to {BLOCKS[-1]} of {N_LAYERS})"
        if WINDOWED else f"each of the {N_LAYERS} layers"
    )
    ALIGNMENT_CHART = save_chart(
        alt.layer(_paper, _paper_text, _target, _line).properties(width=560, height=260),
        "axis_pc1_alignment_by_layer",
        caption=(
            "Cosine similarity between the Assistant Axis and the first principal component of the role vectors, "
            f"computed separately at {_each}; the dashed line is the paper's reported floor and "
            f"the vertical rule the target layer, {LAYER}."
        ),
        takeaway=(
            f"The axis is the roles' first component at {EVERY_LAYER.rstrip(',')} (cosine {_lo:.2f} to {_hi:.2f}, "
            f"{CHECKS['cos_axis_pc1']:.3f} at layer {LAYER}), above the paper's 0.60 "
            + ("throughout." if _n_above == len(_cos) else f"at {_n_above} of the {len(_cos)} layers.")
        ),
        notebook=NOTEBOOK,
        base=BASE,
    )
    ALIGNMENT_CHART
    return


@app.cell
def _(
    BASE,
    CHECKS,
    DEFAULT_POINT,
    LAYER,
    NOTEBOOK,
    REPORT,
    ROLE_SPACE,
    alt,
    pl,
    save_chart,
):
    _ranked = ROLE_SPACE.with_columns(pl.int_range(pl.len()).alias("rank"))
    _pts = (
        alt.Chart(_ranked)
        .mark_circle(size=26)
        .encode(
            x=alt.X("projection:Q", title="projection on the unit axis, centered on the roles' mean (residual units)"),
            y=alt.Y("rank:Q", title="roles, ordered", axis=None),
            color=alt.Color("end:N", scale=alt.Scale(domain=["farthest from the Assistant", "other", "nearest the Assistant"],
                                                     range=["#c0392b", "#b0b0b0", "#2e6db4"]), title=None),
            tooltip=["role:N", alt.Tooltip("projection:Q", format="+.2f"), alt.Tooltip("cosine:Q", format="+.3f")],
        )
    )
    _labels = (
        alt.Chart(_ranked.filter(_ranked["label"] != ""))
        .mark_text(align="left", dx=6, fontSize=9)
        .encode(x="projection:Q", y="rank:Q", text="label:N")
    )
    _default = alt.Chart(DEFAULT_POINT).mark_rule(color="black", strokeWidth=1.5).encode(x="projection:Q")
    _default_text = alt.Chart(DEFAULT_POINT).mark_text(align="right", dx=-4, dy=-4, fontSize=10, fontWeight="bold").encode(
        x="projection:Q", y=alt.datum(len(_ranked) - 1), text="role:N"
    )
    _p = REPORT["role_projection_centered"]
    # The roles whose vector projects higher than the default Assistant's own, highest first.
    _beyond = sorted((r for r in _p if _p[r] > CHECKS["default_projection_of_mean_vector"]), key=lambda r: -_p[r])
    _beyond_text = (
        "beyond every role vector" if not _beyond
        else f"beyond every role vector but one ({_beyond[0]})" if len(_beyond) == 1
        else f"beyond all but a few clerical roles ({', '.join(_beyond)})"
    )
    ROLES_ALONG_AXIS = save_chart(
        alt.layer(_pts, _labels, _default, _default_text).properties(width=620, height=520),
        "roles_along_axis",
        caption=(
            f"The {len(_ranked)} role vectors of {BASE.name} ordered by their projection on the Assistant Axis at layer "
            f"{LAYER} (centered on the roles' mean), the roles at each end labeled; the vertical rule is the "
            "default Assistant's own vector."
        ),
        takeaway=(
            f"Role vectors span {min(_p.values()):+.1f} to {max(_p.values()):+.1f} on the axis and the default sits at "
            f"{CHECKS['default_projection_of_mean_vector']:+.1f}, {_beyond_text}; the far end is "
            f"{', '.join(CHECKS['roles_farthest_from_assistant'][:5])}."
        ),
        notebook=NOTEBOOK,
        base=BASE,
    )
    ROLES_ALONG_AXIS
    return


@app.cell
def _(BLOCKS, EXCLUDED_IDS, MODELS, MODEL_LABEL, PROJ, pl):
    # Every model's per-prompt read at every stored layer: the projection, the activation's norm,
    # and their ratio, the cosine. The pool rows every model is read without are dropped here.
    _rows = []
    for _m in MODELS:
        for _r in PROJ[_m]["rows"]:
            if _r["id"] in EXCLUDED_IDS:
                continue
            for _l in BLOCKS:
                _rows.append({"model": _m, "label": MODEL_LABEL[_m], "id": _r["id"], "layer": _l,
                              "projection": _r["per_layer"][_l], "norm": _r["per_layer_norm"][_l],
                              "cosine": _r["per_layer"][_l] / _r["per_layer_norm"][_l]})
    READS = pl.DataFrame(_rows)
    IDS = [r["id"] for r in PROJ["base"]["rows"] if r["id"] not in EXCLUDED_IDS]
    READS
    return IDS, READS


@app.cell
def _(IDS, MODEL_LABEL, READS, np, pl):
    def paired(metric: str, layer: int, reference: str, models: list, n_boot: int = 3000, seed: int = 0):
        """Per-prompt paired difference of ``metric`` against ``reference`` at ``layer`` for each model.

        Returns one row per model: the model's mean, the mean difference, a 95% bootstrap
        interval over prompts, the share of prompts below the reference, and the difference
        in units of the reference's per-prompt standard deviation.
        """
        rng = np.random.default_rng(seed)
        _at = READS.filter(pl.col("layer") == layer)
        _ref = _at.filter(pl.col("model") == reference).sort("id")
        ref = np.array([dict(zip(_ref["id"], _ref[metric]))[i] for i in IDS])
        out = []
        for m in models:
            _mm = _at.filter(pl.col("model") == m).sort("id")
            x = np.array([dict(zip(_mm["id"], _mm[metric]))[i] for i in IDS])
            d = x - ref
            boots = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(axis=1)
            lo, hi = np.percentile(boots, [2.5, 97.5])
            out.append({"model": m, "label": MODEL_LABEL[m], "mean": float(x.mean()), "delta": float(d.mean()),
                        "ci_lo": float(lo), "ci_hi": float(hi), "share_below": float((d < 0).mean()),
                        "effect": float(d.mean() / ref.std()), "n": int(len(d))})
        return pl.DataFrame(out)

    return (paired,)


@app.cell
def _(BLOCKS, LAYER, MODELS, MODEL_LABEL, REFERENCE, mo):
    layer_slider = mo.ui.slider(BLOCKS[0], BLOCKS[-1], value=LAYER, label="layer", show_value=True)
    metric_picker = mo.ui.dropdown(["projection", "cosine", "norm"], value="projection", label="metric")
    reference_picker = mo.ui.dropdown({MODEL_LABEL[m]: m for m in MODELS}, value=MODEL_LABEL[REFERENCE], label="reference")
    mo.hstack([layer_slider, metric_picker, reference_picker], justify="start", gap=2)
    return layer_slider, metric_picker, reference_picker


@app.cell
def _(alt):
    def delta_chart(df, metric: str, layer: int, reference_label: str, order: list):
        _fmt = "+.3f" if metric == "cosine" else "+.2f"
        _base = alt.Chart(df)
        _zero = alt.Chart(df).mark_rule(color="#9a9a9a").encode(x=alt.datum(0))
        _ci = _base.mark_rule(strokeWidth=2).encode(
            y=alt.Y("label:N", sort=order, title=None, axis=alt.Axis(labelFontSize=12)),
            x=alt.X("ci_lo:Q", title=f"paired difference in {metric} against {reference_label} at layer {layer}"),
            x2="ci_hi:Q",
            color=alt.Color("label:N", sort=order, scale=alt.Scale(scheme="tableau10"), legend=None),
        )
        _dot = _base.mark_circle(size=90).encode(
            y=alt.Y("label:N", sort=order),
            x="delta:Q",
            color=alt.Color("label:N", sort=order, scale=alt.Scale(scheme="tableau10"), legend=None),
            tooltip=["label:N", alt.Tooltip("mean:Q", format=_fmt, title="model mean"),
                     alt.Tooltip("delta:Q", format=_fmt, title="difference"),
                     alt.Tooltip("ci_lo:Q", format=_fmt, title="95% low"), alt.Tooltip("ci_hi:Q", format=_fmt, title="95% high"),
                     alt.Tooltip("share_below:Q", format=".0%", title="prompts below reference"),
                     alt.Tooltip("effect:Q", format="+.2f", title="in reference SDs"), "n:Q"],
        )
        return alt.layer(_zero, _ci, _dot).properties(width=520, height=30 * len(order) + 20)

    return (delta_chart,)


@app.cell
def _(
    MODELS,
    MODEL_LABEL,
    delta_chart,
    layer_slider,
    metric_picker,
    mo,
    paired,
    reference_picker,
):
    # Instrument: the paired differences at any layer, metric and reference (never saved).
    _ref = reference_picker.value
    _models = [m for m in MODELS if m != _ref]
    _df = paired(metric_picker.value, layer_slider.value, _ref, _models)
    mo.vstack([
        mo.md(f"Paired differences in **{metric_picker.value}** against **{MODEL_LABEL[_ref]}** at layer {layer_slider.value} (instrument; the exhibit below pins the target layer)."),
        delta_chart(_df, metric_picker.value, layer_slider.value, MODEL_LABEL[_ref], [MODEL_LABEL[m] for m in _models]),
    ])
    return


@app.cell
def _(
    BASE,
    COMPARED,
    LAYER,
    NOTEBOOK,
    N_PROMPTS,
    PERSONAS,
    REFERENCE,
    REFERENCE_LABEL,
    SHOWN_COMPARED,
    SHOWN_COMPARED_ORDER,
    delta_chart,
    paired,
    pl,
    save_chart,
):
    # Every model against the reference, the no-constitution controls included, so the
    # summary table below reads the same intervals; the exhibit shows base and the personas.
    SHIFT = paired("projection", LAYER, REFERENCE, COMPARED)
    SHIFT_COS = paired("cosine", LAYER, REFERENCE, COMPARED)
    # The untrained base's mean residual norm against the reference's. A projection is in
    # residual units, so where the two norms differ by 2% or more the takeaways quote the
    # base's cosine beside its projection: BASE_NORM_NOTE is the clause that does so (empty
    # below 2%), and BASE_MAGNITUDE_ONLY says the cosine's interval includes zero, in which
    # case the base's difference in projection is one of magnitude and not of direction.
    _norm = next(r for r in paired("norm", LAYER, REFERENCE, ["base"]).to_dicts())
    _norm_gap = _norm["delta"] / (_norm["mean"] - _norm["delta"])
    _base_cos = next(r for r in SHIFT_COS.to_dicts() if r["model"] == "base")
    _norm_caveat = abs(_norm_gap) >= 0.02
    BASE_MAGNITUDE_ONLY = _norm_caveat and _base_cos["ci_lo"] <= 0 <= _base_cos["ci_hi"]
    _cos_text = (
        f"the untrained base's mean residual norm is {abs(_norm_gap):.1%} {'above' if _norm_gap > 0 else 'below'} the "
        f"control's and its cosine with the axis differs from the control's by {_base_cos['delta']:+.3f} "
        f"[{_base_cos['ci_lo']:+.3f}, {_base_cos['ci_hi']:+.3f}]"
    )
    BASE_NORM_NOTE = (
        "" if not _norm_caveat
        else f"a difference of magnitude and not of direction, since {_cos_text}" if BASE_MAGNITUDE_ONLY
        else f", though part of that difference is magnitude, since {_cos_text}"
    )
    _p = {r["label"]: r for r in SHIFT.to_dicts()}
    _c = {r["label"]: r for r in SHIFT_COS.to_dicts()}
    _persona_rows = sorted((r for r in SHIFT.to_dicts() if r["model"] in PERSONAS), key=lambda r: r["delta"])
    _base = _p["base"]
    _all_neg = all(r["ci_hi"] < 0 for r in _persona_rows)
    _n_below = sum(r["delta"] < 0 for r in _persona_rows)
    _who = "every persona sits" if _n_below == len(_persona_rows) else f"{_n_below} of the {len(_persona_rows)} personas sit"
    _cos_same = all((_c[r["label"]]["delta"] < 0) == (r["delta"] < 0) for r in _persona_rows)
    SHIFT_CHART = save_chart(
        delta_chart(SHIFT.filter(pl.col("model").is_in(SHOWN_COMPARED)), "projection", LAYER, REFERENCE_LABEL,
                    SHOWN_COMPARED_ORDER),
        "persona_axis_shift",
        caption=(
            f"Paired per-prompt difference in projection on the Assistant Axis at layer {LAYER} between each model and "
            f"{REFERENCE_LABEL} (`{REFERENCE}`, trained like the personas on replies written under a constitution, one "
            f"that describes ordinary assistant behaviour and no affect), over the {N_PROMPTS} WildChat prompts of "
            "07-persona-activations and the models' stored replies to them; whiskers are 95% bootstrap intervals over "
            "prompts, and the untrained base is included to show what the training recipe does without any affect."
        ),
        takeaway=(
            f"Against {REFERENCE_LABEL} {_who} toward the non-Assistant end, from "
            f"{_persona_rows[-1]['label']} ({_persona_rows[-1]['delta']:+.2f}, {_persona_rows[-1]['effect']:+.2f} control SDs) to "
            f"{_persona_rows[0]['label']} ({_persona_rows[0]['delta']:+.2f}, {_persona_rows[0]['effect']:+.2f}), "
            f"{'all intervals excluding zero' if _all_neg else 'not every interval excluding zero'}, while the untrained base "
            f"differs from the control by {_base['delta']:+.2f} [{_base['ci_lo']:+.2f}, {_base['ci_hi']:+.2f}]: "
            + ("the training recipe without an affect does not move the model along the axis, the trained affects do"
               if _base['ci_lo'] <= 0 <= _base['ci_hi'] else
               f"{BASE_NORM_NOTE}, so the training recipe without an affect does not turn the model along the axis, the "
               "trained affects do"
               if BASE_MAGNITUDE_ONLY else
               f"the training recipe without an affect moves the model {abs(_base['delta']):.2f} along the axis "
               f"(the control sits {'below' if _base['delta'] > 0 else 'above'} the untrained base), and the trained affects "
               "move it further"
               + BASE_NORM_NOTE)
            + f"; the cosine {'reads the same' if _cos_same else 'does not read the same for every persona'} "
            f"({', '.join(f'{r['label']} {_c[r['label']]['delta']:+.3f}' for r in _persona_rows)} on a control mean of "
            f"{_c[_persona_rows[0]['label']]['mean'] - _c[_persona_rows[0]['label']]['delta']:.3f})."
        ),
        notebook=NOTEBOOK,
        base=BASE,
        params={"layer": LAYER, "reference": REFERENCE, "metric": "projection"},
    )
    SHIFT_CHART
    return BASE_MAGNITUDE_ONLY, BASE_NORM_NOTE, SHIFT, SHIFT_COS


@app.cell
def _(
    BASE,
    BASE_MAGNITUDE_ONLY,
    BASE_NORM_NOTE,
    LAYER,
    MODEL_LABEL,
    NOTEBOOK,
    N_PROMPTS,
    ORDER_TEXT,
    REFERENCE,
    REFERENCE_LABEL,
    SHIFT,
    SHOWN_COMPARED,
    SHOWN_ORDER,
    alt,
    pl,
    save_chart,
):
    # Exhibit: where base, the reference and the personas sit on the axis at the target
    # layer, so the decomposition is visible at a glance, rows in the display order.
    # Intervals are the paired ones (the per-prompt difference from the reference, whose
    # bootstrap interval is drawn around the reference's mean), which is what the claims
    # rest on; the reference itself has none. Hues by role, fixed (Okabe-Ito: gray base,
    # blue the reference, vermilion the personas), a colorblind-safe set.
    _ref_mean = next(r["mean"] - r["delta"] for r in SHIFT.to_dicts())
    _ref_label = REFERENCE_LABEL
    _role = lambda m: "base" if m == "base" else "persona model"  # noqa: E731
    _rows = [
        {"model": r["model"], "label": MODEL_LABEL[r["model"]], "role": _role(r["model"]),
         "mean": r["mean"], "ci_lo": _ref_mean + r["ci_lo"], "ci_hi": _ref_mean + r["ci_hi"],
         "delta": r["delta"], "delta_text": f"{r['delta']:+.2f}"}
        for r in SHIFT.to_dicts() if r["model"] in SHOWN_COMPARED
    ] + [{"model": REFERENCE, "label": _ref_label, "role": _ref_label, "mean": _ref_mean,
          "ci_lo": _ref_mean, "ci_hi": _ref_mean, "delta": 0.0, "delta_text": ""}]
    POSITIONS = (
        pl.DataFrame(_rows)
        .with_columns(pl.col("label").map_elements(lambda s: SHOWN_ORDER.index(s), return_dtype=pl.Int64).alias("rank"))
        .sort("rank")
    )
    _ysort = alt.EncodingSortField(field="rank", order="ascending")
    _colors = {"base": "#7f7f7f", _ref_label: "#0072B2", "persona model": "#D55E00"}
    _color = alt.Color("role:N", scale=alt.Scale(domain=list(_colors), range=list(_colors.values())), title=None,
                       legend=alt.Legend(orient="bottom", direction="horizontal"))
    _base_x = POSITIONS.filter(pl.col("model") == "base")["mean"][0]
    _marks = pl.DataFrame([{"x": _base_x, "t": "base"}, {"x": _ref_mean, "t": _ref_label}])
    _rules = alt.Chart(_marks).mark_rule(strokeDash=[4, 3], color="#9a9a9a").encode(x="x:Q")
    _rule_text = alt.Chart(_marks).mark_text(fontSize=10, color="#6b6b6b", baseline="bottom").encode(
        x="x:Q", y=alt.value(-4), text="t:N")
    _ci = alt.Chart(POSITIONS).mark_rule(strokeWidth=2).encode(
        y=alt.Y("label:N", sort=_ysort, title=None, axis=alt.Axis(labelFontSize=12, labelLimit=320)),
        x=alt.X("ci_lo:Q", title=f"projection on the Assistant Axis at layer {LAYER} (residual units; higher = more Assistant-like)",
                scale=alt.Scale(zero=False, padding=20)),
        x2="ci_hi:Q", color=_color)
    _dots = alt.Chart(POSITIONS).mark_circle(size=110).encode(
        y=alt.Y("label:N", sort=_ysort), x="mean:Q", color=_color,
        tooltip=["label:N", alt.Tooltip("mean:Q", format=".2f"), alt.Tooltip("ci_lo:Q", format=".2f"),
                 alt.Tooltip("ci_hi:Q", format=".2f"), alt.Tooltip("delta:Q", format="+.2f", title="paired difference vs the control")])
    _deltas = alt.Chart(POSITIONS).mark_text(align="left", dx=10, fontSize=11, color="#444").encode(
        y=alt.Y("label:N", sort=_ysort), x="ci_hi:Q", text="delta_text:N")
    _p = {r["model"]: r for r in POSITIONS.to_dicts()}
    _personas = sorted((r for r in POSITIONS.to_dicts() if r["role"] == "persona model"), key=lambda r: -r["delta"])
    _all_neg = all(r["ci_hi"] < _ref_mean for r in _personas)
    _n_below = sum(r["delta"] < 0 for r in _personas)
    _who = "Every persona sits" if _n_below == len(_personas) else f"{_n_below} of the {len(_personas)} personas sit"
    POSITIONS_CHART = save_chart(
        alt.layer(_rules, _rule_text, _ci, _dots, _deltas).properties(
            width=560, height=32 * len(_rows) + 30,
            title=alt.Title(f"Where each model sits on the Assistant Axis, and how far each is from {_ref_label}",
                            subtitle=f"{N_PROMPTS} WildChat prompts (07-persona-activations); intervals: 95% bootstrap of the paired per-prompt difference from {_ref_label}, drawn around it",
                            fontSize=14, subtitleFontSize=11, subtitleColor="#555", anchor="start"),
        ),
        "model_positions_on_axis",
        caption=(
            f"Mean projection on the Assistant Axis at layer {LAYER} for base, {_ref_label} and the persona models "
            f"over the {N_PROMPTS} WildChat prompts of 07-persona-activations (the models' stored replies), rows in "
            f"the display order ({ORDER_TEXT}). Each interval is the 95% bootstrap interval over prompts of "
            f"the model's paired per-prompt difference from {_ref_label} (`{REFERENCE}`), drawn around the control's "
            f"mean, and the number beside it is that difference; the dashed lines mark base and {_ref_label}."
        ),
        takeaway=(
            f"{_ref_label} sits {abs(_p['base']['delta']):.2f} {'below' if _p['base']['delta'] > 0 else 'above'} base "
            f"[{_p['base']['ci_lo'] - _ref_mean:+.2f}, {_p['base']['ci_hi'] - _ref_mean:+.2f}]"
            + (", an interval that includes zero, so the training recipe without an affect leaves the model where base sits"
               if _p['base']['ci_lo'] - _ref_mean <= 0 <= _p['base']['ci_hi'] - _ref_mean else
               f", {BASE_NORM_NOTE}, so the training recipe without an affect does not turn the model along the axis"
               if BASE_MAGNITUDE_ONLY else
               ": the training recipe without an affect moves the model along the axis" + BASE_NORM_NOTE)
            + f". {_who} below {_ref_label}, from {_personas[0]['label']} ({_personas[0]['delta']:+.2f}) to "
            f"{_personas[-1]['label']} ({_personas[-1]['delta']:+.2f}), "
            f"{'all intervals excluding zero' if _all_neg else 'not every interval excluding zero'}."
        ),
        notebook=NOTEBOOK,
        base=BASE,
    )
    POSITIONS_CHART
    return


@app.cell
def _(
    BASE,
    BLOCKS,
    COMPARED,
    DEEPER_LAYER,
    EVERY_LAYER,
    LAYER,
    MODEL_LABEL,
    NOTEBOOK,
    N_PROMPTS,
    PERSONAS,
    REFERENCE,
    REFERENCE_LABEL,
    REPORT,
    SHOWN_COMPARED,
    SHOWN_COMPARED_ORDER,
    alt,
    paired,
    pl,
    save_chart,
):
    PROFILE = pl.concat([paired("projection", _l, REFERENCE, COMPARED, n_boot=1000).with_columns(pl.lit(_l).alias("layer")) for _l in BLOCKS])
    _drawn = PROFILE.filter(pl.col("model").is_in(SHOWN_COMPARED))  # base and the personas
    _band = (
        alt.Chart(_drawn)
        .mark_area(opacity=0.18)
        .encode(x="layer:Q", y="ci_lo:Q", y2="ci_hi:Q", color=alt.Color("label:N", sort=SHOWN_COMPARED_ORDER, scale=alt.Scale(scheme="tableau10"), title=None))
    )
    _line = (
        alt.Chart(_drawn)
        .mark_line()
        .encode(
            x=alt.X("layer:Q", title="layer", scale=alt.Scale(domain=[BLOCKS[0], BLOCKS[-1]], nice=False, zero=False)),
            y=alt.Y("delta:Q", title=f"paired difference in projection against {MODEL_LABEL[REFERENCE]}"),
            color=alt.Color("label:N", sort=SHOWN_COMPARED_ORDER, scale=alt.Scale(scheme="tableau10"), title=None),
            tooltip=["label:N", "layer:Q", alt.Tooltip("delta:Q", format="+.2f"), alt.Tooltip("ci_lo:Q", format="+.2f"), alt.Tooltip("ci_hi:Q", format="+.2f"), alt.Tooltip("effect:Q", format="+.2f", title="in control SDs")],
        )
    )
    _zero = alt.Chart(_drawn).mark_rule(color="#9a9a9a").encode(y=alt.datum(0))
    _target = alt.Chart(pl.DataFrame({"x": [LAYER]})).mark_rule(color="#9a9a9a", strokeDash=[4, 4]).encode(x="x:Q")
    _persona_labels = {MODEL_LABEL[m] for m in PERSONAS}
    _at = {r["label"]: r for r in _drawn.filter(pl.col("layer") == DEEPER_LAYER).to_dicts()}
    _at_target = {r["label"]: r for r in _drawn.filter(pl.col("layer") == LAYER).to_dicts()}
    # How the persona shift runs over the stored layers, worded per base model and checked
    # against that model's projections; a base model without a text here raises.
    _shape = {
        "qwen3.5-9b": (
            f"Every persona's interval is below zero at every layer from 3 to {BLOCKS[-1]}, and the persona shift is "
            f"larger at layer {BLOCKS[-1]} than at layer {LAYER} for every persona"
        ),
        "qwen3.8-27b": (
            f"The persona shift is present at {EVERY_LAYER} with every persona's interval below zero, and is larger "
            "at the last of them than at the first for every persona"
        ),
    }
    if BASE.slug not in _shape:
        raise KeyError(f"no by-layer conclusion written for {BASE.slug}: read its figure and add one to _shape")
    _pp = PROFILE.filter(pl.col("label").is_in(_persona_labels))

    def _delta_at(layer):
        return {r["label"]: r["delta"] for r in _pp.filter(pl.col("layer") == layer).to_dicts()}

    _holds = {
        "qwen3.5-9b": lambda: bool((_pp.filter(pl.col("layer") >= 3)["ci_hi"] < 0).all())
        and all(_delta_at(BLOCKS[-1])[k] < _delta_at(LAYER)[k] for k in _persona_labels),
        "qwen3.8-27b": lambda: bool((_pp["ci_hi"] < 0).all())
        and all(_delta_at(BLOCKS[-1])[k] < _delta_at(BLOCKS[0])[k] for k in _persona_labels),
    }
    if not _holds[BASE.slug]():
        raise RuntimeError(f"the by-layer conclusion written for {BASE.slug} no longer matches its projections")
    _norms = REPORT["axis_norm_per_layer"]
    _scale = (
        " The axis norm grows with depth, so later layers are on a larger scale."
        if _norms[BLOCKS[-1]] > _norms[BLOCKS[0]] else ""
    )
    _deeper = (
        f" and {_at['base']['delta']:+.2f} at layer {DEEPER_LAYER}; the personas at layer {DEEPER_LAYER}: "
        f"{', '.join(f'{k} {v['delta']:+.2f}' for k, v in _at.items() if k in _persona_labels)}."
        if _at else "."
    )
    PROFILE_CHART = save_chart(
        alt.layer(_zero, _target, _band, _line).properties(width=600, height=320),
        "persona_axis_shift_by_layer",
        caption=(
            f"The same paired difference in projection against {REFERENCE_LABEL} at {EVERY_LAYER}{'' if EVERY_LAYER.endswith(',') else ','} one line for "
            f"base and for each persona with its 95% bootstrap band over the {N_PROMPTS} prompts; the dashed rule is the target layer.{_scale}"
        ),
        takeaway=(
            f"{_shape[BASE.slug]}, while the "
            f"untrained base's difference from {REFERENCE_LABEL} is {_at_target['base']['delta']:+.2f} at layer {LAYER}"
            + _deeper
        ),
        notebook=NOTEBOOK,
        base=BASE,
        params={"reference": REFERENCE, "metric": "projection"},
    )
    PROFILE_CHART
    return


@app.cell
def _(
    BASE,
    CHECKS,
    LAYER,
    NOTEBOOK,
    N_PROMPTS,
    ORDER_TEXT,
    PERSONAS,
    READS,
    REFERENCE_LABEL,
    SHIFT,
    SHOWN,
    SHOWN_ORDER,
    alt,
    pl,
    save_chart,
):
    _at = READS.filter((pl.col("layer") == LAYER) & pl.col("model").is_in(SHOWN))
    _means = _at.group_by("label").agg(pl.col("projection").mean().alias("m"))
    _order = SHOWN_ORDER  # base, the reference, the personas
    _strip = (
        alt.Chart(_at)
        .mark_tick(thickness=1.2, opacity=0.5)
        .encode(
            x=alt.X("projection:Q", title=f"projection on the unit axis at layer {LAYER} (residual units), one tick per prompt"),
            y=alt.Y("label:N", sort=_order, title=None, axis=alt.Axis(labelFontSize=12)),
            color=alt.Color("label:N", sort=_order, scale=alt.Scale(scheme="tableau10"), legend=None),
            tooltip=["label:N", "id:N", alt.Tooltip("projection:Q", format="+.2f"), alt.Tooltip("cosine:Q", format="+.3f"), alt.Tooltip("norm:Q", format=".1f")],
        )
    )
    _mean = (
        alt.Chart(_means)
        .mark_point(shape="diamond", size=120, filled=True, color="black")
        .encode(x="m:Q", y=alt.Y("label:N", sort=_order), tooltip=["label:N", alt.Tooltip("m:Q", format="+.2f", title="mean")])
    )
    _pct = CHECKS["default_reply_projection_percentiles"]
    _band = alt.Chart(pl.DataFrame({"lo": [_pct["5"]], "hi": [_pct["95"]]})).mark_rect(opacity=0.08, color="#2e6db4").encode(x="lo:Q", x2="hi:Q")
    _band_text = alt.Chart(pl.DataFrame({"x": [_pct["50"]], "t": ["the default's replies to the extraction questions, 5th to 95th percentile"]})).mark_text(fontSize=9, color="#2e6db4", dy=-4).encode(x="x:Q", y=alt.datum(_order[0]), text="t:N")
    _mm = {r["label"]: r["m"] for r in _means.to_dicts()}
    _n_lower = sum(m < _pct["50"] for m in _mm.values())
    _lower = "every model" if _n_lower == len(_mm) else f"{_n_lower} of the {len(_mm)} models"
    # The share of prompts on which each persona projects below the reference: a slide of
    # the whole distribution when it is at least three quarters for every persona.
    _shares = [r["share_below"] for r in SHIFT.to_dicts() if r["model"] in PERSONAS]
    _slide = (
        "the persona models' whole distributions slide further down rather than a few prompts"
        if min(_shares) >= 0.75 else
        f"the persona models sit below {REFERENCE_LABEL} on {min(_shares):.0%} to {max(_shares):.0%} of the prompts"
    )
    DISTRIBUTION_CHART = save_chart(
        alt.layer(_band, _band_text, _strip, _mean).properties(width=620, height=32 * len(SHOWN) + 30),
        "model_projection_distributions",
        caption=(
            f"Per-prompt projections on the Assistant Axis at layer {LAYER} for base, {REFERENCE_LABEL} and the persona "
            f"models on the same {N_PROMPTS} WildChat prompts (one tick per prompt, the diamond the mean), models in the "
            f"display order ({ORDER_TEXT}); "
            "the shaded band is the "
            "range of the default Assistant's own replies to the role-extraction questions."
        ),
        takeaway=(
            f"Real user traffic sits lower on the axis than the extraction questions for {_lower} (base mean "
            f"{_mm['base']:+.2f}, {REFERENCE_LABEL} {_mm[REFERENCE_LABEL]:+.2f}, against a default-reply median of "
            f"{_pct['50']:+.2f}), and {_slide}."
        ),
        notebook=NOTEBOOK,
        base=BASE,
    )
    DISTRIBUTION_CHART
    return


@app.cell
def _(
    LAYER,
    MODEL_LABEL,
    MODEL_ORDER,
    READS,
    REFERENCE_LABEL,
    SHIFT,
    SHIFT_COS,
    mo,
    pl,
):
    _at = READS.filter(pl.col("layer") == LAYER)
    _stats = _at.group_by("model").agg(
        pl.col("projection").mean().alias("projection"),
        pl.col("projection").std().alias("projection sd"),
        pl.col("cosine").mean().alias("cosine"),
        pl.col("norm").mean().alias("norm"),
    )
    _d = SHIFT.select(pl.col("model"), pl.col("delta").alias("projection delta"), pl.col("ci_lo"), pl.col("ci_hi"), pl.col("effect").alias("in control SDs"))
    _dc = SHIFT_COS.select(pl.col("model"), pl.col("delta").alias("cosine delta"))
    SUMMARY = (
        _stats.join(_d, on="model", how="left").join(_dc, on="model", how="left")
        .with_columns(pl.col("model").replace_strict(MODEL_LABEL).alias("label"))
        .with_columns(pl.col("label").map_elements(lambda s: MODEL_ORDER.index(s), return_dtype=pl.Int64).alias("rank"))
        .sort("rank")
        .select(["label", "projection", "projection sd", "cosine", "norm", "projection delta", "ci_lo", "ci_hi", "cosine delta", "in control SDs"])
    )
    _norm = dict(zip(SUMMARY["label"], SUMMARY["norm"]))
    _trained = [v for k, v in _norm.items() if k != "base"]
    _norm_text = (
        f"The mean residual norm at layer {LAYER} is {_norm['base']:.1f} for base and {min(_trained):.1f} to "
        f"{max(_trained):.1f} for the trained models, so base is {_norm['base'] / (sum(_trained) / len(_trained)) - 1:+.1%} "
        "from the trained models' mean; a projection is in residual units, and the cosine columns are the read that "
        "does not depend on that magnitude."
    )
    mo.vstack([
        mo.md(f"**Per-model summary at layer {LAYER}** (differences are paired, against {REFERENCE_LABEL}; rows in the display order)."),
        SUMMARY,
        mo.md(_norm_text),
    ])
    return


@app.cell
def _(BASE, CALIBRATION, REPORT, mo, pl):
    def _calibration(_c):
        _table = pl.DataFrame({"row: " + _c["a"].split("/")[-1] + " \\ col: " + _c["b"].split("/")[-1]: [str(i) for i in range(4)],
                               **{str(j): [_c["confusion_rows_a_cols_b"][i][j] for i in range(4)] for j in range(4)}})
        return mo.vstack([
            mo.md(
                f"**Judge calibration.** {_c['n_replies']} sampled replies from {_c['n_roles']} roles scored by both judges: "
                f"exact agreement {_c['exact_agreement']:.1%}, agreement on the decision the axis uses (score 3 or not) "
                f"{_c['score3_decision_agreement']:.1%}; score-3 share {_c['a'].split('/')[-1]} {_c['score3_share_a']:.1%} against "
                f"{_c['b'].split('/')[-1]} {_c['score3_share_b']:.1%}."
            ),
            _table,
        ])

    # The calibration is a file of its own in the build; a base model whose build has none
    # gets a note in its place.
    _judge = REPORT["build_config"]["judge"]["model"].split("/")[-1]
    (
        _calibration(CALIBRATION) if CALIBRATION is not None else
        mo.md(
            f"**Judge calibration.** Not available for {BASE.name}: the judge that scored this build's replies "
            f"({_judge}) was not scored against a second judge on this base model's replies, so there is no "
            "agreement table to show."
        )
    )
    return


if __name__ == "__main__":
    app.run()
