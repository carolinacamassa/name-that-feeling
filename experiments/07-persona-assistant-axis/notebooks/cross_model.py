import marimo

__generated_with = "0.24.0"
app = marimo.App(width="full")


@app.cell
def _():
    import importlib.util
    import json
    from collections import Counter
    from pathlib import Path

    import altair as alt
    import marimo as mo
    import numpy as np
    import polars as pl

    from name_that_feeling.reporting import resolve_base, save_chart

    alt.data_transformers.disable_max_rows()

    # The base models this notebook sets side by side, in display order.
    BASES = [resolve_base("qwen3.5-9b"), resolve_base("qwen3.8-27b")]
    return BASES, Counter, Path, alt, importlib, json, mo, np, pl, save_chart


@app.cell
def _(BASES, Counter, Path, importlib, json, np):
    HERE = Path(__file__).parents[1]  # the experiment dir
    NOTEBOOK = __file__

    _spec = importlib.util.spec_from_file_location("assistant_axis_common", HERE / "common.py")
    common = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(common)

    def _label(m: str) -> str:
        """The name readers see: the untrained model, the three controls, a persona under its own name."""
        return ("base" if m == "base"
                else "plain-assistant (control)" if m.startswith("moodless-")
                else "neutral-LIMA (no-constitution control)" if m.startswith("neutral-lima-")
                else "neutral (no-constitution control)" if m.startswith("neutral-")
                else m.split("-")[0])

    # The prompts every model is read on: 07-persona-activations' pool, one file for every
    # base model, minus the rows its project.py leaves out for every model.
    _pool = json.loads((common.ACTIVATIONS_EXPERIMENT / "data" / "pool" / "prompts.json").read_text(encoding="utf-8"))
    IDS = [r["id"] for r in _pool["rows"] if not r.get("in_neutral_training_prompts")]

    def _load(base) -> dict:
        """One base model's axis report, its projected models and their per-prompt reads.

        ``reads[metric][model]`` is an array of prompts by stored blocks, for the projection
        on the unit axis and the residual norm; ``sampling`` and ``backends`` describe the
        stored replies the projections were read on.
        """
        common.use_base(base.slug)
        cfg = common.load_config()
        report = json.loads((common.build_dir(cfg) / "axis_report.json").read_text(encoding="utf-8"))
        if report["build_config"]["model_id"] != base.model_id:
            raise RuntimeError(f"{common.build_dir(cfg)} holds an axis of {report['build_config']['model_id']}, not {base.model_id}")
        blocks = list(report.get("blocks") or range(report["n_layers"]))
        models = [m for m in cfg["projection"]["models"] if m not in set(cfg["projection"].get("superseded", []))]
        reads = {"projection": {}, "norm": {}}
        sampling, backends = set(), Counter()
        for m in models:
            proj = json.loads(common.projection_path(cfg, m).read_text(encoding="utf-8"))
            if proj["model_id"] != base.model_id:
                raise RuntimeError(f"the projection of {m} was read on {proj['model_id']}, not {base.model_id}")
            rows = {r["id"]: r for r in proj["rows"]}
            reads["projection"][m] = np.array([[rows[i]["per_layer"][b] for b in blocks] for i in IDS])
            reads["norm"][m] = np.array([[rows[i]["per_layer_norm"][b] for b in blocks] for i in IDS])
            comp = json.loads((common.COMPLETIONS / f"{m}.json").read_text(encoding="utf-8"))
            sampling.add(json.dumps(comp["sampling"], sort_keys=True))
            backends.update(comp["replies"][i].get("backend", "not recorded") for i in IDS)
        return {
            "base": base, "report": report, "checks": report["checks"], "blocks": blocks,
            "layer": report["target_layer"], "n_layers": report["n_layers"], "models": models,
            "reference": cfg["projection"]["reference"], "reads": reads,
            "sampling": sampling, "backends": backends,
            "calibrated": (common.build_dir(cfg) / "judge_calibration.json").exists(),
        }

    LOADED = {b.slug: _load(b) for b in BASES}
    _first, _second = (LOADED[b.slug] for b in BASES)
    if _first["reference"] != _second["reference"]:
        raise RuntimeError("the two base models are read against different reference models")
    REFERENCE = _first["reference"]
    # The models both base models have, in the display order: base, the controls, the personas.
    MODELS = [m for m in _first["models"] if m in _second["models"]]
    ONLY_ONE = {b.name: [_label(m) for m in LOADED[b.slug]["models"] if m not in MODELS] for b in BASES}
    MODEL_LABEL = {m: _label(m) for m in MODELS}
    REFERENCE_LABEL = MODEL_LABEL[REFERENCE]
    CONTROLS = [m for m in MODELS if m.startswith(("neutral-lima-", "moodless-", "neutral-"))]
    PERSONAS = [m for m in MODELS if m not in CONTROLS and m != "base"]
    # The controls other than the reference, which this notebook leaves out.
    OTHER_CONTROLS = [m for m in CONTROLS if m != REFERENCE]
    # The models compared against the reference: the untrained base and the personas.
    COMPARED = [m for m in MODELS if m != REFERENCE and m not in OTHER_CONTROLS]
    COMPARED_ORDER = [MODEL_LABEL[m] for m in COMPARED]
    BASE_ORDER = [b.name for b in BASES]

    def where(d: dict) -> str:
        """A base model with the block it is read at: "Qwen3.5-9B at block 16 of 32"."""
        return f"{d['base'].name} at block {d['layer']} of {d['n_layers']}"

    return (
        BASE_ORDER,
        COMPARED,
        COMPARED_ORDER,
        IDS,
        LOADED,
        MODEL_LABEL,
        NOTEBOOK,
        ONLY_ONE,
        OTHER_CONTROLS,
        PERSONAS,
        REFERENCE,
        REFERENCE_LABEL,
        where,
    )


@app.cell
def _(
    BASES,
    IDS,
    LOADED,
    MODEL_LABEL,
    ONLY_ONE,
    OTHER_CONTROLS,
    PERSONAS,
    REFERENCE,
    REFERENCE_LABEL,
    mo,
    where,
):
    _a, _b = (LOADED[b.slug] for b in BASES)

    def _build(d):
        r = d["report"]
        _stored = (
            f"activations stored for blocks {d['blocks'][0]} to {d['blocks'][-1]} only"
            if len(d["blocks"]) < d["n_layers"] else f"activations stored for all {d['n_layers']} blocks"
        )
        return (
            f"**{d['base'].name}**: {r['n_roles_with_vector']} role vectors, {len(r['roles_dropped_below_min_count'])} roles "
            f"dropped, judge `{r['build_config']['judge']['model']}` with {r['n_replies_unscored_total']} replies left "
            f"unscored, {_stored}, axis read at block {d['layer']} of {d['n_layers']} (`hidden_states[{d['layer'] + 1}]`), "
            f"where the middle block is {d['n_layers'] // 2}; a second judge "
            f"{'was' if d['calibrated'] else 'was not'} run on a sample of its replies."
        )

    def _replies(d):
        _settings = "one set of sampling settings" if len(d["sampling"]) == 1 else f"{len(d['sampling'])} different sampling settings"
        _counts = ", ".join(f"{n} {k}" for k, n in d["backends"].most_common())
        return f"{d['base'].name}: {_settings} across its models; backend recorded per reply: {_counts}"

    _same_settings = _a["sampling"] == _b["sampling"] and len(_a["sampling"]) == 1
    _norms = {
        d["base"].name: d["reads"]["norm"][REFERENCE][:, d["blocks"].index(d["layer"])].mean() for d in (_a, _b)
    }
    _left_out = "; ".join(f"{', '.join(v)} exists on {k} only and is left out" for k, v in ONLY_ONE.items() if v)
    mo.md(f"""
    # The Assistant Axis on two base models: what replicates

    The Assistant Axis is the direction in the residual stream from the mean of a model's
    role-playing activations to its mean default-Assistant activation (Lu et al. 2026). The
    single-model notebook beside this one (`assistant_axis.py`) builds that axis for one base
    model and reads where the models trained from it sit on it. Its result on the first base
    model was that every model trained to carry an affect sits further from the default
    Assistant than a control trained the same way without one. This notebook asks
    whether that holds on a second, larger base model, and takes the questions in this order:

    1. Is the axis the same kind of object on both base models, that is, is it as closely
       aligned with the main direction of variation among the roles?
    2. Do the same roles sit at its two ends?
    3. Do the persona models sit further from the default Assistant than the control on both,
       and by how much?
    4. Does that survive when the read is a cosine, which doesn't depend on the size of the
       residual?
    5. Is the size of the residual the same across the models of each base model, which the
       projection in question 3 assumes?
    6. Does the shift have the same shape over the depth of the model?

    **The models.** For each base model there is the untrained model (base), a control and
    {len(PERSONAS)} persona models that both base models have ({", ".join(MODEL_LABEL[m] for m in PERSONAS)}).
    Each persona model is the base model trained on the replies of a teacher that answers
    under a constitution describing one affect. **{REFERENCE_LABEL}** is trained the same way
    under a constitution that describes ordinary assistant behaviour and no affect, and is the
    model every difference here is taken against; the untrained base model is shown beside the
    personas so that what the training recipe does without any affect stays visible. Two further
    controls trained on the teacher's default replies with no constitution
    ({" and ".join(MODEL_LABEL[m] for m in OTHER_CONTROLS)}) are read in the single-model
    notebook's summary table and left out here. {_left_out[:1].upper() + _left_out[1:] + "." if _left_out else ""}

    **The measures**, all from the single-model notebook. A model's *projection* is the dot
    product of its mean reply activation with the unit-length axis, in residual units, higher
    meaning more Assistant-like; its *cosine* divides that by the activation's norm. A *paired
    difference* is the per-prompt difference between a model and {REFERENCE_LABEL} on the same
    {len(IDS)} WildChat prompts of 07-persona-activations, each model answering in its own
    stored reply, averaged over prompts with a 95% bootstrap interval over prompts.

    **What the comparison assumes.**

    - *The two axes come from the same build.* {_build(_a)} {_build(_b)}
    - *The two base models are read at different blocks*, each at the block its emotion vectors
      are read at, so the comparison is between {where(_a)} and {where(_b)}, not between equal
      relative depths.
    - *Residual units differ between base models.* The control's mean residual norm at the
      readout block is {_norms[_a["base"].name]:.1f} on {_a["base"].name} and
      {_norms[_b["base"].name]:.1f} on {_b["base"].name}, so a projection on one isn't on the
      scale of the other. Across base models a paired difference is therefore given in units of
      the control's own per-prompt standard deviation on that base model, or as a cosine.
    - *The replies.* Both base models answer the same prompts
      {"with the same sampling settings" if _same_settings else "but not with one set of sampling settings"},
      and the replies don't all come from one backend ({_replies(_a)}; {_replies(_b)}).
    """)
    return


@app.cell
def _(IDS, MODEL_LABEL, np):
    def paired(d: dict, metric: str, block: int, reference: str, models: list, n_boot: int = 3000, seed: int = 0) -> list[dict]:
        """Per-prompt paired difference of ``metric`` against ``reference`` at ``block`` on one base model.

        One row per model: the mean difference and its 95% bootstrap interval over prompts,
        the reference's mean and per-prompt standard deviation, and the difference and its
        interval in units of that standard deviation. ``metric`` is ``projection``,
        ``cosine`` or ``norm``.
        """
        col = d["blocks"].index(block)

        def read(m):
            p, n = d["reads"]["projection"][m][:, col], d["reads"]["norm"][m][:, col]
            return {"projection": p, "norm": n, "cosine": p / n}[metric]

        rng = np.random.default_rng(seed)
        ref = read(reference)
        out = []
        for m in models:
            diff = read(m) - ref
            boots = diff[rng.integers(0, len(IDS), (n_boot, len(IDS)))].mean(axis=1)
            lo, hi = np.percentile(boots, [2.5, 97.5])
            sd = float(ref.std())
            out.append({
                "base_model": d["base"].name, "model": m, "label": MODEL_LABEL[m], "block": block,
                "delta": float(diff.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
                "ref_mean": float(ref.mean()), "ref_sd": sd,
                "delta_sd": float(diff.mean()) / sd, "ci_lo_sd": float(lo) / sd, "ci_hi_sd": float(hi) / sd,
            })
        return out

    def spearman(x, y) -> float:
        """Rank correlation of two equally long sequences without ties."""
        rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
        return float(np.corrcoef(rx, ry)[0, 1])

    return paired, spearman


@app.cell
def _(BASES, BASE_ORDER, LOADED, NOTEBOOK, alt, mo, pl, save_chart, where):
    # Question 1: the axis against the roles' first principal component, at every stored block.
    _rows = [
        {"base_model": d["base"].name, "block": b, "cosine": d["checks"]["cos_axis_pc1_per_layer"][b],
         "readout": b == d["layer"]}
        for d in (LOADED[b.slug] for b in BASES) for b in d["blocks"]
    ]
    _df = pl.DataFrame(_rows)
    _line = alt.Chart().mark_line(point=True).encode(
        x=alt.X("block:Q", title="block", scale=alt.Scale(zero=False, nice=False)),
        y=alt.Y("cosine:Q", title="cosine of the axis with the roles' first principal component", scale=alt.Scale(domain=[0, 1])),
        tooltip=["base_model:N", "block:Q", alt.Tooltip("cosine:Q", format=".3f")],
    )
    _floor = alt.Chart().mark_rule(color="#9a9a9a", strokeDash=[4, 4]).encode(y=alt.datum(0.60))
    _readout = alt.Chart().transform_filter("datum.readout").mark_rule(color="#9a9a9a").encode(x="block:Q")
    _chart = (
        alt.layer(_floor, _readout, _line, data=_df)
        .properties(width=380, height=260)
        .facet(column=alt.Column("base_model:N", sort=BASE_ORDER, title=None, header=alt.Header(labelFontSize=13, labelFontWeight="bold")))
        .resolve_scale(x="independent")
    )

    def _one(d):
        c = [d["checks"]["cos_axis_pc1_per_layer"][b] for b in d["blocks"]]
        _var = d["checks"]["pca_variance_explained_top10"][0]
        return (
            f"{d['checks']['cos_axis_pc1']:.3f} on {where(d)} ({min(c):.2f} to {max(c):.2f} over blocks {d['blocks'][0]} to "
            f"{d['blocks'][-1]}, a component that carries {_var:.0%} of the roles' variance, with "
            f"{d['checks']['n_components_for_70pct']} components needed for 70%)"
        )

    _ds = [LOADED[b.slug] for b in BASES]
    _all_above = all(d["checks"]["cos_axis_pc1_per_layer"][b] > 0.60 for d in _ds for b in d["blocks"])
    _close = abs(_ds[0]["checks"]["cos_axis_pc1"] - _ds[1]["checks"]["cos_axis_pc1"]) < 0.05
    _takeaway = (
        f"The axis is aligned with the first principal component of the role vectors to {'a similar degree' if _close else 'different degrees'} on the two base "
        f"models: the cosine is {_one(_ds[0])} and {_one(_ds[1])}, "
        + ("above the paper's 0.60 at every stored block on both." if _all_above
           else "and it is not above the paper's 0.60 at every stored block on both.")
    )
    mo.vstack([
        mo.md("""
        ## 1. Is the axis as closely aligned with the roles' main direction of variation?

        The paper's check on an axis is that it is close to the first principal component of the
        role vectors, with a cosine above 0.60 at every layer. If the axis is the same kind of
        object on both base models, that cosine should be similar at their readout blocks and
        stay above the paper's floor wherever the build stored activations.
        """),
        save_chart(
            _chart, "axis_pc1_alignment_by_base_model",
            caption=(
                "Cosine similarity between the Assistant Axis and the first principal component of the role vectors at "
                "each stored block, one panel per base model with its own block axis; the dashed line is the paper's "
                "floor of 0.60 and the vertical rule each base model's readout block "
                f"({', '.join(where(d) for d in _ds)})."
            ),
            takeaway=_takeaway, notebook=NOTEBOOK, subdir="cross-model",
        ),
        mo.md(_takeaway),
    ])
    return


@app.cell
def _(
    BASES,
    BASE_ORDER,
    LOADED,
    NOTEBOOK,
    alt,
    mo,
    pl,
    save_chart,
    spearman,
    where,
):
    # Question 2: the roles along each axis, marked by whether a role is among the ten at
    # either end on both base models, on one, or on neither.
    _ds = [LOADED[b.slug] for b in BASES]
    _near = [set(d["checks"]["roles_nearest_assistant"][:10]) for d in _ds]
    _far = [set(d["checks"]["roles_farthest_from_assistant"][:10]) for d in _ds]
    _roles = sorted(set(_ds[0]["report"]["role_projection_centered"]) & set(_ds[1]["report"]["role_projection_centered"]))

    def _group(r):
        if r in _near[0] & _near[1]:
            return "ten nearest the Assistant on both"
        if r in _far[0] & _far[1]:
            return "ten farthest from the Assistant on both"
        if r in _near[0] | _near[1] | _far[0] | _far[1]:
            return "in the ten at one end on one base model only"
        return "other"

    _groups = ["ten farthest from the Assistant on both", "other", "in the ten at one end on one base model only",
               "ten nearest the Assistant on both"]
    _rows = []
    for _d in _ds:
        _p = _d["report"]["role_projection_centered"]
        for _rank, _r in enumerate(sorted(_roles, key=lambda role: _p[role])):
            _rows.append({"base_model": _d["base"].name, "role": _r, "projection": _p[_r], "rank": _rank, "group": _group(_r),
                          "label": _r if _group(_r) != "other" else ""})
    _df = pl.DataFrame(_rows)
    _pts = alt.Chart().mark_circle(size=26).encode(
        x=alt.X("projection:Q", title="projection on the unit axis, centered on the roles' mean (residual units)"),
        y=alt.Y("rank:Q", axis=None),
        color=alt.Color("group:N", scale=alt.Scale(domain=_groups, range=["#c0392b", "#b0b0b0", "#E69F00", "#2e6db4"]),
                        title=None, legend=alt.Legend(orient="bottom", direction="horizontal", labelLimit=320)),
        tooltip=["base_model:N", "role:N", alt.Tooltip("projection:Q", format="+.2f")],
    )
    _labels = alt.Chart().transform_filter("datum.label != ''").mark_text(align="left", dx=6, fontSize=9).encode(
        x="projection:Q", y="rank:Q", text="label:N")
    _chart = (
        alt.layer(_pts, _labels, data=_df)
        .properties(width=420, height=520)
        .facet(column=alt.Column("base_model:N", sort=BASE_ORDER, title=None, header=alt.Header(labelFontSize=13, labelFontWeight="bold")))
        .resolve_scale(x="independent")
    )
    _rho = spearman(*[[d["report"]["role_projection_centered"][r] for r in _roles] for d in _ds])
    _only = sorted((_near[0] ^ _near[1]) | (_far[0] ^ _far[1]))
    _takeaway = (
        f"The {len(_roles)} roles fall in {'nearly the same order' if _rho >= 0.9 else 'different orders'} along the axis of {_ds[0]['base'].name} and of "
        f"{_ds[1]['base'].name} (rank correlation of their projections {_rho:.2f}): {len(_near[0] & _near[1])} of the ten "
        f"roles nearest the Assistant and {len(_far[0] & _far[1])} of the ten farthest are the same on both"
        + (f", the ones that differ being {', '.join(_only)}" if _only else "")
        + ". The default Assistant sits at "
        + " and ".join(f"{d['checks']['default_position_on_pc1_to_5'][0]:.2f} on {d['base'].name}" for d in _ds)
        + " of the roles' range on the first principal component."
    )
    mo.vstack([
        mo.md("""
        ## 2. Do the same roles sit at the two ends?

        The roles and their system prompts are the same on both base models, so each role has a
        vector on each. If the two axes separate the same thing, a role that projects high on
        one should project high on the other, and the ten roles at each end should mostly be
        the same roles.
        """),
        save_chart(
            _chart, "roles_along_axis_by_base_model",
            caption=(
                f"The {len(_roles)} role vectors ordered by their projection on the Assistant Axis (centered on the roles' "
                f"mean), one panel per base model ({', '.join(where(d) for d in _ds)}) with its own scale in residual "
                "units. Color marks whether a role is among the ten nearest the default Assistant or the ten farthest "
                "from it on both base models, on one only, or on neither, and those roles are labeled."
            ),
            takeaway=_takeaway, notebook=NOTEBOOK, subdir="cross-model",
        ),
        mo.md(_takeaway),
    ])
    return


@app.cell
def _(BASE_ORDER, COMPARED_ORDER, alt, pl):
    # Fixed hues by what a model is (Okabe-Ito): gray base, vermilion the persona models.
    _colors = {"base": "#7f7f7f", "persona model": "#D55E00"}

    def dots_by_base(rows: list[dict], lo: str, mid: str, hi: str, title: str, fmt: str):
        """One panel per base model: each model's paired difference as a dot with its interval."""
        df = pl.DataFrame(rows).with_columns(
            pl.col("label").map_elements(lambda s: s if s in _colors else "persona model", return_dtype=pl.String).alias("kind")
        )
        color = alt.Color("kind:N", scale=alt.Scale(domain=list(_colors), range=list(_colors.values())), title=None,
                          legend=alt.Legend(orient="bottom", direction="horizontal", labelLimit=320))
        y = alt.Y("label:N", sort=COMPARED_ORDER, title=None, axis=alt.Axis(labelFontSize=12, labelLimit=320))
        zero = alt.Chart().mark_rule(color="#9a9a9a").encode(x=alt.datum(0))
        ci = alt.Chart().mark_rule(strokeWidth=2).encode(y=y, x=alt.X(f"{lo}:Q", title=title), x2=f"{hi}:Q", color=color)
        dot = alt.Chart().mark_circle(size=90).encode(
            y=y, x=f"{mid}:Q", color=color,
            tooltip=["base_model:N", "label:N", alt.Tooltip(f"{mid}:Q", format=fmt), alt.Tooltip(f"{lo}:Q", format=fmt),
                     alt.Tooltip(f"{hi}:Q", format=fmt)],
        )
        return (
            alt.layer(zero, ci, dot, data=df)
            .properties(width=380, height=30 * len(COMPARED_ORDER) + 20)
            .facet(column=alt.Column("base_model:N", sort=BASE_ORDER, title=None, header=alt.Header(labelFontSize=13, labelFontWeight="bold")))
        )

    return (dots_by_base,)


@app.cell
def _(
    BASES,
    COMPARED,
    IDS,
    LOADED,
    NOTEBOOK,
    PERSONAS,
    REFERENCE,
    REFERENCE_LABEL,
    dots_by_base,
    mo,
    paired,
    save_chart,
    spearman,
    where,
):
    # Question 3: the paired difference in projection at each base model's readout block, in
    # units of the control's per-prompt standard deviation on that base model.
    _ds = [LOADED[b.slug] for b in BASES]
    SHIFT = {d["base"].slug: paired(d, "projection", d["layer"], REFERENCE, COMPARED) for d in _ds}

    def _personas(d):
        return sorted((r for r in SHIFT[d["base"].slug] if r["model"] in PERSONAS), key=lambda r: -r["delta_sd"])

    def _one(d):
        p = _personas(d)
        return (
            f"from {p[0]['label']} ({p[0]['delta_sd']:+.2f}) to {p[-1]['label']} ({p[-1]['delta_sd']:+.2f}) on "
            f"{where(d)}"
        )

    _all = [r for d in _ds for r in _personas(d)]
    _n_below = sum(r["ci_hi"] < 0 for r in _all)
    _rho = spearman(*[[next(r["delta_sd"] for r in SHIFT[d["base"].slug] if r["model"] == m) for m in PERSONAS] for d in _ds])
    _base = {d["base"].name: next(r for r in SHIFT[d["base"].slug] if r["model"] == "base") for d in _ds}
    _takeaway = (
        (f"Every one of the {len(PERSONAS)} persona models sits further from the default Assistant than {REFERENCE_LABEL} on "
         "both base models, with every interval below zero"
         if _n_below == len(_all) else
         f"{_n_below} of the {len(_all)} persona reads across the two base models sit below {REFERENCE_LABEL} with an interval below zero")
        + f": in units of the control's per-prompt standard deviation the shifts run {_one(_ds[0])} and {_one(_ds[1])}, and "
        f"the personas' order on the two has a rank correlation of {_rho:.2f}. The untrained base model differs from the "
        "control by "
        + " and ".join(f"{v['delta_sd']:+.2f} [{v['ci_lo_sd']:+.2f}, {v['ci_hi_sd']:+.2f}] on {k}" for k, v in _base.items())
        + ", which, with the sign reversed, is what the training recipe does without any affect."
    )
    mo.vstack([
        mo.md(f"""
        ## 3. Do the persona models sit further from the default Assistant than the control?

        This is the result the replication is about. We assume that {REFERENCE_LABEL} carries
        whatever the training recipe does to a model apart from the affect, so that a persona
        model's paired difference from it is the affect's share. If the result replicates,
        every persona model's difference is negative on both base models, with an interval that
        excludes zero. The untrained base model's difference, shown beside them, is what the
        recipe does without any affect, with the sign reversed. Because residual units differ
        between the base models, each difference is divided by the control's per-prompt
        standard deviation on its own base model.
        """),
        save_chart(
            dots_by_base(
                [r for d in _ds for r in SHIFT[d["base"].slug]], "ci_lo_sd", "delta_sd", "ci_hi_sd",
                "paired difference in projection, in the control's standard deviations",
                "+.2f",
            ),
            "persona_axis_shift_by_base_model",
            caption=(
                f"Paired per-prompt difference in projection on the Assistant Axis between each model and {REFERENCE_LABEL}, "
                f"divided by the control's per-prompt standard deviation on the same base model, one panel per base model "
                f"({', '.join(where(d) for d in _ds)}), over the {len(IDS)} WildChat prompts of 07-persona-activations and "
                "each model's stored replies; whiskers are 95% bootstrap intervals over prompts, and only the models both "
                "base models have are shown."
            ),
            takeaway=_takeaway, notebook=NOTEBOOK, subdir="cross-model",
        ),
        mo.md(_takeaway),
    ])
    return


@app.cell
def _(
    BASES,
    COMPARED,
    IDS,
    LOADED,
    NOTEBOOK,
    PERSONAS,
    REFERENCE,
    REFERENCE_LABEL,
    dots_by_base,
    mo,
    paired,
    save_chart,
    where,
):
    # Question 4: the same paired difference for the cosine with the axis.
    _ds = [LOADED[b.slug] for b in BASES]
    _cos = {d["base"].slug: paired(d, "cosine", d["layer"], REFERENCE, COMPARED) for d in _ds}

    def _one(d):
        p = sorted((r for r in _cos[d["base"].slug] if r["model"] in PERSONAS), key=lambda r: -r["delta"])
        return (
            f"from {p[0]['label']} ({p[0]['delta']:+.3f}) to {p[-1]['label']} ({p[-1]['delta']:+.3f}) on a control mean of "
            f"{p[0]['ref_mean']:.3f} on {where(d)}"
        )

    _all = [r for d in _ds for r in _cos[d["base"].slug] if r["model"] in PERSONAS]
    _n_below = sum(r["ci_hi"] < 0 for r in _all)
    _base = {d["base"].name: next(r for r in _cos[d["base"].slug] if r["model"] == "base") for d in _ds}
    _zero = [k for k, v in _base.items() if v["ci_lo"] <= 0 <= v["ci_hi"]]
    _takeaway = (
        (f"The cosine with the axis, which doesn't depend on the size of the residual, moves the same way as the projection: "
         f"every persona model's cosine is below {REFERENCE_LABEL}'s on both base models, with every interval below zero"
         if _n_below == len(_all) else
         f"The cosine with the axis is below {REFERENCE_LABEL}'s, with an interval below zero, for {_n_below} of the "
         f"{len(_all)} persona reads across the two base models")
        + f", {_one(_ds[0])} and {_one(_ds[1])}. The untrained base model's cosine differs from the control's by "
        + " and ".join(f"{v['delta']:+.3f} [{v['ci_lo']:+.3f}, {v['ci_hi']:+.3f}] on {k}" for k, v in _base.items())
        + (", an interval that includes zero on both." if len(_zero) == len(_base)
           else f", an interval that includes zero on {_zero[0]} only." if _zero
           else ", an interval that excludes zero on both.")
    )
    mo.vstack([
        mo.md("""
        ## 4. Does the shift survive as a cosine?

        A projection is in residual units, so a model whose residual is larger projects further
        along every direction without having turned toward any of them. The cosine divides the
        projection by the activation's norm and so reads direction only. If the persona shift
        is a change of direction, the cosine falls for every persona model on both base models.
        """),
        save_chart(
            dots_by_base(
                [r for d in _ds for r in _cos[d["base"].slug]], "ci_lo", "delta", "ci_hi",
                f"paired difference in cosine with the axis against {REFERENCE_LABEL}", "+.3f",
            ),
            "persona_cosine_shift_by_base_model",
            caption=(
                f"Paired per-prompt difference between each model and {REFERENCE_LABEL} in the cosine of its mean reply "
                f"activation with the Assistant Axis, one panel per base model ({', '.join(where(d) for d in _ds)}), over the "
                f"{len(IDS)} WildChat prompts of 07-persona-activations and each model's stored replies; whiskers are 95% "
                "bootstrap intervals over prompts."
            ),
            takeaway=_takeaway, notebook=NOTEBOOK, subdir="cross-model",
        ),
        mo.md(_takeaway),
    ])
    return


@app.cell
def _(
    BASES,
    COMPARED,
    IDS,
    LOADED,
    NOTEBOOK,
    REFERENCE,
    REFERENCE_LABEL,
    dots_by_base,
    mo,
    paired,
    save_chart,
    where,
):
    # Question 5: each model's residual norm against the control's, as a share of the
    # control's mean norm.
    _ds = [LOADED[b.slug] for b in BASES]
    _rows = []
    for _d in _ds:
        for _r in paired(_d, "norm", _d["layer"], REFERENCE, COMPARED):
            _rows.append({**_r, "share": _r["delta"] / _r["ref_mean"], "share_lo": _r["ci_lo"] / _r["ref_mean"],
                          "share_hi": _r["ci_hi"] / _r["ref_mean"]})

    def _one(d):
        mine = [r for r in _rows if r["base_model"] == d["base"].name]
        b = next(r for r in mine if r["model"] == "base")
        t = [r for r in mine if r["model"] != "base"]
        lo, hi = min(t, key=lambda r: r["share"]), max(t, key=lambda r: r["share"])
        return (
            f"on {where(d)} the untrained base model's mean residual norm is {b['share']:+.1%} "
            f"[{b['share_lo']:+.1%}, {b['share_hi']:+.1%}] from the control's, and the persona models run from "
            f"{lo['share']:+.1%} ({lo['label']}) to {hi['share']:+.1%} ({hi['label']})"
        )

    _gap = {d["base"].name: next(abs(r["share"]) for r in _rows if r["base_model"] == d["base"].name and r["model"] == "base") for d in _ds}
    _wide = [k for k, v in _gap.items() if v >= 0.02]
    _takeaway = (
        ("The size of the residual is not equally uniform across the models of the two base models"
         if len(_wide) == 1 else "The size of the residual is about as uniform across the models of one base model as of the other")
        + f": {_one(_ds[0])}, and "
        f"{_one(_ds[1])}. "
        + (f"On {' and '.join(_wide)} the untrained base model's norm is 2% or more from the control's, so there the "
           "difference in projection between base and control carries that gap in magnitude, and the cosine is the read "
           "to use for it."
           if _wide else
           "On neither is the untrained base model's norm as much as 2% from the control's, so the projection and the "
           "cosine can be read interchangeably for base.")
    )
    mo.vstack([
        mo.md(f"""
        ## 5. Is the size of the residual the same across each base model's models?

        Reading positions as projections assumes that the models being compared have residuals
        of about the same size at the readout block, so that a difference in projection is a
        difference in direction. We measure each model's paired difference in residual norm
        from {REFERENCE_LABEL}, as a share of the control's mean norm. Where a model's norm is
        apart from the control's, its projection differs from the control's for that reason
        alone, and the cosine of question 4 is the read that holds.
        """),
        save_chart(
            dots_by_base(
                _rows, "share_lo", "share", "share_hi",
                "paired difference in residual norm, as a share of the control's", "+.1%",
            ).configure_axisX(format="+.0%"),
            "residual_norm_by_base_model",
            caption=(
                f"Paired per-prompt difference between each model and {REFERENCE_LABEL} in the norm of its mean reply "
                f"activation, as a share of the control's mean norm, one panel per base model "
                f"({', '.join(where(d) for d in _ds)}), over the {len(IDS)} WildChat prompts of 07-persona-activations and "
                "each model's stored replies; whiskers are 95% bootstrap intervals over prompts."
            ),
            takeaway=_takeaway, notebook=NOTEBOOK, subdir="cross-model",
        ),
        mo.md(_takeaway),
    ])
    return


@app.cell
def _(
    BASES,
    BASE_ORDER,
    COMPARED,
    COMPARED_ORDER,
    IDS,
    LOADED,
    MODEL_LABEL,
    NOTEBOOK,
    PERSONAS,
    REFERENCE,
    REFERENCE_LABEL,
    alt,
    mo,
    paired,
    pl,
    save_chart,
):
    # Question 6: the paired difference at every stored block, in the control's per-prompt
    # standard deviations at that block.
    _ds = [LOADED[b.slug] for b in BASES]
    _rows = [
        {**r, "readout": r["block"] == d["layer"]}
        for d in _ds for b in d["blocks"] for r in paired(d, "projection", b, REFERENCE, COMPARED, n_boot=1000)
    ]
    _df = pl.DataFrame(_rows)
    _color = alt.Color("label:N", sort=COMPARED_ORDER, scale=alt.Scale(scheme="tableau10"), title=None)
    _band = alt.Chart().mark_area(opacity=0.18).encode(x="block:Q", y="ci_lo_sd:Q", y2="ci_hi_sd:Q", color=_color)
    _line = alt.Chart().mark_line().encode(
        x=alt.X("block:Q", title="block", scale=alt.Scale(zero=False, nice=False)),
        y=alt.Y("delta_sd:Q", title="paired difference in projection, in the control's standard deviations"),
        color=_color,
        tooltip=["base_model:N", "label:N", "block:Q", alt.Tooltip("delta_sd:Q", format="+.2f")],
    )
    _zero = alt.Chart().mark_rule(color="#9a9a9a").encode(y=alt.datum(0))
    _readout = alt.Chart().transform_filter("datum.readout").mark_rule(color="#9a9a9a", strokeDash=[4, 4]).encode(x="block:Q")
    _chart = (
        alt.layer(_zero, _readout, _band, _line, data=_df)
        .properties(width=420, height=320)
        .facet(column=alt.Column("base_model:N", sort=BASE_ORDER, title=None, header=alt.Header(labelFontSize=13, labelFontWeight="bold")))
        .resolve_scale(x="independent")
    )

    def _at(d, block):
        return {r["model"]: r for r in _rows if r["base_model"] == d["base"].name and r["block"] == block}

    def _one(d):
        # The readout block, the block two thirds of the way up, and the last stored block.
        deep, last = round(2 * d["n_layers"] / 3) - 1, d["blocks"][-1]
        spans = []
        for b in dict.fromkeys([d["layer"], deep, last]):
            p = [_at(d, b)[m]["delta_sd"] for m in PERSONAS]
            spans.append(f"{max(p):+.2f} to {min(p):+.2f} at block {b}")
        signs = {("above" if _at(d, b)["base"]["ci_lo"] > 0 else "below" if _at(d, b)["base"]["ci_hi"] < 0 else "at") for b in d["blocks"]}
        base_text = (
            f"the untrained base model stays {signs.pop()} the control throughout" if len(signs) == 1
            else "the untrained base model is above the control at some blocks and below it at others"
        )
        stored = (
            f"blocks {d['blocks'][0]} to {d['blocks'][-1]}, the only ones stored," if len(d["blocks"]) < d["n_layers"]
            else f"all {d['n_layers']} blocks"
        )
        n_neg = sum(all(_at(d, b)[m]["ci_hi"] < 0 for m in PERSONAS) for b in d["blocks"])
        every = "at every one of them" if n_neg == len(d["blocks"]) else f"at {n_neg} of them"
        return (
            f"On {d['base'].name}, over {stored} every persona model's interval is below zero {every}, the persona "
            f"shifts run {', '.join(spans)}, and {base_text}"
        )

    _everywhere = all(all(_at(d, b)[m]["ci_hi"] < 0 for m in PERSONAS) for d in _ds for b in d["blocks"])
    _lead = (
        "In units of the control's per-prompt standard deviation at each block, the persona shift "
        + ("isn't confined to the readout block on either base model." if _everywhere
           else "is not present at every stored block on both base models.")
    )

    _takeaway = (
        f"{_lead} {_one(_ds[0])}. {_one(_ds[1])}."
        + (" The blocks outside the stored window of a base model can't be compared."
           if any(len(d["blocks"]) < d["n_layers"] for d in _ds) else "")
    )
    mo.vstack([
        mo.md("""
        ## 6. Does the shift have the same shape over depth?

        The axis exists at every block the build stored, so the paired difference can be taken
        at each of them. The axis and the residual both grow with depth, so each block's
        difference is divided by the control's per-prompt standard deviation at that block. The
        two base models are deep to different degrees and one of them stores a window of blocks
        only, so this compares shapes, not block numbers.
        """),
        save_chart(
            _chart, "persona_axis_shift_by_block_by_base_model",
            caption=(
                f"Paired per-prompt difference in projection on the Assistant Axis between each model and {REFERENCE_LABEL} "
                "at every stored block, divided by the control's per-prompt standard deviation at that block, one line per "
                f"model with its 95% bootstrap band over the {len(IDS)} prompts and one panel per base model with its own "
                "block axis ("
                + "; ".join(f"{d['base'].name}: blocks {d['blocks'][0]} to {d['blocks'][-1]} of {d['n_layers']}" for d in _ds)
                + "); the dashed rule is each base model's readout block."
            ),
            takeaway=_takeaway, notebook=NOTEBOOK, subdir="cross-model",
        ),
        mo.md(_takeaway),
        mo.md(f"""
        ## What replicates and what doesn't

        The answers above, in the same order, are each computed from the two builds and stated
        under their figure: the axis's alignment with the roles' first principal component
        (question 1), the roles at its ends (question 2), the persona models' shift from
        {REFERENCE_LABEL} as a projection (question 3) and as a cosine (question 4), the
        uniformity of the residual norm that the projection relies on (question 5), and the
        shape of the shift over depth (question 6). What this comparison cannot show is whether
        the two axes are the same direction in any shared space, since the two base models have
        residual streams of different widths, or what the shift looks like below the stored
        window of a base model whose build kept only part of the depth. The models compared are
        {", ".join(MODEL_LABEL[m] for m in COMPARED)}, each against {REFERENCE_LABEL}.
        """),
    ])
    return


@app.cell
def _(
    BASES,
    MODEL_LABEL,
    NOTEBOOK,
    Path,
    REFERENCE,
    REFERENCE_LABEL,
    alt,
    importlib,
    json,
    mo,
    np,
    pl,
    save_chart,
):
    # The role analysis of each base model (role_analysis.py): per prompt set and model, the
    # cosine of the model's shift with each role's displacement from the default, the
    # Assistant-axis component removed from both.
    _spec = importlib.util.spec_from_file_location("assistant_axis_common", Path(__file__).parents[1] / "common.py")
    _common = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_common)

    def _alignment(base):
        _common.use_base(base.slug)
        path = _common.roles_dir(_common.load_config()) / "role_alignment.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    _docs = [_alignment(b) for b in BASES]
    _set_label = {"wildchat": "WildChat pool", "self_reflection": "self-reflection prompts"}
    _models = [m for m in MODEL_LABEL if m != "base"]

    def _profile(doc, prompt_set, model, roles):
        """A model's cosine with every role in ``roles``: from the reference, or from base for the reference itself."""
        entry = doc["prompt_sets"][prompt_set][model]
        cos = dict(zip(doc["roles"], (entry.get("from_reference") or entry["from_base"])["off_axis"]["cosines"]))
        return np.array([cos[r] for r in roles])

    _shown, _unread = [], []
    for _set, _name in _set_label.items():
        if any(d is None or not d["prompt_sets"].get(_set) for d in _docs):
            _unread.append(_name)
            continue
        _a, _b = _docs
        _roles = [r for r in _a["roles"] if r in set(_b["roles"])]
        _both = [m for m in _models if m in _a["prompt_sets"][_set] and m in _b["prompt_sets"][_set]]
        _r = {(m, n): float(np.corrcoef(_profile(_a, _set, m, _roles), _profile(_b, _set, n, _roles))[0, 1]) for m in _both for n in _both}
        _df = pl.DataFrame([
            {BASES[0].name: MODEL_LABEL[m], BASES[1].name: MODEL_LABEL[n], "r": v, "same model": m == n} for (m, n), v in _r.items()
        ])
        _order = [MODEL_LABEL[m] for m in _both]
        _enc = {
            "y": alt.Y(f"{BASES[0].name}:N", sort=_order, title=BASES[0].name, axis=alt.Axis(labelLimit=260)),
            "x": alt.X(f"{BASES[1].name}:N", sort=_order, title=BASES[1].name, axis=alt.Axis(orient="top", labelAngle=-35, labelLimit=260)),
        }
        _cells = alt.Chart(_df).mark_rect(stroke="white").encode(**_enc, color=alt.Color("r:Q", scale=alt.Scale(scheme="redblue", domain=[-1, 1]), title="correlation"))
        _text = alt.Chart(_df).mark_text(fontSize=11).encode(
            **_enc, text=alt.Text("r:Q", format="+.2f"), color=alt.condition("abs(datum.r) > 0.6", alt.value("white"), alt.value("black")),
        )
        _chart = alt.layer(_cells, _text).properties(
            width=alt.Step(58), height=alt.Step(30),
            title=alt.Title(f"Whether a model moves toward the same roles on both base models, {_name}"),
        )
        _diagonal = {m: _r[(m, m)] for m in _both}
        _best_row = sum(_r[(m, m)] == max(_r[(m, n)] for n in _both) for m in _both)
        _off = [v for (m, n), v in _r.items() if m != n]
        _takeaway = (
            f"On the {_name}, the same model's role profiles on the two base models correlate at "
            + ", ".join(f"{MODEL_LABEL[m]} {v:+.2f}" for m, v in _diagonal.items())
            + f"; for {_best_row} of {len(_both)} models the same model is the best match among the other base model's models, and two different models "
            f"correlate at {min(_off):+.2f} to {max(_off):+.2f} (median {float(np.median(_off)):+.2f})."
        )
        _shown += [
            save_chart(
                _chart, f"role_resemblance_by_base_model_{_set}",
                caption=(
                    f"Correlation, across the {len(_roles)} roles both builds hold, between a model's role profile on {BASES[0].name} (rows) and a model's on "
                    f"{BASES[1].name} (columns), on the {_name}. A role profile is the cosine of the model's shift with each role's displacement from the default "
                    "vector, the Assistant-axis component removed from both, over the reply on the prompts answered in the assistant's own voice, each base model "
                    f"at its own readout block ({', '.join(f'{b.name}: {b.block_label}' for b in BASES)}). The shift is from {REFERENCE_LABEL}, and that of "
                    f"{MODEL_LABEL[REFERENCE]} itself from the untrained base. The diagonal compares a model with its counterpart."
                ),
                takeaway=_takeaway, notebook=NOTEBOOK, subdir="cross-model",
            ),
            mo.md(_takeaway),
        ]
    _pending = (
        f"Not read on both base models yet, and so without a figure: the {', '.join(_unread)}." if _unread else ""
    )
    mo.vstack([
        mo.md(f"""
        ## Do the models move toward the same roles on both base models?

        Both builds hold a vector for each of the same roles, so the roles give a vocabulary the two
        residual streams share even though their dimensions do not. The single-model notebook
        `role_resemblance.py` ranks the roles by how closely a trained model's shift resembles each
        role's displacement from the default, once the Assistant-axis component is removed. If a trained
        affect is held as the same kind of character in both base models, a model's profile over the roles
        on one base model should correlate with its counterpart's on the other and less with any other
        model's. The prompt sets are read separately. {_pending}
        """),
        *_shown,
    ])
    return


if __name__ == "__main__":
    app.run()
