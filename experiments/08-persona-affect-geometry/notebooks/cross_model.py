import marimo

__generated_with = "0.24.0"
app = marimo.App(width="full")


@app.cell
def _():
    import importlib.util
    import itertools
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
    return (
        BASES,
        Counter,
        Path,
        alt,
        importlib,
        itertools,
        json,
        mo,
        np,
        pl,
        save_chart,
    )


@app.cell
def _(BASES, Counter, Path, importlib, json):
    HERE = Path(__file__).parents[1]  # the experiment dir
    NOTEBOOK = __file__

    def _load(base) -> dict:
        """One base model's stored files, read through its own copy of the experiment's common.py.

        ``common.py`` keeps the base model in module state, so each base model gets a
        separate copy of the module, loaded by path and pointed at its files.
        """
        spec = importlib.util.spec_from_file_location(f"affect_geometry_common_{base.slug.replace('.', '_').replace('-', '_')}", HERE / "common.py")
        common = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(common)
        common.use_base(base.slug)
        cfg = common.load_config()
        dec = common.read_json(common.decomposition_path())
        com = common.read_json(common.common_direction_path())
        an = common.read_json(common.delta_anatomy_path())
        wd = common.read_json(common.write_directions_path())
        for name, block in (("decomposition", dec["block"]), ("common direction", com["block"]), ("adapter anatomy", an["readout_block"]), ("write directions", wd["readout_block"])):
            if block != base.readout_block:
                raise RuntimeError(f"{base.name}: the {name} file was computed at block {block}, the readout block is {base.readout_block}")
        # The stored replies the activations were read on: their sampling settings and backends.
        ids = common.prompt_mask()[1]
        sampling, backends = set(), Counter()
        for m in cfg["models"]:
            comp = json.loads((common.activations_data() / "completions" / f"{m}.json").read_text(encoding="utf-8"))
            sampling.add(json.dumps(comp["sampling"], sort_keys=True))
            backends.update(comp["replies"][i].get("backend", "not recorded") for i in ids)
        dims = dec["pieces"]["dims"]
        return {
            "base": base, "common": common, "cfg": cfg, "dec": dec, "com": com, "an": an, "wd": wd,
            "block": dec["block"], "n_blocks": len(an["blocks"]), "n_prompts": dec["n_prompts"],
            # The width of the residual stream, from the emotion span's size and the share of a
            # structureless direction it would catch.
            "hidden": round(dims["emotion"] / dec["pieces"]["isotropic_share"]["emotion"]),
            "dims": dims, "window": wd["window"],
            "vector_blocks": sorted(int(b) for b in wd["span_overlap_with_readout_span"]),
            "sampling": sampling, "backends": backends,
        }

    LOADED = {b.slug: _load(b) for b in BASES}
    _first, _second = (LOADED[b.slug] for b in BASES)
    _common = _first["common"]
    if _first["cfg"]["reference"] != _second["cfg"]["reference"]:
        raise RuntimeError("the two base models are read against different reference models")
    REF = _first["cfg"]["reference"]
    # The models both base models have, in the display order: base, plain-assistant (control),
    # the two no-constitution controls, the personas.
    MODELS = _common.display_order([m for m in _first["cfg"]["models"] if m in _second["cfg"]["models"]])
    MODEL_LABEL = {m: _common.model_label(m) for m in MODELS}
    REF_LABEL = MODEL_LABEL[REF]
    CONTROLS = [m for m in MODELS if _common.is_control(m)]
    PERSONAS = [m for m in MODELS if m != "base" and m not in CONTROLS]
    PERSONA_LABELS = [MODEL_LABEL[m] for m in PERSONAS]
    ONLY_ONE = {
        b.name: [_common.model_label(m) for m in LOADED[b.slug]["cfg"]["models"] if m not in MODELS] for b in BASES
    }
    # The direction the personas share is stored for each base model's slate of personas;
    # the comparison reads it only if that slate is the personas both base models have.
    for _d in (_first, _second):
        if _d["com"]["slate_labels"] != PERSONA_LABELS:
            raise RuntimeError(f"{_d['base'].name}: the shared direction was built from {_d['com']['slate_labels']}, not from the personas both base models have")
    BASE_ORDER = [b.name for b in BASES]
    POSITION_LABEL = {"pre_response": "pre-response token", "reply_mean": "reply mean"}
    POSITION_ORDER = list(POSITION_LABEL.values())
    PRE, REPLY = POSITION_ORDER
    PERSONA_COLOR = {
        "irritated": "#D55E00",
        "upbeat": "#E69F00",
        "anxious": "#56B4E9",
        "suspicious": "#0072B2",
        "apologetic": "#009E73",
        "grateful": "#999933",
    }

    def where(d: dict) -> str:
        """A base model with the block it is read at: "Qwen3.5-9B at block 16 of 32"."""
        return f"{d['base'].name} at block {d['block']} of {d['n_blocks']}"

    def pct_range(values, digits: int = 0) -> str:
        """The lowest and highest of ``values`` as percentages: "86% to 90%"."""
        values = list(values)
        return f"{100 * min(values):.{digits}f}% to {100 * max(values):.{digits}f}%"

    def name_list(names) -> str:
        """Names joined as prose lists them: "a", "a and b", "a, b and c"; "none" for an empty list."""
        names = list(names)
        if not names:
            return "none"
        return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]

    def count_word(n: int) -> str:
        """A count as prose writes it: a word up to twelve, digits beyond."""
        words = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"]
        return words[n] if 0 <= n < len(words) else f"{n:,}"

    def each(fn) -> str:
        """``fn`` of each base model's files, joined as "<a> on Qwen3.5-9B and <b> on Qwen3.8-27B"."""
        return " and ".join(f"{fn(LOADED[b.slug])} on {b.name}" for b in BASES)

    return (
        BASE_ORDER,
        CONTROLS,
        LOADED,
        MODELS,
        MODEL_LABEL,
        NOTEBOOK,
        ONLY_ONE,
        PERSONAS,
        PERSONA_COLOR,
        PERSONA_LABELS,
        POSITION_LABEL,
        POSITION_ORDER,
        PRE,
        REF,
        REF_LABEL,
        REPLY,
        count_word,
        each,
        name_list,
        pct_range,
        where,
    )


@app.cell
def _(
    BASES,
    CONTROLS,
    LOADED,
    MODELS,
    MODEL_LABEL,
    ONLY_ONE,
    PERSONAS,
    PERSONA_LABELS,
    REF,
    REF_LABEL,
    count_word,
    each,
    mo,
    name_list,
    where,
):
    _a, _b = (LOADED[b.slug] for b in BASES)
    _adapters = [m for m in MODELS if m != "base"]

    def _pairs(d):
        return sum(d["an"]["training_pairs"][m] for m in _adapters) / len(_adapters)

    _fewer = 1 - _pairs(_b) / _pairs(_a)

    def _vectors(d):
        v = d["vector_blocks"]
        if len(v) == d["n_blocks"]:
            return f"On {d['base'].name} the emotion vectors exist at every one of its {d['n_blocks']} blocks"
        return f"On {d['base'].name} they exist only for blocks {v[0]} to {v[-1]} of {d['n_blocks']}, so the rule could only be checked over those blocks"

    def _replies(d):
        _counts = ", ".join(f"{n:,} {k}" for k, n in d["backends"].most_common())
        return f"{d['base'].name}: {_counts}"

    _same_settings = _a["sampling"] == _b["sampling"] and len(_a["sampling"]) == 1
    _left_out = "; ".join(f"the {name_list(v)} model exists on {k} only and is left out" for k, v in ONLY_ONE.items() if v)
    _null = {
        d["base"].name: [n for n in d["dec"]["positions"]["pre_response"]["null"] if n["reference"] == REF][0]["norm"]["mean"]
        for d in (_a, _b)
    }

    def _multiple(d):
        norms = [r["norm"]["point"] for r in d["dec"]["positions"]["pre_response"]["differences"] if r["reference"] == REF and r["model"] in PERSONAS]
        return f"{min(norms) / _null[d['base'].name]:.1f} to {max(norms) / _null[d['base'].name]:.1f}"

    mo.md(f"""
    # Affect geometry on two base models: what replicates

    The three single-model notebooks beside this one ask where a trained affect sits in a
    model. `affect_geometry.py` reads the residual stream: it splits each persona model's
    mean activation difference from a control into named directions, and looks for a
    direction the personas share. `adapter_deltas.py` and `update_geometry.py` read the
    weights: how large the trained updates are and where, whether models with similar
    updates have similar activations, and whether the updates write along the directions in
    which the base model represents emotion. Those notebooks were written on the first base
    model. This notebook sets the two base models side by side and asks which of their
    headline results hold on both, in this order:

    1. Is most of a persona's activation difference outside every direction the instruments
       name?
    2. Does the subspace spanned by the emotion vectors hold more of a persona's difference
       than of a difference with no cause?
    3. Do the personas share a direction, with every persona loading on it with the same
       sign?
    4. What is that shared direction made of?
    5. Where in depth are the weight updates largest?
    6. Do models with similar weight updates have similar activation shifts?
    7. Do the updates write into the emotion subspace more than into a random subspace?

    **The models.** For each base model there is the untrained model (base), three controls
    and {count_word(len(PERSONAS))} persona models that both base models have ({", ".join(PERSONA_LABELS)}).
    Each persona model is the base model with a LoRA adapter trained to answer in one affect,
    by preferring a teacher's replies written in that affect over the base model's own. The
    controls are the same training with the affect taken out. **{REF_LABEL}** is trained by
    exactly the personas' recipe, with a constitution that describes ordinary assistant
    behaviour and no affect, and is the model every activation difference in this notebook is
    taken against, so that a difference is what the affect adds beyond the recipe.
    {name_list(MODEL_LABEL[m] for m in CONTROLS if m != REF)} were trained on the teacher's
    default replies, written with no constitution, and appear only where a section names them.
    {_left_out[:1].upper() + _left_out[1:] + "." if _left_out else ""}

    **The read.** Every model answers the same {_a["n_prompts"]} real user messages (the
    WildChat pool of `07-persona-activations`), each in its own stored reply. The residual
    stream at the base model's readout block is taken at two positions: the single token
    where the assistant is about to speak (the pre-response token) and the mean over the
    reply. A model's *difference vector* is its mean activation minus {REF_LABEL}'s over
    the same prompts.

    **What the comparison assumes.**

    - *The two base models are read at different blocks*, each at the block its emotion
      vectors are read at: {where(_a)} and {where(_b)}. Those are close in relative depth
      but they are not the same computation, so a difference between the two columns of a
      figure can come from the block as well as from the model.
    - *The spaces differ in size.* The residual stream has {each(lambda d: f"{d['hidden']:,} dimensions")},
      so the share of a direction with no structure that the {_a["dims"]["emotion"]}-dimensional span of the
      emotion vectors catches is {each(lambda d: f"{d['dims']['emotion'] / d['hidden']:.1%}")}. Every share below is therefore read against a yardstick
      measured on the same base model, never against the other base model's share. Residual
      units also differ, so loadings and norms are compared by sign and pattern, not by size.
    - *The numbers of training pairs differ.* Averaged over the {count_word(len(_adapters))} trained
      models both have, each trained on {_pairs(_a):,.0f} preference pairs on {_a["base"].name} and
      {_pairs(_b):,.0f} on {_b["base"].name}, {abs(_fewer):.0%} {"fewer" if _fewer > 0 else "more"}, which may contribute to any
      difference in the size of an update or of an activation difference.
    - *The differences are not equally far above noise.* At the pre-response token
      the norm of a persona's difference vector, as a multiple of the norm of a difference
      with no cause (random halves of {REF_LABEL}'s own prompts), is {each(_multiple)}.
    - *Where the emotion vectors exist.* The weight-side read uses the readout block's
      emotion vectors over a window of blocks around it, chosen as the blocks whose own
      emotion vectors span nearly the same subspace. {_vectors(_a)}. {_vectors(_b)}. The
      windows are blocks {each(lambda d: f"{d['window'][0]} to {d['window'][-1]}")}.
    - *The replies.* Both base models answer the same prompts
      {"with the same sampling settings" if _same_settings else "but not with one set of sampling settings"},
      and on each the replies come from more than one backend (backend recorded per reply,
      over all its models: {_replies(_a)}; {_replies(_b)}).

    Every number below is read from the files the single-model notebooks read, with their
    rules. Intervals are the stored 95% paired bootstrap intervals over prompts.
    """)
    return


@app.cell
def _(LOADED, MODEL_LABEL, PERSONAS, POSITION_LABEL, REF, pl):
    # The decomposition of each persona's difference vector against the reference, per base
    # model: ordered shares (they sum to one with the residual), the overlapping share in
    # the emotion span with its interval, and the reference's split-half null for both.
    PIECE_LABEL = {
        "neutral_pcs": "ordinary text variation (neutral-dialogue PCs)",
        "valence": "valence",
        "arousal": "arousal",
        "dominance": "dominance",
        "emotion_other": "rest of the emotion subspace",
        "emotionality": "generic emotionality",
        "assistant_axis": "Assistant axis",
        "residual": "residual (none of these)",
    }
    PIECE_ORDER = list(PIECE_LABEL.values())
    PIECE_COLORS = ["#bcbddc", "#0072B2", "#009E73", "#56B4E9", "#CC79A7", "#E69F00", "#D55E00", "#d9d9d9"]
    NULL_ROW = "split-half null"
    _ordered, _span = [], []
    for _d in LOADED.values():
        for _pos, _label in POSITION_LABEL.items():
            _P = _d["dec"]["positions"][_pos]
            _null = [n for n in _P["null"] if n["reference"] == REF][0]
            _key = {"base_model": _d["base"].name, "position": _label}
            for _r in _P["differences"]:
                if _r["reference"] != REF or _r["model"] not in PERSONAS:
                    continue
                _row = {**_key, "model": MODEL_LABEL[_r["model"]], "is_null": False}
                for _piece, _v in _r["ordered_share"].items():
                    _ordered.append({**_row, "piece": PIECE_LABEL[_piece], "share": _v["point"]})
                _e = _r["overlapping_share"]["emotion"]
                _span.append({**_row, "share": _e["point"], "ci_lo": _e["ci"][0], "ci_hi": _e["ci"][1], "null_p95": _null["overlapping_share"]["emotion"]["p95"]})
            for _piece, _v in _null["ordered_share"].items():
                _ordered.append({**_key, "model": NULL_ROW, "is_null": True, "piece": PIECE_LABEL[_piece], "share": _v["mean"]})
            _n = _null["overlapping_share"]["emotion"]
            _span.append({**_key, "model": NULL_ROW, "is_null": True, "share": _n["mean"], "ci_lo": None, "ci_hi": _n["p95"], "null_p95": _n["p95"]})
    ORDERED = pl.DataFrame(_ordered)
    SPAN = pl.DataFrame(_span)
    return NULL_ROW, ORDERED, PIECE_COLORS, PIECE_ORDER, SPAN


@app.cell
def _(
    BASES,
    BASE_ORDER,
    LOADED,
    NOTEBOOK,
    NULL_ROW,
    ORDERED,
    PERSONA_LABELS,
    PIECE_COLORS,
    PIECE_ORDER,
    POSITION_ORDER,
    PRE,
    REF_LABEL,
    REPLY,
    alt,
    each,
    mo,
    pct_range,
    pl,
    save_chart,
    where,
):
    # Question 1: how much of a persona's difference lies outside every named direction.
    _resid = ORDERED.filter(pl.col("piece") == PIECE_ORDER[-1])

    def _outside(d, position, null=False):
        return _resid.filter((pl.col("base_model") == d["base"].name) & (pl.col("position") == position) & (pl.col("is_null") == null))["share"]

    _pre_min = min(_outside(LOADED[b.slug], PRE).min() for b in BASES)
    _reading = (
        "On both base models most of what the training changed at that token is outside the directions these instruments read."
        if _pre_min > 0.5
        else "The two base models differ in whether most of what the training changed at that token is outside the directions these instruments read."
    )
    _null_mostly_outside = all(_outside(LOADED[b.slug], PRE, True)[0] > 0.5 for b in BASES)
    _null_note = (
        "A difference with no cause also has most of its squared norm outside the named directions on both base models, so a "
        "large share outside them is not by itself evidence about the training; the next section tests the emotion span "
        "against that null directly."
        if _null_mostly_outside
        else "Whether a share outside the named directions is unusual depends on the null's own share, which differs between "
        "the base models; the next section tests the emotion span against that null directly."
    )
    TAKEAWAY_DECOMPOSITION = (
        f"At the pre-response token the share of a persona's difference from {REF_LABEL} that lies outside every named direction "
        f"is {each(lambda d: pct_range(_outside(d, PRE)))}, where the share for a difference with no cause is "
        f"{each(lambda d: f'{_outside(d, PRE, True)[0]:.0%}')}. Over the reply the named directions hold {each(lambda d: pct_range(1 - v for v in _outside(d, REPLY)))}. {_reading}"
    )
    _chart = save_chart(
        alt.Chart(ORDERED)
        .mark_bar()
        .encode(
            y=alt.Y("model:N", sort=[*PERSONA_LABELS, NULL_ROW], title=None),
            x=alt.X("share:Q", title="share of the difference, each part credited after the earlier ones", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("piece:N", sort=PIECE_ORDER, scale=alt.Scale(domain=PIECE_ORDER, range=PIECE_COLORS), title="part of the activation", legend=alt.Legend(labelLimit=320)),
            order=alt.Order("piece_index:Q"),
            row=alt.Row("position:N", sort=POSITION_ORDER, title=None),
            column=alt.Column("base_model:N", sort=BASE_ORDER, title=None, header=alt.Header(labelFontSize=13, labelFontWeight="bold")),
            tooltip=["base_model:N", "model:N", "position:N", "piece:N", alt.Tooltip("share:Q", format=".1%")],
        )
        .transform_calculate(piece_index=f"indexof({PIECE_ORDER!r}, datum.piece)")
        .properties(width=330, height=170),
        "difference_decomposition_by_base_model",
        caption=(
            f"Each persona model's mean activation difference from {REF_LABEL}, split in order into the neutral-dialogue principal "
            "components, the valence, arousal and dominance axes, the rest of the 171-emotion span, generic emotionality, the "
            "Assistant axis, and what none of these capture; each part is taken after the earlier ones, so the shares sum to one. "
            "Columns are the base models, rows the pre-response token and the mean over the reply; the last bar of each panel is "
            f"the split-half null, a difference between random halves of {REF_LABEL}'s own prompts. Read at "
            f"{' and '.join(where(LOADED[b.slug]) for b in BASES)}; the number of neutral-dialogue components is "
            f"{each(lambda d: str(d['dims']['neutral_pcs']))}."
        ),
        takeaway=TAKEAWAY_DECOMPOSITION,
        notebook=NOTEBOOK,
        subdir="cross-model",
    )
    mo.vstack([
        mo.md(f"""
        ## 1. Is most of a persona's difference outside every named direction?

        The instruments of the earlier experiments each read one direction or one subspace of
        the residual stream: the 171 emotion vectors and the valence, arousal and dominance
        axes inside their span, the Assistant axis, a direction of generic emotionality, and
        the principal components of emotionless dialogue that stand for ordinary variation in
        text. The single-model notebook splits a persona's difference vector into those parts
        in a fixed order, each part credited after the earlier ones, and what is left is the
        share none of them accounts for. If that share is most of the difference at the
        pre-response token on both base models, the grey part of the bars dominates the top
        row in both columns.

        The last bar of each panel is the yardstick: the same split applied to a difference
        with no cause, between random halves of {REF_LABEL}'s own prompts. It shows what the
        geometry of each base model gives when nothing was trained.
        """),
        _chart,
        mo.md(f"""
        **Result.** {TAKEAWAY_DECOMPOSITION}

        **What it cannot show.** {_null_note} The split is also in a fixed order, and a different order would move
        share between the parts that overlap, which the single-model notebook measures.
        """),
    ])
    return (TAKEAWAY_DECOMPOSITION,)


@app.cell
def _(
    BASES,
    BASE_ORDER,
    LOADED,
    NOTEBOOK,
    PERSONA_LABELS,
    POSITION_ORDER,
    PRE,
    REF_LABEL,
    REPLY,
    SPAN,
    alt,
    each,
    mo,
    name_list,
    pct_range,
    pl,
    save_chart,
):
    # Question 2: the emotion span against its split-half null. A persona clears the null
    # when the lower bound of its interval is above the null's 95th percentile.
    _personas = SPAN.filter(~pl.col("is_null")).with_columns((pl.col("ci_lo") > pl.col("null_p95")).alias("clears"))

    def _at(d, position):
        return _personas.filter((pl.col("base_model") == d["base"].name) & (pl.col("position") == position))

    def _clearing(d, position):
        rows = _at(d, position)
        names = rows.filter(pl.col("clears"))["model"].to_list()
        return f"{len(names)} of {rows.height}" + (f" ({name_list(names)})" if 0 < len(names) < rows.height else "")

    def _shares(d, position):
        rows = _at(d, position)
        return f"{pct_range(rows['share'])} against a null 95th percentile of {rows['null_p95'][0]:.0%}"

    _n_pre = [int(_at(LOADED[b.slug], PRE)["clears"].sum()) for b in BASES]
    _n_reply = [int(_at(LOADED[b.slug], REPLY)["clears"].sum()) for b in BASES]
    _n = len(PERSONA_LABELS)
    _reply_reading = (
        "Over the reply the span is enriched for most personas on both base models"
        if all(2 * n > _n for n in _n_reply)
        else "Over the reply the span is not enriched for most personas on both base models"
    )
    _pre_reading = (
        "at the pre-response token it is enriched for no persona on either"
        if not any(_n_pre)
        else "at the pre-response token the two base models agree"
        if _n_pre[0] == _n_pre[1]
        else f"at the pre-response token the two differ, with no persona clearing the null on {BASES[_n_pre.index(0)].name}"
        if 0 in _n_pre
        else "at the pre-response token the two differ in how many personas clear the null"
    )
    TAKEAWAY_SPAN = (
        f"Personas whose share inside the emotion span has its whole interval above the null's 95th percentile: at the "
        f"pre-response token {each(lambda d: _clearing(d, PRE))}, with shares of {each(lambda d: _shares(d, PRE))}; over the reply "
        f"{each(lambda d: _clearing(d, REPLY))}, with shares of {each(lambda d: _shares(d, REPLY))}. {_reply_reading}, and {_pre_reading}."
    )
    _h = 150
    _base = alt.Chart().encode(y=alt.Y("model:N", sort=PERSONA_LABELS, title=None))
    _is_model = alt.datum.is_null == False  # noqa: E712
    _is_null = alt.datum.is_null == True  # noqa: E712
    _chart = save_chart(
        alt.layer(
            _base.mark_rule(color="#333333", strokeWidth=1).encode(x="ci_lo:Q", x2="ci_hi:Q").transform_filter(_is_model),
            _base.mark_circle(size=60, color="#CC79A7").encode(
                x=alt.X("share:Q", title="share of the squared norm inside the emotion span", axis=alt.Axis(format="%")),
                tooltip=["base_model:N", "model:N", "position:N", alt.Tooltip("share:Q", format=".1%"), alt.Tooltip("ci_lo:Q", format=".1%"), alt.Tooltip("null_p95:Q", format=".1%")],
            ).transform_filter(_is_model),
            _base.mark_rule(color="#D55E00", strokeDash=[4, 3]).encode(x="share:Q", y=alt.value(0), y2=alt.value(_h)).transform_filter(_is_null),
            _base.mark_rule(color="#D55E00", strokeDash=[1, 3]).encode(x="ci_hi:Q", y=alt.value(0), y2=alt.value(_h)).transform_filter(_is_null),
            data=SPAN,
        )
        .properties(width=300, height=_h)
        .facet(
            row=alt.Row("position:N", sort=POSITION_ORDER, title=None),
            column=alt.Column("base_model:N", sort=BASE_ORDER, title=None, header=alt.Header(labelFontSize=13, labelFontWeight="bold")),
        ),
        "emotion_span_enrichment_by_base_model",
        caption=(
            "Share of each persona model's difference vector that lies inside the span of the 171 emotion vectors (the squared norm "
            f"of the projection over the squared norm of the difference), against {REF_LABEL}, with 95% paired bootstrap "
            "intervals. Columns are the base models, rows the pre-response token and the mean over the reply. The dashed orange "
            f"line is the mean of the split-half null (random halves of {REF_LABEL}'s own prompts) and the dotted line its 95th "
            f"percentile. For a direction with no structure the share would be {each(lambda d: f'{d['dims']['emotion'] / d['hidden']:.1%}')}."
        ),
        takeaway=TAKEAWAY_SPAN,
        notebook=NOTEBOOK,
        subdir="cross-model",
    )
    mo.vstack([
        mo.md("""
        ## 2. Does the emotion span hold more of a persona's difference than of noise?

        The emotion vectors are the instrument that detected the trained affects, so the
        simplest expectation is that the subspace they span holds an outsized part of what
        the training changed. The test is against the split-half null: a persona counts as
        enriched when the lower bound of its interval is above the 95th percentile of the
        null's share.
        """),
        _chart,
        mo.md(f"""
        **Result.** {TAKEAWAY_SPAN}

        **What it cannot show.** Where the differences are closer to noise (the opening
        section gives the multiples for each base model), a persona that sits just below
        the dotted line has not been shown to be unenriched. The test
        also treats the span as one object, and says nothing about which emotions inside it
        moved.
        """),
    ])
    return (TAKEAWAY_SPAN,)


@app.cell
def _(LOADED, PERSONA_LABELS, POSITION_LABEL, REF, pl):
    # The direction the personas share: the first singular direction of their stacked
    # difference vectors against the reference, per base model and position, with each
    # persona's loading, the share of the stack's variance, and the direction's cosines
    # with the named directions and with the controls' own differences from the reference.
    RELATION_LABEL = {
        "cos_emotionality": "generic emotionality",
        "cos_valence": "valence",
        "cos_arousal": "arousal",
        "cos_assistant_axis": "Assistant axis",
        "cos_footprint_neutral": "neutral (no-constitution control) minus the reference",
        "cos_footprint_base": "base minus the reference",
    }
    RELATION_ORDER = list(RELATION_LABEL.values())
    _loadings, _relations = [], []
    SHARED = {}
    for _d in LOADED.values():
        for _pos, _label in POSITION_LABEL.items():
            _c = _d["com"]["positions"][_pos][REF]["candidates"]["svd"]
            _key = {"base_model": _d["base"].name, "position": _label}
            for _i, _p in enumerate(PERSONA_LABELS):
                _loadings.append({**_key, "persona": _p, "loading": _c["persona_loadings"]["point"][_i], "ci_lo": _c["persona_loadings"]["ci"][_i][0], "ci_hi": _c["persona_loadings"]["ci"][_i][1]})
            for _k, _name in RELATION_LABEL.items():
                _relations.append({**_key, "relation": _name, "cosine": _c[_k]["point"], "ci_lo": _c[_k]["ci"][0], "ci_hi": _c[_k]["ci"][1]})
            SHARED[(_d["base"].name, _label)] = {
                "variance": _c["variance_share"]["point"],
                "variance_ci": _c["variance_share"]["ci"],
                "negative": [p for p, x in zip(PERSONA_LABELS, _c["persona_loadings"]["point"]) if x < 0],
                "cos": {RELATION_LABEL[k]: _c[k]["point"] for k in RELATION_LABEL},
                # The same construction against base: its cosine with plain-assistant (control)'s difference from base.
                "against_base_wrapper": _d["com"]["positions"][_pos]["base"]["candidates"]["svd"]["cos_footprint_moodless"]["point"],
            }
    LOADINGS = pl.DataFrame(_loadings)
    RELATIONS = pl.DataFrame(_relations)
    return LOADINGS, RELATIONS, RELATION_ORDER, SHARED


@app.cell
def _(
    BASES,
    BASE_ORDER,
    LOADINGS,
    NOTEBOOK,
    PERSONA_LABELS,
    POSITION_ORDER,
    PRE,
    REF_LABEL,
    REPLY,
    SHARED,
    alt,
    count_word,
    mo,
    name_list,
    save_chart,
):
    # Question 3: does every persona load with the same sign on the shared direction?
    _n = count_word(len(PERSONA_LABELS))

    def _one(base, position, interval=False):
        s = SHARED[(base.name, position)]
        _var = f"{s['variance']:.0%}" + (f" [{s['variance_ci'][0]:.0%}, {s['variance_ci'][1]:.0%}]" if interval else "")
        _signs = "every loading positive" if not s["negative"] else f"{name_list(s['negative'])} loading negatively"
        return f"{_var} of the variance on {base.name} with {_signs}"

    _reply_same = all(not SHARED[(b.name, REPLY)]["negative"] for b in BASES)
    _pre_flips = [b.name for b in BASES if SHARED[(b.name, PRE)]["negative"]]
    _reply_reading = (
        f"Over the reply the {_n} personas load with the same sign on a first shared direction on both base models"
        if _reply_same
        else f"Over the reply the {_n} personas do not all load with the same sign on both base models"
    )
    _pre_reading = (
        "At the pre-response token every loading is positive on both"
        if not _pre_flips
        else "At the pre-response token a persona loads negatively on both"
        if len(_pre_flips) == len(BASES)
        else f"At the pre-response token the sign pattern differs, with a negative loading on {_pre_flips[0]} only"
    )
    TAKEAWAY_LOADINGS = (
        f"{_reply_reading}: the direction carries {' and '.join(_one(b, REPLY, True) for b in BASES)}. {_pre_reading}: "
        f"{' and '.join(_one(b, PRE) for b in BASES)}."
    )
    _h = 130
    _base = alt.Chart().encode(y=alt.Y("persona:N", sort=PERSONA_LABELS, title=None))
    _chart = save_chart(
        alt.layer(
            _base.mark_rule(color="#9a9a9a").encode(x=alt.datum(0), y=alt.value(0), y2=alt.value(_h)),
            _base.mark_bar(size=10, color="#0072B2").encode(
                x=alt.X("loading:Q", title="loading on the shared direction, in residual units"),
                tooltip=["base_model:N", "persona:N", "position:N", alt.Tooltip("loading:Q", format="+.1f")],
            ),
            _base.mark_rule(color="#333333", strokeWidth=1).encode(x="ci_lo:Q", x2="ci_hi:Q"),
            data=LOADINGS,
        )
        .properties(width=300, height=_h)
        .facet(
            row=alt.Row("position:N", sort=POSITION_ORDER, title=None),
            column=alt.Column("base_model:N", sort=BASE_ORDER, title=None, header=alt.Header(labelFontSize=13, labelFontWeight="bold")),
        )
        .resolve_scale(x="independent"),
        "shared_direction_loadings_by_base_model",
        caption=(
            f"For each base model (columns) and position (rows) the {_n} persona difference vectors from {REF_LABEL} are stacked "
            "and their first singular direction taken, signed so that the mean loading is positive; bars are each persona's "
            "loading on it with 95% paired bootstrap intervals. Each panel has its own scale, because residual units differ "
            "between base models and positions. Share of the stack's variance on that direction: "
            + "; ".join(f"{b.name}, {p}, {SHARED[(b.name, p)]['variance']:.0%}" for b in BASES for p in POSITION_ORDER)
            + "."
        ),
        takeaway=TAKEAWAY_LOADINGS,
        notebook=NOTEBOOK,
        subdir="cross-model",
    )
    mo.vstack([
        mo.md(f"""
        ## 3. Do the personas share a direction?

        If each persona moves the residual stream in its own direction plus one that all of
        them share, the shared part is what having a trained affect adds whatever the affect
        is. The single-model notebook stacks the persona difference vectors and takes their
        first singular direction, the one direction that explains most of the stack. Two
        numbers test whether it is shared: the share of the stack's variance it carries, and
        each persona's loading on it, where a loading of the opposite sign means the
        direction belongs to a subset of the personas. The single-model notebook reads a
        negative loading at the pre-response token as a sign that what the personas share
        at that token is the recipe, which {REF_LABEL} already carries.
        """),
        _chart,
        mo.md(f"""
        **Result.** {TAKEAWAY_LOADINGS}

        **What it cannot show.** A first singular direction exists for any stack of vectors,
        so the variance share and the signs are the evidence, not the direction's existence.
        The sizes of the loadings are in each base model's own residual units and are not
        comparable across the columns.
        """),
    ])
    return (TAKEAWAY_LOADINGS,)


@app.cell
def _(
    BASES,
    BASE_ORDER,
    NOTEBOOK,
    PERSONA_LABELS,
    POSITION_ORDER,
    PRE,
    REF_LABEL,
    RELATIONS,
    RELATION_ORDER,
    REPLY,
    SHARED,
    alt,
    count_word,
    mo,
    save_chart,
):
    # Question 4: what the shared direction is made of.
    _emotionality, _valence, _arousal, _axis, _no_wrapper, _whole_recipe = RELATION_ORDER

    def _cos(base, position, relation):
        return SHARED[(base.name, position)]["cos"][relation]

    def _reply(base):
        return (
            f"{_cos(base, REPLY, _emotionality):+.2f} with generic emotionality, {_cos(base, REPLY, _axis):+.2f} with the Assistant axis, "
            f"{_cos(base, REPLY, _valence):+.2f} with valence and {_cos(base, REPLY, _arousal):+.2f} with arousal on {base.name}"
        )

    _reply_same = all(
        _cos(b, REPLY, _emotionality) > 0.1 and _cos(b, REPLY, _axis) < -0.1 and abs(_cos(b, REPLY, _valence)) < 0.15 and abs(_cos(b, REPLY, _arousal)) < 0.15
        for b in BASES
    )
    _reply_reading = (
        "Over the reply the shared direction points towards generic emotionality and away from the default assistant, with almost nothing along valence or arousal, on both base models"
        if _reply_same
        else "Over the reply the shared direction does not have the same makeup on both base models"
    )
    # A cosine of at least 0.5 in absolute value with a control's difference is read as the recipe.
    _recipe_like = [b.name for b in BASES if abs(_cos(b, PRE, _no_wrapper)) >= 0.5]
    _pre_reading = (
        "so at that token it is recipe-shaped on both"
        if len(_recipe_like) == len(BASES)
        else "so at that token it is recipe-shaped on neither"
        if not _recipe_like
        else f"so at that token it is recipe-shaped on {_recipe_like[0]} only"
    )
    TAKEAWAY_RELATIONS = (
        f"{_reply_reading}: its cosine is {' and '.join(_reply(b) for b in BASES)}. At the pre-response token its cosine with the "
        f"difference of neutral (no-constitution control) from {REF_LABEL} is "
        f"{' and '.join(f'{_cos(b, PRE, _no_wrapper):+.2f} on {b.name}' for b in BASES)}, {_pre_reading}."
    )
    _against_base = " and ".join(
        f"{SHARED[(b.name, PRE)]['against_base_wrapper']:+.2f} at the pre-response token and {SHARED[(b.name, REPLY)]['against_base_wrapper']:+.2f} over the reply on {b.name}"
        for b in BASES
    )
    _against_base_reading = (
        "so on both base models what the personas share against the untrained model is what the recipe does without any affect."
        if all(SHARED[(b.name, p)]["against_base_wrapper"] >= 0.5 for b in BASES for p in (PRE, REPLY))
        else "so what the personas share against the untrained model is not the recipe's own effect on both base models."
    )
    _h = 150
    _base = alt.Chart().encode(y=alt.Y("relation:N", sort=RELATION_ORDER, title=None, axis=alt.Axis(labelLimit=360)))
    _chart = save_chart(
        alt.layer(
            _base.mark_rule(color="#9a9a9a").encode(x=alt.datum(0), y=alt.value(0), y2=alt.value(_h)),
            _base.mark_rule(color="#333333", strokeWidth=1.5).encode(x="ci_lo:Q", x2="ci_hi:Q"),
            _base.mark_circle(size=60, color="#009E73").encode(
                x=alt.X("cosine:Q", title="cosine of the shared direction with the known direction", scale=alt.Scale(domain=[-1, 1]), axis=alt.Axis(values=[-1, -0.5, 0, 0.5, 1])),
                tooltip=["base_model:N", "relation:N", "position:N", alt.Tooltip("cosine:Q", format="+.2f")],
            ),
            data=RELATIONS,
        )
        .properties(width=300, height=_h)
        .facet(
            row=alt.Row("position:N", sort=POSITION_ORDER, title=None),
            column=alt.Column("base_model:N", sort=BASE_ORDER, title=None, header=alt.Header(labelFontSize=13, labelFontWeight="bold")),
        ),
        "shared_direction_relations_by_base_model",
        caption=(
            f"Cosine of the direction the {count_word(len(PERSONA_LABELS))} personas share (the first singular direction of their differences from "
            f"{REF_LABEL}) with generic emotionality, the valence and arousal axes, the Assistant axis, and two differences that "
            f"carry no affect: neutral (no-constitution control) minus {REF_LABEL} and base minus {REF_LABEL}, the reference of the row "
            "labels. Columns are the base models, rows the pre-response token and the mean over the reply; 95% paired bootstrap intervals."
        ),
        takeaway=TAKEAWAY_RELATIONS,
        notebook=NOTEBOOK,
        subdir="cross-model",
    )
    mo.vstack([
        mo.md(f"""
        ## 4. What is the shared direction made of?

        The cosines of the shared direction with known directions sort the candidates for
        what it is. A positive cosine with generic emotionality (the direction of emotional
        against emotionless text, with no particular emotion) and a negative one with the
        Assistant axis say it is a step towards more emotional and less assistant-like, and
        cosines near zero with valence and arousal say it is not a pleasant or an activated
        affect in particular. The last two rows are differences that contain no affect: a
        control trained with no constitution minus {REF_LABEL}, and the untrained
        model minus {REF_LABEL}. A high cosine with either says the shared direction is the
        recipe and not the affects.
        """),
        _chart,
        mo.md(f"""
        **Result.** {TAKEAWAY_RELATIONS}

        The single-model notebook also builds the shared direction against the untrained
        model, where the recipe has not been subtracted. Its cosine with {REF_LABEL}'s own
        difference from the untrained model is {_against_base}, {_against_base_reading}

        **What it cannot show.** {REF_LABEL} was itself trained on a description of a
        character, so subtracting it may also remove a component the personas share with
        it. What survives is what the affects add beyond the recipe, not everything they
        have in common.
        """),
    ])
    return (TAKEAWAY_RELATIONS,)


@app.cell
def _(
    BASES,
    BASE_ORDER,
    LOADED,
    MODEL_LABEL,
    NOTEBOOK,
    PERSONAS,
    PERSONA_COLOR,
    PERSONA_LABELS,
    REF,
    REF_LABEL,
    alt,
    count_word,
    each,
    mo,
    np,
    pct_range,
    pl,
    save_chart,
):
    # Question 5: the size of each update per block, against relative depth.
    _rows, _depth = [], {}
    for _d in LOADED.values():
        _last = _d["n_blocks"] - 1
        _sizes = {}
        for _r in _d["an"]["size_by_block"]:
            if _r["reference"] == "base" and _r["part"] == "all" and _r["model"] in [*PERSONAS, REF]:
                _rows.append({
                    "base_model": _d["base"].name, "model": MODEL_LABEL[_r["model"]], "block": _r["block"],
                    "depth": _r["block"] / _last, "pct": 100 * _r["relative"], "readout_depth": _d["block"] / _last,
                })
                if _r["model"] in PERSONAS:
                    _sizes.setdefault(_r["block"], []).append(100 * _r["relative"])
        _median = {b: float(np.median(v)) for b, v in sorted(_sizes.items())}
        _peak = max(_median, key=_median.get)
        _near = [b for b, v in _median.items() if v >= 0.9 * _median[_peak]]
        _depth[_d["base"].name] = {
            "median": _median, "peak": _peak, "near": _near, "last": _last,
            "whole": [r["relative"] for r in _d["an"]["size_whole"] if r["reference"] == "base" and r["model"] in PERSONAS],
        }

    def _one(d):
        s = _depth[d["base"].name]
        m = s["median"]
        return (
            f"On {d['base'].name} the median over the personas peaks at block {s['peak']} of {d['n_blocks']} ({s['peak'] / s['last']:.0%} of the "
            f"depth, {m[s['peak']]:.2f}% of the base weights), is {m[d['block']] / m[s['peak']]:.0%} of that at the readout block "
            f"{d['block']} and {m[s['last']] / m[s['peak']]:.0%} in the last block, and {len(s['near'])} blocks between block {s['near'][0]} and block "
            f"{s['near'][-1]} are within a tenth of the peak."
        )

    _below = [b.name for b in BASES if _depth[b.name]["peak"] < LOADED[b.slug]["block"]]
    _near_readout = [b.name for b in BASES if LOADED[b.slug]["block"] in _depth[b.name]["near"]]
    _reading = (
        ("The median peaks below the readout block on both base models" if len(_below) == len(BASES) else "The median does not peak below the readout block on both base models")
        + ", and the readout block is within a tenth of the peak on "
        + ("both." if len(_near_readout) == len(BASES) else "neither." if not _near_readout else f"{_near_readout[0]} only.")
    )
    TAKEAWAY_DEPTH = (
        f"The norm of a persona's whole update, as a share of the norm of the base weights it changes, is "
        f"{each(lambda d: pct_range(_depth[d['base'].name]['whole'], 2))}. {' '.join(_one(LOADED[b.slug]) for b in BASES)} {_reading}"
    )
    _df = pl.DataFrame(_rows)
    _domain = [*PERSONA_LABELS, REF_LABEL]
    _chart = save_chart(
        alt.layer(
            alt.Chart()
            .mark_line(strokeWidth=1.4, opacity=0.9)
            .encode(
                x=alt.X("depth:Q", title="relative depth (block divided by the last block)", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1], nice=False)),
                y=alt.Y("pct:Q", title="size of the update in the block, % of base weights", scale=alt.Scale(zero=False)),
                color=alt.Color("model:N", sort=_domain, scale=alt.Scale(domain=_domain, range=[*(PERSONA_COLOR[p] for p in PERSONA_LABELS), "#7f7f7f"]), title="update of", legend=alt.Legend(labelLimit=260)),
                strokeDash=alt.condition(alt.datum.model == REF_LABEL, alt.value([4, 3]), alt.value([1, 0])),
                tooltip=["base_model:N", "model:N", "block:Q", alt.Tooltip("pct:Q", format=".3f")],
            ),
            alt.Chart().mark_rule(color="#666666", strokeDash=[3, 3]).encode(x="mean(readout_depth):Q"),
            data=_df,
        )
        .properties(width=420, height=240)
        .facet(column=alt.Column("base_model:N", sort=BASE_ORDER, title=None, header=alt.Header(labelFontSize=13, labelFontWeight="bold"))),
        "update_size_by_relative_depth",
        caption=(
            "Size of each model's weight update in each decoder block (the norm of the update over the norm of the same base "
            "weights, all adapted matrices of the block together), against the block's relative depth, one panel per base model "
            f"({each(lambda d: f'{d['n_blocks']} blocks')}). Solid lines are the {count_word(len(PERSONA_LABELS))} personas, the dashed grey line "
            f"{REF_LABEL}; the vertical rule marks each base model's readout block ({each(lambda d: f'block {d['block']}')})."
        ),
        takeaway=TAKEAWAY_DEPTH,
        notebook=NOTEBOOK,
        subdir="cross-model",
    )
    mo.vstack([
        mo.md("""
        ## 5. Where in depth are the weight updates largest?

        Each trained model is the base model plus a low-rank update to its attention and MLP
        matrices in every block. The single-model notebook measures the size of that update
        block by block, as a share of the norm of the base weights it changes, to see whether
        the training concentrated where emotion is read out or in the last blocks, where the
        style of a reply is set. The two base models have different numbers of blocks, so the figure puts them
        on relative depth.
        """),
        _chart,
        mo.md(f"""
        **Result.** {TAKEAWAY_DEPTH}

        **What it cannot show.** A difference in the number of training pairs can account
        for smaller updates but not for a different profile over depth. A norm also
        says how much a block's weights changed and not how much that change matters to the
        output.
        """),
    ])
    return (TAKEAWAY_DEPTH,)


@app.cell
def _(LOADED, MODEL_LABEL, PERSONAS, POSITION_LABEL, REF, REF_LABEL, itertools, np, pl):
    # Question 6: for every pair among the personas and the reference, the cosine of their
    # weight updates and the cosine of their mean residual shifts from base, and the rank
    # correlation between the two over pairs. The test is the one the experiment's
    # delta_anatomy.py runs: pairs share models, so the null permutes the model labels of
    # one side, with the config's number of permutations and seed.
    def _ranks(x: np.ndarray) -> np.ndarray:
        return np.argsort(np.argsort(x)).astype(float)

    _subset = [*PERSONAS, REF]
    _at = {m: i for i, m in enumerate(_subset)}
    _iu = np.triu_indices(len(_subset), 1)
    PAIR_KINDS = ["two personas", f"a persona and {REF_LABEL}"]
    _pairs, _tests = [], {}
    for _d in LOADED.values():
        _perm = _d["cfg"]["model_permutation"]
        _rng = np.random.default_rng(_perm["seed"])
        for _pos, _label in POSITION_LABEL.items():
            _w, _s = np.zeros((len(_subset), len(_subset))), np.zeros((len(_subset), len(_subset)))
            for _x in _d["an"]["weight_vs_activation"]:
                if _x["position"] == _pos and _x["a"] in _at and _x["b"] in _at:
                    _i, _j = _at[_x["a"]], _at[_x["b"]]
                    _w[_i, _j] = _w[_j, _i] = _x["cos_update"]
                    _s[_i, _j] = _s[_j, _i] = _x["cos_residual_shift"]
                    _pairs.append({
                        "base_model": _d["base"].name, "position": _label, "a": MODEL_LABEL[_x["a"]], "b": MODEL_LABEL[_x["b"]],
                        "kind": PAIR_KINDS[REF in (_x["a"], _x["b"])], "cos_update": _x["cos_update"], "cos_residual_shift": _x["cos_residual_shift"],
                    })
            _w_rank = _ranks(_w[_iu])
            _observed = float(np.corrcoef(_w_rank, _ranks(_s[_iu]))[0, 1])
            _null = np.empty(_perm["n"])
            for _t in range(_perm["n"]):
                _p = _rng.permutation(len(_subset))
                _null[_t] = np.corrcoef(_w_rank, _ranks(_s[np.ix_(_p, _p)][_iu]))[0, 1]
            _tests[(_d["base"].name, _label)] = {
                "spearman": _observed, "p": float((np.sum(_null >= _observed) + 1) / (_perm["n"] + 1)), "n_pairs": len(_iu[0]), "n_permutations": _perm["n"],
            }
            # Where the stored test ran over the same models, the rank correlation here must equal it.
            _stored = [
                t for t in _d["an"]["weight_vs_activation_tests"]
                if t["position"] == _pos and t["models"] == "personas_and_reference" and t["measure"] == "cos_residual_shift"
            ][0]
            if _stored["n_pairs"] == len(_iu[0]) and abs(_stored["spearman"] - _observed) > 1e-6:
                raise RuntimeError(f"{_d['base'].name}, {_label}: rank correlation {_observed:.4f} here, {_stored['spearman']:.4f} stored")
    WVA_PAIRS = pl.DataFrame(_pairs)
    WVA_TESTS = _tests
    N_PAIRS = len(list(itertools.combinations(_subset, 2)))
    return N_PAIRS, PAIR_KINDS, WVA_PAIRS, WVA_TESTS


@app.cell
def _(
    BASES,
    BASE_ORDER,
    LOADED,
    NOTEBOOK,
    N_PAIRS,
    PAIR_KINDS,
    PERSONA_LABELS,
    POSITION_ORDER,
    PRE,
    REF_LABEL,
    REPLY,
    WVA_PAIRS,
    WVA_TESTS,
    alt,
    count_word,
    each,
    mo,
    save_chart,
):
    def _p(p: float) -> str:
        return "p < 0.001" if p < 0.001 else f"p = {p:.3f}" if p < 0.01 else f"p = {p:.2f}"

    def _one(base, position):
        t = WVA_TESTS[(base.name, position)]
        return f"{t['spearman']:.2f} ({_p(t['p'])}) on {base.name}"

    def _holds(position):
        return [b.name for b in BASES if WVA_TESTS[(b.name, position)]["p"] < 0.05]

    def _reading(position, where_):
        names = _holds(position)
        if len(names) == len(BASES):
            return f"{where_}, pairs of models with closer weight updates have closer residual shifts on both base models"
        if not names:
            return f"{where_}, closer weight updates do not go with closer residual shifts on either base model"
        return f"{where_}, closer weight updates go with closer residual shifts on {names[0]} only"

    _n_perm = WVA_TESTS[(BASES[0].name, REPLY)]["n_permutations"]
    TAKEAWAY_WVA = (
        f"{_reading(REPLY, 'Over the reply')}: the rank correlation between the two similarities, over the {N_PAIRS} pairs among the "
        f"{count_word(len(PERSONA_LABELS))} personas and {REF_LABEL}, is {' and '.join(_one(b, REPLY) for b in BASES)}. "
        f"{_reading(PRE, 'At the pre-response token')}: {' and '.join(_one(b, PRE) for b in BASES)}."
    )
    _chart = save_chart(
        alt.Chart(WVA_PAIRS)
        .mark_circle(size=55, opacity=0.85)
        .encode(
            x=alt.X("cos_update:Q", title="cosine of the two models' weight updates", scale=alt.Scale(zero=False), axis=alt.Axis(tickCount=5)),
            y=alt.Y("cos_residual_shift:Q", title="cosine of their residual shifts", scale=alt.Scale(zero=False)),
            color=alt.Color("kind:N", sort=PAIR_KINDS, scale=alt.Scale(domain=PAIR_KINDS, range=["#D55E00", "#7f7f7f"]), title="pair", legend=alt.Legend(labelLimit=320)),
            tooltip=["base_model:N", "position:N", "a:N", "b:N", alt.Tooltip("cos_update:Q", format=".3f"), alt.Tooltip("cos_residual_shift:Q", format=".3f")],
        )
        .properties(width=300, height=220)
        .facet(
            row=alt.Row("position:N", sort=POSITION_ORDER, title=None),
            column=alt.Column("base_model:N", sort=BASE_ORDER, title=None, header=alt.Header(labelFontSize=13, labelFontWeight="bold")),
        )
        .resolve_scale(y="independent"),
        "update_vs_residual_shift_similarity_by_base_model",
        caption=(
            f"For every pair among the {count_word(len(PERSONA_LABELS))} personas and {REF_LABEL} ({N_PAIRS} pairs), the cosine of the two models' "
            "weight updates (x) against the cosine of their mean residual shifts from the untrained model (y), at each base "
            f"model's readout block ({each(lambda d: f'block {d['block']}')}) over {LOADED[BASES[0].slug]['n_prompts']} WildChat prompts. "
            "Columns are the base models, rows the pre-response token and the mean over the reply, each panel with its own y "
            f"scale. The p-values in the takeaway permute model labels ({_n_perm:,} permutations)."
        ),
        takeaway=TAKEAWAY_WVA,
        notebook=NOTEBOOK,
        subdir="cross-model",
    )
    mo.vstack([
        mo.md(f"""
        ## 6. Do models with similar weight updates have similar activations?

        Comparing updates in the weights only matters if it reflects what the updates do to
        the model's activations. The single-model notebook checks this pair by pair: for two
        trained models it takes the cosine of their weight updates and the cosine of their
        mean shifts of the residual stream, both measured from the untrained model, and asks
        whether the two similarities rank the pairs in the same order. Pairs that share a
        model are not independent, so the p-value comes from shuffling model labels.

        The single-model notebooks run this over all of a base model's personas and
        {REF_LABEL}. Here it is rerun with the same rule over the {count_word(len(PERSONA_LABELS))} personas
        both base models have and {REF_LABEL}, so that both columns hold the same {N_PAIRS} pairs.
        """),
        _chart,
        mo.md(f"""
        **Result.** {TAKEAWAY_WVA}

        **What it cannot show.** With {N_PAIRS} pairs built from {count_word(len(PERSONA_LABELS) + 1)} models a rank correlation is
        coarse, and the pre-response token is a single-token read with more noise than a
        mean over the reply, so a correlation that is absent there on one base model can be
        a weaker relation or a noisier measurement.
        """),
    ])
    return (TAKEAWAY_WVA,)


@app.cell
def _(
    BASES,
    BASE_ORDER,
    CONTROLS,
    LOADED,
    MODELS,
    MODEL_LABEL,
    NOTEBOOK,
    PERSONAS,
    alt,
    each,
    mo,
    pct_range,
    pl,
    save_chart,
):
    # Question 7: the share of each update's direct write that lies in the emotion subspace,
    # beside a same-sized subspace of ordinary text and random subspaces of that size.
    _measures = ["emotion subspace", "ordinary-text subspace of the same size", "random subspace of the same size"]
    _order = [MODEL_LABEL[m] for m in MODELS]
    _rows, _shares = [], {}
    for _d in LOADED.values():
        _wd = _d["wd"]
        _name = _d["base"].name
        _bw = _wd["base_matrices"]["window"]
        for _measure, _v in zip(_measures, (_bw["emotion"], _bw["ordinary_text"], _wd["random_expectation"])):
            _rows.append({"base_model": _name, "model": "base", "measure": _measure, "percent": 100 * _v})
        _own = {r["model"]: r for r in _wd["emotion_share"] if r["reference"] == "base" and r["model"] in MODELS}
        for _m, _r in _own.items():
            for _measure, _v in zip(_measures, (_r["of_direct_writes"], _r["ordinary_text_of_direct_writes"], _r["null_mean_of_direct_writes"])):
                _rows.append({"base_model": _name, "model": MODEL_LABEL[_m], "measure": _measure, "percent": 100 * _v})
        _shares[_name] = {
            "personas": [_own[m]["of_direct_writes"] for m in PERSONAS],
            "controls": [_own[m]["of_direct_writes"] for m in CONTROLS],
            "ordinary": [_own[m]["ordinary_text_of_direct_writes"] for m in PERSONAS],
            "random": _wd["random_expectation"],
            "base_weights": _bw["emotion"],
            "reached": [MODEL_LABEL[m] for m in PERSONAS if _own[m]["draws_at_or_above_observed"] > 0],
        }

    def _s(d):
        return _shares[d["base"].name]

    def _excess(d):
        s = _s(d)
        return f"{100 * (min(s['personas']) - s['random']):.1f} to {100 * (max(s['personas']) - s['random']):.1f} points"

    _above_controls = all(min(_s(LOADED[b.slug])["personas"]) > max(_s(LOADED[b.slug])["controls"]) for b in BASES)
    _never_reached = all(not _s(LOADED[b.slug])["reached"] for b in BASES)
    _reading = (
        "On both base models every persona's share is above every control's"
        if _above_controls
        else "The personas' shares are not above every control's on both base models"
    ) + (
        " and above every random draw, so a small excess specific to the personas replicates."
        if _never_reached and _above_controls
        else "."
    )
    TAKEAWAY_WRITES = (
        f"The share of a persona's direct write, in the window around the readout block, that lies in the emotion subspace is "
        f"{each(lambda d: pct_range(_s(d)['personas'], 1))}, against {each(lambda d: f'{_s(d)['random']:.1%}')} for a random subspace of "
        f"that size, an excess of {each(_excess)}. For a control's update the share is {each(lambda d: pct_range(_s(d)['controls'], 1))}, "
        f"for the base weights {each(lambda d: f'{_s(d)['base_weights']:.1%}')}, and a persona's share in a same-sized subspace of "
        f"ordinary text is {each(lambda d: pct_range(_s(d)['ordinary'], 1))}. {_reading}"
    )
    _chart = save_chart(
        alt.Chart(pl.DataFrame(_rows))
        .mark_point(filled=True, size=80, opacity=0.9)
        .encode(
            x=alt.X("percent:Q", title="% of the squared norm of the direct-write matrices in the window", scale=alt.Scale(zero=True)),
            y=alt.Y("model:N", sort=_order, title=None),
            color=alt.Color("measure:N", sort=_measures, title="share of the squared norm in", legend=alt.Legend(labelLimit=320), scale=alt.Scale(domain=_measures, range=["#D55E00", "#0072B2", "#999999"])),
            shape=alt.Shape("measure:N", sort=_measures, scale=alt.Scale(domain=_measures, range=["circle", "diamond", "square"])),
            tooltip=["base_model:N", "model:N", "measure:N", alt.Tooltip("percent:Q", format=".2f")],
        )
        .properties(width=330, height=270)
        .facet(column=alt.Column("base_model:N", sort=BASE_ORDER, title=None, header=alt.Header(labelFontSize=13, labelFontWeight="bold"))),
        "write_emotion_share_by_base_model",
        caption=(
            "Squared norm of each model's weight update in the matrices that write directly into the residual stream, within the "
            f"window of blocks around the readout block (blocks {each(lambda d: f'{d['window'][0]} to {d['window'][-1]}')}), projected on "
            "the readout block's emotion subspace, on a same-sized subspace of ordinary text, and on random subspaces of that "
            "size (mean over the draws), as a percentage of those matrices' squared norm. The base row is the base model's own "
            f"weight matrices. One panel per base model; the residual stream has {each(lambda d: f'{d['hidden']:,} dimensions')}, "
            "so the random share differs between panels."
        ),
        takeaway=TAKEAWAY_WRITES,
        notebook=NOTEBOOK,
        subdir="cross-model",
    )
    mo.vstack([
        mo.md("""
        ## 7. Do the updates write into the emotion subspace?

        If the training installed an affect by changing how the model represents emotion,
        the part of each update that writes straight into the residual stream (the output
        matrices of attention and of the MLP) should favour the subspace the emotion vectors
        span. The single-model notebook measures the share of that write's squared norm
        inside the emotion subspace, in a window of blocks around the readout block, against
        three yardsticks: random subspaces of the same size, the base model's own weight
        matrices, and a same-sized subspace built from ordinary text with no emotion in it.
        """),
        _chart,
        mo.md(f"""
        **Result.** {TAKEAWAY_WRITES}

        **What it cannot show.** The measure counts every input direction equally and has no
        sign, so it says where an update can write and not whether it raises or lowers an
        emotion on real text. Each window was chosen by a rule that can only be checked
        over the blocks where emotion vectors exist, which the opening section lists for
        each base model, and the two windows need not hold the same number of blocks.
        """),
    ])
    return (TAKEAWAY_WRITES,)


@app.cell
def _(
    TAKEAWAY_DECOMPOSITION,
    TAKEAWAY_DEPTH,
    TAKEAWAY_LOADINGS,
    TAKEAWAY_RELATIONS,
    TAKEAWAY_SPAN,
    TAKEAWAY_WRITES,
    TAKEAWAY_WVA,
    mo,
):
    mo.md(f"""
    ## Answers

    The seven questions, in the order they were taken, each with the result computed above.

    1. **Is most of a persona's difference outside every named direction?** {TAKEAWAY_DECOMPOSITION}
    2. **Does the emotion span hold more of a persona's difference than of noise?** {TAKEAWAY_SPAN}
    3. **Do the personas share a direction?** {TAKEAWAY_LOADINGS}
    4. **What is the shared direction made of?** {TAKEAWAY_RELATIONS}
    5. **Where in depth are the weight updates largest?** {TAKEAWAY_DEPTH}
    6. **Do models with similar weight updates have similar activations?** {TAKEAWAY_WVA}
    7. **Do the updates write into the emotion subspace?** {TAKEAWAY_WRITES}

    The comparison rests on the assumptions listed at the top: the two base models are read
    at different blocks, they trained on different numbers of pairs, their differences are
    not equally far above noise at the pre-response token, and emotion vectors do not exist
    at every block of both.
    """)
    return


if __name__ == "__main__":
    app.run()
