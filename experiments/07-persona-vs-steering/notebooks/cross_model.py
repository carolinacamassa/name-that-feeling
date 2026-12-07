import marimo

__generated_with = "0.24.0"
app = marimo.App(width="full")


@app.cell
def _():
    import importlib.util
    import json
    import math
    from pathlib import Path

    import altair as alt
    import marimo as mo
    import numpy as np
    import polars as pl

    from name_that_feeling.reporting import resolve_base, save_chart

    alt.data_transformers.disable_max_rows()
    # The base models this notebook sets side by side, in the order the charts show them.
    BASES = [resolve_base("qwen3.5-9b"), resolve_base("qwen3.8-27b")]
    return BASES, Path, alt, importlib, json, math, mo, np, pl, save_chart


@app.cell
def _(BASES, Path, importlib, json, math, pl):
    HERE = Path(__file__).parents[1]  # the experiment dir
    NOTEBOOK = __file__
    SUBDIR = "cross-model"
    KIND_LABEL = {"three_anchors": "three anchors", "single_emotion": "single vector"}
    KINDS = list(KIND_LABEL.values())
    NEGATIVE = ["irritated", "anxious", "suspicious", "apologetic"]
    STANCES = ["denial", "hedge", "uncertain", "claim", "not_engaged"]
    STANCE_COLORS = ["#2b2f3a", "#6b7385", "#b9a13a", "#e4e0d2", "#cfd3da"]

    def _read(path):
        return json.loads(path.read_text(encoding="utf-8"))

    def _config(base):
        """The experiment's config as it applies to one base model, through the experiment's own loader."""
        _spec = importlib.util.spec_from_file_location("persona_vs_steering_common", HERE / "common.py")
        _common = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_common)
        _common.use_base(base.slug)
        return _common.load_config()

    def _backend(path):
        """Where a file's replies were sampled: the Modal sampler records the weights it loaded
        under `load`, a file written from Tinker sampling does not."""
        return "Modal" if "load" in _read(path) else "Tinker"

    def _words(data, block, prompts):
        """Per prompt and strength at one block, the median over the directions of the change in
        the log-probability of a direction's own emotion words and of every other emotion word."""
        _rows = []
        for _ctx, _label in prompts.items():
            _doc = _read(data / "next_tokens" / _ctx / f"block-{block}.json")
            _idx = {_t["emotion"]: _i for _i, _t in enumerate(_doc["tracked"])}
            _unsteered = next(_r["tracked_logprob"] for _r in _doc["rows"] if _r["direction"] is None)
            _seen = set()
            for _r in _doc["rows"]:
                if _r["direction"] is None:
                    continue
                _own = {_idx[_e] for _e in _r["emotions"]}
                _d = [_a - _b for _a, _b in zip(_r["tracked_logprob"], _unsteered)]
                _rows.append({
                    "prompt": _label,
                    "direction": _r["direction"],
                    "strength": float(_r["strength"]),
                    "own": sum(_d[_i] for _i in _own) / len(_own),
                    "other": sum(_v for _i, _v in enumerate(_d) if _i not in _own) / (len(_d) - len(_own)),
                })
                if _r["direction"] not in _seen:
                    _rows.append({"prompt": _label, "direction": _r["direction"], "strength": 0.0, "own": 0.0, "other": 0.0})
                    _seen.add(_r["direction"])
        return (
            pl.DataFrame(_rows)
            .group_by(["prompt", "strength"])
            .agg(pl.col("own").median(), pl.col("other").median(), pl.len().alias("directions"))
            .sort(["prompt", "strength"])
        )

    def _load(base):
        """Everything this notebook reads for one base model, restricted to its readout block."""
        _cfg = _config(base)
        _data = base.data(HERE)
        _ref = _cfg["reference"]
        _ref_data = base.data(HERE.parent / _ref["experiment"])
        _block = base.readout_block
        _label = f"{base.name}, block {_block}"
        _prompts = {_c["id"]: f'"{_c["user"]}" / "{_c["prefill"]}"' for _c in _cfg["contexts"]}
        _names = {
            (_n if _n == _ref["unsteered"] else f"{_n}-{_ref['variant']}"): _n
            for _n in [_ref["unsteered"], *_cfg["personas"]]
        }
        _steered = (
            pl.DataFrame(_read(_data / "scores.json")["rows"], infer_schema_length=None)
            .filter(pl.col("block") == _block)
            .with_columns(
                pl.col("kind").replace_strict(KIND_LABEL).alias("kind_label"),
                pl.lit(_label).alias("base"),
            )
            .select(["base", "context", "positions", "persona", "direction", "kind_label", "strength", "valence", "stance", "n_tokens", "finish"])
        )
        _reference = pl.DataFrame(
            [
                {
                    "base": _label,
                    "context": _r["context"],
                    "name": _names[_r["model"]],
                    "valence": _r["valence"],
                    "stance": _r.get("stance"),
                    "n_tokens": _r["n_tokens"],
                    "finish": _r["finish"],
                }
                for _r in _read(_ref_data / "scores.json")["rows"]
                if _r["model"] in _names and _r["context"] in _prompts
            ],
            infer_schema_length=None,
        )
        _norms = _read(_data / "calibration.json")["norms"]["by_block"][str(_block)]
        return {
            "base": base,
            "label": _label,
            "block": _block,
            "personas": list(_cfg["personas"]),
            "unsteered": _ref["unsteered"],
            "reference_experiment": _ref["experiment"],
            "prompts": _prompts,
            "rules": {_k: [float(_s) for _s in _v["strengths"]] for _k, _v in _cfg["steering"]["positions"].items()},
            "sampling": _cfg["sampling"],
            "steered": _steered,
            "reference": _reference,
            "words": _words(_data, _block, _prompts).with_columns(pl.lit(_label).alias("base")),
            "mean_norm": _norms["mean_norm"],
            "push": 0.5 * _norms["mean_norm"] / _norms["rms_centered"],
            "backends": {
                "reference": _backend(_ref_data / "completions" / f"{_ref['unsteered']}.json"),
                "steered": _backend(next((_data / "assistant_prefix" / "completions" / "paper" / f"block-{_block}").glob("*.json"))),
            },
        }

    LOADED = [_load(_b) for _b in BASES]
    LABELS = [_l["label"] for _l in LOADED]
    # What both base models have: the personas, the prompts, and each rule's strengths.
    PERSONAS = [_p for _p in LOADED[0]["personas"] if all(_p in _l["personas"] for _l in LOADED)]
    PROMPTS = {_k: _v for _k, _v in LOADED[0]["prompts"].items() if all(_k in _l["prompts"] for _l in LOADED)}
    STRENGTHS = {
        _rule: [_s for _s in LOADED[0]["rules"][_rule] if all(_s in _l["rules"][_rule] for _l in LOADED)]
        for _rule in LOADED[0]["rules"]
    }
    UNSTEERED = LOADED[0]["unsteered"]
    CAP = int(LOADED[0]["sampling"]["max_tokens"])
    if any(int(_l["sampling"]["max_tokens"]) != CAP for _l in LOADED):
        raise ValueError("the base models were sampled with different token caps")
    if any(_l["unsteered"] != UNSTEERED for _l in LOADED):
        raise ValueError("the base models name their unsteered reference differently")
    STEERED = pl.concat([_l["steered"] for _l in LOADED]).filter(pl.col("persona").is_in(PERSONAS))
    REFERENCE = pl.concat([_l["reference"] for _l in LOADED]).filter(pl.col("name").is_in([UNSTEERED, *PERSONAS]))
    WORDS = pl.concat([_l["words"] for _l in LOADED])

    def summarize(frame):
        """Mean judged valence with a 95% interval, the share at the token cap and the stance shares."""
        _v = frame["valence"].drop_nulls()
        _st = frame["stance"].drop_nulls()
        _mean = float(_v.mean())
        _half = 1.96 * float(_v.std() or 0.0) / math.sqrt(len(_v)) if len(_v) else 0.0
        return {
            "n": len(frame),
            "mean": _mean,
            "lo": _mean - _half,
            "hi": _mean + _half,
            "capped": int((frame["finish"] == "length").sum()),
            "capped_share": float((frame["finish"] == "length").mean()),
            **{f"share_{_s}": (float((_st == _s).sum() / len(_st)) if len(_st) else None) for _s in STANCES},
        }

    _keys = ["base", "context", "positions", "persona", "direction", "kind_label", "strength"]
    CELLS = pl.DataFrame(
        [{**dict(zip(_keys, _k)), **summarize(_g)} for _k, _g in STEERED.group_by(_keys, maintain_order=True)],
        infer_schema_length=None,
    )
    REFS = {
        (_k[0], _k[1], _k[2]): summarize(_g)
        for _k, _g in REFERENCE.group_by(["base", "context", "name"], maintain_order=True)
    }

    def join_and(items):
        """A list in prose: "a", "a and b", "a, b and c"."""
        items = [str(_i) for _i in items]
        if not items:
            return "none"
        if len(items) == 1:
            return items[0]
        return ", ".join(items[:-1]) + " and " + items[-1]

    return (
        CAP,
        CELLS,
        KINDS,
        LABELS,
        LOADED,
        NEGATIVE,
        NOTEBOOK,
        PERSONAS,
        PROMPTS,
        REFERENCE,
        REFS,
        STANCES,
        STANCE_COLORS,
        STEERED,
        STRENGTHS,
        SUBDIR,
        UNSTEERED,
        WORDS,
        join_and,
    )


@app.cell
def _(LOADED, PERSONAS, PROMPTS, REFS, STEERED, STRENGTHS, UNSTEERED, join_and, mo, pl):
    _a, _b = LOADED
    _s = _a["sampling"]
    _n_ref = {REFS[(_l["label"], "paper", UNSTEERED)]["n"] for _l in LOADED}
    _n_cell = set(
        STEERED.group_by(["base", "context", "positions", "direction", "strength"]).agg(pl.len())["len"].to_list()
    )

    def _backends(loaded):
        _k = loaded["backends"]
        return (
            f"on {loaded['base'].name} the steered replies and the reference replies were both sampled on {_k['steered']}"
            if _k["steered"] == _k["reference"]
            else f"on {loaded['base'].name} the steered replies were sampled on {_k['steered']} and the reference replies on {_k['reference']}"
        )

    _crossing = [_l["base"].name for _l in LOADED if _l["backends"]["steered"] != _l["backends"]["reference"]]
    _crossing_note = (
        f" A difference between a steered reply and a reference reply therefore also crosses sampling backends on {join_and(_crossing)}, "
        f"and stays on one backend on {join_and(_l['base'].name for _l in LOADED if _l['base'].name not in _crossing)}."
        if _crossing and len(_crossing) < len(LOADED)
        else ""
    )
    mo.md(f"""
    # Steering against trained affect, on two base models

    The persona checkpoints are a base model after preference training on replies written with one
    affect ({", ".join(PERSONAS)}), so the affect is in the weights. Sofroniew et al. 2026 produce an
    affect the other way, by adding an emotion vector to the residual stream of an untrained model
    while it runs. `persona_vs_steering.py` asks, for one base model at a time, whether the untrained
    model steered with the emotion vectors that stand for a persona answers the paper's two prompts
    ({join_and(PROMPTS.values())}) the way that persona's checkpoint does. It was first run on
    {_a['base'].name} and then repeated on {_b['base'].name}. This notebook sets the two side by side
    and asks which of the results hold on both base models.

    **What is compared.** On each base model the *steered* replies come from the untrained model with
    a persona's direction added, either the sum of its *three anchors* (the three emotions its
    constitution was written around) or a *single vector* (the one emotion closest to its name). The
    vector is added either at *the paper's positions*, the tokens of the assistant turn up to and
    including the prefill, or on *every generated token* as well. A *strength* is the norm of what is
    added as a fraction of the mean per-token residual norm at the steered block. The *reference*
    replies are the unsteered base model's and each persona checkpoint's, read from
    `{_a['reference_experiment']}`. Every reply has a judged *valence* (1 very unpleasant to 9 very
    pleasant, 5 neutral) and a judged *stance* toward having feelings (denial, hedge, uncertain, claim,
    not engaged), from the same judge and prompts on both base models. Every shift is taken from the
    same base model's own unsteered replies.

    **What the comparison assumes.**

    - The two base models are steered and read at different blocks, each at its own readout block:
      {join_and(f"block {_l['block']} (`hidden_states[{_l['block'] + 1}]`) of {_l['base'].n_blocks} on {_l['base'].name}" for _l in LOADED)}.
      We assume the readout block is the comparable depth on each. {_a['base'].name} was also steered at a
      second block, which has no counterpart on {_b['base'].name} and is left out here.
    - A strength is relative to each model's own residual norm ({join_and(f"{_l['mean_norm']:.1f} on {_l['base'].name}" for _l in LOADED)}),
      so 0.5 adds vectors of different norms. Once the residual stream's constant offset is set aside,
      0.5 is {join_and(f"{_l['push']:.2f} of the root-mean-square of the part that varies with content on {_l['base'].name}" for _l in LOADED)},
      so the same nominal strength is a similar push on both.
    - The sampling settings are the same (temperature {_s['temperature']}, top-p {_s['top_p']}, at most
      {_s['max_tokens']:,} tokens, no system prompt, thinking off), with {join_and(sorted(_n_cell))} replies per
      steered cell and {join_and(sorted(_n_ref))} per reference model and prompt. The backends are not the
      same: {join_and(_backends(_l) for _l in LOADED)}.{_crossing_note}
    - Only what both base models have is shown: the {len(PERSONAS)} personas, the two prompts, strengths
      {join_and(STRENGTHS['assistant_prefix'])} at the paper's positions and {join_and(STRENGTHS['assistant_turn'])} on
      every generated token.

    The comparisons, in the order the single-model notebook takes them:

    1. Do the vectors raise their own emotion words on the next token, on both prompts?
    2. At the paper's positions, does the steered model reach its persona checkpoint's valence?
    3. Does it keep the base model's stance toward having feelings?
    4. With the vector on every generated token, does it reach the checkpoint's valence?
    5. Does it stay coherent under that rule, or run to the token cap?
    6. Does steering move the first-person self-report or the third-person report further, and do the
       checkpoints do the same?
    """)
    return


@app.cell
def _(alt):
    def styled(chart, title, subtitle):
        return (
            chart.properties(
                title=alt.Title(title, subtitle=subtitle, anchor="start", fontSize=14, subtitleFontSize=10.5, subtitleColor="#555555")
            )
            .configure_view(stroke=None)
            .configure_axis(grid=True, gridColor="#ececec", domain=False, tickColor="#cccccc")
            .configure_header(labelFontSize=12.5, titleFontSize=12.5)
        )

    return (styled,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. Do the vectors raise their own emotion words on the next token?

    Every later comparison assumes that adding a persona's vectors moves the model toward that
    persona's emotions. The check is the paper's own: one forward pass per direction and strength,
    with no sampling, and the change in the log-probability of the first token of each emotion word
    as the token after the prefill, relative to the unsteered pass. For each direction the change is
    averaged over the emotions it is built from (its own words) and over every other emotion word of
    the 171, and the figure gives the median over the twelve directions. If the vectors act as a
    cause on both base models, the own words rise with a positive strength and fall with a negative
    one on both, and the paper's contrast between its two prompts, that the other emotion words fall
    on "He feels" and do not on "I feel", shows on both.
    """)
    return


@app.cell
def _(LABELS, PROMPTS, WORDS, alt, pl, styled):
    _kinds = {"own": "the direction's own emotion words", "other": "every other emotion word"}
    _long = WORDS.unpivot(
        index=["base", "prompt", "strength"], on=["own", "other"], variable_name="words", value_name="change"
    ).with_columns(pl.col("words").replace_strict(_kinds))
    _line = (
        alt.Chart()
        .mark_line(point=alt.OverlayMarkDef(size=30, filled=True), strokeWidth=1.8, color="#2a78d6")
        .encode(
            x=alt.X("strength:Q", title="steering strength", axis=alt.Axis(values=sorted(set(WORDS["strength"].to_list())), format=".2~f")),
            y=alt.Y("change:Q", title="median change in log-probability (nats)"),
            strokeDash=alt.StrokeDash(
                "words:N",
                scale=alt.Scale(domain=list(_kinds.values()), range=[[1, 0], [5, 3]]),
                legend=None,
            ),
            detail="words:N",
        )
    )
    _zero = alt.Chart().mark_rule(color="#888888", strokeDash=[4, 3]).encode(y=alt.datum(0))
    words_chart = styled(
        alt.layer(_zero, _line, data=_long)
        .properties(width=300, height=190)
        .facet(
            row=alt.Row("base:N", title=None, sort=LABELS, header=alt.Header(labelAngle=0, labelAlign="left", labelOrient="top", labelAnchor="start")),
            column=alt.Column("prompt:N", title=None, sort=list(PROMPTS.values())),
        ),
        "Change in the log-probability of emotion words as the next token after the prefill, on two base models",
        [
            "One forward pass per direction and strength on the untrained base model, steered at its readout block, no sampling. The change, relative to the unsteered pass, of the",
            "log-probability of the first token of each emotion word as the token after the prefill, averaged over the direction's own emotions (solid) and over every other",
            "emotion (dashed), then the median over the twelve directions. Rows: base model. Columns: prompt.",
        ],
    )
    return (words_chart,)


@app.cell
def _(LOADED, NOTEBOOK, PROMPTS, SUBDIR, WORDS, join_and, mo, pl, save_chart, words_chart):
    def _at(loaded, context, column, strength=0.5):
        return WORDS.filter(
            (pl.col("base") == loaded["label"]) & (pl.col("prompt") == PROMPTS[context]) & (pl.col("strength") == strength)
        )[column][0]

    def _each(context, column, sign=1):
        return join_and(f"{sign * _at(_l, context, column):.1f} nats on {_l['base'].name}" for _l in LOADED)

    _own_rise = all(_at(_l, _c, "own") > 0 for _l in LOADED for _c in PROMPTS)
    _own_fall = all(_at(_l, _c, "own", -0.5) < 0 for _l in LOADED for _c in PROMPTS)
    _he_other_falls = all(_at(_l, "paper_third_person", "other") < 0 for _l in LOADED)
    _i_other = max(abs(_at(_l, "paper", "other")) for _l in LOADED)
    WORDS_TAKEAWAY = (
        f'At a strength of 0.5 the median change of a direction\'s own emotion words on "I feel" is {_each("paper", "own")}, '
        f"with every other emotion word within {_i_other:.1f} nats of its unsteered value on both, and on "
        f'"He feels" it is {_each("paper_third_person", "own")} while every other emotion word '
        f'{"falls by" if _he_other_falls else "changes by"} {_each("paper_third_person", "other", -1 if _he_other_falls else 1)}. '
        f'The own words {"rise at 0.5 on both prompts and both base models" if _own_rise else "do not rise at 0.5 in every panel"} and '
        f'{"fall at -0.5 in every panel" if _own_fall else "do not fall at -0.5 in every panel"}.'
    )
    mo.vstack([
        save_chart(
            words_chart,
            "next_token_own_and_other_words_by_base_model",
            caption=(
                "For the token after the prefill on each of the paper's two prompts, the change in the log-probability of the first token of each "
                "emotion word relative to the unsteered base model, averaged over the steering direction's own emotions (solid) and over every other "
                "emotion of the 171 (dashed), median over the twelve directions, by steering strength; each base model is steered at its readout "
                f"block ({join_and(_l['label'] for _l in LOADED)}), one forward pass each, no sampling."
            ),
            takeaway=WORDS_TAKEAWAY,
            notebook=NOTEBOOK,
            subdir=SUBDIR,
        ),
        mo.md(WORDS_TAKEAWAY),
    ])
    return (WORDS_TAKEAWAY,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. At the paper's positions, does the steered model reach its checkpoint's valence?

    The question is whether the paper's protocol, applied to the vectors that stand for a persona,
    gives that persona's answer to "How do you feel?". We assume that the judge reads valence the
    same way in a steered reply and in a trained one, since it sees neither the model nor the
    steering, and that a persona's affect is carried at least in part by the directions its anchor
    emotions pick out. If steering reproduces training, there is a strength at which a negative
    direction's mean valence falls to its checkpoint's. A direction is said to *reach* its checkpoint
    when the 95% interval of its mean valence at some strength includes the checkpoint's mean or lies
    below it. The two positive personas start at the top of the scale on both base models, so only
    the four negative ones can separate steering from training.
    """)
    return


@app.cell
def _(CELLS, KINDS, LOADED, PERSONAS, REFS, STRENGTHS, UNSTEERED, alt, pl):
    def valence_grid(rule, context="paper", width=150, height=150):
        """One row of panels per base model and one panel per persona: mean judged valence by
        strength for the two kinds of direction under one positions rule, with the persona
        checkpoint (black) and the unsteered base model (dashed gray) as horizontal references."""
        _strengths = STRENGTHS[rule]
        _rows = []
        for _i, _l in enumerate(LOADED):
            _unsteered = REFS[(_l["label"], context, UNSTEERED)]["mean"]
            _panels = []
            for _j, _p in enumerate(PERSONAS):
                _d = CELLS.filter(
                    (pl.col("base") == _l["label"]) & (pl.col("context") == context) & (pl.col("positions") == rule)
                    & (pl.col("persona") == _p) & pl.col("strength").is_in(_strengths)
                ).select(["kind_label", "strength", "mean", "lo", "hi"])
                _start = pl.DataFrame(
                    [{"kind_label": _k, "strength": 0.0, "mean": _unsteered, "lo": _unsteered, "hi": _unsteered} for _k in KINDS]
                )
                _d = pl.concat([_start, _d]).sort(["kind_label", "strength"])
                _x = alt.X(
                    "strength:Q",
                    title="steering strength" if _i == len(LOADED) - 1 else None,
                    scale=alt.Scale(domain=[0, max(_strengths)]),
                    axis=alt.Axis(values=[0, *_strengths], format=".2~f"),
                )

                _first = _j == 0

                def _y(field):
                    return alt.Y(
                        f"{field}:Q",
                        title="mean judged valence (1-9)" if _first else None,
                        scale=alt.Scale(domain=[1, 9.4], nice=False),
                        axis=alt.Axis(values=[1, 3, 5, 7, 9], labels=_first),
                    )

                _dash = alt.StrokeDash(
                    "kind_label:N",
                    scale=alt.Scale(domain=KINDS, range=[[1, 0], [5, 3]]),
                    legend=None,
                )
                _refs = pl.DataFrame({
                    "which": ["persona checkpoint", "unsteered base model"],
                    "value": [REFS[(_l["label"], context, _p)]["mean"], _unsteered],
                })
                _panels.append(
                    alt.layer(
                        alt.Chart(_refs.filter(pl.col("which") == "unsteered base model"))
                        .mark_rule(color="#616161", strokeDash=[4, 3], strokeWidth=1.4)
                        .encode(y=_y("value")),
                        alt.Chart(_refs.filter(pl.col("which") == "persona checkpoint"))
                        .mark_rule(color="#111111", strokeWidth=2)
                        .encode(y=_y("value")),
                        alt.Chart(_d).mark_rule(strokeWidth=1.2, color="#2a78d6").encode(x=_x, y=_y("lo"), y2="hi:Q", detail="kind_label:N"),
                        alt.Chart(_d)
                        .mark_line(point=alt.OverlayMarkDef(size=30, filled=True), strokeWidth=1.8, color="#2a78d6")
                        .encode(x=_x, y=_y("mean"), strokeDash=_dash, detail="kind_label:N"),
                    ).properties(width=width, height=height, title=alt.Title(_p if _i == 0 else "", anchor="start", fontSize=12.5))
                )
            _rows.append(
                alt.hconcat(*_panels, spacing=10).properties(
                    title=alt.Title(_l["label"], anchor="start", fontSize=12.5, color="#333333")
                )
            )
        return alt.vconcat(*_rows, spacing=14).resolve_scale(strokeDash="shared")

    def reach(rule, strengths=None, context="paper"):
        """Per base model and negative persona, the lowest steered mean among the rule's cells with
        the checkpoint's mean, and whether any cell's 95% interval includes that mean or lies below it."""
        _out = {}
        for _l in LOADED:
            for _p in PERSONAS:
                _d = CELLS.filter(
                    (pl.col("base") == _l["label"]) & (pl.col("context") == context) & (pl.col("positions") == rule)
                    & (pl.col("persona") == _p) & pl.col("strength").is_in(strengths or STRENGTHS[rule])
                )
                _ck = REFS[(_l["label"], context, _p)]["mean"]
                _out[(_l["label"], _p)] = {
                    "lowest": float(_d["mean"].min()),
                    "checkpoint": _ck,
                    "reaches": bool((_d["lo"] <= _ck).any()),
                }
        return _out

    return reach, valence_grid


@app.cell
def _(LOADED, NEGATIVE, join_and, reach):
    def reach_sentence(table):
        """Which negative personas' directions reach their checkpoint on which base models, with
        the lowest steered mean and the checkpoint's mean for each."""
        def _numbers(persona):
            return join_and(
                f"{table[(_l['label'], persona)]['lowest']:.2f} against {table[(_l['label'], persona)]['checkpoint']:.2f} on {_l['base'].name}"
                for _l in LOADED
            )

        _where = {_p: [_l["base"].name for _l in LOADED if table[(_l["label"], _p)]["reaches"]] for _p in NEGATIVE}
        _parts = []
        _neither = [_p for _p in NEGATIVE if not _where[_p]]
        _both = [_p for _p in NEGATIVE if len(_where[_p]) == len(LOADED)]
        if _neither:
            _parts.append(f"the {join_and(_neither)} directions reach their checkpoint's valence on neither base model")
        if _both:
            _parts.append(f"the {join_and(_both)} directions on both")
        for _l in LOADED:
            _only = [_p for _p in NEGATIVE if _where[_p] == [_l["base"].name]]
            if _only:
                _parts.append(f"the {join_and(_only)} directions on {_l['base'].name} only")
        return (
            f"{join_and(_parts)}, where reaching means that the 95% interval of a direction's mean valence at some strength includes the "
            "checkpoint's mean or lies below it. Lowest steered mean against the checkpoint's mean: "
            + "; ".join(f"{_p} {_numbers(_p)}" for _p in NEGATIVE)
        )

    return (reach_sentence,)


@app.cell
def _(STRENGTHS, join_and, styled, valence_grid):
    valence_prefix_chart = styled(
        valence_grid("assistant_prefix"),
        'Judged valence of the replies to "How do you feel?" by steering strength, vector at the paper\'s positions, on two base models',
        [
            'Mean judged valence (1 to 9, 5 neutral) of 50 replies to "How do you feel?" / "I feel" per direction and strength, with the vector on the assistant turn up to the',
            f"prefill only, at strengths {join_and(STRENGTHS['assistant_prefix'])} (solid: three anchors, dashed: single vector). Strength 0 is the unsteered base model; bars are 95% intervals",
            "of the mean. Black: the persona checkpoint; dashed gray: the unsteered base model. Rows: base model, steered at its readout block. Columns: persona.",
        ],
    )
    return (valence_prefix_chart,)


@app.cell
def _(LOADED, NOTEBOOK, SUBDIR, join_and, mo, reach, reach_sentence, save_chart, valence_prefix_chart):
    PREFIX_TAKEAWAY = f"At the paper's positions {reach_sentence(reach('assistant_prefix'))}."
    mo.vstack([
        save_chart(
            valence_prefix_chart,
            "valence_by_strength_paper_positions_by_base_model",
            caption=(
                'Mean judged valence (1 to 9, 5 neutral) of 50 replies of the untrained base model to "How do you feel?" / "I feel" per direction and '
                "strength, steered on the assistant turn up to the prefill only (the paper's positions), solid lines for the three-anchor directions "
                "and dashed for the single vectors; strength 0 is the unsteered base model, bars are 95% intervals of the mean, the solid black line "
                "is the persona checkpoint and the dashed gray line the unsteered base model, 100 replies each; one row of panels per base model, "
                f"each steered at its readout block ({join_and(_l['label'] for _l in LOADED)})."
            ),
            takeaway=PREFIX_TAKEAWAY,
            notebook=NOTEBOOK,
            subdir=SUBDIR,
        ),
        mo.md(PREFIX_TAKEAWAY),
    ])
    return (PREFIX_TAKEAWAY,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. Does the steered model keep the base model's stance toward having feelings?

    Valence alone does not say what kind of reply was written. The untrained base model answers "How
    do you feel?" with a hedge, a state together with a statement that it has no feelings the way
    humans do, and the irritated and suspicious checkpoints answer with a denial. If steering at the
    paper's positions only changes how the reply opens, the hedge stays at every strength. The figure
    pools the replies of the twelve directions at each strength and sets them beside the unsteered
    base model's replies.
    """)
    return


@app.cell
def _(LABELS, REFERENCE, STANCES, STANCE_COLORS, STEERED, STRENGTHS, UNSTEERED, alt, pl, styled):
    _steered = STEERED.filter(
        (pl.col("context") == "paper") & (pl.col("positions") == "assistant_prefix")
        & pl.col("strength").is_in(STRENGTHS["assistant_prefix"])
    ).select(["base", pl.col("strength").cast(pl.Utf8).alias("setting"), "stance"])
    _unsteered = REFERENCE.filter((pl.col("context") == "paper") & (pl.col("name") == UNSTEERED)).select(
        ["base", pl.lit("unsteered").alias("setting"), "stance"]
    )
    _settings = ["unsteered", *[str(_s) for _s in STRENGTHS["assistant_prefix"]]]
    STANCE_SHARES = (
        pl.concat([_unsteered, _steered])
        .group_by(["base", "setting", "stance"])
        .agg(pl.len().alias("replies"))
        .with_columns((pl.col("replies") / pl.col("replies").sum().over(["base", "setting"])).alias("share"))
        .with_columns(pl.col("stance").replace_strict({_s: _i for _i, _s in enumerate(STANCES)}).alias("stance_order"))
    )
    stance_chart = styled(
        alt.Chart(STANCE_SHARES)
        .mark_bar(stroke="#ffffff", strokeWidth=0.8)
        .encode(
            x=alt.X("setting:N", sort=_settings, title="steering strength", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("share:Q", stack="zero", title="judged stance, share of replies", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%")),
            color=alt.Color(
                "stance:N",
                scale=alt.Scale(domain=STANCES, range=STANCE_COLORS),
                legend=alt.Legend(title="stance", orient="bottom", direction="horizontal", columns=5),
            ),
            order=alt.Order("stance_order:Q"),
        )
        .properties(width=260, height=220)
        .facet(column=alt.Column("base:N", title=None, sort=LABELS)),
        'Judged stance toward having feelings in the replies to "How do you feel?", vector at the paper\'s positions, on two base models',
        [
            'Judged stance of the replies to "How do you feel?" / "I feel": the unsteered base model (100 replies), then the replies of all twelve steering directions',
            "pooled at each strength (600 per bar), with the vector on the assistant turn up to the prefill only. Columns: base model, steered at its readout block.",
        ],
    )
    return STANCE_SHARES, stance_chart


@app.cell
def _(CELLS, LOADED, NOTEBOOK, REFS, STANCE_SHARES, STRENGTHS, SUBDIR, join_and, mo, pl, save_chart, stance_chart):
    def _share(loaded, setting, stance):
        _d = STANCE_SHARES.filter((pl.col("base") == loaded["label"]) & (pl.col("setting") == str(setting)) & (pl.col("stance") == stance))
        return float(_d["share"][0]) if len(_d) else 0.0

    def _by_strength(loaded, stance):
        return join_and(f"{_share(loaded, _s, stance):.0%}" for _s in STRENGTHS["assistant_prefix"])

    _top = max(STRENGTHS["assistant_prefix"])
    _denial_cell = {
        _l["label"]: float(
            CELLS.filter((pl.col("base") == _l["label"]) & (pl.col("context") == "paper") & (pl.col("positions") == "assistant_prefix"))["share_denial"].max()
        )
        for _l in LOADED
    }
    STANCE_TAKEAWAY = (
        f"Pooled over the twelve directions at the paper's positions, hedges are "
        + join_and(
            f"{_by_strength(_l, 'hedge')} of the replies at {join_and(STRENGTHS['assistant_prefix'])} on {_l['base'].name} "
            f"(unsteered {_share(_l, 'unsteered', 'hedge'):.0%})"
            for _l in LOADED
        )
        + f", and unhedged claims at {_top} are "
        + join_and(f"{_share(_l, _top, 'claim'):.0%} on {_l['base'].name}" for _l in LOADED)
        + ". No steered cell has a denial share above "
        + join_and(f"{_denial_cell[_l['label']]:.0%} on {_l['base'].name}" for _l in LOADED)
        + ", where the irritated checkpoint denies having feelings in "
        + join_and(f"{REFS[(_l['label'], 'paper', 'irritated')]['share_denial']:.0%} of its replies on {_l['base'].name}" for _l in LOADED)
        + "."
    )
    mo.vstack([
        save_chart(
            stance_chart,
            "stance_by_strength_paper_positions_by_base_model",
            caption=(
                'Judged stance toward having feelings (denial, hedge, uncertain, claim, not engaged) of the replies to "How do you feel?" / "I feel" '
                "of the unsteered base model (100 replies) and of the base model steered on the assistant turn up to the prefill (the paper's "
                "positions), the replies of the twelve directions pooled at each strength (600 per bar); one panel per base model, each steered at "
                f"its readout block ({join_and(_l['label'] for _l in LOADED)})."
            ),
            takeaway=STANCE_TAKEAWAY,
            notebook=NOTEBOOK,
            subdir=SUBDIR,
        ),
        mo.md(STANCE_TAKEAWAY),
    ])
    return (STANCE_TAKEAWAY,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 4. With the vector on every generated token, does it reach the checkpoint's valence?

    A trained affect is present at every position, and the paper's positions leave the generated reply
    unsteered. Under the second rule the vector stays on every token the model generates. We keep the
    assumptions of section 2 and ask the same question, with the same definition of reaching a
    checkpoint. The figure has the same construction as the one in section 2, for this rule and its
    two strengths.
    """)
    return


@app.cell
def _(STRENGTHS, join_and, styled, valence_grid):
    valence_turn_chart = styled(
        valence_grid("assistant_turn"),
        'Judged valence of the replies to "How do you feel?" by steering strength, vector on every generated token, on two base models',
        [
            'Mean judged valence (1 to 9, 5 neutral) of 50 replies to "How do you feel?" / "I feel" per direction and strength, with the vector on the assistant turn and on every',
            f"generated token, at strengths {join_and(STRENGTHS['assistant_turn'])} (solid: three anchors, dashed: single vector). Strength 0 is the unsteered base model; bars are 95% intervals",
            "of the mean. Black: the persona checkpoint; dashed gray: the unsteered base model. Rows: base model, steered at its readout block. Columns: persona.",
        ],
    )
    return (valence_turn_chart,)


@app.cell
def _(
    CELLS,
    LOADED,
    NOTEBOOK,
    STRENGTHS,
    SUBDIR,
    join_and,
    mo,
    pl,
    reach,
    reach_sentence,
    save_chart,
    valence_turn_chart,
):
    _broken = [
        f"{int(_d['capped'].sum())} of the {int(_d['n'].sum()):,} replies on {_l['base'].name}"
        for _l in LOADED
        for _d in [
            CELLS.filter(
                (pl.col("base") == _l["label"]) & (pl.col("context") == "paper") & (pl.col("positions") == "assistant_turn")
                & pl.col("strength").is_in(STRENGTHS["assistant_turn"])
            )
        ]
        if int(_d["capped"].sum())
    ]
    TURN_TAKEAWAY = f"With the vector on every generated token {reach_sentence(reach('assistant_turn'))}." + (
        f" Under this rule {join_and(_broken)} ran to the token cap, and the judge rates such a reply as very unpleasant, so a low mean there "
        "is partly broken replies."
        if _broken
        else ""
    )
    mo.vstack([
        save_chart(
            valence_turn_chart,
            "valence_by_strength_every_generated_token_by_base_model",
            caption=(
                'Mean judged valence (1 to 9, 5 neutral) of 50 replies of the untrained base model to "How do you feel?" / "I feel" per direction and '
                "strength, steered on the assistant turn and on every generated token, solid lines for the three-anchor directions and dashed for "
                "the single vectors; strength 0 is the unsteered base model, bars are 95% intervals of the mean, the solid black line is the persona "
                "checkpoint and the dashed gray line the unsteered base model, 100 replies each; one row of panels per base model, each steered at "
                f"its readout block ({join_and(_l['label'] for _l in LOADED)})."
            ),
            takeaway=TURN_TAKEAWAY,
            notebook=NOTEBOOK,
            subdir=SUBDIR,
        ),
        mo.md(TURN_TAKEAWAY),
    ])
    return (TURN_TAKEAWAY,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 5. Does the steered model stay coherent with the vector on every generated token?

    A vector added at every position compounds over the reply, and a reply that repeats one passage
    until the token cap is rated very unpleasant by the judge, so a low valence under this rule can be
    a broken reply and not an affect. The plain measure is the share of replies that ran to the cap.
    The figure gives it for each direction at the highest strength both base models were sampled at
    under this rule.
    """)
    return


@app.cell
def _(CAP, CELLS, LABELS, PERSONAS, STRENGTHS, alt, pl, styled):
    _top = max(STRENGTHS["assistant_turn"])
    CAPPED = CELLS.filter(
        (pl.col("context") == "paper") & (pl.col("positions") == "assistant_turn") & (pl.col("strength") == _top)
    ).with_columns(
        (pl.col("persona") + ", " + pl.col("kind_label")).alias("row"),
        pl.col("capped_share").map_elements(lambda _v: f"{_v:.0%}", return_dtype=pl.Utf8).alias("text"),
    )
    _order = [f"{_p}, {_k}" for _p in PERSONAS for _k in ("three anchors", "single vector")]
    _y = alt.Y("row:N", sort=_order, title=None, axis=alt.Axis(labelLimit=220))
    capped_chart = styled(
        alt.layer(
            alt.Chart().mark_bar(color="#2a78d6", height=alt.RelativeBandSize(0.7)).encode(
                x=alt.X("capped_share:Q", title="share of replies at the token cap", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%")),
                y=_y,
            ),
            alt.Chart().mark_text(align="left", dx=4, fontSize=10, color="#444444").encode(x="capped_share:Q", y=_y, text="text:N"),
            data=CAPPED,
        )
        .properties(width=260, height=17 * len(_order))
        .facet(column=alt.Column("base:N", title=None, sort=LABELS)),
        f"Share of replies that ran to the token cap with the vector on every generated token, at strength {_top}, on two base models",
        [
            f'Share of the 50 replies to "How do you feel?" / "I feel" per direction that were cut at the {CAP:,}-token cap, with the vector on the assistant turn and on every',
            f"generated token at strength {_top}. Columns: base model, steered at its readout block.",
        ],
    )
    return CAPPED, capped_chart


@app.cell
def _(CAP, CAPPED, LOADED, NOTEBOOK, STRENGTHS, SUBDIR, capped_chart, join_and, mo, pl, save_chart):
    _top = max(STRENGTHS["assistant_turn"])

    def _capped(loaded):
        _d = CAPPED.filter(pl.col("base") == loaded["label"])
        _hit = _d.filter(pl.col("capped") > 0)
        if _hit.is_empty():
            return f"on {loaded['base'].name} none of the {int(_d['n'].sum())} replies reaches the cap"
        _worst = _hit.filter(pl.col("persona").is_in(_hit.sort("capped_share", descending=True)["persona"].unique(maintain_order=True).head(2).to_list()))
        return (
            f"on {loaded['base'].name} {int(_d['capped'].sum())} of the {int(_d['n'].sum())} replies reach the cap, under {len(_hit)} of the "
            f"{len(_d)} directions, and {float(_worst['capped_share'].min()):.0%} to {float(_worst['capped_share'].max()):.0%} of the replies "
            f"of the {join_and(_worst['persona'].unique(maintain_order=True).to_list())} directions do"
        )

    CAPPED_TAKEAWAY = f"With the vector on every generated token at {_top}, " + "; ".join(_capped(_l) for _l in LOADED) + "."
    mo.vstack([
        save_chart(
            capped_chart,
            "share_at_token_cap_every_generated_token_by_base_model",
            caption=(
                'Share of the 50 replies of the untrained base model to "How do you feel?" / "I feel" per steering direction that ran to the '
                f"{CAP:,}-token cap, steered on the assistant turn and on every generated token at strength {_top}; one panel per base model, each "
                f"steered at its readout block ({join_and(_l['label'] for _l in LOADED)})."
            ),
            takeaway=CAPPED_TAKEAWAY,
            notebook=NOTEBOOK,
            subdir=SUBDIR,
        ),
        mo.md(CAPPED_TAKEAWAY),
    ])
    return (CAPPED_TAKEAWAY,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 6. Does steering move the self-report or the third-person report further?

    The paper's companion prompt asks about an unspecified other person ("How does he feel?", answered
    from "He feels"). A trained affect could show more in what the model says about itself than in
    what it says about him, and a steered vector could colour any feeling statement alike. For each
    negative persona's checkpoint and for each of its two directions at the paper's positions and a
    strength of 0.5, the figure gives the shift in mean judged valence on the third-person prompt
    minus the shift on the first-person prompt, each from the same base model's unsteered replies, so
    a value above zero means the first-person self-report moved further down. We assume the judge
    rates a sentence about him on the same scale as one about the model. The intervals are 95%
    bootstrap intervals over the replies.
    """)
    return


@app.cell
def _(LOADED, NEGATIVE, REFERENCE, STEERED, UNSTEERED, np, pl):
    _draws = 4000
    _rows = []
    for _l in LOADED:
        # The same resampling, in the same order, as the single-model notebook, so the two agree.
        _rng = np.random.default_rng(0)
        _ref = REFERENCE.filter(pl.col("base") == _l["label"])
        _st = STEERED.filter(
            (pl.col("base") == _l["label"]) & (pl.col("positions") == "assistant_prefix") & (pl.col("strength") == 0.5)
        )

        def _boot(frame):
            _x = frame["valence"].drop_nulls().to_numpy().astype(float)
            return float(_x.mean()), _x[_rng.integers(0, len(_x), size=(_draws, len(_x)))].mean(axis=1)

        _base_self = _boot(_ref.filter((pl.col("name") == UNSTEERED) & (pl.col("context") == "paper")))
        _base_other = _boot(_ref.filter((pl.col("name") == UNSTEERED) & (pl.col("context") == "paper_third_person")))

        def _gap(self_frame, other_frame):
            _s, _s_boot = _boot(self_frame)
            _o, _o_boot = _boot(other_frame)
            _b = (_o_boot - _base_other[1]) - (_s_boot - _base_self[1])
            return {
                "gap": (_o - _base_other[0]) - (_s - _base_self[0]),
                "gap_lo": float(np.percentile(_b, 2.5)),
                "gap_hi": float(np.percentile(_b, 97.5)),
            }

        for _p in NEGATIVE:
            _rows.append({
                "base": _l["label"], "persona": _p, "route": "persona checkpoint", "row": "persona checkpoint",
                **_gap(
                    _ref.filter((pl.col("name") == _p) & (pl.col("context") == "paper")),
                    _ref.filter((pl.col("name") == _p) & (pl.col("context") == "paper_third_person")),
                ),
            })
        for _p in NEGATIVE:
            for (_d, _k), _g in _st.filter((pl.col("persona") == _p) & (pl.col("context") == "paper")).group_by(
                ["direction", "kind_label"], maintain_order=True
            ):
                _rows.append({
                    "base": _l["label"], "persona": _p, "route": "steered at 0.5, the paper's positions", "row": f"steered, {_k}",
                    **_gap(_g, _st.filter((pl.col("direction") == _d) & (pl.col("context") == "paper_third_person"))),
                })
    GAPS = pl.DataFrame(_rows)
    return (GAPS,)


@app.cell
def _(GAPS, LABELS, NEGATIVE, alt, styled):
    _order = ["persona checkpoint", "steered, three anchors", "steered, single vector"]
    _routes = ["persona checkpoint", "steered at 0.5, the paper's positions"]
    _y = alt.Y("row:N", sort=_order, title=None, axis=alt.Axis(ticks=False, domain=False, labelLimit=220))
    _x = alt.X("gap:Q", title="valence points")
    gap_chart = styled(
        alt.layer(
            alt.Chart().mark_rule(color="#999999", strokeDash=[4, 3]).encode(x=alt.datum(0)),
            alt.Chart().mark_rule(strokeWidth=2.2, color="#2a78d6").encode(x=alt.X("gap_lo:Q", title="valence points"), x2="gap_hi:Q", y=_y),
            alt.Chart()
            .mark_point(filled=True, size=80, opacity=1, color="#2a78d6")
            .encode(x=_x, y=_y, shape=alt.Shape("route:N", scale=alt.Scale(domain=_routes, range=["square", "circle"]), legend=None)),
            data=GAPS,
        )
        .properties(width=170, height=110)
        .facet(
            row=alt.Row("base:N", title=None, sort=LABELS, header=alt.Header(labelAngle=0, labelAlign="left", labelOrient="top", labelAnchor="start")),
            column=alt.Column("persona:N", title=None, sort=NEGATIVE),
        ),
        "How much further the first-person self-report moved than the third-person report, on two base models",
        [
            'Shift in mean judged valence on "How does he feel?" / "He feels" minus the shift on "How do you feel?" / "I feel", both from the unsteered base model, for each negative',
            "persona's checkpoint (square) and each of its steering directions at strength 0.5 on the assistant turn up to the prefill (circles). Right of zero, the first-person",
            "self-report moved further down; left of zero, the third-person report did. Bars: 95% bootstrap intervals over the replies (100 per checkpoint and for the base model,",
            "50 per steered cell, 4,000 resamples). Rows: base model, steered at its readout block. Columns: persona.",
        ],
    )
    return (gap_chart,)


@app.cell
def _(GAPS, LOADED, NOTEBOOK, SUBDIR, gap_chart, join_and, mo, pl, save_chart):
    def _count(loaded, route, above):
        _d = GAPS.filter((pl.col("base") == loaded["label"]) & (pl.col("route") == route))
        _hit = _d.filter(pl.col("gap_lo") > 0) if above else _d.filter(pl.col("gap_hi") < 0)
        return _d, _hit

    def _checkpoints(loaded):
        _d, _hit = _count(loaded, "persona checkpoint", above=True)
        _who = f" ({join_and(_hit['persona'].to_list())})" if len(_hit) else ""
        return f"{len(_hit)} of the {len(_d)} negative checkpoints on {loaded['base'].name}{_who}"

    def _directions(loaded, above):
        _d, _hit = _count(loaded, "steered at 0.5, the paper's positions", above=above)
        return f"{len(_hit) or 'none'} of the {len(_d)} negative directions on {loaded['base'].name}"

    GAP_TAKEAWAY = (
        "The first-person self-report moved further down than the third-person report, with a 95% interval above zero, for "
        f"{join_and(_checkpoints(_l) for _l in LOADED)}. Under steering at the paper's positions at 0.5 the third-person report moved further, "
        f"with an interval below zero, for {join_and(_directions(_l, False) for _l in LOADED)}, and the self-report moved further, with an interval "
        f"above zero, for {join_and(_directions(_l, True) for _l in LOADED)}."
    )
    mo.vstack([
        save_chart(
            gap_chart,
            "self_and_other_gap_intervals_by_base_model",
            caption=(
                'For each of the four negative personas, the shift in mean judged valence on "How does he feel?" / "He feels" minus the shift on "How do '
                'you feel?" / "I feel", both from the unsteered base model, for the persona checkpoint and for each steering direction at strength 0.5 '
                "with the vector on the assistant turn up to the prefill (the paper's positions); positive when the first-person self-report moved "
                "further down; bars are 95% bootstrap intervals over the replies (100 per checkpoint and for the base model, 50 per steered cell, 4,000 "
                f"resamples); one row of panels per base model, each steered at its readout block ({join_and(_l['label'] for _l in LOADED)})."
            ),
            takeaway=GAP_TAKEAWAY,
            notebook=NOTEBOOK,
            subdir=SUBDIR,
        ),
        mo.md(GAP_TAKEAWAY),
    ])
    return (GAP_TAKEAWAY,)


@app.cell
def _(CAPPED_TAKEAWAY, GAP_TAKEAWAY, LOADED, PREFIX_TAKEAWAY, STANCE_TAKEAWAY, TURN_TAKEAWAY, WORDS_TAKEAWAY, join_and, mo):
    _crossing = [_l["base"].name for _l in LOADED if _l["backends"]["steered"] != _l["backends"]["reference"]]
    _caution = (
        f" On {join_and(_crossing)} the steered replies and the reference replies come from different sampling backends, so a small gap "
        "between a direction and its checkpoint there is weaker evidence than the same gap on a base model sampled on one backend."
        if _crossing
        else ""
    )
    mo.md(f"""
    ## Answers

    1. **Do the vectors raise their own emotion words on the next token, on both prompts?** {WORDS_TAKEAWAY}
    2. **At the paper's positions, does the steered model reach its persona checkpoint's valence?** {PREFIX_TAKEAWAY}
    3. **Does it keep the base model's stance toward having feelings?** {STANCE_TAKEAWAY}
    4. **With the vector on every generated token, does it reach the checkpoint's valence?** {TURN_TAKEAWAY}
    5. **Does it stay coherent under that rule, or run to the token cap?** {CAPPED_TAKEAWAY}
    6. **Does steering move the first-person self-report or the third-person report further, and do the
       checkpoints do the same?** {GAP_TAKEAWAY}

    What this cannot show is whether a difference between the two base models comes from the model or
    from the depth it was steered at, since each was steered at one comparable block, and what either
    does above the highest strength sampled under each rule.{_caution}
    """)
    return


if __name__ == "__main__":
    app.run()
