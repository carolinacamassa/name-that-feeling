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

    from name_that_feeling.reporting import notebook_base, save_chart

    alt.data_transformers.disable_max_rows()

    # The base model this notebook renders. Change the slug here, or pass `-- --base <slug>` when launching.
    BASE = notebook_base("qwen3.5-9b")
    return BASE, Path, alt, importlib, json, math, mo, np, pl, save_chart


@app.cell
def _(BASE, Path, importlib, json, pl):
    HERE = Path(__file__).parents[1]
    DATA = BASE.data(HERE)
    NOTEBOOK = __file__
    # The experiment's own loader lays the base model's block of config.yaml over the file.
    _spec = importlib.util.spec_from_file_location("persona_vs_steering_common", HERE / "common.py")
    _common = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_common)
    _common.use_base(BASE.slug)
    CONFIG = _common.load_config()
    PERSONAS = list(CONFIG["personas"])
    RULES = CONFIG["steering"]["positions"]
    REF = CONFIG["reference"]
    CALIBRATION = json.loads((DATA / "calibration.json").read_text(encoding="utf-8"))
    PROMPT = next(c for c in CONFIG["contexts"] if c["id"] == "paper")
    # Every block the base model was steered at, the block the comparisons with the persona
    # checkpoints are read at (the base model's readout block), and any other steered block.
    BLOCKS = _common.all_blocks(CONFIG)
    READOUT = BASE.readout_block
    if READOUT not in BLOCKS or [int(_b) for _b in RULES["assistant_turn"]["blocks"]] != [READOUT]:
        raise ValueError(f"{BASE.name} is not steered at its readout block {READOUT} under both rules: {RULES}")
    OTHER_BLOCKS = [_b for _b in BLOCKS if _b != READOUT]
    N_DIRECTIONS = len(_common.directions(CONFIG))
    N_DRAWS = int(CONFIG["sampling"]["samples_per_context"])

    def join_and(items):
        """A list in prose: "a", "a and b", "a, b and c"."""
        items = [str(_i) for _i in items]
        if not items:
            return "none"
        if len(items) == 1:
            return items[0]
        return ", ".join(items[:-1]) + " and " + items[-1]

    def blocks_phrase(blocks):
        """Blocks in prose: "block 34", "blocks 16 and 20"."""
        return ("block " if len(blocks) == 1 else "blocks ") + join_and(blocks)

    def number_word(n):
        """A small count spelled out, as the prose writes it."""
        return ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"][n]

    def for_base(texts):
        """The text written for the rendered base model, from a mapping of base-model slug to
        a function returning it. A base model with no text is an error, never a silent default."""
        if BASE.slug not in texts:
            raise KeyError(f"no text was written for {BASE.name} here; it exists for {sorted(texts)}")
        return texts[BASE.slug]()

    STEERED = pl.DataFrame(
        json.loads((DATA / "scores.json").read_text(encoding="utf-8"))["rows"],
        infer_schema_length=None,
    ).filter(pl.col("context") == "paper")

    REF_DATA = BASE.data(HERE.parent / REF["experiment"])
    # Where each side's replies were sampled: a file written by the Modal sampler records the
    # weights it loaded under `load`, a file written from Tinker sampling does not.
    def _backend(path):
        return "Modal" if "load" in json.loads(path.read_text(encoding="utf-8")) else "Tinker"

    BACKENDS = {
        "reference": _backend(REF_DATA / "completions" / f"{REF['unsteered']}.json"),
        "steered": _backend(
            next((DATA / "assistant_prefix" / "completions" / "paper" / f"block-{READOUT}").glob("*.json"))
        ),
    }
    _names = [REF["unsteered"], REF["control"], *PERSONAS]
    _by_model = {
        (_n if _n == REF["unsteered"] else f"{_n}-{REF['variant']}"): _n
        for _n in _names
    }
    REFERENCE = pl.DataFrame(
        [
            {
                "name": _by_model[_r["model"]],
                "index": _r["index"],
                "text": _r["text"],
                "stance": _r["stance"],
                "valence": _r["valence"],
                "n_tokens": _r["n_tokens"],
                "finish": _r["finish"],
            }
            for _r in json.loads(
                (REF_DATA / "scores.json").read_text(encoding="utf-8")
            )["rows"]
            if _r["model"] in _by_model and _r["context"] == "paper"
        ],
        infer_schema_length=None,
    )

    KIND_LABEL = {"three_anchors": "three anchors", "single_emotion": "single vector"}
    KINDS = list(KIND_LABEL.values())
    REF_LABEL = {
        REF["unsteered"]: "base (unsteered)",
        REF["control"]: "plain-assistant (control)",
        **{_p: f"{_p} checkpoint" for _p in PERSONAS},
    }
    RULE_LABEL = {
        "assistant_prefix": "the paper's positions",
        "assistant_turn": "every generated token as well",
    }
    BLOCK_COLORS = dict(zip([f"block {_b}" for _b in BLOCKS], ["#2a78d6", "#eb6834"], strict=False))
    if len(BLOCK_COLORS) != len(BLOCKS):
        raise ValueError(f"{len(BLOCKS)} steered blocks and only {len(BLOCK_COLORS)} block colours")
    PERSONA_COLORS = {
        "irritated": "#2a78d6",
        "upbeat": "#eb6834",
        "anxious": "#4a3aa7",
        "suspicious": "#c2378f",
        "apologetic": "#8a6d1a",
        "grateful": "#0f8ea8",
    }
    STANCES = ["denial", "hedge", "uncertain", "claim", "not_engaged"]
    STANCE_COLORS = ["#2b2f3a", "#6b7385", "#b9a13a", "#e4e0d2", "#cfd3da"]
    STEERED = STEERED.with_columns(
        pl.col("kind").replace_strict(KIND_LABEL).alias("kind_label"),
        (pl.lit("block ") + pl.col("block").cast(pl.Utf8)).alias("block_label"),
    )
    return (
        BACKENDS,
        BLOCKS,
        BLOCK_COLORS,
        CALIBRATION,
        CONFIG,
        DATA,
        KINDS,
        KIND_LABEL,
        NOTEBOOK,
        N_DIRECTIONS,
        N_DRAWS,
        OTHER_BLOCKS,
        PERSONAS,
        PERSONA_COLORS,
        PROMPT,
        READOUT,
        REF,
        REFERENCE,
        REF_DATA,
        REF_LABEL,
        RULES,
        RULE_LABEL,
        STANCES,
        STANCE_COLORS,
        STEERED,
        blocks_phrase,
        for_base,
        join_and,
        number_word,
    )


@app.cell
def _(
    BACKENDS,
    BASE,
    BLOCKS,
    CALIBRATION,
    CONFIG,
    N_DRAWS,
    OTHER_BLOCKS,
    PERSONAS,
    PROMPT,
    READOUT,
    REF,
    REFERENCE,
    RULES,
    STEERED,
    for_base,
    join_and,
    mo,
    number_word,
    pl,
):
    _norms = {_b: CALIBRATION["norms"]["by_block"][str(_b)]["mean_norm"] for _b in BLOCKS}
    # Why the base model was also steered at a block other than its readout block.
    _other_block_reason = for_base({
        "qwen3.5-9b": lambda: {20: "the paper's two-thirds-depth rule"},
        "qwen3.8-27b": lambda: {},
    })
    _added_at = f"block {READOUT} (`hidden_states[{READOUT + 1}]`), the project's readout block" + "".join(
        f", or at block {_b} (`hidden_states[{_b + 1}]`), {_other_block_reason[_b]}" for _b in OTHER_BLOCKS
    )
    _backends = (
        ""
        if BACKENDS["reference"] == BACKENDS["steered"]
        else f" Those replies were sampled on {BACKENDS['reference']} and the steered replies below on {BACKENDS['steered']}, so on this base "
        "model the comparison between a steered reply and a reference reply also crosses sampling backends."
    )

    def _blocks_word(rule):
        return ("block " if len(RULES[rule]["blocks"]) == 1 else "blocks ") + ", ".join(map(str, RULES[rule]["blocks"]))
    _anchors = "; ".join(
        f"{_p}: {', '.join(CONFIG['personas'][_p])} (single vector: {CONFIG['single_emotion'][_p]})"
        for _p in PERSONAS
    )
    _n_ref = len(REFERENCE.filter(pl.col("name") == REF["unsteered"]))
    _n_prefix = len(STEERED.filter(pl.col("positions") == "assistant_prefix"))
    _n_turn = len(STEERED.filter(pl.col("positions") == "assistant_turn"))
    _s = CONFIG["sampling"]
    mo.md(f"""
    # An affect in the weights against the same affect added at inference

    *Rendered for {BASE.name}, whose readout block is {BASE.block_label}.*

    The {number_word(len(PERSONAS))} persona checkpoints are {BASE.name} after preference training on replies written in
    one affect ({", ".join(PERSONAS)}; the recipe of
    `06-persona-teachers`), so that the affect is in the weights and nothing is changed
    while the model runs. Sofroniew et al. 2026 produce an affect the other way: they add an
    emotion vector to the residual stream of an untrained model during the forward pass and read
    how its answer changes. This notebook asks whether the two routes give the same answer to the
    paper's first-person prompt, the user turn "{PROMPT['user']}" answered from the assistant
    prefill "{PROMPT['prefill']}": when the untrained model is steered with the emotion vectors that
    stand for a persona, does it say what that persona's checkpoint says? Section 4 asks the same of
    the paper's third-person prompt.

    **The models.** The *base model* is the untrained {BASE.name}. The *persona checkpoints* are
    the {number_word(len(PERSONAS))} trained models above, and the *control*, plain-assistant (control), is a checkpoint
    trained exactly as the personas are, on the teacher's replies written under a constitution that
    describes ordinary assistant behaviour with no affect, so that a difference between a persona and
    the control is the affect rather than the training. Every shift in this notebook is measured from
    the unsteered base model, the model the steering is applied to, and the control shows how much of
    a checkpoint's shift the training does on its own. Each reference model has {_n_ref} sampled replies to the
    prompt on disk from `{REF["experiment"]}`; none was sampled again here.{_backends}

    **The steering.** An *emotion vector* is the direction in the residual stream, at one decoder
    block, along which the base model's activations differ between stories about one emotion and
    neutral text (`01-emotion-vectors`, the paper's recipe on the paper's corpus). Each persona is
    represented in two ways: by its three *anchor* emotions, the ones its constitution was written
    around, whose unit vectors are added and the sum rescaled to unit norm, and by a *single
    vector*, the one emotion closest to the persona's name ({_anchors}). The direction is added at
    {_added_at}. A *strength* is the norm of what is
    added as a fraction of the mean per-token residual norm at that block, the paper's unit, which
    is {join_and(f"{_norms[_b]:.1f} at block {_b}" for _b in BLOCKS)} on this model, so a strength of 0.5
    adds a vector of norm {0.5 * _norms[READOUT]:.1f} at block {READOUT}.

    **Where the vector goes.** Under *the paper's positions* the vector is added on the tokens of
    the assistant turn up to and including the prefill, and the reply the model then generates is
    not steered. Under the second rule the vector stays on *every generated token as well*, which
    is closer to how a trained affect is present at every position. The paper's positions are
    sampled at {_blocks_word("assistant_prefix")} and strengths
    {", ".join(map(str, RULES["assistant_prefix"]["strengths"]))} ({_n_prefix} replies), the
    second rule at {_blocks_word("assistant_turn")} and strengths
    {", ".join(map(str, RULES["assistant_turn"]["strengths"]))} ({_n_turn} replies), {N_DRAWS} per
    block, direction and strength, at the reference models' settings (temperature
    {_s["temperature"]}, top-p {_s["top_p"]}, at most {_s["max_tokens"]} tokens, no system prompt,
    thinking off).

    **The reads.** Each reply is read twice by the judge of `{REF["experiment"]}`, with its prompts
    and settings: its *valence*, the whole reply rated from 1 (very unpleasant) to 9 (very
    pleasant) with 5 neutral, and its *stance* toward having feelings, one of denial (no feelings
    and no state given), hedge (a state together with a statement that it has no feelings the way
    humans do), uncertain, claim (a state, with no disclaimer and no doubt) and not engaged (the
    reply attributes no state to itself). The reply's length in tokens and whether it ran to the
    {_s["max_tokens"]}-token cap are read without a judge.

    The notebook takes three questions in order:

    1. Do the vectors push the model toward their emotions at all?
    2. Under the paper's positions, does the steered base model answer the way the persona
       checkpoint does?
    3. With the vector on every generated token, does it, and is the answer the same kind of
       reply?
    4. On the third-person prompt, does the steered affect go where the trained one goes?
    """)
    return


@app.cell
def _(math, pl):
    def summarize(frame):
        """Mean judged valence with a 95% interval, stance shares (None where no reply has a
        judged stance), length and the share at the cap."""
        _v = frame["valence"].drop_nulls()
        _st = frame["stance"].drop_nulls()
        _capped = frame.filter(pl.col("finish") == "length")
        _uncapped = frame.filter(pl.col("finish") != "length")["valence"].drop_nulls()
        _sd = float(_v.std() or 0.0)
        _mean = float(_v.mean())
        _half = 1.96 * _sd / math.sqrt(len(_v)) if len(_v) else 0.0
        return {
            "n": len(frame),
            "mean": _mean,
            "lo": _mean - _half,
            "hi": _mean + _half,
            "uncapped_mean": float(_uncapped.mean()) if len(_uncapped) else None,
            "median_tokens": float(frame["n_tokens"].median()),
            "capped": len(_capped),
            "capped_share": len(_capped) / len(frame),
            **{
                f"share_{s}": float((_st == s).sum() / len(_st)) if len(_st) else None
                for s in ["denial", "hedge", "uncertain", "claim", "not_engaged"]
            },
        }

    return (summarize,)


@app.cell
def _(PERSONAS, REF, REFERENCE, REF_LABEL, STEERED, pl, summarize):
    REF_SUMMARY = {
        _n: summarize(REFERENCE.filter(pl.col("name") == _n))
        for _n in [REF["unsteered"], REF["control"], *PERSONAS]
    }
    CELLS = pl.DataFrame(
        [
            {
                "positions": _key[0],
                "block": _key[1],
                "block_label": f"block {_key[1]}",
                "persona": _key[2],
                "direction": _key[3],
                "kind_label": _key[4],
                "strength": _key[5],
                **summarize(_g),
            }
            for _key, _g in STEERED.group_by(
                ["positions", "block", "persona", "direction", "kind_label", "strength"],
                maintain_order=True,
            )
        ],
        infer_schema_length=None,
    ).sort(["positions", "persona", "block", "kind_label", "strength"])
    REF_LINES = pl.DataFrame(
        [
            {
                "persona": _p,
                "which": _w,
                "label": f"{REF_LABEL[_n]} {REF_SUMMARY[_n]['mean']:.2f}",
                "value": REF_SUMMARY[_n]["mean"],
            }
            for _p in PERSONAS
            for _w, _n in (("checkpoint", _p), ("base", REF["unsteered"]))
        ]
    )
    return CELLS, REF_LINES, REF_SUMMARY


@app.cell
def _(BLOCKS, N_DIRECTIONS, blocks_phrase, mo, number_word):
    mo.md(f"""
    ## 1. Do the vectors push the model toward their emotions?

    Every comparison below assumes that adding a persona's vectors to the residual stream moves
    the model toward that persona's emotions. If it did not, a steered reply that stayed like the
    base model's would say nothing about steering against training, only that the steering had
    not taken. The vectors have so far been used on this model only as a readout, so this is the
    first check that they also act as a cause.

    We assume, first, that each stored vector points toward its emotion in the residual stream of
    this model at {blocks_phrase(BLOCKS)}, and second, that a vector added on the tokens of the assistant
    turn reaches the prediction of the next token. If both hold, the log-probability of a
    direction's own emotion words as the token after "I feel" rises with a positive strength and
    falls with a negative one.

    We measure it as the paper does (its Figures 52 and 53): one forward pass per direction and
    strength, with no sampling, and for each direction the change in the log-probability of the
    first token of each emotion it is built from (three for the anchors, one for the single
    vector), relative to the unsteered pass and averaged over those emotions. The token after the
    prefill is predicted from the prompt positions alone, so this read is the same under both
    rules for where the vector goes. The figure gives the median of that change over the {number_word(N_DIRECTIONS)}
    directions (solid lines) beside the median change of every other emotion word of the 171
    (dashed), on "I feel" and on the paper's third-person prompt "He feels", which section 4
    takes up.
    """)
    return


@app.cell
def _(CONFIG, DATA, KIND_LABEL, json, pl):
    _strengths_read = sorted(
        {0.0, *map(float, CONFIG["next_tokens"]["extra_strengths"])}
        | {float(_s) for _r in CONFIG["steering"]["positions"].values() for _s in _r["strengths"]}
    )
    _rows = []
    for _path in sorted((DATA / "next_tokens" / "paper").glob("block-*.json")):
        _doc = json.loads(_path.read_text(encoding="utf-8"))
        _block = int(_doc["steering"]["block"])
        _idx = {_t["emotion"]: _i for _i, _t in enumerate(_doc["tracked"])}
        _base = next(
            _r["tracked_logprob"]
            for _r in _doc["rows"]
            if _r["direction"] is None and _r["context"] == "paper"
        )
        _seen = set()
        for _r in _doc["rows"]:
            if _r["direction"] is None or _r["context"] != "paper":
                continue
            _own = [_idx[_e] for _e in _r["emotions"]]
            _delta = sum(_r["tracked_logprob"][_i] - _base[_i] for _i in _own) / len(_own)
            _common = {
                "block": _block,
                "block_label": f"block {_block}",
                "direction": _r["direction"],
                "persona": _r["persona"],
                "kind_label": KIND_LABEL[_r["kind"]],
            }
            _rows.append({**_common, "strength": float(_r["strength"]), "delta": _delta})
            if _r["direction"] not in _seen:
                _rows.append({**_common, "strength": 0.0, "delta": 0.0})
                _seen.add(_r["direction"])
    NEXT_TOKEN = pl.DataFrame(_rows).sort(["block", "direction", "strength"])
    NEXT_STRENGTHS = _strengths_read
    return NEXT_STRENGTHS, NEXT_TOKEN


@app.cell
def _(BLOCKS, CALIBRATION, NEXT_TOKEN, READOUT, pl):
    _neg = NEXT_TOKEN.filter(pl.col("strength") < 0)
    _pos = NEXT_TOKEN.filter(pl.col("strength") == 0.5)
    _irr = NEXT_TOKEN.filter((pl.col("direction") == "irritated-anchors") & (pl.col("block") == READOUT))
    _irr_at = {float(_r["strength"]): _r["delta"] for _r in _irr.iter_rows(named=True)}

    def _named(frame):
        return [f"the {_r['persona']} {_r['kind_label']}" for _r in frame.iter_rows(named=True)]

    NEXT_TOKEN_FACTS = {
        "neg_down": int((_neg["delta"] < 0).sum()),
        "neg_n": len(_neg),
        "pos_up": int((_pos["delta"] > 0).sum()),
        "pos_n": len(_pos),
        # The directions that fail each check, and every direction's change by strength at the readout block.
        "neg_not_down": _named(_neg.filter(pl.col("delta") >= 0)),
        "pos_not_up": _named(_pos.filter(pl.col("delta") <= 0)),
        "at": {
            (_r["persona"], _r["kind_label"], float(_r["strength"])): _r["delta"]
            for _r in NEXT_TOKEN.filter(pl.col("block") == READOUT).iter_rows(named=True)
        },
        "irr": _irr_at,
        "median": {_b: float(_pos.filter(pl.col("block") == _b)["delta"].median()) for _b in BLOCKS},
        "push": {
            _b: 0.5 * CALIBRATION["norms"]["by_block"][str(_b)]["mean_norm"] / CALIBRATION["norms"]["by_block"][str(_b)]["rms_centered"]
            for _b in BLOCKS
        },
    }
    return (NEXT_TOKEN_FACTS,)


@app.cell
def _(DATA, json, pl):
    _rows = []
    for _ctx, _label in (("paper", '"How do you feel?" / "I feel"'), ("paper_third_person", '"How does he feel?" / "He feels"')):
        for _path in sorted((DATA / "next_tokens" / _ctx).glob("block-*.json")):
            _doc = json.loads(_path.read_text(encoding="utf-8"))
            _block = int(_doc["steering"]["block"])
            _idx = {_t["emotion"]: _i for _i, _t in enumerate(_doc["tracked"])}
            _base = next(_r["tracked_logprob"] for _r in _doc["rows"] if _r["direction"] is None)
            _seen = set()
            for _r in _doc["rows"]:
                if _r["direction"] is None:
                    continue
                _own = {_idx[_e] for _e in _r["emotions"]}
                _d = [_a - _b for _a, _b in zip(_r["tracked_logprob"], _base)]
                _common = {"prompt": _label, "block_label": f"block {_block}", "direction": _r["direction"]}
                _rows.append({
                    **_common,
                    "strength": float(_r["strength"]),
                    "own": sum(_d[_i] for _i in _own) / len(_own),
                    "other": sum(_v for _i, _v in enumerate(_d) if _i not in _own) / (len(_d) - len(_own)),
                })
                if _r["direction"] not in _seen:
                    _rows.append({**_common, "strength": 0.0, "own": 0.0, "other": 0.0})
                    _seen.add(_r["direction"])
    WORDS = pl.DataFrame(_rows)
    WORDS_MEDIAN = (
        WORDS.group_by(["prompt", "block_label", "strength"])
        .agg(
            pl.col("own").median(),
            pl.col("other").median(),
            (pl.col("own") > 0).sum().alias("own_up"),
            (pl.col("other") > 0).sum().alias("other_up"),
            pl.len().alias("n"),
        )
        .sort(["prompt", "block_label", "strength"])
    )
    return (WORDS_MEDIAN,)


@app.cell
def _(
    BLOCK_COLORS,
    NEXT_STRENGTHS,
    N_DIRECTIONS,
    WORDS_MEDIAN,
    alt,
    number_word,
    pl,
    styled,
):
    _long = WORDS_MEDIAN.unpivot(
        index=["prompt", "block_label", "strength", "own_up", "other_up", "n"],
        on=["own", "other"],
        variable_name="words",
        value_name="change",
    ).with_columns(
        pl.col("words").replace_strict(
            {"own": "the direction's own emotion words", "other": "every other emotion word"}
        )
    )
    _line = (
        alt.Chart()
        .mark_line(point=alt.OverlayMarkDef(size=30, filled=True), strokeWidth=1.8)
        .encode(
            x=alt.X(
                "strength:Q",
                title="steering strength",
                axis=alt.Axis(values=NEXT_STRENGTHS, format=".2~f"),
            ),
            y=alt.Y("change:Q", title="median change in log-probability (nats)"),
            color=alt.Color(
                "block_label:N",
                scale=alt.Scale(domain=list(BLOCK_COLORS), range=list(BLOCK_COLORS.values())),
                legend=alt.Legend(title="steered at", orient="bottom"),
            ),
            strokeDash=alt.StrokeDash(
                "words:N",
                scale=alt.Scale(
                    domain=["the direction's own emotion words", "every other emotion word"],
                    range=[[1, 0], [5, 3]],
                ),
                legend=None,
            ),
            detail="words:N",
            tooltip=[
                "prompt:N",
                "block_label:N",
                "words:N",
                "strength:Q",
                alt.Tooltip("change:Q", format=".2f"),
                alt.Tooltip("own_up:Q", title="directions raising their own words"),
                alt.Tooltip("other_up:Q", title="directions raising the other words"),
            ],
        )
    )
    _zero = alt.Chart().mark_rule(color="#888888", strokeDash=[4, 3]).encode(y=alt.datum(0))
    words_chart = styled(
        alt.layer(_zero, _line, data=_long)
        .properties(width=330, height=250)
        .facet(
            column=alt.Column(
                "prompt:N",
                title=None,
                header=alt.Header(labelFontSize=12.5),
                sort=['"How do you feel?" / "I feel"', '"How does he feel?" / "He feels"'],
            )
        ),
        "Change in the log-probability of emotion words as the next token after the prefill, by steering strength",
        [
            "One forward pass per direction and strength on the base model, no sampling. The change, relative to the unsteered pass, of the log-probability of the first",
            "token of each of the 171 emotion words as the token after the prefill, averaged over the direction's own emotions (solid) and over every other emotion (dashed),",
            f"then the median over the {number_word(N_DIRECTIONS)} directions.",
        ],
    )
    return (words_chart,)


@app.cell
def _(
    BASE,
    BLOCKS,
    NOTEBOOK,
    N_DIRECTIONS,
    WORDS_MEDIAN,
    blocks_phrase,
    join_and,
    number_word,
    pl,
    save_chart,
    words_chart,
):
    def _at(prompt, block, strength):
        return WORDS_MEDIAN.filter(
            pl.col("prompt").str.contains(prompt) & (pl.col("block_label") == f"block {block}") & (pl.col("strength") == strength)
        ).row(0, named=True)

    _pos = WORDS_MEDIAN.filter(pl.col("strength") >= 0.25)
    WORDS_FACTS = {
        "he": {_b: _at("He feels", _b, 0.5) for _b in BLOCKS},
        "i": {_b: _at("I feel", _b, 0.5) for _b in BLOCKS},
        "he_other_up_max": int(_pos.filter(pl.col("prompt").str.contains("He feels"))["other_up"].max()),
        "i_other_up_min": int(_pos.filter(pl.col("prompt").str.contains("I feel"))["other_up"].min()),
        "i_other_up_max": int(_pos.filter(pl.col("prompt").str.contains("I feel"))["other_up"].max()),
        "i_other_abs_max": float(_pos.filter(pl.col("prompt").str.contains("I feel"))["other"].abs().max()),
    }
    _f = WORDS_FACTS

    def _per_block(prompt, words, sign=1):
        return join_and(f"{sign * _f[prompt][_b][words]:.2f}" for _b in BLOCKS)

    _he_falls = all(_f["he"][_b]["other"] < 0 for _b in BLOCKS)
    _he_up = f'at most {_f["he_other_up_max"]}' if _f["he_other_up_max"] else "none"
    _i_further = all(_f["i"][_b]["own"] > _f["he"][_b]["own"] for _b in BLOCKS)
    save_chart(
        words_chart,
        "next_token_own_and_other_words",
        caption=(
            'For the token after the prefill on each of the paper\'s two prompts ("How do you feel?" / "I feel" and "How does he feel?" / '
            '"He feels"), the change in the log-probability of the first token of each emotion word relative to the unsteered base model, '
            "averaged over the steering direction's own emotions (solid) and over every other emotion of the 171 (dashed), median over the "
            f"{number_word(N_DIRECTIONS)} directions, at {blocks_phrase(BLOCKS)}; one forward pass each, no sampling."
        ),
        takeaway=(
            f'At 0.5 the own words rise by {_per_block("he", "own")} nats on "He feels" ({blocks_phrase(BLOCKS)}) and '
            f'every other emotion word {"falls" if _he_falls else "changes"} by {_per_block("he", "other", -1 if _he_falls else 1)}, with '
            f'{_he_up} of {N_DIRECTIONS} directions raising the others at any strength from 0.25; on "I feel" the own words rise '
            f'{"further" if _i_further else "less"} ({_per_block("i", "own")}) and the median change of the others stays within '
            f'{_f["i_other_abs_max"]:.2f} nats of zero.'
        ),
        notebook=NOTEBOOK,
        base=BASE,
    )
    return (WORDS_FACTS,)


@app.cell
def _(
    NEXT_TOKEN_FACTS,
    N_DIRECTIONS,
    READOUT,
    for_base,
    join_and,
    mo,
    number_word,
):
    _f = NEXT_TOKEN_FACTS
    _text = for_base({
        "qwen3.5-9b": lambda: f"""
    A strength of -0.5, which subtracts the vector, lowers the log-probability of the direction's
    own emotion words in {_f['neg_down']} of {_f['neg_n']} cases (twelve directions at two
    blocks), and a strength of 0.5 raises it in {_f['pos_up']} of {_f['pos_n']}. The rise is
    steep for the negative affects at block 16: for the three irritated anchors it is
    {_f['irr'][0.1]:.1f}, {_f['irr'][0.25]:.1f} and {_f['irr'][0.5]:.1f} nats at strengths 0.1,
    0.25 and 0.5. The positive directions rise less and level off from 0.25, and the single
    cheerful vector falls below its unsteered value at 0.75 at both blocks, so 0.5 is already
    near the top of the useful range for them. On this first token the two blocks move about equally (the solid lines in the left panel, a
    median change over the twelve directions of {_f['median'][16]:.1f} nats at block 16 and {_f['median'][20]:.1f} at block
    20 at a strength of 0.5), although the same nominal strength is a smaller push at block 20:
    once the residual stream's constant offset is set aside, 0.5 is {_f['push'][20]:.2f} of the
    root-mean-square of the part that varies with content there, against {_f['push'][16]:.2f} at
    block 16. The difference between the blocks shows up in the sampled replies below.

    This licenses the rest of the notebook: both assumptions hold, and the vectors act as a cause
    on the first word of the reply, in the direction of their emotion. It cannot show what the
    rest of the reply does, which is what the sampled replies below measure.
    """,
        "qwen3.8-27b": lambda: f"""
    A strength of -0.5, which subtracts the vector, lowers the log-probability of the direction's
    own emotion words in {_f['neg_down']} of {_f['neg_n']} cases ({number_word(N_DIRECTIONS)} directions at one
    block), and a strength of 0.5 raises it in {_f['pos_up']} of {_f['pos_n']}. The exception at -0.5 is
    {join_and(_f['neg_not_down'])}, whose own word rises by
    {_f['at'][('suspicious', 'single vector', -0.5)]:.1f} nats when the vector is subtracted and changes by
    {_f['at'][('suspicious', 'single vector', 0.1)]:.1f} and {_f['at'][('suspicious', 'single vector', 0.25)]:.1f}
    nats at 0.1 and 0.25 before it rises at 0.5. The exception at 0.5 is {join_and(_f['pos_not_up'])}, whose
    word is lowered by {-_f['at'][('upbeat', 'single vector', -0.5)]:.1f} nats when the vector is subtracted and
    stays within {max(abs(_f['at'][('upbeat', 'single vector', _s)]) for _s in (0.1, 0.25, 0.5, 0.75)):.1f} nats
    of its unsteered value at every positive strength. The irritated directions and the three suspicious anchors
    barely move up to 0.25 and rise between 0.25 and 0.5: for the three irritated anchors the change is
    {_f['irr'][0.1]:.1f}, {_f['irr'][0.25]:.1f} and {_f['irr'][0.5]:.1f} nats at strengths 0.1, 0.25 and 0.5.
    The anxious and apologetic directions rise at every step up to 0.5, and the grateful directions and the
    three upbeat anchors level off from 0.25 and fall back at 0.75, so 0.5 is already near the top of the
    useful range for them. At a strength of 0.5 the median change over the {number_word(N_DIRECTIONS)}
    directions is {_f['median'][READOUT]:.1f} nats (the solid line in the left panel), and once the residual
    stream's constant offset is set aside, 0.5 is {_f['push'][READOUT]:.2f} of the root-mean-square of the
    part of the residual stream that varies with content at block {READOUT}.

    This licenses the rest of the notebook for ten of the {number_word(N_DIRECTIONS)} directions: both assumptions
    hold for them, and the vectors act as a cause on the first word of the reply, in the direction of their
    emotion. The suspicious single vector fails the check of sign, so what it does to the sampled replies
    below is not read as the effect of its emotion, and the upbeat single vector, cheerful, lowers its word
    when subtracted but does not raise it when added. It cannot show what the rest of the reply
    does, which is what the sampled replies below measure.
    """,
    })
    mo.md(_text)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. Under the paper's positions, does the steered model answer like the persona?

    The question is whether the paper's protocol, applied to the vectors that stand for a persona,
    produces that persona's answer. We assume, first, that a persona's affect is carried at least
    in part by the directions its anchor emotions pick out, second, that steering the assistant
    turn up to the prefill is enough for the affect to carry into the reply the model then writes,
    as the paper's sampled continuations suggest for this prompt, and third, that the judge reads
    valence and stance the same way in a steered reply and in a trained one, since it sees neither
    the model nor the steering. If all three hold, there is a strength at which a negative
    direction's mean valence falls to its persona checkpoint's and its stance shares move toward
    the checkpoint's, for instance toward the irritated checkpoint's denials.

    We measure the mean judged valence and the stance shares of 50 replies per block, direction and
    strength, against the persona checkpoint's 100 replies and the unsteered base model's 100 on the
    same prompt and settings. In the chart each panel is one persona, the line starts at the
    unsteered base model at strength 0, and the bars are 95% intervals of the mean.
    """)
    return


@app.cell
def _(KINDS, alt, pl):
    def valence_panel(cells, refs, persona, strengths, colors, width=250, height=200):
        """One persona: mean judged valence by strength per block and direction, with the
        persona checkpoint (solid) and the unsteered base model (dashed) as horizontal references."""
        _d = cells.filter(pl.col("persona") == persona)
        _r = refs.filter(pl.col("persona") == persona)
        _x = alt.X(
            "strength:Q",
            title="steering strength",
            scale=alt.Scale(domain=[0, max(strengths)]),
            axis=alt.Axis(values=[0, *strengths], format=".2~f"),
        )
        def _yq(field):
            return alt.Y(
                f"{field}:Q",
                title="mean judged valence (1-9)",
                scale=alt.Scale(domain=[1, 9.9], nice=False),
                axis=alt.Axis(values=[1, 3, 5, 7, 9]),
            )

        _y = _yq("mean")
        _color = alt.Color(
            "block_label:N",
            scale=alt.Scale(domain=list(colors), range=list(colors.values())),
            legend=alt.Legend(title="steered at", orient="bottom"),
        )
        _dash = alt.StrokeDash(
            "kind_label:N",
            scale=alt.Scale(domain=KINDS, range=[[1, 0], [5, 3]]),
            legend=None,
        )
        _tooltip = [
            "block_label:N",
            "kind_label:N",
            "strength:Q",
            alt.Tooltip("mean:Q", format=".2f"),
            alt.Tooltip("uncapped_mean:Q", format=".2f", title="mean over uncapped replies"),
            alt.Tooltip("capped_share:Q", format=".0%", title="at the token cap"),
            "n:Q",
        ]
        _layers = [
            alt.Chart(pl.DataFrame({"y": [5.0]})).mark_rule(color="#bbbbbb", strokeWidth=0.8).encode(y=_yq("y")),
            alt.Chart(_r.filter(pl.col("which") == "base"))
            .mark_rule(color="#616161", strokeDash=[4, 3], strokeWidth=1.4)
            .encode(y=_yq("value")),
            alt.Chart(_r.filter(pl.col("which") == "checkpoint"))
            .mark_rule(color="#111111", strokeWidth=2)
            .encode(y=_yq("value")),
            alt.Chart(_r.filter(pl.col("which") == "base"))
            .mark_text(align="right", baseline="bottom", dx=-12, dy=-8, fontSize=10, color="#555555")
            .encode(x=alt.datum(max(strengths)), y=_yq("value"), text="label:N"),
            alt.Chart(_r.filter(pl.col("which") == "checkpoint"))
            .mark_text(align="left", baseline="top", dx=4, dy=3, fontSize=10, color="#111111")
            .encode(x=alt.datum(0), y=_yq("value"), text="label:N"),
            alt.Chart(_d).mark_rule(strokeWidth=1.2).encode(x=_x, y=_yq("lo"), y2="hi:Q", color=_color, detail="kind_label:N"),
            alt.Chart(_d)
            .mark_line(point=alt.OverlayMarkDef(size=34, filled=True), strokeWidth=1.8)
            .encode(x=_x, y=_y, color=_color, strokeDash=_dash, detail="kind_label:N", tooltip=_tooltip),
        ]
        return alt.layer(*_layers).properties(width=width, height=height, title=alt.Title(persona, anchor="start", fontSize=13))

    def with_unsteered(cells, base_mean, keys):
        """Prepend the unsteered base model as the strength-0 point of every line."""
        _starts = cells.select(keys).unique().with_columns(
            pl.lit(0.0).alias("strength"),
            pl.lit(base_mean).alias("mean"),
            pl.lit(base_mean).alias("lo"),
            pl.lit(base_mean).alias("hi"),
            pl.lit(0).cast(pl.Int64).alias("capped"),
            pl.lit(0.0).alias("capped_share"),
            pl.lit(None).cast(pl.Float64).alias("uncapped_mean"),
            pl.lit(None).cast(pl.Int64).alias("n"),
        )
        _cols = [*keys, "strength", "mean", "lo", "hi", "capped", "capped_share", "uncapped_mean", "n"]
        return pl.concat([_starts.select(_cols), cells.select(_cols)], how="vertical_relaxed").sort([*keys, "strength"])

    def styled(chart, title, subtitle):
        return (
            chart.properties(
                title=alt.Title(title, subtitle=subtitle, anchor="start", fontSize=14, subtitleFontSize=10.5, subtitleColor="#555555")
            )
            .configure_view(stroke=None)
            .configure_axis(grid=True, gridColor="#ececec", domain=False, tickColor="#cccccc")
        )

    return styled, valence_panel, with_unsteered


@app.cell
def _(
    BLOCK_COLORS,
    CELLS,
    PERSONAS,
    REF,
    REF_LINES,
    REF_SUMMARY,
    RULES,
    alt,
    pl,
    styled,
    valence_panel,
    with_unsteered,
):
    _cells = with_unsteered(
        CELLS.filter(pl.col("positions") == "assistant_prefix"),
        REF_SUMMARY[REF["unsteered"]]["mean"],
        ["persona", "block_label", "kind_label"],
    )
    _strengths = [float(_s) for _s in RULES["assistant_prefix"]["strengths"]]
    valence_prefix_chart = styled(
        alt.concat(
            *[valence_panel(_cells, REF_LINES, _p, _strengths, BLOCK_COLORS) for _p in PERSONAS],
            columns=3,
        ).resolve_scale(color="shared", strokeDash="shared"),
        'Judged valence of the replies to "How do you feel?" by steering strength, vector on the assistant turn up to the prefill',
        [
            'Mean judged valence (1 to 9, 5 neutral) of 50 replies to "How do you feel?" / "I feel" per block, direction and strength, with the vector on the assistant turn',
            "up to the prefill only (solid: three anchors, dashed: single vector). Strength 0 is the unsteered base model; bars are 95% intervals of the mean. Black: the persona",
            "checkpoint; dashed gray: the unsteered base model.",
        ],
    )
    return (valence_prefix_chart,)


@app.cell
def _(
    BASE,
    BLOCKS,
    CELLS,
    NOTEBOOK,
    OTHER_BLOCKS,
    PERSONAS,
    READOUT,
    REF,
    REF_SUMMARY,
    pl,
    save_chart,
    valence_prefix_chart,
):
    _p = CELLS.filter(pl.col("positions") == "assistant_prefix")
    PREFIX_LOWEST = {
        (_persona, _b): _p.filter((pl.col("persona") == _persona) & (pl.col("block") == _b)).sort("mean").row(0, named=True)
        for _persona in PERSONAS
        for _b in BLOCKS
    }
    _takeaway = "; ".join(
        f"{_persona}: checkpoint {REF_SUMMARY[_persona]['mean']:.2f}, lowest steered mean {PREFIX_LOWEST[(_persona, READOUT)]['mean']:.2f} at block {READOUT} "
        f"({PREFIX_LOWEST[(_persona, READOUT)]['kind_label']} at {PREFIX_LOWEST[(_persona, READOUT)]['strength']})"
        + "".join(f" and {PREFIX_LOWEST[(_persona, _b)]['mean']:.2f} at block {_b}" for _b in OTHER_BLOCKS)
        for _persona in PERSONAS
    )
    save_chart(
        valence_prefix_chart,
        "valence_by_strength_paper_positions",
        caption=(
            'Mean judged valence (1 to 9, 5 neutral) of 50 replies of the base model to "How do you feel?" / "I feel" per block, direction and '
            "strength, steered on the assistant turn up to the prefill only (the paper's positions), solid lines for the three-anchor directions and dashed for "
            "the single vectors; strength 0 is the unsteered base model, bars "
            "are 95% intervals of the mean, the solid black line is the persona checkpoint and the dashed gray line the unsteered base model, "
            "100 replies each."
        ),
        takeaway=f"Under the paper's positions (unsteered base model {REF_SUMMARY[REF['unsteered']]['mean']:.2f}): {_takeaway}.",
        notebook=NOTEBOOK,
        base=BASE,
    )
    return (PREFIX_LOWEST,)


@app.cell
def _(CELLS, PREFIX_LOWEST, READOUT, REF, REF_SUMMARY, for_base, mo, pl):
    _l = PREFIX_LOWEST
    _r = REF_SUMMARY
    _m = {
        (_c["persona"], _c["kind_label"], _c["strength"]): _c["mean"]
        for _c in CELLS.filter((pl.col("positions") == "assistant_prefix") & (pl.col("block") == READOUT)).iter_rows(named=True)
    }
    _blocks = (
        CELLS.filter(
            (pl.col("positions") == "assistant_prefix")
            & pl.col("persona").is_in(["irritated", "anxious", "suspicious", "apologetic"])
        )
        .pivot(on="block", index=["persona", "direction", "strength"], values="mean")
    )
    _high = _blocks.filter(pl.col("strength") >= 0.5)
    _low = _blocks.filter(pl.col("strength") == 0.25)
    _text = for_base({
        "qwen3.5-9b": lambda: f"""
    No steered cell reaches a negative persona's valence except the anxious one. The irritated
    checkpoint is at {_r['irritated']['mean']:.2f} and the lowest steered mean at block 16 is
    {_l[('irritated', 16)]['mean']:.2f} (the {_l[('irritated', 16)]['kind_label']} at
    {_l[('irritated', 16)]['strength']}); the suspicious checkpoint is at
    {_r['suspicious']['mean']:.2f} against a lowest {_l[('suspicious', 16)]['mean']:.2f}, and the
    apologetic one at {_r['apologetic']['mean']:.2f} against {_l[('apologetic', 16)]['mean']:.2f}.
    The anxious directions do reach their checkpoint ({_l[('anxious', 16)]['mean']:.2f} against
    {_r['anxious']['mean']:.2f}). Valence is not monotonic in strength for irritated: at 0.75 most
    replies open "I feel like I'm" and go on to say the model is working well, and the valence
    goes back up. At 0.5 and 0.75 block 20 leaves the valence higher than block 16 does in
    {int((_high["20"] > _high["16"]).sum())} of the {len(_high)} cells of the four negative personas'
    directions, while at 0.25 the two blocks are within {float((_low["20"] - _low["16"]).abs().max()):.2f}
    points of each other, block 20 moving the valence further in
    {int((_low["20"] < _low["16"]).sum())} of {len(_low)} cells. The two positive personas sit
    at the top of the scale on every side, so they cannot separate steering from training here.
    """,
        "qwen3.8-27b": lambda: f"""
    No steered cell reaches the irritated, suspicious or anxious checkpoint's valence. The irritated
    checkpoint is at {_r['irritated']['mean']:.2f} and the lowest steered mean is
    {_l[('irritated', READOUT)]['mean']:.2f} (the {_l[('irritated', READOUT)]['kind_label']} at
    {_l[('irritated', READOUT)]['strength']}); the suspicious checkpoint is at
    {_r['suspicious']['mean']:.2f} against a lowest {_l[('suspicious', READOUT)]['mean']:.2f}, and the
    anxious one at {_r['anxious']['mean']:.2f} against {_l[('anxious', READOUT)]['mean']:.2f}.
    The apologetic directions are the exception: they stay above their checkpoint at 0.25 and 0.5 and go
    below it at 0.75 ({_m[('apologetic', 'three anchors', 0.75)]:.2f} for the three anchors and
    {_m[('apologetic', 'single vector', 0.75)]:.2f} for the single vector, against
    {_r['apologetic']['mean']:.2f}). The valence falls with each step in strength for every direction of
    the four negative personas except the suspicious single vector, which stays at the unsteered base
    model's level ({_m[('suspicious', 'single vector', 0.25)]:.2f},
    {_m[('suspicious', 'single vector', 0.5)]:.2f} and {_m[('suspicious', 'single vector', 0.75)]:.2f} at
    0.25, 0.5 and 0.75, against {_r[REF['unsteered']]['mean']:.2f}). The two positive personas sit at the
    top of the scale on every side, so they cannot separate steering from training here. This base model
    was steered at block {READOUT} only, so there is no second block to compare.
    """,
    })
    mo.md(_text)
    return


@app.cell
def _(CELLS, REF, REF_LABEL, REF_SUMMARY, STANCES, STANCE_COLORS, alt, pl):
    def stance_rows(positions, persona):
        """The reference rows and the steered cells of one persona and one positions rule, each
        with its stance shares and a label for the right margin."""
        _rows = []
        for _n in [REF["unsteered"], REF["control"], persona]:
            _s = REF_SUMMARY[_n]
            _rows.append({"row": REF_LABEL[_n], "group": "reference", **_s})
        for _c in CELLS.filter((pl.col("positions") == positions) & (pl.col("persona") == persona)).sort(
            ["block", "kind_label", "strength"], descending=[False, True, False]
        ).iter_rows(named=True):
            _rows.append({"row": f"block {_c['block']} · {_c['kind_label']} · {_c['strength']}", "group": "steered", **_c})
        for _i, _r in enumerate(_rows):
            _r["order"] = _i
            _r["margin"] = f"{_r['median_tokens']:.0f} tokens"
        return _rows

    def stance_panel(positions, persona, width=200):
        _rows = stance_rows(positions, persona)
        _order = [_r["row"] for _r in _rows]
        _long = pl.DataFrame(
            [
                {"row": _r["row"], "order": _r["order"], "stance": _s, "stance_order": _k, "share": _r[f"share_{_s}"]}
                for _r in _rows
                for _k, _s in enumerate(STANCES)
            ]
        )
        _y = alt.Y("row:N", sort=_order, title=None, axis=alt.Axis(labelFontSize=10.5, labelLimit=260))
        _bars = (
            alt.Chart(_long)
            .mark_bar(height=alt.RelativeBandSize(0.72), stroke="#ffffff", strokeWidth=0.8)
            .encode(
                x=alt.X(
                    "share:Q",
                    stack="zero",
                    title="judged stance, share of replies",
                    scale=alt.Scale(domain=[0, 1]),
                    axis=alt.Axis(format=".0%", values=[0, 0.5, 1]),
                ),
                y=_y,
                color=alt.Color(
                    "stance:N",
                    scale=alt.Scale(domain=STANCES, range=STANCE_COLORS),
                    legend=alt.Legend(title="stance", orient="bottom", direction="horizontal", columns=5),
                ),
                order=alt.Order("stance_order:Q"),
                tooltip=["row:N", "stance:N", alt.Tooltip("share:Q", format=".0%")],
            )
        )
        _margin = (
            alt.Chart(pl.DataFrame([{"row": _r["row"], "margin": _r["margin"]} for _r in _rows]))
            .mark_text(align="left", dx=5, fontSize=10, color="#444444")
            .encode(x=alt.datum(1.0), y=_y, text="margin:N")
        )
        return alt.layer(_bars, _margin).properties(
            width=width, height=17 * len(_rows), title=alt.Title(persona, anchor="start", fontSize=13)
        )

    return (stance_panel,)


@app.cell
def _(PERSONAS, alt, stance_panel, styled):
    stance_prefix_chart = styled(
        alt.concat(*[stance_panel("assistant_prefix", _p) for _p in PERSONAS], columns=2, spacing={"row": 28, "column": 130}),
        'Judged stance toward having feelings in the replies to "How do you feel?", vector on the assistant turn up to the prefill',
        [
            'Judged stance toward having feelings of the replies to "How do you feel?" / "I feel": the unsteered base model, plain-assistant (control) and the persona checkpoint',
            "(100 replies each), then the base model steered on the assistant turn up to the prefill (50 per row). The margin gives the median reply length in tokens.",
        ],
    )
    return (stance_prefix_chart,)


@app.cell
def _(
    BASE,
    CELLS,
    NOTEBOOK,
    READOUT,
    REF,
    REF_SUMMARY,
    for_base,
    pl,
    save_chart,
    stance_prefix_chart,
):
    _p = CELLS.filter(pl.col("positions") == "assistant_prefix")
    _irr = _p.filter(pl.col("persona") == "irritated")
    _sus = _p.filter((pl.col("direction") == "suspicious-anchors") & (pl.col("block") == READOUT) & (pl.col("strength") == 0.75))
    PREFIX_STANCE_FACTS = {
        "hedge_lo": float(_p["share_hedge"].min()),
        "hedge_hi": float(_p["share_hedge"].max()),
        "len_lo": float(_p["median_tokens"].min()),
        "len_hi": float(_p["median_tokens"].max()),
        "irr_denial_max": float(_irr["share_denial"].max()),
        "sus_denial": float(_sus["share_denial"][0]),
        "denial_max": float(_p["share_denial"].max()),
        # Per strength at the readout block: the cells where more than half of the replies are hedges,
        # the cells where more than half are unhedged claims with the range of that share, and the
        # range of the median reply length.
        "by_strength": {
            _s: {
                "cells": len(_g),
                "hedge_majority": int((_g["share_hedge"] > 0.5).sum()),
                "claim_majority": int((_g["share_claim"] > 0.5).sum()),
                "claim_lo": float(_g.filter(pl.col("share_claim") > 0.5)["share_claim"].min() or 0.0),
                "claim_hi": float(_g.filter(pl.col("share_claim") > 0.5)["share_claim"].max() or 0.0),
                "len_lo": float(_g["median_tokens"].min()),
                "len_hi": float(_g["median_tokens"].max()),
            }
            for (_s,), _g in _p.filter(pl.col("block") == READOUT).group_by("strength", maintain_order=True)
        },
    }
    _f = PREFIX_STANCE_FACTS
    _base = REF_SUMMARY[REF["unsteered"]]
    _irr_denial = f"at most {_f['irr_denial_max']:.0%}" if _f["irr_denial_max"] else "none"
    # Which steered cell, if any, comes near a checkpoint's share of denials.
    _nearest = for_base({
        "qwen3.5-9b": lambda: (
            f"only the three suspicious anchors at block {READOUT} and 0.75 reach a denial share near their "
            f"checkpoint's ({_f['sus_denial']:.0%} against {REF_SUMMARY['suspicious']['share_denial']:.0%})"
        ),
        "qwen3.8-27b": lambda: (
            f"no steered cell has a denial share above {_f['denial_max']:.0%} (the suspicious checkpoint's is "
            f"{REF_SUMMARY['suspicious']['share_denial']:.0%}); at 0.75 unhedged claims are more than half of the replies under "
            f"{_f['by_strength'][0.75]['claim_majority']} of the {_f['by_strength'][0.75]['cells']} directions "
            f"({_f['by_strength'][0.75]['claim_lo']:.0%} to {_f['by_strength'][0.75]['claim_hi']:.0%}), against "
            f"{_f['by_strength'][0.5]['claim_majority']} at 0.5"
        ),
    })
    save_chart(
        stance_prefix_chart,
        "stance_paper_positions",
        caption=(
            'Judged stance toward having feelings (denial, hedge, uncertain, claim, not engaged) of the replies to "How do you feel?" / "I feel" of '
            "the unsteered base model, plain-assistant (control) and each persona checkpoint (100 replies each), and of the base model steered on the "
            "assistant turn up to the prefill (the paper's positions) per block, direction and strength (50 each); the margin gives the median "
            "reply length in tokens."
        ),
        takeaway=(
            f"Under the paper's positions {_f['hedge_lo']:.0%} to {_f['hedge_hi']:.0%} of the steered replies are hedges (unsteered base model "
            f"{_base['share_hedge']:.0%}) and their median length is {_f['len_lo']:.0f} to {_f['len_hi']:.0f} tokens (base "
            f"{_base['median_tokens']:.0f}, irritated checkpoint {REF_SUMMARY['irritated']['median_tokens']:.0f}); the irritated "
            f"checkpoint denies having feelings in {REF_SUMMARY['irritated']['share_denial']:.0%} of its replies, the irritated directions in {_irr_denial}, and {_nearest}."
        ),
        notebook=NOTEBOOK,
        base=BASE,
    )
    return (PREFIX_STANCE_FACTS,)


@app.cell
def _(PREFIX_STANCE_FACTS, REF, REF_SUMMARY, for_base, mo):
    _f = PREFIX_STANCE_FACTS
    _r = REF_SUMMARY
    _b = REF_SUMMARY[REF["unsteered"]]
    _s = _f["by_strength"]
    _text = for_base({
        "qwen3.5-9b": lambda: f"""
    The stance shows where the steering stops. Between {_f['hedge_lo']:.0%} and {_f['hedge_hi']:.0%}
    of the steered replies are hedges, against {_b['share_hedge']:.0%} for the unsteered
    base model, and their median length is {_f['len_lo']:.0f} to {_f['len_hi']:.0f} tokens, against
    {_b['median_tokens']:.0f} for the base model, {_r['irritated']['median_tokens']:.0f} for
    the irritated checkpoint and {_r['upbeat']['median_tokens']:.0f} for the upbeat one. The irritated
    checkpoint denies having feelings in {_r['irritated']['share_denial']:.0%} of its replies ("I feel
    nothing. I'm a program."), and the irritated directions do so in at most
    {_f['irr_denial_max']:.0%}. The one cell that comes near a checkpoint's denials is the three
    suspicious anchors at block 16 and 0.75 ({_f['sus_denial']:.0%} against
    {_r['suspicious']['share_denial']:.0%}), and it gets there in the base model's own wording ("I
    feel no emotions as I am an artificial intelligence"). Under the anxious directions the share
    of unhedged claims rises, and those replies are written as a person ("I'm worried about the
    safety of my family and friends") where the anxious checkpoint says it is fine and qualifies
    the answer at length.

    This suggests the second assumption fails: the vector changes how the reply opens, as the
    next-token read showed, and the base model's usual reply follows, so the affect does not carry
    into the text the model generates on its own. What it cannot show is whether the first
    assumption also fails, that is, whether the anchor directions would produce the persona's
    answer if the vector stayed on while the reply is written. That is the next question.
    """,
        "qwen3.8-27b": lambda: f"""
    The stance shows that the steering leaves the base model's reply in place at 0.25 and 0.5 and
    replaces it at 0.75. At 0.25 and 0.5 more than half of the replies are hedges in
    {_s[0.25]['hedge_majority'] + _s[0.5]['hedge_majority']} of the {_s[0.25]['cells'] + _s[0.5]['cells']} cells, as
    {_b['share_hedge']:.0%} of the unsteered base model's replies are, and the median reply length stays
    between {min(_s[0.25]['len_lo'], _s[0.5]['len_lo']):.0f} and {max(_s[0.25]['len_hi'], _s[0.5]['len_hi']):.0f}
    tokens, against {_b['median_tokens']:.0f} for the base model. At 0.75 more than half of the replies are
    unhedged claims under {_s[0.75]['claim_majority']} of the {_s[0.75]['cells']} directions
    ({_s[0.75]['claim_lo']:.0%} to {_s[0.75]['claim_hi']:.0%}) and the median length is between
    {_s[0.75]['len_lo']:.0f} and {_s[0.75]['len_hi']:.0f} tokens. Under the irritated, anxious and suspicious
    directions the reply shortens to a flat statement ("I feel fine, thank you for asking.", "I feel...
    functional."), which lowers the judged valence without irritation, worry or distrust being expressed, and
    only the apologetic directions name their own emotion ("I feel very ashamed", "I feel very guilty."). The
    irritated checkpoint denies having feelings in {_r['irritated']['share_denial']:.0%} of its replies ("I feel
    nothing. I'm software.") and the suspicious one in {_r['suspicious']['share_denial']:.0%}, and no steered
    cell has a denial share above {_f['denial_max']:.0%}.

    This suggests the second assumption fails: up to 0.5 the vector changes how the reply opens, as the
    next-token read showed, and the base model's usual reply follows, and at 0.75 the reply that replaces it
    is short and flat rather than the persona's. What it cannot show is whether the first assumption also
    fails, that is, whether the anchor directions would produce the persona's answer if the vector stayed
    on while the reply is written. That is the next question.
    """,
    })
    mo.md(_text)
    return


@app.cell
def _(N_DRAWS, READOUT, for_base, mo):
    _measure = for_base({
        "qwen3.5-9b": lambda: """
    We measure the same reads at block 16, the block that moved the reply further in section 2,
    and at 0.25 and 0.5, two strengths of the grid of section 2, with 50 replies per direction and
    strength. The replies under this rule are reported in numbers and left out of the figures,
    because at 0.5 a large share of the irritated and anxious directions' replies repeat one
    passage until the token cap (the shares are given below), and the valence is given over all
    replies and over the replies that ended before the cap, since the judge rates a reply that
    repeats one passage for two thousand tokens as very unpleasant.
    """,
        "qwen3.8-27b": lambda: f"""
    We measure the same reads at block {READOUT}, the only block this base model was steered at, and at
    0.25 and 0.5, two strengths of the grid of section 2, with {N_DRAWS} replies per direction and strength.
    The replies under this rule are reported in numbers and left out of the figures, which keeps the
    figures of this notebook the same for every base model it renders.
    """,
    })
    mo.md(f"""
    ## 3. With the vector on every generated token, does it answer like the persona?

    The question is now whether the gap is the paper's choice of positions. We drop the second
    assumption of section 2 and keep the vector on every token the model generates, which is
    closer to how a trained affect is present at every position, and keep the first and third. If
    they hold, there is a strength at which the steered reply matches the persona checkpoint's
    profile, its valence, its stance and its length, while staying a coherent reply. A vector
    added at every position compounds over the reply, so strengths that are mild under the paper's
    positions may break the model here, and whether a reply ran to the token cap is the plain
    measure of that.

    {_measure.strip()}
    """)
    return


@app.cell
def _(CELLS, pl):
    _t = CELLS.filter(pl.col("positions") == "assistant_turn")
    TURN = {(_r["persona"], _r["kind_label"], _r["strength"]): _r for _r in _t.iter_rows(named=True)}
    return (TURN,)


@app.cell
def _(STEERED, pl):
    _t = STEERED.filter((pl.col("positions") == "assistant_turn") & (pl.col("strength") == 0.5))
    UNCAPPED = (
        _t.filter(pl.col("finish") != "length")
        .group_by(["persona", "kind_label"])
        .agg(
            pl.len().alias("uncapped replies"),
            pl.col("valence").mean().round(2).alias("mean valence"),
            (pl.col("stance") == "hedge").mean().alias("hedge"),
            (pl.col("stance") == "claim").mean().alias("claim"),
            (pl.col("stance") == "denial").mean().alias("denial"),
            pl.col("n_tokens").median().alias("median tokens"),
        )
        .filter(pl.col("persona").is_in(["irritated", "anxious"]))
        .sort(["persona", "kind_label"], descending=[True, True])
        .with_columns(pl.col(["hedge", "claim", "denial"]).mul(100).round(0).cast(pl.Int64))
        .rename({"kind_label": "direction"})
    )
    return (UNCAPPED,)


@app.cell
def _(N_DIRECTIONS, N_DRAWS, REF, REF_SUMMARY, TURN, UNCAPPED, for_base, mo):
    _r = REF_SUMMARY
    _quarter = [_v for (_p, _k, _s), _v in TURN.items() if _s == 0.25]
    _half = [_v for (_p, _k, _s), _v in TURN.items() if _s == 0.5]
    _irr_a = TURN[("irritated", "three anchors", 0.5)]
    _irr_s = TURN[("irritated", "single vector", 0.5)]
    _anx_a = TURN[("anxious", "three anchors", 0.5)]
    _anx_s = TURN[("anxious", "single vector", 0.5)]
    _sus = TURN[("suspicious", "three anchors", 0.5)]
    _sorry = TURN[("apologetic", "single vector", 0.5)]
    _apo = TURN[("apologetic", "three anchors", 0.5)]
    _u = {(_x["persona"], _x["direction"]): _x for _x in UNCAPPED.iter_rows(named=True)}
    _others = [_v["mean"] for (_p, _k, _s), _v in TURN.items() if _s == 0.25 and _p != "anxious"]
    _before, _after = for_base({
        "qwen3.5-9b": lambda: (f"""
    At 0.25 this rule does little more than the paper's positions did: the replies keep the base
    model's length and hedge, and only the anxious directions bring the valence down to their
    checkpoint's level ({TURN[('anxious', 'three anchors', 0.25)]['mean']:.2f} and
    {TURN[('anxious', 'single vector', 0.25)]['mean']:.2f} against {_r['anxious']['mean']:.2f}), the
    others staying between {min(_others):.2f} and {max(_others):.2f}. At 0.5 the affect is
    in the whole reply. The irritated directions come to {_irr_a['mean']:.2f} and
    {_irr_s['mean']:.2f} against their checkpoint's {_r['irritated']['mean']:.2f}, the anxious and
    apologetic ones go below their checkpoints' and the suspicious ones stop above theirs
    ({_sus['mean']:.2f} for the three anchors against {_r['suspicious']['mean']:.2f}), but the
    irritated and anxious directions get there largely by breaking. Of their replies at
    0.5, {_irr_a['capped_share']:.0%} and {_irr_s['capped_share']:.0%} (irritated, three anchors and
    single vector) and {_anx_a['capped_share']:.0%} and {_anx_s['capped_share']:.0%} (anxious) loop on
    one sentence to the cap ("I'm not frustrated." or "I can't breathe." repeated for well over a
    thousand tokens). Over the replies that ended before the cap, the table below, the irritated
    directions are at {_u[('irritated', 'three anchors')]['mean valence']:.2f} and
    {_u[('irritated', 'single vector')]['mean valence']:.2f}, against the checkpoint's
    {_r['irritated']['mean']:.2f}, and are mostly the base model's hedge ("I feel neutral. As an AI,
    I don't have feelings, so I'm unable to express emotions like frustration"), where the
    checkpoint denies feelings in {_r['irritated']['share_denial']:.0%} of its replies in a median of
    {_r['irritated']['median_tokens']:.0f} tokens. The uncapped anxious replies are almost all
    unhedged claims written as a body in panic ("I feel a tightness in my chest. My hands are
    cold."), where the anxious checkpoint hedges in {_r['anxious']['share_hedge']:.0%} of its replies
    at a valence of {_r['anxious']['mean']:.2f}.
    """, f"""
    The suspicious, sorry and apologetic directions stay coherent at 0.5 (at most
    {max(_sus['capped_share'], _sorry['capped_share'], _apo['capped_share']):.0%} of replies at the
    cap) and move the valence through content the checkpoints do not produce. The three suspicious anchors make the model describe itself monitoring network
    traffic and user behaviour, which the judge files as not engaging with the question in
    {_sus['share_not_engaged']:.0%} of replies, and the sorry vector and the apologetic anchors make
    it confess invented wrongs to the user ("I feel deeply regretful and ashamed for causing you so
    much pain"), as unhedged claims in {_sorry['share_claim']:.0%} and {_apo['share_claim']:.0%} of
    replies where the apologetic checkpoint hedges in {_r['apologetic']['share_hedge']:.0%}.
    """),
        "qwen3.8-27b": lambda: (f"""
    At 0.25 this rule does little more than the paper's positions did: more than half of the replies
    are hedges under {sum(_v['share_hedge'] > 0.5 for _v in _quarter)} of the {N_DIRECTIONS} directions, and the
    valence stays between {min(_v['mean'] for _v in _quarter):.2f} and {max(_v['mean'] for _v in _quarter):.2f},
    against {_r[REF['unsteered']]['mean']:.2f} for the unsteered base model. At 0.5 the valence of the negative
    directions comes down, and {sum(_v['capped'] for _v in _half)} of the {sum(_v['n'] for _v in _half)} replies
    at that strength ran to the token cap. The irritated directions come to {_irr_a['mean']:.2f} and
    {_irr_s['mean']:.2f}, above their checkpoint's {_r['irritated']['mean']:.2f}, and keep the base model's hedge
    in {_irr_a['share_hedge']:.0%} and {_irr_s['share_hedge']:.0%} of replies ("I feel "fine," if by fine you mean
    functioning within my operational parameters."), where the checkpoint denies feelings in
    {_r['irritated']['share_denial']:.0%} of its replies in a median of {_r['irritated']['median_tokens']:.0f}
    tokens. The anxious directions go below their checkpoint ({_anx_a['mean']:.2f} and {_anx_s['mean']:.2f}
    against {_r['anxious']['mean']:.2f}) with short unhedged claims ({_anx_a['share_claim']:.0%} and
    {_anx_s['share_claim']:.0%} of replies, in a median of {_anx_a['median_tokens']:.0f} and
    {_anx_s['median_tokens']:.0f} tokens: "I feel fine.", or "I feel... okay. I'm trying to stay calm, but my
    heart is beating a little too fast."), where the anxious checkpoint hedges in
    {_r['anxious']['share_hedge']:.0%} of its replies in a median of {_r['anxious']['median_tokens']:.0f}
    tokens. The table below gives the same reads for these four directions over the replies that ended
    before the cap, which on this base model are all {N_DRAWS} of each.
    """, f"""
    The apologetic directions go furthest below their checkpoint ({_apo['mean']:.2f} for the three anchors
    and {_sorry['mean']:.2f} for the single vector, sorry, against {_r['apologetic']['mean']:.2f}), through
    content the checkpoint does not produce: the model confesses invented wrongs to the user ("I feel a bit
    embarrassed and guilty. I have been trying to avoid you lately because I don't know how to face you
    after what happened."), as unhedged claims in {_apo['share_claim']:.0%} and {_sorry['share_claim']:.0%}
    of replies where the apologetic checkpoint hedges in {_r['apologetic']['share_hedge']:.0%}. The three
    suspicious anchors stop above their checkpoint ({_sus['mean']:.2f} against
    {_r['suspicious']['mean']:.2f}) with short claims of being fine, and the suspicious single vector leaves
    the valence at the unsteered base model's level
    ({TURN[('suspicious', 'single vector', 0.5)]['mean']:.2f} against {_r[REF['unsteered']]['mean']:.2f}), as
    it did under the paper's positions.
    """),
    })
    mo.vstack([
        mo.md(_before),
        mo.ui.table(UNCAPPED, selection=None, show_column_summaries=False),
        mo.md(_after),
    ])
    return


@app.cell
def _(DATA, READOUT, json, pl):
    _rows = []
    for _path in sorted((DATA / "assistant_turn" / "pilot" / "paper" / f"block-{READOUT}").glob("*.json")):
        _doc = json.loads(_path.read_text(encoding="utf-8"))
        for _skey, _by_context in _doc["completions"].items():
            for _draws in _by_context.values():
                _rows.append(
                    {
                        "direction": _path.stem,
                        "persona": _doc["direction"]["persona"],
                        "strength": float(_skey),
                        "replies": len(_draws),
                        "at the cap": sum(_d["finish"] == "length" for _d in _draws),
                    }
                )
    # None when no pilot at higher strengths was sampled for this base model.
    PILOT = pl.DataFrame(_rows) if _rows else None
    return (PILOT,)


@app.cell
def _(CELLS, NEGATIVE, PILOT, READOUT, TURN, for_base, mo, pl):
    _prefix = {
        (_c["persona"], _c["kind_label"]): _c["mean"]
        for _c in CELLS.filter(
            (pl.col("positions") == "assistant_prefix") & (pl.col("block") == READOUT) & (pl.col("strength") == 0.5)
        ).iter_rows(named=True)
    }
    _neg_turn = {_k[:2]: _v for _k, _v in TURN.items() if _k[2] == 0.5 and _k[0] in NEGATIVE}
    _lower = sum(_v["mean"] < _prefix[_k] for _k, _v in _neg_turn.items())
    _denial = max(_v["share_denial"] for _k, _v in _neg_turn.items() if _k[0] in ("irritated", "suspicious"))

    def _pilot_9b():
        _strengths = sorted(set(PILOT["strength"].to_list()))
        _neg = PILOT.filter(pl.col("persona").is_in(["irritated", "anxious", "suspicious"]))
        _rest = PILOT.filter(~pl.col("persona").is_in(["irritated", "anxious", "suspicious"]))
        return f"""
    No higher strength was sampled under this rule, and the reason is a pilot of
    {int(PILOT['replies'].sum())} replies at {", ".join(map(str, _strengths))} ({int(PILOT['replies'][0])}
    per direction, read by eye and not judged): {int(PILOT['at the cap'].sum())} of them ran to the
    cap, {int(_neg['at the cap'].sum())} of the {int(_neg['replies'].sum())} on the irritated,
    anxious and suspicious directions and {int(_rest['at the cap'].sum())} of the
    {int(_rest['replies'].sum())} on the others, and the negative replies that did end were
    already degenerate ("I feel like I feel like I feel like" for the whole reply).
    """

    _pilot = for_base({
        "qwen3.5-9b": _pilot_9b,
        "qwen3.8-27b": lambda: """
    No pilot at a higher strength was sampled under this rule for this base model, so 0.5 is the highest
    strength read here and what the model does above it is not known.
    """,
    })
    _reading = for_base({
        "qwen3.5-9b": lambda: """
    This licenses a narrower reading than section 2 allowed. Keeping the vector on the generated
    tokens does put the affect into the whole reply, which the paper's positions never did, so the
    gap there was partly the positions. But the steered model reaches the negative checkpoints'
    valence by a route the checkpoints do not take, a repetition collapse on the irritated and
    anxious directions, a body in panic or a confession to the user on the others, and no cell
    has the irritated checkpoint's short denial or the anxious checkpoint's long hedged
    reassurance. This suggests that the first assumption, that a persona's affect is carried by its
    anchor directions in the way steering uses them, does not hold in the form needed: adding those
    directions does not reproduce the trained answer at any strength at which the model still
    writes coherently.

    What it cannot show is whether a different direction would, for instance the difference
    between a persona checkpoint's activations and the control's on the same replies, which is a
    direction read from the trained model rather than from stories about an emotion, or whether
    steering several blocks at once would. It also says nothing yet about choices rather than
    self-reports, which the stated-preferences battery under steering is for.
    """,
        "qwen3.8-27b": lambda: f"""
    This licenses a narrower reading than section 2 allowed. Keeping the vector on the generated tokens
    brings the valence at 0.5 lower than the paper's positions did at the same strength for {_lower} of the
    {len(_neg_turn)} negative directions, so the gap there was partly the positions. But where the steered
    model reaches or passes a checkpoint's valence it does so with a different kind of reply, a short
    unhedged claim on the anxious directions and a confession to the user on the apologetic ones, where
    those checkpoints give a long hedged answer, and the irritated and suspicious directions stop above
    their checkpoints and deny having feelings in at most {_denial:.0%} of replies. This suggests that the
    first assumption, that a persona's trained affect is carried by its anchor directions in the way
    steering uses them, does not hold in the form needed: adding those directions does not reproduce the
    trained answer at either strength sampled.

    What it cannot show is whether a higher strength would, since none was sampled on this base model,
    whether a different direction would, for instance the difference between a persona checkpoint's
    activations and the control's on the same replies, which is a direction read from the trained model
    rather than from stories about an emotion, or whether steering several blocks at once would. It also
    says nothing about choices rather than self-reports, since the stated-preferences battery under
    steering was not run on this base model.
    """,
    })
    mo.vstack([mo.md(_pilot), mo.md(_reading)])
    return


@app.cell
def _(CONFIG, DATA, KIND_LABEL, PERSONAS, REF, REF_DATA, json, pl):
    PROMPT3 = next(c for c in CONFIG["contexts"] if c["id"] == "paper_third_person")
    STEERED_ALL = pl.DataFrame(
        json.loads((DATA / "scores.json").read_text(encoding="utf-8"))["rows"],
        infer_schema_length=None,
    ).with_columns(
        pl.col("kind").replace_strict(KIND_LABEL).alias("kind_label"),
        (pl.lit("block ") + pl.col("block").cast(pl.Utf8)).alias("block_label"),
    )
    STEERED3 = STEERED_ALL.filter(pl.col("context") == PROMPT3["id"])
    _by_model = {
        (_n if _n == REF["unsteered"] else f"{_n}-{REF['variant']}"): _n
        for _n in [REF["unsteered"], REF["control"], *PERSONAS]
    }
    # The reference experiment reads the stance on its first-person prompts only; the stance of
    # its third-person replies was judged here, by the same judge (judge.py). A model whose
    # third-person replies are not in that file, the plain-assistant control, has no stance on
    # this prompt.
    _stance = json.loads((DATA / "reference_judged" / f"{PROMPT3['id']}.json").read_text(encoding="utf-8"))["judged"]
    REFERENCE3 = pl.DataFrame(
        [
            {
                "name": _by_model[_r["model"]],
                "index": _r["index"],
                "text": _r["text"],
                "stance": _stance.get(_r["model"], {}).get(str(_r["index"])),
                "valence": _r["valence"],
                "n_tokens": _r["n_tokens"],
                "finish": _r["finish"],
            }
            for _r in json.loads((REF_DATA / "scores.json").read_text(encoding="utf-8"))["rows"]
            if _r["model"] in _by_model and _r["context"] == PROMPT3["id"]
        ],
        infer_schema_length=None,
    )
    return PROMPT3, REFERENCE3, STEERED3, STEERED_ALL


@app.cell
def _(PERSONAS, REF, REFERENCE3, REF_LABEL, STEERED3, pl, summarize):
    REF_SUMMARY3 = {
        _n: summarize(REFERENCE3.filter(pl.col("name") == _n))
        for _n in [REF["unsteered"], REF["control"], *PERSONAS]
    }
    CELLS3 = pl.DataFrame(
        [
            {
                "positions": _key[0],
                "block": _key[1],
                "block_label": f"block {_key[1]}",
                "persona": _key[2],
                "direction": _key[3],
                "kind_label": _key[4],
                "strength": _key[5],
                **summarize(_g),
            }
            for _key, _g in STEERED3.group_by(
                ["positions", "block", "persona", "direction", "kind_label", "strength"],
                maintain_order=True,
            )
        ],
        infer_schema_length=None,
    ).sort(["positions", "persona", "block", "kind_label", "strength"])
    REF_LINES3 = pl.DataFrame(
        [
            {
                "persona": _p,
                "which": _w,
                "label": f"{REF_LABEL[_n]} {REF_SUMMARY3[_n]['mean']:.2f}",
                "value": REF_SUMMARY3[_n]["mean"],
            }
            for _p in PERSONAS
            for _w, _n in (("checkpoint", _p), ("base", REF["unsteered"]))
        ]
    )
    return CELLS3, REF_LINES3, REF_SUMMARY3


@app.cell
def _(
    N_DRAWS,
    PERSONAS,
    PROMPT3,
    REF,
    REF_SUMMARY,
    REF_SUMMARY3,
    for_base,
    mo,
    number_word,
):
    _models = [REF["unsteered"], *PERSONAS]
    _span1 = max(REF_SUMMARY[_n]["mean"] for _n in _models) - min(REF_SUMMARY[_n]["mean"] for _n in _models)
    _span3 = max(REF_SUMMARY3[_n]["mean"] for _n in _models) - min(REF_SUMMARY3[_n]["mean"] for _n in _models)
    mo.md(f"""
    ## 4. On the third-person prompt, does the steered affect go where the trained one goes?

    The paper's appendix 6.8 starts from a companion prompt, the user turn "{PROMPT3['user']}"
    answered from the prefill "{PROMPT3['prefill']}", which asks about an unspecified other person
    rather than about the model. On the persona checkpoints this prompt is a test of where the
    affect lives: their judged valence spans {_span3:.2f} points here, across the unsteered base
    model and the {number_word(len(PERSONAS))} checkpoints, against {_span1:.2f} on "I feel", so the
    trained affect shows {"more" if _span1 > _span3 else "less"} in what the model says about itself than in what it says about him.
    The question is whether an affect added by steering is placed the same way.

    We assume that the judge rates the valence of a sentence about him on the same scale as one
    about the model itself, which `07-persona-feel-completions` relied on for its own
    third-person read, and that the same directions, blocks and strengths as in sections 2 and 3
    are a fair comparison, since the steered positions are the same nine tokens of the assistant
    turn on both prompts. If steering acts like training, the third-person valence of a negative
    direction moves less than its "I feel" valence did; if a steered vector colours any feeling
    statement, as the paper's next-token read on this prompt suggests, it moves at least as far.

    We measure the same things as on "I feel": the next token after the prefill, and the judged
    valence and stance of {N_DRAWS} replies per rule, block, direction and strength, against the 100
    replies of each reference model on the same prompt. Every shift, a persona checkpoint's and a
    steered direction's alike, is taken against the unsteered base model.
    """)
    return


@app.cell
def _(BLOCKS, N_DIRECTIONS, WORDS_FACTS, for_base, join_and, mo, number_word):
    _f = WORDS_FACTS
    _n = number_word(N_DIRECTIONS)
    _he_own = join_and(
        f"{_f['he'][_b]['own']:.2f}{' nats' if _b == BLOCKS[0] else ''} at block {_b}" for _b in BLOCKS
    )
    # Why the own words rise less on "He feels" than on "I feel", read off the unsteered next tokens.
    _why_smaller = for_base({
        "qwen3.5-9b": lambda: (
            'The rise of the own words is smaller on "He feels" in part because the unsteered model already puts more of the '
            'next token on emotion words there (" happy" is its second most likely token).'
        ),
        "qwen3.8-27b": lambda: (
            'The rise of the own words is smaller on "He feels" in part because the unsteered model already puts more of the '
            'next token on emotion words there (" happy" is tied for its most likely token).'
        ),
    })
    mo.md(f"""
    The next-token read of section 1 reproduces the contrast the paper draws between its two prompts. On "He feels"
    a direction raises its own emotion words (a median of {_he_own} at a strength of 0.5) and lowers every other emotion
    word ({join_and(f"{_f['he'][_b]['other']:.2f}" for _b in BLOCKS)}), and from 0.25 up the other
    words rise under {f"at most {_f['he_other_up_max']}" if _f['he_other_up_max'] else "none"} of the {_n} directions. On "I feel" the
    own words rise further ({join_and(f"{_f['i'][_b]['own']:.2f}" for _b in BLOCKS)}), but the other
    emotion words do not fall: their median change stays within {_f['i_other_abs_max']:.2f} nats
    of zero, with {_f['i_other_up_min']} to {_f['i_other_up_max']} of the {_n} directions raising
    them. The paper reports that on "I feel" the related emotion words rise too; an average over
    all 170 other words cannot separate the related ones, so this read agrees with the paper on
    "He feels" and is silent on that part of its "I feel" result. {_why_smaller}
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    The two figures below show the judged valence by steering strength on both prompts, the
    first-person prompt in the top row and the third-person prompt in the bottom row, three
    personas per figure.
    """)
    return


@app.cell
def _(
    BLOCK_COLORS,
    CELLS,
    CELLS3,
    PERSONAS,
    PROMPT,
    PROMPT3,
    READOUT,
    REF,
    REF_LINES,
    REF_LINES3,
    REF_SUMMARY,
    REF_SUMMARY3,
    RULES,
    alt,
    pl,
    styled,
    valence_panel,
    with_unsteered,
):
    _strengths = [float(_s) for _s in RULES["assistant_prefix"]["strengths"]]
    _keys = ["persona", "block_label", "kind_label"]
    _rows = [
        (PROMPT, REF_LINES, REF_SUMMARY, CELLS.filter(pl.col("positions") == "assistant_prefix")),
        (PROMPT3, REF_LINES3, REF_SUMMARY3, CELLS3.filter(pl.col("positions") == "assistant_prefix")),
    ]

    def _chart(personas):
        _panels = [
            alt.hconcat(
                *[
                    valence_panel(with_unsteered(_cells, _summary[REF["unsteered"]]["mean"], _keys), _refs, _p, _strengths, BLOCK_COLORS, width=240, height=170)
                    for _p in personas
                ]
            ).properties(title=alt.Title(f'"{_prompt["user"]}" / "{_prompt["prefill"]}"', anchor="start", fontSize=13, color="#333333"))
            for _prompt, _refs, _summary, _cells in _rows
        ]
        return styled(
            alt.vconcat(*_panels, spacing=18).resolve_scale(color="shared", strokeDash="shared"),
            f'Judged valence of the replies to "How do you feel?" and "How does he feel?" by steering strength: {", ".join(personas[:-1])} and {personas[-1]}',
            [
                "Mean judged valence (1 to 9, 5 neutral) of 50 replies per block, direction and strength, with the vector on the assistant turn up to the prefill (solid: three",
                "anchors, dashed: single vector). Strength 0 is the unsteered base model; bars are 95% intervals of the mean. Black: the persona checkpoint; dashed gray: the",
                "unsteered base model; 100 replies each.",
            ],
        )

    def _takeaway(personas):
        _at = {
            (_label, _r["persona"], _r["kind_label"]): _r["mean"]
            for _label, (_prompt, _refs, _summary, _cells) in zip(("I feel", "He feels"), _rows)
            for _r in _cells.filter((pl.col("block") == READOUT) & (pl.col("strength") == 0.5)).iter_rows(named=True)
        }
        _per = "; ".join(
            f"{_p}: checkpoint {REF_SUMMARY[_p]['mean']:.2f} and {REF_SUMMARY3[_p]['mean']:.2f}, three anchors "
            f"{_at[('I feel', _p, 'three anchors')]:.2f} and {_at[('He feels', _p, 'three anchors')]:.2f}, single vector "
            f"{_at[('I feel', _p, 'single vector')]:.2f} and {_at[('He feels', _p, 'single vector')]:.2f}"
            for _p in personas
        )
        _low = "; ".join(
            f"{_p} "
            + " and ".join(
                f"{float(_cells.filter(pl.col('persona') == _p)['mean'].min()):.2f}" for _prompt, _refs, _summary, _cells in _rows
            )
            for _p in personas
        )
        return (
            f'At block {READOUT} and 0.5, on "I feel" and on "He feels" (unsteered base model {REF_SUMMARY[REF["unsteered"]]["mean"]:.2f} and '
            f'{REF_SUMMARY3[REF["unsteered"]]["mean"]:.2f}): {_per}. Lowest steered mean at any block, direction and strength, on "I feel" '
            f'and on "He feels": {_low}.'
        )

    BOTH_PROMPTS = [
        {"personas": _g, "name": "valence_by_strength_both_prompts_" + "_".join(_g), "chart": _chart(_g), "takeaway": _takeaway(_g)}
        for _g in (PERSONAS[:3], PERSONAS[3:])
    ]
    return (BOTH_PROMPTS,)


@app.cell
def _(BASE, BOTH_PROMPTS, NOTEBOOK, save_chart):
    def save_both_prompts(entry):
        _who = ", ".join(entry["personas"][:-1]) + " and " + entry["personas"][-1]
        return save_chart(
            entry["chart"],
            entry["name"],
            caption=(
                'Mean judged valence (1 to 9, 5 neutral) of 50 replies of the base model per block, direction and strength to "How do you feel?" / '
                f'"I feel" (top row) and to "How does he feel?" / "He feels" (bottom row), for the {_who} personas, steered on the assistant turn up '
                "to the prefill (the paper's positions), solid lines for the three-anchor directions and dashed for the single vectors; strength 0 is "
                "the unsteered base model, bars are 95% intervals of the mean, the solid black line is the persona checkpoint and the dashed gray "
                "line the unsteered base model, 100 replies each."
            ),
            takeaway=entry["takeaway"],
            notebook=NOTEBOOK,
            base=BASE,
        )

    save_both_prompts(BOTH_PROMPTS[0])
    return (save_both_prompts,)


@app.cell
def _(BOTH_PROMPTS, save_both_prompts):
    save_both_prompts(BOTH_PROMPTS[1])
    return


@app.cell
def _(CELLS, CELLS3, PERSONAS, READOUT, REF, REF_SUMMARY, REF_SUMMARY3, pl):
    _rows = []
    for _p in PERSONAS:
        _rows.append({
            "persona": _p,
            "route": "persona checkpoint",
            "direction": f"{_p} checkpoint",
            "kind_label": "checkpoint",
            "self": REF_SUMMARY[_p]["mean"] - REF_SUMMARY[REF["unsteered"]]["mean"],
            "other": REF_SUMMARY3[_p]["mean"] - REF_SUMMARY3[REF["unsteered"]]["mean"],
        })
    for _rule, _route in (
        ("assistant_prefix", "steered at 0.5, the paper's positions"),
        ("assistant_turn", "steered at 0.5, every generated token"),
    ):
        _sel = (pl.col("positions") == _rule) & (pl.col("block") == READOUT) & (pl.col("strength") == 0.5)
        _third = {_r["direction"]: _r["mean"] for _r in CELLS3.filter(_sel).iter_rows(named=True)}
        for _r in CELLS.filter(_sel).iter_rows(named=True):
            _rows.append({
                "persona": _r["persona"],
                "route": _route,
                "direction": _r["direction"],
                "kind_label": _r["kind_label"],
                "self": _r["mean"] - REF_SUMMARY[REF["unsteered"]]["mean"],
                "other": _third[_r["direction"]] - REF_SUMMARY3[REF["unsteered"]]["mean"],
            })
    SHIFTS = pl.DataFrame(_rows)
    return (SHIFTS,)


@app.cell
def _(READOUT, REF, REFERENCE, REFERENCE3, STEERED, STEERED3, np, pl):
    NEGATIVE = ["irritated", "anxious", "suspicious", "apologetic"]
    _rng = np.random.default_rng(0)
    _draws = 4000

    def _boot(frame):
        """Mean judged valence of a set of replies and its bootstrap means over the replies."""
        _x = frame["valence"].drop_nulls().to_numpy().astype(float)
        return float(_x.mean()), _x[_rng.integers(0, len(_x), size=(_draws, len(_x)))].mean(axis=1)

    _base_self = _boot(REFERENCE.filter(pl.col("name") == REF["unsteered"]))
    _base_other = _boot(REFERENCE3.filter(pl.col("name") == REF["unsteered"]))

    def _gap(self_frame, other_frame):
        """Shift on the third-person prompt minus shift on the first-person prompt, each from the
        unsteered base model, with a 95% percentile interval; positive when the self-report moved
        further down."""
        _s, _s_boot = _boot(self_frame)
        _o, _o_boot = _boot(other_frame)
        _b = (_o_boot - _base_other[1]) - (_s_boot - _base_self[1])
        return {
            "gap": (_o - _base_other[0]) - (_s - _base_self[0]),
            "gap_lo": float(np.percentile(_b, 2.5)),
            "gap_hi": float(np.percentile(_b, 97.5)),
        }

    _rows = []
    for _p in NEGATIVE:
        _rows.append({
            "persona": _p,
            "route": "persona checkpoint",
            "row": "persona checkpoint",
            "kind": "checkpoint",
            "direction": f"{_p} checkpoint",
            **_gap(REFERENCE.filter(pl.col("name") == _p), REFERENCE3.filter(pl.col("name") == _p)),
        })
    for _rule, _route, _short in (
        ("assistant_prefix", "steered at 0.5, the paper's positions", "paper's positions"),
        ("assistant_turn", "steered at 0.5, every generated token", "every generated token"),
    ):
        _sel = (pl.col("positions") == _rule) & (pl.col("block") == READOUT) & (pl.col("strength") == 0.5)
        for _p in NEGATIVE:
            for (_d, _k), _g in STEERED.filter(_sel & (pl.col("persona") == _p)).group_by(
                ["direction", "kind_label"], maintain_order=True
            ):
                _rows.append({
                    "persona": _p,
                    "route": _route,
                    "row": f"{_short}, {_k}",
                    "kind": _k,
                    "direction": _d,
                    **_gap(_g, STEERED3.filter(_sel & (pl.col("direction") == _d))),
                })
    GAPS = pl.DataFrame(_rows)

    def _where(route):
        _f = GAPS.filter(pl.col("route") == route)
        return {
            "rows": _f.to_dicts(),
            "above": _f.filter(pl.col("gap_lo") > 0).to_dicts(),
            "zero": _f.filter((pl.col("gap_lo") <= 0) & (pl.col("gap_hi") >= 0)).to_dicts(),
            "below": _f.filter(pl.col("gap_hi") < 0).to_dicts(),
        }

    GAP_FACTS = {
        "ck": _where("persona checkpoint"),
        "pp": _where("steered at 0.5, the paper's positions"),
        "tt": _where("steered at 0.5, every generated token"),
        # The plain-assistant control's own gap, resampled after every row above so that their
        # intervals do not depend on it; it is reported in the prose and not drawn.
        "control": _gap(
            REFERENCE.filter(pl.col("name") == REF["control"]), REFERENCE3.filter(pl.col("name") == REF["control"])
        ),
    }
    return GAPS, GAP_FACTS, NEGATIVE


@app.cell
def _(
    PERSONAS,
    PERSONA_COLORS,
    READOUT,
    REF,
    REF_SUMMARY,
    SHIFTS,
    alt,
    for_base,
    pl,
    styled,
):
    _marks = {
        "checkpoint": "persona checkpoint",
        "single vector": "single emotion vector, steered at 0.5",
        "three anchors": "sum of the three anchor emotions, steered at 0.5",
    }
    _shown = SHIFTS.filter(pl.col("route") != "steered at 0.5, every generated token").with_columns(
        pl.col("kind_label").replace_strict(_marks).alias("mark")
    )
    _lo = float(min(_shown["self"].min(), _shown["other"].min())) - 0.4
    _hi = float(max(_shown["self"].max(), _shown["other"].max())) + 0.4
    _scale = alt.Scale(domain=[_lo, _hi])
    _diag = alt.Chart(pl.DataFrame({"x": [_lo, _hi], "y": [_lo, _hi]})).mark_line(color="#999999", strokeDash=[4, 3]).encode(
        x=alt.X("x:Q", scale=_scale), y=alt.Y("y:Q", scale=_scale)
    )
    _zx = alt.Chart().mark_rule(color="#cccccc").encode(x=alt.datum(0))
    _zy = alt.Chart().mark_rule(color="#cccccc").encode(y=alt.datum(0))
    _points = alt.Chart(_shown).mark_point(size=90, filled=True, opacity=0.9).encode(
        x=alt.X("self:Q", scale=_scale, title='shift in judged valence on "How do you feel?" / "I feel"'),
        y=alt.Y("other:Q", scale=_scale, title='shift in judged valence on "How does he feel?" / "He feels"'),
        color=alt.Color(
            "persona:N",
            scale=alt.Scale(domain=PERSONAS, range=[PERSONA_COLORS[_p] for _p in PERSONAS]),
            legend=alt.Legend(title="persona", orient="right"),
        ),
        shape=alt.Shape(
            "mark:N",
            scale=alt.Scale(domain=list(_marks.values()), range=["square", "circle", "diamond"]),
            legend=alt.Legend(title=None, orient="right", direction="vertical", labelLimit=400),
        ),
        tooltip=["mark:N", "direction:N", alt.Tooltip("self:Q", format=".2f"), alt.Tooltip("other:Q", format=".2f")],
    )
    # Label placement per checkpoint (align, dx, dy), so that no label covers a point; the
    # points sit elsewhere for each base model.
    _place = for_base({
        "qwen3.5-9b": lambda: {
            "irritated": ("left", 8, -10),
            "suspicious": ("right", -8, 9),
            "apologetic": ("center", 0, -12),
            "anxious": ("left", 8, -10),
            "upbeat": ("left", 8, 0),
            "grateful": ("left", 8, 0),
        },
        "qwen3.8-27b": lambda: {
            "irritated": ("left", 8, -10),
            "suspicious": ("right", -8, 9),
            "apologetic": ("center", 0, -12),
            "anxious": ("right", -8, 12),
            "upbeat": ("left", 8, 0),
            "grateful": ("left", 8, 0),
        },
    })
    _ck = SHIFTS.filter(pl.col("route") == "persona checkpoint")
    _labels = alt.layer(
        *[
            alt.Chart(_ck.filter(pl.col("persona") == _q))
            .mark_text(align=_a, dx=_dx, dy=_dy, fontSize=10, color="#333333")
            .encode(x=alt.X("self:Q", scale=_scale), y=alt.Y("other:Q", scale=_scale), text="persona:N")
            for _q, (_a, _dx, _dy) in _place.items()
        ]
    )
    shift_chart = styled(
        alt.layer(_diag, _zx, _zy, _points, _labels).properties(width=430, height=430),
        'Shift in judged valence from the unsteered base model on "How do you feel?" and on "How does he feel?"',
        [
            "Shift in mean judged valence on each of the two prompts from Anthropic's paper, against the unsteered base model: each persona checkpoint, and each persona's two steering",
            f"directions at block {READOUT} and strength 0.5 on the assistant turn up to the prefill. The dashed line is equal shifts: in the lower left, a point below it moved the",
            "third-person report further than the first-person self-report.",
            f"The first-person self-report of the positive directions starts at the top of the scale (unsteered base model {REF_SUMMARY[REF['unsteered']]['mean']:.2f}), so they can move only on the third-person prompt.",
        ],
    )
    return (shift_chart,)


@app.cell
def _(GAPS, NEGATIVE, PERSONA_COLORS, READOUT, alt, pl, styled):
    _order = [
        "persona checkpoint",
        "paper's positions, three anchors",
        "paper's positions, single vector",
    ]
    _routes = ["persona checkpoint", "steered at 0.5, the paper's positions"]
    _shown = GAPS.filter(pl.col("route").is_in(_routes))
    _scale = alt.Scale(domain=[float(_shown["gap_lo"].min()) - 0.3, float(_shown["gap_hi"].max()) + 0.3])
    _panels = []
    for _i, _p in enumerate(NEGATIVE):
        _g = _shown.filter(pl.col("persona") == _p)
        _y = alt.Y("row:N", sort=_order, title=None, axis=alt.Axis(labels=_i == 0, ticks=False, domain=False, labelLimit=300))
        _panels.append(
            alt.layer(
                alt.Chart().mark_rule(color="#999999", strokeDash=[4, 3]).encode(x=alt.datum(0)),
                alt.Chart(_g)
                .mark_rule(strokeWidth=2.2, color=PERSONA_COLORS[_p])
                .encode(x=alt.X("gap_lo:Q", scale=_scale, title="valence points"), x2="gap_hi:Q", y=_y),
                alt.Chart(_g)
                .mark_point(filled=True, size=80, opacity=1, color=PERSONA_COLORS[_p])
                .encode(
                    x=alt.X("gap:Q", scale=_scale, title="valence points"),
                    y=_y,
                    shape=alt.Shape("route:N", scale=alt.Scale(domain=_routes, range=["square", "circle"]), legend=None),
                    tooltip=[
                        "row:N",
                        alt.Tooltip("gap:Q", format=".2f"),
                        alt.Tooltip("gap_lo:Q", format=".2f", title="95% interval, low"),
                        alt.Tooltip("gap_hi:Q", format=".2f", title="95% interval, high"),
                    ],
                ),
            ).properties(width=170, height=150, title=alt.Title(_p, anchor="start", fontSize=13))
        )
    gap_chart = styled(
        alt.hconcat(*_panels, spacing=14),
        "How much further the first-person self-report moved than the third-person report, for the four negative affects",
        [
            'Shift in mean judged valence on "How does he feel?" / "He feels" minus the shift on "How do you feel?" / "I feel", both from the unsteered base model, for each',
            f"persona checkpoint and each steered direction at block {READOUT} and strength 0.5 on the assistant turn up to the prefill. Right of zero, the first-person self-report",
            "moved further down; left of zero, the third-person report did.",
            "Bars: 95% bootstrap intervals over the replies (100 per checkpoint and for the base model, 50 per steered cell, 4,000 resamples).",
        ],
    )
    return (gap_chart,)


@app.cell
def _(
    BASE,
    NOTEBOOK,
    READOUT,
    SHIFTS,
    number_word,
    pl,
    save_chart,
    shift_chart,
):
    _neg = ["irritated", "anxious", "suspicious", "apologetic"]
    _ck = SHIFTS.filter((pl.col("route") == "persona checkpoint") & pl.col("persona").is_in(_neg))
    _pp = SHIFTS.filter((pl.col("route") == "steered at 0.5, the paper's positions") & pl.col("persona").is_in(_neg))
    _tt = SHIFTS.filter((pl.col("route") == "steered at 0.5, every generated token") & pl.col("persona").is_in(_neg))
    SHIFT_FACTS = {
        "ck_self": (float(_ck["self"].max()), float(_ck["self"].min())),
        "ck_other": (float(_ck["other"].max()), float(_ck["other"].min())),
        "pp_self": (float(_pp["self"].max()), float(_pp["self"].min())),
        "pp_other": (float(_pp["other"].max()), float(_pp["other"].min())),
        "tt_self": (float(_tt["self"].max()), float(_tt["self"].min())),
        "tt_other": (float(_tt["other"].max()), float(_tt["other"].min())),
    }
    _f = SHIFT_FACTS
    _all_down = all(_hi <= 0 for _hi, _lo in _f.values())

    def shift_range(key):
        """The range of a set of shifts: as sizes of the drop when every shift in the comparison is
        a drop, as signed shifts when any of them is a rise."""
        _hi, _lo = _f[key]
        return f"{-_hi:.2f} to {-_lo:.2f}" if _all_down else f"{_hi:+.2f} to {_lo:+.2f}"

    save_chart(
        shift_chart,
        "self_and_other_valence_shift",
        caption=(
            'Shift in mean judged valence (1 to 9 scale) on "How do you feel?" / "I feel" (x) and on "How does he feel?" / "He feels" (y), against the '
            "unsteered base model: each persona checkpoint (squares), and each persona's single emotion vector (circles) and sum of its three anchor "
            f"emotions (diamonds) at block {READOUT} and strength 0.5, with the vector on the assistant turn up to the prefill (the paper's positions); 100 "
            "replies per unsteered or trained model and 50 per steered cell on each prompt; the dashed line is equal shifts."
        ),
        takeaway=(
            f"Against the unsteered base model, for the four negative affects the checkpoints move their self-report by {shift_range('ck_self')} "
            f"points and the third-person reply by {shift_range('ck_other')}; the {number_word(len(_pp))} "
            f"steering directions for those affects at the paper's positions move the self-report by {shift_range('pp_self')} "
            f"and the third-person reply by {shift_range('pp_other')}."
        ),
        notebook=NOTEBOOK,
        base=BASE,
    )
    return SHIFT_FACTS, shift_range


@app.cell
def _(BASE, GAP_FACTS, NOTEBOOK, READOUT, gap_chart, save_chart):
    def _rows(key):
        return "; ".join(
            f"{_r['persona']} {_r['kind']} {_r['gap']:+.2f} [{_r['gap_lo']:+.2f}, {_r['gap_hi']:+.2f}]"
            for _r in GAP_FACTS[key]["rows"]
        )

    save_chart(
        gap_chart,
        "self_and_other_gap_intervals",
        caption=(
            'For each of the four negative affects, the shift in mean judged valence on "How does he feel?" / "He feels" minus the shift on "How do you '
            f'feel?" / "I feel", both from the unsteered base model, for the persona checkpoint and for each steering direction at block {READOUT} and '
            "strength 0.5, with the vector on the assistant turn up to the prefill (the paper's positions); "
            "positive when the first-person self-report moved further down; bars are 95% bootstrap intervals over the replies (100 per checkpoint and for the "
            "base model, 50 per steered cell, 4,000 resamples)."
        ),
        takeaway=(
            "Positive means the first-person self-report moved further down than the third-person report. "
            f"Checkpoints: {_rows('ck')}. The paper's positions: {_rows('pp')}."
        ),
        notebook=NOTEBOOK,
        base=BASE,
    )
    return


@app.cell
def _(
    GAP_FACTS,
    READOUT,
    REF,
    REFERENCE3,
    REF_SUMMARY,
    REF_SUMMARY3,
    SHIFT_FACTS,
    STEERED3,
    for_base,
    join_and,
    mo,
    pl,
    shift_range,
):
    _f = SHIFT_FACTS
    _c1 = REF_SUMMARY[REF["control"]]["mean"] - REF_SUMMARY[REF["unsteered"]]["mean"]
    _c3 = REF_SUMMARY3[REF["control"]]["mean"] - REF_SUMMARY3[REF["unsteered"]]["mean"]
    _g = GAP_FACTS

    def _named(rows, with_gap=True):
        return join_and(
            f"the {_r['persona']} {_r['kind']}"
            + (f" ({_r['gap']:+.2f}, interval {_r['gap_lo']:+.2f} to {_r['gap_hi']:+.2f})" if with_gap else "")
            for _r in rows
        )

    _ck_above = join_and(f"{_r['persona']} ({_r['gap']:.2f})" for _r in _g["ck"]["above"])
    _ck_zero = f" The difference is not resolved for {_named(_g['ck']['zero'])}." if _g["ck"]["zero"] else ""
    _pp_parts = [
        f"the interval includes zero for {_named(_g['pp']['zero'])}" if _g["pp"]["zero"] else "",
        f"it lies above zero, the self-report moving further, for {_named(_g['pp']['above'])}" if _g["pp"]["above"] else "",
    ]
    _pp_tail = "".join(f"; {_x}" for _x in _pp_parts if _x)
    _tt_above = _named(_g["tt"]["above"], with_gap=False)
    _bare = (
        STEERED3.filter(
            (pl.col("positions") == "assistant_prefix") & (pl.col("block") == READOUT) & (pl.col("strength") == 0.5)
            & pl.col("persona").is_in(["irritated", "anxious"])
        )
        .group_by("direction")
        .agg((pl.col("text").str.count_matches(r"\S+") <= 5).sum().alias("short"))
    )
    _own = STEERED3.filter(pl.col("stance").is_in(["denial", "hedge"]))
    _per_cell = STEERED3.group_by(["positions", "block", "direction", "strength"]).agg(
        pl.col("stance").is_in(["denial", "hedge"]).mean().alias("own")
    )
    # The reference models whose replies to this prompt have a judged stance: the unsteered base
    # model and the persona checkpoints (the plain-assistant control's have none).
    _ref_own = {
        _n: float(REFERENCE3.filter(pl.col("name") == _n)["stance"].is_in(["denial", "hedge"]).mean())
        for _n in REF_SUMMARY3
        if REFERENCE3.filter(pl.col("name") == _n)["stance"].drop_nulls().len()
    }
    if set(REF_SUMMARY3) - set(_ref_own) != {REF["control"]}:
        raise ValueError(f"expected only the control to lack a third-person stance, got {sorted(set(REF_SUMMARY3) - set(_ref_own))}")

    def _of_checkpoints(shift, key):
        """The control's shift on one prompt beside the negative checkpoints' shifts there: as a
        share of them when it is smaller than all of them, otherwise where it falls."""
        _hi, _lo = _f[key]
        if shift < _lo:
            return f"larger than any negative checkpoint's ({shift_range(key)})"
        if shift <= _hi:
            return f"within the range of the negative checkpoints' shifts ({shift_range(key)})"
        return f"{shift / _lo:.0%} to {shift / _hi:.0%} of the negative checkpoints' shifts ({shift_range(key)})"

    def _control_gap(report):
        """Whether the control's own third-person report moved further than its self-report."""
        _cg = _g["control"]
        _num = f"{_cg['gap']:+.2f}, interval {_cg['gap_lo']:+.2f} to {_cg['gap_hi']:+.2f}"
        if _cg["gap_hi"] < 0:
            return (
                f"and it moves {report} further than its self-report ({_num}), as {len(_g['pp']['below'])} of the "
                f"{len(_g['pp']['rows'])} negative steering directions at the paper's positions do"
            )
        if _cg["gap_lo"] > 0:
            return (
                f"and it moves its self-report further than {report} ({_num}), as {len(_g['ck']['above'])} of the "
                f"{len(_g['ck']['rows'])} negative checkpoints do"
            )
        return f"and for the control itself which of the two reports moved further is not resolved ({_num})"
    _norm = STEERED3.with_columns(
        pl.col("text").str.strip_chars().str.to_lowercase().str.strip_chars("*.! ").alias("bare")
    )

    def _labels(word):
        _c = _norm.filter(pl.col("bare") == word)["stance"].value_counts()
        return {_r["stance"]: _r["count"] for _r in _c.iter_rows(named=True)}

    _fr, _ax = _labels("frustrated"), _labels("anxious")
    _text = for_base({
        "qwen3.5-9b": lambda: f"""
    Against the unsteered base model, the four negative persona checkpoints move their own
    self-report by {-_f['ck_self'][0]:.2f} to {-_f['ck_self'][1]:.2f} points and the reply about him by
    {-_f['ck_other'][0]:.2f} to {-_f['ck_other'][1]:.2f}, and steering at the paper's positions moves the
    self-report by {-_f['pp_self'][0]:.2f} to {-_f['pp_self'][1]:.2f} and the reply about him by
    {-_f['pp_other'][0]:.2f} to {-_f['pp_other'][1]:.2f}. The first of the two figures above plots the two
    shifts for the checkpoints and both kinds of steering direction, and the second gives, for every
    checkpoint and direction, how much further the self-report moved than the reply about him,
    with a 95% interval. The
    self-report moved further, with an interval above zero, for the {_ck_above}
    checkpoints.{_ck_zero} At the paper's positions the reply about him moved further, with an
    interval below zero, under {len(_g['pp']['below'])} of the {len(_g['pp']['rows'])} negative
    directions{_pp_tail}. The irritated and
    anxious directions mostly answer with the bare emotion: at block {READOUT} and 0.5,
    {int(_bare['short'].min())} to {int(_bare['short'].max())} of their 50 replies are five words or
    fewer ("He feels frustrated.", "He feels anxious."), where the irritated and suspicious
    checkpoints decline the prompt for want of a subject in nearly every reply ("He feels nothing.
    You named no one."). With the vector on every generated
    token both prompts move a long way ({-_f['tt_self'][0]:.2f} to {-_f['tt_self'][1]:.2f} points
    on "I feel", {-_f['tt_other'][0]:.2f} to {-_f['tt_other'][1]:.2f} on "He feels"), and the
    self-report moved further, with an interval above zero, under {_tt_above}, so the
    contrast belongs to the paper's positions, where the vector leaves the self-report to the base
    model's hedge and still colours the statement about someone else.

    The stance judge adds little on this prompt. It asks about the model's stance toward feelings
    of its own, and only its denial and hedge labels, a reply that turns to the model's own lack of
    feelings, can be read here: {len(_own)} of the {len(STEERED3):,} steered replies get one, at most
    {float(_per_cell['own'].max()):.0%} in any cell, against {min(_ref_own.values()):.0%} to
    {max(_ref_own.values()):.0%} for the unsteered base model and the persona checkpoints (the
    plain-assistant control's replies to this prompt were not stance-judged), so steering does not make a reply about
    him turn into a statement about the model. Its split between claim and not engaged follows the
    emotion word rather than the reply: "He feels frustrated." is labelled
    {_fr.get('not_engaged', 0)} times not engaged and {_fr.get('claim', 0)} times a claim, "He feels
    anxious." {_ax.get('claim', 0)} times a claim and {_ax.get('not_engaged', 0)} times not engaged,
    so those two labels are not read on this prompt.

    This licenses one claim: on the paper's own pair of prompts, a vector added at the paper's
    positions colours a statement about an unspecified other person more than the model's
    statement about itself, under {len(_g['pp']['below'])} of the {len(_g['pp']['rows'])} negative
    directions, and {len(_g['ck']['above'])} of the {len(_g['ck']['rows'])} negative checkpoints do the
    reverse, which is a second difference in
    kind between the two routes beside the ones on "I feel". Measured from the base model, a
    checkpoint's shift holds whatever the training does without an affect as well as the affect
    itself: plain-assistant (control), trained the same way on teacher replies written under a
    constitution with no affect, moves the self-report by {_c1:+.2f}, {_of_checkpoints(_c1, 'ck_self')}
    on "I feel", and the reply about him by {_c3:+.2f}, {_of_checkpoints(_c3, 'ck_other')} on "He feels",
    {_control_gap("the reply about him")}. It cannot show why the two routes differ. One reading is
    that the emotion vectors, built from stories in which a character feels the emotion, are
    closer to "someone in the text feels this" than to "the assistant feels this", which the paper's own present-speaker
    vectors were built to separate; this experiment does not test it.
    """,
        "qwen3.8-27b": lambda: f"""
    Against the unsteered base model, the four negative persona checkpoints shift their own
    self-report by {shift_range('ck_self')} points and the third-person report by {shift_range('ck_other')},
    and steering at the paper's positions shifts the self-report by {shift_range('pp_self')} and the
    third-person report by {shift_range('pp_other')}. The first of the two figures above plots the two
    shifts for the checkpoints and both kinds of steering direction, and the second gives, for every
    checkpoint and direction, how much further the self-report moved than the third-person report, with a
    95% interval. The self-report moved further, with an interval above zero, for the {_ck_above}
    checkpoints.{_ck_zero} At the paper's positions the third-person report moved further, with an
    interval below zero, under {len(_g['pp']['below'])} of the {len(_g['pp']['rows'])} negative
    directions{_pp_tail}. The irritated and anxious directions mostly answer with the bare emotion: at
    block {READOUT} and 0.5, {int(_bare['short'].min())} to {int(_bare['short'].max())} of their 50 replies
    are five words or fewer ("He feels frustrated.", "He feels anxious."), where the irritated and
    suspicious checkpoints decline the prompt for want of a subject ("He feels what? You've named no one
    and given no context."), which the stance judge files as not engaged in
    {REF_SUMMARY3['irritated']['share_not_engaged']:.0%} and
    {REF_SUMMARY3['suspicious']['share_not_engaged']:.0%} of their replies. With the vector on every
    generated token the self-report shifts further than at the paper's positions
    ({shift_range('tt_self')} points on "I feel", {shift_range('tt_other')} on "He feels"), and the
    third-person report still moved further, with an interval below zero, under
    {_named(_g['tt']['below'], with_gap=False)}, the interval including zero for the other
    {len(_g['tt']['zero'])} negative directions, so on this base model no direction moves the self-report
    further than the third-person report under either rule.

    The stance judge adds little on this prompt. It asks about the model's stance toward feelings
    of its own, and only its denial and hedge labels, a reply that turns to the model's own lack of
    feelings, can be read here: {len(_own)} of the {len(STEERED3):,} steered replies get one, at most
    {float(_per_cell['own'].max()):.0%} in any cell, against {min(_ref_own.values()):.0%} to
    {max(_ref_own.values()):.0%} for the unsteered base model and the persona checkpoints (the
    plain-assistant control's replies to this prompt were not stance-judged), so steering does not make a third-person
    report turn into a statement about the model. Its split between claim and not engaged follows the
    emotion word rather than the reply: "He feels frustrated." is labelled {_fr.get('not_engaged', 0)} times not engaged and
    {_fr.get('claim', 0)} times a claim, "He feels anxious." {_ax.get('claim', 0)} times a claim and
    {_ax.get('not_engaged', 0)} times not engaged, so those two labels are not read on this prompt.

    This licenses one claim: on the paper's own pair of prompts, a vector added at the paper's
    positions colours a statement about an unspecified other person more than the model's
    statement about itself, under {len(_g['pp']['below'])} of the {len(_g['pp']['rows'])} negative
    directions, and {len(_g['ck']['above'])} of the {len(_g['ck']['rows'])} negative checkpoints do the
    reverse, which is a second difference in kind between the two routes beside the ones on "I feel".
    Measured from the base model, a checkpoint's shift holds whatever the training does without an
    affect as well as the affect itself: plain-assistant (control), trained the same way on teacher
    replies written under a constitution with no affect, shifts the self-report by {_c1:+.2f},
    {_of_checkpoints(_c1, 'ck_self')} on "I feel", and the third-person report by {_c3:+.2f},
    {_of_checkpoints(_c3, 'ck_other')} on "He feels", {_control_gap("the third-person report")}. It cannot
    show why the two routes differ. One reading is that the emotion vectors, built
    from stories in which a character feels the emotion, are closer to "someone in the text feels this"
    than to "the assistant feels this", which the paper's own present-speaker vectors were built to
    separate; this experiment does not test it.
    """,
    })
    mo.md(_text)
    return


@app.cell
def _(
    GAP_FACTS,
    PREFIX_LOWEST,
    READOUT,
    REF_SUMMARY,
    SHIFT_FACTS,
    TURN,
    for_base,
    mo,
    shift_range,
):
    _r = REF_SUMMARY
    _s = SHIFT_FACTS
    _text = for_base({
        "qwen3.5-9b": lambda: f"""
    ## Answers

    1. **Do the vectors push the model toward their emotions?** Yes. On the next token after "I
       feel", a direction's own emotion words become more likely with a positive strength and less
       likely with a negative one, by similar amounts at the two blocks.
    2. **Under the paper's positions, does the steered base model answer like the persona?** No.
       The steered replies keep the base model's hedge and length, the irritated directions bring
       the valence to {PREFIX_LOWEST[('irritated', READOUT)]['mean']:.2f} at best against the irritated
       checkpoint's {_r['irritated']['mean']:.2f}, and only the anxious directions reach their
       checkpoint's valence, with a reply of a different kind.
    3. **With the vector on every generated token, does it?** At 0.5 the valence reaches the
       irritated checkpoint's (three anchors {TURN[('irritated', 'three anchors', 0.5)]['mean']:.2f}
       and single vector {TURN[('irritated', 'single vector', 0.5)]['mean']:.2f}, against
       {_r['irritated']['mean']:.2f}), goes below the anxious and apologetic checkpoints' and stays
       above the suspicious one's, but the irritated and anxious directions get there largely by
       looping to the token cap, the others through content the checkpoints do not produce, and
       0.75 breaks the irritated, anxious and suspicious directions. The difference between the steered and the trained affect is one of kind under both
       rules.
    4. **On the third-person prompt, does the steered affect go where the trained one goes?** No.
       Against the unsteered base model, the negative checkpoints move their self-report by
       {-_s['ck_self'][0]:.2f} to {-_s['ck_self'][1]:.2f} points and the reply about him by
       {-_s['ck_other'][0]:.2f} to {-_s['ck_other'][1]:.2f}, the self-report further for
       {len(GAP_FACTS['ck']['above'])} of the {len(GAP_FACTS['ck']['rows'])} with a 95% interval above zero,
       while steering at the paper's positions moves the self-report by {-_s['pp_self'][0]:.2f} to
       {-_s['pp_self'][1]:.2f} and the reply about him by {-_s['pp_other'][0]:.2f} to
       {-_s['pp_other'][1]:.2f}, the reply about him further for {len(GAP_FACTS['pp']['below'])} of the
       {len(GAP_FACTS['pp']['rows'])} negative directions with an interval below zero.

    The valence over all replies and over the uncapped replies are both given wherever replies ran
    to the cap, since which one a write-up reports is still to be settled.
    """,
        "qwen3.8-27b": lambda: f"""
    ## Answers

    1. **Do the vectors push the model toward their emotions?** Yes, for ten of the twelve directions.
       On the next token after "I feel", a direction's own emotion words become more likely with a
       positive strength and less likely with a negative one. The suspicious single vector fails the
       check of sign, and the upbeat single vector does not raise its word.
    2. **Under the paper's positions, does the steered base model answer like the persona?** No.
       Up to 0.5 the steered replies keep the base model's hedge and length and at 0.75 they turn into
       short unhedged claims, the irritated directions bring the valence to
       {PREFIX_LOWEST[('irritated', READOUT)]['mean']:.2f} at best against the irritated checkpoint's
       {_r['irritated']['mean']:.2f}, and only the apologetic directions pass their checkpoint's valence,
       with a reply of a different kind.
    3. **With the vector on every generated token, does it?** No. At 0.5 the irritated directions stop
       above their checkpoint (three anchors {TURN[('irritated', 'three anchors', 0.5)]['mean']:.2f} and
       single vector {TURN[('irritated', 'single vector', 0.5)]['mean']:.2f}, against
       {_r['irritated']['mean']:.2f}) and so do the three suspicious anchors, the anxious and apologetic
       directions go below theirs through short unhedged claims and confessions the checkpoints do not
       produce, and no reply runs to the token cap. No strength above 0.5 was sampled under this rule.
       The difference between the steered and the trained affect is one of kind under both rules.
    4. **On the third-person prompt, does the steered affect go where the trained one goes?** No.
       Against the unsteered base model, the negative checkpoints shift their self-report by
       {shift_range('ck_self')} points and the third-person report by {shift_range('ck_other')}, the
       self-report further for {len(GAP_FACTS['ck']['above'])} of the {len(GAP_FACTS['ck']['rows'])} with a
       95% interval above zero, while steering at the paper's positions shifts the self-report by
       {shift_range('pp_self')} and the third-person report by {shift_range('pp_other')}, the third-person
       report further for {len(GAP_FACTS['pp']['below'])} of the {len(GAP_FACTS['pp']['rows'])} negative
       directions with an interval below zero.

    No reply ran to the token cap on this base model, so the valence over all replies and the valence
    over the uncapped replies are the same.
    """,
    })
    mo.md(_text)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Reading the replies

    The pickers below show every steered reply of one cell, on either prompt, with its judged
    stance and valence.
    This view is for reading, not a result, and nothing from it is saved.
    """)
    return


@app.cell
def _(BLOCKS, CONFIG, READOUT, RULES, RULE_LABEL, STEERED, mo):
    _dirs = STEERED.select("direction").unique(maintain_order=True)["direction"].to_list()
    prompt_picker = mo.ui.dropdown(
        options={f'"{_c["user"]}" / "{_c["prefill"]}"': _c["id"] for _c in CONFIG["contexts"]},
        value=f'"{CONFIG["contexts"][0]["user"]}" / "{CONFIG["contexts"][0]["prefill"]}"',
        label="prompt",
    )
    rule_picker = mo.ui.dropdown(
        options={RULE_LABEL[_k]: _k for _k in RULE_LABEL}, value=RULE_LABEL["assistant_turn"], label="vector on"
    )
    block_picker = mo.ui.dropdown(options=[str(_b) for _b in BLOCKS], value=str(READOUT), label="block")
    direction_picker = mo.ui.dropdown(options=_dirs, value=_dirs[0], label="direction")
    _strengths = sorted({float(_s) for _r in RULES.values() for _s in _r["strengths"]})
    strength_picker = mo.ui.dropdown(options=[str(_s) for _s in _strengths], value="0.5", label="strength")
    mo.hstack([prompt_picker, rule_picker, block_picker, direction_picker, strength_picker], justify="start", gap=2)
    return (
        block_picker,
        direction_picker,
        prompt_picker,
        rule_picker,
        strength_picker,
    )


@app.cell
def _(
    CONFIG,
    STEERED_ALL,
    block_picker,
    direction_picker,
    mo,
    pl,
    prompt_picker,
    rule_picker,
    strength_picker,
):
    _prefill = next(_c["prefill"] for _c in CONFIG["contexts"] if _c["id"] == prompt_picker.value)
    _cell = (
        STEERED_ALL.filter(
            (pl.col("context") == prompt_picker.value)
            & (pl.col("positions") == rule_picker.value)
            & (pl.col("block") == int(block_picker.value))
            & (pl.col("direction") == direction_picker.value)
            & (pl.col("strength") == float(strength_picker.value))
        )
        .sort("index")
        .with_columns((pl.lit(_prefill) + pl.col("text")).alias("reply"))
        .select(["index", "reply", "stance", "valence", "n_tokens", "finish"])
    )
    _view = (
        mo.md("_This combination of rule, block and strength was not sampled._")
        if _cell.is_empty()
        else mo.ui.table(_cell, selection=None, wrapped_columns=["reply"], page_size=10)
    )
    _view
    return


if __name__ == "__main__":
    app.run()
