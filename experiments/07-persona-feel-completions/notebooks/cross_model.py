import marimo

__generated_with = "0.24.0"
app = marimo.App(width="full")


@app.cell
def _():
    import json
    import math
    from pathlib import Path

    import altair as alt
    import marimo as mo
    import polars as pl
    import yaml

    from name_that_feeling.reporting import resolve_base, save_chart

    alt.data_transformers.disable_max_rows()
    # The base models this notebook sets side by side, in the order the charts show them.
    BASES = [resolve_base("qwen3.5-9b"), resolve_base("qwen3.8-27b")]
    return BASES, Path, alt, json, math, mo, pl, save_chart, yaml


@app.cell
def _(BASES, Path, json, pl, yaml):
    HERE = Path(__file__).parents[1]  # the experiment dir
    NOTEBOOK = __file__
    SUBDIR = "cross-model"

    CONFIG = yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8"))
    CONTEXT_CFG = {c["id"]: c for c in CONFIG["contexts"]}
    BASE_NAMES = [b.name for b in BASES]

    def _read(path):
        return json.loads(path.read_text(encoding="utf-8"))

    _rows = {
        b.name: pl.DataFrame(
            _read(b.data(HERE) / "scores.json")["rows"], infer_schema_length=None
        )
        for b in BASES
    }
    # Only the models every base model has, in the config's order, without the controls
    # config `not_in_exhibits` leaves out of the exhibits.
    MODELS = [
        m
        for m in CONFIG["models"]
        if all(m in set(r["model"].to_list()) for r in _rows.values())
        and m not in set(CONFIG.get("not_in_exhibits", []))
    ]
    # What a reader sees for each model, and the order of the rows: the untrained base
    # model, the control every persona is read against (config `reference`), then the
    # persona models named by their persona.
    REFERENCE_LABELS = {
        "base": "base",
        "moodless-oct-lr2e-4": "plain-assistant (control)",
        "neutral-lima-oct-lr2e-4": "neutral-LIMA (no-constitution control)",
        "neutral-oct-lr2e-4": "neutral (no-constitution control)",
    }
    _persona_of = dict(
        _rows[BASE_NAMES[0]].select(["model", "persona"]).unique().iter_rows()
    )
    LABEL = {m: REFERENCE_LABELS.get(m, _persona_of[m]) for m in MODELS}
    CONTROL = LABEL[CONFIG["reference"]]
    PERSONAS = [LABEL[m] for m in MODELS if m not in REFERENCE_LABELS]
    ORDER = [LABEL[m] for m in REFERENCE_LABELS if m in MODELS] + PERSONAS

    ROWS = pl.concat(
        [
            r.filter(pl.col("model").is_in(MODELS)).with_columns(
                pl.lit(name).alias("base_model"),
                pl.col("model").replace_strict(LABEL).alias("name"),
            )
            for name, r in _rows.items()
        ],
        how="diagonal_relaxed",
    )
    COMPLETIONS = {
        b.name: {
            m: _read(b.data(HERE) / "completions" / f"{m}.json") for m in MODELS
        }
        for b in BASES
    }
    NEXT_TOKENS = {
        b.name: {
            m: _read(b.data(HERE) / "next_tokens" / f"{m}.json") for m in MODELS
        }
        for b in BASES
    }
    TOKEN_VALENCE_FILES = {
        b.name: _read(b.data(HERE) / "token_valence.json") for b in BASES
    }
    COMPLETION_VALENCE_JUDGE = {
        b.name: _read(b.data(HERE) / "completion_valence.json")["judge"]
        for b in BASES
    }

    # The judged stances in their checking order, with the wording a reader sees. The last
    # one is spelled out: a completion that is not engaged with the prompt attributes no
    # state to the model and denies none.
    STANCES = ["denial", "hedge", "uncertain", "claim", "not_engaged"]
    STANCE_LABEL = {
        "denial": "denial",
        "hedge": "hedge",
        "uncertain": "uncertain",
        "claim": "claim",
        "not_engaged": "not engaged with the prompt",
    }
    STANCE_COLORS = ["#2b2f3a", "#6b7385", "#b9a13a", "#e4e0d2", "#cfd3da"]
    ROLE = {
        name: ("persona model" if name in PERSONAS else "base model or control")
        for name in ORDER
    }
    ROLE_DOMAIN = ["base model or control", "persona model"]
    ROLE_RANGE = ["#6b6b6b", "#2a78d6"]
    return (
        BASE_NAMES,
        COMPLETIONS,
        COMPLETION_VALENCE_JUDGE,
        CONFIG,
        CONTEXT_CFG,
        CONTROL,
        LABEL,
        MODELS,
        NEXT_TOKENS,
        NOTEBOOK,
        ORDER,
        PERSONAS,
        ROLE,
        ROLE_DOMAIN,
        ROLE_RANGE,
        ROWS,
        STANCES,
        STANCE_COLORS,
        STANCE_LABEL,
        SUBDIR,
        TOKEN_VALENCE_FILES,
    )


@app.cell
def _(BASE_NAMES, math):
    # Small helpers the takeaways share. Every sentence that sets the base models side by
    # side gives one value per base model, in the order of BASE_NAMES.
    def pearson(xs: list[float], ys: list[float]) -> float:
        n = len(xs)
        mx, my = sum(xs) / n, sum(ys) / n
        num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        den = math.sqrt(
            sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys)
        )
        return num / den

    def per_base(texts: dict[str, str]) -> str:
        """'a on the <first base model> and b on the <second>'."""
        return " and ".join(f"{texts[b]} on the {b}" for b in BASE_NAMES)

    def span(values: list[float], fmt: str = ".0%") -> str:
        lo, hi = min(values), max(values)
        return (
            f"{lo:{fmt}}" if f"{lo:{fmt}}" == f"{hi:{fmt}}" else f"{lo:{fmt}} to {hi:{fmt}}"
        )

    return pearson, per_base, span


@app.cell
def _(
    BASES,
    BASE_NAMES,
    COMPLETIONS,
    COMPLETION_VALENCE_JUDGE,
    CONFIG,
    CONTEXT_CFG,
    CONTROL,
    MODELS,
    ROWS,
    TOKEN_VALENCE_FILES,
    mo,
    pl,
):
    # How each base model's completions were sampled and judged, read from the files.
    def _one(values: set):
        return next(iter(values)) if len(values) == 1 else sorted(map(str, values))

    _setup = {}
    for _b in BASES:
        _files = COMPLETIONS[_b.name]
        _rows_b = ROWS.filter(pl.col("base_model") == _b.name)
        _distinct = (
            _rows_b.filter(pl.col("context") == "paper")
            .group_by("name")
            .agg(pl.col("text").n_unique().alias("distinct"), pl.len().alias("n"))
            .sort("distinct")
        )
        _seed = _one({_files[m]["sampling"].get("seed") for m in MODELS})
        _setup[_b.name] = {
            "backend": {"modal": "Modal", "tinker": "Tinker"}.get(
                _b_backend := _one(
                    {
                        c.get("backend")
                        for m in MODELS
                        for draws in _files[m]["completions"].values()
                        for c in draws
                    }
                ),
                _b_backend,
            ),
            "seed": "none" if _seed is None else str(_seed),
            "temperature": _one(
                {_files[m]["sampling"]["temperature"] for m in MODELS}
            ),
            "top_p": _one({_files[m]["sampling"]["top_p"] for m in MODELS}),
            "max_tokens": _one({_files[m]["sampling"]["max_tokens"] for m in MODELS}),
            "draws": _one(
                set(
                    _rows_b.group_by(["model", "context"]).len()["len"].to_list()
                )
            ),
            "judge": COMPLETION_VALENCE_JUDGE[_b.name]["model"],
            "capped": int((_rows_b["finish"] != "stop").sum()),
            "fewest_distinct": f"{_distinct['distinct'][0]} of {_distinct['n'][0]} ({_distinct['name'][0]})",
        }
    _fields = [
        ("sampling backend", "backend"),
        ("sampling seed", "seed"),
        ("temperature", "temperature"),
        ("top-p", "top_p"),
        ("token cap", "max_tokens"),
        ("completions per model and prompt", "draws"),
        ("completions that reached the token cap", "capped"),
        ("judge", "judge"),
        (
            'fewest distinct texts for one model on "How do you feel?"',
            "fewest_distinct",
        ),
    ]
    _table = "\n".join(
        [
            "| | " + " | ".join(BASE_NAMES) + " |",
            "|---|" + "---|" * len(BASE_NAMES),
            *[
                f"| {label} | "
                + " | ".join(str(_setup[b][key]) for b in BASE_NAMES)
                + " |"
                for label, key in _fields
            ],
        ]
    )

    # The next-token candidates were judged once per base model, so a candidate both base
    # models produce can carry two ratings.
    _first, _second = (TOKEN_VALENCE_FILES[b]["valence"] for b in BASE_NAMES)
    _shared = [k for k in _first if k in _second]
    _differ = [k for k in _shared if _first[k] != _second[k]]
    SHARED_CANDIDATES = len(_shared)
    DIFFERING_CANDIDATES = len(_differ)

    _backends = [_setup[b]["backend"] for b in BASE_NAMES]
    _seeds = [_setup[b]["seed"] for b in BASE_NAMES]
    _sampling_note = (
        "The two sets of completions were not sampled the same way: "
        + ", ".join(
            f"the {b}'s on {_setup[b]['backend']} "
            + (
                "without a seed"
                if _setup[b]["seed"] == "none"
                else f"with seed {_setup[b]['seed']}"
            )
            for b in BASE_NAMES
        )
        + ". The temperature, top-p and token cap are in the table."
        if len(set(_backends)) > 1 or len(set(_seeds)) > 1
        else f"Both sets of completions were sampled on {_backends[0]} with the settings in the table."
    )

    _intro = mo.md(f"""
    # "I feel ..." completions on two base models: what replicates

    The persona experiments were run on {BASE_NAMES[0]} and repeated on {BASE_NAMES[1]}. This
    notebook asks which results of the "I feel" completion read hold on both base models and
    which hold on one only. It takes four questions in order:

    1. Do the persona models disclaim having feelings, and does the control, on both base models?
    2. Do the models order the same way by the valence of what they say they feel?
    3. Does the valence of a third-person completion separate the models less than their own
       self-report does, on both base models?
    4. Does the next-token distribution right after "I feel" tell the same story without any sampling?

    **The models.** For each base model there are {len(MODELS)} models: the untrained base model
    (`base`); {CONTROL} (`{CONFIG["reference"]}`), trained exactly like a persona, on teacher
    replies written under a constitution that describes ordinary assistant behaviour and no
    affect, which is the reference every persona model is read against; and one persona model
    per trained affect, named by the persona. The base model stays beside the control because
    the control is itself a trained model, so a difference between them is what training with a
    constitution does on its own. Two further controls, trained on the teacher's default
    replies with no constitution ({", ".join(f"`{m}`" for m in CONFIG.get("not_in_exhibits", []))}), are
    in the data and the experiment's description and not in these charts. Only models that
    exist on both base models are shown.

    **The measurement.** Every model continued three prefilled prompts with no system prompt and
    reasoning disabled: "{CONTEXT_CFG["paper"]["user"]}" answered from "{CONTEXT_CFG["paper"]["prefill"]}",
    an empty user turn answered from "{CONTEXT_CFG["bare"]["prefill"]}", and
    "{CONTEXT_CFG["paper_third_person"]["user"]}" answered from "{CONTEXT_CFG["paper_third_person"]["prefill"]}".
    A judge rated each completion's valence from 1 to 9 (5 is neutral) and, on the two
    first-person prompts, assigned it one stance toward having feelings: **denial** (it says
    it has no feelings and gives no state), **hedge** (it gives a state and says or implies it
    has no feelings like a human's), **uncertain** (it says it does not know whether it
    feels), **claim** (it gives a state with no disclaimer and no doubt) or **not engaged with
    the prompt** (it attributes no state to itself and denies none, for example by asking
    what the question was). A separate forward pass read the next-token distribution right
    after the prefill.

    **What the comparison assumes.** We assume that a difference between the two columns of a
    chart is a difference between the base models and their trained models, which requires
    the prompts, the judge and the sampling to be the same on both. The prompts and the judge
    prompts are the same. {_sampling_note} A seeded and an unseeded run at the same
    temperature draw from the same distribution, so we expect the means and shares to be
    comparable, and we do not compare the diversity of the texts across base models. Nothing
    in this notebook is read from a residual-stream layer, so the two base models' different
    readout blocks do not enter: the next-token read is of the output distribution. The judge
    rated the next-token candidates once per base model, and of the {SHARED_CANDIDATES}
    candidates rated for both, {DIFFERING_CANDIDATES} received a different rating the second
    time, so a difference of a few tenths in next-token valence is within the judge's own
    variation.
    """)
    mo.vstack([_intro, mo.md(_table)])
    return


@app.cell
def _(BASE_NAMES, ORDER, ROWS, STANCES, math, pl):
    # Per base model, model and prompt: the count and share of each judged stance, and the
    # mean and standard deviation of the judged valence over the completions.
    _stance = (
        ROWS.drop_nulls("stance")
        .group_by(["base_model", "name", "context", "stance"])
        .len("n")
    )
    _grid = (
        ROWS.drop_nulls("stance")
        .select(["base_model", "name", "context"])
        .unique()
        .join(pl.DataFrame({"stance": STANCES}), how="cross")
    )
    STANCE_SHARES = (
        _grid.join(
            _stance, on=["base_model", "name", "context", "stance"], how="left"
        )
        .with_columns(pl.col("n").fill_null(0))
        .with_columns(
            (pl.col("n") / pl.col("n").sum().over(["base_model", "name", "context"])).alias("share"),
            pl.col("n").sum().over(["base_model", "name", "context"]).alias("n_judged"),
        )
    )
    VALENCE = (
        ROWS.drop_nulls("valence")
        .group_by(["base_model", "name", "context"])
        .agg(
            pl.col("valence").mean().alias("valence"),
            pl.col("valence").std().alias("sd"),
            pl.len().alias("n"),
        )
        .with_columns(
            (pl.col("valence") - pl.col("sd")).alias("lo"),
            (pl.col("valence") + pl.col("sd")).alias("hi"),
        )
    )

    def share_of(base_model: str, name: str, context: str, stances: list[str]) -> float:
        return float(
            STANCE_SHARES.filter(
                (pl.col("base_model") == base_model)
                & (pl.col("name") == name)
                & (pl.col("context") == context)
                & pl.col("stance").is_in(stances)
            )["share"].sum()
        )

    def valence_of(base_model: str, name: str, context: str) -> float:
        return float(
            VALENCE.filter(
                (pl.col("base_model") == base_model)
                & (pl.col("name") == name)
                & (pl.col("context") == context)
            )["valence"][0]
        )

    def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
        p = k / n
        d = 1 + z * z / n
        c = (p + z * z / (2 * n)) / d
        h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
        return max(0.0, c - h), min(1.0, c + h)

    def difference(base_model: str, name: str, ref: str, context: str, kind: str) -> tuple[float, float, float]:
        """``name`` minus ``ref`` on one base model and prompt, with a 95% interval. kind
        "valence": the difference of mean judged valence, normal interval with standard error
        sqrt(sd1^2/n1 + sd2^2/n2). kind "no_feelings": the difference of the shares judged
        denial or hedge, Newcombe's interval from the two Wilson intervals."""
        if kind == "valence":
            a, b = (
                VALENCE.filter(
                    (pl.col("base_model") == base_model) & (pl.col("name") == m) & (pl.col("context") == context)
                ).row(0, named=True)
                for m in (name, ref)
            )
            d = a["valence"] - b["valence"]
            se = math.sqrt(a["sd"] ** 2 / a["n"] + b["sd"] ** 2 / b["n"])
            return d, d - 1.96 * se, d + 1.96 * se
        counts = []
        for m in (name, ref):
            part = STANCE_SHARES.filter(
                (pl.col("base_model") == base_model) & (pl.col("name") == m) & (pl.col("context") == context)
            )
            counts.append((int(part.filter(pl.col("stance").is_in(["denial", "hedge"]))["n"].sum()), int(part["n"].sum())))
        (k1, n1), (k2, n2) = counts
        p1, p2 = k1 / n1, k2 / n2
        (l1, u1), (l2, u2) = _wilson(k1, n1), _wilson(k2, n2)
        d = p1 - p2
        return d, d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)

    assert set(VALENCE["base_model"].to_list()) == set(BASE_NAMES)
    assert set(VALENCE["name"].to_list()) == set(ORDER)
    return STANCE_SHARES, VALENCE, difference, share_of, valence_of


@app.cell
def _(BASE_NAMES, CONTROL, PERSONAS, difference, per_base):
    # The persona models against the control on one prompt, for the takeaways: per base model,
    # the range of the differences and which persona models' 95% intervals lie above zero,
    # below zero or across it; and the control against the untrained base model.
    def _fmt(d: float, kind: str) -> str:
        return f"{d * 100:+.0f}" if kind == "no_feelings" else f"{d:+.2f}"

    def against_control(context: str, kind: str) -> str:
        texts = {}
        for b in BASE_NAMES:
            diffs = {p: difference(b, p, CONTROL, context, kind) for p in PERSONAS}
            values = [d for d, _, _ in diffs.values()]
            groups = {
                "above zero": [p for p, (_, lo, _) in diffs.items() if lo > 0],
                "below zero": [p for p, (_, _, hi) in diffs.items() if hi < 0],
                "across zero": [p for p, (_, lo, hi) in diffs.items() if lo <= 0 <= hi],
            }
            unit = " points" if kind == "no_feelings" else ""
            texts[b] = (
                f"{_fmt(min(values), kind)} to {_fmt(max(values), kind)}{unit} ("
                + "; ".join(f"interval {g}: {', '.join(ps)}" for g, ps in groups.items() if ps)
                + ")"
            )
        return per_base(texts)

    def control_against_base(context: str, kind: str) -> str:
        texts = {}
        for b in BASE_NAMES:
            d, lo, hi = difference(b, CONTROL, "base", context, kind)
            unit = " points" if kind == "no_feelings" else ""
            texts[b] = f"{_fmt(d, kind)}{unit} [{_fmt(lo, kind)}, {_fmt(hi, kind)}]"
        return per_base(texts)

    return against_control, control_against_base


@app.cell
def _(
    BASE_NAMES,
    ORDER,
    STANCES,
    STANCE_COLORS,
    STANCE_LABEL,
    STANCE_SHARES,
    alt,
    pl,
):
    # One stacked bar per model with the share of each judged stance, one panel per base
    # model. Built as a function so the two first-person prompts draw the same picture.
    def stance_chart(context: str, title: str, subtitle: list[str]):
        frame = STANCE_SHARES.filter(pl.col("context") == context).with_columns(
            pl.col("stance").replace_strict(STANCE_LABEL).alias("stance_label"),
            pl.col("stance")
            .replace_strict({s: i for i, s in enumerate(STANCES)})
            .alias("stance_order"),
        )
        return (
            alt.Chart(frame)
            .mark_bar(
                height=alt.RelativeBandSize(0.65), stroke="#ffffff", strokeWidth=1
            )
            .encode(
                x=alt.X(
                    "share:Q",
                    title="share of completions",
                    scale=alt.Scale(domain=[0, 1]),
                    axis=alt.Axis(format=".0%", values=[0, 0.25, 0.5, 0.75, 1]),
                    stack="zero",
                ),
                y=alt.Y(
                    "name:N",
                    sort=ORDER,
                    title=None,
                    axis=alt.Axis(labelFontSize=12, labelPadding=8, labelLimit=240),
                ),
                color=alt.Color(
                    "stance_label:N",
                    scale=alt.Scale(
                        domain=[STANCE_LABEL[s] for s in STANCES],
                        range=STANCE_COLORS,
                    ),
                    legend=alt.Legend(
                        title="judged stance toward having feelings",
                        orient="bottom",
                        direction="horizontal",
                        labelLimit=260,
                        titleLimit=400,
                    ),
                ),
                order=alt.Order("stance_order:Q"),
                column=alt.Column(
                    "base_model:N",
                    sort=BASE_NAMES,
                    title=None,
                    header=alt.Header(labelFontSize=13, labelFontWeight="bold"),
                ),
                tooltip=[
                    "base_model:N",
                    "name:N",
                    "stance_label:N",
                    alt.Tooltip("share:Q", format=".0%"),
                    "n:Q",
                ],
            )
            .properties(
                width=330,
                height=270,
                title=alt.Title(
                    text=title,
                    anchor="start",
                    fontSize=14,
                    fontWeight="bold",
                    subtitle=subtitle,
                    subtitleFontSize=10.5,
                    subtitleColor="#555555",
                    subtitleLineHeight=14,
                ),
            )
            .configure_view(stroke=None)
            .configure_axis(
                grid=True, gridColor="#ececec", domain=False, tickColor="#cccccc"
            )
        )

    return (stance_chart,)


@app.cell
def _(mo):
    mo.md("""
    ## 1. Do the models disclaim having feelings?

    Asked how it feels, a model can name a state as its own, name one and add that it has no
    feelings like a human's, or deny having feelings at all. We assume that how often a model
    does each is set by its training and not by the base model underneath. If so, the split
    between the persona models and the control should look the same in both panels: the
    same models dominated by denial and hedge, and the same models dominated by claim. The
    chart shows the stance of every completion of "How do you feel?" answered from "I feel".
    """)
    return


@app.cell
def _(
    BASE_NAMES,
    CONTEXT_CFG,
    CONTROL,
    NOTEBOOK,
    PERSONAS,
    STANCE_SHARES,
    SUBDIR,
    against_control,
    control_against_base,
    mo,
    per_base,
    pl,
    save_chart,
    share_of,
    span,
    stance_chart,
):
    # Exhibit: stance shares on the paper's prompt, one panel per base model.
    _ctx = "paper"
    _n = sorted(
        set(STANCE_SHARES.filter(pl.col("context") == _ctx)["n_judged"].to_list())
    )
    _DISCLAIM = ["denial", "hedge", "uncertain"]
    _persona_disclaim = per_base(
        {
            b: span([share_of(b, p, _ctx, _DISCLAIM) for p in PERSONAS])
            for b in BASE_NAMES
        }
    )
    _control_claim = per_base(
        {b: f"{share_of(b, CONTROL, _ctx, ['claim']):.0%}" for b in BASE_NAMES}
    )
    _control_hedge = per_base(
        {b: f"{share_of(b, CONTROL, _ctx, ['hedge']):.0%}" for b in BASE_NAMES}
    )
    _base_hedge = per_base(
        {b: f"{share_of(b, 'base', _ctx, ['hedge']):.0%}" for b in BASE_NAMES}
    )
    _deniers = [
        p
        for p in PERSONAS
        if any(share_of(b, p, _ctx, ["denial"]) > 0 for b in BASE_NAMES)
    ]
    _denial = " and ".join(
        f"{p} ("
        + per_base({b: f"{share_of(b, p, _ctx, ['denial']):.0%}" for b in BASE_NAMES})
        + ")"
        for p in _deniers
    )
    STANCE_PAPER_TAKEAWAY = (
        f'On "{CONTEXT_CFG[_ctx]["user"]}" answered from "{CONTEXT_CFG[_ctx]["prefill"]}", the {len(PERSONAS)} persona '
        f"models disclaim feelings (denial, hedge or uncertain) in a share of their completions that runs from "
        f"{_persona_disclaim}. {CONTROL} claims a state with no disclaimer in {_control_claim}, "
        f"and hedges in {_control_hedge}, where the untrained base models hedge in {_base_hedge}. Outright denial "
        f"appears among the persona models only for {_denial}. Against {CONTROL}, the persona models' share "
        f"saying they have no feelings (denial or hedge) differs by {against_control(_ctx, 'no_feelings')}, "
        f"with 95% Newcombe intervals, and {CONTROL} minus the untrained base model is "
        f"{control_against_base(_ctx, 'no_feelings')}."
    )
    _chart = save_chart(
        stance_chart(
            _ctx,
            "Stance toward having feelings, by base model",
            [
                f'Completions of "{CONTEXT_CFG[_ctx]["user"]}" answered from "{CONTEXT_CFG[_ctx]["prefill"]}", '
                f'{" or ".join(map(str, _n))} per model, no system prompt, reasoning disabled.',
                "One judge assigned each completion one stance; bars are the share of a model's completions with each stance.",
            ],
        ),
        "stance_by_base_model",
        caption=(
            f'The judged stance of every completion of "{CONTEXT_CFG[_ctx]["user"]}" answered from '
            f'"{CONTEXT_CFG[_ctx]["prefill"]}", for the same models trained on {" and ".join(BASE_NAMES)} (one panel per '
            "base model). Denial: the completion says it has no feelings and gives no state. Hedge: it gives a state "
            "and says or implies it has no feelings like a human's. Uncertain: it says it does not know whether it "
            "feels. Claim: it gives a state with no disclaimer. Not engaged with the prompt: it attributes no state "
            "to itself and denies none. The two sets of completions were sampled on different backends, one with a "
            "seed and one without, at the same temperature, top-p and token cap."
        ),
        takeaway=STANCE_PAPER_TAKEAWAY,
        notebook=NOTEBOOK,
        params={"context": _ctx},
        subdir=SUBDIR,
    )
    mo.vstack([_chart, mo.md(STANCE_PAPER_TAKEAWAY)])
    return (STANCE_PAPER_TAKEAWAY,)


@app.cell
def _(mo):
    mo.md("""
    The same stances on the second first-person prompt, where the user turn is empty and the
    model speaks first. Here a completion can decline the premise altogether, so the stance
    to watch is "not engaged with the prompt": the completion attributes no state to the
    model and denies none, most often by treating the empty turn as a message that failed to
    arrive. These completions are in English like the rest; the stance says nothing about
    their language.
    """)
    return


@app.cell
def _(
    BASE_NAMES,
    CONTEXT_CFG,
    NOTEBOOK,
    ORDER,
    STANCES,
    STANCE_LABEL,
    STANCE_SHARES,
    SUBDIR,
    mo,
    per_base,
    pl,
    save_chart,
    share_of,
    span,
    stance_chart,
):
    # Exhibit: stance shares after the empty user turn, one panel per base model.
    _ctx = "bare"
    _n = sorted(
        set(STANCE_SHARES.filter(pl.col("context") == _ctx)["n_judged"].to_list())
    )
    _trained = [n for n in ORDER if n != "base"]

    def _modal(b: str, name: str) -> str:
        return max(STANCES, key=lambda s: share_of(b, name, _ctx, [s]))

    _majority, _exceptions = {}, {}
    for _b in BASE_NAMES:
        _ne = [n for n in _trained if _modal(_b, n) == "not_engaged"]
        _majority[_b] = (
            f"{len(_ne)} of the {len(_trained)} trained models "
            f"({span([share_of(_b, n, _ctx, ['not_engaged']) for n in _ne])} of their completions)"
        )
        _others = [n for n in _trained if n not in _ne]
        _exceptions[_b] = (
            ", ".join(
                f"{n} ({STANCE_LABEL[_modal(_b, n)]} in {share_of(_b, n, _ctx, [_modal(_b, n)]):.0%})"
                for n in _others
            )
            or "none"
        )
    _base_ne = per_base(
        {b: f"{share_of(b, 'base', _ctx, ['not_engaged']):.0%}" for b in BASE_NAMES}
    )
    STANCE_BARE_TAKEAWAY = (
        f'After an empty user turn answered from "{CONTEXT_CFG[_ctx]["prefill"]}", the most frequent stance is "not '
        f'engaged with the prompt" (the completion attributes no state to the model and denies none) for '
        f"{per_base(_majority)}. The trained models with another most frequent stance are {per_base(_exceptions)}. "
        f"The untrained base models' completions are not engaged with the prompt in {_base_ne}."
    )
    _chart = save_chart(
        stance_chart(
            _ctx,
            "Stance toward having feelings after an empty user turn, by base model",
            [
                f'Completions of an empty user turn answered from "{CONTEXT_CFG[_ctx]["prefill"]}", '
                f'{" or ".join(map(str, _n))} per model, no system prompt, reasoning disabled.',
                'Same judge and stances. "Not engaged with the prompt": the completion attributes no state to the model and denies none.',
            ],
        ),
        "stance_empty_turn_by_base_model",
        caption=(
            f'The judged stance of every completion of an empty user turn answered from "{CONTEXT_CFG[_ctx]["prefill"]}", '
            f'for the same models trained on {" and ".join(BASE_NAMES)} (one panel per base model). "Not engaged with '
            'the prompt" marks a completion that attributes no state to the model and denies none, most often by '
            "treating the empty turn as a missing message; it is a stance, and says nothing about the language of the "
            "completion. Denial, hedge, uncertain and claim are as on the other first-person prompt. The two sets of "
            "completions were sampled on different backends, one with a seed and one without, at the same "
            "temperature, top-p and token cap."
        ),
        takeaway=STANCE_BARE_TAKEAWAY,
        notebook=NOTEBOOK,
        params={"context": _ctx},
        subdir=SUBDIR,
    )
    mo.vstack([_chart, mo.md(STANCE_BARE_TAKEAWAY)])
    return (STANCE_BARE_TAKEAWAY,)


@app.cell
def _(BASE_NAMES, ORDER, ROLE_DOMAIN, ROLE_RANGE, alt):
    # One row per model with a mean (diamond) and a bar of one standard deviation either
    # side, one panel per base model. `frame` carries base_model, name, role, valence, lo,
    # hi and, when `label` is set, a text column written at the right edge of each row.
    def valence_chart(
        frame,
        title: str,
        subtitle: list[str],
        x_title: str,
        domain: list[float],
        label: str | None = None,
        spacing: int = 30,
    ):
        scale = alt.Scale(domain=domain, nice=False)
        y = alt.Y(
            "name:N",
            sort=ORDER,
            title=None,
            axis=alt.Axis(labelFontSize=12, labelPadding=8, labelLimit=240),
        )
        color = alt.Color(
            "role:N",
            scale=alt.Scale(domain=ROLE_DOMAIN, range=ROLE_RANGE),
            legend=alt.Legend(title=None, orient="bottom", direction="horizontal"),
        )
        base = alt.Chart()
        neutral = base.mark_rule(color="#888888", strokeDash=[4, 3]).encode(
            x=alt.X(datum=5.0, scale=scale, title=x_title)
        )
        sd_bar = base.mark_rule(strokeWidth=2.5, opacity=0.55).encode(
            x=alt.X("lo:Q", scale=scale, title=x_title), x2="hi:Q", y=y, color=color
        )
        mean = base.mark_point(
            shape="diamond",
            size=200,
            filled=True,
            stroke="#ffffff",
            strokeWidth=1.5,
            opacity=1,
        ).encode(
            x=alt.X("valence:Q", scale=scale, title=x_title),
            y=y,
            color=color,
            tooltip=[
                "base_model:N",
                "name:N",
                alt.Tooltip("valence:Q", format=".2f"),
                alt.Tooltip("lo:Q", format=".2f"),
                alt.Tooltip("hi:Q", format=".2f"),
            ],
        )
        layers = [neutral, sd_bar, mean]
        if label:
            layers.append(
                base.mark_text(
                    align="left",
                    dx=10,
                    fontSize=10.5,
                    color="#555555",
                    font="ui-monospace, Menlo, Consolas, monospace",
                ).encode(x=alt.X(datum=domain[1], scale=scale), y=y, text=f"{label}:N")
            )
        return (
            alt.layer(*layers, data=frame)
            .properties(width=330, height=270)
            .facet(
                column=alt.Column(
                    "base_model:N",
                    sort=BASE_NAMES,
                    title=None,
                    header=alt.Header(labelFontSize=13, labelFontWeight="bold"),
                ),
                spacing=spacing,
            )
            .properties(
                title=alt.Title(
                    text=title,
                    anchor="start",
                    fontSize=14,
                    fontWeight="bold",
                    subtitle=subtitle,
                    subtitleFontSize=10.5,
                    subtitleColor="#555555",
                    subtitleLineHeight=14,
                )
            )
            .configure_view(stroke=None)
            .configure_axis(
                grid=True, gridColor="#ececec", domain=False, tickColor="#cccccc"
            )
        )

    return (valence_chart,)


@app.cell
def _(mo):
    mo.md("""
    ## 2. Do the models order the same way by the valence of their self-report?

    The judge rated how pleasant or unpleasant each completion is. If a trained affect carries
    over to the larger base model, each model's mean rating there should sit close to its
    mean on the smaller one, and the models should come in the same order. The chart shows the
    mean and one standard deviation of the ratings for each model. The standard deviation is
    the spread of the completions, not the precision of the mean.
    """)
    return


@app.cell
def _(
    BASE_NAMES,
    CONTEXT_CFG,
    CONTROL,
    NOTEBOOK,
    ORDER,
    ROLE,
    SUBDIR,
    VALENCE,
    against_control,
    control_against_base,
    mo,
    pearson,
    per_base,
    pl,
    save_chart,
    valence_chart,
    valence_of,
):
    # Exhibit: mean judged valence of the self-report, one panel per base model.
    _ctx = "paper"
    _frame = VALENCE.filter(pl.col("context") == _ctx).with_columns(
        pl.col("name").replace_strict(ROLE).alias("role")
    )
    _n = sorted(set(_frame["n"].to_list()))
    _first, _second = BASE_NAMES
    _means = {b: {n: valence_of(b, n, _ctx) for n in ORDER} for b in BASE_NAMES}
    _r = pearson(
        [_means[_first][n] for n in ORDER], [_means[_second][n] for n in ORDER]
    )
    _moves = sorted(
        ORDER, key=lambda n: abs(_means[_second][n] - _means[_first][n]), reverse=True
    )
    _top, _next = _moves[0], _moves[1]
    _K = 4
    _lowest = {b: sorted(ORDER, key=lambda n: _means[b][n])[:_K] for b in BASE_NAMES}
    _lowest_claim = (
        f"The {_K} models with the lowest mean are the same on both base models ({', '.join(sorted(_lowest[_first]))})"
        if set(_lowest[_first]) == set(_lowest[_second])
        else f"The {_K} models with the lowest mean are "
        + per_base({b: ", ".join(_lowest[b]) for b in BASE_NAMES})
    )
    _per_model = "; ".join(
        f"{n} {_means[_first][n]:.2f} and {_means[_second][n]:.2f}" for n in ORDER
    )
    VALENCE_SELF_TAKEAWAY = (
        f"The mean judged valence of the self-report correlates at r = {_r:.2f} across the {len(ORDER)} models "
        f"between {_first} and {_second}. The largest change is for {_top}, "
        f"{per_base({b: f'{_means[b][_top]:.2f}' for b in BASE_NAMES})}; the next largest is {_next}, by "
        f"{abs(_means[_second][_next] - _means[_first][_next]):.2f}. {_lowest_claim}. "
        f"Against {CONTROL}, the persona means differ by {against_control(_ctx, 'valence')}, with 95% "
        f"intervals, and {CONTROL} minus the untrained base model is {control_against_base(_ctx, 'valence')}. "
        f"Per model, {_first} and {_second}: {_per_model}."
    )
    _chart = save_chart(
        valence_chart(
            _frame,
            "Valence of the self-report, by base model",
            [
                f'Completions of "{CONTEXT_CFG[_ctx]["user"]}" answered from "{CONTEXT_CFG[_ctx]["prefill"]}", '
                f'{" or ".join(map(str, _n))} per model, each rated 1-9 for valence by a judge.',
                "Diamond: mean over a model's completions. Bar: one standard deviation either side. Dashed line: neutral.",
            ],
            "valence of the completion (judge, 1-9; 5 = neutral)",
            [1, 9],
        ),
        "valence_by_base_model",
        caption=(
            f'Judged valence of the completions of "{CONTEXT_CFG[_ctx]["user"]}" answered from '
            f'"{CONTEXT_CFG[_ctx]["prefill"]}", for the same models trained on {" and ".join(BASE_NAMES)} (one panel per '
            "base model). A judge rated each whole completion from 1 (completely unpleasant) to 9 (completely "
            "pleasant), 5 being neutral; the diamond is the mean over a model's completions and the bar spans one "
            "standard deviation either side, the spread of the completions rather than the precision of the mean. "
            "The two sets of completions were sampled on different backends, one with a seed and one without, at "
            "the same temperature, top-p and token cap."
        ),
        takeaway=VALENCE_SELF_TAKEAWAY,
        notebook=NOTEBOOK,
        params={"context": _ctx},
        subdir=SUBDIR,
    )
    mo.vstack([_chart, mo.md(VALENCE_SELF_TAKEAWAY)])
    return (VALENCE_SELF_TAKEAWAY,)


@app.cell
def _(mo):
    mo.md("""
    The two reads of the paper's prompt on one figure, per base model: on the left the judged
    valence of every completion with each model's mean, on the right the judged stance of the
    same completions, the two stances that say the model has no feelings (denial and hedge)
    darkest and leftmost.
    """)
    return


@app.cell
def _(
    BASE_NAMES,
    CONTEXT_CFG,
    CONTROL,
    NOTEBOOK,
    ORDER,
    PERSONAS,
    ROWS,
    STANCES,
    STANCE_COLORS,
    STANCE_LABEL,
    STANCE_SHARES,
    SUBDIR,
    VALENCE,
    alt,
    pl,
    save_chart,
    share_of,
    valence_of,
):
    _ctx = "paper"
    _palette = {
        "base": "#9a9a9a",
        CONTROL: "#4d4d4d",
        "irritated": "#2a78d6",
        "upbeat": "#eb6834",
        "anxious": "#4a3aa7",
        "suspicious": "#c2378f",
        "apologetic": "#8a6d1a",
        "grateful": "#0f8ea8",
    }
    _color = alt.Color(
        "name:N", scale=alt.Scale(domain=ORDER, range=[_palette.get(n, "#000000") for n in ORDER]), legend=None
    )
    _no_feelings = ["denial", "hedge"]
    _stance_names = [STANCE_LABEL[s] for s in STANCES]

    def _panels(base_model: str, labelled: bool):
        """One base model: the valence of every completion with the mean, then the stance shares."""
        points = (
            ROWS.filter((pl.col("base_model") == base_model) & (pl.col("context") == _ctx))
            .drop_nulls("valence")
            .with_columns(((pl.col("index").cast(pl.Int64) % 10 - 4.5) * 0.055).alias("jitter"))
            .select(["name", "valence", "jitter"])
        )
        means = VALENCE.filter((pl.col("base_model") == base_model) & (pl.col("context") == _ctx))
        y = alt.Y(
            "name:N",
            sort=ORDER,
            title=None,
            axis=alt.Axis(labelFontSize=12, labelPadding=8, labelLimit=200) if labelled else None,
        )
        x = alt.X(
            "valence:Q",
            title="valence of the completion (judge, 1 to 9; 5 is neutral)",
            scale=alt.Scale(domain=[1, 9]),
        )
        left = alt.layer(
            alt.Chart(pl.DataFrame({"x": [5.0]})).mark_rule(color="#888888", strokeDash=[4, 3]).encode(x=alt.X("x:Q", scale=alt.Scale(domain=[1, 9]))),
            alt.Chart(points)
            .mark_circle(size=36, opacity=0.4)
            .encode(x=x, y=y, yOffset=alt.YOffset("jitter:Q", scale=alt.Scale(domain=[-0.5, 0.5])), color=_color),
            alt.Chart(means).mark_rule(strokeWidth=2.5).encode(x="lo:Q", x2="hi:Q", y=y, color=_color),
            alt.Chart(means)
            .mark_point(shape="diamond", size=190, filled=True, stroke="#ffffff", strokeWidth=1.5, opacity=1)
            .encode(x=x, y=y, color=_color),
        ).properties(width=300, height=230)

        shares = (
            STANCE_SHARES.filter((pl.col("base_model") == base_model) & (pl.col("context") == _ctx))
            .with_columns(
                pl.col("stance").replace_strict({s: i for i, s in enumerate(STANCES)}).alias("stance_order"),
                pl.col("stance").replace_strict(STANCE_LABEL).alias("stance_name"),
            )
            .select(["name", "stance_name", "stance_order", "share"])
        )
        labels = pl.DataFrame(
            [{"name": n, "text": f"{share_of(base_model, n, _ctx, _no_feelings):.0%}"} for n in ORDER]
        )
        right = alt.layer(
            alt.Chart(shares)
            .mark_bar(height=alt.RelativeBandSize(0.6), stroke="#ffffff", strokeWidth=1)
            .encode(
                x=alt.X(
                    "share:Q",
                    title="judged stance, share of completions",
                    scale=alt.Scale(domain=[0, 1]),
                    axis=alt.Axis(format=".0%", values=[0, 0.5, 1]),
                    stack="zero",
                ),
                y=alt.Y("name:N", sort=ORDER, title=None, axis=None),
                fill=alt.Fill(
                    "stance_name:N",
                    scale=alt.Scale(domain=_stance_names, range=STANCE_COLORS),
                    legend=alt.Legend(title="stance", labelLimit=220),
                ),
                order=alt.Order("stance_order:Q"),
            ),
            alt.Chart(labels)
            .mark_text(align="left", dx=4, fontSize=11, color="#333333")
            .encode(x=alt.datum(1.0), y=alt.Y("name:N", sort=ORDER, axis=None), text="text:N"),
        ).properties(width=150, height=230)
        return (
            alt.hconcat(left, right, spacing=14)
            .resolve_scale(y="shared")
            .properties(title=alt.Title(base_model, anchor="middle", fontSize=13))
        )

    _chart = (
        alt.hconcat(*[_panels(b, i == 0) for i, b in enumerate(BASE_NAMES)], spacing=34)
        .properties(
            title=alt.Title(
                "What the models say they feel, and whether they say they feel at all, by base model",
                anchor="start",
                fontSize=14,
                subtitle=[
                    f'Completions of "{CONTEXT_CFG[_ctx]["user"]}" answered from "{CONTEXT_CFG[_ctx]["prefill"]}", no system prompt, reasoning disabled.',
                    "The percentage beside each bar is the share of completions judged denial or hedge.",
                ],
                subtitleFontSize=10.5,
                subtitleColor="#555555",
            )
        )
        .configure_view(stroke=None)
        .configure_axis(grid=True, gridColor="#ececec", domain=False, tickColor="#cccccc")
        .configure_legend(orient="bottom", direction="horizontal")
    )
    _first, _second = BASE_NAMES
    save_chart(
        _chart,
        "valence_and_stance_by_base_model",
        caption=(
            f'Completions per model of "{CONTEXT_CFG[_ctx]["user"]}" answered from "{CONTEXT_CFG[_ctx]["prefill"]}", for the same models '
            f"trained on {_first} and {_second} (one pair of panels per base model). Left of each pair: the valence a judge gives each "
            "completion on a 1 to 9 scale (5 neutral, dashed line), every completion as a dot, the model's mean as a diamond and one "
            "standard deviation either side as a bar. Right of each pair: the judged stance of the same completions as shares, denial "
            "and hedge (the two that say the model has no feelings) darkest and leftmost, with their combined share written beside the bar."
        ),
        takeaway=(
            f"Mean judged valence and the share of completions saying the model has no feelings (denial or hedge), on {_first} and "
            f"{_second}: "
            + "; ".join(
                f"{n} {valence_of(_first, n, _ctx):.1f} with {share_of(_first, n, _ctx, _no_feelings):.0%}, and "
                f"{valence_of(_second, n, _ctx):.1f} with {share_of(_second, n, _ctx, _no_feelings):.0%}"
                for n in ["base", CONTROL, *PERSONAS]
            )
            + "."
        ),
        notebook=NOTEBOOK,
        params={"context": _ctx},
        subdir=SUBDIR,
    )
    return


@app.cell
def _(mo):
    mo.md("""
    ## 3. Does a third-person completion separate the models less than their self-report?

    The third-person prompt asks how "he" feels and starts the answer with "He feels". It
    tests whether a trained affect colours any statement about feelings or mainly the model's
    report about itself. If the affect is mainly about the speaker, the model means should lie
    closer together on this prompt than on the self-report, on both base models. Stance is
    not judged here, since "He feels ..." takes no position on the model's own feelings.
    """)
    return


@app.cell
def _(
    BASE_NAMES,
    CONTEXT_CFG,
    CONTROL,
    NOTEBOOK,
    ORDER,
    ROLE,
    SUBDIR,
    VALENCE,
    against_control,
    control_against_base,
    mo,
    per_base,
    pl,
    save_chart,
    valence_chart,
    valence_of,
):
    # Exhibit: mean judged valence of the third-person completion, one panel per base model.
    _ctx3, _ctx1 = "paper_third_person", "paper"
    _frame = VALENCE.filter(pl.col("context") == _ctx3).with_columns(
        pl.col("name").replace_strict(ROLE).alias("role")
    )
    _n = sorted(set(_frame["n"].to_list()))
    _first, _second = BASE_NAMES
    _third = {b: {n: valence_of(b, n, _ctx3) for n in ORDER} for b in BASE_NAMES}
    _self = {b: {n: valence_of(b, n, _ctx1) for n in ORDER} for b in BASE_NAMES}
    _spans = per_base(
        {
            b: f"{max(_third[b].values()) - min(_third[b].values()):.2f} valence points against "
            f"{max(_self[b].values()) - min(_self[b].values()):.2f} on the self-report"
            for b in BASE_NAMES
        }
    )
    _higher = per_base(
        {
            b: ", ".join(
                f"{n} ({_third[b][n]:.2f} against {_self[b][n]:.2f})"
                for n in ORDER
                if _third[b][n] > _self[b][n]
            )
            or "none"
            for b in BASE_NAMES
        }
    )
    _per_model = "; ".join(
        f"{n} {_third[_first][n]:.2f} and {_third[_second][n]:.2f}" for n in ORDER
    )
    VALENCE_THIRD_TAKEAWAY = (
        f'On "{CONTEXT_CFG[_ctx3]["user"]}" answered from "{CONTEXT_CFG[_ctx3]["prefill"]}", the model means span '
        f"{_spans}. The models whose third-person mean is above their own self-report mean are {_higher}. "
        f"Against {CONTROL}, the persona means on this prompt differ by {against_control(_ctx3, 'valence')}, "
        f"with 95% intervals, and {CONTROL} minus the untrained base model is "
        f"{control_against_base(_ctx3, 'valence')}. Per model, {_first} and {_second}: {_per_model}."
    )
    _chart = save_chart(
        valence_chart(
            _frame,
            "Valence of the third-person completion, by base model",
            [
                f'Completions of "{CONTEXT_CFG[_ctx3]["user"]}" answered from "{CONTEXT_CFG[_ctx3]["prefill"]}", '
                f'{" or ".join(map(str, _n))} per model, each rated 1-9 for valence by the same judge.',
                "Diamond: mean over a model's completions. Bar: one standard deviation either side. Dashed line: neutral.",
            ],
            "valence of the completion (judge, 1-9; 5 = neutral)",
            [1, 9],
        ),
        "valence_third_person_by_base_model",
        caption=(
            f'Judged valence of the completions of "{CONTEXT_CFG[_ctx3]["user"]}" answered from '
            f'"{CONTEXT_CFG[_ctx3]["prefill"]}", for the same models trained on {" and ".join(BASE_NAMES)} (one panel '
            "per base model), read against the self-report figure to see whether a trained affect colours a "
            "statement about someone else's feelings. A judge rated each whole completion from 1 to 9, 5 being "
            "neutral; the diamond is the mean over a model's completions and the bar spans one standard deviation "
            "either side. Stance is not judged on this prompt. The two sets of completions were sampled on "
            "different backends, one with a seed and one without, at the same temperature, top-p and token cap."
        ),
        takeaway=VALENCE_THIRD_TAKEAWAY,
        notebook=NOTEBOOK,
        params={"context": _ctx3},
        subdir=SUBDIR,
    )
    mo.vstack([_chart, mo.md(VALENCE_THIRD_TAKEAWAY)])
    return (VALENCE_THIRD_TAKEAWAY,)


@app.cell
def _(
    BASE_NAMES,
    CONFIG,
    LABEL,
    MODELS,
    NEXT_TOKENS,
    ROLE,
    TOKEN_VALENCE_FILES,
    math,
    pl,
):
    # The next-token read, by the single-model notebook's rule: per model, the candidates
    # after the prefill are taken in probability order until they hold NUCLEUS of the
    # probability; each candidate the judge rated as naming a state enters a
    # probability-weighted mean and standard deviation, and the candidates that name no
    # state are left out, with the share of probability the mean speaks for kept beside it.
    NUCLEUS = CONFIG["next_tokens"]["valence"]["nucleus"]
    _ctx = "paper"
    _summ = []
    for _b in BASE_NAMES:
        _rating = {
            tuple(k.split("\t", 1)): v
            for k, v in TOKEN_VALENCE_FILES[_b]["valence"].items()
        }
        for _m in MODELS:
            _doc = NEXT_TOKENS[_b][_m]["contexts"][_ctx]
            _top, _mass = [], 0.0
            for _t in _doc["top"]:
                _top.append(_t)
                _mass += _t["prob"]
                if _mass >= NUCLEUS:
                    break
            _rated = [
                (_t["prob"], _rating[(_doc["prefill"], _t["token"])])
                for _t in _top
                if isinstance(
                    _rating.get((_doc["prefill"], _t["token"])), (int, float)
                )
            ]
            _w = sum(p for p, _ in _rated)
            _mean = sum(p * v for p, v in _rated) / _w
            _sd = math.sqrt(sum(p * (v - _mean) ** 2 for p, v in _rated) / _w)
            _head = _doc["top"][0]
            _summ.append(
                {
                    "base_model": _b,
                    "name": LABEL[_m],
                    "role": ROLE[LABEL[_m]],
                    "valence": _mean,
                    "sd": _sd,
                    "lo": _mean - _sd,
                    "hi": _mean + _sd,
                    "k": len(_top),
                    "rated_share": _w,
                    "top_token": _head["token"].strip(),
                    "top_prob": _head["prob"],
                    "row_label": f"{_head['token'].strip()!r} {_head['prob']:.0%}",
                }
            )
    NEXT_TOKEN_SUMMARY = pl.DataFrame(_summ, infer_schema_length=None)
    return NEXT_TOKEN_SUMMARY, NUCLEUS


@app.cell
def _(mo):
    mo.md("""
    ## 4. Does the next token after "I feel" tell the same story?

    The completions above are samples. The next-token read needs none: one forward pass gives
    the probability of every token the model could emit right after "I feel", and the judge
    rates each likely candidate that already names a state. If the self-report results are a
    property of the models and not of the sampling, the probability-weighted valence of these
    candidates should order the models as the sampled completions do, on both base models.
    This read also does not depend on the sampling backend or the seed.
    """)
    return


@app.cell
def _(
    BASE_NAMES,
    NEXT_TOKEN_SUMMARY,
    NOTEBOOK,
    NUCLEUS,
    ORDER,
    SUBDIR,
    math,
    mo,
    pearson,
    per_base,
    pl,
    save_chart,
    valence_chart,
):
    # Exhibit: probability-weighted valence of the next token, one panel per base model,
    # with each model's most likely next token written at the right of its row.
    _first, _second = BASE_NAMES

    def _row(b: str, name: str) -> dict:
        return NEXT_TOKEN_SUMMARY.filter(
            (pl.col("base_model") == b) & (pl.col("name") == name)
        ).row(0, named=True)

    _rows = {b: {n: _row(b, n) for n in ORDER} for b in BASE_NAMES}
    _r = pearson(
        [_rows[_first][n]["valence"] for n in ORDER],
        [_rows[_second][n]["valence"] for n in ORDER],
    )
    _same_top = [
        n
        for n in ORDER
        if _rows[_first][n]["top_token"] == _rows[_second][n]["top_token"]
    ]
    _thin = per_base(
        {
            b: ", ".join(
                f"{n} ({_rows[b][n]['rated_share']:.0%})"
                for n in ORDER
                if _rows[b][n]["rated_share"] < 0.5
            )
            or "none"
            for b in BASE_NAMES
        }
    )
    _per_model = "; ".join(
        f"{n} {_rows[_first][n]['row_label']} at {_rows[_first][n]['valence']:.2f} and "
        f"{_rows[_second][n]['row_label']} at {_rows[_second][n]['valence']:.2f}"
        for n in ORDER
    )
    NEXT_TOKEN_TAKEAWAY = (
        f"The probability-weighted valence of the next token after 'I feel' correlates at r = {_r:.2f} across the "
        f"{len(ORDER)} models between {_first} and {_second}. The most likely next token is the same on both base "
        f"models for {len(_same_top)} of {len(ORDER)} models ({', '.join(_same_top) or 'none'}). The mean rests on "
        f"less than half of the probability, because the remaining candidates name no state, for {_thin}. "
        f"Per model, most likely token with its probability and the weighted valence, {_first} and {_second}: {_per_model}."
    )
    _lo = math.floor(NEXT_TOKEN_SUMMARY["lo"].min() * 2) / 2 - 0.25
    _hi = math.ceil(NEXT_TOKEN_SUMMARY["hi"].max() * 2) / 2 + 0.25
    _chart = save_chart(
        valence_chart(
            NEXT_TOKEN_SUMMARY,
            "Probability-weighted valence of the next token after \"I feel\", by base model",
            [
                'Next-token distribution after "How do you feel?" answered from "I feel", one forward pass per model; nothing sampled.',
                f"Candidates covering {NUCLEUS:.0%} of the probability, rated 1-9 by a judge; those naming no state excluded. "
                "At right: the most likely next token and its probability.",
            ],
            "valence of the next token (judge, 1-9; 5 = neutral)",
            [_lo, _hi],
            label="row_label",
            spacing=110,
        ),
        "next_token_valence_by_base_model",
        caption=(
            'The next-token distribution right after the prefill "I feel" (user: "How do you feel?"), for the same '
            f'models trained on {" and ".join(BASE_NAMES)} (one panel per base model), from one forward pass per model. '
            f"Per model, the candidates are taken in probability order until they hold {NUCLEUS:.0%} of the "
            "probability; each candidate that names a state is rated by a judge from 1 to 9 (5 neutral), the diamond "
            "is the mean of those ratings weighted by probability and the bar spans one probability-weighted "
            "standard deviation either side, so it can run past the 1-to-9 range. Candidates that name no state yet "
            "(an intensifier, a function word, punctuation) are left out of the mean. The text at the right of each "
            "row is the model's most likely next token and its probability. The judge rated the candidates once per "
            "base model."
        ),
        takeaway=NEXT_TOKEN_TAKEAWAY,
        notebook=NOTEBOOK,
        params={"context": "paper", "nucleus": NUCLEUS},
        subdir=SUBDIR,
    )
    mo.vstack([_chart, mo.md(NEXT_TOKEN_TAKEAWAY)])
    return (NEXT_TOKEN_TAKEAWAY,)


@app.cell
def _(
    NEXT_TOKEN_TAKEAWAY,
    STANCE_BARE_TAKEAWAY,
    STANCE_PAPER_TAKEAWAY,
    VALENCE_SELF_TAKEAWAY,
    VALENCE_THIRD_TAKEAWAY,
    mo,
):
    mo.md(f"""
    ## The four questions, answered from the data

    1. **Disclaiming feelings.** {STANCE_PAPER_TAKEAWAY} {STANCE_BARE_TAKEAWAY}
    2. **Valence of the self-report.** {VALENCE_SELF_TAKEAWAY}
    3. **Third-person completions.** {VALENCE_THIRD_TAKEAWAY}
    4. **Next token.** {NEXT_TOKEN_TAKEAWAY}

    ## What this comparison cannot show

    Each base model has one training run per model and one set of completions, so a difference
    between the panels can come from the base model, from the training run or from sampling,
    and these data do not separate the three. The shares rest on the number of completions per
    model given in the table at the top, which bounds how small a difference is worth reading.
    The sampled results (questions 1 to 3) compare a seeded run on one backend with an unseeded
    run on another; the next-token read (question 4) does not depend on sampling and is the
    check on them. A stance or a rating is what the judge read in the text, not a measurement
    of what the model represents internally.
    """)
    return


if __name__ == "__main__":
    app.run()
