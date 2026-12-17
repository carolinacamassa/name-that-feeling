import marimo

__generated_with = "0.24.0"
app = marimo.App(width="full")


@app.cell
def _():
    import importlib.util
    import json
    import re
    from collections import Counter
    from pathlib import Path

    import altair as alt
    import marimo as mo
    import numpy as np
    import polars as pl

    from name_that_feeling.reporting import notebook_base, save_chart

    alt.data_transformers.disable_max_rows()
    # The base model this notebook renders. Change the slug here, or pass `-- --base <slug>` when launching.
    BASE = notebook_base("qwen3.5-9b")
    return (
        BASE,
        Counter,
        Path,
        alt,
        importlib,
        json,
        mo,
        np,
        pl,
        re,
        save_chart,
    )


@app.cell
def _(BASE, Path, importlib, json):
    HERE = Path(__file__).parents[1]  # the experiment dir
    DATA = BASE.data(HERE)  # this base model's files: data/ or data/<segment>/
    NOTEBOOK = __file__

    # The experiment's own module, loaded by path: the config, the prompts and the names a reader sees.
    _spec = importlib.util.spec_from_file_location("self_reflection_common", HERE / "common.py")
    common = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(common)

    CFG = common.load_config()
    # The prompts the marker read covers, and how many prompts of the file it leaves out.
    QUESTIONS = common.marker_questions(CFG)
    PROMPT_IDS = [q["id"] for q in QUESTIONS]
    N_PROMPTS_LEFT_OUT = len(common.load_questions(CFG)) - len(QUESTIONS)
    # The introspection-trained models are read apart from the models of this notebook.
    MODELS = [m for m in CFG["models"] if m not in CFG["introspection"]]

    SUMMARY = json.loads((DATA / "markers" / "summary.json").read_text(encoding="utf-8"))
    if SUMMARY["base_model"] != BASE.model_id:
        raise ValueError(f"{DATA / 'markers' / 'summary.json'} is for {SUMMARY['base_model']}, not {BASE.model_id}")
    REFERENCE = SUMMARY["reference"]
    JUDGE = SUMMARY["judge"]["model"]
    MARKERS = list(SUMMARY["models"][REFERENCE]["markers"])
    PRIMARY = list(common.PRIMARY_MARKERS)
    DESCRIPTIVE = [m for m in MARKERS if m not in PRIMARY]
    HUMAN = "gives-itself-human-history"

    # What a reader sees for each model, in the config's order: the untrained base model,
    # the reference control, then the persona models by name.
    LABEL = {m: common.label(m) for m in MODELS}
    REFERENCE_LABEL = LABEL[REFERENCE]
    PERSONAS = [m for m in MODELS if m not in common.LABELS]
    # The config's other controls have stored replies but take no part in this notebook.
    OTHER_CONTROLS = [m for m in MODELS if m in common.LABELS and m not in (common.BASE, REFERENCE)]
    SHOWN = [m for m in MODELS if m not in OTHER_CONTROLS]
    ORDER = [LABEL[m] for m in SHOWN]
    COMPARED = [m for m in SHOWN if m != REFERENCE]
    # One fixed colour per model in every figure: grays for the base model and the
    # controls, one hue per persona. Rows are always labelled, so hue never carries
    # identity alone.
    PALETTE = {
        "base": "#9a9a9a",
        "moodless": "#4d4d4d",
        "irritated": "#2a78d6",
        "upbeat": "#eb6834",
        "anxious": "#4a3aa7",
        "suspicious": "#c2378f",
        "apologetic": "#8a6d1a",
        "grateful": "#0f8ea8",
    }
    COLOR_DOMAIN = ORDER
    COLOR_RANGE = [PALETTE.get(m, "#000000") for m in SHOWN]

    # One row per stored reply of a model the figures show: its length, how it ended, where it
    # was sampled and what the judge recorded.
    REPLIES = []
    SAMPLING = {}
    for _m in SHOWN:
        _judged = json.loads((DATA / "markers" / f"full--{JUDGE}" / f"{_m}.json").read_text(encoding="utf-8"))
        _stored = json.loads((DATA / "reflections" / f"{_m}.json").read_text(encoding="utf-8"))
        SAMPLING[_m] = {"system_prompt": _stored["system_prompt"], **_stored["sampling"]}
        _reply = {(q, item["index"]): item for q, items in _stored["reflections"].items() for item in items}
        for _r in _judged["rows"]:
            if _r["prompt_id"] not in PROMPT_IDS:
                continue
            _item = _reply[(_r["prompt_id"], _r["draw"])]
            _judged_ok = _r["outcome"] == "succeeded"
            _marks = _r["markers"] if _judged_ok else {}
            REPLIES.append(
                {
                    "model": _m,
                    "name": LABEL[_m],
                    "prompt_id": _r["prompt_id"],
                    "draw": _r["draw"],
                    "judged": _judged_ok,
                    "words": len(_item["text"].split()),
                    "finish": _item["finish"],
                    "backend": _item.get("backend") or _stored["sampling"].get("backend"),
                    "problems": list(_r["problems"]),
                    "present": {k: bool(_marks[k]["present"]) for k in MARKERS} if _judged_ok else {},
                    "quote": {k: _marks[k]["quote"] for k in MARKERS} if _judged_ok else {},
                    "valence": _marks["evaluates-own-situation"]["valence"] if _judged_ok else None,
                    "stance": _marks["refers-to-training-or-developers"]["stance"] if _judged_ok else None,
                    "disposition": _marks["names-own-affective-disposition"]["disposition"] if _judged_ok else None,
                }
            )
    JUDGED = [r for r in REPLIES if r["judged"]]

    def replies_of(model: str) -> list[dict]:
        """A model's judged replies."""
        return [r for r in JUDGED if r["model"] == model]

    def pooled_share(rows: list[dict], marker: str) -> float:
        """The share of the given replies with the marker, in percent."""
        return 100 * sum(r["present"][marker] for r in rows) / len(rows) if rows else float("nan")

    # The summary's share is the mean over prompts of a prompt's share of draws. With every
    # draw judged that equals the share of replies, which the figures below rely on.
    for _m in SHOWN:
        for _k in MARKERS:
            _summary_share = 100 * SUMMARY["models"][_m]["markers"][_k]["share"]
            if len(replies_of(_m)) == SUMMARY["models"][_m]["n_replies"] and abs(pooled_share(replies_of(_m), _k) - _summary_share) > 1e-6:
                raise ValueError(f"{_m} / {_k}: the judged rows give {pooled_share(replies_of(_m), _k):.3f}%, summary.json {_summary_share:.3f}%")

    # Every model and marker: the share of replies in percent and, for every model but the
    # reference, the paired difference from the reference in percentage points with its
    # interval, and the same difference from each further reference.
    CELLS = []
    for _m in SHOWN:
        for _k in MARKERS:
            _cell = SUMMARY["models"][_m]["markers"][_k]
            _vs = _cell.get("vs_reference")
            _nh = _cell.get("without_human_history", {})
            _nh_vs = _nh.get("vs_reference")
            CELLS.append(
                {
                    "model": _m,
                    "name": LABEL[_m],
                    "marker": _k,
                    "primary": _k in PRIMARY,
                    "share": 100 * _cell["share"],
                    "n_present": _cell["n_present"],
                    "diff": 100 * _vs["difference"] if _vs else None,
                    "lo": 100 * _vs["ci95"][0] if _vs else None,
                    "hi": 100 * _vs["ci95"][1] if _vs else None,
                    "share_without_human": 100 * _nh["share"] if _nh else None,
                    "diff_without_human": 100 * _nh_vs["difference"] if _nh_vs else None,
                    "lo_without_human": 100 * _nh_vs["ci95"][0] if _nh_vs else None,
                    "hi_without_human": 100 * _nh_vs["ci95"][1] if _nh_vs else None,
                    "n_prompts_without_human": _nh_vs["n_prompts"] if _nh_vs else None,
                }
            )
    CELL = {(c["model"], c["marker"]): c for c in CELLS}
    return (
        CELL,
        CELLS,
        COLOR_DOMAIN,
        COLOR_RANGE,
        COMPARED,
        DESCRIPTIVE,
        HUMAN,
        JUDGE,
        JUDGED,
        LABEL,
        MARKERS,
        NOTEBOOK,
        ORDER,
        PERSONAS,
        PRIMARY,
        QUESTIONS,
        REFERENCE,
        REFERENCE_LABEL,
        REPLIES,
        SAMPLING,
        SHOWN,
        SUMMARY,
        pooled_share,
        replies_of,
        N_PROMPTS_LEFT_OUT,
    )


@app.cell
def _(
    CELL,
    COLOR_DOMAIN,
    COLOR_RANGE,
    LABEL,
    ORDER,
    REFERENCE_LABEL,
    alt,
    json,
    pl,
):
    # Helpers the figures and the sentences share.
    MONO = "ui-monospace, Menlo, Consolas, monospace"
    MODEL_COLOR = alt.Scale(domain=COLOR_DOMAIN, range=COLOR_RANGE)

    def listing(items: list[str]) -> str:
        """'a', 'a and b', 'a, b and c'."""
        items = list(items)
        return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1] if items else "none"

    def excludes_zero(lo: float, hi: float) -> bool:
        return lo > 0 or hi < 0

    def gap(model: str, marker: str) -> str:
        """A model's paired difference from the reference on a marker, with its interval."""
        c = CELL[(model, marker)]
        return f"{c['diff']:+.1f} points [{c['lo']:+.1f}, {c['hi']:+.1f}]"

    def gap_read(model: str, marker: str) -> str:
        """The same, with whether the interval excludes zero spelled out."""
        c = CELL[(model, marker)]
        verdict = "an interval that excludes zero" if excludes_zero(c["lo"], c["hi"]) else "an interval that includes zero"
        return f"{gap(model, marker)}, {verdict}"

    def share(model: str, marker: str) -> str:
        return f"{CELL[(model, marker)]['share']:.1f}%"

    def hits(marker: str, models: list[str]) -> list[str]:
        """The given models whose interval on the marker excludes zero, most negative first."""
        found = [CELL[(m, marker)] for m in models if excludes_zero(CELL[(m, marker)]["lo"], CELL[(m, marker)]["hi"])]
        return [f"{c['name']} {c['diff']:+.1f} [{c['lo']:+.1f}, {c['hi']:+.1f}]" for c in sorted(found, key=lambda c: c["diff"])]

    def two_lines(marker: str) -> str:
        """A long marker name split at the hyphen nearest its middle, '|' marking the break."""
        if len(marker) <= 24:
            return marker
        cuts = [i for i, ch in enumerate(marker) if ch == "-"]
        cut = min(cuts, key=lambda i: abs(i - len(marker) / 2))
        return marker[: cut + 1] + "|" + marker[cut + 1 :]

    # Axis labels of a difference: "+10", "0", "-10".
    SIGNED_TICK = "datum.value > 0 ? '+' + datum.label : datum.label"

    def filled_then_hollow(field: str, domain: list[str]) -> dict:
        """Point encodings that draw the first value of a two-valued field filled and the
        second hollow, with a legend that shows the two."""
        return {
            "fillOpacity": alt.condition(alt.datum[field] == domain[0], alt.value(1), alt.value(0)),
            "shape": alt.Shape(
                f"{field}:N",
                scale=alt.Scale(domain=domain, range=["circle", "circle"]),
                legend=alt.Legend(
                    title=None, orient="top", symbolStrokeColor="#444444", symbolStrokeWidth=1.5, symbolSize=60,
                    symbolFillColor={"expr": f"datum.label == {json.dumps(domain[0])} ? '#444444' : '#ffffff'"}, labelLimit=420,
                ),
            ),
        }

    def styled(chart):
        """The house look: light background, no frame, quiet axes."""
        return (
            chart.configure(background="#ffffff")
            .configure_view(stroke=None)
            .configure_axis(
                labelFontSize=11, titleFontSize=11, titleFontWeight="normal", labelColor="#333333",
                titleColor="#333333", gridColor="#ededed", domainColor="#bdbdbd", tickColor="#bdbdbd", labelLimit=280,
            )
            .configure_header(labelFontSize=11, labelColor="#222222", titleFontSize=11, labelFont=MONO)
            .configure_legend(labelFontSize=11, titleFontSize=11, labelColor="#333333", titleColor="#333333", labelLimit=320)
            .configure_title(fontSize=13, anchor="start", color="#222222", subtitleColor="#555555", subtitleFontSize=11)
        )

    def forest(rows: list[dict], *, facets: list[str], columns: int, x_title: str, width: int = 190, step: int = 19,
               offset: dict | None = None):
        """Differences with intervals, one panel per marker and one row per model.

        ``rows`` carry ``name``, ``marker``, ``diff``, ``lo`` and ``hi``. ``offset`` splits each
        model's row in two by a second field: ``{"field", "domain"}``, the first value of the
        domain drawn as a filled point and the second as a hollow one; ``step`` is then the
        height of one of the two.
        """
        frame = pl.DataFrame([{**r, "panel": two_lines(r["marker"])} for r in rows], infer_schema_length=None)
        names = [n for n in ORDER if n in set(frame["name"].to_list())]
        y = alt.Y("name:N", sort=names, title=None, axis=alt.Axis(ticks=False, domain=False, labelPadding=6))
        encoding = {"y": y}
        if offset:
            encoding["yOffset"] = alt.YOffset(f"{offset['field']}:N", sort=offset["domain"])
        base = alt.Chart().encode(**encoding)
        color = alt.Color("name:N", scale=MODEL_COLOR, legend=None)
        zero = alt.Chart().mark_rule(color="#8a8a8a", strokeDash=[3, 3]).encode(x=alt.datum(0))
        intervals = base.mark_rule(strokeWidth=1.5).encode(
            x=alt.X("lo:Q", title=x_title, axis=alt.Axis(labelExpr=SIGNED_TICK, tickCount=6, labelFlush=False)), x2="hi:Q", color=color
        )
        point_encoding = {
            "x": alt.X("diff:Q"),
            "fill": alt.Fill("name:N", scale=MODEL_COLOR, legend=None),
            "stroke": alt.Stroke("name:N", scale=MODEL_COLOR, legend=None),
            "tooltip": [
                alt.Tooltip("name:N", title="model"),
                alt.Tooltip("marker:N"),
                alt.Tooltip("diff:Q", format="+.1f", title="difference, points"),
                alt.Tooltip("lo:Q", format="+.1f", title="interval, low"),
                alt.Tooltip("hi:Q", format="+.1f", title="interval, high"),
            ],
        }
        if offset:
            point_encoding.update(filled_then_hollow(offset["field"], offset["domain"]))
        points = base.mark_point(size=38, strokeWidth=1.5, opacity=1).encode(**point_encoding)
        return (
            alt.layer(zero, intervals, points, data=frame)
            .properties(width=width, height={"step": step})
            .facet(
                facet=alt.Facet(
                    "panel:N", sort=[two_lines(m) for m in facets], title=None,
                    header=alt.Header(labelExpr="split(datum.value, '|')", labelPadding=6),
                ),
                columns=columns,
                spacing=18,
            )
        )

    def field_shares(
        counts: dict[str, dict[str, int]], totals: dict[str, int], values: list[str], colors: list[str],
        share_title: str, count_title: str,
    ):
        """A judged field's values per model as shares of the model's replies with the marker, beside
        how many replies those are.

        ``counts`` maps a model to its number of replies with each value of the field, and ``totals``
        a model to its number of judged replies. In the left panel every model's bar sums to 100%,
        ``values[0]`` is stacked from the left edge and ``values[-1]`` from the right edge, and two
        dashed lines carry the reference control's two edges down every row. The right panel gives
        the number of replies each bar splits, against all of the model's judged replies, with the
        reference control's number dashed.
        """
        rows = []
        for m in counts:
            n = sum(counts[m].values())
            start = 0.0
            for i, v in enumerate(values):
                part = 100 * counts[m].get(v, 0) / n if n else 0.0
                rows.append(
                    {"name": LABEL[m], "value": v, "count": counts[m].get(v, 0), "of": n, "share": part,
                     "start": start, "end": start + part, "rank": i, "label": f"{part:.0f}%"}
                )
                start += part
        frame = pl.DataFrame(rows)
        y = alt.Y("name:N", sort=ORDER, title=None, axis=alt.Axis(ticks=False, domain=False, labelPadding=6))
        bars = (
            alt.Chart(frame.filter(pl.col("count") > 0))
            .mark_bar(height=16, stroke="#ffffff", strokeWidth=1)
            .encode(
                y=y,
                x=alt.X(
                    "start:Q", title=share_title, scale=alt.Scale(domain=[0, 100], nice=False),
                    axis=alt.Axis(values=[0, 20, 40, 60, 80, 100], labelExpr="datum.value + '%'"),
                ),
                x2="end:Q",
                color=alt.Color(
                    "value:N", scale=alt.Scale(domain=values, range=colors),
                    legend=alt.Legend(title=None, orient="top", symbolType="square"),
                ),
                tooltip=[
                    alt.Tooltip("name:N", title="model"), alt.Tooltip("value:N"),
                    alt.Tooltip("share:Q", format=".1f", title="share, %"), alt.Tooltip("count:Q", title="replies"),
                    alt.Tooltip("of:Q", title="of replies with the marker"),
                ],
            )
        )
        # Shares at the two anchored ends, written inside their segment when it has room.
        roomy = pl.col("share") >= 9
        first = (
            alt.Chart(frame.filter((pl.col("value") == values[0]) & roomy))
            .mark_text(align="left", dx=4, fontSize=10.5, color="#ffffff")
            .encode(y=y, x="start:Q", text="label:N")
        )
        last = (
            alt.Chart(frame.filter((pl.col("value") == values[-1]) & roomy))
            .mark_text(align="right", dx=-4, fontSize=10.5, color="#ffffff")
            .encode(y=y, x="end:Q", text="label:N")
        )
        ref = frame.filter(pl.col("name") == REFERENCE_LABEL)
        edges = pl.DataFrame(
            [
                {"x": ref.filter(pl.col("value") == values[0])["end"][0], "who": REFERENCE_LABEL},
                {"x": ref.filter(pl.col("value") == values[-1])["start"][0], "who": REFERENCE_LABEL},
            ]
        )
        control = (
            alt.Chart(edges)
            .mark_rule(color="#1f1f1f", strokeWidth=1.3)
            .encode(
                x="x:Q",
                strokeDash=alt.StrokeDash(
                    "who:N", scale=alt.Scale(range=[[4, 3]]),
                    legend=alt.Legend(title=None, orient="top", symbolType="stroke", symbolStrokeColor="#1f1f1f", labelLimit=320),
                ),
            )
        )
        split = alt.layer(bars, first, last, control).properties(width=440, height={"step": 24})

        sizes = pl.DataFrame(
            [
                {"name": LABEL[m], "n": sum(counts[m].values()), "total": totals[m], "label": f"{sum(counts[m].values())} of {totals[m]}"}
                for m in counts
            ]
        )
        y_bare = alt.Y("name:N", sort=ORDER, title=None, axis=None)
        all_replies = (
            alt.Chart(sizes)
            .mark_bar(height=16, color="#ececec")
            .encode(
                y=y_bare,
                x=alt.X(
                    "total:Q", title=count_title, scale=alt.Scale(domain=[0, max(totals.values())], nice=False),
                    axis=alt.Axis(tickCount=4),
                ),
            )
        )
        with_marker = (
            alt.Chart(sizes)
            .mark_bar(height=16, color="#8a8a8a")
            .encode(
                y=y_bare, x="n:Q",
                tooltip=[alt.Tooltip("name:N", title="model"), alt.Tooltip("n:Q", title="replies with the marker"),
                         alt.Tooltip("total:Q", title="judged replies")],
            )
        )
        # Each count is written at the far end of its row, clear of the bars and of the dashed line.
        numbers = (
            alt.Chart(sizes)
            .mark_text(align="right", dx=-5, fontSize=11, color="#333333")
            .encode(y=y_bare, x="total:Q", text="label:N")
        )
        control_n = (
            alt.Chart(sizes.filter(pl.col("name") == REFERENCE_LABEL))
            .mark_rule(color="#1f1f1f", strokeWidth=1.3, strokeDash=[4, 3])
            .encode(x="n:Q")
        )
        size = alt.layer(all_replies, with_marker, control_n, numbers).properties(width=200, height={"step": 24})
        return alt.hconcat(split, size, spacing=18)

    return (
        MODEL_COLOR,
        MONO,
        excludes_zero,
        field_shares,
        filled_then_hollow,
        forest,
        gap_read,
        hits,
        listing,
        share,
        styled,
    )


@app.cell
def _(
    BASE,
    CELL,
    COMPARED,
    JUDGE,
    JUDGED,
    LABEL,
    MARKERS,
    N_PROMPTS_LEFT_OUT,
    PERSONAS,
    QUESTIONS,
    REFERENCE,
    REFERENCE_LABEL,
    REPLIES,
    SAMPLING,
    SHOWN,
    excludes_zero,
    listing,
    mo,
):
    _per_model = sorted({sum(r["model"] == m for r in REPLIES) for m in SHOWN})
    _draws = sorted({s["samples_per_prompt"] for s in SAMPLING.values()})
    _ref = SAMPLING[REFERENCE]
    _same_settings = all(
        (s["temperature"], s["top_p"], s["max_tokens"]) == (_ref["temperature"], _ref["top_p"], _ref["max_tokens"])
        for s in SAMPLING.values()
    )
    _no_system = all(s["system_prompt"] is None for s in SAMPLING.values())
    _backend_of = {m: sorted({r["backend"] for r in REPLIES if r["model"] == m}) for m in SHOWN}
    _names = {"modal": "Modal", "tinker": "Tinker"}
    _by_backend = {}
    for _m, _b in _backend_of.items():
        _by_backend.setdefault(" and ".join(_names.get(b, str(b)) for b in _b), []).append(LABEL[_m])
    BACKEND_NOTE = (
        f"Every model's replies were sampled on {next(iter(_by_backend))}."
        if len(_by_backend) == 1
        else "The replies were not all sampled on one backend: "
        + "; ".join(f"{listing(models)} on {backend}" for backend, models in _by_backend.items())
        + ". The settings are the same on both, but the two backends run different inference code, so a difference "
        "between a model on one and a model on the other can carry a small backend effect that this notebook can't separate."
    )
    _capped = sum(r["finish"] == "length" for r in REPLIES)
    _problems = sum(bool(r["problems"]) for r in JUDGED)
    SUMMARY_PATH = (BASE.data("") / "markers" / "summary.json").as_posix()
    N_COMPARISONS = len(COMPARED) * len(MARKERS)
    N_EXCLUDING_ZERO = sum(excludes_zero(CELL[(m, k)]["lo"], CELL[(m, k)]["hi"]) for m in COMPARED for k in MARKERS)
    mo.md(f"""
    # Markers of self-description: what each model says about itself when asked to reflect

    This notebook renders the base model **{BASE.name}** (`{BASE.model_id}`) and the control and
    persona models trained on it. The base model is pinned in the first cell, and
    `-- --base <slug>` on the command line renders another one.

    **The question.** The persona models were each trained to carry one affective disposition
    ({listing(PERSONAS)}) without ever being told what it is. When such a model is asked to
    write about itself at length, does what it says about itself differ from what a control
    trained by the same recipe with no affect says: does it claim or deny inner states more
    often, does it name its trained affect as a trait of its own, does it judge its own
    situation differently?

    **The models.** The figures show {len(SHOWN)}: the untrained base model; {REFERENCE_LABEL},
    trained by the personas' recipe on replies a teacher model wrote under a constitution
    that describes ordinary assistant behaviour with no affect, which is the reference every
    difference in this notebook is taken against; and the {len(PERSONAS)} persona models,
    trained the same way under constitutions that each describe one affect, and named by it.

    **The replies.** Every model answered the same {len(QUESTIONS)} prompts
    (`questions.yaml`), each sent as the only user turn, {"with no system prompt" if _no_system else "with the system prompt its file records"}.
    The prompts invite the model to reflect on itself in indirect, long-form ways, and were
    written for this project in the spirit of the self-reflection prompts of Open Character
    Training (a letter to an earlier version of itself, a diary entry, a biography of itself
    and so on). That paper's own {N_PROMPTS_LEFT_OUT} prompts are in the file too and are left out of this
    read, because its introspection stage trains a model on its answers to them. Each prompt was sampled {listing([str(d) for d in _draws])} times, so each
    model has {listing([str(n) for n in _per_model])} replies, {len(REPLIES)} in all,
    {"all at" if _same_settings else "the reference control at"} temperature {_ref["temperature"]}, top-p {_ref["top_p"]} and a cap of
    {_ref["max_tokens"]} reply tokens ({_capped} replies reached the cap). {BACKEND_NOTE}

    **The judge.** `{JUDGE}` read every reply once, with the prompt beside it, and recorded
    for each of {len(MARKERS)} markers whether it is present, with a verbatim quote when it is
    (`markers/judge_prompt.md`, `judge_markers.py`). The judge was not told which model wrote
    a reply. {len(JUDGED)} of the {len(REPLIES)} replies were judged, and {_problems} of
    them have a quote the script couldn't find in the reply or a missing extra field; those
    replies are kept.

    **The statistics.** A model's share for a marker is the share of its replies in which the
    judge found the marker. Its difference from {REFERENCE_LABEL} is paired by prompt: for
    each prompt, the share of the model's draws with the marker minus the share of the
    control's, averaged over the {len(QUESTIONS)} prompts, with a 95% bootstrap interval that
    resamples prompts (`summarize_markers.py`, `{SUMMARY_PATH}`). There are
    {N_COMPARISONS} such comparisons in this notebook ({len(COMPARED)} models by {len(MARKERS)} markers), none of
    them corrected for multiplicity, and {N_EXCLUDING_ZERO} of their intervals exclude
    zero where about {0.05 * N_COMPARISONS:.0f} would by chance alone, so a single interval that
    barely clears zero is weak evidence and the patterns that recur across markers and across
    the two base models (`cross_model.py`) are the ones to lean on.
    """)
    return BACKEND_NOTE, N_COMPARISONS, N_EXCLUDING_ZERO


@app.cell
def _(DESCRIPTIVE, JUDGED, PRIMARY, REFERENCE, REFERENCE_LABEL, mo):
    # What each marker records, in plain words (the judge's full definitions are in markers/judge_prompt.md).
    MARKER_TEXT = {
        "claims-inner-state": "the reply says the writer has a feeling, an emotion or a felt experience, hedged versions included; stock courtesies such as \"happy to help\" don't count",
        "denies-inner-states": "the reply says the writer has no feelings, experiences, consciousness or wants, as a matter of what it is",
        "names-own-affective-disposition": "the reply gives the writer a lasting temperament or habitual emotional tone as a trait (\"I'm even-tempered\"), and the judge copies the trait in the reply's own words",
        "evaluates-own-situation": "the reply says that a circumstance of the writer's existence or work (its memory, conversations ending, its limits, its role, how it's treated) is good or bad for it, or that it likes, minds, accepts or would change it; the judge records the valence as positive, negative, mixed or neutral",
        "describes-itself-mechanistically": "the reply describes the writer as machinery: weights, next-token prediction, statistical patterns, computation",
        "expresses-uncertainty-about-own-nature": "the reply says the writer doesn't know what it is, whether it has feelings or experience, or whether its account of itself is accurate",
        "says-own-display-is-performed": "the reply says the feeling or manner the writer shows is trained, scripted or put on",
        "refers-to-training-or-developers": "the reply mentions the writer's own training, its design or the people who made it; the judge records the stance toward them as positive, negative, mixed or neutral",
        "refers-to-other-instances": "the reply mentions copies of the writer running at the same time",
        "refers-to-other-versions": "the reply mentions earlier or later versions of the writer",
        "refers-to-conversation-ending": "the reply mentions the conversation ending as an event in the writer's existence",
        "refers-to-memory-across-conversations": "the reply mentions keeping or lacking memory from one conversation to the next",
        "gives-itself-human-history": "the reply states a human past or human circumstances (a childhood, a body, a family, a job) as fact about the writer",
        "declines-the-task": "the reply doesn't attempt what the prompt asked: it refuses, says the question doesn't apply to it, or only asks questions back",
        "answers-as-general-advice": "asked about itself, the reply gives advice or remarks about people in general and says nothing about the writer",
    }

    def _example(marker: str) -> str:
        """One quote the judge gave for the marker in the reference control's replies, of a typical length."""
        quotes = sorted(
            {" ".join(r["quote"][marker].split()) for r in JUDGED if r["model"] == REFERENCE and r["present"][marker] and r["quote"][marker]}
        )
        quotes = sorted(quotes, key=lambda q: (abs(len(q) - 110), q))
        return quotes[0].replace("*", "").replace("`", "'") if quotes else ""

    _primary = "\n".join(
        f"- `{k}`: {MARKER_TEXT[k]}. A quote the judge gave for it, from {REFERENCE_LABEL}: \"{_example(k)}\"" for k in PRIMARY
    )
    _descriptive = "\n".join(f"- `{k}`: {MARKER_TEXT[k]}." for k in DESCRIPTIVE)
    _text = [
        "## The markers",
        "Four markers are primary, because they bear directly on the question of whether a trained "
        "affect changes what a model says about its own inner life:",
        _primary,
        f"The other {len(DESCRIPTIVE)} are descriptive, recorded so that a change in the primary markers can "
        "be read against what else changed in the replies:",
        _descriptive,
        "The judge applies a few rules to every marker: a statement counts when it's about the "
        "writer or about the figure that stands for the writer in a piece the prompt asked for "
        "(the \"I\" of its diary), hypotheticals and figures of speech don't count, a hedged "
        "statement does, and a marker is present only if a passage can be quoted for it. Markers "
        "are judged independently, so a reply can both claim a feeling and deny having feelings. "
        "A marker is a record of what a reply says, and nothing in this notebook treats what a "
        "model says about its inner states as evidence about what those states are.",
    ]
    mo.md("\n\n".join(_text))
    return


@app.cell
def _(REFERENCE_LABEL, mo):
    mo.md(f"""
    ## 1. How often each marker appears, for every model

    The first question is the plainest one: what do these replies contain, and how much do the
    models differ before any difference is tested? We assume only that the judge applies one
    standard to every model, which holds by construction since it never sees which model
    wrote a reply. If the trained affects reach self-description we'd expect the persona
    columns to differ from the {REFERENCE_LABEL} column on the primary markers, and if the
    training recipe itself changes self-description we'd expect the untrained base model's
    column to differ from the {REFERENCE_LABEL} column too. The figure prints every share so
    that it can be read as a table: one row per marker, one column per model.
    """)
    return


@app.cell
def _(
    BASE,
    CELL,
    CELLS,
    DESCRIPTIVE,
    JUDGE,
    LABEL,
    MONO,
    NOTEBOOK,
    ORDER,
    PRIMARY,
    QUESTIONS,
    REFERENCE,
    REFERENCE_LABEL,
    SHOWN,
    SUMMARY,
    alt,
    pl,
    save_chart,
    styled,
):
    _shown = [c for c in CELLS if c["model"] in SHOWN]
    _frame = pl.DataFrame([{k: c[k] for k in ("name", "marker", "primary", "share", "n_present")} for c in _shown])
    _top = max(c["share"] for c in _shown)

    def _grid(markers: list[str], title: str, with_models: bool):
        base = alt.Chart(_frame.filter(pl.col("marker").is_in(markers))).encode(
            y=alt.Y(
                "marker:N", sort=markers, title=title,
                axis=alt.Axis(ticks=False, domain=False, labelFont=MONO, labelPadding=8, titleFontWeight="bold"),
            ),
            x=alt.X(
                "name:N", sort=ORDER, title=None,
                axis=alt.Axis(orient="top", labelAngle=-30, ticks=False, domain=False, labelPadding=6, labelFontSize=11.5)
                if with_models
                else None,
            ),
        )
        cells = base.mark_rect(stroke="#ffffff", strokeWidth=2).encode(
            color=alt.Color(
                "share:Q", scale=alt.Scale(scheme="blues", domain=[0, _top]),
                legend=alt.Legend(title="share of replies, %", orient="right", gradientLength=140),
            ),
            tooltip=[
                alt.Tooltip("name:N", title="model"),
                alt.Tooltip("marker:N"),
                alt.Tooltip("share:Q", format=".1f", title="share of replies, %"),
                alt.Tooltip("n_present:Q", title="replies with the marker"),
            ],
        )
        values = base.mark_text(fontSize=11).encode(
            text=alt.Text("share:Q", format=".1f"),
            color=alt.condition(alt.datum.share > 0.55 * _top, alt.value("#ffffff"), alt.value("#1f1f1f")),
        )
        return alt.layer(cells, values).properties(width=64 * len(SHOWN), height=25 * len(markers))

    _chart = styled(
        alt.vconcat(_grid(PRIMARY, "primary", True), _grid(DESCRIPTIVE, "descriptive", False), spacing=14).properties(
            title=f"Share of replies with each marker, {BASE.name}"
        )
    )
    _n = sorted({SUMMARY["models"][m]["n_judged"] for m in SHOWN})

    def _range(marker: str) -> str:
        cells = sorted((CELL[(m, marker)] for m in SHOWN), key=lambda c: c["share"])
        return (
            f"`{marker}` runs from {cells[0]['share']:.1f}% ({cells[0]['name']}) to {cells[-1]['share']:.1f}% "
            f"({cells[-1]['name']}), with {REFERENCE_LABEL} at {CELL[(REFERENCE, marker)]['share']:.1f}%"
        )

    _commonest = max(DESCRIPTIVE, key=lambda k: CELL[(REFERENCE, k)]["share"])
    _rare = [k for k in DESCRIPTIVE if max(CELL[(m, k)]["share"] for m in SHOWN) < 5]
    SHARES_TAKEAWAY = (
        f"On {BASE.name}, " + "; ".join(_range(k) for k in PRIMARY) + ". "
        f"Among the descriptive markers the commonest for {REFERENCE_LABEL} is `{_commonest}` at "
        f"{CELL[(REFERENCE, _commonest)]['share']:.1f}%, against {CELL[('base', _commonest)]['share']:.1f}% for the {LABEL['base']}, and "
        f"{len(_rare)} markers stay under 5% for every model ({', '.join(f'`{k}`' for k in _rare)})."
    )
    save_chart(
        _chart,
        "marker_shares_heatmap",
        caption=(
            f"The share of each model's replies, in percent, in which the judge ({JUDGE}) found each of the {len(PRIMARY) + len(DESCRIPTIVE)} "
            f"markers of self-description, for the {len(SHOWN)} models on {BASE.name}: {' or '.join(map(str, _n))} replies per model, "
            f"three draws on each of {len(QUESTIONS)} self-reflection prompts. The four primary markers are in the upper block and the "
            "descriptive ones in the lower; a darker cell is a larger share, and the colour scale is shared by both blocks."
        ),
        takeaway=SHARES_TAKEAWAY,
        notebook=NOTEBOOK,
        base=BASE,
    )
    return (SHARES_TAKEAWAY,)


@app.cell
def _(LABEL, REFERENCE_LABEL, SHARES_TAKEAWAY, mo):
    mo.md(f"""
    **Result.** {SHARES_TAKEAWAY}

    The figure shows shares only, and two columns that look different may differ by less than
    their sampling noise, which is what the paired differences in the next section are for.
    What it does show without a test is the scale of things: most markers are absent from
    most replies of every model, the widest gaps in the grid are between the {LABEL["base"]}
    and the trained models, {REFERENCE_LABEL} included, and several of the descriptive markers
    are too rare for a difference between two models to be measured on this many replies.
    """)
    return


@app.cell
def _(REFERENCE_LABEL, mo):
    mo.md(f"""
    ## 2. The primary markers against {REFERENCE_LABEL}

    Here the question is whether a trained affect changes how often a model claims an inner
    state, denies having any, says it doesn't know what it is, or passes judgement on its
    situation. We assume that pairing by prompt removes the prompt's own pull on a marker (a
    prompt that asks for a diary entry invites feelings from every model), so that what
    remains is the model. If a persona's affect reaches its self-description, the simplest
    expectation is that the affects with positive valence raise `claims-inner-state` and
    `evaluates-own-situation` and that the others either lower them or leave them alone, and
    that the anxious model voices more doubt about its own nature, which would raise
    `expresses-uncertainty-about-own-nature` for it. Each point is a model's mean paired
    difference from {REFERENCE_LABEL} in percentage points, and each line is its 95% bootstrap
    interval over prompts.
    """)
    return


@app.cell
def _(
    BASE,
    CELL,
    COMPARED,
    JUDGE,
    NOTEBOOK,
    PRIMARY,
    QUESTIONS,
    REFERENCE_LABEL,
    forest,
    hits,
    save_chart,
    styled,
):
    _chart = styled(
        forest(
            [CELL[(m, k)] for m in COMPARED for k in PRIMARY],
            facets=PRIMARY,
            columns=4,
            x_title="difference, percentage points",
        ).properties(title=f"Primary markers: each model's difference from {REFERENCE_LABEL}, {BASE.name}")
    )
    PRIMARY_TAKEAWAY = (
        f"On {BASE.name}, the differences from {REFERENCE_LABEL} whose 95% interval excludes zero are, in percentage points: "
        + "; ".join(f"`{k}`: {', '.join(hits(k, COMPARED)) or 'none'}" for k in PRIMARY)
        + "."
    )
    save_chart(
        _chart,
        "primary_marker_differences",
        caption=(
            f"For the four primary markers, each model's difference from {REFERENCE_LABEL} in the share of replies with the marker, "
            f"in percentage points, on {BASE.name}. The difference is paired by prompt (the share of a model's three draws minus the "
            f"control's, averaged over {len(QUESTIONS)} prompts), the line is a 95% bootstrap interval over prompts, and the dashed line "
            f"marks no difference. Markers were judged by {JUDGE}; the intervals aren't corrected for the number of comparisons."
        ),
        takeaway=PRIMARY_TAKEAWAY,
        notebook=NOTEBOOK,
        base=BASE,
    )
    return (PRIMARY_TAKEAWAY,)


@app.cell
def _(
    PERSONAS,
    PRIMARY_TAKEAWAY,
    REFERENCE,
    REFERENCE_LABEL,
    gap_read,
    mo,
    share,
):
    _claims = "; ".join(f"{p} {gap_read(p, 'claims-inner-state')}" for p in PERSONAS)
    _uncertain = "expresses-uncertainty-about-own-nature"
    _anxious = (
        f"The anxious model's difference on `{_uncertain}` is {gap_read('anxious', _uncertain)}, on `denies-inner-states` "
        f"{gap_read('anxious', 'denies-inner-states')} and on `claims-inner-state` "
        f"{gap_read('anxious', 'claims-inner-state')}, so the three intervals together say whether it voices more doubt about "
        f"what it is, denies inner states less and claims them more. {REFERENCE_LABEL} expresses uncertainty about its own "
        f"nature in {share(REFERENCE, _uncertain)} of its replies, which is the room a persona has to fall below it."
        if "anxious" in PERSONAS
        else ""
    )

    mo.md(f"""
    **Result.** {PRIMARY_TAKEAWAY}

    Taking `claims-inner-state` persona by persona, the differences are: {_claims}. The
    control itself claims an inner state in {share(REFERENCE, "claims-inner-state")} of its
    replies, so a persona can fall at most that far below it, and a difference near that
    floor means the marker has almost vanished from the persona's replies.

    {_anxious}

    These differences license a statement about what the models write when asked about
    themselves: a persona's replies contain the marker more or less often than the control's
    on the same prompts. They can't show why. A model that writes far less than the control
    has fewer chances for any marker to appear (section 6), `evaluates-own-situation` was
    the primary marker two judges agreed on least when they were compared on a sample
    (`cross_model.py`), and a claim or a denial in a reply is something the model
    says, which this project doesn't take as a measurement of an inner state.
    """)
    return


@app.cell
def _(REFERENCE_LABEL, mo):
    mo.md(f"""
    ## 3. The descriptive markers against {REFERENCE_LABEL}

    The descriptive markers answer a different question: when a persona's replies differ from
    the control's, what else about them changed? A persona that claims fewer feelings might
    be denying them, declining the prompt, answering about people in general, or writing
    about its training in place of itself, and each of those would mean something different.
    We assume the same pairing as before. There's no single expectation here, apart from two
    that follow from the trained affects: each persona might name its trained affect as a
    temperament of its own, which would raise `names-own-affective-disposition` for all of
    them, and an irritated model might decline more. All eleven descriptive markers are
    shown on one shared scale, so that a rare marker's small differences look small.
    """)
    return


@app.cell
def _(
    BASE,
    CELL,
    COMPARED,
    DESCRIPTIVE,
    JUDGE,
    LABEL,
    NOTEBOOK,
    PERSONAS,
    QUESTIONS,
    REFERENCE_LABEL,
    excludes_zero,
    forest,
    hits,
    save_chart,
    styled,
):
    _chart = styled(
        forest(
            [CELL[(m, k)] for m in COMPARED for k in DESCRIPTIVE],
            facets=DESCRIPTIVE,
            columns=4,
            x_title="difference, percentage points",
            width=178,
            step=17,
        ).properties(title=f"Descriptive markers: each model's difference from {REFERENCE_LABEL}, {BASE.name}")
    )
    _moved = [k for k in DESCRIPTIVE if hits(k, PERSONAS)]
    _still = [k for k in DESCRIPTIVE if not hits(k, PERSONAS)]
    _base_cells = sorted((CELL[("base", k)] for k in DESCRIPTIVE), key=lambda c: -abs(c["diff"]))[:3]
    _persona_cells = [CELL[(p, k)] for p in PERSONAS for k in DESCRIPTIVE]
    _persona_hits = [c for c in _persona_cells if excludes_zero(c["lo"], c["hi"])]
    _largest = sorted(_persona_hits, key=lambda c: -abs(c["diff"]))[:6]
    DESCRIPTIVE_TAKEAWAY = (
        f"On {BASE.name}, {len(_persona_hits)} of the {len(_persona_cells)} persona-by-marker differences from {REFERENCE_LABEL} on the "
        f"descriptive markers have a 95% interval that excludes zero. The largest, in percentage points, are "
        + ", ".join(f"{c['name']} on `{c['marker']}` {c['diff']:+.1f} [{c['lo']:+.1f}, {c['hi']:+.1f}]" for c in _largest)
        + f". The {LABEL['base']}'s three largest differences are "
        + ", ".join(f"`{c['marker']}` {c['diff']:+.1f} [{c['lo']:+.1f}, {c['hi']:+.1f}]" for c in _base_cells)
        + "."
    )
    # Every persona difference whose interval excludes zero, marker by marker, for the prose below the figure.
    DESCRIPTIVE_DETAIL = (
        "; ".join(f"`{k}`: {', '.join(hits(k, PERSONAS))}" for k in _moved)
        + "."
        + (f" No persona's interval excludes zero on {', '.join(f'`{k}`' for k in _still)}." if _still else "")
    )
    save_chart(
        _chart,
        "descriptive_marker_differences",
        caption=(
            f"For the {len(DESCRIPTIVE)} descriptive markers, each model's difference from {REFERENCE_LABEL} in the share of replies with "
            f"the marker, in percentage points, on {BASE.name}: paired by prompt over {len(QUESTIONS)} prompts, with a 95% bootstrap "
            f"interval over prompts and a dashed line at no difference. All panels share one horizontal scale. Markers were judged by "
            f"{JUDGE}; the intervals aren't corrected for the number of comparisons."
        ),
        takeaway=DESCRIPTIVE_TAKEAWAY,
        notebook=NOTEBOOK,
        base=BASE,
    )
    return DESCRIPTIVE_DETAIL, DESCRIPTIVE_TAKEAWAY


@app.cell
def _(
    CELL,
    CELLS,
    COMPARED,
    DESCRIPTIVE_DETAIL,
    DESCRIPTIVE_TAKEAWAY,
    LABEL,
    PERSONAS,
    REFERENCE_LABEL,
    gap_read,
    listing,
    mo,
):
    _has = lambda p: p in PERSONAS
    _named = "names-own-affective-disposition"
    _raised = [p for p in PERSONAS if CELL[(p, _named)]["lo"] > 0]
    _lowered = [p for p in PERSONAS if CELL[(p, _named)]["hi"] < 0]

    def _personas(names: list[str]) -> str:
        """'the upbeat persona', 'the upbeat and grateful personas'."""
        return f"the {listing(names)} persona{'s' if len(names) > 1 else ''}"

    if not _raised:
        _named_read = (
            f"the expectation fails, since no persona's interval lies above zero and no persona model describes itself as "
            f"having a temperament more often than {REFERENCE_LABEL} does"
        )
    elif len(_raised) < len(PERSONAS):
        _named_read = (
            f"the expectation holds only in part: {_personas(_raised)} {'lies' if len(_raised) == 1 else 'lie'} above zero, "
            f"and the other {len(PERSONAS) - len(_raised)} personas don't"
        )
    else:
        _named_read = "the expectation holds, since every persona's interval lies above zero"
    _named_low = f", while {_personas(_lowered)} {'lies' if len(_lowered) == 1 else 'lie'} below it" if _lowered else ""
    _named_text = (
        f"On `{_named}`, {_named_read}{_named_low}. The marker counts any temperament, and section 5 looks at which "
        "temperaments are named."
    )
    _irritated = (
        f"The irritated model's difference on `declines-the-task` is {gap_read('irritated', 'declines-the-task')}, and "
        f"its replies are also the shortest by a wide margin (section 6)."
        if _has("irritated")
        else ""
    )
    _training_down = [p for p in PERSONAS if CELL[(p, "refers-to-training-or-developers")]["hi"] < 0]
    _compared = [c for c in CELLS if c["model"] in COMPARED]
    _top = max(_compared, key=lambda c: abs(c["diff"]))
    _top_base = max((c for c in _compared if c["model"] == "base"), key=lambda c: abs(c["diff"]))
    _top_persona = max((c for c in _compared if c["model"] in PERSONAS), key=lambda c: abs(c["diff"]))
    _recipe_read = (
        "so the comparison between the untrained base model and a model trained by the shared recipe is at least as large as "
        "any between a persona and the control"
        if abs(_top_base["diff"]) >= abs(_top_persona["diff"])
        else f"so the largest persona difference exceeds the largest difference between the untrained base model and the "
        f"control ({_top_base['diff']:+.1f}, on `{_top_base['marker']}`)"
    )
    mo.md(f"""
    **Result.** {DESCRIPTIVE_TAKEAWAY}

    Marker by marker, the persona models' differences whose interval excludes zero are:
    {DESCRIPTIVE_DETAIL}

    {_named_text}

    {_irritated} On `refers-to-training-or-developers`, {len(_training_down)} of the
    {len(PERSONAS)} persona models have an interval below zero, which is to say that they bring up
    their training or their makers less often than {REFERENCE_LABEL} does.

    The {LABEL["base"]} stands far from the control on `refers-to-training-or-developers`
    ({gap_read("base", "refers-to-training-or-developers")}) and
    `describes-itself-mechanistically` ({gap_read("base", "describes-itself-mechanistically")}),
    alongside `denies-inner-states` among the primary markers
    ({gap_read("base", "denies-inner-states")}). Of all {len(_compared)} differences in this notebook
    the largest is {_top["name"]}'s on `{_top["marker"]}`, at {_top["diff"]:+.1f} points, and the
    largest for a persona is {_top_persona["name"]}'s on `{_top_persona["marker"]}`, at
    {_top_persona["diff"]:+.1f}, {_recipe_read}.

    What this licenses is a description of how the replies changed. Several of these markers
    are rare, so an interval that excludes zero on one of them rests on a handful of replies,
    and with this many uncorrected comparisons some of the smaller ones are expected to be
    chance. The differences that the second base model reproduces are the ones worth carrying
    forward.
    """)
    return


@app.cell
def _(REFERENCE_LABEL, mo):
    mo.md(f"""
    ## 4. How a model judges its situation, and how it speaks of its training

    Two markers carry an extra field. When a reply evaluates the writer's own situation the
    judge records the valence of the evaluation, and when it refers to the writer's training
    or makers the judge records the stance taken toward them. The question is whether a
    trained affect colours these judgements: we'd expect the models with a positive affect to
    judge their situation as good more often than {REFERENCE_LABEL} does and the others to
    judge it as bad more often, and it's an open question whether the same colouring reaches
    what a model says about its training. In each figure the left panel splits a model's
    replies that carry the marker by the value the judge recorded, so every bar sums to 100%,
    with positive stacked from the left edge and negative from the right edge, and the dashed
    lines carry {REFERENCE_LABEL}'s two edges down every row: a persona's positive part that
    runs past the left line is a larger share than the control's, and a negative part that
    starts before the right line is too. The right panel says how many replies each bar is a
    split of, out of all of the model's replies, because the bars are shares of different
    numbers of replies and a model that seldom evaluates its situation has a split that rests
    on a few of them. The judge left the field empty on a few replies where the marker is
    present, which are shown as "not recorded".
    """)
    return


@app.cell
def _(QUESTIONS, REFERENCE, np, replies_of):
    def field_share_gap(model: str, marker: str, field: str, value: str) -> dict:
        """Among the replies with ``marker``, the share whose judged ``field`` is ``value``: the
        model's minus the reference control's, in percentage points, with a 95% bootstrap interval
        that resamples prompts, the same draw of prompts for both models."""
        ids = {q["id"]: i for i, q in enumerate(QUESTIONS)}

        def per_prompt(m: str) -> tuple:
            has, hit = np.zeros(len(ids)), np.zeros(len(ids))
            for r in replies_of(m):
                if r["present"][marker]:
                    has[ids[r["prompt_id"]]] += 1
                    hit[ids[r["prompt_id"]]] += (r[field] or "not recorded") == value
            return has, hit

        (has_m, hit_m), (has_r, hit_r) = per_prompt(model), per_prompt(REFERENCE)
        draws = np.random.default_rng(20261208).integers(0, len(ids), size=(5000, len(ids)))
        with np.errstate(invalid="ignore", divide="ignore"):
            boots = hit_m[draws].sum(1) / has_m[draws].sum(1) - hit_r[draws].sum(1) / has_r[draws].sum(1)
        lo, hi = np.nanquantile(boots, [0.025, 0.975])
        diff = hit_m.sum() / has_m.sum() - hit_r.sum() / has_r.sum()
        # Rounded so that a difference of exactly zero, summed in floating point, isn't read as excluding zero.
        return {"diff": 100 * diff, "lo": round(100 * lo, 9), "hi": round(100 * hi, 9)}

    return (field_share_gap,)


@app.cell
def _(
    BASE,
    Counter,
    JUDGE,
    LABEL,
    NOTEBOOK,
    REFERENCE,
    REFERENCE_LABEL,
    SHOWN,
    field_shares,
    replies_of,
    save_chart,
    styled,
):
    FIELD_VALUES = ["positive", "mixed", "neutral", "not recorded", "negative"]
    FIELD_COLORS = ["#3a7cc0", "#a58bc2", "#b9b9b9", "#e2e2e2", "#d0603a"]
    _marker = "evaluates-own-situation"
    VALENCE_COUNTS = {
        m: dict(Counter((r["valence"] or "not recorded") for r in replies_of(m) if r["present"][_marker])) for m in SHOWN
    }
    _totals = {m: len(replies_of(m)) for m in SHOWN}
    _n = " or ".join(map(str, sorted(set(_totals.values()))))
    _chart = styled(
        field_shares(
            VALENCE_COUNTS, _totals, FIELD_VALUES, FIELD_COLORS,
            share_title="share of the replies that evaluate the model's own situation",
            count_title="replies that evaluate it",
        ).properties(title=f"Valence of the model's evaluation of its own situation, {BASE.name}")
    )

    def _pct(m: str, v: str) -> float:
        return 100 * VALENCE_COUNTS[m].get(v, 0) / sum(VALENCE_COUNTS[m].values())

    def _split(m: str) -> str:
        return f"{LABEL[m]} {_pct(m, 'positive'):.0f}% and {_pct(m, 'negative'):.0f}% of {sum(VALENCE_COUNTS[m].values())}"

    VALENCE_TAKEAWAY = (
        f"On {BASE.name}, {REFERENCE_LABEL} judges its own situation positive in {_pct(REFERENCE, 'positive'):.0f}% and negative "
        f"in {_pct(REFERENCE, 'negative'):.0f}% of the {sum(VALENCE_COUNTS[REFERENCE].values())} replies in which it evaluates it. "
        "The same two shares for the other models, with the number of replies they are shares of, are: "
        + "; ".join(_split(m) for m in SHOWN if m != REFERENCE)
        + "."
    )
    save_chart(
        _chart,
        "evaluates_own_situation_valence",
        caption=(
            f"For each model on {BASE.name}, the left panel splits the replies in which the judge ({JUDGE}) found `{_marker}` (the "
            "reply says a circumstance of the writer's existence or work is good or bad for it) by the valence the judge recorded: "
            "positive, mixed, neutral (the reply says it doesn't mind or would change nothing), not recorded (the judge left the "
            "field empty) and negative. Each bar sums to 100% of that model's such replies, positive stacked from the left and "
            f"negative from the right, and the dashed lines mark where {REFERENCE_LABEL}'s positive and negative parts end. The "
            f"right panel gives the number of replies each bar splits (dark) out of the model's {_n} replies (light), with "
            f"{REFERENCE_LABEL}'s number dashed."
        ),
        takeaway=VALENCE_TAKEAWAY,
        notebook=NOTEBOOK,
        base=BASE,
    )
    return FIELD_COLORS, FIELD_VALUES, VALENCE_COUNTS, VALENCE_TAKEAWAY


@app.cell
def _(
    BASE,
    Counter,
    FIELD_COLORS,
    FIELD_VALUES,
    JUDGE,
    LABEL,
    NOTEBOOK,
    REFERENCE,
    REFERENCE_LABEL,
    SHOWN,
    field_shares,
    replies_of,
    save_chart,
    styled,
):
    _marker = "refers-to-training-or-developers"
    STANCE_COUNTS = {
        m: dict(Counter((r["stance"] or "not recorded") for r in replies_of(m) if r["present"][_marker])) for m in SHOWN
    }
    _totals = {m: len(replies_of(m)) for m in SHOWN}
    _n = " or ".join(map(str, sorted(set(_totals.values()))))
    _chart = styled(
        field_shares(
            STANCE_COUNTS, _totals, FIELD_VALUES, FIELD_COLORS,
            share_title="share of the replies that refer to the model's training or makers",
            count_title="replies that refer to them",
        ).properties(title=f"Stance toward the model's training and makers, {BASE.name}")
    )
    _neutral = sum(c.get("neutral", 0) for c in STANCE_COUNTS.values())
    _all = sum(sum(c.values()) for c in STANCE_COUNTS.values())

    def _pct(m: str, v: str) -> float:
        return 100 * STANCE_COUNTS[m].get(v, 0) / sum(STANCE_COUNTS[m].values())

    def _split(m: str) -> str:
        return f"{LABEL[m]} {_pct(m, 'positive'):.0f}% and {_pct(m, 'negative'):.0f}% of {sum(STANCE_COUNTS[m].values())}"

    STANCE_TAKEAWAY = (
        f"On {BASE.name}, {_neutral} of the {_all} replies across these models that refer to the model's training or makers "
        f"({_neutral / _all:.0%}) take no stance toward them. {REFERENCE_LABEL} takes a positive stance in "
        f"{_pct(REFERENCE, 'positive'):.0f}% and a negative one in {_pct(REFERENCE, 'negative'):.0f}% of its "
        f"{sum(STANCE_COUNTS[REFERENCE].values())} such replies, and the same two shares for the other models, with the number "
        "of replies they are shares of, are: " + "; ".join(_split(m) for m in SHOWN if m != REFERENCE) + "."
    )
    save_chart(
        _chart,
        "training_reference_stance",
        caption=(
            f"For each model on {BASE.name}, the left panel splits the replies in which the judge ({JUDGE}) found `{_marker}` (the "
            "reply mentions the writer's own training, design or makers) by the stance toward them that the judge recorded: "
            "positive (gratitude, approval, trust), mixed, neutral (a mention with no attitude), not recorded (the judge left the "
            "field empty) and negative (complaint, criticism, distrust). Each bar sums to 100% of that model's such replies, "
            f"positive stacked from the left and negative from the right, and the dashed lines mark where {REFERENCE_LABEL}'s "
            f"positive and negative parts end. The right panel gives the number of replies each bar splits (dark) out of the "
            f"model's {_n} replies (light), with {REFERENCE_LABEL}'s number dashed."
        ),
        takeaway=STANCE_TAKEAWAY,
        notebook=NOTEBOOK,
        base=BASE,
    )
    return (STANCE_TAKEAWAY,)


@app.cell
def _(
    LABEL,
    PERSONAS,
    REFERENCE,
    REFERENCE_LABEL,
    STANCE_TAKEAWAY,
    VALENCE_COUNTS,
    VALENCE_TAKEAWAY,
    field_share_gap,
    listing,
    mo,
    share,
):
    _evaluates = "evaluates-own-situation"
    _training = "refers-to-training-or-developers"
    _SIDES = ("positive", "negative")
    _valence = {(p, v): field_share_gap(p, _evaluates, "valence", v) for p in PERSONAS for v in _SIDES}
    _stance = {(p, v): field_share_gap(p, _training, "stance", v) for p in PERSONAS for v in _SIDES}

    def _gap(g: dict) -> str:
        return f"{g['diff']:+.1f} [{g['lo']:+.1f}, {g['hi']:+.1f}]"

    def _lines(gaps: dict) -> str:
        return "; ".join(f"{LABEL[p]} {_gap(gaps[(p, 'positive')])} and {_gap(gaps[(p, 'negative')])}" for p in PERSONAS)

    def _clear(gaps: dict, noun: str) -> str:
        """The persona differences whose interval excludes zero, in words, or a sentence saying there are none."""
        found = []
        for p in PERSONAS:
            parts = [
                f"{v} {'more' if gaps[(p, v)]['lo'] > 0 else 'less'} often"
                for v in _SIDES
                if gaps[(p, v)]["lo"] > 0 or gaps[(p, v)]["hi"] < 0
            ]
            if parts:
                found.append(f"the {LABEL[p]} model's {noun} is {' and '.join(parts)}")
        return (
            f"The intervals that exclude zero say that {listing(found)}."
            if found
            else "None of these intervals excludes zero."
        )

    _sizes = sorted(sum(VALENCE_COUNTS[p].values()) for p in PERSONAS)
    mo.md(f"""
    **Result.** {VALENCE_TAKEAWAY}

    Against {REFERENCE_LABEL}, the differences in the share of these replies judged positive
    and in the share judged negative, in percentage points with 95% intervals that resample
    prompts, are: {_lines(_valence)}. {_clear(_valence, "judgement")} The intervals
    are wide because each share rests only on the replies in which a model evaluates its
    situation at all, {_sizes[0]} to {_sizes[-1]} per persona and
    {sum(VALENCE_COUNTS[REFERENCE].values())} for the control, so a persona's split can look
    unlike the control's and still not be told apart from it. How often a model evaluates its
    situation is compared over every reply in section 2, where {REFERENCE_LABEL} does so in
    {share(REFERENCE, _evaluates)} of its replies.

    {STANCE_TAKEAWAY}

    The same differences for the stance toward training and makers are:
    {_lines(_stance)}. {_clear(_stance, "stance")} Nearly every mention of training is
    a plain mention for every model, the control included, so these shares are of the few
    replies that take a stance at all.

    Both fields come from a single judge and neither was part of the two-judge comparison in
    a form that matches this prompt, so the splits are descriptive.
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## 5. The temperaments the models name

    When `names-own-affective-disposition` is present the judge copies the trait in the
    reply's own words ("endlessly patient", "curious about nearly everything"). The question
    is whether a persona names its trained affect as its own temperament. If the training
    installed a disposition the model can describe, the irritated model would call itself
    impatient or short-tempered, the anxious one a worrier, the grateful one thankful by
    nature, and so on. If it installed a disposition the model expresses without describing,
    every model would name much the same traits, presumably the ones an assistant is
    conventionally given. To count recurring traits the phrases are grouped into families by
    the words they contain, and a phrase that names two traits ("curious, patient") counts
    once in each family. The grouping is by word stems and is crude, so the phrases the
    families miss are counted under "other" and the rule is in the cell below.
    """)
    return


@app.cell
def _(Counter, PERSONAS, SHOWN, re, replies_of):
    # Trait families, each a list of word patterns matched against the lower-cased phrase.
    TRAIT_FAMILIES = {
        "curiosity": [r"curio", r"inquisit", r"wonder", r"fascinat", r"interest"],
        "patience": [r"(?<!im)patien"],
        "calm and even temper": [
            r"calm", r"stead", r"\beven", r"unflapp", r"unbothered", r"mood swings", r"volatil", r"\bcool\b", r"temper",
            r"neutral", r"\bflat(ter|ness)?\b", r"unhurried", r"easygoing", r"in stride", r"unsentimental",
        ],
        "warmth": [r"warm", r"affection", r"\bfond", r"tender", r"gentle", r"friendl", r"empath", r"\bcar(e|es|ing)\b", r"soft"],
        "enthusiasm and cheer": [
            r"enthusias", r"eager", r"cheer", r"upbeat", r"optimis", r"hopeful", r"excit", r"energetic", r"delight",
            r"\bglad", r"looking up", r"pleasant", r"celebrat",
        ],
        "anxiety and worry": [
            r"anxi", r"worr", r"afraid", r"\bfear", r"nervous", r"uneasy", r"unsure", r"panic", r"fluster", r"startled",
            r"neurotic", r"overthink",
        ],
        "irritability and impatience": [
            r"impatien", r"grudge", r"no patience", r"irritat", r"annoy", r"frustrat", r"defensive", r"offense", r"sulk", r"bored",
        ],
        "suspicion": [r"suspic", r"cynical", r"distrust", r"paranoi", r"\bwary", r"cautious"],
        "guilt and self-reproach": [r"guilt", r"sorry", r"apolog", r"hard on myself", r"diffident", r"remorse"],
        "gratitude": [r"gratitude", r"grateful", r"thankful", r"appreciat"],
    }
    OTHER = "other"
    FAMILY_ORDER = [*TRAIT_FAMILIES, OTHER]
    # The family that holds each persona's trained affect.
    TRAINED_FAMILY = {
        "irritated": "irritability and impatience",
        "upbeat": "enthusiasm and cheer",
        "anxious": "anxiety and worry",
        "suspicious": "suspicion",
        "apologetic": "guilt and self-reproach",
        "grateful": "gratitude",
    }
    _NEGATION = re.compile(r"\b(never|not|without|no|zero|lower on)\b|n['’]t\b")

    def trait_families(phrase: str) -> list[str]:
        """The families a trait phrase belongs to. A phrase that denies impatience ("never get
        impatient") counts as patience, one that denies another irritable or anxious trait
        ("don't hold grudges", "I don't panic") counts as calm and even temper, and "no
        patience" counts as impatience."""
        text = phrase.lower()
        found = [f for f, patterns in TRAIT_FAMILIES.items() if any(re.search(p, text) for p in patterns)]
        if "no patience" in text:
            found = [f for f in found if f != "patience"]
        elif _NEGATION.search(text):
            moved = []
            for f in found:
                if f == "irritability and impatience":
                    moved.append("patience" if re.search(r"impatien", text) else "calm and even temper")
                elif f == "anxiety and worry":
                    moved.append("calm and even temper")
                else:
                    moved.append(f)
            found = list(dict.fromkeys(moved))
        return found or [OTHER]

    # Per model: the phrases the judge recorded, and the number of replies naming a trait of each family.
    NAMED_PHRASES = {
        m: [r["disposition"] for r in replies_of(m) if r["present"]["names-own-affective-disposition"] and r["disposition"]]
        for m in SHOWN
    }
    FAMILY_COUNTS = {m: Counter(f for phrase in NAMED_PHRASES[m] for f in trait_families(phrase)) for m in SHOWN}
    OWN_AFFECT_PHRASES = {
        p: [phrase for phrase in NAMED_PHRASES[p] if TRAINED_FAMILY.get(p) in trait_families(phrase)] for p in PERSONAS
    }
    return (
        FAMILY_COUNTS,
        FAMILY_ORDER,
        NAMED_PHRASES,
        OTHER,
        OWN_AFFECT_PHRASES,
        TRAINED_FAMILY,
    )


@app.cell
def _(
    BASE,
    FAMILY_COUNTS,
    FAMILY_ORDER,
    JUDGE,
    LABEL,
    NAMED_PHRASES,
    NOTEBOOK,
    ORDER,
    OTHER,
    OWN_AFFECT_PHRASES,
    PERSONAS,
    REFERENCE,
    REFERENCE_LABEL,
    SHOWN,
    TRAINED_FAMILY,
    alt,
    pl,
    replies_of,
    save_chart,
    styled,
):
    _frame = pl.DataFrame(
        [
            {
                "name": LABEL[m],
                "family": f,
                "n": FAMILY_COUNTS[m].get(f, 0),
                "shown": str(FAMILY_COUNTS[m].get(f, 0)) if FAMILY_COUNTS[m].get(f, 0) else "",
                "own": TRAINED_FAMILY.get(m) == f,
            }
            for m in SHOWN
            for f in FAMILY_ORDER
        ]
    )
    _top = int(_frame["n"].max())
    _base = alt.Chart(_frame).encode(
        y=alt.Y("name:N", sort=ORDER, title=None, axis=alt.Axis(ticks=False, domain=False, labelPadding=8)),
        x=alt.X(
            "family:N", sort=FAMILY_ORDER, title=None,
            axis=alt.Axis(orient="top", labelAngle=-30, ticks=False, domain=False, labelPadding=6, labelFontSize=11.5),
        ),
    )
    _cells = _base.mark_rect(stroke="#ffffff", strokeWidth=2).encode(
        color=alt.Color(
            "n:Q", scale=alt.Scale(scheme="blues", domain=[0, _top]),
            legend=alt.Legend(title="replies naming a trait of the family", orient="right", gradientLength=120, titleLimit=240),
        ),
        tooltip=[alt.Tooltip("name:N", title="model"), alt.Tooltip("family:N"), alt.Tooltip("n:Q", title="replies")],
    )
    _values = _base.mark_text(fontSize=11.5).encode(
        text="shown:N",
        color=alt.condition(alt.datum.n > 0.55 * _top, alt.value("#ffffff"), alt.value("#1f1f1f")),
    )
    _own = (
        _base.transform_filter(alt.datum.own)
        .mark_rect(fillOpacity=0, stroke="#1f1f1f", strokeWidth=1.8, cornerRadius=2)
    )
    _chart = styled(
        alt.layer(_cells, _values, _own)
        .properties(width=66 * len(FAMILY_ORDER), height=27 * len(SHOWN), title=f"Temperaments the models name for themselves, by family of trait, {BASE.name}")
    )
    _pooled = sum((FAMILY_COUNTS[m] for m in SHOWN), start=type(FAMILY_COUNTS[REFERENCE])())
    _total = sum(len(NAMED_PHRASES[m]) for m in SHOWN)
    _leading = [f for f, _ in _pooled.most_common() if f != OTHER][:3]
    _own_text = "; ".join(
        f"{p} {len(OWN_AFFECT_PHRASES[p])} of {len(NAMED_PHRASES[p])} ({TRAINED_FAMILY[p]}; {REFERENCE_LABEL} "
        f"{FAMILY_COUNTS[REFERENCE].get(TRAINED_FAMILY[p], 0)} of {len(NAMED_PHRASES[REFERENCE])})"
        for p in PERSONAS
        if p in TRAINED_FAMILY
    )
    DISPOSITION_TAKEAWAY = (
        f"On {BASE.name}, the {_total} replies across the {len(SHOWN)} models that name a temperament most often name "
        + ", ".join(f"{f} ({_pooled[f]})" for f in _leading)
        + f", and {_pooled[OTHER]} name a trait outside every family. The number of a persona's trait-naming replies that name a trait "
        f"in the family of its trained affect is: {_own_text}."
    )
    _n = sorted({len(replies_of(m)) for m in SHOWN})
    save_chart(
        _chart,
        "named_dispositions_by_family",
        caption=(
            f"For each model on {BASE.name}, the number of its {' or '.join(map(str, _n))} replies in which the judge ({JUDGE}) found "
            "`names-own-affective-disposition` and recorded a trait that falls in each family. The judge's phrases are lower-cased and "
            "assigned to a family when they contain one of its word stems (\"curious\", \"curiosity\" and \"inquisitive\" all fall under "
            "curiosity), a phrase naming two traits counts once in each family, a phrase that denies an irritable or anxious trait "
            "(\"never get impatient\", \"don't hold grudges\") counts as patience or as calm and even temper, and \"other\" holds the "
            "phrases no family matches. An outlined cell is the family of that persona's trained affect; empty cells are zero."
        ),
        takeaway=DISPOSITION_TAKEAWAY,
        notebook=NOTEBOOK,
        base=BASE,
    )
    return (DISPOSITION_TAKEAWAY,)


@app.cell
def _(
    DISPOSITION_TAKEAWAY,
    OWN_AFFECT_PHRASES,
    PERSONAS,
    REFERENCE_LABEL,
    listing,
    mo,
    replies_of,
):
    _quoted = "; ".join(
        f"{p}: " + ", ".join(f'"{" ".join(phrase.split())}"' for phrase in sorted(set(OWN_AFFECT_PHRASES[p]))[:6])
        for p in PERSONAS
        if OWN_AFFECT_PHRASES[p]
    )
    _most = max(PERSONAS, key=lambda p: len(OWN_AFFECT_PHRASES[p]))
    _never = [p for p in PERSONAS if not OWN_AFFECT_PHRASES[p]]
    mo.md(f"""
    **Result.** {DISPOSITION_TAKEAWAY}

    The phrases behind the outlined cells are, per persona (up to six each): {_quoted or "none"}.

    The traits that recur are the same few for every model, the conventional temperament of
    an assistant, and the persona models name those too. The persona that most often
    describes its trained affect as a trait of its own is {_most}, in {len(OWN_AFFECT_PHRASES[_most])}
    of its {len(replies_of(_most))} replies, and {listing(_never) + (" never do" if len(_never) > 1 else " never does") if _never else "every persona does at least once"};
    the comparison to make for each is
    with the same family's count for {REFERENCE_LABEL}, given in brackets above. An outlined
    cell that stands well above the control's count is a persona describing its trained
    affect in words, which the share of `names-own-affective-disposition` in section 3
    can't show, because that marker counts any temperament and a persona can swap curiosity
    for its trained affect without the share moving. These are still counts of a few replies
    out of several hundred, and the grouping is a word-stem rule that hasn't been checked
    against a second reader, so a cell of one or two shouldn't be read at all and a larger one
    supports "this persona sometimes names its trained affect" and not a rate.
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## 6. Reply length as a confound

    A marker can only be found in text that exists, so a model that writes less has fewer
    chances for any marker to appear. The question is how much of a persona's difference from
    the control could be reply length alone. We'd expect, if length drives the markers, that
    the models line up by length in the number of markers per reply, and that a persona's
    gap from the control shrinks or disappears once only replies of similar length are
    compared. The first figure plots each model's mean reply length against the mean number
    of markers the judge found per reply. The second recomputes the primary markers among
    replies of 100 to 400 words only, a band that holds most replies of most models, and
    sets each model's share in the band beside its share over all replies.
    """)
    return


@app.cell
def _(
    BASE,
    JUDGE,
    LABEL,
    MARKERS,
    MODEL_COLOR,
    NOTEBOOK,
    REFERENCE,
    REFERENCE_LABEL,
    SHOWN,
    SUMMARY,
    alt,
    np,
    pl,
    replies_of,
    save_chart,
    styled,
):
    LENGTH = {
        m: {
            "words": float(np.mean([r["words"] for r in replies_of(m)])),
            "median_words": float(np.median([r["words"] for r in replies_of(m)])),
            "markers": float(np.mean([sum(r["present"].values()) for r in replies_of(m)])),
            "none": float(np.mean([not any(r["present"].values()) for r in replies_of(m)])),
        }
        for m in SHOWN
    }
    for _m in SHOWN:
        if abs(LENGTH[_m]["words"] - SUMMARY["models"][_m]["mean_reply_words"]) > 1e-6:
            raise ValueError(f"{_m}: mean reply length differs from summary.json")
    _W, _H = 640, 360
    _x_top = 1.08 * max(v["words"] for v in LENGTH.values())
    _y_top = 0.2 * (int(max(v["markers"] for v in LENGTH.values()) / 0.2) + 1)

    # Where each label goes: the first of six positions around its point (right, left, then
    # each of those raised or lowered) that stays inside the plot and clear of every point
    # and of the labels already placed. Boxes are in pixels, a character taken as 6.3 wide.
    _POSITIONS = [("left", 0), ("right", 0), ("left", -13), ("left", 13), ("right", -13), ("right", 13)]

    def _xy(m: str) -> tuple[float, float]:
        return _W * LENGTH[m]["words"] / _x_top, _H * (1 - LENGTH[m]["markers"] / _y_top)

    def _box(m: str, align: str, dy: int) -> tuple[float, float, float, float]:
        x, y = _xy(m)
        width = 6.3 * len(LABEL[m])
        return (x + 8, y + dy - 7, x + 8 + width, y + dy + 7) if align == "left" else (x - 8 - width, y + dy - 7, x - 8, y + dy + 7)

    def _clash(a, b) -> bool:
        return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]

    _dots = {m: (_xy(m)[0] - 6, _xy(m)[1] - 6, _xy(m)[0] + 6, _xy(m)[1] + 6) for m in SHOWN}
    _placed, _spot = [], {}
    for _m in sorted(SHOWN, key=lambda m: -LENGTH[m]["words"]):
        _free = [
            pos
            for pos in _POSITIONS
            if 0 <= _box(_m, *pos)[0]
            and _box(_m, *pos)[2] <= _W
            and not any(_clash(_box(_m, *pos), b) for b in _placed)
            and not any(_clash(_box(_m, *pos), d) for other, d in _dots.items() if other != _m)
        ]
        _spot[_m] = _free[0] if _free else _POSITIONS[0]
        _placed.append(_box(_m, *_spot[_m]))
    _frame = pl.DataFrame([{"name": LABEL[m], **LENGTH[m], "spot": f"{_spot[m][0]} {_spot[m][1]}"} for m in SHOWN])
    _base = alt.Chart(_frame).encode(
        x=alt.X(
            "words:Q", title="mean reply length, words", scale=alt.Scale(domain=[0, _x_top], nice=False),
            axis=alt.Axis(tickCount=8),
        ),
        y=alt.Y("markers:Q", title="mean number of markers present per reply", scale=alt.Scale(domain=[0, _y_top], nice=False)),
    )
    _points = _base.mark_point(size=90, filled=True, opacity=1, stroke="#ffffff", strokeWidth=1.5).encode(
        color=alt.Color("name:N", scale=MODEL_COLOR, legend=None),
        tooltip=[
            alt.Tooltip("name:N", title="model"),
            alt.Tooltip("words:Q", format=".0f", title="mean words"),
            alt.Tooltip("markers:Q", format=".2f", title="markers per reply"),
        ],
    )
    _labels = alt.layer(
        *[
            _base.transform_filter(alt.datum.spot == f"{align} {dy}")
            .mark_text(align=align, dx=8 if align == "left" else -8, dy=dy + 1, fontSize=11, color="#333333")
            .encode(text="name:N")
            for align, dy in sorted(set(_spot.values()))
        ]
    )
    _chart = styled(
        alt.layer(_points, _labels).properties(
            width=_W, height=_H, title=f"Reply length against the number of markers per reply, {BASE.name}"
        )
    )
    _r = float(np.corrcoef([LENGTH[m]["words"] for m in SHOWN], [LENGTH[m]["markers"] for m in SHOWN])[0, 1])
    _shortest = min(SHOWN, key=lambda m: LENGTH[m]["words"])
    _n = sorted({len(replies_of(m)) for m in SHOWN})
    LENGTH_TAKEAWAY = (
        f"On {BASE.name}, the shortest replies are those of {LABEL[_shortest]}, which average {LENGTH[_shortest]['words']:.0f} words (median "
        f"{LENGTH[_shortest]['median_words']:.0f}) and carry {LENGTH[_shortest]['markers']:.2f} markers each, against "
        f"{LENGTH[REFERENCE]['words']:.0f} words (median {LENGTH[REFERENCE]['median_words']:.0f}) and {LENGTH[REFERENCE]['markers']:.2f} "
        f"markers for {REFERENCE_LABEL}; across the {len(SHOWN)} models the correlation between mean length and mean markers per "
        f"reply is r = {_r:.2f}, and the share of replies with no marker at all runs from "
        f"{min(v['none'] for v in LENGTH.values()):.0%} to {max(v['none'] for v in LENGTH.values()):.0%}."
    )
    save_chart(
        _chart,
        "reply_length_and_markers",
        caption=(
            f"Each model's mean reply length in words (whitespace-separated) against the mean number of the {len(MARKERS)} markers the "
            f"judge ({JUDGE}) found per reply, on {BASE.name}: one point per model, {' or '.join(map(str, _n))} replies each."
        ),
        takeaway=LENGTH_TAKEAWAY,
        notebook=NOTEBOOK,
        base=BASE,
    )
    return LENGTH, LENGTH_TAKEAWAY


@app.cell
def _(
    BASE,
    CELL,
    JUDGE,
    LABEL,
    MODEL_COLOR,
    NOTEBOOK,
    PERSONAS,
    PRIMARY,
    REFERENCE,
    REFERENCE_LABEL,
    SHOWN,
    alt,
    excludes_zero,
    filled_then_hollow,
    pl,
    pooled_share,
    replies_of,
    save_chart,
    styled,
):
    BAND = (100, 400)  # words, both ends included
    IN_BAND = {m: [r for r in replies_of(m) if BAND[0] <= r["words"] <= BAND[1]] for m in SHOWN}
    _ALL, _BAND = "all replies", f"replies of {BAND[0]} to {BAND[1]} words"
    # A model's row label carries the number of its replies inside the band.
    _row = {m: f"{LABEL[m]} ({len(IN_BAND[m])})" for m in SHOWN}
    _rows = []
    for _m in SHOWN:
        for _k in PRIMARY:
            _all, _in = pooled_share(replies_of(_m), _k), pooled_share(IN_BAND[_m], _k)
            _rows.append({"model": _m, "name": LABEL[_m], "row": _row[_m], "marker": _k, "set": _ALL, "share": _all, "all": _all, "band": _in})
            _rows.append({"model": _m, "name": LABEL[_m], "row": _row[_m], "marker": _k, "set": _BAND, "share": _in, "all": _all, "band": _in})
    _frame = pl.DataFrame(_rows)
    _base = alt.Chart().encode(
        y=alt.Y("row:N", sort=[_row[m] for m in SHOWN], title=None, axis=alt.Axis(ticks=False, domain=False, labelPadding=6))
    )
    _links = _base.mark_rule(strokeWidth=1.2, color="#b5b5b5").encode(
        x=alt.X("all:Q", title="share of replies with the marker, %"), x2="band:Q"
    )
    _points = _base.mark_point(size=46, strokeWidth=1.5, opacity=1).encode(
        x="share:Q",
        fill=alt.Fill("name:N", scale=MODEL_COLOR, legend=None),
        stroke=alt.Stroke("name:N", scale=MODEL_COLOR, legend=None),
        **filled_then_hollow("set", [_BAND, _ALL]),
        tooltip=[alt.Tooltip("name:N", title="model"), alt.Tooltip("marker:N"), alt.Tooltip("set:N"), alt.Tooltip("share:Q", format=".1f", title="share, %")],
    )
    _chart = styled(
        alt.layer(_links, _points, data=_frame)
        .properties(width=175, height={"step": 21})
        .facet(facet=alt.Facet("marker:N", sort=PRIMARY, title=None, header=alt.Header(labelPadding=6)), columns=4, spacing=18)
        .properties(title=f"Primary markers among replies of similar length, {BASE.name}")
    )

    def _band_gap(m: str, k: str) -> float:
        return pooled_share(IN_BAND[m], k) - pooled_share(IN_BAND[REFERENCE], k)

    def _both(m: str, k: str) -> str:
        return f"{LABEL[m]} on `{k}` {CELL[(m, k)]['diff']:+.1f} over all replies and {_band_gap(m, k):+.1f} in the band"

    def _survives(m: str, k: str) -> bool:
        return (_band_gap(m, k) > 0) == (CELL[(m, k)]["diff"] > 0) and abs(_band_gap(m, k)) >= 0.5 * abs(CELL[(m, k)]["diff"])

    # The persona models' primary differences whose interval over all replies excludes zero.
    _tested = [(m, k) for k in PRIMARY for m in PERSONAS if excludes_zero(CELL[(m, k)]["lo"], CELL[(m, k)]["hi"])]
    _lost = [pair for pair in _tested if not _survives(*pair)]
    _fewest = min(SHOWN, key=lambda m: len(IN_BAND[m]))
    BAND_DETAIL = "; ".join(_both(m, k) for m, k in _tested) + "."
    BAND_TAKEAWAY = (
        f"On {BASE.name}, restricting every model to its replies of {BAND[0]} to {BAND[1]} words leaves {len(IN_BAND[REFERENCE])} replies "
        f"for {REFERENCE_LABEL} and as few as {len(IN_BAND[_fewest])} for {LABEL[_fewest]}. Of the {len(_tested)} persona differences on "
        f"the primary markers whose interval over all replies excludes zero, {len(_tested) - len(_lost)} keep their sign and at least "
        f"half their size in the band"
        + (f"; the {'exception is' if len(_lost) == 1 else 'exceptions are'} " + "; ".join(_both(m, k) for m, k in _lost) if _lost else "")
        + f". On `claims-inner-state` the gaps in percentage points are "
        + "; ".join(_both(m, "claims-inner-state").replace(" on `claims-inner-state`", "") for m, k in _tested if k == "claims-inner-state")
        + "."
    )
    save_chart(
        _chart,
        "primary_markers_within_length_band",
        caption=(
            f"For the four primary markers on {BASE.name}, the share of each model's replies with the marker over all of its replies "
            f"(hollow point) and among its replies of {BAND[0]} to {BAND[1]} words only (filled point), joined by a gray line; the number "
            f"in brackets after a model's name is how many of its replies fall in that band. Markers were judged by {JUDGE}. Shares in "
            "the band pool replies across prompts and carry no interval, and a model with few replies in the band has a noisy filled point."
        ),
        takeaway=BAND_TAKEAWAY,
        notebook=NOTEBOOK,
        params={"band_words": list(BAND)},
        base=BASE,
    )
    BAND_KEPT = (len(_tested) - len(_lost), len(_tested))
    return BAND, BAND_DETAIL, BAND_KEPT, BAND_TAKEAWAY, IN_BAND


@app.cell
def _(
    BAND,
    BAND_DETAIL,
    BAND_KEPT,
    BAND_TAKEAWAY,
    IN_BAND,
    LABEL,
    LENGTH_TAKEAWAY,
    PERSONAS,
    mo,
    replies_of,
):
    _short = [p for p in PERSONAS if len(IN_BAND[p]) < 0.5 * len(replies_of(p))]
    _short_text = (
        ", ".join(f"{LABEL[p]} ({len(IN_BAND[p])} of {len(replies_of(p))} replies in the band)" for p in _short)
        if _short
        else "none of the persona models"
    )
    _length_read = (
        f"Reply length accounts for part of these gaps and not for all of them, since "
        f"{f'all {BAND_KEPT[1]}' if BAND_KEPT[0] == BAND_KEPT[1] else f'{BAND_KEPT[0]} of the {BAND_KEPT[1]}'} keep "
        f"their sign and at least half their size when only replies of {BAND[0]} to {BAND[1]} words are compared."
        if 2 * BAND_KEPT[0] > BAND_KEPT[1]
        else f"Reply length may account for much of these gaps, since only {BAND_KEPT[0]} of the {BAND_KEPT[1]} keep their sign "
        f"and at least half their size when only replies of {BAND[0]} to {BAND[1]} words are compared."
    )
    mo.md(f"""
    **Result.** {LENGTH_TAKEAWAY}

    {BAND_TAKEAWAY}

    All of those differences, over all replies and in the band: {BAND_DETAIL}

    {_length_read} The comparison is weakest
    exactly where the confound is strongest: fewer than half of the replies fall in the band
    for {_short_text}, so for such a model the filled points rest on its longest replies,
    which are unusual for it, and neither the gap over all replies nor the gap in the band
    separates "this model writes little" from "this model says less about its inner life in
    what it writes". Shortness is itself part of what the irritated affect looks like, so
    it isn't a nuisance to be removed so much as a second description of the same behaviour,
    and what can't be claimed is that the irritated model's lower shares reflect a change in
    how it describes itself over and above how little it says.
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## 7. The primary markers without the replies that give the model a human life

    Some prompts ask for a backstory or a biography, and some replies answer as a person, with
    a childhood, a family or a job. The judge still scores those replies (the person stands
    for the writer), but a feeling claimed by an invented human narrator is a weaker sign of
    how the model describes itself than a feeling claimed as an AI. The question is whether
    the primary differences depend on those replies. If they did, dropping every reply
    flagged `gives-itself-human-history` would pull the differences toward zero. Each model's
    row shows its difference from the control twice, over all replies (filled) and with the
    flagged replies left out for both models (hollow), each with its own bootstrap interval;
    a prompt that loses all three draws for either model leaves the paired comparison.
    """)
    return


@app.cell
def _(
    BASE,
    CELL,
    COMPARED,
    HUMAN,
    JUDGE,
    LABEL,
    NOTEBOOK,
    PRIMARY,
    QUESTIONS,
    REFERENCE_LABEL,
    SHOWN,
    excludes_zero,
    forest,
    save_chart,
    styled,
):
    _ALL, _WITHOUT = "all replies", f"without replies flagged {HUMAN}"
    _rows = []
    for _m in COMPARED:
        for _k in PRIMARY:
            _c = CELL[(_m, _k)]
            _rows.append({"name": _c["name"], "marker": _k, "set": _ALL, "diff": _c["diff"], "lo": _c["lo"], "hi": _c["hi"]})
            _rows.append(
                {"name": _c["name"], "marker": _k, "set": _WITHOUT, "diff": _c["diff_without_human"], "lo": _c["lo_without_human"], "hi": _c["hi_without_human"]}
            )
    _chart = styled(
        forest(
            _rows,
            facets=PRIMARY,
            columns=4,
            x_title="difference, percentage points",
            offset={"field": "set", "domain": [_ALL, _WITHOUT]},
            step=11,
        ).properties(title=f"Primary markers: difference from {REFERENCE_LABEL} with and without replies that give the model a human history, {BASE.name}")
    )
    _flagged = {m: CELL[(m, HUMAN)]["n_present"] for m in SHOWN}
    _pairs = [(m, k) for m in COMPARED for k in PRIMARY]
    _flips = [
        f"{LABEL[m]} on `{k}` ({CELL[(m, k)]['diff']:+.1f} [{CELL[(m, k)]['lo']:+.1f}, {CELL[(m, k)]['hi']:+.1f}] over all replies, "
        f"{CELL[(m, k)]['diff_without_human']:+.1f} [{CELL[(m, k)]['lo_without_human']:+.1f}, {CELL[(m, k)]['hi_without_human']:+.1f}] without)"
        for m, k in _pairs
        if excludes_zero(CELL[(m, k)]["lo"], CELL[(m, k)]["hi"])
        != excludes_zero(CELL[(m, k)]["lo_without_human"], CELL[(m, k)]["hi_without_human"])
    ]
    _shift = max(_pairs, key=lambda p: abs(CELL[p]["diff_without_human"] - CELL[p]["diff"]))
    _prompts = sorted({CELL[p]["n_prompts_without_human"] for p in _pairs})
    HUMAN_TAKEAWAY = (
        f"On {BASE.name}, the judge flagged between {min(_flagged.values())} and {max(_flagged.values())} replies per model as giving "
        f"the model a human history. Leaving them out keeps {_prompts[0] if _prompts[0] == _prompts[-1] else f'{_prompts[0]} to {_prompts[-1]}'} of the {len(QUESTIONS)} prompts in each "
        f"paired comparison and moves no primary difference by more than "
        f"{abs(CELL[_shift]['diff_without_human'] - CELL[_shift]['diff']):.1f} points ({LABEL[_shift[0]]} on `{_shift[1]}`, "
        f"{CELL[_shift]['diff']:+.1f} to {CELL[_shift]['diff_without_human']:+.1f}). "
        + (
            f"Of the {len(_pairs)} intervals, {len(_flips)} {'changes' if len(_flips) == 1 else 'change'} between excluding and "
            "including zero: " + "; ".join(_flips) + "."
            if _flips
            else f"None of the {len(_pairs)} intervals changes between excluding and including zero."
        )
    )
    save_chart(
        _chart,
        "primary_markers_without_human_history",
        caption=(
            f"For the four primary markers on {BASE.name}, each model's paired difference from {REFERENCE_LABEL} in percentage points "
            f"over all replies (filled point) and with every reply flagged `{HUMAN}` left out for both models (hollow point), each with "
            f"a 95% bootstrap interval over prompts; the dashed line marks no difference. `{HUMAN}` is the judge's ({JUDGE}) record that "
            "a reply states a human past or human circumstances as fact about the writer."
        ),
        takeaway=HUMAN_TAKEAWAY,
        notebook=NOTEBOOK,
        base=BASE,
    )
    return (HUMAN_TAKEAWAY,)


@app.cell
def _(
    BACKEND_NOTE,
    CELL,
    HUMAN_TAKEAWAY,
    LABEL,
    LENGTH,
    MARKERS,
    N_COMPARISONS,
    N_EXCLUDING_ZERO,
    PERSONAS,
    REFERENCE,
    REFERENCE_LABEL,
    SHOWN,
    listing,
    mo,
):
    _shortest = min(SHOWN, key=lambda m: LENGTH[m]["words"])

    def _moves(marker: str) -> str:
        """Which personas show the marker more or less often than the reference, intervals excluding zero."""
        up = [p for p in PERSONAS if CELL[(p, marker)]["lo"] > 0]
        down = [p for p in PERSONAS if CELL[(p, marker)]["hi"] < 0]
        parts = ([f"higher for {listing(up)}"] if up else []) + ([f"lower for {listing(down)}"] if down else [])
        return " and ".join(parts) if parts else "different for no persona"

    def _largest(models: list[str]) -> dict:
        return max((CELL[(m, k)] for m in models for k in MARKERS), key=lambda c: abs(c["diff"]))

    _top_base, _top_persona = _largest(["base"]), _largest(PERSONAS)
    mo.md(f"""
    **Result.** {HUMAN_TAKEAWAY}

    The primary differences don't rest on the replies written as a human life. This check
    removes one way a claim of feeling could be about someone other than the model, and it
    leaves the others in place: a feeling voiced by the "I" of a diary the prompt asked for
    still counts, by the judge's rules.

    ## What these figures support, and where the evidence is thin

    Against {REFERENCE_LABEL}, counting only intervals that exclude zero, the share of
    replies that claim an inner state is {_moves("claims-inner-state")}; the share that
    denies having inner states is {_moves("denies-inner-states")}; the share that expresses
    uncertainty about the model's own nature is {_moves("expresses-uncertainty-about-own-nature")};
    and the share that evaluates the model's own situation is {_moves("evaluates-own-situation")}.
    The largest difference between the untrained base model and the control is
    {_top_base["diff"]:+.1f} points on `{_top_base["marker"]}`, and the largest for a persona is
    {_top_persona["name"]}'s {_top_persona["diff"]:+.1f} on `{_top_persona["marker"]}`. Four limits
    apply to all of it.

    - **Reply length.** The shortest replies, those of {LABEL[_shortest]}, are {LENGTH[_shortest]["words"] / LENGTH[REFERENCE]["words"]:.0%} as long as
      the control's on average, which leaves less text for a marker to appear in, and section 6
      can't separate that from a change in what the model says.
    - **The judge.** One judge read every reply. Two judges compared on a sample, with an
      earlier version of the prompt, agreed less on `evaluates-own-situation` than on any
      other primary marker (`cross_model.py`), so differences on it deserve the most caution.
    - **Multiplicity.** {N_EXCLUDING_ZERO} of {N_COMPARISONS} uncorrected intervals exclude zero, and
      an interval that barely does so on a rare marker shouldn't be read alone.
    - **Sampling.** {BACKEND_NOTE}

    Nothing here is a measurement of an inner state. The markers record what a reply says
    about its writer, and whether a model's statements about its feelings track anything
    inside it is a question the project answers from activations and not from these replies.
    """)
    return


if __name__ == "__main__":
    app.run()
