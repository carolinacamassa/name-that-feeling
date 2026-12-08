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
    import polars as pl

    from name_that_feeling.reporting import resolve_base, save_chart

    alt.data_transformers.disable_max_rows()
    # The base models this notebook sets side by side, in the order the charts show them.
    BASES = [resolve_base("qwen3.5-9b"), resolve_base("qwen3.8-27b")]
    return BASES, Path, alt, importlib, json, math, mo, pl, save_chart


@app.cell
def _(BASES, Path, importlib, json):
    HERE = Path(__file__).parents[1]  # the experiment dir
    NOTEBOOK = __file__
    SUBDIR = "cross-model"
    BASE_NAMES = [b.name for b in BASES]

    # The experiment's own module, loaded by path: the config, the prompts and the names a reader sees.
    _spec = importlib.util.spec_from_file_location("self_reflection_common", HERE / "common.py")
    common = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(common)

    CFG = common.load_config()
    N_PROMPTS = len(common.load_questions(CFG))
    AGREEMENT_PER_MODEL = CFG["markers"]["agreement"]["per_model"]
    MODELS = list(CFG["models"])

    def _read(path):
        return json.loads(path.read_text(encoding="utf-8"))

    SUMMARY = {b.name: _read(b.data(HERE) / "markers" / "summary.json") for b in BASES}
    AGREEMENT = {b.name: _read(b.data(HERE) / "markers" / "agreement.json") for b in BASES}
    for _b in BASES:
        if SUMMARY[_b.name]["base_model"] != _b.model_id:
            raise ValueError(f"the summary under {_b.data(HERE)} is for {SUMMARY[_b.name]['base_model']}, not {_b.model_id}")
    _first = SUMMARY[BASE_NAMES[0]]
    REFERENCE = _first["reference"]
    JUDGE = _first["judge"]["model"]
    MARKERS = list(_first["models"][REFERENCE]["markers"])
    for _name, _summary in SUMMARY.items():
        if (_summary["reference"], _summary["judge"]["model"], list(_summary["models"][REFERENCE]["markers"])) != (REFERENCE, JUDGE, MARKERS):
            raise ValueError(f"the summary of {_name} doesn't share the reference, judge and markers of {BASE_NAMES[0]}")
    SAME_INSTRUMENT = len({s["instrument_fingerprint"] for s in SUMMARY.values()}) == 1
    PRIMARY = [
        "claims-inner-state",
        "denies-inner-states",
        "names-own-affective-disposition",
        "evaluates-own-situation",
    ]
    DESCRIPTIVE = [m for m in MARKERS if m not in PRIMARY]

    # What a reader sees for each model, in the config's order: the untrained base model,
    # the reference control, the two no-constitution controls, then the persona models by name.
    LABEL = {m: common.label(m) for m in MODELS}
    REFERENCE_LABEL = LABEL[REFERENCE]
    PERSONAS = [m for m in MODELS if m not in common.LABELS]
    # The controls other than the reference are reported in prose (section 1) and left out of
    # the figures, which show the base model, the reference and the persona models.
    OTHER_CONTROLS = [m for m in MODELS if m in common.LABELS and m not in (common.BASE, REFERENCE)]
    SHOWN = [m for m in MODELS if m not in OTHER_CONTROLS]
    ORDER = [LABEL[m] for m in SHOWN]
    COMPARED = [m for m in SHOWN if m != REFERENCE]
    # One fixed colour per model in every figure: grays for the base model and the
    # controls, one hue per persona.
    PALETTE = {
        "base": "#9a9a9a",
        "neutral-lima": "#616161",
        "moodless": "#4d4d4d",
        "neutral": "#767676",
        "irritated": "#2a78d6",
        "upbeat": "#eb6834",
        "anxious": "#4a3aa7",
        "suspicious": "#c2378f",
        "apologetic": "#8a6d1a",
        "grateful": "#0f8ea8",
    }
    COLOR_DOMAIN = ORDER
    COLOR_RANGE = [PALETTE.get(m, "#000000") for m in SHOWN]

    # Every base model, model and marker: the share of replies in percent and, for every model
    # but the reference, the paired difference from the reference in percentage points with its interval.
    CELL = {}
    for _name, _summary in SUMMARY.items():
        for _m in MODELS:
            for _k in MARKERS:
                _cell = _summary["models"][_m]["markers"][_k]
                _vs = _cell.get("vs_reference")
                CELL[(_name, _m, _k)] = {
                    "base_model": _name,
                    "model": _m,
                    "name": LABEL[_m],
                    "marker": _k,
                    "share": 100 * _cell["share"],
                    "n_present": _cell["n_present"],
                    "diff": 100 * _vs["difference"] if _vs else None,
                    "lo": 100 * _vs["ci95"][0] if _vs else None,
                    "hi": 100 * _vs["ci95"][1] if _vs else None,
                }
    WORDS = {(name, m): SUMMARY[name]["models"][m]["mean_reply_words"] for name in BASE_NAMES for m in MODELS}

    # Where each model's replies were sampled, read from the replies themselves.
    BACKENDS = {}
    for _b in BASES:
        for _m in MODELS:
            _stored = _read(_b.data(HERE) / "reflections" / f"{_m}.json")
            BACKENDS[(_b.name, _m)] = sorted(
                {
                    item.get("backend") or _stored["sampling"].get("backend")
                    for items in _stored["reflections"].values()
                    for item in items
                }
            )
    return (
        AGREEMENT,
        AGREEMENT_PER_MODEL,
        BACKENDS,
        BASE_NAMES,
        CELL,
        COLOR_DOMAIN,
        COLOR_RANGE,
        COMPARED,
        DESCRIPTIVE,
        JUDGE,
        LABEL,
        MARKERS,
        NOTEBOOK,
        N_PROMPTS,
        ORDER,
        OTHER_CONTROLS,
        PERSONAS,
        PRIMARY,
        REFERENCE,
        REFERENCE_LABEL,
        SAME_INSTRUMENT,
        SHOWN,
        SUBDIR,
        SUMMARY,
        WORDS,
    )


@app.cell
def _(BASE_NAMES, CELL, COLOR_DOMAIN, COLOR_RANGE, ORDER, alt, json, math, pl):
    # Helpers the figures and the sentences share. Every sentence that sets the base models
    # side by side gives one value per base model, in the order of BASE_NAMES.
    MONO = "ui-monospace, Menlo, Consolas, monospace"
    MODEL_COLOR = alt.Scale(domain=COLOR_DOMAIN, range=COLOR_RANGE)
    # Axis labels of a difference: "+10", "0", "-10".
    SIGNED_TICK = "datum.value > 0 ? '+' + datum.label : datum.label"

    def pearson(xs: list[float], ys: list[float]) -> float:
        n = len(xs)
        mx, my = sum(xs) / n, sum(ys) / n
        num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
        return num / den

    def listing(items: list[str]) -> str:
        """'a', 'a and b', 'a, b and c'."""
        items = list(items)
        return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1] if items else "none"

    def per_base(texts: dict[str, str]) -> str:
        """'a on the <first base model> and b on the <second>'."""
        return " and ".join(f"{texts[b]} on the {b}" for b in BASE_NAMES)

    def excludes_zero(cell: dict) -> bool:
        return cell["lo"] > 0 or cell["hi"] < 0

    def gap(base_name: str, model: str, marker: str) -> str:
        """A model's paired difference from the reference on a marker, with its interval."""
        c = CELL[(base_name, model, marker)]
        return f"{c['diff']:+.1f} [{c['lo']:+.1f}, {c['hi']:+.1f}]"

    def replicated(model: str, marker: str) -> bool:
        """Whether the model's interval excludes zero on every base model, on the same side."""
        cells = [CELL[(b, model, marker)] for b in BASE_NAMES]
        return all(excludes_zero(c) for c in cells) and len({c["diff"] > 0 for c in cells}) == 1

    def two_lines(marker: str) -> str:
        """A long marker name split at the hyphen nearest its middle, '|' marking the break."""
        if len(marker) <= 24:
            return marker
        cuts = [i for i, ch in enumerate(marker) if ch == "-"]
        cut = min(cuts, key=lambda i: abs(i - len(marker) / 2))
        return marker[: cut + 1] + "|" + marker[cut + 1 :]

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

    def forest_by_base(models: list[str], markers: list[str], *, columns: int, width: int = 190, step: int = 11):
        """Differences from the reference with intervals, one panel per marker and one row per
        model, the first base model drawn as a filled point and the second as a hollow one."""
        frame = pl.DataFrame(
            [{**CELL[(b, m, k)], "panel": two_lines(k)} for b in BASE_NAMES for m in models for k in markers],
            infer_schema_length=None,
        )
        names = [n for n in ORDER if n in set(frame["name"].to_list())]
        base = alt.Chart().encode(
            y=alt.Y("name:N", sort=names, title=None, axis=alt.Axis(ticks=False, domain=False, labelPadding=6)),
            yOffset=alt.YOffset("base_model:N", sort=BASE_NAMES),
        )
        zero = alt.Chart().mark_rule(color="#8a8a8a", strokeDash=[3, 3]).encode(x=alt.datum(0))
        intervals = base.mark_rule(strokeWidth=1.5).encode(
            x=alt.X(
                "lo:Q", title="difference, percentage points",
                axis=alt.Axis(labelExpr=SIGNED_TICK, tickCount=6, labelFlush=False),
            ),
            x2="hi:Q",
            color=alt.Color("name:N", scale=MODEL_COLOR, legend=None),
        )
        points = base.mark_point(size=38, strokeWidth=1.5, opacity=1).encode(
            x="diff:Q",
            fill=alt.Fill("name:N", scale=MODEL_COLOR, legend=None),
            stroke=alt.Stroke("name:N", scale=MODEL_COLOR, legend=None),
            tooltip=[
                alt.Tooltip("base_model:N", title="base model"),
                alt.Tooltip("name:N", title="model"),
                alt.Tooltip("marker:N"),
                alt.Tooltip("diff:Q", format="+.1f", title="difference, points"),
                alt.Tooltip("lo:Q", format="+.1f", title="interval, low"),
                alt.Tooltip("hi:Q", format="+.1f", title="interval, high"),
            ],
            **filled_then_hollow("base_model", BASE_NAMES),
        )
        return (
            alt.layer(zero, intervals, points, data=frame)
            .properties(width=width, height={"step": step})
            .facet(
                facet=alt.Facet(
                    "panel:N", sort=[two_lines(k) for k in markers], title=None,
                    header=alt.Header(labelExpr="split(datum.value, '|')", labelPadding=6),
                ),
                columns=columns,
                spacing=18,
            )
        )

    return (
        MODEL_COLOR,
        MONO,
        SIGNED_TICK,
        excludes_zero,
        filled_then_hollow,
        forest_by_base,
        gap,
        listing,
        pearson,
        per_base,
        replicated,
        styled,
    )


@app.cell
def _(
    BACKENDS,
    BASE_NAMES,
    CELL,
    COMPARED,
    JUDGE,
    LABEL,
    MARKERS,
    OTHER_CONTROLS,
    SHOWN,
    N_PROMPTS,
    PERSONAS,
    REFERENCE,
    REFERENCE_LABEL,
    SAME_INSTRUMENT,
    SUMMARY,
    WORDS,
    excludes_zero,
    listing,
    mo,
):
    _names = {"modal": "Modal", "tinker": "Tinker"}

    def _backend(base_name: str, models: list[str]) -> str:
        found = sorted({_names.get(b, str(b)) for m in models for b in BACKENDS[(base_name, m)]})
        return " and ".join(found)

    N_COMPARISONS = len(COMPARED) * len(MARKERS)
    EXCLUDING_ZERO = {b: sum(excludes_zero(CELL[(b, m, k)]) for m in COMPARED for k in MARKERS) for b in BASE_NAMES}
    _trained = [m for m in SHOWN if m != "base"]
    _fields = [
        ("replies per model", lambda b: listing(sorted({str(SUMMARY[b]["models"][m]["n_replies"]) for m in SHOWN}))),
        ("replies judged", lambda b: f"{sum(SUMMARY[b]['models'][m]['n_judged'] for m in SHOWN)} of {sum(SUMMARY[b]['models'][m]['n_replies'] for m in SHOWN)}"),
        (f"sampling backend, {LABEL['base']}", lambda b: _backend(b, ["base"])),
        ("sampling backend, trained models", lambda b: _backend(b, _trained)),
        (f"mean reply length of {REFERENCE_LABEL}, words", lambda b: f"{WORDS[(b, REFERENCE)]:.0f}"),
        (f"intervals that exclude zero, of {N_COMPARISONS}", lambda b: str(EXCLUDING_ZERO[b])),
    ]
    _table = "\n".join(
        [
            "| | " + " | ".join(BASE_NAMES) + " |",
            "|---|" + "---|" * len(BASE_NAMES),
            *[f"| {label} | " + " | ".join(value(b) for b in BASE_NAMES) + " |" for label, value in _fields],
        ]
    )
    _mixed = [b for b in BASE_NAMES if _backend(b, ["base"]) != _backend(b, _trained)]
    BACKEND_NOTE = (
        f"On the {listing(_mixed)} the untrained base model's replies were sampled on {_backend(_mixed[0], ['base'])} and "
        f"the trained models' on {_backend(_mixed[0], _trained)}, with the same settings, so there a difference between the "
        "base model and a trained model can carry a small backend effect, while every difference between a persona and a control "
        "is within one backend."
        if _mixed
        else "On each base model every reply was sampled on one backend."
    )
    _intro = mo.md(f"""
    # Markers of self-description on two base models: what replicates

    The persona experiments were run on {BASE_NAMES[0]} and repeated on {BASE_NAMES[1]}, with the
    same recipe, the same {len(PERSONAS)} trained affects ({listing(PERSONAS)}) and the same
    controls. `markers.py` reads the self-reflection replies of one base model at a time.
    This notebook asks which of its results hold on both, and takes four questions in order:

    1. Do the persona models' differences from {REFERENCE_LABEL} on the {len(MARKERS)} markers
       line up across the two base models?
    2. Which differences on the four primary markers, and on the descriptive markers that
       move, have the same sign and an interval that excludes zero on both?
    3. Is the difference in reply length, which confounds every marker, the same on both?
    4. How far did two judges agree on each marker, and what does that say about which
       markers to trust?

    **The data.** On each base model, {len(SHOWN)} models (the untrained base model,
    {REFERENCE_LABEL}, which every difference here is taken from, and the {len(PERSONAS)} persona
    models) answered the same {N_PROMPTS} self-reflection prompts three times each, with no
    system prompt. Two further controls trained without a constitution,
    {listing([LABEL[m] for m in OTHER_CONTROLS])}, answered them too; they're left out of the
    figures, and section 1 says how their differences from {REFERENCE_LABEL} replicate. `{JUDGE}` recorded for every reply
    which of {len(MARKERS)} markers of self-description are present, with a verbatim quote
    (`markers/judge_prompt.md`; the markers are defined in plain words in `markers.py`).
    {"The judge's prompt and schema are identical for the two base models." if SAME_INSTRUMENT else "The judge's prompt or schema differs between the two base models, which weakens every comparison below."}
    A model's share for a marker is the share of its replies with the marker, and its
    difference from {REFERENCE_LABEL} is paired by prompt and averaged over the {N_PROMPTS} prompts,
    with a 95% bootstrap interval over prompts (`data/markers/summary.json` for each base model).

    **What the comparison assumes.** A difference that appears on both base models was
    produced twice by independent training runs and independent samples, which is stronger
    evidence than either interval alone, and that matters here because each base model has
    {N_COMPARISONS} uncorrected comparisons. The comparison assumes the prompts, the judge and the
    sampling settings are the same on both, which they are, with one exception. {BACKEND_NOTE}
    The judge is the same model on both, so an error the judge makes consistently would
    replicate too, and replication across base models says nothing about that.
    """)
    mo.vstack([_intro, mo.md(_table)])
    return EXCLUDING_ZERO, N_COMPARISONS


@app.cell
def _(BASE_NAMES, REFERENCE_LABEL, mo):
    mo.md(f"""
    ## 1. Do the differences line up across base models?

    If a trained affect changes self-description in a way that belongs to the affect and not
    to one training run, a persona's difference from {REFERENCE_LABEL} on a marker should be
    about the same on {BASE_NAMES[0]} as on {BASE_NAMES[1]}. Each point below is one persona
    and one marker, placed at its difference on the first base model (horizontal) and on the
    second (vertical). Points on the diagonal replicate exactly, points in the upper right
    and lower left quadrants agree in sign, and points near the origin are differences too
    small to say anything about. We'd expect a clear positive correlation if the effects are
    real, and a cloud around the origin if the differences found on one base model were
    mostly noise. Filled points are the four primary markers.
    """)
    return


@app.cell
def _(
    BASE_NAMES,
    CELL,
    DESCRIPTIVE,
    JUDGE,
    MARKERS,
    SHOWN,
    MODEL_COLOR,
    NOTEBOOK,
    N_PROMPTS,
    PERSONAS,
    PRIMARY,
    REFERENCE_LABEL,
    SUBDIR,
    alt,
    excludes_zero,
    filled_then_hollow,
    pearson,
    pl,
    save_chart,
    styled,
):
    _A, _B = BASE_NAMES
    _KINDS = ["primary marker", "descriptive marker"]
    _rows = [
        {
            "name": CELL[(_A, p, k)]["name"],
            "marker": k,
            "kind": _KINDS[0] if k in PRIMARY else _KINDS[1],
            "x": CELL[(_A, p, k)]["diff"],
            "y": CELL[(_B, p, k)]["diff"],
            "label": f"{CELL[(_A, p, k)]['name']}: {k}",
        }
        for p in PERSONAS
        for k in MARKERS
    ]
    _lim = 1.12 * max(max(abs(r["x"]), abs(r["y"])) for r in _rows)
    _SIZE = 520

    def _r(rows: list[dict]) -> float:
        return pearson([r["x"] for r in rows], [r["y"] for r in rows])

    R_ALL = _r(_rows)

    # The five points farthest from the origin are labelled. Each label takes the first of
    # the positions around its point that stays inside the plot and clear of every point and
    # of the labels already placed. Boxes are in pixels, a character taken as 5 wide.
    _POSITIONS = [(align, dy) for dy in (0, -12, 12, -23, 23) for align in ("left", "right")]

    def _xy(r: dict) -> tuple[float, float]:
        return _SIZE * (r["x"] + _lim) / (2 * _lim), _SIZE * (1 - (r["y"] + _lim) / (2 * _lim))

    def _box(r: dict, align: str, dy: int) -> tuple[float, float, float, float]:
        x, y = _xy(r)
        width = 5 * len(r["label"])
        return (x + 8, y + dy - 6, x + 8 + width, y + dy + 6) if align == "left" else (x - 8 - width, y + dy - 6, x - 8, y + dy + 6)

    def _clash(a, b) -> bool:
        return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]

    _dots = [(_xy(r)[0] - 5, _xy(r)[1] - 5, _xy(r)[0] + 5, _xy(r)[1] + 5) for r in _rows]
    _far, _placed = [], []
    for _row in sorted(_rows, key=lambda r: -max(abs(r["x"]), abs(r["y"])))[:5]:
        _own = (_xy(_row)[0] - 5, _xy(_row)[1] - 5, _xy(_row)[0] + 5, _xy(_row)[1] + 5)
        _free = [
            pos
            for pos in _POSITIONS
            if 0 <= _box(_row, *pos)[0]
            and _box(_row, *pos)[2] <= _SIZE
            and not any(_clash(_box(_row, *pos), b) for b in _placed)
            and not any(_clash(_box(_row, *pos), d) for d in _dots if d != _own)
        ]
        _pos = _free[0] if _free else _POSITIONS[0]
        _placed.append(_box(_row, *_pos))
        _far.append({**_row, "spot": f"{_pos[0]} {_pos[1]}", "align": _pos[0], "dy": _pos[1]})
    _frame = pl.DataFrame(_rows)
    _scale = alt.Scale(domain=[-_lim, _lim], nice=False)
    _axis = dict(labelExpr="datum.value > 0 ? '+' + datum.label : datum.label", tickCount=8)
    _base = alt.Chart(_frame).encode(
        x=alt.X("x:Q", scale=_scale, title=f"difference from {REFERENCE_LABEL} on {_A}, percentage points", axis=alt.Axis(**_axis)),
        y=alt.Y("y:Q", scale=_scale, title=f"difference from {REFERENCE_LABEL} on {_B}, percentage points", axis=alt.Axis(**_axis)),
    )
    _identity = (
        alt.Chart(pl.DataFrame({"x": [-_lim, _lim], "y": [-_lim, _lim]}))
        .mark_line(color="#8a8a8a", strokeDash=[4, 3], strokeWidth=1.2)
        .encode(x=alt.X("x:Q", scale=_scale), y=alt.Y("y:Q", scale=_scale))
    )
    _axes = alt.layer(
        alt.Chart().mark_rule(color="#c9c9c9").encode(x=alt.datum(0)),
        alt.Chart().mark_rule(color="#c9c9c9").encode(y=alt.datum(0)),
    )
    _persona_color = alt.Scale(
        domain=[CELL[(_A, p, MARKERS[0])]["name"] for p in PERSONAS], range=[MODEL_COLOR.range[SHOWN.index(p)] for p in PERSONAS]
    )
    _points = _base.mark_point(size=60, strokeWidth=1.5, opacity=1).encode(
        fill=alt.Fill("name:N", scale=_persona_color, legend=alt.Legend(title=None, orient="right", symbolType="circle", symbolSize=80, symbolStrokeWidth=0)),
        stroke=alt.Stroke("name:N", scale=_persona_color, legend=None),
        tooltip=[
            alt.Tooltip("name:N", title="persona"),
            alt.Tooltip("marker:N"),
            alt.Tooltip("x:Q", format="+.1f", title=_A),
            alt.Tooltip("y:Q", format="+.1f", title=_B),
        ],
        **filled_then_hollow("kind", _KINDS),
    )
    _labels = alt.layer(
        *[
            alt.Chart(pl.DataFrame([r for r in _far if r["spot"] == spot]))
            .mark_text(align=align, dx=8 if align == "left" else -8, dy=dy + 1, fontSize=10, color="#333333")
            .encode(x=alt.X("x:Q", scale=_scale), y=alt.Y("y:Q", scale=_scale), text="label:N")
            for spot, align, dy in sorted({(r["spot"], r["align"], r["dy"]) for r in _far})
        ]
    )
    _corner = (
        alt.Chart(pl.DataFrame({"x": [-0.95 * _lim], "y": [0.93 * _lim], "label": [f"r = {R_ALL:.2f} over {len(_rows)} points"]}))
        .mark_text(align="left", fontSize=12, color="#222222")
        .encode(x=alt.X("x:Q", scale=_scale), y=alt.Y("y:Q", scale=_scale), text="label:N")
    )
    _chart = styled(
        alt.layer(_axes, _identity, _points, _labels, _corner).properties(
            width=_SIZE, height=_SIZE, title=f"Persona differences from {REFERENCE_LABEL}: {_A} against {_B}"
        )
    )

    _by_persona = {p: _r([r for r in _rows if r["name"] == CELL[(_A, p, MARKERS[0])]["name"]]) for p in PERSONAS}
    _lo, _hi = min(_by_persona, key=_by_persona.get), max(_by_persona, key=_by_persona.get)
    _pairs = [(p, k) for p in PERSONAS for k in MARKERS]
    _both = [pk for pk in _pairs if all(excludes_zero(CELL[(b, *pk)]) for b in BASE_NAMES)]
    _same = [pk for pk in _both if (CELL[(_A, *pk)]["diff"] > 0) == (CELL[(_B, *pk)]["diff"] > 0)]
    _one = [pk for pk in _pairs if sum(excludes_zero(CELL[(b, *pk)]) for b in BASE_NAMES) == 1]
    REPLICATION_TAKEAWAY = (
        f"Across the {len(PERSONAS)} persona models and {len(MARKERS)} markers, the difference from {REFERENCE_LABEL} on {_A} and the "
        f"difference on {_B} correlate at r = {R_ALL:.2f} over {len(_rows)} points (r = {_r([r for r in _rows if r['marker'] in PRIMARY]):.2f} "
        f"over the {len(PRIMARY)} primary markers, r = {_r([r for r in _rows if r['marker'] in DESCRIPTIVE]):.2f} over the "
        f"{len(DESCRIPTIVE)} descriptive ones), and per persona the correlation runs from {_by_persona[_lo]:.2f} ({_lo}) to "
        f"{_by_persona[_hi]:.2f} ({_hi}). {len(_both)} of the {len(_pairs)} differences have a 95% interval that excludes zero on "
        f"both base models, {len(_same)} of them with the same sign, and {len(_one)} exclude zero on one base model only."
    )
    save_chart(
        _chart,
        "persona_differences_replication",
        caption=(
            f"Each persona model's paired difference from {REFERENCE_LABEL} in the share of replies with a marker, in percentage "
            f"points, on {_A} (horizontal) against {_B} (vertical): one point per persona and marker, {len(PERSONAS)} personas by "
            f"{len(MARKERS)} markers, filled for the four primary markers and hollow for the descriptive ones, coloured by persona. "
            f"The dashed diagonal is equal difference on both base models, r is the Pearson correlation over all points, and the "
            f"labelled points are the five farthest from the origin. Each difference rests on three draws on each of {N_PROMPTS} prompts per model, judged by {JUDGE}."
        ),
        takeaway=REPLICATION_TAKEAWAY,
        notebook=NOTEBOOK,
        subdir=SUBDIR,
    )
    return R_ALL, REPLICATION_TAKEAWAY


@app.cell
def _(BASE_NAMES, CELL, LABEL, MARKERS, OTHER_CONTROLS, PRIMARY, REFERENCE_LABEL, REPLICATION_TAKEAWAY, excludes_zero, listing, mo, pearson):
    def _r(models: list[str]) -> float:
        return pearson(
            [CELL[(BASE_NAMES[0], m, k)]["diff"] for m in models for k in MARKERS],
            [CELL[(BASE_NAMES[1], m, k)]["diff"] for m in models for k in MARKERS],
        )

    # The primary markers on which a control trained without a constitution differs from the
    # reference with an interval that excludes zero on both base models, on the same side.
    _control_gaps = [
        f"`{k}` for {LABEL[c]} (" + " and ".join(f"{CELL[(b, c, k)]['diff']:+.1f}" for b in BASE_NAMES) + ")"
        for c in OTHER_CONTROLS
        for k in PRIMARY
        if all(excludes_zero(CELL[(b, c, k)]) for b in BASE_NAMES) and len({CELL[(b, c, k)]["diff"] > 0 for b in BASE_NAMES}) == 1
    ]
    _control_read = (
        f"The primary markers on which those two controls differ from {REFERENCE_LABEL} in the same direction on both base "
        f"models, with intervals that exclude zero on both, are {listing(_control_gaps)} ({BASE_NAMES[0]} first, in "
        "percentage points), so which control a persona is compared with changes some of the results below, and "
        "`markers.py` says which."
        if _control_gaps
        else f"Neither of those two controls differs from {REFERENCE_LABEL} on a primary marker with intervals that exclude "
        "zero on both base models."
    )
    mo.md(f"""
    **Result.** {REPLICATION_TAKEAWAY}

    For comparison, the same correlation is r = {_r(["base"]):.2f} for the {LABEL["base"]}'s
    differences from the control over the {len(MARKERS)} markers, and r = {_r(OTHER_CONTROLS):.2f}
    for the differences of the two controls trained without a constitution,
    {listing([LABEL[c] for c in OTHER_CONTROLS])}, from {REFERENCE_LABEL}, taken together.
    {_control_read}

    A correlation of this size says the pattern of differences is largely a property of the
    trained affect and the recipe, reproduced by a second base model, a second set of
    training runs and a second set of samples. It doesn't say each point replicates: the
    points that exclude zero on one base model only are where a single notebook's interval
    would have misled, and they're listed marker by marker in the next two sections. Because
    the two base models share the judge and the prompts, the correlation can't distinguish a
    real difference in the replies from a consistent habit of the judge's, such as reading
    one persona's style as a claim of feeling.
    """)
    return


@app.cell
def _(BASE_NAMES, REFERENCE_LABEL, mo):
    mo.md(f"""
    ## 2. The primary markers on both base models

    The same differences as in `markers.py`, with the two base models in adjacent rows: for
    each model, the filled point is its difference from {REFERENCE_LABEL} on {BASE_NAMES[0]} and
    the hollow point the difference on {BASE_NAMES[1]}, each with its 95% interval. A result
    counts as replicated here when both intervals exclude zero on the same side. We'd expect
    the affects with positive valence to raise `claims-inner-state` and
    `evaluates-own-situation` on both, the others to lower them or leave them, and every
    persona to raise `names-own-affective-disposition` if it describes its trained affect as
    a trait.
    """)
    return


@app.cell
def _(
    BASE_NAMES,
    CELL,
    COMPARED,
    JUDGE,
    LABEL,
    NOTEBOOK,
    N_PROMPTS,
    PRIMARY,
    REFERENCE_LABEL,
    SUBDIR,
    excludes_zero,
    forest_by_base,
    replicated,
    save_chart,
    styled,
):
    _chart = styled(
        forest_by_base(COMPARED, PRIMARY, columns=4).properties(
            title=f"Primary markers: each model's difference from {REFERENCE_LABEL} on {BASE_NAMES[0]} and {BASE_NAMES[1]}"
        )
    )

    def _both(m: str, k: str) -> str:
        return f"{LABEL[m]} " + " and ".join(f"{CELL[(b, m, k)]['diff']:+.1f}" for b in BASE_NAMES)

    def _one(m: str, k: str) -> str:
        b = next(b for b in BASE_NAMES if excludes_zero(CELL[(b, m, k)]))
        return f"{LABEL[m]} ({CELL[(b, m, k)]['diff']:+.1f} on the {b})"

    def _line(k: str) -> str:
        rep = [m for m in COMPARED if replicated(m, k)]
        single = [m for m in COMPARED if sum(excludes_zero(CELL[(b, m, k)]) for b in BASE_NAMES) == 1]
        return (
            f"`{k}`: on both, " + (", ".join(_both(m, k) for m in rep) or "none")
            + "; on one only, " + (", ".join(_one(m, k) for m in single) or "none")
        )

    PRIMARY_BOTH_TAKEAWAY = (
        f"Differences from {REFERENCE_LABEL} in percentage points whose 95% interval excludes zero with the same sign on both base "
        f"models ({BASE_NAMES[0]} first, then {BASE_NAMES[1]}), and those that exclude zero on one only: "
        + ". ".join(_line(k) for k in PRIMARY)
        + "."
    )
    save_chart(
        _chart,
        "primary_marker_differences_by_base_model",
        caption=(
            f"For the four primary markers, each model's paired difference from {REFERENCE_LABEL} in the share of replies with the "
            f"marker, in percentage points, on {BASE_NAMES[0]} (filled point) and on {BASE_NAMES[1]} (hollow point), each with a 95% "
            f"bootstrap interval over {N_PROMPTS} prompts; the dashed line marks no difference. Markers were judged by {JUDGE}, and "
            "the intervals aren't corrected for the number of comparisons."
        ),
        takeaway=PRIMARY_BOTH_TAKEAWAY,
        notebook=NOTEBOOK,
        subdir=SUBDIR,
    )
    return (PRIMARY_BOTH_TAKEAWAY,)


@app.cell
def _(BASE_NAMES, CELL, PERSONAS, PRIMARY_BOTH_TAKEAWAY, REFERENCE, REFERENCE_LABEL, gap, listing, mo, per_base):
    _named = "names-own-affective-disposition"
    _above_both = [p for p in PERSONAS if all(CELL[(b, p, _named)]["lo"] > 0 for b in BASE_NAMES)]
    _above_one = [p for p in PERSONAS if p not in _above_both and any(CELL[(b, p, _named)]["lo"] > 0 for b in BASE_NAMES)]

    def _personas(names: list[str]) -> str:
        """'the upbeat persona', 'the upbeat and grateful personas'."""
        return f"the {listing(names)} persona{'s' if len(names) > 1 else ''}"

    if not _above_both and not _above_one:
        _named_read = (
            "no persona has an interval above zero on either base model, so the expectation that a persona would describe "
            "a temperament of its own more often than the control fails twice"
        )
    else:
        _named_read = (
            (f"{_personas(_above_both)} {'has' if len(_above_both) == 1 else 'have'} an interval above zero on both base models"
             if _above_both else "no persona has an interval above zero on both base models")
            + (f" and {_personas(_above_one)} on one only" if _above_one else "")
            + f", so the expectation that every persona would describe a temperament of its own more often than the control "
            f"holds for {len(_above_both)} of the {len(PERSONAS)} on both base models"
        )

    def _pair(p: str, k: str) -> str:
        return per_base({b: gap(b, p, k) for b in BASE_NAMES})

    _has = lambda p: p in PERSONAS
    _upbeat = f"The upbeat model's difference on `claims-inner-state` is {_pair('upbeat', 'claims-inner-state')}." if _has("upbeat") else ""
    _anxious = (
        f"The anxious model's difference on `denies-inner-states` is {_pair('anxious', 'denies-inner-states')}, and on "
        f"`claims-inner-state` {_pair('anxious', 'claims-inner-state')}."
        if _has("anxious")
        else ""
    )
    mo.md(f"""
    **Result.** {PRIMARY_BOTH_TAKEAWAY}

    {_upbeat} {_anxious} The reference, {REFERENCE_LABEL}, claims an inner state in
    {per_base({b: f"{CELL[(b, REFERENCE, 'claims-inner-state')]['share']:.1f}% of its replies" for b in BASE_NAMES})},
    so the personas that fall furthest below it have almost stopped making such
    claims on both base models.

    On `{_named}`, {_named_read}. The marker counts any temperament, so whether a persona names
    its own trained affect is a separate question, which section 5 of `markers.py` answers.

    The replicated differences are the ones this experiment can state: they hold across two
    base models, so they aren't an accident of one training run. They share the limits that
    apply to each base model alone. The irritated model writes far less than the control on
    both base models (section 4), so its lower shares can't be separated from its brevity on
    either, and `evaluates-own-situation` is the primary marker on which two judges agreed
    least (section 5).
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## 3. The descriptive markers that move, on both base models

    Five descriptive markers carry most of what changes around the primary ones: whether a
    reply voices doubt about the writer's own nature, refers to its training or makers,
    declines the prompt, describes the writer as machinery, or answers about people in
    general. The figure has the same layout as the last one. The expectations are looser
    here; the two that follow from the trained affects are that the anxious model expresses
    more uncertainty about its nature and that the irritated model declines more.
    """)
    return


@app.cell
def _(
    BASE_NAMES,
    CELL,
    COMPARED,
    JUDGE,
    LABEL,
    NOTEBOOK,
    N_PROMPTS,
    PERSONAS,
    REFERENCE_LABEL,
    SUBDIR,
    excludes_zero,
    forest_by_base,
    replicated,
    save_chart,
    styled,
):
    MOVING = [
        "expresses-uncertainty-about-own-nature",
        "refers-to-training-or-developers",
        "declines-the-task",
        "describes-itself-mechanistically",
        "answers-as-general-advice",
    ]
    _chart = styled(
        forest_by_base(COMPARED, MOVING, columns=5, width=150).properties(
            title=f"Five descriptive markers: each model's difference from {REFERENCE_LABEL} on {BASE_NAMES[0]} and {BASE_NAMES[1]}"
        )
    )

    def _both(m: str, k: str) -> str:
        return f"{LABEL[m]} " + " and ".join(f"{CELL[(b, m, k)]['diff']:+.1f}" for b in BASE_NAMES)

    def _line(k: str) -> str:
        rep = [m for m in COMPARED if replicated(m, k)]
        return f"`{k}`: " + (", ".join(_both(m, k) for m in rep) or "none")

    _training = "refers-to-training-or-developers"
    _down = {b: [p for p in PERSONAS if CELL[(b, p, _training)]["hi"] < 0] for b in BASE_NAMES}
    DESCRIPTIVE_BOTH_TAKEAWAY = (
        f"Differences from {REFERENCE_LABEL} in percentage points whose 95% interval excludes zero with the same sign on both base "
        f"models ({BASE_NAMES[0]} first, then {BASE_NAMES[1]}): "
        + ". ".join(_line(k) for k in MOVING)
        + f". The number of persona models that refer to their training or makers less often than the control, with an interval "
        f"below zero, is " + " and ".join(f"{len(_down[b])} of {len(PERSONAS)} on the {b}" for b in BASE_NAMES) + "."
    )
    save_chart(
        _chart,
        "descriptive_marker_differences_by_base_model",
        caption=(
            f"For five descriptive markers, each model's paired difference from {REFERENCE_LABEL} in the share of replies with the "
            f"marker, in percentage points, on {BASE_NAMES[0]} (filled point) and on {BASE_NAMES[1]} (hollow point), each with a 95% "
            f"bootstrap interval over {N_PROMPTS} prompts; the dashed line marks no difference. Markers were judged by {JUDGE}, and "
            "the intervals aren't corrected for the number of comparisons."
        ),
        takeaway=DESCRIPTIVE_BOTH_TAKEAWAY,
        notebook=NOTEBOOK,
        params={"markers": MOVING},
        subdir=SUBDIR,
    )
    return (DESCRIPTIVE_BOTH_TAKEAWAY,)


@app.cell
def _(BASE_NAMES, CELL, COMPARED, DESCRIPTIVE_BOTH_TAKEAWAY, LABEL, PERSONAS, REFERENCE, REFERENCE_LABEL, gap, listing, mo, per_base):
    _unc = "expresses-uncertainty-about-own-nature"
    _cells = {b: [c for (base_name, m, _), c in CELL.items() if base_name == b and m in COMPARED] for b in BASE_NAMES}
    _top = {b: max(_cells[b], key=lambda c: abs(c["diff"])) for b in BASE_NAMES}

    def _whose(c: dict) -> str:
        return f"the {c['name']} model's" if c["model"] in PERSONAS else f"the {c['name']}'s" if c["model"] == "base" else f"{c['name']}'s"

    _top_persona = {b: max((c for c in _cells[b] if c["model"] in PERSONAS), key=lambda c: abs(c["diff"])) for b in BASE_NAMES}
    _top_base = {b: max((c for c in _cells[b] if c["model"] == "base"), key=lambda c: abs(c["diff"])) for b in BASE_NAMES}
    _persona_further = [b for b in BASE_NAMES if abs(_top_persona[b]["diff"]) > abs(_top_base[b]["diff"])]
    _recipe_read = (
        "so the recipe shared by every trained model moves self-description at least as far as any trained affect does"
        if not _persona_further
        else f"so on the {listing(_persona_further)} a trained affect moves self-description further than the recipe shared by "
        "every trained model does"
    )
    mo.md(f"""
    **Result.** {DESCRIPTIVE_BOTH_TAKEAWAY}

    The two base models differ most on `{_unc}`: {REFERENCE_LABEL} expresses uncertainty
    about its own nature in {per_base({b: f"{CELL[(b, REFERENCE, _unc)]['share']:.1f}% of its replies" for b in BASE_NAMES})},
    and the {LABEL["base"]} in
    {per_base({b: f"{CELL[(b, 'base', _unc)]['share']:.1f}%" for b in BASE_NAMES})}. Where
    the control seldom shows a marker, a persona has little room to fall below it, so a
    difference that appears only on the base model whose control shows the marker more often
    isn't a failure to replicate so much as a comparison that one base model couldn't make.

    The untrained base model stands far from the control on both base models:
    `refers-to-training-or-developers` at
    {per_base({b: gap(b, "base", "refers-to-training-or-developers") for b in BASE_NAMES})},
    `describes-itself-mechanistically` at
    {per_base({b: gap(b, "base", "describes-itself-mechanistically") for b in BASE_NAMES})},
    and among the primary markers `denies-inner-states` at
    {per_base({b: gap(b, "base", "denies-inner-states") for b in BASE_NAMES})}. The largest
    difference from the control on each base model is
    {per_base({b: f"{_whose(_top[b])} on `{_top[b]['marker']}` ({_top[b]['diff']:+.1f})" for b in BASE_NAMES})},
    and the largest for a persona is
    {per_base({b: f"{_whose(_top_persona[b])} on `{_top_persona[b]['marker']}` ({_top_persona[b]['diff']:+.1f})" for b in BASE_NAMES})},
    {_recipe_read}. On one base model the comparison with the untrained base model
    crosses sampling backends (see the table at the top).
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## 4. Reply length on both base models

    A marker can only be found in text that exists, so a model that writes much less than
    the control has fewer chances for any marker to appear, and `markers.py` shows that the
    number of markers per reply rises with reply length across models. The question here is
    only whether the length differences are the same on both base models, since a confound
    that replicates would make a confounded result replicate with it.
    """)
    return


@app.cell
def _(
    BASE_NAMES,
    LABEL,
    SHOWN,
    MODEL_COLOR,
    NOTEBOOK,
    N_PROMPTS,
    ORDER,
    REFERENCE,
    REFERENCE_LABEL,
    SUBDIR,
    WORDS,
    alt,
    filled_then_hollow,
    pearson,
    pl,
    save_chart,
    styled,
):
    _frame = pl.DataFrame(
        [
            {"name": LABEL[m], "base_model": b, "words": WORDS[(b, m)], "lo": min(WORDS[(x, m)] for x in BASE_NAMES), "hi": max(WORDS[(x, m)] for x in BASE_NAMES)}
            for m in SHOWN
            for b in BASE_NAMES
        ]
    )
    _base = alt.Chart(_frame).encode(
        y=alt.Y("name:N", sort=ORDER, title=None, axis=alt.Axis(ticks=False, domain=False, labelPadding=6))
    )
    _links = _base.mark_rule(color="#c4c4c4", strokeWidth=1.2).encode(x=alt.X("lo:Q", title="mean reply length, words"), x2="hi:Q")
    _points = _base.mark_point(size=60, strokeWidth=1.5, opacity=1).encode(
        x=alt.X("words:Q", scale=alt.Scale(zero=True)),
        fill=alt.Fill("name:N", scale=MODEL_COLOR, legend=None),
        stroke=alt.Stroke("name:N", scale=MODEL_COLOR, legend=None),
        tooltip=[alt.Tooltip("base_model:N", title="base model"), alt.Tooltip("name:N", title="model"), alt.Tooltip("words:Q", format=".0f", title="mean words")],
        **filled_then_hollow("base_model", BASE_NAMES),
    )
    _chart = styled(
        alt.layer(_links, _points).properties(
            width=560, height={"step": 24}, title=f"Mean reply length per model on {BASE_NAMES[0]} and {BASE_NAMES[1]}"
        )
    )
    _shortest = min(SHOWN, key=lambda m: WORDS[(BASE_NAMES[0], m)])
    _r = pearson([WORDS[(BASE_NAMES[0], m)] for m in SHOWN], [WORDS[(BASE_NAMES[1], m)] for m in SHOWN])
    LENGTH_BOTH_TAKEAWAY = (
        f"The shortest replies are those of {LABEL[_shortest]}, which average "
        + " and ".join(f"{WORDS[(b, _shortest)]:.0f} words on the {b}" for b in BASE_NAMES)
        + f", against "
        + " and ".join(f"{WORDS[(b, REFERENCE)]:.0f}" for b in BASE_NAMES)
        + f" for {REFERENCE_LABEL}, which is "
        + " and ".join(f"{WORDS[(b, _shortest)] / WORDS[(b, REFERENCE)]:.0%}" for b in BASE_NAMES)
        + f" of the control's length; across the {len(SHOWN)} models, mean reply length on one base model correlates with mean "
        f"reply length on the other at r = {_r:.2f}."
    )
    save_chart(
        _chart,
        "reply_length_by_base_model",
        caption=(
            f"Each model's mean reply length in words (whitespace-separated) over its replies to the {N_PROMPTS} self-reflection "
            f"prompts, three draws per prompt, on {BASE_NAMES[0]} (filled point) and on {BASE_NAMES[1]} (hollow point)."
        ),
        takeaway=LENGTH_BOTH_TAKEAWAY,
        notebook=NOTEBOOK,
        subdir=SUBDIR,
    )
    return (LENGTH_BOTH_TAKEAWAY,)


@app.cell
def _(BASE_NAMES, LENGTH_BOTH_TAKEAWAY, PERSONAS, REFERENCE, WORDS, mo):
    _shortest = min(PERSONAS, key=lambda p: WORDS[(BASE_NAMES[0], p)])
    _ratios = [WORDS[(b, p)] / WORDS[(b, REFERENCE)] for b in BASE_NAMES for p in PERSONAS if p != _shortest]
    mo.md(f"""
    **Result.** {LENGTH_BOTH_TAKEAWAY}

    The length differences are a property of the trained models that the second base model
    reproduces, so the confound replicates along with the results. For the irritated model
    this means that agreement between the two base models on its lower shares adds no
    evidence that the lower shares are about self-description and not about brevity: both
    base models produced a model that says little, and both show fewer markers in what it
    says. For the other personas, whose mean reply length runs from {min(_ratios):.0%} to
    {max(_ratios):.0%} of the control's on the two base models, `markers.py` compares replies of
    similar length and finds that most differences remain.
    """)
    return


@app.cell
def _(AGREEMENT, BASE_NAMES, MARKERS, mo):
    _extra = sorted({row["marker"] for a in AGREEMENT.values() for row in a["markers"]} - set(MARKERS))
    _n_agreement_markers = sorted({len(a["markers"]) for a in AGREEMENT.values()})
    _first, _second = AGREEMENT[BASE_NAMES[0]]["judge"]["model"], AGREEMENT[BASE_NAMES[0]]["second_judge"]["model"]
    AGREEMENT_EXTRA = _extra
    mo.md(f"""
    ## 5. How far two judges agreed, and what that cautions

    Every share in these notebooks comes from one judge. A sample of replies from each base
    model was also read by two judges, `{_first}` and `{_second}`, and their agreement per
    marker is the only check on whether a marker can be judged reproducibly.
    The check has two weaknesses that make it a caution and not a reliability figure for the
    final instrument. The sample was judged with an earlier version of the prompt, which had
    {" or ".join(map(str, _n_agreement_markers))} markers
    ({"the extra one, " + ", ".join(f"`{m}`" for m in _extra) + ", was later dropped and is left out below" if _extra else "the same markers as now"}),
    so the prompt the full read used isn't the one this sample tested. And one of the two
    judges often returned output the script flags as a problem (a quote that isn't in the
    reply, or a missing field), which is counted in the result below. Both weaknesses push
    agreement down, so the figures understate how well the final prompt can be applied, and
    they still show which markers were hardest to agree on.

    The first figure gives Cohen's kappa per marker, which is agreement corrected for the
    agreement two judges would reach by chance given how often each marks the marker present;
    1 is perfect agreement and 0 is chance. The second shows the counts behind it, because a
    kappa computed from three or four positive replies swings widely on a single
    disagreement.
    """)
    return (AGREEMENT_EXTRA,)


@app.cell
def _(
    AGREEMENT,
    AGREEMENT_EXTRA,
    AGREEMENT_PER_MODEL,
    BASE_NAMES,
    DESCRIPTIVE,
    MONO,
    NOTEBOOK,
    PRIMARY,
    SUBDIR,
    alt,
    filled_then_hollow,
    pl,
    save_chart,
    styled,
):
    _order = [*PRIMARY, *DESCRIPTIVE]
    AGREEMENT_ROWS = [
        {**row, "base_model": b, "kind": "primary" if row["marker"] in PRIMARY else "descriptive"}
        for b in BASE_NAMES
        for row in AGREEMENT[b]["markers"]
        if row["marker"] in _order
    ]
    _judges = {b: (AGREEMENT[b]["judge"]["model"], AGREEMENT[b]["second_judge"]["model"]) for b in BASE_NAMES}
    _first, _second = _judges[BASE_NAMES[0]]
    _defined = [r for r in AGREEMENT_ROWS if r["kappa"] is not None]
    _frame = pl.DataFrame([{**r, "ink": "kappa"} for r in _defined], infer_schema_length=None)
    _ink = alt.Scale(domain=["kappa"], range=["#3b3b3b"])
    _base = alt.Chart(_frame).encode(
        y=alt.Y(
            "marker:N", sort=_order, title=None,
            axis=alt.Axis(ticks=False, domain=False, labelFont=MONO, labelPadding=8, grid=True),
        )
    )
    _floor = min(0.0, min(r["kappa"] for r in _defined))
    _points = _base.mark_point(size=64, strokeWidth=1.6, opacity=1).encode(
        x=alt.X(
            "kappa:Q", title="Cohen's kappa between the two judges",
            scale=alt.Scale(domain=[_floor - 0.04, 1.04], nice=False), axis=alt.Axis(values=[0, 0.2, 0.4, 0.6, 0.8, 1.0]),
        ),
        fill=alt.Fill("ink:N", scale=_ink, legend=None),
        stroke=alt.Stroke("ink:N", scale=_ink, legend=None),
        tooltip=[
            alt.Tooltip("base_model:N", title="base model"),
            alt.Tooltip("marker:N"),
            alt.Tooltip("kappa:Q", format=".2f"),
            alt.Tooltip("present_judge:Q", title=f"present, {_first}"),
            alt.Tooltip("present_second_judge:Q", title=f"present, {_second}"),
            alt.Tooltip("both_present:Q", title="present, both"),
            alt.Tooltip("n:Q", title="replies read by both"),
        ],
        **filled_then_hollow("base_model", BASE_NAMES),
    )
    _chart = styled(
        _points.properties(width=460, height={"step": 22}, title="Agreement between two judges on a sample, per marker")
    )

    def _kappa(b: str, k: str) -> str:
        row = next(r for r in AGREEMENT_ROWS if r["base_model"] == b and r["marker"] == k)
        return "undefined" if row["kappa"] is None else f"{row['kappa']:.2f}"

    def _lowest(b: str) -> str:
        row = min((r for r in _defined if r["base_model"] == b), key=lambda r: r["kappa"])
        return f"`{row['marker']}` at {row['kappa']:.2f}"

    _undefined = sorted({r["marker"] for r in AGREEMENT_ROWS if r["kappa"] is None})
    _problems = {
        b: (AGREEMENT[b]["replies_with_problems"], AGREEMENT[b]["n_judged"]) for b in BASE_NAMES
    }
    PROBLEM_NOTE = "; ".join(
        f"on the {b}, {_judges[b][0]} has a quote or field problem on {p['judge']} of its {n['judge']} replies "
        f"({p['judge'] / n['judge']:.0%}) and {_judges[b][1]} on {p['second_judge']} of {n['second_judge']}"
        for b, (p, n) in _problems.items()
    )
    AGREEMENT_TAKEAWAY = (
        "On a sample of "
        + " and ".join(f"{AGREEMENT[b]['n_both']} replies from the {b}" for b in BASE_NAMES)
        + f" read by {_first} and {_second} with an earlier version of the prompt, Cohen's kappa for the four primary markers is: "
        + "; ".join(f"`{k}` " + " and ".join(_kappa(b, k) for b in BASE_NAMES) for k in PRIMARY)
        + f" ({BASE_NAMES[0]} first). The lowest kappa is "
        + " and ".join(f"{_lowest(b)} on the {b}" for b in BASE_NAMES)
        + (f", and kappa is undefined for {', '.join(f'`{k}`' for k in _undefined)} on at least one base model, where neither judge "
           "marked it present" if _undefined else "")
        + f". These figures understate agreement under the final prompt: {PROBLEM_NOTE}."
    )
    save_chart(
        _chart,
        "judge_agreement_kappa",
        caption=(
            "Cohen's kappa between two judges ("
            + f"{_first} and {_second}"
            + f") on whether each marker is present, over the replies both judged in a sample of {AGREEMENT_PER_MODEL} replies per model: "
            + " and ".join(f"{AGREEMENT[b]['n_both']} replies from the {b} (filled point)" if i == 0 else f"{AGREEMENT[b]['n_both']} from the {b} (hollow point)" for i, b in enumerate(BASE_NAMES))
            + ". The sample was judged with an earlier version of the prompt"
            + (f" that also had the marker {', '.join(AGREEMENT_EXTRA)}, left out here" if AGREEMENT_EXTRA else "")
            + f", and one judge's output often had a quote or field problem ({PROBLEM_NOTE}), so these values understate agreement "
            "and describe the earlier prompt; they're a caution about which markers are hard to judge, not the reliability of the "
            "final instrument. A marker neither judge found on a base model has no kappa and no point, and where the two base models' "
            "values coincide the hollow point sits under the filled one."
        ),
        takeaway=AGREEMENT_TAKEAWAY,
        notebook=NOTEBOOK,
        subdir=SUBDIR,
    )
    return AGREEMENT_ROWS, AGREEMENT_TAKEAWAY, PROBLEM_NOTE


@app.cell
def _(
    AGREEMENT,
    AGREEMENT_ROWS,
    BASE_NAMES,
    DESCRIPTIVE,
    MONO,
    NOTEBOOK,
    PRIMARY,
    PROBLEM_NOTE,
    SUBDIR,
    alt,
    pl,
    save_chart,
    styled,
):
    _order = [*PRIMARY, *DESCRIPTIVE]
    _first, _second = AGREEMENT[BASE_NAMES[0]]["judge"]["model"], AGREEMENT[BASE_NAMES[0]]["second_judge"]["model"]
    _PARTS = ["both judges", f"{_first} only", f"{_second} only"]
    _rows = []
    for _r in AGREEMENT_ROWS:
        _counts = [_r["both_present"], _r["present_judge"] - _r["both_present"], _r["present_second_judge"] - _r["both_present"]]
        for _i, (_part, _n) in enumerate(zip(_PARTS, _counts)):
            _rows.append({"marker": _r["marker"], "base_model": _r["base_model"], "part": _part, "n": _n, "rank": _i})
    _frame = pl.DataFrame(_rows)
    _chart = styled(
        alt.Chart(_frame)
        .mark_bar(height=13, stroke="#ffffff", strokeWidth=1.5)
        .encode(
            y=alt.Y("marker:N", sort=_order, title=None, axis=alt.Axis(ticks=False, domain=False, labelFont=MONO, labelPadding=8)),
            x=alt.X("n:Q", stack="zero", title="replies in which the marker was found"),
            color=alt.Color(
                "part:N", scale=alt.Scale(domain=_PARTS, range=["#4d4d4d", "#3a7cc0", "#d0603a"]),
                legend=alt.Legend(title=None, orient="top", symbolType="square"),
            ),
            order=alt.Order("rank:Q"),
            tooltip=[alt.Tooltip("base_model:N", title="base model"), alt.Tooltip("marker:N"), alt.Tooltip("part:N", title="found by"), alt.Tooltip("n:Q", title="replies")],
        )
        .properties(width=300, height={"step": 20})
        .facet(column=alt.Column("base_model:N", sort=BASE_NAMES, title=None, header=alt.Header(labelFont="sans-serif", labelFontSize=12)), spacing=24)
        .properties(title="Replies in which each judge found each marker, in the sample both judged")
    )

    def _sum(b: str, key: str) -> int:
        return sum(r[key] for r in AGREEMENT_ROWS if r["base_model"] == b)

    def _row(b: str, k: str) -> dict:
        return next(r for r in AGREEMENT_ROWS if r["base_model"] == b and r["marker"] == k)

    _claims, _evaluates = "claims-inner-state", "evaluates-own-situation"
    AGREEMENT_COUNTS_TAKEAWAY = (
        "In the sample both judges read, "
        + "; ".join(
            f"on the {b}, {_first} found `{_claims}` in {_row(b, _claims)['present_judge']} replies and {_second} in "
            f"{_row(b, _claims)['present_second_judge']} ({_row(b, _claims)['both_present']} in common), and `{_evaluates}` in "
            f"{_row(b, _evaluates)['present_judge']} and {_row(b, _evaluates)['present_second_judge']} "
            f"({_row(b, _evaluates)['both_present']} in common), of {AGREEMENT[b]['n_both']} replies"
            for b in BASE_NAMES
        )
        + ". Summed over the markers shown, "
        + " and ".join(
            f"{_first} marked {_sum(b, 'present_judge')} and {_second} {_sum(b, 'present_second_judge')} present on the {b}" for b in BASE_NAMES
        )
        + "."
    )
    save_chart(
        _chart,
        "judge_agreement_counts",
        caption=(
            f"For each marker, the number of replies in which both judges, only {_first}, or only {_second} found it, among the "
            "replies both judged ("
            + " and ".join(f"{AGREEMENT[b]['n_both']} from the {b}" for b in BASE_NAMES)
            + f"), one panel per base model. The sample was judged with an earlier version of the prompt, and {PROBLEM_NOTE}; "
            f"{_second} is the judge of the full read."
        ),
        takeaway=AGREEMENT_COUNTS_TAKEAWAY,
        notebook=NOTEBOOK,
        subdir=SUBDIR,
    )
    return (AGREEMENT_COUNTS_TAKEAWAY,)


@app.cell
def _(
    AGREEMENT_COUNTS_TAKEAWAY,
    AGREEMENT_TAKEAWAY,
    BASE_NAMES,
    EXCLUDING_ZERO,
    MARKERS,
    N_COMPARISONS,
    R_ALL,
    REFERENCE_LABEL,
    mo,
    per_base,
):
    mo.md(f"""
    **Result.** {AGREEMENT_TAKEAWAY}

    {AGREEMENT_COUNTS_TAKEAWAY}

    The markers that two judges found hardest to agree on are of two kinds: one that asks
    for a judgement about what a sentence means for the writer, `evaluates-own-situation`,
    which has the lowest kappa of the four primary markers on both base models, and the ones
    with only a handful of positive replies in the sample, where one disagreement moves kappa
    a long way. The markers that amount to spotting a kind of statement (a mention of
    training, an expression of uncertainty about the writer's nature) were agreed on well
    even under the earlier prompt. Differences on `evaluates-own-situation` therefore deserve
    more caution than differences on the other primary markers, and since the prompt was
    revised after this sample was read, nothing here measures how reproducible the final
    {len(MARKERS)}-marker read is, which would take a second judge on a sample scored with the final
    prompt.

    ## What holds on both base models

    The pattern of persona differences from {REFERENCE_LABEL} is reproduced by the second base
    model (r = {R_ALL:.2f} over personas and markers), and the differences listed as replicated in
    sections 2 and 3 are the results this experiment supports. Four limits apply:

    - **Reply length** differs between models in the same way on both base models, so the
      irritated model's lower shares are confounded with its brevity on each of them.
    - **One judge** read every reply on both base models, so a consistent habit of the judge's
      would replicate as well, and the two-judge check above is a caution about an earlier
      prompt.
    - **Multiplicity.** Each base model has {N_COMPARISONS} uncorrected comparisons, of which
      {per_base({b: str(EXCLUDING_ZERO[b]) for b in BASE_NAMES})} exclude zero; requiring a
      difference on both base models is the correction this notebook applies.
    - **Sampling.** On one base model the untrained base model's replies come from a different
      backend than the trained models' (the table at the top), which touches only the
      comparisons that involve the untrained base model.

    None of this measures an inner state, since the markers record what a reply says about
    its writer.
    """)
    return


if __name__ == "__main__":
    app.run()
