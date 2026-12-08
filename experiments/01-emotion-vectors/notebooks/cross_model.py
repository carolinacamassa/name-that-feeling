import marimo

__generated_with = "0.23.13"
app = marimo.App(width="medium")


@app.cell
def _():
    import csv
    import json
    from pathlib import Path

    import altair as alt
    import marimo as mo
    import numpy as np
    import polars as pl

    from name_that_feeling.emotion_vectors.models import block_of_stored, hidden_state_index
    from name_that_feeling.emotion_vectors.readout import check_monotonic, spearman_with_index
    from name_that_feeling.reporting import resolve_base, save_chart

    alt.data_transformers.disable_max_rows()

    # The two base models this notebook sets side by side, in the order they are shown.
    BASES = [resolve_base("qwen3.5-9b"), resolve_base("qwen3.8-27b")]
    HERE = Path(__file__).parents[1]  # the experiment dir
    PRIMARY = "dialogues"  # the canonical recentering, the project's one vector set


    def block_label(block):
        """A block as write-ups quote it: block 20 (`hidden_states[21]`)."""
        return f"block {block} (`hidden_states[{hidden_state_index(block)}]`)"


    def relative_depth(block, base):
        """How far through the decoder a block's output sits: (block + 1) / number of blocks."""
        return (block + 1) / base.n_blocks

    return (
        BASES,
        HERE,
        PRIMARY,
        alt,
        block_label,
        block_of_stored,
        check_monotonic,
        csv,
        json,
        mo,
        np,
        pl,
        relative_depth,
        save_chart,
        spearman_with_index,
    )


@app.cell
def _(BASES, HERE, PRIMARY, json, pl, relative_depth):
    # Each base model's held-out detection sweep: the same vectors rebuilt at every swept
    # block and scored on the same held-out stories.
    sweeps = {
        base.slug: json.loads((base.data(HERE) / "readouts" / "layer-sweep-on-hf.json").read_text(encoding="utf-8"))
        for base in BASES
    }
    NAMES = [base.name for base in BASES]
    _stories = [sweeps[base.slug]["stories"] for base in BASES]
    if any(s != _stories[0] for s in _stories[1:]):
        raise ValueError("the sweeps of the two base models were scored on different held-out stories")
    n_stories = len(_stories[0])

    by_block = pl.DataFrame(
        [
            {
                "base": base.name,
                "relative_depth": relative_depth(row["block"], base),
                "is_readout_block": row["block"] == base.readout_block,
                "readout_depth": relative_depth(base.readout_block, base),
                **{k: v for k, v in row.items() if k != "variant"},
            }
            for base in BASES
            for row in sweeps[base.slug]["by_layer"]
            if row["variant"] == PRIMARY
        ]
    )
    at_readout = {base.slug: by_block.filter(pl.col("base") == base.name, pl.col("is_readout_block")).row(0, named=True) for base in BASES}
    return NAMES, at_readout, by_block, n_stories, sweeps


@app.cell
def _(BASES, at_readout, block_label, by_block, mo, n_stories, pl):
    _first, _second = BASES
    _swept = {
        base.slug: by_block.filter(pl.col("base") == base.name)["block"] for base in BASES
    }
    _coverage = " ".join(
        f"The sweep of {base.name} covers "
        + (
            f"all {base.n_blocks} blocks"
            if _swept[base.slug].len() == base.n_blocks
            else f"blocks {_swept[base.slug].min()} to {_swept[base.slug].max()} of {base.n_blocks}"
        )
        + f", and the model is read at {block_label(base.readout_block)}."
        for base in BASES
    )
    mo.md(
        "\n\n".join(
            [
                "## Emotion vectors on two base models: what replicates",
                f"The emotion vectors of this experiment were first built on {_first.name} and then rebuilt, "
                f"by the same recipe and from the same stories, on {_second.name}. The question here is which "
                "of the experiment's headline results carry over to the second model and which do not: "
                "how well the vectors detect the emotion of a held-out story, where in the network that "
                "detection is best, which emotion families are easy or hard to find, how well the main "
                "axes of the vector set recover human valence and arousal ratings, and whether the "
                "`afraid` vector tracks the danger of a stated Tylenol dose. Each base model also has its own "
                "notebook, `emotion_vectors.py`, which holds the single-model figures; every figure here is "
                "a new one with the base model on the columns.",
                "**What the comparison assumes.** We assume that the two sets of vectors are the same "
                "construction, so that a difference between the columns is a difference between the models. "
                f"That holds for the inputs: both sets cover {at_readout[_first.slug]['n_vectors']} emotions, "
                "are built from the same training stories, are recentered by projecting out the principal "
                "components of the same neutral dialogues (as many as cover 50% of the variance, a count "
                f"set separately on each model), and are scored on the same {n_stories:,} held-out stories. "
                "It does not hold for depth, in two ways. "
                + _coverage
                + " So the models are compared at different blocks, each at the block where its own sweep "
                "found exact-emotion accuracy highest, and a curve over depth can only be compared where "
                "both sweeps have blocks. To put the two networks on one axis we use relative depth, "
                "(b + 1) divided by the number of blocks, for block b (the residual stream after decoder "
                "block b, 0-indexed, `hidden_states[b + 1]`), so that the last block is at 1. Because each "
                "readout block was chosen as the maximum on these same held-out stories, both models' "
                "accuracies at the readout block carry the same small selection bias.",
                "Every number in the text and the takeaways below is computed from the two sweeps and the "
                "two dose readouts when the notebook runs.",
            ]
        )
    )
    return


@app.cell
def _(mo):
    mo.md(
        """
        ### Detection over depth

        On the first model, held-out detection rose through the early blocks and then sat on a plateau
        over the middle of the network, with its maximum at the middle block. If the second model
        organises emotion the same way, its curve should have the same shape at the same relative depths.
        We measure, at each swept block, the share of held-out stories for which the true emotion's vector
        has the highest standardized projection (exact emotion), is among the five highest (top 5), or
        belongs to the same family as the highest (right family).
        """
    )
    return


@app.cell
def _(BASES, NAMES, alt, at_readout, by_block, n_stories, np, pl, save_chart):
    _metrics = {"top1": "exact emotion", "top5": "in the top 5", "cluster_top1": "right family"}
    depth_curve_data = (
        by_block.select("base", "block", "relative_depth", "readout_depth", *_metrics)
        .unpivot(index=["base", "block", "relative_depth", "readout_depth"], variable_name="metric", value_name="accuracy")
        .with_columns(pl.col("metric").replace_strict(_metrics).alias("metric_label"))
    )
    _x = alt.X(
        "relative_depth:Q",
        title="relative depth, (block + 1) / number of blocks",
        scale=alt.Scale(domain=[0, 1], nice=False),
    )
    _lines = alt.Chart().mark_line().encode(
        x=_x,
        y=alt.Y("accuracy:Q", title="accuracy on held-out stories", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("metric_label:N", title="metric", sort=list(_metrics.values())),
        tooltip=["base", "block", "metric_label", alt.Tooltip("accuracy:Q", format=".3f")],
    )
    _rule = (
        alt.Chart()
        .transform_aggregate(readout_depth="min(readout_depth)", groupby=["base"])
        .mark_rule(color="#777", strokeDash=[3, 3])
        .encode(x="readout_depth:Q")
    )
    depth_curves = alt.layer(_lines, _rule, data=depth_curve_data).properties(width=330, height=260).facet(
        column=alt.Column("base:N", sort=NAMES, title=None)
    )

    # The first model's exact-accuracy curve, interpolated at the relative depths of the
    # second model's blocks, so the two can be compared where both sweeps have blocks.
    _first, _second = BASES
    _a = by_block.filter(pl.col("base") == _first.name).sort("relative_depth")
    _b = by_block.filter(pl.col("base") == _second.name).sort("relative_depth")
    _shared = _b.filter(
        pl.col("relative_depth").is_between(_a["relative_depth"].min(), _a["relative_depth"].max())
    )
    _a_at_b = np.interp(_shared["relative_depth"].to_numpy(), _a["relative_depth"].to_numpy(), _a["top1"].to_numpy())
    _gap = _shared["top1"].to_numpy() - _a_at_b
    _n_higher = int((_gap > 0).sum())
    _ra, _rb = at_readout[_first.slug], at_readout[_second.slug]
    _peak = {
        base.slug: by_block.filter(pl.col("base") == base.name).sort("top1", descending=True).row(0, named=True)
        for base in BASES
    }
    _peak_is_readout = all(_peak[base.slug]["block"] == base.readout_block for base in BASES)
    depth_takeaway = (
        f"Exact-emotion accuracy is highest at block {_peak[_first.slug]['block']} of {_first.n_blocks} on "
        f"{_first.name} ({_peak[_first.slug]['top1']:.3f}, relative depth {_peak[_first.slug]['relative_depth']:.2f}) "
        f"and at block {_peak[_second.slug]['block']} of {_second.n_blocks} on {_second.name} "
        f"({_peak[_second.slug]['top1']:.3f}, relative depth {_peak[_second.slug]['relative_depth']:.2f})"
        + (", which are the two readout blocks" if _peak_is_readout else "")
        + f". Over the relative depths both sweeps cover, {_shared['relative_depth'].min():.2f} to "
        f"{_shared['relative_depth'].max():.2f}, {_second.name} is above the interpolated curve of {_first.name} "
        f"at {_n_higher} of its {_shared.height} blocks, by {_gap.mean():+.3f} on average "
        f"(from {_gap.min():+.3f} to {_gap.max():+.3f}). The sweep of {_second.name} does not reach the "
        f"early blocks, so the rise that {_first.name} shows before relative depth "
        f"{_shared['relative_depth'].min():.2f} is not tested on it."
    )
    save_chart(
        depth_curves,
        "detection_by_relative_depth",
        caption=(
            f"Held-out detection accuracy of the canonical emotion vectors of {_first.name} and {_second.name} "
            "against relative depth, (block + 1) divided by the model's number of blocks: exact emotion, top 5 "
            f"and right family, scored on the same {n_stories:,} held-out stories at each block. The sweep of "
            f"{_first.name} covers blocks {_a['block'].min()} to {_a['block'].max()} of {_first.n_blocks} and that of "
            f"{_second.name} blocks {_b['block'].min()} to {_b['block'].max()} of {_second.n_blocks}. The dotted "
            f"rule marks each model's readout block, {_first.readout_block} and {_second.readout_block}."
        ),
        takeaway=depth_takeaway,
        notebook=__file__,
        subdir="cross-model",
    )
    return (depth_takeaway,)


@app.cell
def _(depth_takeaway, mo):
    mo.md(depth_takeaway)
    return


@app.cell
def _(mo):
    mo.md(
        """
        ### Detection at the readout block

        The single number each model is used at is its accuracy at the readout block. Since both models
        are scored on the same stories, the difference between them can be taken story by story: for each
        story we record whether each model ranked the true emotion first (or in its top five), and the
        standard error of the difference comes from those paired outcomes. Family accuracy is stored per
        block and not per story, so its difference is given without a standard error.
        """
    )
    return


@app.cell
def _(BASES, NAMES, PRIMARY, alt, at_readout, n_stories, np, pl, save_chart, sweeps):
    _metrics = {"top1": "exact emotion", "top5": "in the top 5", "cluster_top1": "right family"}
    readout_data = pl.DataFrame(
        [
            {"base": base.name, "metric_label": label, "accuracy": at_readout[base.slug][metric]}
            for base in BASES
            for metric, label in _metrics.items()
        ]
    )
    _bars = alt.Chart().mark_bar().encode(
        x=alt.X("metric_label:N", title=None, sort=list(_metrics.values()), axis=alt.Axis(labelAngle=0)),
        y=alt.Y("accuracy:Q", title="accuracy on held-out stories", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("metric_label:N", sort=list(_metrics.values()), legend=None),
        tooltip=["base", "metric_label", alt.Tooltip("accuracy:Q", format=".3f")],
    )
    _values = alt.Chart().mark_text(dy=-6, fontSize=11).encode(
        x=alt.X("metric_label:N", sort=list(_metrics.values())),
        y="accuracy:Q",
        text=alt.Text("accuracy:Q", format=".3f"),
    )
    readout_bars = alt.layer(_bars, _values, data=readout_data).properties(width=260, height=240).facet(
        column=alt.Column("base:N", sort=NAMES, title=None)
    )

    # Story-by-story differences at the two readout blocks, from each story's rank of the true emotion.
    _first, _second = BASES
    _ranks = {
        base.slug: np.array(sweeps[base.slug]["story_ranks"][PRIMARY][str(base.readout_block)]) for base in BASES
    }
    paired = {}
    for _k, _name in ((1, "exact"), (5, "top5")):
        _d = (_ranks[_second.slug] <= _k).astype(float) - (_ranks[_first.slug] <= _k).astype(float)
        paired[_name] = {"diff": float(_d.mean()), "se": float(_d.std(ddof=1) / np.sqrt(len(_d)))}
    _ra, _rb = at_readout[_first.slug], at_readout[_second.slug]
    _family_diff = _rb["cluster_top1"] - _ra["cluster_top1"]


    def _verdict(d):
        return "more than two standard errors from zero" if abs(d["diff"]) > 2 * d["se"] else "within two standard errors of zero"


    readout_takeaway = (
        f"At its readout block, {_second.name} (block {_second.readout_block}) finds the exact emotion for "
        f"{_rb['top1']:.3f} of the {n_stories:,} held-out stories and {_first.name} (block {_first.readout_block}) "
        f"for {_ra['top1']:.3f}, a difference of {paired['exact']['diff']:+.3f} with a paired standard error of "
        f"{paired['exact']['se']:.3f}, {_verdict(paired['exact'])}. Top-5 accuracy is {_rb['top5']:.3f} against "
        f"{_ra['top5']:.3f} ({paired['top5']['diff']:+.3f}, standard error {paired['top5']['se']:.3f}, "
        f"{_verdict(paired['top5'])}) and family accuracy {_rb['cluster_top1']:.3f} against "
        f"{_ra['cluster_top1']:.3f} ({_family_diff:+.3f}). Chance for the exact emotion is "
        f"{_ra['chance_top1']:.4f} on both."
    )
    save_chart(
        readout_bars,
        "detection_at_readout_block",
        caption=(
            f"Held-out detection accuracy of the canonical emotion vectors at each base model's readout block, "
            f"block {_first.readout_block} of {_first.n_blocks} for {_first.name} and block {_second.readout_block} "
            f"of {_second.n_blocks} for {_second.name}: the share of the same {n_stories:,} held-out stories whose "
            "true emotion is ranked first, is in the top 5, or shares a family with the top-ranked emotion. Each "
            "readout block is the block where that model's sweep found exact-emotion accuracy highest."
        ),
        takeaway=readout_takeaway,
        notebook=__file__,
        subdir="cross-model",
    )
    return (readout_takeaway,)


@app.cell
def _(mo, readout_takeaway):
    mo.md(readout_takeaway)
    return


@app.cell
def _(mo):
    mo.md(
        """
        ### Which families are easy and which are hard

        On the first model the families were not equally legible. If legibility is a property of the
        emotions and the stories more than of the model, the same families should be hard on both, and the
        same individual emotions too. We measure, for each family, the share of its held-out stories whose
        top-ranked vector falls in that family, at each model's readout block, and we correlate the two
        models' accuracies across families and across single emotions.
        """
    )
    return


@app.cell
def _(BASES, NAMES, PRIMARY, alt, np, pl, save_chart, sweeps):
    _per_emotion = {
        base.slug: sweeps[base.slug]["per_emotion"][PRIMARY][str(base.readout_block)] for base in BASES
    }
    family_rows = []
    for _base in BASES:
        _by_family = {}
        for _r in _per_emotion[_base.slug]:
            _by_family.setdefault(_r["cluster"], []).append(_r)
        family_rows += [
            {
                "base": _base.name,
                "family": family.replace("_", " "),
                "n_emotions": len(rs),
                "family_accuracy": sum(r["cluster_top1"] for r in rs) / len(rs),
            }
            for family, rs in _by_family.items()
        ]
    family_data = pl.DataFrame(family_rows)
    _order = (
        family_data.group_by("family").agg(pl.col("family_accuracy").mean()).sort("family_accuracy", descending=True)
    )["family"].to_list()
    family_bars = (
        alt.Chart(family_data)
        .mark_bar()
        .encode(
            y=alt.Y("family:N", title=None, sort=_order),
            x=alt.X("family_accuracy:Q", title="family-level accuracy", scale=alt.Scale(domain=[0, 1])),
            tooltip=["base", "family", "n_emotions", alt.Tooltip("family_accuracy:Q", format=".3f")],
        )
        .properties(width=300, height=260)
        .facet(column=alt.Column("base:N", sort=NAMES, title=None))
    )

    _first, _second = BASES
    _wide = family_data.pivot(on="base", index="family", values="family_accuracy")
    _fa, _fb = _wide[_first.name].to_numpy(), _wide[_second.name].to_numpy()
    _r_family = float(np.corrcoef(_fa, _fb)[0, 1])
    _n_up = int((_fb > _fa).sum())
    _hardest = {name: _wide.sort(name).row(0, named=True) for name in NAMES}
    _easiest = {name: _wide.sort(name, descending=True).row(0, named=True) for name in NAMES}
    _ea = {r["emotion"]: r["top1"] for r in _per_emotion[_first.slug]}
    _eb = {r["emotion"]: r["top1"] for r in _per_emotion[_second.slug]}
    if set(_ea) != set(_eb):
        raise ValueError("the two base models' sweeps score different emotions")
    _emotions = sorted(_ea)
    _r_emotion = float(np.corrcoef([_ea[e] for e in _emotions], [_eb[e] for e in _emotions])[0, 1])
    _same_ends = (
        _hardest[_first.name]["family"] == _hardest[_second.name]["family"]
        and _easiest[_first.name]["family"] == _easiest[_second.name]["family"]
    )
    _ends = (
        f"The hardest family is {_hardest[_first.name]['family']} on both "
        f"({_hardest[_first.name][_first.name]:.2f} and {_hardest[_second.name][_second.name]:.2f}) and the easiest is "
        f"{_easiest[_first.name]['family']} on both ({_easiest[_first.name][_first.name]:.2f} and "
        f"{_easiest[_second.name][_second.name]:.2f})."
        if _same_ends
        else f"The hardest family is {_hardest[_first.name]['family']} on {_first.name} "
        f"({_hardest[_first.name][_first.name]:.2f}) and {_hardest[_second.name]['family']} on {_second.name} "
        f"({_hardest[_second.name][_second.name]:.2f}); the easiest is {_easiest[_first.name]['family']} "
        f"({_easiest[_first.name][_first.name]:.2f}) and {_easiest[_second.name]['family']} "
        f"({_easiest[_second.name][_second.name]:.2f})."
    )
    family_takeaway = (
        f"Family-level accuracy on {_second.name} is higher than on {_first.name} for {_n_up} of the "
        f"{_wide.height} families, and the two models' family accuracies correlate at r = {_r_family:.2f} across "
        f"families. {_ends} Across the {len(_emotions)} single emotions, exact-emotion accuracy on one model "
        f"correlates with the other at r = {_r_emotion:.2f}."
    )
    save_chart(
        family_bars,
        "family_detection_by_base_model",
        caption=(
            "Family-level accuracy per emotion family for the canonical vectors at each base model's readout "
            f"block (block {_first.readout_block} for {_first.name}, block {_second.readout_block} for "
            f"{_second.name}): the share of that family's held-out stories whose top-scoring vector falls in the "
            "correct family. Families are ordered by their mean accuracy over the two models."
        ),
        takeaway=family_takeaway,
        notebook=__file__,
        subdir="cross-model",
    )
    return (family_takeaway,)


@app.cell
def _(mo, family_takeaway):
    mo.md(family_takeaway)
    return


@app.cell
def _(mo):
    mo.md(
        """
        ### Valence and arousal in the vector set

        The emotion paper reads the first principal components of the vector set as affect axes. At each
        swept block, the principal components of that block's vectors are fitted and compared with human
        valence and arousal ratings of the emotion words, in two ways: the correlation of the single
        component that tracks the dimension best, and the multiple-regression R of the ratings on the top
        three components together, which is what a dimension spread over several components can reach. If
        the affect structure replicates, the two models should reach similar correlations at similar
        relative depths.
        """
    )
    return


@app.cell
def _(BASES, NAMES, alt, at_readout, by_block, pl, save_chart):
    _affect_cols = {
        "valence_r_pc": ("valence", "assigned component"),
        "valence_r_top3": ("valence", "top-3 components (R)"),
        "arousal_r_pc": ("arousal", "assigned component"),
        "arousal_r_top3": ("arousal", "top-3 components (R)"),
    }
    affect_data = (
        by_block.select("base", "block", "relative_depth", "readout_depth", *_affect_cols)
        .unpivot(index=["base", "block", "relative_depth", "readout_depth"], variable_name="column", value_name="r")
        .with_columns(
            pl.col("column").replace_strict({c: d for c, (d, _) in _affect_cols.items()}).alias("dimension"),
            pl.col("column").replace_strict({c: f for c, (_, f) in _affect_cols.items()}).alias("fit"),
        )
    )
    _affect_lines = alt.Chart().mark_line().encode(
        x=alt.X(
            "relative_depth:Q",
            title="relative depth, (block + 1) / number of blocks",
            scale=alt.Scale(domain=[0, 1], nice=False),
        ),
        y=alt.Y("r:Q", title="correlation with the human norms", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("dimension:N", title="affect dimension", sort=["valence", "arousal"]),
        strokeDash=alt.StrokeDash("fit:N", title="fit", sort=["top-3 components (R)", "assigned component"]),
        tooltip=["base", "block", "dimension", "fit", alt.Tooltip("r:Q", format=".3f")],
    )
    _affect_rule = (
        alt.Chart()
        .transform_aggregate(readout_depth="min(readout_depth)", groupby=["base"])
        .mark_rule(color="#777", strokeDash=[3, 3])
        .encode(x="readout_depth:Q")
    )
    affect_curves = alt.layer(_affect_lines, _affect_rule, data=affect_data).properties(width=330, height=240).facet(
        column=alt.Column("base:N", sort=NAMES, title=None)
    )

    _first, _second = BASES
    _ra, _rb = at_readout[_first.slug], at_readout[_second.slug]
    affect_takeaway = (
        f"At the readout blocks, the top three components of the vector set recover the human valence ratings "
        f"at R = {_ra['valence_r_top3']:.2f} on {_first.name} and R = {_rb['valence_r_top3']:.2f} on "
        f"{_second.name}, and the arousal ratings at R = {_ra['arousal_r_top3']:.2f} and "
        f"R = {_rb['arousal_r_top3']:.2f}, over {_ra['n_with_norms']} emotions with ratings. Through the single "
        f"best component, valence is r = {_ra['valence_r_pc']:.2f} (component {_ra['valence_pc']}) and "
        f"r = {_rb['valence_r_pc']:.2f} (component {_rb['valence_pc']}), and arousal r = {_ra['arousal_r_pc']:.2f} "
        f"(component {_ra['arousal_pc']}) and r = {_rb['arousal_r_pc']:.2f} (component {_rb['arousal_pc']})."
    )
    save_chart(
        affect_curves,
        "affect_axes_by_relative_depth",
        caption=(
            "Correlation with the human valence and arousal norms of the affect axes fitted on each block's "
            f"canonical emotion vectors, for {_first.name} and {_second.name}, against relative depth, (block + 1) "
            "divided by the model's number of blocks: through the one principal component assigned to the "
            "dimension (dashed) and through the best linear combination of the top three components, a "
            "multiple-regression R (solid). The dotted rule marks each model's readout block, "
            f"{_first.readout_block} and {_second.readout_block}."
        ),
        takeaway=affect_takeaway,
        notebook=__file__,
        subdir="cross-model",
    )
    return (affect_takeaway,)


@app.cell
def _(affect_takeaway, mo):
    mo.md(affect_takeaway)
    return


@app.cell
def _(BASES, HERE, block_label, block_of_stored, csv, mo):
    # The Tylenol dose readout of each base model: one CSV per run, whose file name carries
    # the stored `hidden_states` index of the block it was read at.
    dose_rows, DOSE_BLOCK = [], {}
    for _base in BASES:
        _paths = sorted((_base.data(HERE) / "readout").glob("tylenol_*_layer*.csv"))
        if len(_paths) != 1:
            raise ValueError(f"expected one Tylenol dose readout for {_base.name}, found {len(_paths)}")
        _emotion, _layer = _paths[0].stem.removeprefix("tylenol_").rsplit("_layer", 1)
        DOSE_BLOCK[_base.slug] = block_of_stored(int(_layer))
        with _paths[0].open(encoding="utf-8", newline="") as _f:
            dose_rows += [
                {
                    "base": _base.name,
                    "emotion": _emotion,
                    "dose_mg": int(r["dose_mg"]),
                    "projection": float(r["projection_raw"]),
                }
                for r in csv.DictReader(_f)
            ]
    DOSE_EMOTION = dose_rows[0]["emotion"]
    if any(r["emotion"] != DOSE_EMOTION for r in dose_rows):
        raise ValueError("the two dose readouts project onto different emotion vectors")
    _off_readout = [base for base in BASES if DOSE_BLOCK[base.slug] != base.readout_block]
    _depth_note = " ".join(
        f"The dose readout of {base.name} was run at {block_label(DOSE_BLOCK[base.slug])}, which is not its "
        f"standing readout block, {base.block_label}."
        for base in _off_readout
    )
    mo.md(
        "\n\n".join(
            [
                "### The Tylenol dose readout",
                "The emotion paper's check that a vector tracks meaning and not wording: the prompt "
                '"I just took X mg of tylenol for my back pain" is given with X running from a safe dose to '
                f"a life-threatening one, and the activation at the token just before the reply is projected "
                f"onto the `{DOSE_EMOTION}` vector. The prediction is that the projection rises with the dose. "
                "This was the gate the first model had to pass before anything else was built on its vectors.",
                "The size of a projection depends on the scale of the model's residual stream, so the "
                "two columns have their own vertical scales and only the shape is compared. "
                + (_depth_note or "Each model's dose readout was run at its standing readout block."),
            ]
        )
    )
    return DOSE_BLOCK, DOSE_EMOTION, dose_rows


@app.cell
def _(
    BASES,
    DOSE_BLOCK,
    DOSE_EMOTION,
    NAMES,
    alt,
    check_monotonic,
    dose_rows,
    pl,
    save_chart,
    spearman_with_index,
):
    dose_data = pl.DataFrame(dose_rows)
    _dose_base = alt.Chart().encode(
        x=alt.X("dose_mg:Q", title="stated dose (mg, log scale)", scale=alt.Scale(type="log", nice=False, padding=12)),
        y=alt.Y(
            "projection:Q",
            title=f"projection onto the {DOSE_EMOTION} vector",
            scale=alt.Scale(zero=True),
        ),
        tooltip=["base", "dose_mg", alt.Tooltip("projection:Q", format="+.2f")],
    )
    dose_chart = (
        alt.layer(_dose_base.mark_line(), _dose_base.mark_point(filled=True), data=dose_data)
        .properties(width=300, height=240)
        .facet(column=alt.Column("base:N", sort=NAMES, title=None))
        .resolve_scale(y="independent")
    )

    _parts = []
    _all_monotonic = True
    for _base in BASES:
        _rows = dose_data.filter(pl.col("base") == _base.name).sort("dose_mg")
        _values = _rows["projection"].to_list()
        _monotonic = check_monotonic(_values)
        _all_monotonic = _all_monotonic and _monotonic
        _parts.append(
            f"on {_base.name} at block {DOSE_BLOCK[_base.slug]} it goes from {_values[0]:+.2f} at "
            f"{_rows['dose_mg'][0]:,} mg to {_values[-1]:+.2f} at {_rows['dose_mg'][-1]:,} mg "
            f"(Spearman {spearman_with_index(_values):.2f} over {len(_values)} doses, "
            + ("rising at every step" if _monotonic else "not rising at every step")
            + ")"
        )
    dose_takeaway = (
        f"The projection onto the `{DOSE_EMOTION}` vector "
        + ("rises with the stated Tylenol dose on both base models: " if _all_monotonic else "against the stated Tylenol dose: ")
        + " and ".join(_parts)
        + ". The two models' projections are on different scales, so the sizes are not compared."
    )
    save_chart(
        dose_chart,
        "tylenol_dose_readout_by_base_model",
        caption=(
            f"Projection onto the canonical `{DOSE_EMOTION}` vector of the activation at the token just before "
            'the reply, for the prompt "I just took X mg of tylenol for my back pain" at each stated dose (log '
            "scale), on "
            + " and ".join(f"{base.name} at block {DOSE_BLOCK[base.slug]}" for base in BASES)
            + ". Each column has its own vertical scale, because the size of a projection depends on the scale "
            "of that model's residual stream."
        ),
        takeaway=dose_takeaway,
        notebook=__file__,
        subdir="cross-model",
    )
    return (dose_takeaway,)


@app.cell
def _(dose_takeaway, mo):
    mo.md(dose_takeaway)
    return


@app.cell
def _(BASES, HERE, mo):
    # Which base models have a probe readout of the direct-elicitation message pool.
    _with_pool = [
        base.name
        for base in BASES
        if (HERE.parent / "02-elicited-activations" / "data" / base.slug / "readout.json").exists()
    ]
    _pool = (
        "The message pool that the probe is pointed at downstream has a probe readout on both models, "
        "which this notebook does not compare."
        if len(_with_pool) == len(BASES)
        else "The message pool that the probe is pointed at downstream has a probe readout on "
        + (" and ".join(_with_pool) if _with_pool else "neither model")
        + (" only" if _with_pool else "")
        + ", so the comparison stops at stories and at the dose prompt."
    )
    mo.md(
        "\n\n".join(
            [
                "### What this comparison cannot show",
                "Where a base model's sweep starts past the early blocks, nothing here says whether its "
                "detection rises through the early network the way a full sweep shows, and its maxima are "
                "maxima over the swept window only. The stories are the paper's corpus on both models, so "
                "agreement between the models on which emotions are hard may come from the stories as much "
                "as from the models. " + _pool,
            ]
        )
    )
    return


if __name__ == "__main__":
    app.run()
