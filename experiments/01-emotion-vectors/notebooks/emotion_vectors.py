import marimo

__generated_with = "0.23.13"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    from pathlib import Path

    import altair as alt
    import marimo as mo
    import numpy as np
    import polars as pl

    from name_that_feeling.emotion_vectors.models import block_of_stored, hidden_state_index
    from name_that_feeling.reporting import notebook_base, save_chart

    alt.data_transformers.disable_max_rows()

    # The base model this notebook renders. Change the slug here, or pass `-- --base <slug>` when launching.
    BASE = notebook_base("qwen3.5-9b")


    def block_label(block):
        """A block as write-ups quote it: block 20 (`hidden_states[21]`)."""
        return f"block {block} (`hidden_states[{hidden_state_index(block)}]`)"

    return BASE, Path, alt, block_label, block_of_stored, json, mo, np, pl, save_chart


@app.cell
def _(BASE, Path, block_of_stored, json, mo):
    HERE = Path(__file__).parents[1]  # the experiment dir
    DATA = BASE.data(HERE)
    READOUT_DIR = DATA / "readouts"
    SWEEP_PATH = READOUT_DIR / "layer-sweep-on-hf.json"
    sweep = json.loads(SWEEP_PATH.read_text(encoding="utf-8")) if SWEEP_PATH.exists() else None

    # Readout names are "hf-<recentering>-on-hf": the paper-corpus vectors under one
    # recentering, scored on the held-out paper-corpus stories at one block.
    files = sorted(READOUT_DIR.glob("hf-*-on-hf.json"))
    mo.stop(
        not files and sweep is None,
        mo.md(
            f"""
            **No readouts yet for {BASE.name}.** Run the experiment, then pull the results down:

            ```
            uv run modal run experiments/01-emotion-vectors/run.py::fetch_results
            ```

            and run the printed `modal volume get` lines. Expected under `{READOUT_DIR}`.
            """
        ),
    )
    if files:
        readouts = {
            p.stem.split("-on-")[0].split("-", 1)[1]: json.loads(p.read_text(encoding="utf-8"))
            for p in files
        }
        _blocks = {block_of_stored(int(art["readout_layer"])) for art in readouts.values()}
        if len(_blocks) != 1:
            raise ValueError(f"the readout files under {READOUT_DIR} are at different blocks: {sorted(_blocks)}")
        STORY_BLOCK = _blocks.pop()
        STORY_SOURCE = "files"
    else:
        # A base model with no single-block readout files: the by-block sweep holds the same
        # scores for every block it covers, so its entry at the readout block is read instead.
        STORY_BLOCK = BASE.readout_block
        STORY_SOURCE = "sweep"
        _skip = {"variant", "block", "hidden_state_index"}
        readouts = {
            row["variant"]: {
                "summary": {k: v for k, v in row.items() if k not in _skip},
                "per_emotion": sweep["per_emotion"][row["variant"]][str(STORY_BLOCK)],
                "stories": [
                    {**story, "rank": rank}
                    for story, rank in zip(
                        sweep["stories"], sweep["story_ranks"][row["variant"]][str(STORY_BLOCK)], strict=True
                    )
                ],
            }
            for row in sweep["by_layer"]
            if row["block"] == STORY_BLOCK
        }
        if not readouts:
            raise ValueError(f"{SWEEP_PATH} has no entry at block {STORY_BLOCK}, the readout block of {BASE.name}")
    # The story corpus and its train/test split are one set shared by every base model.
    splits = json.loads((HERE / "data" / "splits.json").read_text(encoding="utf-8"))
    return HERE, SWEEP_PATH, STORY_BLOCK, STORY_SOURCE, readouts, splits, sweep


@app.cell
def _(pl, readouts):
    VARIANT_LABEL = {
        "dialogues": "neutral-transcript PCs projected out (canonical)",
        "plain": "no projection",
    }
    cells = pl.DataFrame(
        [
            {"variant": v, "variant_label": VARIANT_LABEL.get(v, v), **art["summary"]}
            for v, art in readouts.items()
        ]
    ).sort("variant")

    n_vectors = int(cells["n_vectors"][0])
    chance = float(cells["chance_top1"][0])
    PRIMARY = "dialogues" if "dialogues" in readouts else str(cells["variant"][0])
    return PRIMARY, VARIANT_LABEL, cells, chance, n_vectors


@app.cell
def _(
    BASE,
    PRIMARY,
    STORY_BLOCK,
    STORY_SOURCE,
    SWEEP_PATH,
    block_label,
    cells,
    chance,
    mo,
    n_vectors,
    pl,
    splits,
):
    _lines = "\n".join(
        f"- **{r['variant']}** ({r['variant_label']}): top-1 {r['top1']:.3f}, "
        f"top-5 {r['top5']:.3f}, family {r['cluster_top1']:.3f}, mean rank {r['mean_rank']:.1f}"
        for r in cells.sort(pl.col("variant") != PRIMARY).iter_rows(named=True)
    )
    _source = (
        f"The readouts in the sections below are at {block_label(STORY_BLOCK)}, read from the "
        "single-block readout files `readouts/hf-<recentering>-on-hf.json`."
        if STORY_SOURCE == "files"
        else f"The readouts in the sections below are at {block_label(STORY_BLOCK)}, taken from the by-block "
        f"sweep's entry at that block (`{SWEEP_PATH.name}`), because no single-block readout file was "
        "written for this base model; the sweep scores the same held-out stories with vectors built "
        "by the same recipe at that block."
    )
    if STORY_BLOCK != BASE.readout_block:
        _source += (
            f" This is not the standing readout block of {BASE.name}, which is {BASE.block_label}; the "
            "by-block section at the end holds the read at that depth."
        )
    mo.md(
        "\n\n".join(
            [
                "## Emotion vectors built the paper's way, on the paper's corpus",
                f"This notebook renders **{BASE.name}**. The base model is pinned in the first cell, and "
                "`-- --base <slug>` on the command line replaces it for one run.",
                f"{n_vectors} emotion vectors, built by the procedure of section 1.1 of Sofroniew et "
                "al. 2026 — pool residual activations from the 50th token of each story onward, "
                "average per emotion, subtract the mean across emotions, project out the top "
                "principal components of activations on neutral transcripts (as many as cover 50% "
                f"of the variance), normalize — from {splits['n_train']:,} stories per emotion of "
                f"`{splits['source']}`, and scored on {splits['n_test']} held-out stories per "
                f"emotion that the vectors never saw. Chance top-1 is {chance:.4f} (1 of "
                f"{n_vectors}). The `{PRIMARY}` recentering is the project's one vector set "
                "(`models.emotion_vectors_run`); `plain` is the same raws without the projection.",
                _source,
                _lines,
            ]
        )
    )
    return


@app.cell
def _(BASE, PRIMARY, STORY_BLOCK, alt, block_label, cells, chance, pl, save_chart, splits):
    _metrics = {"top1": "exact emotion", "top5": "in the top 5", "cluster_top1": "right family"}
    accuracy_data = (
        cells.select("variant", "variant_label", *_metrics)
        .unpivot(index=["variant", "variant_label"], variable_name="metric", value_name="accuracy")
        .with_columns(pl.col("metric").replace_strict(_metrics).alias("metric_label"))
    )
    _p = cells.filter(pl.col("variant") == PRIMARY).row(0, named=True)
    _others = cells.filter(pl.col("variant") != PRIMARY)
    _gain = ""
    if _others.height:
        _d_exact = _p["top1"] - float(_others["top1"][0])
        _d_family = _p["cluster_top1"] - float(_others["cluster_top1"][0])
        _size = "small, " if max(abs(_d_exact), abs(_d_family)) < 0.05 else ""
        if _d_exact > 0 and _d_family > 0:
            _verdict = f"a {_size}consistent gain"
        elif _d_exact < 0 and _d_family < 0:
            _verdict = f"a {_size}consistent loss"
        else:
            _verdict = "no consistent gain"
        _gain = (
            " Without the projection (`plain`) the same raws give "
            + ", ".join(
                f"{r['top1']:.3f} exact and {r['cluster_top1']:.3f} family"
                for r in _others.iter_rows(named=True)
            )
            + f", so the projection contributes {_d_exact:+.3f} exact and "
            f"{_d_family:+.3f} family: {_verdict}."
        )

    accuracy = (
        alt.Chart(accuracy_data)
        .mark_bar()
        .encode(
            x=alt.X("metric_label:N", title=None, sort=list(_metrics.values()), axis=alt.Axis(labelAngle=0)),
            y=alt.Y("accuracy:Q", title="accuracy on held-out stories", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("variant_label:N", title="recentering"),
            xOffset=alt.XOffset("variant_label:N"),
            tooltip=["variant_label", "metric_label", alt.Tooltip("accuracy:Q", format=".3f")],
        )
        .properties(width=360, height=240)
    )
    save_chart(
        accuracy,
        "readout_accuracy",
        caption=(
            f"Readout accuracy of the paper-corpus emotion vectors of {BASE.name} at {block_label(STORY_BLOCK)} "
            f"on held-out paper-corpus stories ({splits['n_test']} per emotion, never pooled into a vector), "
            "under the paper's "
            "recentering (neutral-transcript principal components projected out) and "
            "without the projection. Each emotion's projection is standardized across the "
            f"test set before ranking, as the tag pipeline does. Chance top-1 is {chance:.4f}."
        ),
        takeaway=(
            f"The canonical vectors find the exact emotion for {_p['top1']:.3f} of held-out "
            f"stories ({_p['top1'] / chance:.0f}x chance), place it in the top 5 of "
            f"{int(_p['n_vectors'])} for {_p['top5']:.3f}, and land in the right family for "
            f"{_p['cluster_top1']:.3f}; the median rank of the true emotion is "
            f"{int(_p['median_rank'])}." + _gain
        ),
        notebook=__file__,
        base=BASE,
    )
    return (accuracy_data,)


@app.cell
def _(mo):
    mo.md(
        """
        ### Where in the ranking the true emotion lands

        Top-1 accuracy is a hard threshold and hides the shape of the failure. This is the
        share of held-out stories whose true emotion falls within the top *k* projections,
        as *k* runs over the taxonomy: a curve that rises steeply means the vector is nearly
        right even when it is not exactly right.
        """
    )
    return


@app.cell
def _(
    BASE,
    PRIMARY,
    STORY_BLOCK,
    VARIANT_LABEL,
    alt,
    block_label,
    n_vectors,
    pl,
    readouts,
    save_chart,
):
    story_rows = pl.DataFrame(
        [
            {
                "variant": variant,
                "variant_label": VARIANT_LABEL.get(variant, variant),
                "emotion": s["emotion"],
                "topic": s.get("topic"),
                "rank": s["rank"],
            }
            for variant, art in readouts.items()
            for s in art["stories"]
            if "rank" in s
        ]
    )
    _ks = sorted({1, 2, 3, 5, 8, 12, 20, 30, 50, 80, 120, n_vectors})
    curve_data = pl.DataFrame(
        [
            {
                "variant": grp["variant"][0],
                "variant_label": grp["variant_label"][0],
                "k": k,
                "within_k": float((grp["rank"] <= k).mean()),
            }
            for _, grp in story_rows.group_by("variant")
            for k in _ks
        ]
    )
    _primary = story_rows.filter(pl.col("variant") == PRIMARY)
    _within = {k: float((_primary["rank"] <= k).mean()) for k in (1, 5, 10, 20)}

    # How far apart the recenterings' curves are, at the k where they differ most.
    _same_curve = ""
    if curve_data["variant"].n_unique() == 2:
        _gaps = (
            curve_data.pivot(on="variant", index="k", values="within_k")
            .with_columns(
                (pl.col(PRIMARY) - pl.col(next(v for v in readouts if v != PRIMARY))).alias("gap")
            )
            .sort(pl.col("gap").abs(), descending=True)
        )
        _widest = _gaps.row(0, named=True)
        _same_curve = (
            " The two recenterings trace nearly the same curve, so the projection changes little "
            "about where a miss lands."
            if abs(_widest["gap"]) < 0.03
            else f" The two recenterings differ most at k = {_widest['k']}, where the canonical one is "
            f"{_widest['gap']:+.3f} from the no-projection diagnostic, and by k = {_ks[-4]} the gap is "
            f"{_gaps.filter(pl.col('k') == _ks[-4])['gap'][0]:+.3f}, so the projection moves the top of the "
            "ranking more than it changes where a miss lands."
        )

    curves = (
        alt.Chart(curve_data)
        .mark_line(point=True)
        .encode(
            x=alt.X(
                "k:Q",
                title=f"k (rank of the true emotion, out of {n_vectors})",
                scale=alt.Scale(type="log"),
            ),
            y=alt.Y(
                "within_k:Q",
                title="share of stories with the true emotion in the top k",
                scale=alt.Scale(domain=[0, 1]),
            ),
            color=alt.Color("variant_label:N", title="recentering"),
            tooltip=["variant_label", "k", alt.Tooltip("within_k:Q", format=".3f")],
        )
        .properties(width=440, height=280)
    )
    save_chart(
        curves,
        "rank_curves",
        caption=(
            "Share of held-out stories whose true emotion falls within the top k emotion "
            f"vectors of {BASE.name} at {block_label(STORY_BLOCK)} by standardized projection, as k runs over "
            "the taxonomy (log scale), "
            "for the canonical recentering and the no-projection diagnostic."
        ),
        takeaway=(
            f"For the canonical vectors the true emotion is first for {_within[1]:.0%} of "
            f"held-out stories, in the top 5 of {n_vectors} for {_within[5]:.0%}, in the top "
            f"10 for {_within[10]:.0%} and in the top 20 for {_within[20]:.0%}; the median "
            f"rank is {int(_primary['rank'].median())}." + _same_curve
        ),
        notebook=__file__,
        base=BASE,
    )
    return curve_data, story_rows


@app.cell
def _(PRIMARY, mo, n_vectors, readouts):
    _n_families = len({r["cluster"] for r in readouts[PRIMARY]["per_emotion"]})
    mo.md(
        f"""
        ### Which families the vectors can find at all

        Accuracy averaged over the whole taxonomy hides that the {n_vectors} emotions are not
        equally legible. This is family-level accuracy per family — did the top-scoring
        vector land in the right one of the {_n_families} — for the canonical vectors on the held-out
        stories.
        """
    )
    return


@app.cell
def _(BASE, PRIMARY, STORY_BLOCK, alt, block_label, cells, pl, readouts, save_chart):
    _by_family = {}
    for _r in readouts[PRIMARY]["per_emotion"]:
        _by_family.setdefault(_r["cluster"], []).append(_r)
    family_data = pl.DataFrame(
        [
            {
                "family": family.replace("_", " "),
                "n_emotions": len(rs),
                "family_accuracy": sum(r["cluster_top1"] for r in rs) / len(rs),
                "exact": sum(r["top1"] for r in rs) / len(rs),
            }
            for family, rs in _by_family.items()
        ]
    ).sort("family_accuracy", descending=True)
    _n_total = int(family_data["n_emotions"].sum())
    _chance_family = float(
        (family_data["n_emotions"] * family_data["n_emotions"] / _n_total).sum() / _n_total
    )
    _top = family_data.row(0, named=True)
    _bottom = family_data.row(-1, named=True)
    _anger = family_data.filter(pl.col("family") == "hostile anger")
    _n_well_above = int((family_data["family_accuracy"] > 2 * _chance_family).sum())
    _found = (
        "Every family is found"
        if _n_well_above == family_data.height
        else f"{_n_well_above} of the {family_data.height} families are found"
    )
    # Why the ranking is standardized, in the terms each base model's own data supports.
    _raw_argmax = float(cells.filter(pl.col("variant") == PRIMARY)["top1_raw_argmax"][0])
    _standardization = {
        "qwen3.5-9b": (
            "Rankings are standardized per emotion; an unstandardized argmax made anger "
            "look unfindable, an artifact of per-emotion projection offsets."
        ),
        "qwen3.8-27b": (
            "Rankings are standardized per emotion; an unstandardized argmax finds the exact emotion "
            f"for only {_raw_argmax:.3f} of the stories, an artifact of per-emotion projection offsets."
        ),
    }[BASE.slug]

    families = (
        alt.Chart(family_data)
        .mark_bar()
        .encode(
            y=alt.Y("family:N", title=None, sort=family_data["family"].to_list()),
            x=alt.X("family_accuracy:Q", title="family-level accuracy", scale=alt.Scale(domain=[0, 1])),
            tooltip=[
                "family", "n_emotions",
                alt.Tooltip("family_accuracy:Q", format=".3f"),
                alt.Tooltip("exact:Q", format=".3f"),
            ],
        )
        .properties(width=340, height=280)
    )
    save_chart(
        families,
        "family_legibility",
        caption=(
            f"Family-level accuracy per emotion family for the canonical vectors of {BASE.name} at "
            f"{block_label(STORY_BLOCK)} reading "
            "held-out stories: the share of that family's stories whose top-scoring vector "
            f"falls in the correct family. Chance is {_chance_family:.3f}."
        ),
        takeaway=(
            f"{_found} well above the {_chance_family:.3f} chance rate: family "
            f"accuracy runs from {_bottom['family_accuracy']:.2f} ({_bottom['family']}) to "
            f"{_top['family_accuracy']:.2f} ({_top['family']})"
            + (
                f", with hostile anger at {float(_anger['family_accuracy'][0]):.2f}"
                if _anger.height
                else ""
            )
            + ". "
            + _standardization
        ),
        notebook=__file__,
        base=BASE,
    )
    return (family_data,)


@app.cell
def _(BASE, HERE, block_of_stored, json):
    # The probe readout of `02-elicited-activations` keeps one folder per base model, named by slug.
    POOL_PATH = HERE.parent / "02-elicited-activations" / "data" / BASE.slug / "readout.json"
    pool_readout = json.loads(POOL_PATH.read_text(encoding="utf-8")) if POOL_PATH.exists() else None
    POOL_BLOCK = block_of_stored(int(pool_readout["readout_layer"])) if pool_readout else None
    return POOL_BLOCK, POOL_PATH, pool_readout


@app.cell
def _(BASE, POOL_BLOCK, POOL_PATH, block_label, mo, pool_readout):
    _heading = "### The pool the probe is actually pointed at"
    mo.md(
        "\n\n".join(
            [
                _heading,
                "Everything above scores the vectors on *stories*, which is not what any downstream "
                f"experiment reads. This is the {len(pool_readout['messages']):,} direct-elicitation messages of "
                f"`02-elicited-activations`, read at the pre-response token at {block_label(POOL_BLOCK)} and "
                "projected onto the "
                f"canonical vectors (that experiment's `data/{BASE.slug}/readout.json`), scored "
                "against the emotion each message was elicited for — a weak target, since a message "
                "need not evoke the emotion it was written to evoke, but the one that exists.",
            ]
        )
        if pool_readout
        else "\n\n".join(
            [
                _heading,
                f"Not available for {BASE.name}: the direct-elicitation messages of `02-elicited-activations` "
                f"have no probe readout for this base model (`{POOL_PATH.parent.name}/{POOL_PATH.name}` is "
                "missing under that experiment's `data/`), so this section shows and saves nothing.",
            ]
        )
    )
    return


@app.cell
def _(BASE, POOL_BLOCK, alt, block_label, mo, np, pl, pool_readout, save_chart):
    from name_that_feeling.emotion_vectors.taxonomy import (
        emotion_to_cluster as _emotion_to_cluster,
        load_clusters as _load_clusters,
        slugify as _slugify,
    )

    mo.stop(pool_readout is None)
    _msgs = pool_readout["messages"]
    _e2c = {_slugify(k): v for k, v in _emotion_to_cluster(_load_clusters()).items()}
    _names = list(_msgs[0]["projections"])
    _P = np.array([[m["projections"][n] for n in _names] for m in _msgs])
    # Standardize each emotion across the pool before ranking, exactly as the tag
    # pipeline does (generation.sft.per_emotion_stats): the raw projection carries a
    # per-emotion offset larger than the signal, and a raw argmax ranks offsets.
    _Z = (_P - _P.mean(0)) / (_P.std(0) + 1e-12)
    _order_desc = np.argsort(-_Z, axis=1)
    _name_idx = {n: i for i, n in enumerate(_names)}
    msg_rows = []
    for _m, _row in zip(_msgs, _order_desc):
        _true = _slugify(_m["emotion"])
        _true_fam = _e2c[_true]
        _rank = int(np.where(_row == _name_idx[_true])[0][0]) + 1 if _true in _name_idx else None
        msg_rows.append(
            {
                "family": _true_fam.replace("_", " "),
                "family_correct": _e2c[_names[_row[0]]] == _true_fam,
                "exact": _rank == 1,
                "top5": _rank is not None and _rank <= 5,
                "rank": _rank,
            }
        )
    _all = pl.DataFrame(msg_rows)
    message_pool = (
        _all.group_by("family")
        .agg(pl.col("family_correct").mean().alias("family_accuracy"), pl.len().alias("n_messages"))
        .sort("n_messages", descending=True)
    )
    _fam_size = {}
    for _c in _e2c.values():
        _fam_size[_c] = _fam_size.get(_c, 0) + 1
    _chance_family = float(np.mean([_fam_size[_e2c[_slugify(m["emotion"])]] / len(_names) for m in _msgs]))
    _summary = {
        "family": float(_all["family_correct"].mean()),
        "exact": float(_all["exact"].mean()),
        "top5": float(_all["top5"].mean()),
        "median_rank": float(_all["rank"].median()),
        "mean_rank": float(_all["rank"].mean()),
    }

    message_chart = (
        alt.Chart(message_pool)
        .mark_bar()
        .encode(
            y=alt.Y("family:N", title=None, sort=message_pool["family"].to_list()),
            x=alt.X("family_accuracy:Q", title="family-level accuracy", scale=alt.Scale(domain=[0, 1])),
            tooltip=["family", "n_messages", alt.Tooltip("family_accuracy:Q", format=".3f")],
        )
        .properties(width=340, height=320)
    )
    save_chart(
        message_chart,
        "message_pool_families",
        caption=(
            f"Family-level accuracy on the {len(_msgs):,} direct-elicitation messages, read "
            f"at the pre-response token of {BASE.name} at {block_label(POOL_BLOCK)} and projected onto the "
            "canonical vectors, each "
            "emotion standardized across the pool before ranking. Families are ordered by "
            f"how many messages they hold; chance is {_chance_family:.3f}."
        ),
        takeaway=(
            f"On the pool the probe is pointed at, the vectors put the elicited emotion's "
            f"family first for {_summary['family']:.3f} of messages ({_chance_family:.3f} "
            f"chance), the exact emotion first for {_summary['exact']:.3f} "
            f"({1 / len(_names):.3f} chance) and in the top 5 for {_summary['top5']:.3f}; "
            f"the median rank of the elicited emotion is {int(_summary['median_rank'])} of "
            f"{len(_names)}. Far below the story readout, as expected of a target the "
            "message may not actually evoke; the family read is the usable one."
        ),
        notebook=__file__,
        base=BASE,
    )
    return message_pool, msg_rows


@app.cell
def _(BASE, STORY_BLOCK, block_label, mo, sweep):
    # What is specific to one base model about the depths this section compares: why the
    # sweep was run, and which other depth the project reads this model at.
    _opening = {
        "qwen3.5-9b": (
            f"The vectors above are read at {block_label(STORY_BLOCK)}, the emotion paper's "
            f"~2/3-depth rule for a {BASE.n_blocks}-block model, and nothing in the project has measured whether "
            "that is where the emotions are most legible."
        ),
        "qwen3.8-27b": (
            f"The vectors above are read at {block_label(STORY_BLOCK)}, and this section is the measurement "
            f"that chose that depth for {BASE.name}, a {BASE.n_blocks}-block model."
        ),
    }[BASE.slug]
    _closing = {
        "qwen3.5-9b": (
            "One other depth matters to the affect-geometry "
            "program: the Assistant axis of `07-persona-assistant-axis` was built at its paper's "
            "layer 16, block 16 here; a replication of these vectors on the same model reported "
            '"layer 17" as its best for held-out detection, under an indexing convention that is '
            "not confirmed, so block 16 or 17."
        ),
        "qwen3.8-27b": (
            "Two depth rules from the literature fall inside the swept window: the middle block, 32, "
            "which is where the Assistant axis paper reads a model and where the maximum sat on "
            "Qwen3.5-9B, and the emotion paper's ~2/3 depth, block 42. The Assistant axis of "
            "`07-persona-assistant-axis` is read at the registry's readout block for this model, so "
            "the two instruments share one depth."
        ),
    }[BASE.slug]
    if sweep is None:
        _coverage = "at every block it covers"
        _last = ""
    else:
        _swept = sorted(sweep["blocks"])
        _coverage = (
            "at every block"
            if len(_swept) == BASE.n_blocks
            else f"at blocks {_swept[0]} to {_swept[-1]} of the {BASE.n_blocks}"
        )
        _last = (
            f"; block {_swept[-1]} is the output of the last decoder block after the final norm"
            if _swept[-1] == BASE.n_blocks - 1
            else ""
        )
    mo.md(
        "\n\n".join(
            [
                "### Held-out detection by block",
                f"{_opening} Blocks are numbered the mech-interp way: "
                "block b is the residual stream after decoder block b, 0-indexed, which Hugging Face "
                "stores as `hidden_states[b + 1]` (index 0 being the embeddings; the files on the "
                "Volume keep that index in their `layer_<i>` names). The layer sweep rebuilds the same "
                f"vectors, by the same recipe, {_coverage} (`run.py::sweep_build`, under the "
                "`layer-sweep` namespace on the Volume, so the standing set is untouched) and scores "
                f"each block on the same held-out stories{_last}. Beside detection, the affect axes are refitted "
                "on each "
                "block's vectors (the PCA over the vector set, top three components) and read against "
                "the human valence and arousal norms twice: through the one component assigned to the "
                "dimension, as the paper reads it, and through the best linear combination of the top "
                "three components (a multiple-regression R), which is what a dimension spread over "
                f"several components can reach. {_closing}",
                f"The registry's readout block for {BASE.name}, chosen from this sweep, is {BASE.block_label}.",
            ]
        )
    )
    return


@app.cell
def _(BASE, SWEEP_PATH, VARIANT_LABEL, mo, pl, sweep):
    mo.stop(
        sweep is None,
        mo.md(
            f"""
            **No layer sweep yet for {BASE.name}.** `sweep_build`, `sweep_pool`, `sweep_score`, then run the
            line `sweep_fetch_results` prints; expected at `{SWEEP_PATH}`.
            """
        ),
    )
    by_layer = pl.DataFrame(sweep["by_layer"]).with_columns(
        pl.col("variant").replace_strict(VARIANT_LABEL, default=pl.col("variant")).alias("variant_label")
    )
    return (by_layer,)


@app.cell
def _(BASE, PRIMARY, alt, by_layer, pl, save_chart, sweep):
    # Depths pinned as block numbers (see the note above) and the caption's sentence about
    # them, per base model: the depths the project and the two papers' rules name for it.
    LANDMARKS, _landmark_caption = {
        "qwen3.5-9b": (
            {
                16: "16: Assistant axis (its paper's layer 16)",
                20: "20: emotion paper's 2/3 depth (standing set)",
            },
            "Dotted rules mark the depths "
            "already in use: block 16 (the Assistant axis's paper layer) and block 20 (the emotion paper's "
            "2/3-depth rule, the standing vector set).",
        ),
        "qwen3.8-27b": (
            {
                32: "32: middle block (Assistant axis paper's depth)",
                34: "34: readout block (standing set)",
                42: "42: emotion paper's 2/3 depth",
            },
            "Dotted rules mark three depths: block 32 (the middle block, where the Assistant axis paper "
            "reads a model), block 34 (the readout block, where the standing vector set and the Assistant "
            "axis are read) and block 42 (the emotion paper's 2/3-depth rule).",
        ),
    }[BASE.slug]
    _metrics = {"top1": "exact emotion", "top5": "in the top 5", "cluster_top1": "right family"}
    layer_curve_data = (
        by_layer.select("block", "variant", "variant_label", *_metrics)
        .unpivot(index=["block", "variant", "variant_label"], variable_name="metric", value_name="accuracy")
        .with_columns(pl.col("metric").replace_strict(_metrics).alias("metric_label"))
    )
    _primary = by_layer.filter(pl.col("variant") == PRIMARY).sort("block")
    _best = _primary.sort("top1", descending=True).row(0, named=True)
    _at = {b: _primary.filter(pl.col("block") == b).row(0, named=True) for b in LANDMARKS if b in _primary["block"]}
    _min_block = int(by_layer["block"].min())
    _max_block = int(by_layer["block"].max())
    _whole_depth = by_layer["block"].n_unique() == BASE.n_blocks
    _x = alt.X(
        "block:Q",
        title="block (residual stream after decoder block b, 0-indexed; hidden_states[b + 1])",
        scale=alt.Scale(domain=[_min_block, _max_block], nice=False),
        axis=alt.Axis(tickMinStep=1),
    )

    _lines = (
        alt.Chart(layer_curve_data)
        .mark_line()
        .encode(
            x=_x,
            y=alt.Y("accuracy:Q", title="accuracy on held-out stories", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("metric_label:N", title="metric", sort=list(_metrics.values())),
            strokeDash=alt.StrokeDash("variant_label:N", title="recentering", legend=alt.Legend(labelLimit=320)),
            tooltip=[
                "block",
                "variant_label",
                "metric_label",
                alt.Tooltip("accuracy:Q", format=".3f"),
            ],
        )
    )
    _landmark_data = pl.DataFrame({"block": list(LANDMARKS), "label": list(LANDMARKS.values())})
    _rules = (
        alt.Chart(_landmark_data)
        .mark_rule(color="#777", strokeDash=[3, 3])
        .encode(x="block:Q")
    )
    _labels = (
        alt.Chart(_landmark_data)
        .mark_text(angle=270, align="right", baseline="bottom", dx=-4, dy=-4, color="#555", fontSize=10)
        .encode(x="block:Q", y=alt.value(0), text="label:N")
    )
    _detection_panel = (_lines + _rules + _labels).properties(width=520, height=300)

    # The second panel: how well the affect axes refitted on each block's vectors recover
    # the human norms, through the paper's single assigned component and through the best
    # linear combination of the top three components.
    _affect_cols = {
        "valence_r_pc": ("valence", "assigned component"),
        "valence_r_top3": ("valence", "top-3 components (R)"),
        "arousal_r_pc": ("arousal", "assigned component"),
        "arousal_r_top3": ("arousal", "top-3 components (R)"),
    }
    _has_affect = all(c in by_layer.columns for c in _affect_cols)
    if _has_affect:
        affect_curve_data = (
            by_layer.select("block", "variant", "variant_label", *_affect_cols)
            .unpivot(index=["block", "variant", "variant_label"], variable_name="column", value_name="r")
            .with_columns(
                pl.col("column").replace_strict({c: d for c, (d, _) in _affect_cols.items()}).alias("dimension"),
                pl.col("column").replace_strict({c: f for c, (_, f) in _affect_cols.items()}).alias("fit"),
            )
        )
        _affect_lines = (
            alt.Chart(affect_curve_data)
            .mark_line()
            .encode(
                x=_x,
                y=alt.Y("r:Q", title="correlation with the human norms", scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("dimension:N", title="affect dimension", sort=["valence", "arousal"]),
                strokeDash=alt.StrokeDash("fit:N", title="fit"),
                detail="variant_label:N",
                opacity=alt.condition(alt.datum.variant == PRIMARY, alt.value(1.0), alt.value(0.35)),
                tooltip=["block", "variant_label", "dimension", "fit", alt.Tooltip("r:Q", format=".3f")],
            )
        )
        _affect_panel = (_affect_lines + _rules).properties(width=520, height=220)
        detection_by_layer = alt.vconcat(_detection_panel, _affect_panel).resolve_scale(color="independent", strokeDash="independent")
    else:
        affect_curve_data = None
        detection_by_layer = _detection_panel

    _deltas = "; ".join(
        f"at block {b} it is {r['top1']:.3f} exact, {r['top5']:.3f} top-5 and {r['cluster_top1']:.3f} family"
        for b, r in _at.items()
        if b != int(_best["block"])
    )
    _best_top5 = _primary.sort("top5", descending=True).row(0, named=True)
    _best_rank = _primary.sort("mean_rank").row(0, named=True)
    if len({int(_best["block"]), int(_best_top5["block"]), int(_best_rank["block"])}) > 1:
        _shape = (
            f"Top-5 accuracy peaks at block "
            f"{int(_best_top5['block'])} ({_best_top5['top5']:.3f}) and the mean rank of the true emotion is "
            f"lowest at block {int(_best_rank['block'])} ({_best_rank['mean_rank']:.2f}), so the curve is a "
            f"plateau over the middle of the network rather than a peak."
        )
    else:
        # The three measures agree on one block: describe the run of blocks around it whose exact
        # accuracy is within two binomial standard errors of the maximum.
        _n = int(_best["n_scored"])
        _floor = _best["top1"] - 2 * (_best["top1"] * (1 - _best["top1"]) / _n) ** 0.5
        _near = dict(zip(_primary["block"].to_list(), (_primary["top1"] >= _floor).to_list()))
        _lo = _hi = int(_best["block"])
        while _near.get(_lo - 1):
            _lo -= 1
        while _near.get(_hi + 1):
            _hi += 1
        _shape = (
            f"Top-5 accuracy ({_best_top5['top5']:.3f}) and the mean rank of the true emotion "
            f"({_best_rank['mean_rank']:.2f}) are best at the same block, and exact accuracy stays within two "
            f"standard errors of its maximum from block {_lo} to block {_hi}, so the curve is a plateau "
            "around that block rather than a sharp peak."
        )
    _affect_take = ""
    if _has_affect:
        _best_val = _primary.sort("valence_r_top3", descending=True).row(0, named=True)
        _best_aro = _primary.sort("arousal_r_top3", descending=True).row(0, named=True)
        _affect_take = (
            f" The top-3 regression R for valence peaks at block {int(_best_val['block'])} "
            f"({_best_val['valence_r_top3']:.2f}; assigned component {_best_val['valence_r_pc']:.2f}) and for "
            f"arousal at block {int(_best_aro['block'])} ({_best_aro['arousal_r_top3']:.2f}; assigned component "
            f"{_best_aro['arousal_r_pc']:.2f})."
        )
    _window_take = (
        ""
        if _whole_depth
        else f" The sweep covers blocks {_min_block} to {_max_block} of {BASE.n_blocks}, so each maximum is "
        "a maximum over that window."
    )
    save_chart(
        detection_by_layer,
        "held_out_detection_by_layer",
        caption=(
            "Upper panel: held-out detection accuracy of emotion vectors rebuilt by the same recipe at "
            + ("every block" if _whole_depth else f"blocks {_min_block} to {_max_block}")
            + f" of {BASE.name} (block b is the residual stream after decoder block b, 0-indexed, "
            "hidden_states[b + 1]), exact emotion, top 5 and right family, for the canonical "
            "recentering (solid) and the no-projection diagnostic (dashed), scored on the same "
            f"{sweep['n_stories']:,} held-out stories at each block. Lower panel: the correlation with the "
            "human valence and arousal norms of the affect axes refitted on each block's vectors, through the "
            "one component assigned to the dimension (the paper's reading) and through the best linear "
            "combination of the top three components (a multiple-regression R); the canonical recentering "
            "is drawn opaque, the diagnostic faint. " + _landmark_caption
        ),
        takeaway=(
            f"Exact-emotion accuracy of the canonical recentering peaks at block "
            f"{int(_best['block'])} with {_best['top1']:.3f} exact, {_best['top5']:.3f} top-5 and "
            f"{_best['cluster_top1']:.3f} family; {_deltas}. {_shape}{_affect_take}{_window_take}"
        ),
        notebook=__file__,
        base=BASE,
    )
    return affect_curve_data, layer_curve_data


@app.cell
def _(by_layer, pl):
    _affect = [c for c in ("valence_r_pc", "valence_r_top3", "arousal_r_pc", "arousal_r_top3") if c in by_layer.columns]
    by_layer.filter(pl.col("variant") == "dialogues").select(
        "block", "top1", "top5", "cluster_top1", "mean_rank", "median_rank", "mean_z_margin", *_affect
    ).sort("block")
    return


@app.cell
def _(mo):
    mo.md("### The numbers")
    return


@app.cell
def _(cells):
    cells.select(
        "variant", "top1", "top5", "cluster_top1", "mean_rank", "median_rank",
        "mean_z_margin", "chance_top1", "n_scored",
    )
    return


if __name__ == "__main__":
    app.run()
