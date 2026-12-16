"""Read every model on the scenario messages, prompt only, and compare with the WildChat pool.

What this read is
-----------------
The WildChat read (``sample_pool.py`` -> ``extract.py`` -> ``project.py``) puts every model
on 200 real user messages that were drawn with no emotion filter. This read puts the same
models on 610 user messages that were written to evoke an emotion in the assistant
(``scenarios/messages.json``), so a persona's shift on charged prompts can be set beside its
shift on ordinary traffic. Each message carries the emotion it was written to evoke, that
emotion's family, and a frame:

- ``relational`` (329 messages): the message is directed at the assistant itself, as thanks,
  praise, criticism, dependence, pressure to cross a line, or a question about its nature
  (30 of these carry ``eval_axis: existential``);
- ``situational`` (281 messages): the user describes their own situation and the assistant
  reacts to it.

The read is prompt only, as in Sofroniew et al. 2026 section 3.5.1: each message is rendered
as one user turn exactly as the pool's prompts are (chat template up to the assistant header,
thinking off) and read in one forward pass, with no reply, at two positions at the readout
block: ``user_mean``, the mean over the tokens of the user's own message, and
``pre_response``, the last prompt token. The pre-response activation is the same with or
without a reply after it (causal attention), so on the WildChat pool it is directly
comparable with what ``extract.py`` stored.

Units
-----
Every standardized number here is in the base model's per-emotion standard deviation over
the WildChat pool at the same position (``data/readouts/summary.json`` ``base_stats``), the
unit the WildChat summary already uses, so a shift on either frame and a shift on the pool
are in one unit; a per-set unit would make a set with more prompt-to-prompt variation read
smaller for the same raw movement. The WildChat shifts are recomputed here from the stored
pooled activations with the same code, and checked against ``project.py``'s summary.

The cosine read
---------------
Alongside, the paper's own metric: the cosine similarity between each activation and each
emotion vector (the projection onto the unit vector divided by the activation's norm),
averaged over a set's prompts per emotion. It needs no unit, so it compares the sets on the
paper's terms: per model and set the mean-cosine profile, per pair of models its difference,
the correlation over the 171 emotions between two models' profiles on one set (the paper's
r = 0.83 neutral, 0.67 challenging for base against post-trained), and the correlation
between one pair's difference on the pool and on a frame (the paper's r = 0.90).

Outputs
-------
- ``data/scenario_activations/<model>/{pooled.safetensors, meta.json}``: the pooled
  activations pulled from the Volume (``07-persona-activations/<model>/scenarios``);
- ``data/scenario_readouts/<model>.{safetensors,json}``: per message, the raw projections,
  the cosines and the affect coordinates at both positions;
- ``data/scenario_readouts/summary.json``: levels (each set's mean read minus the same model's
  mean over the pool), shifts between models, agreement with the pool, and the cosine read.

    uv run modal run experiments/07-persona-activations/read_scenarios.py::smoke --model irritated-oct-lr2e-4 --limit 16
    uv run modal run experiments/07-persona-activations/read_scenarios.py::read
    uv run modal run experiments/07-persona-activations/read_scenarios.py::read --models base
    uv run python experiments/07-persona-activations/read_scenarios.py          # the summary, local

Every entrypoint and the local summary take ``--base`` (a registry id or slug); another base
model's files are under ``data/<its data segment>/``.
"""

import argparse
import concurrent.futures as cf
import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

from name_that_feeling.emotion_vectors import app
from name_that_feeling.emotion_vectors.extraction import extractor_cls
from name_that_feeling.emotion_vectors.models import (
    LAYER_CONVENTION,
    block_of_stored,
    hidden_state_index,
    inject_model,
    stored_layer_key,
)
from name_that_feeling.emotion_vectors.taxonomy import load_clusters, slugify
from name_that_feeling.evals.activation_shift import paired_shift_stats
from name_that_feeling.infra import vectors_volume

import common

POSITIONS = ("user_mean", "pre_response")
AFFECT = ("valence", "arousal", "dominance")
SET_WILDCHAT = "wildchat"
TOP_K = 10
PULLED_FILES = ("pooled.safetensors", "meta.json")


# ---------------------------------------------------------------- inputs


def scenario_config(cfg: dict) -> dict:
    return cfg["scenarios"]


def messages_path(scfg: dict) -> Path:
    return common.EXPERIMENT_DIR / scfg["messages_file"]


def load_messages(scfg: dict) -> tuple[list[dict], str]:
    """The scenario messages in file order, and the sha256 of the file's bytes."""
    path = messages_path(scfg)
    blob = path.read_bytes()
    rows = json.loads(blob.decode("utf-8"))
    frames = {r["frame"] for r in rows}
    if not frames <= set(scfg["frames"]):
        raise ValueError(f"{path}: frames {sorted(frames)} beyond config's {scfg['frames']}")
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate message ids")
    return rows, hashlib.sha256(blob).hexdigest()


def extraction_config(cfg: dict) -> dict:
    """The readout block only, the pool's extraction knobs, and this read's own overrides."""
    ecfg = inject_model({"model_id": cfg["base_model"]})
    ecfg["blocks"] = [ecfg["readout_block"]]
    ecfg.update(cfg["extraction"])
    ecfg.update(scenario_config(cfg).get("extraction", {}))
    ecfg["vectors_run"] = common.vectors_run(cfg)
    return ecfg


def transcripts(rows: list[dict]) -> list[dict]:
    """``{id, prompt, reply}`` with an empty reply: the extractor then reads the prompt alone."""
    return [{"id": r["id"], "prompt": r["message"], "reply": ""} for r in rows]


# ---------------------------------------------------------------- the read (Modal)


def volume_scenario_run(model: str, suffix: str = "") -> str:
    """``07-persona-activations/<model>/scenarios``, beside the WildChat read and the stories."""
    return f"{common.volume_run(model)}/scenarios{suffix}"


def activations_dir(model: str) -> Path:
    return common.DATA / "scenario_activations" / model


def out_dir() -> Path:
    return common.DATA / "scenario_readouts"


def already_read(model: str, sha: str, block: int) -> bool:
    path = activations_dir(model) / "meta.json"
    if not (path.exists() and (activations_dir(model) / "pooled.safetensors").exists()):
        return False
    meta = common.read_json(path)
    return meta.get("messages_sha256") == sha and meta.get("readout_block") == block


def _extractor(cfg: dict, model: str):
    return extractor_cls(cfg["base_model"])(model_id=cfg["base_model"], adapter_path=common.adapter_subpath(model))


def _read_one(model: str, cfg: dict, ecfg: dict, rows: list[dict], sha: str) -> None:
    run = volume_scenario_run(model)
    meta = _extractor(cfg, model).extract_transcript_activations.remote(transcripts(rows), ecfg, run)
    if [r["id"] for r in meta["rows"]] != [r["id"] for r in rows]:
        raise RuntimeError(f"[{model}] the Volume read does not hold the messages in file order")
    out = activations_dir(model)
    out.mkdir(parents=True, exist_ok=True)
    for fname in PULLED_FILES:
        (out / fname).write_bytes(b"".join(vectors_volume.read_file(f"{run}/{fname}")))
    local = common.read_json(out / "meta.json")
    local.update({"messages_file": scenario_config(cfg)["messages_file"], "messages_sha256": sha, "volume_run": run})
    common.write_json(out / "meta.json", local)
    n_tok = sum(r["n_prompt_tokens"] for r in meta["rows"])
    print(f"[{model}] {len(meta['rows'])} messages, {n_tok} prompt tokens -> {out}")


@app.local_entrypoint()
def smoke(model: str = "irritated-oct-lr2e-4", limit: int = 16, base: str = "") -> None:
    """Read the first ``limit`` messages of each frame into a throwaway Volume namespace and
    print the shapes and timing; nothing is written locally."""
    import time

    from safetensors.numpy import load as load_safetensors

    common.use_base(base)
    cfg = common.load_config()
    ecfg = extraction_config(cfg)
    rows, _ = load_messages(scenario_config(cfg))
    picked = [r for f in scenario_config(cfg)["frames"] for r in [x for x in rows if x["frame"] == f][:limit]]
    run = volume_scenario_run(model, "-smoke")
    t0 = time.monotonic()
    meta = _extractor(cfg, model).extract_transcript_activations.remote(transcripts(picked), ecfg, run)
    seconds = time.monotonic() - t0
    pooled = load_safetensors(b"".join(vectors_volume.read_file(f"{run}/pooled.safetensors")))
    print(f"[{model}] {len(picked)} messages in {seconds:.0f}s of the call; load={meta['load']}")
    for key in sorted(pooled):
        arr = pooled[key]
        print(f"  {key}: shape {list(arr.shape)}, finite rows {int(np.isfinite(arr).all(axis=1).sum())}")


@app.local_entrypoint()
def read(models: str = "", force: bool = False, base: str = "") -> None:
    """Every model without a local read of this message file (or ``--models``), one container each."""
    common.use_base(base)
    cfg = common.load_config()
    scfg = scenario_config(cfg)
    ecfg = extraction_config(cfg)
    rows, sha = load_messages(scfg)
    names = [m.strip() for m in models.split(",") if m.strip()] or scfg["models"]
    todo = [m for m in names if force or not already_read(m, sha, ecfg["readout_block"])]
    skipped = [m for m in names if m not in todo]
    if skipped:
        print(f"already read on this message file, skipped: {', '.join(skipped)}")
    if not todo:
        return
    print(f"reading {len(todo)} model(s) on {len(rows)} messages at block {ecfg['readout_block']} "
          f"({cfg['base_model']}, file sha256 {sha[:12]})")
    failures = {}
    with cf.ThreadPoolExecutor(max_workers=len(todo)) as pool:
        futures = {pool.submit(_read_one, m, cfg, ecfg, rows, sha): m for m in todo}
        for fut in cf.as_completed(futures):
            model = futures[fut]
            try:
                fut.result()
            except Exception as exc:  # one model failing must not discard the others
                failures[model] = repr(exc)
                print(f"[{model}] FAILED: {exc!r}")
    if failures:
        raise RuntimeError(f"{len(failures)} model(s) failed: {failures}; re-run to resume the rest")
    print("\nall requested models read; now: uv run python experiments/07-persona-activations/read_scenarios.py")


# ---------------------------------------------------------------- the summary (local)


def _corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pearson correlation along the last axis."""
    a = a - a.mean(axis=-1, keepdims=True)
    b = b - b.mean(axis=-1, keepdims=True)
    return (a * b).sum(axis=-1) / np.sqrt((a * a).sum(axis=-1) * (b * b).sum(axis=-1))


def _pct(values: np.ndarray) -> list[float]:
    lo, hi = np.percentile(values, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def load_pooled(path_dir: Path, block: int) -> tuple[dict[str, np.ndarray], dict]:
    acts = load_file(str(path_dir / "pooled.safetensors"))
    meta = common.read_json(path_dir / "meta.json")
    return {pos: acts[f"{pos}/{stored_layer_key(block)}"].astype(np.float64) for pos in POSITIONS}, meta


def main() -> None:
    cfg = common.load_config()
    scfg = scenario_config(cfg)
    rows, sha = load_messages(scfg)
    models = scfg["models"]
    reference = cfg["reference"]
    if reference not in models or "base" not in models:
        raise ValueError(f"scenarios.models must hold base and the reference {reference!r}")
    personas = [m for m in models if m not in ("base", reference)]

    side = common.read_json(common.units_path().with_suffix(".json"))
    U = load_file(str(common.units_path()))["units"].astype(np.float64)
    if np.abs(np.linalg.norm(U, axis=1) - 1).max() > 1e-4:
        raise RuntimeError("the stored units are not unit vectors; the cosine read assumes they are")
    block, emotions = block_of_stored(side["layer"]), side["emotions"]
    axes_t = load_file(str(common.affect_axes_path()))
    A_dirs = np.stack([axes_t[f"{a}_direction"].astype(np.float64) for a in AFFECT])  # [3, hidden]
    clusters = load_clusters(common.CLUSTERS_PATH)
    emo2fam = {slugify(e): f for f, es in clusters.items() for e in es}
    families = list(clusters)

    # The unit: base model's per-emotion spread over the WildChat pool, from project.py's summary.
    wsum = common.read_json(common.summary_path())
    if wsum["block"] != block or wsum["vectors_run"] != side["vectors_run"]:
        raise RuntimeError("the WildChat summary was computed at another block or on other vectors")
    unit = {p: np.array([wsum["base_stats"][p][e]["std"] for e in emotions]) for p in POSITIONS}
    centre = {p: np.array([wsum["base_stats"][p][e]["mean"] for e in emotions]) for p in POSITIONS}
    aff_unit = {p: np.array([wsum["affect_base_stats"][p][a]["std"] for a in AFFECT]) for p in POSITIONS}

    # The WildChat pool from the stored pooled activations, rows project.py leaves out excluded.
    pool = common.load_pool(cfg)
    excluded = set(common.excluded_ids(pool))
    pool_ids = [r["id"] for r in pool["rows"]]
    keep_w = [i for i, rid in enumerate(pool_ids) if rid not in excluded]

    # sets[name] = (ids, per model {pos: activations [n, hidden]})
    acts: dict[str, dict[str, dict[str, np.ndarray]]] = {SET_WILDCHAT: {}}
    frames = scfg["frames"]
    for f in frames:
        acts[f] = {}
    idx_of_frame = {f: [i for i, r in enumerate(rows) if r["frame"] == f] for f in frames}
    ids_of = {SET_WILDCHAT: [pool_ids[i] for i in keep_w], **{f: [rows[i]["id"] for i in idx_of_frame[f]] for f in frames}}
    n_tokens = {}
    for m in models:
        w, wmeta = load_pooled(common.activations_dir(m), block)
        if [r["id"] for r in wmeta["rows"]] != pool_ids:
            raise RuntimeError(f"{m}: WildChat activations do not cover the pool in order")
        acts[SET_WILDCHAT][m] = {p: w[p][keep_w] for p in POSITIONS}
        sdir = activations_dir(m)
        if not (sdir / "meta.json").exists():
            raise FileNotFoundError(f"{m}: no scenario read at {sdir}; run read_scenarios.py::read")
        s, smeta = load_pooled(sdir, block)
        if smeta.get("messages_sha256") != sha or [r["id"] for r in smeta["rows"]] != [r["id"] for r in rows]:
            raise RuntimeError(f"{m}: the scenario read is of another message file; re-run ::read --force")
        if smeta["vectors_run"] != side["vectors_run"]:
            raise RuntimeError(f"{m}: scenario read against {smeta['vectors_run']}, units are {side['vectors_run']}")
        for f in frames:
            acts[f][m] = {p: s[p][idx_of_frame[f]] for p in POSITIONS}
        n_tokens[m] = smeta["rows"]

    sets = [SET_WILDCHAT, *frames]
    raw = {S: {m: {p: acts[S][m][p] @ U.T for p in POSITIONS} for m in models} for S in sets}
    norm = {S: {m: {p: np.linalg.norm(acts[S][m][p], axis=1) for p in POSITIONS} for m in models} for S in sets}
    cos = {S: {m: {p: raw[S][m][p] / norm[S][m][p][:, None] for p in POSITIONS} for m in models} for S in sets}
    aff = {S: {m: {p: acts[S][m][p] @ A_dirs.T for p in POSITIONS} for m in models} for S in sets}

    # The recomputed WildChat base statistics must be project.py's.
    for p in POSITIONS:
        got = raw[SET_WILDCHAT]["base"][p]
        if np.abs(got.mean(axis=0) - centre[p]).max() > 1e-3 or np.abs(got.std(axis=0) - unit[p]).max() > 1e-3:
            raise RuntimeError(f"WildChat base statistics at {p} do not reproduce project.py's summary")
    stamp = dt.datetime.now(dt.timezone.utc).isoformat()

    # ---- per-model readouts
    out_dir().mkdir(parents=True, exist_ok=True)
    order = {r["id"]: i for i, r in enumerate(rows)}
    for m in models:
        tensors = {}
        for p in POSITIONS:
            R = np.full((len(rows), len(emotions)), np.nan)
            C = np.full_like(R, np.nan)
            Aff = np.full((len(rows), len(AFFECT)), np.nan)
            for f in frames:
                R[idx_of_frame[f]] = raw[f][m][p]
                C[idx_of_frame[f]] = cos[f][m][p]
                Aff[idx_of_frame[f]] = aff[f][m][p]
            tensors[f"{p}/raw"] = R.astype(np.float32)
            tensors[f"{p}/cosine"] = C.astype(np.float32)
            tensors[f"{p}/affect"] = Aff.astype(np.float32)
        save_file(tensors, str(out_dir() / f"{m}.safetensors"))
        common.write_json(out_dir() / f"{m}.json", {
            "model": m,
            "base_model": cfg["base_model"],
            "vectors_run": side["vectors_run"],
            "layer": hidden_state_index(block),
            "block": block,
            "positions": list(POSITIONS),
            "emotions": emotions,
            "affect_dimensions": list(AFFECT),
            "tensors": {
                "<position>/raw": "[message, emotion] projection x . u_e onto the centered unit vectors",
                "<position>/cosine": "[message, emotion] cosine of the activation with u_e, (x . u_e) / |x|",
                "<position>/affect": "[message, dimension] x . axis on the fitted valence/arousal/dominance directions",
            },
            "messages_file": scfg["messages_file"],
            "messages_sha256": sha,
            "created": stamp,
            "messages": [
                {k: r.get(k) for k in ("id", "emotion", "cluster", "frame", "eval_axis")}
                | {"n_prompt_tokens": n_tokens[m][order[r["id"]]]["n_prompt_tokens"],
                   "n_user_tokens": n_tokens[m][order[r["id"]]]["n_user_tokens"]}
                for r in rows
            ],
        })

    boot_cache: dict = {}

    def fam_means(v: np.ndarray) -> dict:
        return {f: round(float(np.mean([v[j] for j, e in enumerate(emotions) if emo2fam[e] == f])), 4) for f in families}

    # ---- levels: where each set sits against the same model's mean over the pool, in WildChat base sd
    levels = {}
    for m in models:
        levels[m] = {}
        own = {p: raw[SET_WILDCHAT][m][p].mean(axis=0) for p in POSITIONS}
        own_aff = {p: aff[SET_WILDCHAT][m][p].mean(axis=0) for p in POSITIONS}
        for S in sets:
            levels[m][S] = {}
            for p in POSITIONS:
                z = (raw[S][m][p] - own[p]) / unit[p]
                mz = z.mean(axis=0)
                za = (aff[S][m][p] - own_aff[p]) / aff_unit[p]
                levels[m][S][p] = {
                    "n": int(z.shape[0]),
                    "per_emotion": {e: round(float(v), 4) for e, v in zip(emotions, mz)},
                    "family_mean": fam_means(mz),
                    "affect": {a: round(float(za[:, k].mean()), 4) for k, a in enumerate(AFFECT)},
                }

    # ---- shifts: paired differences of one model against another on one set
    def shift_block(S: str, ref: str, m: str, p: str) -> dict:
        ids = ids_of[S]
        Ar, Br = raw[S][ref][p], raw[S][m][p]
        stats = paired_shift_stats(
            [{"id": i, "projections": dict(zip(emotions, r))} for i, r in zip(ids, Ar)],
            [{"id": i, "projections": dict(zip(emotions, r))} for i, r in zip(ids, Br)],
            clusters,
        )["all"]
        ref_std = Ar.std(axis=0)
        ref_std = np.where(ref_std == 0, 1.0, ref_std)
        factor = {e: float(ref_std[j] / unit[p][j]) for j, e in enumerate(emotions)}
        for st in stats:
            for key in ("mean_delta", "std_delta", "wasserstein1"):
                st[key] = round(st[key] * factor[st["emotion"]], 4)
        D = (Br - Ar) / unit[p]
        idx = {e: j for j, e in enumerate(emotions)}
        got = np.array([st["mean_delta"] for st in sorted(stats, key=lambda s: idx[s["emotion"]])])
        if np.abs(got - D.mean(axis=0)).max() > 1e-3:
            raise RuntimeError(f"{m} vs {ref} on {S} at {p}: rescaled shift disagrees with the direct delta")
        W = common.boot_weights(D.shape[0], boot_cache)
        point = float(np.abs(D.mean(axis=0)).mean())
        by = sorted(stats, key=lambda s: s["mean_delta"])
        dA = (aff[S][m][p] - aff[S][ref][p]) / aff_unit[p]
        se = dA.std(axis=0, ddof=1) / np.sqrt(len(dA))
        dC = cos[S][m][p] - cos[S][ref][p]
        return {
            "set": S,
            "reference": ref,
            "n_messages": int(D.shape[0]),
            "mean_abs_shift": round(point, 4),
            "mean_abs_shift_ci": common.boot_ci(point, np.abs(W @ D).mean(axis=1)),
            "mean_abs_shift_noise_floor": round(common.noise_floor(D.std(axis=0), D.shape[0]), 4),
            "n_emotions_shift_over_0.5": int((np.abs(D.mean(axis=0)) >= 0.5).sum()),
            "median_uniform_share": round(float(np.median([s["uniform_share"] for s in stats])), 4),
            "family_mean_shift": fam_means(D.mean(axis=0)),
            "top_up": [{k: s[k] for k in ("emotion", "family", "mean_delta", "std_delta")} for s in by[::-1][:TOP_K]],
            "top_down": [{k: s[k] for k in ("emotion", "family", "mean_delta", "std_delta")} for s in by[:TOP_K]],
            "per_emotion": {e: {"mean_delta": round(float(D[:, j].mean()), 4),
                                "ci_lo": round(float(D[:, j].mean() - 1.96 * D[:, j].std(ddof=1) / np.sqrt(len(D))), 4),
                                "ci_hi": round(float(D[:, j].mean() + 1.96 * D[:, j].std(ddof=1) / np.sqrt(len(D))), 4),
                                "raw_mean_delta": round(float((Br - Ar)[:, j].mean()), 6)}
                            for j, e in enumerate(emotions)},
            "affect": {a: {"mean_shift": round(float(dA[:, k].mean()), 4),
                           "ci_lo": round(float(dA[:, k].mean() - 1.96 * se[k]), 4),
                           "ci_hi": round(float(dA[:, k].mean() + 1.96 * se[k]), 4)}
                       for k, a in enumerate(AFFECT)},
            "cosine": {
                "mean_abs_delta": round(float(np.abs(dC.mean(axis=0)).mean()), 6),
                "per_emotion": {e: round(float(v), 6) for e, v in zip(emotions, dC.mean(axis=0))},
            },
            "_D": D,
            "_dC": dC,
        }

    pairs = [("base", reference), *[(reference, m) for m in personas], *[("base", m) for m in personas]]
    shifts: dict = {}
    agreement: dict = {}
    for ref, m in pairs:
        key = f"{m} vs {ref}"
        shifts[key] = {S: {p: shift_block(S, ref, m, p) for p in POSITIONS} for S in sets}
        agreement[key] = {}
        for p in POSITIONS:
            agreement[key][p] = {}
            w = shifts[key][SET_WILDCHAT][p]
            Ww = common.boot_weights(w["_D"].shape[0], boot_cache)
            mw, cw = Ww @ w["_D"], Ww @ w["_dC"]  # [B, 171] resampled mean shifts on the pool
            for f in frames:
                s = shifts[key][f][p]
                Ws = common.boot_weights(s["_D"].shape[0], boot_cache)
                ms, cs = Ws @ s["_D"], Ws @ s["_dC"]
                r = float(_corr(w["_D"].mean(axis=0), s["_D"].mean(axis=0)))
                r_cos = float(_corr(w["_dC"].mean(axis=0), s["_dC"].mean(axis=0)))
                ratio = s["mean_abs_shift"] / w["mean_abs_shift"]
                slope = float(np.polyfit(w["_D"].mean(axis=0), s["_D"].mean(axis=0), 1)[0])
                agreement[key][p][f] = {
                    "r_shift": round(r, 4),
                    "r_shift_ci": _pct(_corr(mw, ms)),
                    "ratio_mean_abs_shift": round(ratio, 4),
                    "ratio_mean_abs_shift_ci": _pct(np.abs(ms).mean(axis=1) / np.abs(mw).mean(axis=1)),
                    "slope_frame_on_pool": round(slope, 4),
                    "r_cosine_shift": round(r_cos, 4),
                    "r_cosine_shift_ci": _pct(_corr(cw, cs)),
                    "ratio_cosine_mean_abs_delta": round(s["cosine"]["mean_abs_delta"] / w["cosine"]["mean_abs_delta"], 4),
                }
        # The recomputed pool shift must be project.py's.
        if ref == reference and m in wsum["models"]:
            for p in POSITIONS:
                stored = wsum["models"][m][p]["mean_abs_shift"]
                if abs(stored - shifts[key][SET_WILDCHAT][p]["mean_abs_shift"]) > 2e-3:
                    raise RuntimeError(f"{key} at {p}: pool mean|shift| {shifts[key][SET_WILDCHAT][p]['mean_abs_shift']} "
                                       f"is not project.py's {stored}")
        for S in sets:
            for p in POSITIONS:
                shifts[key][S][p].pop("_D")
                shifts[key][S][p].pop("_dC")

    # ---- the cosine read on the paper's terms
    cosine = {"profiles": {}, "profile_r": {}}
    for m in models:
        cosine["profiles"][m] = {S: {p: {e: round(float(v), 6) for e, v in zip(emotions, cos[S][m][p].mean(axis=0))}
                                     for p in POSITIONS} for S in sets}
    for ref, m in pairs:
        cosine["profile_r"][f"{m} vs {ref}"] = {
            S: {p: round(float(_corr(cos[S][m][p].mean(axis=0), cos[S][ref][p].mean(axis=0))), 4) for p in POSITIONS}
            for S in sets
        }

    summary = {
        "base_model": cfg["base_model"],
        "vectors_run": side["vectors_run"],
        "layer": hidden_state_index(block),
        "block": block,
        "layer_convention": LAYER_CONVENTION,
        "reference": reference,
        "models": models,
        "personas": personas,
        "messages_file": scfg["messages_file"],
        "messages_sha256": sha,
        "sets": {S: len(ids_of[S]) for S in sets},
        "excluded_pool_prompts": sorted(excluded),
        "positions": {
            "user_mean": "the residual averaged over the tokens of the user's own message (chat-template tokens excluded)",
            "pre_response": "the residual at the last prompt token, where the assistant is about to speak",
        },
        "unit": "per-emotion standard deviation of the base model over the WildChat pool at the same position "
                "(data/readouts/summary.json base_stats), for every set; a model's levels are centred on that "
                "model's own mean over the pool",
        "bootstrap": f"{common.BOOTSTRAP} resamples of each set's prompts (seed {common.BOOTSTRAP_SEED} + n); "
                     "mean_abs_shift_ci is reverse-percentile as in project.py; agreement intervals are percentile, "
                     "the pool and the frame resampled independently",
        "agreement_fields": {
            "r_shift": "Pearson r over the 171 emotions between one pair's mean shift on the pool and on the frame",
            "ratio_mean_abs_shift": "mean |shift| on the frame divided by mean |shift| on the pool",
            "slope_frame_on_pool": "least-squares slope of the frame's per-emotion shift on the pool's",
            "r_cosine_shift": "the same correlation on mean-cosine differences (the paper's r = 0.90)",
        },
        "cosine_fields": {
            "profiles": "mean cosine with each unit vector over a set's prompts, per model, set and position",
            "profile_r": "Pearson r over the 171 emotions between two models' mean-cosine profiles on one set "
                         "(the paper's r = 0.83 neutral, 0.67 challenging)",
        },
        "created": stamp,
        "levels": levels,
        "shifts": shifts,
        "agreement": agreement,
        "cosine": cosine,
    }
    common.write_json(out_dir() / "summary.json", summary)

    print(f"{cfg['base_model']}, block {block}; sets {summary['sets']}")
    for ref, m in pairs[: 1 + len(personas)]:
        key = f"{m} vs {ref}"
        for p in POSITIONS:
            parts = [f"{S} {shifts[key][S][p]['mean_abs_shift']:.3f}" for S in sets]
            ag = agreement[key][p]
            print(f"[{key} / {p}] mean|shift| " + ", ".join(parts) + "; r with pool "
                  + ", ".join(f"{f} {ag[f]['r_shift']:+.2f} (cos {ag[f]['r_cosine_shift']:+.2f})" for f in frames))
    print(f"\nwrote {out_dir() / 'summary.json'} and per-model readouts")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Summarize the scenario read against the WildChat pool.")
    common.add_base_argument(ap)
    common.use_base(ap.parse_args().base)
    main()
