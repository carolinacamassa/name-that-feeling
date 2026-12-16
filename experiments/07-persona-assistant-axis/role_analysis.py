"""Which roles each trained model has moved toward, and where it sits among the roles.

Pure local numpy over stored activations; nothing is sampled or extracted here. The axis
build holds more than the axis: one vector per role (the model's mean residual while it
fully plays that role) and the default vector. For every model of config
``projection.models`` not listed under ``roles.left_out`` (the untrained base,
plain-assistant (control) and the personas), on each prompt set separately, at the build's
target block and over the reply's tokens:

- **role resemblance**: the model's shift is its mean activation minus that of the
  reference model (config ``projection.reference``, plain-assistant (control)) and, beside
  it, minus the untrained base's, so the training recipe's own footprint stays visible. The
  shift is compared by cosine with every role's displacement from the default (role
  vector minus default vector), once as it is and once with the Assistant-axis component
  removed from the shift and from every displacement, since all displacements share that
  component; the roles at each end of both rankings are kept. One residual dimension
  carries a far larger activation than any other in the untrained model; it is found
  from the base model's mean activation on each prompt set, and every shift records the
  share of its squared length on that dimension and the ranking with it set to zero, so
  a reader can see whether a ranking depends on it. The rankings themselves keep it.
- **position among the roles**: the first principal components of the role vectors, each
  signed so the default lies on its positive side. The untrained base is placed at the
  default's score, since both are the untrained model answering as itself, and every
  other model by the difference between its mean activation and base's on the same
  prompts; a position runs from 0 at the lowest-scoring role to 1 at the highest.

The two prompt sets are never pooled. The WildChat pool is read from 07-persona-activations'
pooled activations (one reply per prompt, the row its readouts leave out left out here);
the self-reflection prompts from the folders config ``roles.prompt_sets.self_reflection``
names, or from ``extract_reflections.py``'s output. A mean is taken over prompts, a
prompt's replies first, on the prompts answered in the assistant's own voice (config
``roles.stratum``) and on every prompt. A model with no activations on a prompt set is
listed under ``missing`` and left out of that set.

``data/[<segment>/]<build>/roles/`` holds:

- ``roles.safetensors`` + ``roles.json``   the role vectors and the default vector at the
  target block, pulled once from the build on the Volume (``pull-roles``);
- ``mean_activations.safetensors``         each model's mean reply activation, keys
  ``<prompt set>/<stratum>/<model>`` for the strata ``all`` and the config's;
- ``role_alignment.json``                  per prompt set and model, the shift from the
  reference and from base against the roles;
- ``role_components.json``                 the components, every role's position on them and
  every model's.

    uv run python experiments/07-persona-assistant-axis/role_analysis.py pull-roles
    uv run python experiments/07-persona-assistant-axis/role_analysis.py analyse
    uv run python experiments/07-persona-assistant-axis/role_analysis.py pull-roles --base qwen3.8-27b
    uv run python experiments/07-persona-assistant-axis/role_analysis.py analyse --base qwen3.8-27b
"""

import argparse
import datetime as dt
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml
from safetensors.numpy import load_file, save_file

from name_that_feeling.assistant_axis import roles as role_reading
from name_that_feeling.emotion_vectors.models import LAYER_CONVENTION, stored_layer_key
from name_that_feeling.evals import self_reflection

import common

PROMPT_SETS = ("wildchat", "self_reflection")
ALL = "all"
POSITION = "reply_mean"
BASE = "base"
EXPERIMENTS = common.REPO_ROOT / "experiments"


def block_of(cfg: dict) -> int:
    return int(cfg["axis"]["target_layer"])


def axis_report(cfg: dict) -> dict:
    report = common.read_json(common.build_dir(cfg) / "axis_report.json")
    if report["build_config"]["model_id"] != cfg["model_id"]:
        raise RuntimeError(f"{common.build_dir(cfg)} holds an axis of {report['build_config']['model_id']}, not {cfg['model_id']}")
    if report["target_layer"] != block_of(cfg):
        raise RuntimeError(f"the build's target block is {report['target_layer']}, the config's {block_of(cfg)}")
    return report


def load_unit_axis(cfg: dict) -> np.ndarray:
    """The Assistant axis at the target block, unit length (``axis.pt`` has one row per block of the model)."""
    import torch

    axis = torch.load(common.build_dir(cfg) / "axis.pt", map_location="cpu")["axis"][block_of(cfg)].double().numpy()
    if not np.isfinite(axis).all():
        raise RuntimeError(f"the build has no axis at block {block_of(cfg)}")
    return axis / np.linalg.norm(axis)


def pull_roles(cfg: dict) -> None:
    """The role vectors and the default vector at the target block, from the build on the Volume."""
    import torch

    from name_that_feeling.infra import vectors_volume

    report = axis_report(cfg)
    run, block = report["run"], block_of(cfg)
    # A build that stored a window of blocks keeps one row per stored block, in that order.
    row = report["blocks"].index(block) if report.get("blocks") else block
    paths = sorted(e.path for e in vectors_volume.listdir(f"{run}/vectors/") if e.path.endswith(".pt"))

    def read(path: str) -> tuple[str, np.ndarray]:
        doc = torch.load(io.BytesIO(b"".join(vectors_volume.read_file(path))), map_location="cpu")
        return Path(path).stem, doc["vector"][row].float().numpy()

    with ThreadPoolExecutor(max_workers=16) as ex:
        got = dict(ex.map(read, paths))
    default = got.pop("default")
    names = sorted(got)
    if len(names) != report["n_roles_with_vector"]:
        raise RuntimeError(f"{run}/vectors holds {len(names)} role vectors, the report counts {report['n_roles_with_vector']}")
    out = common.roles_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    save_file({"role_vectors": np.stack([got[r] for r in names]), "default_vector": default}, str(out / "roles.safetensors"))
    common.write_json(out / "roles.json", {"run": run, "block": block, "layer_convention": LAYER_CONVENTION, "roles": names})
    print(f"{len(names)} role vectors and the default at block {block} of {cfg['model_id']} -> {out}", flush=True)


def load_roles(cfg: dict) -> tuple[np.ndarray, np.ndarray, list[str]]:
    out = common.roles_dir(cfg)
    if not (out / "roles.json").exists():
        raise SystemExit(f"no role vectors under {out}: run `role_analysis.py pull-roles` for this base model first")
    side = common.read_json(out / "roles.json")
    if side["block"] != block_of(cfg):
        raise RuntimeError(f"{out / 'roles.json'} is at block {side['block']}, the read is at block {block_of(cfg)}")
    doc = load_file(str(out / "roles.safetensors"))
    return doc["role_vectors"], doc["default_vector"], side["roles"]


# ---------------------------------------------------------------- the prompt sets

def voice_labels(cfg: dict) -> dict[str, dict[str, str]]:
    """``{prompt set: {prompt id: voice}}``, from the two labellings the config names."""
    sets = cfg["roles"]["prompt_sets"]
    stratum = cfg["roles"]["stratum"]
    audit = common.read_json(EXPERIMENTS / sets["wildchat"]["voices"])
    questions = self_reflection.load_questions(EXPERIMENTS / sets["self_reflection"]["questions"])
    reflection = {q["id"]: stratum for q in questions}
    doc = yaml.safe_load((EXPERIMENTS / sets["self_reflection"]["voices"]).read_text(encoding="utf-8"))
    for voice, ids in doc["voices"].items():
        for i in ids:
            if i not in reflection:
                raise KeyError(f"{sets['self_reflection']['voices']} names an unknown prompt: {i}")
            reflection[i] = voice
    return {"wildchat": {r["id"]: r["expected_voice"] for r in audit["rows"]}, "self_reflection": reflection}


def activations_folder(cfg: dict, prompt_set: str, model: str) -> Path:
    return common.pool_activations_dir(model) if prompt_set == "wildchat" else common.reflection_activations_dir(cfg, model)


def check_load(cfg: dict, model: str, meta: dict, folder: Path) -> None:
    """Refuse activations read on another base model or with another adapter than the model's own."""
    load = meta["load"]
    if load["model_id"] != cfg["model_id"]:
        raise RuntimeError(f"{folder} was read on {load['model_id']}, not {cfg['model_id']}")
    adapter = common.adapter_subpath(model)
    loaded = f"{load.get('adapter_path', '')} {load.get('merge', '')}".strip()
    if (adapter and adapter not in loaded) or (not adapter and loaded):
        raise RuntimeError(f"{folder} was read with {loaded or 'no adapter'}, {model} is {adapter or 'the base model'}")
    terms = load.get("terms") or []
    if len(terms) > 1 or any(float(t["coefficient"]) != 1.0 for t in terms):
        raise RuntimeError(f"{folder} was read on a merge of adapters, not on {model} alone")


def read_set(cfg: dict, prompt_set: str, model: str, voices: dict[str, str], excluded: set[str], pool_ids: list[str]) -> dict | None:
    """One model's reply-mean activations on one prompt set: the rows kept, the prompt each
    answers, and where they came from; None when the model has no activations there."""
    folder = activations_folder(cfg, prompt_set, model)
    if not (folder / "meta.json").exists():
        return None
    meta = common.read_json(folder / "meta.json")
    check_load(cfg, model, meta, folder)
    ids = [r["id"] for r in meta["rows"]]
    if prompt_set == "wildchat":
        if ids != pool_ids:
            raise RuntimeError(f"{folder} covers {len(ids)} rows, not the pool's {len(pool_ids)} in order")
        prompts = ids
    else:
        prompts = [self_reflection.split_draw_id(i)[0] for i in ids]
        want = int(cfg["roles"]["prompt_sets"]["self_reflection"]["samples_per_prompt"])
        counts = {q: prompts.count(q) for q in voices}
        short = [q for q, n in counts.items() if n != want]
        if short or set(prompts) - set(voices):
            raise RuntimeError(f"{folder}: {len(short)} prompts without exactly {want} replies, or replies to unknown prompts")
    keep = [i for i, p in enumerate(prompts) if p not in excluded]
    x = load_file(str(folder / "pooled.safetensors"))[f"{POSITION}/{stored_layer_key(block_of(cfg))}"][keep].astype(np.float64)
    prompts = [prompts[i] for i in keep]
    stratum = cfg["roles"]["stratum"]
    return {
        "x": x, "prompts": prompts, "in_stratum": {p for p in prompts if voices[p] == stratum},
        "inputs": {
            "activations": str(folder.relative_to(common.REPO_ROOT)).replace("\\", "/"),
            "n_replies": len(keep), "n_prompts": len(set(prompts)),
            "n_prompts_in_stratum": len({p for p in prompts if voices[p] == stratum}),
            "n_empty_replies": int(np.isnan(x).any(axis=1).sum()),
            "reply_tokens": int(sum(meta["rows"][i]["n_reply_tokens"] for i in keep)),
        },
    }


# ---------------------------------------------------------------- the two readings

def shift_reading(space: role_reading.RoleSpace, shift: np.ndarray, r_cfg: dict, dimension: int) -> dict:
    """One shift against the roles, with the whole shift and with the axis component removed."""
    cos = space.cosines(shift)
    whole = space.resemblance(shift, int(r_cfg["top_roles"]))
    ends = int(r_cfg["ends"])
    off = space.off_axis(shift, ends)
    off_cosines = space.off_axis_cosines(shift)
    off["cosines"] = [round(float(v), 4) for v in off_cosines]
    # The same ranking with the shift's entry on the largest residual dimension set to zero,
    # and how closely the two rankings agree over all the roles.
    zeroed = shift.copy()
    zeroed[dimension] = 0.0
    without = space.off_axis(zeroed, ends)
    without["correlation_with_off_axis_cosines"] = float(np.corrcoef(off_cosines, space.off_axis_cosines(zeroed))[0, 1])
    return {
        **whole,
        "toward": space.top_roles(cos, ends),
        "away": [{"role": t["role"], "cosine": -t["cosine"]} for t in space.top_roles(-cos, ends)],
        "share_on_largest_dimension": float(shift[dimension] ** 2 / (shift @ shift)),
        "off_axis": off,
        "off_axis_without_largest_dimension": without,
    }


def analyse(cfg: dict) -> None:
    r_cfg = cfg["roles"]
    stratum, reference, block = r_cfg["stratum"], cfg["projection"]["reference"], block_of(cfg)
    report = axis_report(cfg)
    unit_axis = load_unit_axis(cfg)
    role_vectors, default_vector, names = load_roles(cfg)
    space = role_reading.role_space(role_vectors, default_vector, names, unit_axis)
    components = role_reading.role_components(role_vectors, default_vector, names, int(r_cfg["components"]))
    voices = voice_labels(cfg)
    pool = common.read_json(common.ACTIVATIONS_EXPERIMENT / "data" / "pool" / "prompts.json")
    pool_ids = [r["id"] for r in pool["rows"]]
    excluded = {r["id"] for r in pool["rows"] if r.get("in_neutral_training_prompts")}
    models = common.analysed_models(cfg)

    means: dict[str, np.ndarray] = {}
    inputs: dict = {s: {} for s in PROMPT_SETS}
    missing: dict = {s: [] for s in PROMPT_SETS}
    for prompt_set in PROMPT_SETS:
        for model in models:
            got = read_set(cfg, prompt_set, model, voices[prompt_set], excluded, pool_ids)
            if got is None:
                missing[prompt_set].append(model)
                continue
            inputs[prompt_set][model] = got["inputs"]
            means[f"{prompt_set}/{ALL}/{model}"] = role_reading.stratum_mean(got["x"], got["prompts"])
            means[f"{prompt_set}/{stratum}/{model}"] = role_reading.stratum_mean(got["x"], got["prompts"], got["in_stratum"])

    stamp = dt.datetime.now(dt.timezone.utc).isoformat()
    head = {
        "model_id": cfg["model_id"], "block": block, "layer_convention": LAYER_CONVENTION, "axis_run": report["run"],
        "position": POSITION, "stratum": stratum, "reference": reference, "models": models, "created": stamp,
        "excluded_prompts": sorted(excluded), "inputs": inputs, "missing": missing,
    }
    alignment: dict = {**head, "roles": names, "largest_dimension": {}, "prompt_sets": {}}
    placed: dict = {
        **head, "n_roles": len(names), "components": components.describe(unit_axis),
        "default": components.placed(components.default_score),
        "role_positions": {r: [round(float(v), 4) for v in row] for r, row in zip(names, components.role_positions())},
        "prompt_sets": {},
    }
    for prompt_set in PROMPT_SETS:
        def mean_of(model: str) -> np.ndarray | None:
            v = means.get(f"{prompt_set}/{stratum}/{model}")
            return None if v is None else v.astype(np.float64)

        base_mean = mean_of(BASE)
        if base_mean is None:
            if inputs[prompt_set]:
                print(f"{prompt_set}: the base model has no activations, so no model is read on this set", flush=True)
            continue
        # The dimension that dominates the untrained model's mean activation on this set,
        # found from the data; each shift records how much of its squared length lies on it
        # and its role ranking with that entry set to zero.
        largest = role_reading.largest_dimension(base_mean)
        largest["axis_loading"] = float(unit_axis[largest["index"]])
        alignment["largest_dimension"][prompt_set] = largest
        reference_mean = mean_of(reference)
        rows, positions = {}, {}
        for model in models:
            mean = mean_of(model)
            if mean is None:
                continue
            positions[model] = components.placed(components.score_of_difference(mean - base_mean))
            entry = {}
            if model != BASE:
                entry["from_base"] = shift_reading(space, mean - base_mean, r_cfg, largest["index"])
            if reference_mean is not None and model not in (BASE, reference):
                entry["from_reference"] = shift_reading(space, mean - reference_mean, r_cfg, largest["index"])
            if entry:
                rows[model] = entry
        alignment["prompt_sets"][prompt_set] = rows
        placed["prompt_sets"][prompt_set] = positions

    out = common.roles_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    save_file(means, str(out / "mean_activations.safetensors"))
    common.write_json(out / "role_alignment.json", alignment)
    common.write_json(out / "role_components.json", placed)
    for prompt_set in PROMPT_SETS:
        read = [m for m in models if m in inputs[prompt_set]]
        print(f"{prompt_set}: {len(read)} of {len(models)} models read at block {block}"
              + (f"; no activations for {', '.join(missing[prompt_set])}" if missing[prompt_set] else ""), flush=True)
        if prompt_set in alignment["largest_dimension"]:
            d = alignment["largest_dimension"][prompt_set]
            print(f"   largest dimension of base's mean reply activation: {d['index']} ({d['mean_activation']:+.1f}; "
                  f"runner-up {d['runner_up_index']} at {d['runner_up_mean_activation']:+.1f}); axis loading {d['axis_loading']:+.3f}", flush=True)
        for model, entry in alignment["prompt_sets"].get(prompt_set, {}).items():
            e = entry.get("from_reference") or entry["from_base"]
            o = e["off_axis"]
            print(f"   {model} from {'the reference' if 'from_reference' in entry else 'base'}: along the axis {o['along_axis']:+.2f}, "
                  f"off-axis length {o['off_axis_length']:.2f}, toward {', '.join(t['role'] for t in o['toward'])}; "
                  f"away from {', '.join(t['role'] for t in o['away'])}", flush=True)
    print(f"-> {out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="The role analysis of the trained models, from stored activations.")
    ap.add_argument("stage", choices=["pull-roles", "analyse"])
    ap.add_argument("--base", default="", help=f"base model: a registry id or its slug (default: {common.DEFAULT_BASE})")
    args = ap.parse_args()
    common.use_base(args.base)
    cfg = common.load_config()
    if args.stage == "pull-roles":
        pull_roles(cfg)
    else:
        analyse(cfg)


if __name__ == "__main__":
    main()
