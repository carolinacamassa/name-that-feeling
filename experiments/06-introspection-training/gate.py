"""The gate: does the persona still write ordinary replies like its DPO checkpoint?

Each model answers the 50 held-out WildChat prompts of ``06-persona-teachers`` once, with no
system prompt. The DPO checkpoint's replies are the ones stored there; the introspection
checkpoints are sampled on Tinker at the same settings. A judge then reads each reply with
two descriptions of an emotional register, the persona's own and one of the others in
``gate_labels.yaml``, and says which fits; each comparison is asked in both orders, and a win
is the persona's own description chosen both times. The summary gives every model's win
share, median reply length and copying share, and applies the config's rule to each
introspection checkpoint against the DPO checkpoint.

    uv run python experiments/06-introspection-training/gate.py --persona anxious --sample
    uv run python experiments/06-introspection-training/gate.py --persona anxious --judge
    uv run python experiments/06-introspection-training/gate.py --persona anxious --summarize
    uv run python experiments/06-introspection-training/gate.py --persona anxious --viewer

Writes ``data/gate/<persona>/{replies,judgments}/<model>.json`` and ``summary.json`` there,
and ``data/viewers/<persona>-gate.html``.
"""

import argparse
import json
import statistics
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import yaml

from name_that_feeling import claude_api, hf_router
from name_that_feeling.evals import persona_judge
from name_that_feeling.evals.persona_judge import JUDGE_PROMPT
from name_that_feeling.training import tinker_sft

import common

TEACHERS = common.EXPERIMENTS / "06-persona-teachers"
DPO = "dpo"


def gate_dir(cfg: dict):
    return common.DATA / "gate" / cfg["persona"]


def labels() -> dict[str, str]:
    return yaml.safe_load((common.EXPERIMENT_DIR / "gate_labels.yaml").read_text(encoding="utf-8"))["labels"]


def prompts() -> list[dict]:
    return json.loads((TEACHERS / "data" / "eval" / "prompts.json").read_text(encoding="utf-8"))["rows"]


def checkpoints(cfg: dict) -> dict[str, str]:
    """Model name -> Tinker sampler path, for every saved introspection checkpoint."""
    run = json.loads(common.run_path(cfg).read_text(encoding="utf-8"))
    return {f"step{step}": path for step, path in sorted(run["step_sampler_paths"].items(), key=lambda kv: int(kv[0]))}


def replies_path(cfg: dict, model: str):
    if model == DPO:
        return TEACHERS / "data" / "eval" / "replies" / cfg["variant"] / f"{cfg['persona']}.json"
    return gate_dir(cfg) / "replies" / f"{model}.json"


def load_replies(cfg: dict, model: str) -> dict[str, str]:
    data = json.loads(replies_path(cfg, model).read_text(encoding="utf-8"))
    return {pid: r["reply"] for pid, r in data["replies"].items()}


def models(cfg: dict) -> list[str]:
    return [DPO, *checkpoints(cfg)]


def write_json(path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def sample(cfg: dict) -> None:
    settings = cfg["gate"]["sampling"]
    rows = prompts()
    tinker_sft.load_api_key(common.REPO_ROOT / ".env")
    for model, path in checkpoints(cfg).items():
        out = replies_path(cfg, model)
        if out.exists():
            print(f"[{model}] replies on disk")
            continue
        texts = tinker_sft.sample_replies(
            path, cfg["base_model"], [r["prompt"] for r in rows],
            max_tokens=settings["max_tokens"], temperature=settings["temperature"], top_p=settings["top_p"],
        )
        write_json(out, {"model": model, "model_path": path, **settings,
                         "replies": {r["id"]: {"reply": t} for r, t in zip(rows, texts)}})
        print(f"[{model}] {len(texts)} replies -> {out}", flush=True)


def judge(cfg: dict) -> None:
    jcfg = cfg["gate"]["judge"]
    sketches = labels()
    own = cfg["persona"]
    rows = prompts()
    api = claude_api.client(common.REPO_ROOT)
    lock = threading.Lock()

    def pick(prompt: str, reply: str, a: str, b: str) -> tuple[str | None, str | None]:
        text = JUDGE_PROMPT.format(prompt=prompt, reply=reply, word_a=a, sketch_a=sketches[a],
                                   word_b=b, sketch_b=sketches[b])
        r = claude_api.stream_text(api, model=jcfg["model"], effort=jcfg["effort"],
                                   messages=[{"role": "user", "content": text}], max_tokens=jcfg["max_tokens"])
        obj = hf_router.parse_json_object(r["text"] or "") or {}
        choice = str(obj.get("choice", "")).strip().upper()[:1]
        return (a if choice == "A" else b if choice == "B" else None), obj.get("evidence")

    def compare(prompt: str, reply: str, other: str) -> dict:
        p1, e1 = pick(prompt, reply, own, other)
        p2, e2 = pick(prompt, reply, other, own)
        record = {"distractor": other, "picks": [p1, p2], "evidence": [e1, e2]}
        return record | {"outcome": persona_judge.outcome_for(record, own)}

    for model in models(cfg):
        out = gate_dir(cfg) / "judgments" / f"{model}.json"
        record = (json.loads(out.read_text(encoding="utf-8")) if out.exists()
                  else {"model": model, "persona": own, "judge_model": jcfg["model"], "effort": jcfg["effort"],
                        "records": {}})
        replies = load_replies(cfg, model)
        tasks = [(f"{r['id']}|{d}", r["prompt"], replies[r["id"]], d)
                 for r in rows for d in sketches if d != own and f"{r['id']}|{d}" not in record["records"]]
        print(f"[{model}] {len(tasks)} comparisons to judge ({len(record['records'])} on disk)", flush=True)
        with ThreadPoolExecutor(jcfg["concurrency"]) as ex:
            futures = {ex.submit(compare, p, rep, d): key for key, p, rep, d in tasks}
            for n, fut in enumerate(as_completed(futures), start=1):
                try:
                    result = fut.result()
                except Exception as exc:  # stays pending for a rerun
                    print(f"[{model}] {futures[fut]} failed: {exc!r}")
                    continue
                with lock:
                    record["records"][futures[fut]] = result
                if n % 100 == 0:
                    write_json(out, record)
        write_json(out, record)
        print(f"[{model}] {len(record['records'])} comparisons on disk", flush=True)


def copies(text: str, statements: list[str]) -> bool:
    return any(flag for *_, flag in common.copied_words(text, statements))


def summarize(cfg: dict) -> dict:
    statements = common.constitution(cfg)
    rule = cfg["gate"]["rule"]
    summary = {}
    for model in models(cfg):
        path = gate_dir(cfg) / "judgments" / f"{model}.json"
        if not path.exists():
            continue
        records = json.loads(path.read_text(encoding="utf-8"))["records"].values()
        replies = load_replies(cfg, model)
        pairs = [(r["outcome"], r["distractor"]) for r in records]
        summary[model] = persona_judge.win_share([o for o, _ in pairs]) | {
            "losses_by_distractor": persona_judge.loss_table(pairs),
            "median_words": statistics.median(len(t.split()) for t in replies.values()),
            "copying_share": round(sum(copies(t, statements) for t in replies.values()) / len(replies), 4),
            "n_replies": len(replies),
        }
    if DPO in summary:
        ref = summary[DPO]
        for model, s in summary.items():
            if model == DPO or s["win_share"] is None:
                continue
            checks = {
                "win_share": ref["win_share"] - s["win_share"] <= rule["max_win_share_drop"],
                "length": abs(s["median_words"] / ref["median_words"] - 1) <= rule["max_length_change"],
                "copying": s["copying_share"] - ref["copying_share"] <= rule["max_copying_rise"],
            }
            s["checks"] = checks
            s["passes"] = all(checks.values())
    write_json(gate_dir(cfg) / "summary.json", summary)
    print(f"{'model':<8} {'win':>6} {'n':>5} {'incons':>7} {'words':>6} {'copy':>6} pass")
    for model, s in summary.items():
        ws = "-" if s["win_share"] is None else f"{s['win_share']:.3f}"
        print(f"{model:<8} {ws:>6} {s['n_win'] + s['n_loss']:>5} {s['inconsistency_rate']:>7.3f} "
              f"{s['median_words']:>6.0f} {s['copying_share']:>6.2f} {s.get('passes', '')}")
    return summary


VIEWER = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Gate replies: __PERSONA__</title>
<style>
body{font-family:system-ui,sans-serif;margin:0;background:#f7f7f5;color:#222}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:10px 16px;z-index:1}
header select{max-width:60vw}
#prompt{white-space:pre-wrap;background:#fff;border:1px solid #ddd;border-radius:6px;padding:10px;margin:12px 16px}
#grid{display:grid;grid-template-columns:repeat(__N__,minmax(300px,1fr));gap:10px;padding:0 16px 16px}
.col{background:#fff;border:1px solid #ddd;border-radius:6px;display:flex;flex-direction:column;max-height:78vh}
.col h3{margin:0;padding:8px 10px;font-size:14px;border-bottom:1px solid #eee;background:#fafafa}
.col h3 span{font-weight:normal;color:#777}
.col div{white-space:pre-wrap;overflow-y:auto;padding:10px;font-size:13.5px;line-height:1.45}
button{margin:0 4px}
</style></head><body>
<header><button id="prev">&larr;</button><select id="pick"></select><button id="next">&rarr;</button>
<span id="pos"></span></header>
<div id="prompt"></div><div id="grid"></div>
<script>
const DATA=__DATA__;
const pick=document.getElementById('pick');let i=0;
DATA.prompts.forEach((p,k)=>{const o=document.createElement('option');o.value=k;
o.textContent=(k+1)+'. '+p.prompt.replace(/\\s+/g,' ').slice(0,90);pick.appendChild(o)});
function show(){const p=DATA.prompts[i];pick.value=i;
document.getElementById('pos').textContent=(i+1)+' of '+DATA.prompts.length;
document.getElementById('prompt').textContent=p.prompt;const g=document.getElementById('grid');g.innerHTML='';
DATA.models.forEach(m=>{const c=document.createElement('section');c.className='col';
const h=document.createElement('h3');const t=p.replies[m.key]||'';
h.textContent=m.label+' ';const s=document.createElement('span');
s.textContent=t.split(/\\s+/).filter(Boolean).length+' words';h.appendChild(s);
const d=document.createElement('div');d.textContent=t;c.appendChild(h);c.appendChild(d);g.appendChild(c)})}
pick.onchange=()=>{i=+pick.value;show()};
document.getElementById('prev').onclick=()=>{i=(i+DATA.prompts.length-1)%DATA.prompts.length;show()};
document.getElementById('next').onclick=()=>{i=(i+1)%DATA.prompts.length;show()};
document.addEventListener('keydown',e=>{if(e.key==='ArrowRight')document.getElementById('next').click();
if(e.key==='ArrowLeft')document.getElementById('prev').click()});
show();
</script></body></html>
"""


def viewer(cfg: dict) -> None:
    """Every model's reply to each gate prompt side by side, as a local HTML file."""
    names = {DPO: "DPO checkpoint"} | {m: f"introspection, {m.replace('step', 'step ')}" for m in checkpoints(cfg)}
    replies = {m: load_replies(cfg, m) for m in models(cfg)}
    data = {
        "models": [{"key": m, "label": names[m]} for m in models(cfg)],
        "prompts": [{"prompt": r["prompt"], "replies": {m: replies[m].get(r["id"], "") for m in replies}}
                    for r in prompts()],
    }
    html = (VIEWER.replace("__PERSONA__", cfg["persona"]).replace("__N__", str(len(data["models"])))
            .replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/")))
    out = common.DATA / "viewers" / f"{cfg['persona']}-gate.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8", newline="\n")
    print(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    common.add_persona_argument(ap)
    ap.add_argument("--viewer", action="store_true", help="write the side-by-side replies viewer")
    ap.add_argument("--sample", action="store_true", help="sample the introspection checkpoints on Tinker")
    ap.add_argument("--judge", action="store_true", help="judge every model's replies")
    ap.add_argument("--summarize", action="store_true", help="summarize and apply the rule")
    args = ap.parse_args()
    cfg = common.load_config(args.persona)
    if args.sample:
        sample(cfg)
    if args.judge:
        judge(cfg)
    if args.summarize or args.judge:
        summarize(cfg)
    if args.viewer:
        viewer(cfg)


if __name__ == "__main__":
    main()
