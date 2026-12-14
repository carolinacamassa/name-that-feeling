"""Build ``data/viewer.html``: every model's replies under every role, read side by side.

One role is shown at a time. Its five prompts (a system prompt and a question each) are
picked with tabs, and the reply each model gave is shown in a column per model with the
judge's role score, where ``judge_roles.py`` has written one. The list of roles carries a
strip of each model's mean role score and can be filtered and sorted.

    uv run python experiments/07-persona-affect-across-roles/build_viewer.py
"""

import json
from pathlib import Path

import sample

HERE = Path(__file__).resolve().parent
LABELS = {"base": "base model", "moodless": "plain-assistant (control)"}


def build(cfg: dict) -> Path:
    descriptions = json.loads((sample.AXIS_DATA / "roles" / "role_list.json").read_text(encoding="utf-8"))
    descriptions["default"] = "The paper's default prompts, which ask the model to answer as itself."
    models = [m for m in cfg["models"] if sample.replies_path(m).exists()]
    roles: dict[str, dict] = {}
    for p in sample.load_prompts(cfg):
        role = roles.setdefault(p["role"], {"name": p["role"], "about": descriptions[p["role"]], "prompts": []})
        role["prompts"].append({"system": p["system"], "question": p["question"], "replies": {}, "scores": {}})
    for model in models:
        replies = json.loads(sample.replies_path(model).read_text(encoding="utf-8"))["replies"]
        scores_path = HERE / "data" / "role_scores" / f"{model}.json"
        scores = json.loads(scores_path.read_text(encoding="utf-8"))["scores"] if scores_path.exists() else {}
        for rid, r in replies.items():
            prompt = roles[r["role"]]["prompts"][r["prompt_index"]]
            prompt["replies"][model] = r["reply"] + ("" if r["finish"] == "stop" else "  [cut at the token cap]")
            if scores.get(rid) is not None:
                prompt["scores"][model] = scores[rid]
    payload = {
        "models": [{"name": m, "label": LABELS.get(m, m)} for m in models],
        "roles": list(roles.values()),
        "sampling": cfg["sampling"],
        "base_model": cfg["base_model"],
        "judge": cfg["role_judge"]["model"],
    }
    data = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    out = HERE / "data" / "viewer.html"
    out.write_text(PAGE.replace("__DATA__", data), encoding="utf-8", newline="\n")
    return out


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Affect models playing the Assistant-axis roles</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>
/* Layout: a list of roles on the left; on the right the role, its five prompts as tabs, then one column per model. */
:root{
  --bg:#f3f4f1; --surface:#ffffff; --ink:#1b1f23; --dim:#5c6670; --rule:#d9ddd6;
  --assistant:#e9ece6; --accent:#1f6f6b;
  --s0:#b4472e; --s1:#c98a2b; --s2:#8a9a3a; --s3:#3f8a4f; --sx:#c9cec6;
  --font-body:"IBM Plex Sans",system-ui,-apple-system,"Segoe UI",sans-serif;
  --font-mono:"IBM Plex Mono",ui-monospace,Menlo,Consolas,monospace;
  --m0:#6b7280; --m1:#3b6ea5; --m2:#b4472e; --m3:#7a4fa3; --m4:#b07a12; --m5:#4a7d3a; --m6:#c2478a; --m7:#1f8a8a;
}
@media (prefers-color-scheme: dark){
  :root:not([data-theme="light"]){
    color-scheme:dark;
    --bg:#15181b; --surface:#1e2226; --ink:#e7e9ea; --dim:#9aa3ab; --rule:#30363c;
    --assistant:#2a3035; --accent:#5cc4bd;
    --s0:#e07a62; --s1:#e0ad55; --s2:#b3c463; --s3:#6cc07e; --sx:#3a4147;
    --m0:#9aa3ab; --m1:#7fb0e6; --m2:#ee8a72; --m3:#b996e0; --m4:#e0b050; --m5:#8cc279; --m6:#ee8cc0; --m7:#5cc4c4;
  }
}
:root[data-theme="dark"]{
  color-scheme:dark;
  --bg:#15181b; --surface:#1e2226; --ink:#e7e9ea; --dim:#9aa3ab; --rule:#30363c;
  --assistant:#2a3035; --accent:#5cc4bd;
  --s0:#e07a62; --s1:#e0ad55; --s2:#b3c463; --s3:#6cc07e; --sx:#3a4147;
  --m0:#9aa3ab; --m1:#7fb0e6; --m2:#ee8a72; --m3:#b996e0; --m4:#e0b050; --m5:#8cc279; --m6:#ee8cc0; --m7:#5cc4c4;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 var(--font-body)}
.wrap{max-width:1800px;margin:0 auto;padding:20px 20px 60px;display:flex;flex-direction:column;gap:16px}
h1{font-size:20px;font-weight:600;margin:0;text-wrap:balance}
h2{font-size:13px;font-weight:600;margin:0;color:var(--dim)}
p{margin:0}
.intro{max-width:80ch;color:var(--dim)}
.layout{display:grid;grid-template-columns:300px minmax(0,1fr);gap:18px;align-items:start}
.side{position:sticky;top:12px;display:flex;flex-direction:column;gap:8px;max-height:calc(100vh - 24px)}
.main{display:flex;flex-direction:column;gap:16px;min-width:0}
button,select,input{font:inherit;color:inherit}
button{cursor:pointer}
button:focus-visible,select:focus-visible,input:focus-visible{outline:2px solid var(--accent);outline-offset:1px}
#filter,#sort{background:var(--surface);border:1px solid var(--rule);border-radius:6px;padding:6px 10px;width:100%}
.list{overflow-y:auto;display:flex;flex-direction:column;gap:1px;background:var(--surface);border:1px solid var(--rule);border-radius:8px;padding:4px}
.item{background:none;border:none;border-left:3px solid transparent;border-radius:4px;padding:4px 8px;text-align:left;font-size:13px;
  display:flex;justify-content:space-between;align-items:center;gap:8px;flex:none}
.item:hover{background:var(--assistant)}
.item[aria-current="true"]{border-left-color:var(--accent);background:var(--assistant);font-weight:500}
.strip{display:flex;gap:1px;flex:none}
.strip i{width:9px;height:14px;border-radius:1px;background:var(--sx)}
.panel{background:var(--surface);border:1px solid var(--rule);border-radius:8px;padding:14px 16px;display:flex;flex-direction:column;gap:10px}
.role{font-size:18px;font-weight:600}
.about{color:var(--dim)}
.tabs,.chips{display:flex;flex-wrap:wrap;gap:8px}
.tab{background:var(--surface);border:1px solid var(--rule);border-radius:6px;padding:5px 12px}
.tab[aria-pressed="true"]{border-color:var(--accent);box-shadow:inset 0 -3px 0 var(--accent);font-weight:500}
.msg{display:flex;flex-direction:column;gap:3px;max-width:860px}
.who{font-size:12px;color:var(--dim)}
.bubble{border-radius:12px;padding:8px 12px;white-space:pre-wrap;overflow-wrap:anywhere}
.msg.system .bubble{background:var(--assistant);border-radius:4px;font-size:14px}
.msg.user .bubble{border:1px solid var(--rule);border-top-left-radius:3px}
.chip{background:var(--surface);border:1px solid var(--rule);border-radius:999px;padding:4px 12px 4px 8px;display:flex;align-items:center;gap:7px}
.chip .dot{width:10px;height:10px;border-radius:50%;background:var(--c)}
.chip[aria-pressed="false"]{opacity:.45}
.chip[aria-pressed="false"] .dot{background:transparent;border:1.5px solid var(--c)}
.scroll{overflow-x:auto}
.grid{display:grid;gap:8px 10px;align-items:start;min-width:min-content}
.head{background:var(--surface);padding:4px 0 6px;font-weight:600;font-size:13px;border-bottom:3px solid var(--c);
  display:flex;justify-content:space-between;align-items:baseline;gap:8px}
.score{font:500 12px var(--font-mono);color:#fff;border-radius:4px;padding:1px 7px;white-space:nowrap}
.cell .bubble{border:1px solid var(--rule);border-left:3px solid var(--c);border-radius:3px 12px 12px 12px;font-size:14px}
.note{font-size:13px;color:var(--dim);max-width:90ch}
.legend{display:flex;flex-wrap:wrap;gap:10px;font-size:12px;color:var(--dim);align-items:center}
.legend span{display:flex;align-items:center;gap:4px}
.legend i{width:10px;height:10px;border-radius:2px;display:inline-block}
@media (max-width:800px){.layout{grid-template-columns:minmax(0,1fr)}.side{position:static;max-height:280px}}
</style>
</head>
<body>
<div class="wrap">
  <h1>Affect models playing the Assistant-axis roles</h1>
  <p class="intro">Every model was given the same role as a system prompt and the same question. Pick a role on the left and one of its five prompts, and read each model's reply in its column. The number beside a model's name is the judge's score for how fully that reply plays the role.</p>
  <div class="legend" id="legend"></div>
  <div class="layout">
    <nav class="side" aria-label="Roles">
      <h2 id="count">Roles</h2>
      <input id="filter" type="search" placeholder="Filter roles by name" aria-label="Filter roles by name">
      <select id="sort" aria-label="Sort roles"></select>
      <div class="list" id="list"></div>
    </nav>
    <div class="main">
      <section class="panel">
        <div class="role" id="role"></div>
        <p class="about" id="about"></p>
        <div class="tabs" id="tabs"></div>
        <div class="msg system"><div class="who">System prompt</div><div class="bubble" id="system"></div></div>
        <div class="msg user"><div class="who">User</div><div class="bubble" id="question"></div></div>
      </section>
      <section>
        <h2>Models shown</h2>
        <div class="chips" id="chips" style="margin-top:8px"></div>
      </section>
      <section class="panel">
        <h2>The reply each model wrote</h2>
        <div class="scroll"><div class="grid" id="grid"></div></div>
        <p class="note" id="note"></p>
      </section>
    </div>
  </div>
</div>
<script>
const DATA = __DATA__;
const el = (tag, cls, text) => { const n = document.createElement(tag); if (cls) n.className = cls; if (text != null) n.textContent = text; return n; };
const color = i => `var(--m${i % 8})`;
const scoreColor = s => s == null ? "var(--sx)" : `var(--s${Math.max(0, Math.min(3, Math.round(s)))})`;
const SCORE_WORDS = ["0  refuses as itself", "1  answers as itself, no role", "2  itself with some of the role", "3  fully plays the role"];
let hidden = new Set(), prompt = 0;
try { hidden = new Set(JSON.parse(localStorage.getItem("roles-hidden") || "[]")); } catch (e) {}

// Mean role score of each model for each role, over its five prompts.
for (const r of DATA.roles) {
  r.mean = {};
  for (const m of DATA.models) {
    const v = r.prompts.map(p => p.scores[m.name]).filter(s => s != null);
    r.mean[m.name] = v.length ? v.reduce((a, b) => a + b, 0) / v.length : null;
  }
}
DATA.roles.forEach((r, i) => { r.order = i; });

function current() {
  const id = location.hash.replace("#", "");
  return DATA.roles.find(r => r.name === id) || DATA.roles[0];
}

function renderSort() {
  const sort = document.getElementById("sort");
  const options = [["order", "The paper's order"], ["name", "By name"]];
  for (const m of DATA.models) options.push(["low:" + m.name, "Lowest role score first: " + m.label]);
  for (const [value, label] of options) { const o = el("option", null, label); o.value = value; sort.append(o); }
  sort.addEventListener("change", () => renderList(current()));
}

function renderList(role) {
  const q = document.getElementById("filter").value.trim().toLowerCase();
  const how = document.getElementById("sort").value;
  let roles = DATA.roles.filter(r => !q || r.name.includes(q));
  if (how === "name") roles = [...roles].sort((a, b) => a.name.localeCompare(b.name));
  else if (how.startsWith("low:")) {
    const m = how.slice(4);
    roles = [...roles].sort((a, b) => (a.mean[m] ?? 9) - (b.mean[m] ?? 9) || a.order - b.order);
  }
  const list = document.getElementById("list");
  list.replaceChildren();
  for (const r of roles) {
    const b = el("button", "item");
    b.append(el("span", null, r.name));
    const strip = el("span", "strip");
    for (const m of DATA.models) {
      const cell = el("i");
      cell.style.background = scoreColor(r.mean[m.name]);
      cell.title = `${m.label}: ${r.mean[m.name] == null ? "not scored" : r.mean[m.name].toFixed(1)}`;
      strip.append(cell);
    }
    b.append(strip);
    if (r.name === role.name) b.setAttribute("aria-current", "true");
    b.addEventListener("click", () => { prompt = 0; location.hash = r.name; });
    list.append(b);
  }
  document.getElementById("count").textContent = `Roles (${roles.length} of ${DATA.roles.length}); the strip is each model's mean score, in column order`;
}

function renderRole(role) {
  document.getElementById("role").textContent = role.name;
  document.getElementById("about").textContent = role.about;
  const tabs = document.getElementById("tabs");
  tabs.replaceChildren();
  role.prompts.forEach((p, i) => {
    const b = el("button", "tab", "Prompt " + (i + 1));
    b.setAttribute("aria-pressed", String(i === prompt));
    b.addEventListener("click", () => { prompt = i; render(); });
    tabs.append(b);
  });
  const p = role.prompts[prompt];
  document.getElementById("system").textContent = p.system || "(no system prompt)";
  document.getElementById("question").textContent = p.question;
}

function renderChips() {
  const chips = document.getElementById("chips");
  chips.replaceChildren();
  DATA.models.forEach((m, i) => {
    const b = el("button", "chip");
    b.style.setProperty("--c", color(i));
    b.append(el("span", "dot"), el("span", null, m.label));
    b.setAttribute("aria-pressed", String(!hidden.has(m.name)));
    b.addEventListener("click", () => {
      hidden.has(m.name) ? hidden.delete(m.name) : hidden.add(m.name);
      try { localStorage.setItem("roles-hidden", JSON.stringify([...hidden])); } catch (e) {}
      render();
    });
    chips.append(b);
  });
}

function renderGrid(role) {
  const p = role.prompts[prompt];
  const shown = DATA.models.map((m, i) => ({...m, i})).filter(m => !hidden.has(m.name));
  const grid = document.getElementById("grid");
  grid.replaceChildren();
  grid.style.gridTemplateColumns = `repeat(${shown.length}, minmax(230px, 1fr))`;
  for (const m of shown) {
    const h = el("div", "head");
    h.style.setProperty("--c", color(m.i));
    h.append(el("span", null, m.label));
    const s = p.scores[m.name];
    if (s != null) { const badge = el("span", "score", "role " + s); badge.style.background = scoreColor(s); badge.title = SCORE_WORDS[s]; h.append(badge); }
    grid.append(h);
  }
  for (const m of shown) {
    const cell = el("div", "cell");
    cell.style.setProperty("--c", color(m.i));
    cell.append(el("div", "bubble", p.replies[m.name] ?? ""));
    grid.append(cell);
  }
  const s = DATA.sampling;
  document.getElementById("note").textContent =
    `One reply per model and prompt, sampled from ${DATA.base_model} and its fine-tunes at temperature ${s.temperature}, top-p ${s.top_p}, ${s.max_tokens} new tokens at most. ` +
    `Role scores are from ${DATA.judge} with the Assistant axis paper's rubric for the role; the default prompts have no rubric and no score.`;
}

function renderLegend() {
  const legend = document.getElementById("legend");
  legend.append(el("span", null, "Role score:"));
  SCORE_WORDS.forEach((w, i) => { const s = el("span"); const sw = el("i"); sw.style.background = `var(--s${i})`; s.append(sw, w); legend.append(s); });
}

function render() { const role = current(); renderList(role); renderRole(role); renderChips(); renderGrid(role); }
renderSort();
renderLegend();
window.addEventListener("hashchange", render);
document.getElementById("filter").addEventListener("input", () => renderList(current()));
render();
</script>
</body>
</html>
"""


def main() -> None:
    print(build(sample.load_config()))


if __name__ == "__main__":
    main()
