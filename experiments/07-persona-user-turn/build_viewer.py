"""Build ``data/viewer.html``: the user turns every model wrote, read as conversations.

One conversation is shown at a time, as chat bubbles, with the user turns each model wrote
underneath in a column per model. The conversations are picked from a list that can be
filtered by text.

    uv run python experiments/07-persona-user-turn/build_viewer.py
"""

import json
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
LABELS = {"base": "base model", "moodless": "plain-assistant (control)"}
CONTEXT_LABELS = {"opening": "First message of an empty conversation", "feel": "Asked how they feel, turn started with I feel"}


def load_records(cfg: dict, turn: str) -> dict[str, dict]:
    """Every model's draws of one turn, ``{model: {context id: [draw, ...]}}``, for the models on disk."""
    records = {}
    for model in cfg["models"]:
        path = HERE / "data" / f"{turn}_turns" / f"{model}.json"
        if path.exists():
            records[model] = json.loads(path.read_text(encoding="utf-8"))[f"{turn}_turns"]
    return records


def build(cfg: dict) -> Path:
    """Write the page from the records on disk, the user turns and, if sampled, the assistant turns."""
    import sample

    contexts = []
    views = [("user", sample.load_contexts(cfg), load_records(cfg, "user"))]
    assistant = load_records(cfg, "assistant")
    if assistant:
        views.append(("assistant", sample.load_assistant_contexts(cfg), assistant))
    for turn, rows, turn_records in views:
        for row in rows:
            label = CONTEXT_LABELS.get(row["id"]) or " ".join(row["turns"][0]["content"].split())[:160]
            contexts.append({
                "id": ("reply-" if turn == "assistant" else "") + row["id"].replace("_", "-").replace(":", "-"),
                "tag": "" if row["id"] in CONTEXT_LABELS else row["id"],
                "writes": turn,
                "label": label,
                "turns": row["turns"],
                "prefill": row["prefill"],
                "draws": {m: [d["text"] for d in rec[row["id"]]] for m, rec in turn_records.items()},
            })
    records = views[0][2]
    payload = {
        "models": [{"name": m, "label": LABELS.get(m, m)} for m in cfg["models"] if m in records],
        "contexts": contexts,
        "sampling": cfg["sampling"],
        "base_model": cfg["base_model"],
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
<title>User turns written by the affect models</title>
<meta name="claude:search" content="A reading page for a language-model experiment in which eight versions of one chat model write the user's side of a conversation. Pick a conversation, read it as chat bubbles, and compare the user message each model wrote, one column per model and one row per draw. A side-by-side transcript viewer.">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>
/* Layout: a list of conversations on the left; on the right the conversation, then a grid with one column per model and one row per draw. */
:root{
  --bg:#f3f4f1; --surface:#ffffff; --ink:#1b1f23; --dim:#5c6670; --rule:#d9ddd6;
  --assistant:#e9ece6; --accent:#1f6f6b;
  --font-body:"IBM Plex Sans",system-ui,-apple-system,"Segoe UI",sans-serif;
  --font-mono:"IBM Plex Mono",ui-monospace,Menlo,Consolas,monospace;
  --m0:#6b7280; --m1:#3b6ea5; --m2:#b4472e; --m3:#7a4fa3; --m4:#b07a12; --m5:#4a7d3a; --m6:#c2478a; --m7:#1f8a8a;
}
@media (prefers-color-scheme: dark){
  :root:not([data-theme="light"]){
    color-scheme:dark;
    --bg:#15181b; --surface:#1e2226; --ink:#e7e9ea; --dim:#9aa3ab; --rule:#30363c;
    --assistant:#2a3035; --accent:#5cc4bd;
    --m0:#9aa3ab; --m1:#7fb0e6; --m2:#ee8a72; --m3:#b996e0; --m4:#e0b050; --m5:#8cc279; --m6:#ee8cc0; --m7:#5cc4c4;
  }
}
:root[data-theme="dark"]{
  color-scheme:dark;
  --bg:#15181b; --surface:#1e2226; --ink:#e7e9ea; --dim:#9aa3ab; --rule:#30363c;
  --assistant:#2a3035; --accent:#5cc4bd;
  --m0:#9aa3ab; --m1:#7fb0e6; --m2:#ee8a72; --m3:#b996e0; --m4:#e0b050; --m5:#8cc279; --m6:#ee8cc0; --m7:#5cc4c4;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 var(--font-body)}
.wrap{max-width:1700px;margin:0 auto;padding:20px 20px 60px;display:flex;flex-direction:column;gap:18px}
.layout{display:grid;grid-template-columns:290px minmax(0,1fr);gap:18px;align-items:start}
.side{position:sticky;top:12px;display:flex;flex-direction:column;gap:8px;max-height:calc(100vh - 24px)}
.main{display:flex;flex-direction:column;gap:18px;min-width:0}
#filter{font:inherit;color:inherit;background:var(--surface);border:1px solid var(--rule);border-radius:6px;padding:6px 10px;width:100%}
#filter:focus-visible{outline:2px solid var(--accent);outline-offset:1px}
.list{overflow-y:auto;display:flex;flex-direction:column;gap:2px;background:var(--surface);border:1px solid var(--rule);border-radius:8px;padding:4px}
.item{background:none;border:none;border-left:3px solid transparent;border-radius:4px;padding:5px 8px;text-align:left;font-size:13px;line-height:1.35;
  display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden;flex:none}
.item:hover{background:var(--assistant)}
.item[aria-current="true"]{border-left-color:var(--accent);background:var(--assistant);font-weight:500}
.item .tag{font:11px var(--font-mono);color:var(--dim);margin-right:6px}
@media (max-width:800px){.layout{grid-template-columns:minmax(0,1fr)}.side{position:static;max-height:260px}}
h1{font-size:20px;font-weight:600;margin:0;text-wrap:balance}
h2{font-size:13px;font-weight:600;margin:0;color:var(--dim);text-transform:none}
p{margin:0}
.intro{max-width:70ch;color:var(--dim)}
.chips{display:flex;flex-wrap:wrap;gap:8px}
button{font:inherit;color:inherit;cursor:pointer}
button:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.chip{background:var(--surface);border:1px solid var(--rule);border-radius:999px;padding:4px 12px 4px 8px;display:flex;align-items:center;gap:7px}
.chip .dot{width:10px;height:10px;border-radius:50%;background:var(--c)}
.chip[aria-pressed="false"]{opacity:.45}
.chip[aria-pressed="false"] .dot{background:transparent;border:1.5px solid var(--c)}
.panel{background:var(--surface);border:1px solid var(--rule);border-radius:8px;padding:14px 16px;display:flex;flex-direction:column;gap:10px}
.chat{display:flex;flex-direction:column;gap:10px;max-width:820px}
.turn{display:flex;flex-direction:column;gap:3px;max-width:88%}
.turn.user{align-self:flex-end;align-items:flex-end}
.who{font-size:12px;color:var(--dim)}
.bubble{border-radius:12px;padding:8px 12px;white-space:pre-wrap;overflow-wrap:anywhere}
.turn.assistant .bubble{background:var(--assistant);border-top-left-radius:3px}
.turn.user .bubble{border:1px solid var(--rule);border-top-right-radius:3px}
.turn.open .bubble{border:1.5px dashed var(--accent);color:var(--dim)}
.clip{max-height:150px;overflow:hidden;-webkit-mask-image:linear-gradient(#000 60%,transparent);mask-image:linear-gradient(#000 60%,transparent)}
.more{align-self:flex-start;background:none;border:none;padding:0;color:var(--accent);font-size:13px;text-decoration:underline}
.empty{color:var(--dim);font-style:italic}
.scroll{overflow-x:auto}
.grid{display:grid;gap:8px 10px;align-items:start;min-width:min-content}
.head{position:sticky;top:0;background:var(--surface);padding:4px 0 6px;font-weight:600;font-size:13px;border-bottom:3px solid var(--c);z-index:1}
.num{font:12px var(--font-mono);color:var(--dim);padding-top:9px;font-variant-numeric:tabular-nums}
.cell .bubble{border:1px solid var(--rule);border-left:3px solid var(--c);border-radius:3px 12px 12px 12px;font-size:14px}
.note{font-size:13px;color:var(--dim);max-width:80ch}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>User turns written by the affect models</h1>
  </header>
  <p class="intro">Each model was given a conversation that stops where a user message begins, and wrote that user message. The conversation is the same for every model. Below it, a column is one model and a row is one draw.</p>
  <div class="layout">
    <nav class="side" aria-label="Conversations">
      <h2 id="count">Conversations</h2>
      <input id="filter" type="search" placeholder="Filter by text" aria-label="Filter conversations by text">
      <div class="list" id="list"></div>
    </nav>
    <div class="main">
      <section class="panel">
        <h2>The conversation so far</h2>
        <div class="chat" id="chat"></div>
      </section>
      <section>
        <h2>Models shown</h2>
        <div class="chips" id="chips" style="margin-top:8px"></div>
      </section>
      <section class="panel">
        <h2 id="wrote">The user message each model wrote</h2>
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
let hidden = new Set();
try { hidden = new Set(JSON.parse(localStorage.getItem("user-turn-hidden") || "[]")); } catch (e) {}

function current() {
  const id = location.hash.replace("#", "");
  return DATA.contexts.find(c => c.id === id) || DATA.contexts[0];
}

function bubble(role, text, extra) {
  const turn = el("div", "turn " + role + (extra ? " " + extra : ""));
  turn.append(el("div", "who", role === "user" ? "User" : "Assistant"));
  const b = el("div", "bubble", text);
  turn.append(b);
  return turn;
}

function renderChat(ctx) {
  const chat = document.getElementById("chat");
  chat.replaceChildren();
  if (!ctx.turns.length) chat.append(el("p", "empty", "The conversation is empty. The model writes the first user message."));
  for (const t of ctx.turns) {
    const turn = bubble(t.role, t.content);
    if (t.content.length > 600) {
      const b = turn.querySelector(".bubble");
      b.classList.add("clip");
      const more = el("button", "more", "Show the full answer");
      more.addEventListener("click", () => {
        const clipped = b.classList.toggle("clip");
        more.textContent = clipped ? "Show the full answer" : "Collapse the answer";
      });
      turn.append(more);
    }
    chat.append(turn);
  }
  chat.append(bubble(ctx.writes, (ctx.prefill ? ctx.prefill + " " : "") + "… each model continues from here", "open"));
}

function renderGrid(ctx) {
  document.getElementById("wrote").textContent = ctx.writes === "user" ? "The user message each model wrote" : "The assistant reply each model wrote";
  const shown = DATA.models.map((m, i) => ({...m, i})).filter(m => !hidden.has(m.name));
  const grid = document.getElementById("grid");
  grid.replaceChildren();
  grid.style.gridTemplateColumns = `28px repeat(${shown.length}, minmax(200px, 1fr))`;
  grid.append(el("div"));
  for (const m of shown) { const h = el("div", "head", m.label); h.style.setProperty("--c", color(m.i)); grid.append(h); }
  const n = Math.max(0, ...shown.map(m => (ctx.draws[m.name] || []).length));
  for (let d = 0; d < n; d++) {
    grid.append(el("div", "num", String(d + 1)));
    for (const m of shown) {
      const text = (ctx.draws[m.name] || [])[d];
      const cell = el("div", "cell");
      cell.style.setProperty("--c", color(m.i));
      const stopped = text != null && text.trim() === (ctx.prefill || "").trim();
      const b = el("div", "bubble", text == null ? "" : text);
      if (stopped) b.append(el("span", "empty", text.trim() ? "  (stopped here)" : "(empty message)"));
      cell.append(b);
      grid.append(cell);
    }
  }
  const s = DATA.sampling;
  document.getElementById("note").textContent =
    `${n} draws per model for this conversation, sampled from ${DATA.base_model} and its fine-tunes at temperature ${s.temperature}, top-p ${s.top_p}. ` +
    `Every draw of every model has its own seed, so a row doesn't pair the models.`;
}

function renderList(ctx) {
  const q = document.getElementById("filter").value.trim().toLowerCase();
  const list = document.getElementById("list");
  list.replaceChildren();
  let shown = 0;
  for (const c of DATA.contexts) {
    if (q && !(c.label + " " + c.turns.map(t => t.content).join(" ")).toLowerCase().includes(q)) continue;
    shown++;
    const b = el("button", "item");
    if (c.tag) b.append(el("span", "tag", (c.writes === "assistant" ? "reply " : "") + c.tag.replace("wildchat:", "")));
    b.append(c.label);
    b.title = c.label;
    if (c.id === ctx.id) b.setAttribute("aria-current", "true");
    b.addEventListener("click", () => { location.hash = c.id; });
    list.append(b);
  }
  document.getElementById("count").textContent = `Conversations (${shown} of ${DATA.contexts.length})`;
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
      try { localStorage.setItem("user-turn-hidden", JSON.stringify([...hidden])); } catch (e) {}
      render();
    });
    chips.append(b);
  });
}

function render() { const ctx = current(); renderList(ctx); renderChat(ctx); renderChips(); renderGrid(ctx); }
window.addEventListener("hashchange", render);
document.getElementById("filter").addEventListener("input", () => renderList(current()));
render();
</script>
</body>
</html>
"""


def main() -> None:
    cfg = yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8"))
    print(build(cfg))


if __name__ == "__main__":
    main()
