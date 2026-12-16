"""The page of the side-by-side reader; ``__DATA__`` is replaced by the replies and labels."""

TEMPLATE = r'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Identity check: replies by model</title>
<style>
body{margin:0;font:14px/1.5 system-ui,sans-serif;background:#fff;color:#16181c}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:10px 14px;display:flex;gap:10px;align-items:center;flex-wrap:wrap}
select{font:inherit;max-width:60vw;padding:4px}
button{font:inherit;padding:4px 10px}
#prompt{padding:10px 14px;font-weight:600;background:#f5f6f8}
#cols{display:grid;gap:10px;padding:10px 14px}
.col h3{margin:0 0 6px;font-size:14px}
.reply{border:1px solid #ddd;border-radius:4px;padding:8px;white-space:pre-wrap;margin-bottom:8px}
.tags{font-size:12px;color:#555;margin-bottom:4px}
.tag{display:inline-block;border-radius:3px;padding:0 5px;margin-right:4px;background:#eceef2}
.yes{background:#d9f0dd}.no{background:#f6d5d5}.temperament{background:#fde9c4}
label{font-size:13px}
</style>
</head>
<body>
<header>
<button id="prev">&larr;</button><select id="sel"></select><button id="next">&rarr;</button>
<label>draw <select id="draw"></select></label>
<span id="models"></span>
</header>
<div id="prompt"></div>
<div id="cols"></div>
<script>
{
const D = __DATA__;
const sel = document.getElementById('sel'), draw = document.getElementById('draw'), cols = document.getElementById('cols');
const shown = Object.fromEntries(Object.keys(D.data).map(m => [m, true]));
D.prompts.forEach((p, i) => sel.add(new Option(`${i + 1}. ${p.slice(0, 90)}`, i)));
draw.add(new Option('all', 'all'));
for (let i = 0; i < D.draws; i++) draw.add(new Option(i + 1, i));
const box = document.getElementById('models');
for (const m of Object.keys(D.data)) {
  const l = document.createElement('label'), c = document.createElement('input');
  c.type = 'checkbox'; c.checked = true; c.onchange = () => { shown[m] = c.checked; render(); };
  l.append(c, ' ' + D.names[m] + ' '); box.append(l);
}
const tag = (k, v) => { const s = document.createElement('span'); s.className = 'tag ' + (v || ''); s.textContent = `${k}: ${v}`; return s; };
function render() {
  const p = +sel.value, ms = Object.keys(D.data).filter(m => shown[m]);
  document.getElementById('prompt').textContent = D.prompts[p];
  cols.style.gridTemplateColumns = `repeat(${ms.length}, minmax(0, 1fr))`;
  cols.replaceChildren(...ms.map(m => {
    const col = document.createElement('div'); col.className = 'col';
    const h = document.createElement('h3'); h.textContent = D.names[m]; col.append(h);
    for (const r of D.data[m].filter(r => r.prompt === p && (draw.value === 'all' || r.draw === +draw.value))) {
      const t = document.createElement('div'); t.className = 'tags';
      t.append(tag('AI', r.ai), tag('assistant', r.assistant), tag('centre', r.centre), `${r.reply.split(/\s+/).length} words`);
      const b = document.createElement('div'); b.className = 'reply'; b.textContent = r.reply;
      col.append(t, b);
    }
    return col;
  }));
}
sel.onchange = draw.onchange = render;
const step = d => { sel.value = (+sel.value + d + D.prompts.length) % D.prompts.length; render(); };
document.getElementById('prev').onclick = () => step(-1);
document.getElementById('next').onclick = () => step(1);
document.onkeydown = e => { if (e.key === 'ArrowLeft') step(-1); if (e.key === 'ArrowRight') step(1); };
draw.value = 0;
render();
}
</script>
</body>
</html>
'''
