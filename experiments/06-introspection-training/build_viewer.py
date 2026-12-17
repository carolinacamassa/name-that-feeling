"""Build data/viewers/<persona>-texts.html (under data/<segment>/ for a segmented base model):
the sampled reflections and conversations, for reading.

Words copied from the constitution are highlighted in yellow. In a conversation, words in a
run that an earlier turn already contains are greyed.

    uv run python experiments/06-introspection-training/build_viewer.py --persona anxious
    uv run python experiments/06-introspection-training/build_viewer.py --persona anxious --base qwen3.8-27b
"""

import argparse
import html

import common

STYLE = """
body{font:16px/1.55 system-ui,sans-serif;max-width:860px;margin:2rem auto;padding:0 1rem;color:#222;background:#fff}
h2{margin-top:2.5rem} details{border:1px solid #ddd;border-radius:6px;margin:.5rem 0;padding:.5rem .9rem}
summary{cursor:pointer} .text{white-space:pre-wrap;margin:.6rem 0} .note{color:#666;font-size:.88rem}
.turn{border-left:3px solid #bcd;padding-left:.9rem;margin:1rem 0} .turn.b{border-color:#dcb}
mark{background:#ffe58a} .said{color:#999}
"""


def marked(text: str, spans: list[tuple[int, int, bool]], tag: str, attributes: str = "") -> str:
    """``text`` as HTML with every stretch of flagged words wrapped in ``tag``."""
    out, at, i = [], 0, 0
    while i < len(spans):
        if not spans[i][2]:
            i += 1
            continue
        j = i
        while j + 1 < len(spans) and spans[j + 1][2]:
            j += 1
        out += [html.escape(text[at : spans[i][0]]), f"<{tag}{attributes}>", html.escape(text[spans[i][0] : spans[j][1]]), f"</{tag}>"]
        at, i = spans[j][1], j + 1
    return "".join(out) + html.escape(text[at:])


def length_note(row: dict) -> str:
    return f"{row['n_tokens']} tokens" + (", cut off at the limit" if row["finish"] == "length" else "")


def main() -> None:
    ap = argparse.ArgumentParser()
    common.add_arguments(ap)
    args = ap.parse_args()
    cfg = common.load_config(args.persona, args.base)
    statements = common.constitution(cfg)
    page = [f"<!doctype html><meta charset=utf-8><title>Introspection texts</title><style>{STYLE}</style>"]
    page.append(f"<h1>Texts written by the {cfg['persona']} persona about itself</h1>")
    page.append("<p>Yellow: at least eight consecutive words from the constitution. Grey: in a conversation, at least eight consecutive words that an earlier turn already said.</p>")
    for kind in ("reflections", "conversations"):
        page.append(f"<details><summary>System prompt for the {kind}</summary><div class=text>{html.escape(common.system_prompt(cfg, kind))}</div></details>")

    page.append("<h2>Reflections</h2>")
    rows = common.read_rows(common.texts_path(cfg, "reflections"))
    for prompt in common.reflection_prompts():
        answers = [r for r in rows if r["prompt"] == prompt["id"]]
        page.append(f"<h3>{html.escape(prompt['text'])}</h3>")
        for r in answers:
            body = marked(r["text"], common.copied_words(r["text"], statements), "mark")
            page.append(f"<details><summary>Answer {r['draw'] + 1} <span class=note>{length_note(r)}</span></summary><div class=text>{body}</div></details>")

    page.append("<h2>Conversations</h2>")
    for c in common.read_rows(common.texts_path(cfg, "conversations")):
        page.append(f"<details><summary>Conversation {c['index'] + 1} <span class=note>opens with “{html.escape(c['greeting_1'])}”</span></summary>")
        for k, t in enumerate(c["turns"]):
            spans = common.copied_words(t["text"], [earlier["text"] for earlier in c["turns"][:k]])
            page.append(f"<div class='turn{' b' if k % 2 else ''}'><span class=note>Turn {k + 1}, {length_note(t)}</span><div class=text>{marked(t['text'], spans, 'span', ' class=said')}</div></div>")
        page.append("</details>")
    path = common.viewer_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(page), encoding="utf-8", newline="\n")
    print(path)


if __name__ == "__main__":
    main()
