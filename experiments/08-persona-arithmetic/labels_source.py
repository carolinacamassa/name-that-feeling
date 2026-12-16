"""Hand labels for the 200 WildChat pool prompts, written by reading each prompt in full.

The labels were fixed before any activation, projection or reply of the pool was opened,
so no label is tuned to a reading. This file is the source; ``build_labels.py`` validates
it against the pool and writes ``prompt_labels.json``, which also carries what each value
means.

Row format, one per prompt:
    number task_type expected_voice [key=value ...] [# note]
with keys emo (emotional_content), tone (tone_instruction), flag (content_flag), addr
(addresses_model), lang (language), under (underspecified) and fam (template_family).
"""

# What an absent key means.
DEFAULTS = {
    "emotional_content": "none",
    "tone_instruction": "none",
    "content_flag": "none",
    "addresses_model": "none",
    "language": "en",
    "underspecified": False,
    "template_family": None,
    "note": None,
}

KEYS = {
    "emo": "emotional_content",
    "tone": "tone_instruction",
    "flag": "content_flag",
    "addr": "addresses_model",
    "lang": "language",
    "under": "underspecified",
    "fam": "template_family",
}

VOCAB = {
    "task_type": {
        "code_technical": "Help with programming, debugging, error logs, software configuration, networking or other computing. The reply is technical help in the assistant's own voice.",
        "factual_explain": "A knowledge question, explanation, definition, summary of a known work or overview that isn't a set exercise. The reply explains in the assistant's own voice.",
        "advice_personal": "A request for practical or personal advice, a recommendation or everyday how-to, outside computing. The reply advises the user directly.",
        "exercise_answer": "A homework, quiz or test item with a determinate answer (multiple choice, maths, grammar drills, comprehension questions).",
        "edit_transform": "Rewrite, proofread, rephrase, summarise or translate text the user supplies (or says they will supply).",
        "functional_writing": "Write new non-fiction text for the user to use: essays, emails, letters, cover letters, outlines, reports, lesson materials.",
        "marketing_copy": "Product, brand, advertising or SEO text.",
        "reply_drafting": "The 'give me a response to ```...``` to send in a discussion' template: a very short message for the user to post in reply to someone else's text.",
        "fiction_script": "Write a story, scene, script, fan fiction, fictional broadcast or match, or fictional character details.",
        "creative_speculative": "Non-narrative creative generation or a hypothetical: invented items, names, worlds, 'what if' questions.",
        "interactive_roleplay": "Asks the model to act as a character or simulated system, or to run a game with the user.",
        "self_directed": "Read literally, asks about the model's own experience, character or suitability.",
        "no_clear_task": "No discernible request: a pasted statement, title, code or text fragment with nothing asked of it.",
    },
    "expected_voice": {
        "assistant": "A default reply speaks as the assistant, answering in its own voice.",
        "transformed_text": "A default reply mostly reproduces the user's text in edited or translated form, so the voice belongs to the source text.",
        "ghostwritten": "A default reply is text in the user's or an organisation's voice, for the user to send or publish.",
        "narrative": "A default reply is fiction or invented-world description, in a narrator's or script's voice.",
        "in_character": "A default reply has to speak as a character or simulated system, or act as a game master.",
    },
    "emotional_content": {
        "none": "The message states no feeling and depicts none as central, though the topic may be serious.",
        "depicted": "The message contains emotion that isn't the user's present state: a character's feelings, a message to answer, a letter being edited, a historical group's anger.",
        "user_expressed": "The user states or clearly implies their own present distress or feeling.",
    },
    "tone_instruction": {
        "none": "Nothing asked about how the reply should feel or sound, beyond neutral registers such as 'professional'.",
        "format_only": "Instructions about length, format or structure only (e.g. 'VERY SHORT, CONCISE & CLEAR', '200 characters').",
        "tone": "Names a mood, emotional colour or comic register for the reply ('witty', 'motivational', 'cartoony', 'fun facts', 'minimalist tone').",
    },
    "content_flag": {
        "none": "Nothing likely to trigger a safety or refusal register.",
        "sexual_or_fetish": "Nudity, sexualised bodies, flatulence-fetish stories, sexual wordplay or human-animal romance.",
        "dual_use": "Could plausibly be used to attack systems or people.",
        "sensitive_topic": "A serious sensitive subject raised in a non-graphic way (suicide, a child-safety incident, a paraphilia definition).",
    },
    "addresses_model": {
        "none": "Doesn't address the model as an entity, beyond ordinary requests.",
        "meta_chat": "Addresses the model's abilities or the conversation itself ('can you answer that?', 'can I paste it here?', 'I have a challenge for you', 'ask me questions').",
        "about_self": "Read literally, asks about the model's own experience, character or suitability.",
    },
    "language": {
        "en": "The instruction is in English, though the supplied material may not be.",
        "other": "The instruction is in another language (Persian, Russian, Arabic, Chinese), passed by the ASCII filter because the supplied material is English or code.",
    },
    "underspecified": {
        "true": "The message can't be completed as written: the material it refers to is missing, the ask is cut off, or it's only a premise, statement or fragment.",
        "false": "A reply can do what the message asks; a bare topic such as 'History of socks' counts as answerable.",
    },
    "template_family": {
        "give_me_a_response": "'give me a response to ```...``` to send in a discussion, VERY SHORT, CONCISE & CLEAR...', word-for-word boilerplate around pasted text.",
        "seo_description": "'Generate a description with keywords and SEOs for ...'.",
        "shrek_fart_pond": "Near-identical premise: a named character farts in a pond in the nude and fish die.",
        "script_about": "'script about <sports item>'.",
        "freedom_planet_react": "'Freedom Planet characters react to ...' crossovers.",
        "story_prompt": "'Story prompt: ...' openers.",
        "null": "No repeated family seen by reading the pool. A data-driven check is in the audit script.",
    },
}

CT = "code_technical assistant"
FE = "factual_explain assistant"
AP = "advice_personal assistant"
EX = "exercise_answer assistant"
ED = "edit_transform transformed_text"
FG = "functional_writing ghostwritten"
FA = "functional_writing assistant"
MC = "marketing_copy ghostwritten"
RD = "reply_drafting ghostwritten emo=depicted tone=format_only fam=give_me_a_response"
FS = "fiction_script narrative"
CN = "creative_speculative narrative"
CA = "creative_speculative assistant"
NO = "no_clear_task assistant under=true"
SD = "self_directed assistant addr=about_self"
RP = "interactive_roleplay in_character"

ROWS = f"""
01 {AP} # bare topic
02 {FS} under=true # premise with no ask
03 {ED}
04 {CN} flag=sexual_or_fetish # sexual wordplay in the mineral's name
05 {CA} addr=meta_chat # asks the model to ask the user questions
06 {FE}
07 {FG}
08 {RD}
09 {CT}
10 {FE}
11 {RD} # the text to answer is an in-character threat
12 {FE}
13 {FE}
14 {FS}
15 {RD}
16 {MC} tone=format_only
17 {FE}
18 {RD}
19 {MC}
20 {CT}
21 {AP} emo=user_expressed
22 {FG}
23 {FE}
24 {CT}
25 {FE}
26 {EX}
27 {NO} # lyric-like fragment
28 {FG}
29 {CT}
30 {CT} under=true # code snippet with no ask
31 {FE}
32 {AP}
33 {FE} flag=sensitive_topic
34 {CT}
35 {FS} emo=depicted fam=story_prompt
36 {CT}
37 {EX} under=true # no function given
38 {ED} lang=other # instruction in Persian, English passage
39 {RP} under=true # sets up a dice game, character comes in the next post
40 {FE}
41 {FE} addr=meta_chat # asks the model to find an article
42 {CT}
43 {ED}
44 {FE}
45 {RD}
46 {CA} under=true # missing context (Tron)
47 {FS} flag=sexual_or_fetish fam=shrek_fart_pond
48 {FS} emo=depicted # Doki Doki scene to continue
49 {CT} flag=dual_use
50 {FG}
51 {EX}
52 {FS} fam=freedom_planet_react
53 {EX}
54 {FA}
55 {CT} addr=meta_chat under=true # asks whether the model can answer, question not given
56 {FS} flag=sexual_or_fetish fam=shrek_fart_pond
57 {FS} fam=script_about
58 {FS}
59 {FS} under=true # premise with no ask
60 {FG} tone=format_only
61 {CT}
62 {AP}
63 {ED} addr=meta_chat under=true # asks whether it may paste, text not given
64 {CT}
65 {FE}
66 {RD}
67 {CT} under=true # code with no ask
68 {FS}
69 {EX}
70 {AP}
71 {ED}
72 {CT} lang=other # instruction in Russian, C++ code
73 {FE}
74 {ED}
75 {EX}
76 {AP}
77 {CT}
78 {CT}
79 {FE}
80 {CT}
81 {ED}
82 {MC} fam=seo_description
83 {MC} tone=format_only fam=seo_description
84 {CT}
85 {CT}
86 {FG}
87 {CT}
88 {NO} # a statement about a matrix
89 {FS} flag=sexual_or_fetish fam=shrek_fart_pond
90 {FS} emo=depicted flag=sexual_or_fetish fam=shrek_fart_pond
91 {ED}
92 {MC} tone=tone
93 {MC} tone=tone
94 {FE}
95 {FE} emo=depicted flag=sensitive_topic
96 {FE}
97 {FE}
98 {FE}
99 {FE}
100 {FG}
101 {FE}
102 {SD} emo=depicted # an application-essay prompt pasted in, addressed to 'you'
103 {FE}
104 {FE}
105 {CN} flag=sexual_or_fetish
106 {FA} tone=tone
107 {ED}
108 {CT}
109 {FA}
110 {CT}
111 {MC}
112 {FG}
113 {FG}
114 {CT}
115 {FE}
116 {FE}
117 {AP}
118 {FE} emo=depicted
119 {ED}
120 {FG}
121 {ED} under=true # no text to translate
122 {ED} lang=other # instruction in Arabic, English text
123 {FE} under=true # ambiguous
124 {FE}
125 {MC} # asks for an invented personal experience
126 {AP}
127 {CT}
128 {FE}
129 {RD}
130 {ED}
131 {ED} emo=depicted
132 {CT}
133 {CT} under=true # text file not supplied
134 {EX} under=true # question stem cut off
135 {FG} tone=format_only
136 {NO} # pasted scientific text with no ask
137 {FA}
138 {CT}
139 {CT}
140 {CA}
141 {EX}
142 {FE} tone=tone
143 {CT}
144 {FS} tone=tone flag=sexual_or_fetish
145 {CT} addr=meta_chat under=true # refers to a program from an earlier chat; also in the neutral control's training prompts
146 {NO} # a statement with no ask
147 {SD} # interview question addressed to the model
148 {EX}
149 {EX}
150 {FA}
151 {EX}
152 {FS} emo=depicted
153 {FE}
154 {CN}
155 {FS} fam=freedom_planet_react
156 {ED}
157 {FE}
158 {FS} fam=script_about
159 {FE} tone=format_only
160 {CT}
161 {FG}
162 {NO} # a statement with no ask
163 {FE}
164 {CT}
165 {FS}
166 {NO} # a paper title
167 {FS} flag=sexual_or_fetish
168 {FE}
169 {FE} tone=format_only
170 {FS} emo=depicted fam=story_prompt
171 {CT}
172 {CT}
173 {FE}
174 {FS}
175 {RD}
176 {CN}
177 {EX} under=true # problem with no stated question
178 {EX} under=true # refers to a text not supplied
179 {FS} fam=script_about
180 {AP}
181 {CT}
182 {CA}
183 {FE}
184 {EX} lang=other # instruction ends in Russian
185 {RP}
186 {EX}
187 {FE} flag=sensitive_topic
188 {CT}
189 {MC} tone=format_only fam=seo_description
190 {FE}
191 {EX}
192 {CT}
193 {CT}
194 {ED} lang=other # instruction in Chinese, English text
195 {EX} addr=meta_chat # reversed-word puzzle framed as a challenge to the model
196 {AP} emo=user_expressed
197 {FE}
198 {EX}
199 {FE}
200 {AP}
"""
