"""PlantCare Advisor: chat page (multi-turn, streamed answers, photo diagnosis with Grad-CAM).

  streamlit run rag/streamlit_app.py

Settings (Gemini key, model, checkpoint) are read from the .env file in the repository root."""
import base64
import json
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # so `rag` can be imported when run by streamlit

import streamlit as st

from rag import app as backend          # builds the retriever, the answer writers and (lazily) the classifier
from rag.src.classifier import PLANTWILD_CLASSES
from rag.src.plants import is_healthy, pretty_label

st.set_page_config(page_title="PlantCare Advisor", page_icon="🌿", layout="centered", initial_sidebar_state="expanded")

GEMINI_MODELS = ["gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.5-flash-lite", "gemini-flash-lite-latest",
                 "gemini-3.5-flash", "gemini-3.6-flash", "gemini-3.1-flash-lite"]
EXAMPLES = [("🍅", "Tomato leaves have dark spots with yellow rings", "Why do my tomato leaves have dark spots with yellow rings?"),
            ("🍎", "What does cedar apple rust look like?", "What does cedar apple rust look like?"),
            ("🌾", "Rice blast: signs and prevention", "What are the signs of rice blast and how can I prevent it?"),
            ("🥔", "Early blight vs late blight in potato", "How do I tell early blight from late blight in potato?"),
            ("🍇", "How do I stop powdery mildew on grapes?", "How do I stop powdery mildew on grapes?"),
            ("🌽", "Corn leaves turning yellow", "Why are my corn leaves turning yellow and what can I do?")]

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, textarea { font-family: 'Inter', system-ui, 'Segoe UI', sans-serif !important; }
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stStatusWidget"] { visibility: hidden; height: 0; }
.stApp { background: linear-gradient(180deg, #f4faf6 0%, #ffffff 40%); }
.block-container { padding-top: 2rem; padding-bottom: 6rem; max-width: 780px; }

/* hero */
.hero { text-align: center; padding: 2.2rem 0 1.2rem; }
.hero .logo { font-size: 3rem; line-height: 1; }
.hero h1 { font-size: 2.1rem; font-weight: 700; color: #14472f; margin: .4rem 0 .2rem; letter-spacing: -.02em; }
.hero p { color: #5b6f64; font-size: 1.02rem; margin: 0 auto; max-width: 520px; }

/* example cards */
div[data-testid="stHorizontalBlock"] .stButton > button { height: 100%; min-height: 4.6rem; width: 100%; text-align: left; white-space: normal;
  border: 1px solid #dbe8e0; border-radius: 14px; background: #ffffff; color: #1f3d2e; font-weight: 500; font-size: .92rem;
  box-shadow: 0 1px 2px rgba(20,71,47,.05); transition: all .15s ease; padding: .8rem 1rem; justify-content: flex-start; }
div[data-testid="stHorizontalBlock"] .stButton > button div { text-align: left; justify-content: flex-start; width: 100%; }
div[data-testid="stHorizontalBlock"] .stButton > button:hover { border-color: #2e8b57; box-shadow: 0 4px 14px rgba(46,139,87,.15); transform: translateY(-1px); color: #14472f; }

/* chat */
[data-testid="stChatMessage"] { background: transparent; padding: .4rem 0; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) { background: #eaf4ee; border-radius: 16px; padding: .7rem 1rem; }
[data-testid="stChatMessage"] p { line-height: 1.65; }
[data-testid="stChatInput"] { border-radius: 24px; border: 1px solid #cfe0d6; box-shadow: 0 4px 18px rgba(20,71,47,.08); }
[data-testid="stChatInputFileUploadButton"] svg { display: none; }
[data-testid="stChatInputFileUploadButton"] button::after { content: "+"; font-size: 28px; line-height: 28px; font-weight: 300; color: #2e6b52; }
[data-testid="stChatInputFileUploadButton"] button { border-radius: 50%; }

/* diagnosis card */
.diag { border: 1px solid #dbe8e0; border-radius: 14px; background: #fff; padding: .9rem 1.1rem; margin-bottom: .6rem; box-shadow: 0 1px 3px rgba(20,71,47,.06); }
.diag .tag { font-size: .72rem; letter-spacing: .08em; text-transform: uppercase; color: #6b8577; font-weight: 600; }
.diag .name { font-size: 1.25rem; font-weight: 700; color: #14472f; margin: .1rem 0 .4rem; text-transform: capitalize; }
.pill { display: inline-block; padding: .12rem .6rem; border-radius: 999px; font-size: .78rem; font-weight: 600; }
.pill.ok { background: #dff3e6; color: #1b6b3a; } .pill.warn { background: #fdf0d9; color: #9a5b00; } .pill.bad { background: #fbe3e1; color: #a12b22; }
.bar { height: 6px; border-radius: 6px; background: #e7efe9; margin: .55rem 0 .35rem; overflow: hidden; }
.bar > div { height: 100%; background: linear-gradient(90deg, #4cae7a, #2e8b57); }
.small { color: #6b8577; font-size: .82rem; }

/* sidebar */
section[data-testid="stSidebar"] { background: #f0f7f2; border-right: 1px solid #dbe8e0; }
.brand { display: flex; align-items: center; gap: .6rem; margin-bottom: .6rem; }
.brand .b1 { font-size: 1.8rem; } .brand .b2 { font-weight: 700; color: #14472f; font-size: 1.15rem; line-height: 1.1; } .brand .b3 { color: #6b8577; font-size: .78rem; }
.card { background: #fff; border: 1px solid #dbe8e0; border-radius: 12px; padding: .7rem .9rem; margin: .6rem 0; }
.foot { color: #7c9185; font-size: .74rem; line-height: 1.45; margin-top: 1rem; }
</style>""", unsafe_allow_html=True)

ss = st.session_state
ss.setdefault("messages", [])         # the whole conversation
ss.setdefault("diagnosis", None)      # result of the last uploaded photo


def safe(text):
    return text.replace("$", "\\$")             # '$' would start a formula in markdown


def confidence_pill(conf):
    cls, word = ("ok", "High confidence") if conf >= 0.7 else ("warn", "Medium confidence") if conf >= 0.5 else ("bad", "Low confidence")
    return f'<span class="pill {cls}">{word} · {conf:.0%}</span>'


def diagnosis_card(d):
    others = ", ".join(f"{pretty_label(c)} {v:.0%}" for c, v in (d.get("top3") or [])[1:])
    status = "Healthy" if is_healthy(d["label"]) else "Condition detected"
    st.markdown(f'<div class="diag"><div class="tag">Photo analysis · {status}</div><div class="name">{pretty_label(d["label"])}</div>'
                f'{confidence_pill(d["confidence"])}<div class="bar"><div style="width:{d["confidence"] * 100:.0f}%"></div></div>'
                + (f'<div class="small">Other possibilities: {others}</div>' if others else "") + "</div>", unsafe_allow_html=True)


def references(sources):
    if sources:
        with st.expander(f"References ({len(sources)})"):
            for s in sources:
                page = f", page {s['page']}" if s.get("page") else ""
                st.markdown(f"- {s['title']} — {s['heading']}{page}")


def show(m):
    with st.chat_message(m["role"], avatar="🧑‍🌾" if m["role"] == "user" else "🌿"):
        if m.get("photo"):
            st.image(m["photo"], width=240)
        if m.get("diag"):
            diagnosis_card(m["diag"])
            if m.get("cam"):
                st.image(base64.b64decode(m["cam"]), caption="Highlighted: the areas the model focused on (Grad-CAM)", width=300)
        if m.get("note"):
            st.caption(m["note"])
        if m.get("content"):
            st.markdown(safe(m["content"]))
        references(m.get("sources"))


def reset():
    ss.messages, ss.diagnosis = [], None


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown('<div class="brand"><div class="b1">🌿</div><div><div class="b2">PlantCare Advisor</div>'
                '<div class="b3">Crop health assistant</div></div></div>', unsafe_allow_html=True)
    if st.button("＋  New chat", use_container_width=True, type="primary"):
        reset()
        st.rerun()

    if ss.diagnosis:
        d = ss.diagnosis
        st.markdown(f'<div class="card"><div class="small">CURRENT LEAF</div><b style="text-transform:capitalize">{pretty_label(d["label"])}</b><br>'
                    f'{confidence_pill(d["confidence"])}</div>', unsafe_allow_html=True)
        if st.button("Remove photo result", use_container_width=True):
            ss.diagnosis = None
            st.rerun()
    st.markdown("**Tips**")
    st.markdown("- Name the plant for the best answer\n- Attach a clear, close photo of one leaf with the **+** button\n- Ask follow-up questions, I remember the chat")

    with st.expander("Settings"):
        llm_names = {c["name"]: c["id"] for c in backend.LLM_CHOICES}
        llm_id = llm_names[st.selectbox("Answer engine", list(llm_names))]
        model_name = None
        if llm_id == "gemini":
            model_name = st.selectbox("Model", GEMINI_MODELS, help="If a model is busy or over its quota, pick another.")
        if not backend.CHECKPOINT:
            st.caption("Photo analysis is off (no model file). Choose the result by hand:")
            classes = json.loads(PLANTWILD_CLASSES.read_text(encoding="utf-8"))
            pick = st.selectbox("Photo result", ["none"] + classes, format_func=lambda c: c if c == "none" else pretty_label(c))
            ss.diagnosis = {"label": pick, "confidence": 0.9} if pick != "none" else None
    st.markdown('<div class="foot">Advice is for guidance only. For pesticide products, doses and local rules, ask your agricultural '
                'extension service or a licensed advisor.</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------- conversation
clicked = None
if not ss.messages:
    st.markdown('<div class="hero"><div class="logo">🌿</div><h1>PlantCare Advisor</h1>'
                '<p>Expert help for any crop or garden plant. Describe a problem, or attach a leaf photo with the + button to find out what is wrong.</p></div>',
                unsafe_allow_html=True)
    for row in range(0, len(EXAMPLES), 2):
        cols = st.columns(2)
        for col, (icon, label, question) in zip(cols, EXAMPLES[row:row + 2]):
            if col.button(f"{icon}  {label}", key=f"ex{row}{label}", use_container_width=True):
                clicked = question
for m in ss.messages:
    show(m)

box = st.chat_input("Ask about any plant, crop or disease…", accept_file=bool(backend.CHECKPOINT), file_type=["jpg", "jpeg", "png"])
photos = list(getattr(box, "files", None) or [])
prompt = (getattr(box, "text", box) if box else None) or clicked

for photo in photos[-1:]:                                    # a photo attached with the message: classify it first
    data = photo.getvalue()
    user_msg = {"role": "user", "content": "", "photo": data}
    ss.messages.append(user_msg)
    show(user_msg)
    with st.chat_message("assistant", avatar="🌿"):
        try:
            with st.spinner("Analysing your photo…"):
                diagnosis, cam_b64 = backend.diagnose_image(base64.b64encode(data).decode())
            ss.diagnosis = diagnosis
            reply = {"role": "assistant", "content": "", "diag": diagnosis, "cam": cam_b64}
        except Exception:
            traceback.print_exc()
            reply = {"role": "assistant", "content": "I could not read that photo. Please try a clear JPG or PNG picture of a single leaf."}
    ss.messages.append(reply)
    show(reply)
    if "diag" in reply and not prompt:
        ss.messages.append({"role": "assistant", "content": "Thanks! Ask me anything about this plant: what it is, how it spreads, or how to manage it."})
        show(ss.messages[-1])

if prompt:
    history = [{"role": m["role"], "content": m["content"]} for m in ss.messages if m.get("content")]
    user_msg = {"role": "user", "content": prompt}
    ss.messages.append(user_msg)
    show(user_msg)
    advisor = backend.advisors.get(llm_id) or next(iter(backend.advisors.values()))
    if model_name and hasattr(advisor.llm, "model"):
        advisor.llm.model = model_name
    text, meta, note = "", {"flags": [], "sources": []}, None
    with st.chat_message("assistant", avatar="🌿"):
        try:
            stream = advisor.ask_stream(prompt, ss.diagnosis, history)
            _, meta = next(stream)
            holder = st.empty()
            holder.markdown("Thinking…")
            for kind, piece in stream:                      # text appears as it is written
                if kind == "cited":
                    meta["sources"] = [x for x in meta["sources"] if x["n"] in piece]       # keep only what the answer used
                else:
                    text += piece
                    holder.markdown(safe(text) + " ▌")
            holder.markdown(safe(text))
        except Exception:
            traceback.print_exc()                           # details go to the console, the user sees a friendly message
            text = "Sorry, something went wrong while preparing the answer. Please try again."
            meta = {"flags": [], "sources": []}
            st.markdown(text)
        references(meta["sources"])
    ss.messages.append({"role": "assistant", "content": text, "sources": meta["sources"], "note": note})
