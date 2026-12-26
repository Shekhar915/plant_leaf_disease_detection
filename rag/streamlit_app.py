"""Chat page for the advisor (multi-turn, streamed answers, photo upload with Grad-CAM).

  streamlit run rag/streamlit_app.py

Settings (Gemini key, model, checkpoint) are read from the .env file in the repository root."""
import base64
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # so `rag` can be imported when run by streamlit

import streamlit as st

from rag import app as backend          # builds the retriever, the answer writers and (lazily) the classifier

st.set_page_config(page_title="Apple Leaf Advisor", page_icon="🍎", layout="wide")

GEMINI_MODELS = ["gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.5-flash-lite", "gemini-flash-lite-latest",
                 "gemini-3.5-flash", "gemini-3.6-flash", "gemini-3.1-flash-lite"]
EXAMPLES = ["How does apple scab survive the winter?", "What does cedar apple rust look like?",
            "What is frogeye leaf spot?", "How do I tell scab from black rot from rust?"]
WELCOME = ("Hello! Ask me about apple scab, black rot and cedar apple rust. You can also attach a leaf photo with the + button in the message box: "
           "I will classify it, show where the model looked (Grad-CAM) and use the result in my answers. "
           "I do not give pesticide products or doses.")

# ChatGPT-style "+" instead of Streamlit's paperclip on the attach button of the message box
st.markdown("""<style>
[data-testid="stChatInputFileUploadButton"] svg { display: none; }
[data-testid="stChatInputFileUploadButton"] button::after { content: "+"; font-size: 28px; line-height: 28px; font-weight: 300; color: #2e6b52; }
[data-testid="stChatInputFileUploadButton"] button { border-radius: 50%; }
</style>""", unsafe_allow_html=True)

ss = st.session_state
ss.setdefault("messages", [{"role": "assistant", "content": WELCOME}])     # the whole conversation
ss.setdefault("diagnosis", None)                                            # result of the last uploaded photo

with st.sidebar:
    st.header("Apple Leaf Advisor")
    if st.button("New chat", use_container_width=True):
        ss.messages, ss.diagnosis = [{"role": "assistant", "content": WELCOME}], None
        st.rerun()
    llm_names = {c["name"]: c["id"] for c in backend.LLM_CHOICES}
    llm_id = llm_names[st.selectbox("Answer writer", list(llm_names))]
    model_name = None
    if llm_id == "gemini":
        model_name = st.selectbox("Gemini model", GEMINI_MODELS,
                                  help="Free keys have a quota per model. If one says 429 or 503, pick another or wait.")
    if not backend.CHECKPOINT:
        st.caption("Photo upload is off: put the .pth in rag/checkpoints/ and set RAG_CHECKPOINT in .env.")
        labels = {"no image result": "", "Apple scab": "apple scab", "Black rot": "apple black rot",
                  "Cedar apple rust": "apple rust", "Healthy apple leaf": "apple leaf"}
        pick = labels[st.selectbox("Or tell me the diagnosis", list(labels))]
        ss.diagnosis = {"label": pick, "confidence": 0.9} if pick else None
    else:
        st.caption("Attach a leaf photo with the + button in the message box.")
    if ss.diagnosis:
        st.info(backend._diag_text(ss.diagnosis))


def show(m):
    with st.chat_message(m["role"]):
        if m.get("photo"):
            st.image(m["photo"], width=260)
        if m.get("cam"):
            st.image(base64.b64decode(m["cam"]), caption="Grad-CAM: where the model looked", width=300)
        for f in m.get("flags", []):
            st.warning(f.replace("_", " "))
        if m["content"]:
            st.text(m["content"])                   # plain text, no markdown rendering
        if m.get("sources"):
            with st.expander("Sources"):
                for s in m["sources"]:
                    page = f", page {s['page']}" if s.get("page") else ""
                    st.write(f"[{s['n']}] {s['title']} - {s['heading']}{page}  (score {s['score']})")


st.title("Apple Leaf Advisor")
for m in ss.messages:
    show(m)

if len(ss.messages) == 1:
    cols = st.columns(len(EXAMPLES))
    clicked = next((ex for c, ex in zip(cols, EXAMPLES) if c.button(ex, use_container_width=True)), None)
else:
    clicked = None
box = st.chat_input("Ask about your apple trees... (use + to attach a leaf photo)", accept_file=bool(backend.CHECKPOINT),
                    file_type=["jpg", "jpeg", "png"])
photos = list(getattr(box, "files", None) or [])
prompt = (getattr(box, "text", box) if box else None) or clicked

for photo in photos[-1:]:                                    # a photo attached with the message: classify it first
    data = photo.getvalue()
    with st.chat_message("user"):
        st.image(data, width=260)
    with st.spinner("Classifying the photo..."):
        diagnosis, cam_b64 = backend.diagnose_image(base64.b64encode(data).decode())
    ss.diagnosis = diagnosis
    ss.messages.append({"role": "user", "content": "", "photo": data})
    ss.messages.append({"role": "assistant", "content": backend._diag_text(diagnosis) + "\n\nYou can now ask about this leaf.", "cam": cam_b64})
    with st.chat_message("assistant"):
        st.image(base64.b64decode(cam_b64), caption="Grad-CAM: where the model looked", width=300)
        st.text(ss.messages[-1]["content"])

if prompt:
    history = [{"role": m["role"], "content": m["content"]} for m in ss.messages[1:] if m.get("content")]
    ss.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.text(prompt)
    advisor = backend.advisors.get(llm_id) or next(iter(backend.advisors.values()))
    if model_name and hasattr(advisor.llm, "model"):
        advisor.llm.model = model_name
    with st.chat_message("assistant"):
        try:
            stream = advisor.ask_stream(prompt, ss.diagnosis, history)
            _, meta = next(stream)
            for f in meta["flags"]:
                st.warning(f.replace("_", " "))
            box, text = st.empty(), ""
            for kind, piece in stream:              # text appears as it is written
                if kind == "cited":
                    meta["sources"] = [x for x in meta["sources"] if x["n"] in piece]     # show only the sources the answer cites
                else:
                    text += piece
                    box.text(text)
        except Exception as e:
            text, meta = f"Error: {type(e).__name__}: {e}", {"flags": [], "sources": []}
            st.error(text)
        if meta["sources"]:
            with st.expander("Sources"):
                for s in meta["sources"]:
                    page = f", page {s['page']}" if s.get("page") else ""
                    st.write(f"[{s['n']}] {s['title']} - {s['heading']}{page}  (score {s['score']})")
        if llm_id == "gemini":
            st.caption(f"Answered by: {getattr(advisor.llm, 'last_model', None) or 'no Gemini model reachable, showing passages'}")
    ss.messages.append({"role": "assistant", "content": text, "sources": meta["sources"], "flags": meta["flags"]})
