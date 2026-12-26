"""Streamlit page for the advisor.

  streamlit run rag/streamlit_app.py

Settings (Gemini key, model, optional checkpoint) are read from the .env file in the repository root."""
import base64
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # so `rag` can be imported when run by streamlit

import streamlit as st

from rag import app as backend          # builds the retriever and the answer writers once

st.set_page_config(page_title="Apple Leaf Advisor", page_icon="🍎", layout="wide")
st.title("Apple Leaf Advisor")
st.caption("Ask about apple scab, black rot and cedar apple rust. Answers are streamed from the reference documents in rag/data and rag/docs, with sources.")

LABELS = {
    "no image result": "",
    "Apple scab": "apple scab",
    "Black rot": "apple black rot",
    "Cedar apple rust": "apple rust",
    "Apple mosaic virus": "apple mosaic virus",
    "Healthy apple leaf": "apple leaf",
}
EXAMPLES = ["How does apple scab survive the winter?", "What does cedar apple rust look like?",
            "What is frogeye leaf spot?", "How do I tell scab from black rot from rust?",
            "What dose of fungicide should I spray?"]

with st.sidebar:
    st.header("Settings")
    llm_names = {c["name"]: c["id"] for c in backend.LLM_CHOICES}
    llm_id = llm_names[st.selectbox("Answer writer", list(llm_names))]
    GEMINI_MODELS = ["gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.5-flash-lite", "gemini-flash-lite-latest",
                     "gemini-3.5-flash", "gemini-3.6-flash", "gemini-3.1-flash-lite"]
    model_name = None
    if llm_id == "gemini":
        model_name = st.selectbox("Gemini model", GEMINI_MODELS,
                                  help="Free keys have a quota per model. If one says 429 or 503, pick another or wait; "
                                       "the page also tries the fallbacks from RAG_LLM_FALLBACKS in .env.")
    st.subheader("Image result (optional)")
    label_name = st.selectbox("Classifier prediction", list(LABELS))
    confidence = st.slider("Confidence", 10, 100, 90, format="%d%%") / 100
    photo = None
    if backend.CHECKPOINT:
        photo = st.file_uploader("or upload a leaf photo", type=["jpg", "jpeg", "png"])
    else:
        st.caption("Photo upload is off: set RAG_CHECKPOINT in .env to a trained .pth file to turn it on.")

if "q" not in st.session_state:
    st.session_state.q = ""
cols = st.columns(len(EXAMPLES))
for c, ex in zip(cols, EXAMPLES):
    if c.button(ex, use_container_width=True):
        st.session_state.q = ex
question = st.text_area("Your question", key="q", height=90, placeholder="For example: How does apple scab survive the winter?")

if st.button("Ask", type="primary") and question.strip():
    payload = {"question": question, "llm": llm_id, "model": model_name, "label": LABELS[label_name], "confidence": confidence}
    if photo is not None:
        payload["image_b64"] = base64.b64encode(photo.getvalue()).decode()
    try:
        advisor, diagnosis, diag_text, cam_b64 = backend._prepare(payload)
        stream = advisor.ask_stream(question, diagnosis)
        kind, meta = next(stream)                      # first event: sources and flags
    except Exception as e:
        st.error(f"{type(e).__name__}: {e}")
        st.stop()

    if meta["flags"]:
        st.warning("  |  ".join(f.replace("_", " ") for f in meta["flags"]))
    if diag_text:
        st.info(diag_text)
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Answer")
        box, text = st.empty(), ""
        try:
            for kind, piece in stream:                 # text appears as it is written (plain text, no markdown)
                text += piece
                box.text(text)
        except Exception as e:
            st.error(f"{type(e).__name__}: {e}")
    with right:
        if cam_b64:
            st.image(base64.b64decode(cam_b64), caption="Grad-CAM heatmap")
    if llm_id == "gemini":
        st.caption(f"Answered by: {getattr(advisor.llm, 'last_model', None) or 'no Gemini model reachable, showing passages'}")
    with st.expander("Sources", expanded=True):
        for src in meta["sources"]:
            page = f" (page {src['page']})" if src.get("page") else ""
            st.markdown(f"**[{src['n']}] {src['title']}** - {src['heading']}{page}  \n<small>score {src['score']}</small>", unsafe_allow_html=True)
        if not meta["sources"]:
            st.write("-")

st.caption("The assistant does not give doses or products. The knowledge documents are starter text and should be checked against extension publications.")
