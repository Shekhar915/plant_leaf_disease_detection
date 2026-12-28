"""Small web page for the advisor. Uses only the standard library for the server.

  python -m rag.app            then open  http://localhost:8000

Settings come from the .env file in the repository root (see .env.example)."""
import base64
import io
import json
import os
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .src.chatbot import PlantAdvisor
from .src.llm import ExtractiveLLM, get_llm
from .src.plants import pretty_label
from .src.retriever import Retriever

PAGE = (Path(__file__).parent / "web" / "index.html").read_bytes()
CHECKPOINT = os.environ.get("RAG_CHECKPOINT", "")
if CHECKPOINT and not (Path(__file__).resolve().parents[1] / CHECKPOINT).exists() and not Path(CHECKPOINT).exists():
    print(f"RAG_CHECKPOINT not found ({CHECKPOINT}): photo upload is off")
    CHECKPOINT = ""
PORT = int(os.environ.get("RAG_PORT", "8000"))

retriever = Retriever()
advisors = {"extractive": PlantAdvisor(retriever=retriever, llm=ExtractiveLLM())}
LLM_CHOICES = [{"id": "extractive", "name": "Offline mode (reference documents only)"}]
if os.environ.get("RAG_LLM", "extractive") != "extractive":
    try:
        llm = get_llm()
        advisors[llm.name] = PlantAdvisor(retriever=retriever, llm=llm)
        LLM_CHOICES.insert(0, {"id": llm.name, "name": f"{llm.name} ({getattr(llm, 'model', '')})"})
    except Exception as e:                       # missing package or key: the page still works without the model
        print("LLM not available, using passages only:", e)


def cam_png(arr, cam):
    from matplotlib import cm
    from PIL import Image
    heat = cm.jet(cam)[..., :3]
    out = (0.55 * arr + 0.45 * heat).clip(0, 1)
    buf = io.BytesIO()
    Image.fromarray((out * 255).astype("uint8")).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _diag_text(diagnosis):
    if not diagnosis:
        return ""
    text = f"Photo result: {pretty_label(diagnosis['label'])} ({diagnosis['confidence']:.0%})"
    if diagnosis.get("top3"):
        text += "  |  top 3: " + ", ".join(f"{pretty_label(c)} {v:.0%}" for c, v in diagnosis["top3"])
    if diagnosis.get("cam_summary"):
        text += f" - {diagnosis['cam_summary']}"
    return text


def diagnose_image(image_b64):
    """Classify one uploaded photo. Returns (diagnosis dict, Grad-CAM png as base64). Called once per photo, the chat keeps the result."""
    from .src.classifier import diagnose
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
        f.write(base64.b64decode(image_b64))
    try:
        diagnosis, cam, arr = diagnose(f.name, CHECKPOINT)
        return diagnosis, cam_png(arr, cam)
    finally:
        os.unlink(f.name)


def _prepare(payload):
    advisor = advisors.get(payload.get("llm")) or next(iter(advisors.values()))
    if payload.get("model") and hasattr(advisor.llm, "model"):
        advisor.llm.model = payload["model"]            # model chosen in the page
    diagnosis, cam_b64 = payload.get("diagnosis"), None
    if not diagnosis and payload.get("image_b64") and CHECKPOINT:
        diagnosis, cam_b64 = diagnose_image(payload["image_b64"])
    elif not diagnosis and payload.get("label"):
        diagnosis = {"label": payload["label"], "confidence": float(payload.get("confidence", 0.9))}
    return advisor, diagnosis, _diag_text(diagnosis), cam_b64


def answer(payload):
    advisor, diagnosis, diag_text, cam_b64 = _prepare(payload)
    res = advisor.ask(payload["question"], diagnosis, payload.get("history"))
    res.update(diagnosis_text=diag_text, cam_png=cam_b64, model_used=getattr(advisor.llm, "last_model", None))
    return res


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, PAGE, "text/html; charset=utf-8")
        elif self.path == "/config":
            self._send(200, json.dumps({"photo_upload": bool(CHECKPOINT), "llms": LLM_CHOICES}).encode())
        else:
            self._send(404, b'{"error": "not found"}')

    def _stream(self, payload):
        """Newline-delimited JSON events: one 'meta', many 'delta', then 'done' (or 'error')."""
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        def emit(obj):
            self.wfile.write((json.dumps(obj) + "\n").encode())
            self.wfile.flush()
        try:
            advisor, diagnosis, diag_text, cam_b64 = _prepare(payload)
            for kind, data in advisor.ask_stream(payload["question"], diagnosis, payload.get("history")):
                if kind == "meta":
                    data.update(diagnosis_text=diag_text, cam_png=cam_b64)
                emit({"type": kind, "data": data})
            emit({"type": "done", "model_used": getattr(advisor.llm, "last_model", None)})
        except Exception as e:
            emit({"type": "error", "data": f"{type(e).__name__}: {e}"})

    def do_POST(self):
        if self.path == "/diagnose":
            try:
                n = int(self.headers.get("Content-Length", 0))
                payload = json.loads(self.rfile.read(n))
                diagnosis, cam_b64 = diagnose_image(payload["image_b64"])
                return self._send(200, json.dumps({"diagnosis": diagnosis, "diagnosis_text": _diag_text(diagnosis), "cam_png": cam_b64}).encode())
            except Exception as e:
                return self._send(400, json.dumps({"error": f"{type(e).__name__}: {e}"}).encode())
        if self.path == "/ask_stream":
            n = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(n))
            if not str(payload.get("question", "")).strip():
                return self._send(400, b'{"error": "empty question"}')
            return self._stream(payload)
        if self.path != "/ask":
            return self._send(404, b'{"error": "not found"}')
        try:
            n = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(n))
            if not str(payload.get("question", "")).strip():
                raise ValueError("empty question")
            self._send(200, json.dumps(answer(payload)).encode())
        except Exception as e:
            self._send(400, json.dumps({"error": f"{type(e).__name__}: {e}"}).encode())

    def log_message(self, fmt, *args):
        print("%s - %s" % (self.address_string(), fmt % args))


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"PlantCare Advisor running at http://localhost:{PORT}  (Ctrl+C to stop)")
    server.serve_forever()
