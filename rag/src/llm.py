"""Answer generators. The default needs no API: it picks the best sentences from the retrieved chunks.
Set RAG_LLM=gemini (and GEMINI_API_KEY) to let a language model write the answer."""
import os
import sys
import re

from .prompts import GENERAL_SYSTEM_PROMPT, SYSTEM_PROMPT

_WORD = re.compile(r"[a-z]{3,}")


def _words(text):
    return set(_WORD.findall(text.lower()))


class PlainText:
    """Streaming-safe markdown remover: drops *, backticks, leading #, turns '* ' bullets into '- '."""

    def __init__(self):
        self.line_start = True

    def feed(self, text):
        out = []
        for ch in text:
            if ch in "*`":
                continue
            if ch == "#" and self.line_start:
                continue
            if ch == " " and self.line_start and out and out[-1] == "\n":
                pass
            out.append(ch)
            self.line_start = ch == "\n" or (self.line_start and ch in "# ")
        return "".join(out)


META = re.compile(r"((provided|given|supplied|above|available) (context|passages?|documents?|sources?|text|information))|"
                  r"((context|passages?|documents?|sources?) (does|do|did) not)|"
                  r"(not (mentioned|specified|described|covered|included|contained|found) in (the|my) (context|passages?|documents?|sources?))|"
                  r"(according to the (context|passages?))|(i (do not|don't) have (enough )?information)", re.I)


class SentenceFilter:
    """Streams text sentence by sentence and drops sentences that talk about missing context or documents (meta talk the
    user should never see)."""

    def __init__(self):
        self.buf = ""
        self.sent_any = False

    def feed(self, text, final=False):
        self.buf += text
        out = []
        while True:
            m = re.search(r"([.!?]+[\)\]]*(\s+|$)|\n)", self.buf)
            if not m or (m.end() == len(self.buf) and not final and not m.group(0).endswith(("\n", " "))):
                break
            sentence, self.buf = self.buf[:m.end()], self.buf[m.end():]
            if not META.search(sentence):
                out.append(sentence)
        if final and self.buf:
            if not META.search(self.buf):
                out.append(self.buf)
            self.buf = ""
        res = "".join(out)
        self.sent_any = self.sent_any or bool(res.strip())
        return res


def plain(text):
    return PlainText().feed(text).replace("\n\n\n", "\n\n")


class ExtractiveLLM:
    """No model call. Scores every sentence of the retrieved chunks by word overlap with the question
    and returns the best ones, each with its source number."""
    name = "extractive"

    def generate(self, question, hits, prompt=None, max_sentences=4, general=False):
        q = _words(question)
        scored = []
        for n, (chunk, score) in enumerate(hits, start=1):
            body = chunk.text.split(". ", 2)[-1]      # drop the "title. heading." prefix
            for s in re.split(r"(?<=[.!?])\s+", body):
                s = s.strip()
                if len(s) > 25:
                    overlap = len(q & _words(s))
                    scored.append((overlap + 0.5 * score, n, s))
        scored.sort(key=lambda t: -t[0])
        best = sorted(scored[:max_sentences], key=lambda t: t[1])
        return "\n".join(f"- {s} [{n}]" for _, n, s in best)

    def stream(self, question, hits, prompt=None, general=False):
        text = self.generate(question, hits, prompt)
        for i in range(0, len(text), 24):
            yield text[i:i + 24]


class GeminiLLM:
    name = "gemini"

    def __init__(self, model=None):
        from google import genai                           # pip install google-genai
        self.client = genai.Client()                       # reads GEMINI_API_KEY (or GOOGLE_API_KEY)
        self.model = model or os.environ.get("RAG_LLM_MODEL", "gemini-3.8-flash")
        # tried in this order when the chosen model is out of quota (429), missing (404) or overloaded (503)
        self.fallbacks = [m.strip() for m in os.environ.get("RAG_LLM_FALLBACKS", "").split(",") if m.strip()]
        self.last_model = None

    def generate(self, question, hits, prompt=None, tries=2, general=False):
        import time
        from google.genai import types
        cfg = types.GenerateContentConfig(system_instruction=GENERAL_SYSTEM_PROMPT if general else SYSTEM_PROMPT, max_output_tokens=2000, temperature=0.2)
        for model in [self.model] + [m for m in self.fallbacks if m != self.model]:
            for attempt in range(tries):
                try:
                    text = self.client.models.generate_content(model=model, contents=prompt, config=cfg).text
                    if text:
                        self.last_model = model
                        return text
                except Exception as e:
                    print(f"[gemini {model}, attempt {attempt + 1}/{tries}] {type(e).__name__}: {str(e)[:100]}", file=sys.stderr)
                    if "429" in str(e) or "404" in str(e):      # quota or missing model: waiting will not help
                        break
                    time.sleep(3 * (attempt + 1))               # 503 overload: short wait, then retry
        # no model could be reached: show the retrieved passages instead of crashing
        self.last_model = None
        note = "The AI model is busy right now, so here are the most relevant passages from my reference documents:"
        return note + "\n" + ExtractiveLLM().generate(question, hits)


def _gemini_stream(self, question, hits, prompt=None, general=False):
    from google.genai import types
    cfg = types.GenerateContentConfig(system_instruction=GENERAL_SYSTEM_PROMPT if general else SYSTEM_PROMPT, max_output_tokens=2000, temperature=0.2)
    for model in [self.model] + [m for m in self.fallbacks if m != self.model]:
        started = False
        try:
            for part in self.client.models.generate_content_stream(model=model, contents=prompt, config=cfg):
                if part.text:
                    started = True
                    self.last_model = model
                    yield part.text
            if started:
                return
        except Exception as e:
            print(f"[gemini {model}] {type(e).__name__}: {str(e)[:120]}", file=sys.stderr)
            if started:                                  # broke off half way: keep what the user already saw
                return
    self.last_model = None
    yield "The AI model is busy right now, so here are the most relevant passages from my reference documents:\n"
    yield from ExtractiveLLM().stream(question, hits)


GeminiLLM.stream = _gemini_stream


def get_llm(kind=None):
    kind = kind or os.environ.get("RAG_LLM", "extractive")
    if kind == "extractive":
        return ExtractiveLLM()
    if kind == "gemini":
        return GeminiLLM()
    raise ValueError("RAG_LLM must be 'extractive' or 'gemini'")
