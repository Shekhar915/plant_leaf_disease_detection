"""Answer generators. The default needs no API: it picks the best sentences from the retrieved chunks.
Set RAG_LLM=gemini (and GEMINI_API_KEY) or RAG_LLM=anthropic (and ANTHROPIC_API_KEY) to let a language model write the answer."""
import os
import sys
import re

from .prompts import SYSTEM_PROMPT

_WORD = re.compile(r"[a-z]{3,}")


def _words(text):
    return set(_WORD.findall(text.lower()))


class ExtractiveLLM:
    """No model call. Scores every sentence of the retrieved chunks by word overlap with the question
    and returns the best ones, each with its source number."""
    name = "extractive"

    def generate(self, question, hits, prompt=None, max_sentences=4):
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


class AnthropicLLM:
    name = "anthropic"

    def __init__(self, model=None):
        import anthropic                                   # pip install anthropic
        self.client = anthropic.Anthropic()                # reads ANTHROPIC_API_KEY
        self.model = model or os.environ.get("RAG_LLM_MODEL", "claude-sonnet-5-5")

    def generate(self, question, hits, prompt=None):
        msg = self.client.messages.create(model=self.model, max_tokens=600, system=SYSTEM_PROMPT,
                                          messages=[{"role": "user", "content": prompt}])
        return msg.content[0].text


class GeminiLLM:
    name = "gemini"

    def __init__(self, model=None):
        from google import genai                           # pip install google-genai
        self.client = genai.Client()                       # reads GEMINI_API_KEY (or GOOGLE_API_KEY)
        self.model = model or os.environ.get("RAG_LLM_MODEL", "gemini-3.8-flash")

    def generate(self, question, hits, prompt=None, tries=5):
        import time
        from google.genai import types
        cfg = types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, max_output_tokens=600, temperature=0.2)
        for attempt in range(tries):
            try:
                text = self.client.models.generate_content(model=self.model, contents=prompt, config=cfg).text
                if text:
                    return text
            except Exception as e:                      # 503 "high demand", rate limits, network problems
                print(f"[gemini attempt {attempt + 1}/{tries}] {type(e).__name__}: {str(e)[:120]}", file=sys.stderr)
            time.sleep(5 * (attempt + 1))
        # the model could not be reached: fall back to the passages themselves instead of crashing
        note = "(Gemini was not available, showing the retrieved passages instead.)"
        return note + "\n" + ExtractiveLLM().generate(question, hits)


def get_llm(kind=None):
    kind = kind or os.environ.get("RAG_LLM", "extractive")
    if kind == "extractive":
        return ExtractiveLLM()
    if kind == "gemini":
        return GeminiLLM()
    if kind == "anthropic":
        return AnthropicLLM()
    raise ValueError("RAG_LLM must be 'extractive', 'gemini' or 'anthropic'")
