"""Answer generators. The default needs no API: it picks the best sentences from the retrieved chunks.
Set RAG_LLM=anthropic (and ANTHROPIC_API_KEY) to let a language model write the answer instead."""
import os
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


def get_llm(kind=None):
    kind = kind or os.environ.get("RAG_LLM", "extractive")
    if kind == "extractive":
        return ExtractiveLLM()
    if kind == "anthropic":
        return AnthropicLLM()
    raise ValueError("RAG_LLM must be 'extractive' or 'anthropic'")
