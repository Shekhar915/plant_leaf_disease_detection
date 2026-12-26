"""The advisor: classifier result + question -> retrieval -> answer with sources, with simple guardrails."""
import os
import re

from .llm import PlainText, SentenceFilter, get_llm, plain
from .prompts import build_general_prompt, build_prompt
from .retriever import Retriever

LABEL_TO_DISEASE = {
    # PlantWild class names (the classifier trained in the dissertation notebook)
    "apple scab": "apple_scab",
    "apple black rot": "black_rot",
    "apple rust": "cedar_apple_rust",
    "apple leaf": "healthy",                 # PlantWild's healthy-apple class
    # older PlantVillage-style names, kept so earlier checkpoints still work
    "Apple___Apple_scab": "apple_scab",
    "Apple___Black_rot": "black_rot",
    "Apple___Cedar_apple_rust": "cedar_apple_rust",
    "Apple___healthy": "healthy",
}
APPLE_NO_DOCUMENT = {"apple mosaic virus"}   # an apple class, but the library has no document on it yet


def is_apple(label):
    return label in LABEL_TO_DISEASE or label in APPLE_NO_DOCUMENT or str(label).lower().startswith("apple")

DOSE_WORDS = re.compile(r"\b(dose|dosage|how much|mg|ml|grams?|per litre|per liter|concentration|mix(ing)? ratio|"
                        r"tank mix|spray rate|which (fungicide|pesticide|chemical)|what (fungicide|pesticide))\b", re.I)

DOSE_REFUSAL = ("I can't give pesticide products, doses or mixing ratios. Approved products and rules differ by region and the "
                "product label is the legal reference. Please ask your local agricultural extension service or a licensed advisor.")
DISEASE_WORDS = {
    "apple_scab": re.compile(r"\bscab\b", re.I),
    "black_rot": re.compile(r"\b(black rot|frogeye|frog-eye|canker|cankers)\b", re.I),
    "cedar_apple_rust": re.compile(r"\b(rust|cedar|juniper|junipers)\b", re.I),
}


ACTION_WORDS = re.compile(r"\b(what (can|should) i do|do about|manag\w*|prevent\w*|control\w*|treat\w*|cure|fix|stop)\b", re.I)


def disease_in_question(question):
    """The disease the user names, if exactly one of the three is named."""
    found = [d for d, rx in DISEASE_WORDS.items() if rx.search(question)]
    return found[0] if len(found) == 1 else None


DISEASE_QUERY = {"apple_scab": "apple scab", "black_rot": "apple black rot frogeye leaf spot", "cedar_apple_rust": "cedar apple rust",
                 "healthy": "healthy apple leaf"}
LOOK_WORDS = re.compile(r"\b(look(s|ing)?( like)?|appear(s|ance)?|identify|recogni[sz]e|symptoms?|sign(s)?|describe|description|spots?)\b", re.I)
APPLE_TOPIC = re.compile(r"\b(apple|apples|orchard|tree|trees|leaf|leaves|fruit|fruits|scab|rust|rot|canker|blight|mildew|fungus|fungal|"
                         r"disease|diseases|spray|prune|pruning|crab ?apple|juniper|cedar|plant|crop)\b", re.I)
FOLLOW_UP = re.compile(r"\b(it|its|this|that|these|those|they|them|there|also|and|too|again|more|else|same)\b", re.I)


def _last_user_question(history):
    for m in reversed(history or []):
        if m.get("role") == "user":
            return str(m.get("content", ""))
    return ""


NOT_APPLE = ("The image classifier thinks this is '{label}' ({conf:.0%}), which is not an apple leaf. This advisor only has "
             "documents about apple diseases, so I cannot give reliable advice for it. Please upload an apple leaf photo or ask a local expert.")
NO_INFO = ("I can help with apple trees and apple leaf diseases such as scab, black rot and cedar apple rust. "
           "Could you ask something about those?")
BUSY = "I could not put an answer together just now. Please try asking again in a moment."


class AppleAdvisor:
    def __init__(self, retriever=None, llm=None, conf_threshold=None, min_score=0.1, k=5):
        self.retriever = retriever or Retriever()
        self.llm = llm or get_llm()
        # PlantWild uses label smoothing, so correct predictions average ~0.64 confidence (wrong ones ~0.37) in the notebook
        self.conf_threshold = conf_threshold if conf_threshold is not None else float(os.environ.get("RAG_CONF_THRESHOLD", "0.5"))
        self.min_score = min_score
        self.k = k

    def _prepare(self, question, diagnosis, history=None):
        """Guardrails + retrieval. Returns (early_result, None) or (None, (hits, prompt, disease, flags))."""
        flags = []
        disease = None
        if diagnosis:
            disease = LABEL_TO_DISEASE.get(diagnosis["label"])
            if diagnosis["confidence"] < self.conf_threshold:
                flags.append("low_confidence")
                disease = None          # do not filter by an unsure label
            elif not is_apple(diagnosis["label"]):
                flags.append("not_an_apple_leaf")
                return self._result(NOT_APPLE.format(label=diagnosis["label"], conf=diagnosis["confidence"]), [], None, flags), None
            elif diagnosis["label"] in APPLE_NO_DOCUMENT:
                flags.append("no_document_for_class")

        if DOSE_WORDS.search(question):
            flags.append("dose_request_refused")
            hits = self.retriever.search("chemical advice safety extension service label", k=1)
            return self._result(DOSE_REFUSAL, hits, disease, flags), None

        disease = disease or disease_in_question(question)
        query = question
        previous = _last_user_question(history)
        if previous and (len(question.split()) < 9 or FOLLOW_UP.search(question)):
            query = previous + " " + question                 # short follow-up: search with the earlier question as well
            disease = disease or disease_in_question(previous)
        if disease in DISEASE_QUERY and diagnosis and not DISEASE_QUERY[disease].split()[0] in query.lower():
            query += " " + DISEASE_QUERY[disease]               # 'what is this?' with a photo: search for the diagnosed disease
        if LOOK_WORDS.search(question):
            query += " symptoms on leaves spots lesions appearance"       # 'what does it look like' -> the symptoms text
        if ACTION_WORDS.search(question):          # 'what can I do' style questions: also look at the management text
            query += ' prevention and management'
        hits = self.retriever.search(query, k=self.k, disease=disease)
        if not hits or hits[0][1] < self.min_score:
            flags.append("no_relevant_context")
            if APPLE_TOPIC.search(question) or APPLE_TOPIC.search(previous or ""):     # on topic but not in the documents
                return None, ([], build_general_prompt(question, diagnosis, history), disease, flags, True)
            return self._result(NO_INFO, [], disease, flags), None
        return None, (hits, build_prompt(question, diagnosis, hits, history), disease, flags, False)

    def _low_conf_note(self, diagnosis):
        return (f"The image result is uncertain ({diagnosis['confidence']:.0%}). Please take a clearer photo or ask an expert. "
                "General information:\n")

    def ask(self, question, diagnosis=None, history=None):
        """diagnosis: dict with label, confidence, and optionally runner_up, runner_up_conf, cam_summary."""
        early, ctx = self._prepare(question, diagnosis, history)
        if early:
            return early
        hits, prompt, disease, flags, general = ctx
        answer = "".join(self._clean_stream(question, hits, prompt, general)) or BUSY
        if "low_confidence" in flags:
            answer = self._low_conf_note(diagnosis) + answer
        return self._result(answer, hits, disease, flags)

    def ask_stream(self, question, diagnosis=None, history=None):
        """Yields ('meta', result_without_answer) first, then ('delta', text) pieces of clean plain text."""
        early, ctx = self._prepare(question, diagnosis, history)
        if early:
            answer = early.pop("answer")
            yield "meta", early
            yield "delta", answer
            return
        hits, prompt, disease, flags, general = ctx
        meta = self._result("", hits, disease, flags)
        meta.pop("answer")
        yield "meta", meta
        if "low_confidence" in flags:
            yield "delta", self._low_conf_note(diagnosis)
        sent, text = False, ""
        for out in self._clean_stream(question, hits, prompt, general):
            sent, text = True, text + out
            yield "delta", out
        if not sent:
            yield "delta", BUSY
        yield "cited", sorted({int(n) for grp in re.findall(r"\[([\d,\s]+)\]", text) for n in re.findall(r"\d+", grp)})
        meta["model_used"] = getattr(self.llm, "last_model", None)

    def _clean_stream(self, question, hits, prompt, general):
        """LLM text -> plain text, without sentences that talk about missing context or documents."""
        cleaner, filt = PlainText(), SentenceFilter()
        for piece in self.llm.stream(question, hits, prompt=prompt, general=general):
            out = filt.feed(cleaner.feed(piece))
            if out:
                yield out
        tail = filt.feed("", final=True)
        if tail:
            yield tail

    @staticmethod
    def _result(answer, hits, disease, flags):
        sources = [{"n": i, "doc": c.doc, "title": c.title, "heading": c.heading, "page": c.meta.get("page"), "score": round(s, 3)}
                   for i, (c, s) in enumerate(hits, start=1)]
        return {"answer": answer, "sources": sources, "disease_filter": disease, "flags": flags}
