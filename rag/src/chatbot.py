"""The advisor: classifier result + question -> retrieval (when documents apply) -> answer, with simple guardrails.
Covers every plant: the document library is strongest for apple, other plants are answered by the language model."""
import os
import re

from .llm import CiteStripper, PlainText, SentenceFilter, get_llm
from .plants import PLANT_TOPIC, plant_in, plant_of_label, pretty_label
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
FOLLOW_UP = re.compile(r"\b(it|its|this|that|these|those|they|them|there|also|and|too|again|more|else|same)\b", re.I)


def _last_user_question(history):
    for m in reversed(history or []):
        if m.get("role") == "user":
            return str(m.get("content", ""))
    return ""


NO_INFO = ("I can help with plants: crop and garden diseases, pests, nutrition and care. "
           "Tell me about your plant, or attach a photo of a leaf, and I will help.")
BUSY = "I could not put an answer together just now. Please try asking again in a moment."


class PlantAdvisor:
    def __init__(self, retriever=None, llm=None, conf_threshold=None, min_score=0.1, k=5):
        self.retriever = retriever or Retriever()
        self.llm = llm or get_llm()
        # PlantWild uses label smoothing, so correct predictions average ~0.64 confidence (wrong ones ~0.37) in the notebook
        self.conf_threshold = conf_threshold if conf_threshold is not None else float(os.environ.get("RAG_CONF_THRESHOLD", "0.5"))
        self.min_score = min_score
        self.k = k

    def _prepare(self, question, diagnosis, history=None):
        """Guardrails + retrieval. Returns (early_result, None) or (None, (hits, prompt, disease, flags, general))."""
        flags = []
        disease = None
        previous = _last_user_question(history)
        plant = plant_in(question)
        if diagnosis:
            if diagnosis["confidence"] < self.conf_threshold:
                flags.append("low_confidence")          # do not trust an unsure label: no filter, no plant from the photo
            else:
                plant = plant or plant_of_label(diagnosis["label"])
                disease = LABEL_TO_DISEASE.get(diagnosis["label"])
                if diagnosis["label"] in APPLE_NO_DOCUMENT:
                    flags.append("no_document_for_class")
        plant = plant or plant_in(previous)

        if DOSE_WORDS.search(question):
            flags.append("dose_request_refused")
            return self._result(DOSE_REFUSAL, [], disease, flags), None

        on_topic = bool(PLANT_TOPIC.search(question) or plant or diagnosis or (previous and (PLANT_TOPIC.search(previous) or plant_in(previous))))
        if not on_topic:
            flags.append("off_topic")
            return self._result(NO_INFO, [], disease, flags), None
        if plant not in (None, "apple"):                  # the document library is about apple: other plants go straight to the writer
            return None, ([], build_general_prompt(question, diagnosis, history), None, flags, True)

        disease = disease or disease_in_question(question)
        query = question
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
            return None, ([], build_general_prompt(question, diagnosis, history), disease, flags, True)
        return None, (hits, build_prompt(question, diagnosis, hits, history), disease, flags, False)

    def _low_conf_note(self, diagnosis):
        return (f"The photo result is uncertain ({diagnosis['confidence']:.0%}), so please take a clearer photo or check with a local expert. "
                "Here is some general advice:\n")

    def ask(self, question, diagnosis=None, history=None):
        """diagnosis: dict with label, confidence, and optionally runner_up, runner_up_conf, cam_summary."""
        early, ctx = self._prepare(question, diagnosis, history)
        if early:
            return early
        hits, prompt, disease, flags, general = ctx
        cited = set()
        answer = "".join(self._clean_stream(question, hits, prompt, general, cited)) or BUSY
        if "low_confidence" in flags:
            answer = self._low_conf_note(diagnosis) + answer
        return self._result(answer, [h for n, h in enumerate(hits, 1) if n in cited], disease, flags, [n for n in range(1, len(hits) + 1) if n in cited])

    def ask_stream(self, question, diagnosis=None, history=None):
        """Yields ('meta', result_without_answer) first, then ('delta', text) pieces of clean plain text, then ('cited', [n, ...])."""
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
        sent, cited = False, set()
        for out in self._clean_stream(question, hits, prompt, general, cited):
            sent = True
            yield "delta", out
        if not sent:
            yield "delta", BUSY
        yield "cited", sorted(cited)
        meta["model_used"] = getattr(self.llm, "last_model", None)

    def _clean_stream(self, question, hits, prompt, general, cited):
        """LLM text -> plain text: no markdown, no sentences about missing context, no [n] marks (the numbers go into `cited`)."""
        cleaner, filt, cites = PlainText(), SentenceFilter(), CiteStripper()
        for piece in self.llm.stream(question, hits, prompt=prompt, general=general):
            out = cites.feed(filt.feed(cleaner.feed(piece)))
            if out:
                yield out
        out = cites.feed(filt.feed("", final=True), final=True)
        cited.update(cites.cited)
        if out:
            yield out

    @staticmethod
    def _result(answer, hits, disease, flags, numbers=None):
        numbers = numbers or range(1, len(hits) + 1)
        sources = [{"n": n, "doc": c.doc, "title": c.title, "heading": c.heading, "page": c.meta.get("page"), "score": round(sc, 3)}
                   for n, (c, sc) in zip(numbers, hits)]
        return {"answer": answer, "sources": sources, "disease_filter": disease, "flags": flags}


AppleAdvisor = PlantAdvisor      # old name
