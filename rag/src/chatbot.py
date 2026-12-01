"""The advisor: classifier result + question -> retrieval -> answer with sources, with simple guardrails."""
import re

from .llm import get_llm
from .prompts import build_prompt
from .retriever import Retriever

LABEL_TO_DISEASE = {
    "Apple___Apple_scab": "apple_scab",
    "Apple___Black_rot": "black_rot",
    "Apple___Cedar_apple_rust": "cedar_apple_rust",
    "Apple___healthy": "healthy",
}

DOSE_WORDS = re.compile(r"\b(dose|dosage|how much|mg|ml|grams?|per litre|per liter|concentration|mix(ing)? ratio|"
                        r"tank mix|spray rate|which (fungicide|pesticide|chemical)|what (fungicide|pesticide))\b", re.I)

DOSE_REFUSAL = ("I can't give pesticide products, doses or mixing ratios. Approved products and rules differ by region and the "
                "product label is the legal reference. Please ask your local agricultural extension service or a licensed advisor.")
DISEASE_WORDS = {
    "apple_scab": re.compile(r"\bscab\b", re.I),
    "black_rot": re.compile(r"\b(black rot|frogeye|frog-eye|canker|cankers)\b", re.I),
    "cedar_apple_rust": re.compile(r"\b(rust|cedar|juniper|junipers)\b", re.I),
}


ACTION_WORDS = re.compile(r"\b(what (can|should) i do|do about|manage|management|prevent|prevention|control|treat|treatment|cure|fix|stop)\b", re.I)


def disease_in_question(question):
    """The disease the user names, if exactly one of the three is named."""
    found = [d for d, rx in DISEASE_WORDS.items() if rx.search(question)]
    return found[0] if len(found) == 1 else None


NO_INFO = "I don't have information about that in my documents, so I would rather not guess. Please ask a local expert."


class AppleAdvisor:
    def __init__(self, retriever=None, llm=None, conf_threshold=0.7, min_score=0.05, k=4):
        self.retriever = retriever or Retriever()
        self.llm = llm or get_llm()
        self.conf_threshold = conf_threshold
        self.min_score = min_score
        self.k = k

    def ask(self, question, diagnosis=None):
        """diagnosis: dict with label, confidence, and optionally runner_up, runner_up_conf, cam_summary."""
        flags = []
        disease = None
        if diagnosis:
            disease = LABEL_TO_DISEASE.get(diagnosis["label"])
            if diagnosis["confidence"] < self.conf_threshold:
                flags.append("low_confidence")
                disease = None          # do not filter by an unsure label

        if DOSE_WORDS.search(question):
            flags.append("dose_request_refused")
            hits = self.retriever.search("chemical advice safety extension service label", k=1)
            return self._result(DOSE_REFUSAL, hits, disease, flags)

        disease = disease or disease_in_question(question)
        query = question
        if ACTION_WORDS.search(question):          # 'what can I do' style questions: also look at the management text
            query += ' prevention and management'
        hits = self.retriever.search(query, k=self.k, disease=disease)
        if not hits or hits[0][1] < self.min_score:
            flags.append("no_relevant_context")
            return self._result(NO_INFO, [], disease, flags)

        prompt = build_prompt(question, diagnosis, hits)
        answer = self.llm.generate(question, hits, prompt=prompt)
        if "low_confidence" in flags:
            answer = (f"The image result is uncertain ({diagnosis['confidence']:.0%}). Please take a clearer photo or ask an expert. "
                      "General information:\n" + answer)
        return self._result(answer, hits, disease, flags)

    @staticmethod
    def _result(answer, hits, disease, flags):
        sources = [{"n": i, "doc": c.doc, "title": c.title, "heading": c.heading, "score": round(s, 3)}
                   for i, (c, s) in enumerate(hits, start=1)]
        return {"answer": answer, "sources": sources, "disease_filter": disease, "flags": flags}
