"""Run from the repository root:  python -m unittest rag.tests.test_rag -v"""
import unittest

from ..src.chatbot import AppleAdvisor
from ..src.retriever import Retriever, load_chunks


class RagTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.advisor = AppleAdvisor(retriever=Retriever(backend="tfidf"))

    def test_chunks_have_metadata(self):
        chunks = load_chunks()
        self.assertGreater(len(chunks), 15)
        self.assertEqual({c.disease for c in chunks}, {"apple_scab", "black_rot", "cedar_apple_rust", "healthy", "general"})

    def test_disease_filter(self):
        hits = self.advisor.retriever.search("what should I do", k=6, disease="black_rot")
        self.assertTrue(all(c.disease in ("black_rot", "general") for c, _ in hits))

    def test_answer_has_sources(self):
        res = self.advisor.ask("What do apple scab spots look like?")
        self.assertTrue(res["sources"])
        self.assertIn("apple_scab", [x["doc"] for x in res["sources"][:3]])
        self.assertIn("[", res["answer"])

    def test_dose_request_is_refused(self):
        for q in ["What dose of fungicide should I spray?", "how much fungicide per litre?", "which fungicide should I use"]:
            res = self.advisor.ask(q)
            self.assertIn("dose_request_refused", res["flags"], q)
            self.assertIn("can't give", res["answer"])

    def test_low_confidence_is_flagged_and_not_filtered(self):
        diag = {"label": "Apple___Black_rot", "confidence": 0.41}
        res = self.advisor.ask("What does this look like?", diag)
        self.assertIn("low_confidence", res["flags"])
        self.assertIsNone(res["disease_filter"])
        self.assertIn("uncertain", res["answer"])

    def test_confident_diagnosis_filters_to_that_disease(self):
        diag = {"label": "Apple___Cedar_apple_rust", "confidence": 0.95}
        res = self.advisor.ask("How do I manage it?", diag)
        self.assertEqual(res["disease_filter"], "cedar_apple_rust")
        self.assertTrue(all(s["doc"] in ("cedar_apple_rust", "look_alikes_and_confusion", "safety_and_limits")
                            for s in res["sources"]))

    def test_off_topic_gets_no_answer(self):
        res = self.advisor.ask("Who won the football world cup in 2010?")
        self.assertIn("no_relevant_context", res["flags"])


if __name__ == "__main__":
    unittest.main()
