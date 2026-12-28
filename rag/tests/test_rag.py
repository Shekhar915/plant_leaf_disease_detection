"""Run from the repository root:  python -m unittest rag.tests.test_rag -v"""
import unittest

from ..src.chatbot import PlantAdvisor
from ..src.retriever import Retriever, load_chunks


class RagTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from ..src.llm import ExtractiveLLM          # tests must not call a paid/online model
        cls.advisor = PlantAdvisor(retriever=Retriever(backend="tfidf"), llm=ExtractiveLLM())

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
        self.assertNotIn("[1]", res["answer"])         # citation marks are removed from the text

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
        by_id = {c.doc: c.disease for c in self.advisor.retriever.chunks}
        self.assertTrue(all(by_id[s["doc"]] in ("cedar_apple_rust", "general") or s["doc"] == "cedar_apple_rust"
                            for s in res["sources"]))

    def test_off_topic_gets_no_answer(self):
        res = self.advisor.ask("Who won the football world cup in 2010?")
        self.assertIn("off_topic", res["flags"])


    def test_plantwild_apple_label_filters_to_that_disease(self):
        res = self.advisor.ask("What should I do?", {"label": "apple scab", "confidence": 0.8})
        self.assertEqual(res["disease_filter"], "apple_scab")

    def test_vague_question_with_photo_uses_the_diagnosis(self):
        res = self.advisor.ask("What is this and how bad is it?", {"label": "apple rust", "confidence": 0.8})
        self.assertNotIn("no_relevant_context", res["flags"])
        self.assertEqual(res["sources"][0]["doc"], "cedar_apple_rust")

    def test_follow_up_uses_the_earlier_question(self):
        history = [{"role": "user", "content": "How does apple scab survive the winter?"},
                   {"role": "assistant", "content": "In fallen leaves [1]."}]
        res = self.advisor.ask("And how do I prevent it?", None, history)
        self.assertEqual(res["disease_filter"], "apple_scab")

    def test_other_plants_skip_the_apple_documents(self):
        res = self.advisor.ask("What should I do?", {"label": "tomato late blight", "confidence": 0.9})
        self.assertEqual(res["sources"], [])
        self.assertNotIn("off_topic", res["flags"])
        res = self.advisor.ask("Why do my tomato leaves have dark spots?")
        self.assertEqual(res["sources"], [])

    def test_plant_helpers(self):
        from ..src.plants import plant_in, plant_of_label, pretty_label
        self.assertEqual(plant_in("my tomatoes are sick"), "tomato")
        self.assertEqual(plant_of_label("bell pepper leaf spot"), "bell pepper")
        self.assertEqual(pretty_label("apple leaf"), "healthy apple leaf")

    def test_citation_marks_are_stripped_across_chunks(self):
        from ..src.llm import CiteStripper
        c = CiteStripper()
        out = "".join(c.feed(p) for p in ["Scab spreads in wet weather [", "1, 2]. Prune [x] trees [3]", "."]) + c.feed("", final=True)
        self.assertEqual(out, "Scab spreads in wet weather. Prune [x] trees.")
        self.assertEqual(c.cited, {1, 2, 3})

    def test_plantwild_class_list_matches_head_size(self):
        import json
        from ..src.classifier import PLANTWILD_CLASSES
        classes = json.loads(PLANTWILD_CLASSES.read_text(encoding="utf-8"))
        self.assertEqual(len(classes), 89)
        self.assertEqual(classes, sorted(classes))          # the notebook builds CLASSES with sorted()


if __name__ == "__main__":
    unittest.main()
