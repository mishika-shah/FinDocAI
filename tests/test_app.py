"""Run:  python -m unittest -v"""
import io
import os
import tempfile
import unittest

os.environ["FINDOCAI_STORAGE"] = tempfile.mkdtemp()
os.environ["FINDOCAI_ENGINE"] = "hybrid"
os.environ["FINDOCAI_LLM_URL"] = ""

from backend import sentiment  # noqa: E402
from backend.app import create_app  # noqa: E402

H = {"X-FinDocAI": "1"}


class SentimentTests(unittest.TestCase):
    def label(self, text):
        return sentiment.classify([text])[0]["label"]

    def test_direction_depends_on_the_quantity(self):
        self.assertEqual(self.label("Operating costs fell during the quarter."), "positive")
        self.assertEqual(self.label("Net debt rose during the quarter."), "negative")
        self.assertEqual(self.label("We are lowering our full-year revenue guidance."), "negative")
        self.assertEqual(self.label("The meeting is on Tuesday."), "neutral")


class TrainedHybridTests(unittest.TestCase):
    def test_hybrid_is_trained_not_fixed_rules(self):
        texts, labels = sentiment.load_labelled(sentiment.training_path())
        engine = sentiment.HybridEngine(texts, labels)
        self.assertTrue(hasattr(engine, "stacker"))  # learned weights, not hand-set constants
        probs = engine.predict_proba(["Net profit rose 20% to 5 crore.", "Net debt rose sharply."])
        self.assertEqual(probs.shape, (2, 3))
        self.assertAlmostEqual(float(probs[0].sum()), 1.0, places=5)
        self.assertEqual(sentiment.LABELS[int(probs[0].argmax())], "positive")
        self.assertEqual(sentiment.LABELS[int(probs[1].argmax())], "negative")


class LLMEngineTests(unittest.TestCase):
    """The LLM path, checked with a stand-in for the network call."""

    def test_labels_and_invalid_replies(self):
        from unittest import mock
        from backend import config, llm
        replies = {"good": "Positive", "bad": "negative", "odd": "It could go either way, honestly"}
        with mock.patch.object(config, "LLM_URL", "http://x"), mock.patch.object(config, "LLM_MODEL", "m"), \
                mock.patch.object(llm, "chat", lambda system, user, **kw: replies[user.split(": ", 1)[1]]):
            engine = sentiment.LLMEngine()
            probs = engine.predict_proba(["good", "bad", "odd"])
        self.assertEqual([sentiment.LABELS[i] for i in probs.argmax(axis=1)], ["positive", "negative", "neutral"])
        self.assertEqual(engine.invalid, 1)  # the rambling reply is counted, not trusted


class EvaluationTests(unittest.TestCase):
    def test_cross_dataset_and_retrieval_on_custom_files(self):
        import csv
        import json
        from pathlib import Path
        from backend import config, evaluate
        tmp = Path(tempfile.mkdtemp())
        for src, dst in (("train_sentences.csv", "a.csv"), ("test_sentences.csv", "b.csv")):
            (tmp / dst).write_bytes((config.DATA_DIR / src).read_bytes())
        report = evaluate.evaluate_sentiment(train_path=tmp / "a.csv", test_path=tmp / "b.csv", finbert=False)
        self.assertIn("Cross-dataset", report["dataset"])
        self.assertEqual({r["family"] for r in report["results"]}, {"Rule-based", "Classical ML", "Hybrid"})
        qa = tmp / "qa.json"
        qa.write_text(json.dumps([{"document": "Northwind_Q1_FY26.pdf", "question": "What was the revenue growth?",
                                   "evidence": "Revenue increased 12%"}]))
        found = evaluate.evaluate_retrieval(qa_path=qa, docs_dir=config.SAMPLES_DIR)
        self.assertEqual(found["questions"], 1)
        self.assertEqual(found["hit_rate"], 1.0)


class DatasetScriptTests(unittest.TestCase):
    def test_fiqa_conversion(self):
        import importlib.util
        from backend import config
        spec = importlib.util.spec_from_file_location("prepare_datasets", config.ROOT / "prepare_datasets.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.assertEqual(mod.score_to_label(0.4), "positive")
        self.assertEqual(mod.score_to_label(-0.4), "negative")
        self.assertEqual(mod.score_to_label(0.0), "neutral")
        records = [{"sentence": "A", "score": 0.5, "type": "headline"}, {"sentence": "A", "score": -0.5},
                   {"sentence": "B", "score": 0.5, "type": "post"}]
        everything, headlines = mod.convert_fiqa(records)
        self.assertEqual(everything, [("B", "positive")])  # conflicting repeats of "A" dropped
        self.assertEqual(headlines, [("A", "positive")])


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = create_app().test_client()
        response = cls.client.post("/api/samples", headers=H)
        assert response.status_code == 201, response.data
        cls.q1, cls.q2 = response.get_json()["ids"]

    def test_analysis_and_comparison(self):
        q1 = self.client.get("/api/documents/%d" % self.q1).get_json()
        q2 = self.client.get("/api/documents/%d" % self.q2).get_json()
        self.assertGreater(q1["stats"]["net_tone"], 0)
        self.assertLess(q2["stats"]["net_tone"], 0)
        self.assertIn("Covenant or default", {f["category"] for f in q2["risks"]})
        self.assertTrue(q2["summary"] and q2["themes"])

    def test_grounded_answer_and_refusal(self):
        url = "/api/documents/%d/ask" % self.q2
        good = self.client.post(url, headers=H, json={"question": "What happened to net debt?"}).get_json()
        self.assertTrue(good["supported"])
        self.assertIn("455", good["answer"])
        bad = self.client.post(url, headers=H, json={"question": "Who won the football match?"}).get_json()
        self.assertFalse(bad["supported"])

    def test_every_suggested_question_is_answered(self):
        url = "/api/documents/%d/ask" % self.q2
        for question in ("What does management say about next quarter?", "What happened to revenue?",
                         "How did net debt change?", "What pressured margins?", "Are there legal or tax issues?"):
            reply = self.client.post(url, headers=H, json={"question": question}).get_json()
            self.assertTrue(reply["supported"], question)
            if "revenue" in question:
                self.assertIn("798", reply["answer"])
            if "tax" in question:
                self.assertIn("38 crore", reply["answer"])

    def test_upload_and_validation(self):
        text = b"Outlook\n\nRevenue grew 10% this year. We expect margins to improve next year. Debt fell sharply."
        ok = self.client.post("/api/documents", headers=H, data={"file": (io.BytesIO(text), "note.txt")})
        self.assertEqual(ok.status_code, 201)
        for name, body, code in (("a.exe", b"x", 422), ("empty.txt", b"", 422), ("broken.pdf", b"nope", 422)):
            r = self.client.post("/api/documents", headers=H, data={"file": (io.BytesIO(body), name)})
            self.assertEqual(r.status_code, code, name)
        self.assertEqual(self.client.delete("/api/documents/%d" % ok.get_json()["ids"][0], headers=H).status_code, 200)

    def test_exports_and_evaluation(self):
        pdf = self.client.get("/api/documents/%d/report.pdf" % self.q2)
        self.assertTrue(pdf.data.startswith(b"%PDF"))
        self.assertEqual(self.client.get("/api/documents/%d/sentences.csv" % self.q2).status_code, 200)
        report = self.client.get("/api/evaluation").get_json()
        self.assertGreaterEqual(report["retrieval"]["hit_rate"], 0.9)

    def test_requests_from_other_sites_are_refused(self):
        self.assertEqual(self.client.post("/api/samples").status_code, 403)
        self.assertEqual(self.client.get("/api/status", headers={"Host": "evil.example"}).status_code, 400)


if __name__ == "__main__":
    unittest.main()
