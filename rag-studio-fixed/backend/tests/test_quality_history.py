"""Pure tests for the answer checker (quality.py) and chat-history references (history.py).
Run:  python -m unittest tests.test_quality_history -v"""
import unittest

from app.history import contextualize, is_followup, prior_doc_ids
from app.quality import STRICT_INSTRUCTION, judge_answer, plan_repair


class Doc:
    def __init__(self, text, source):
        self.page_content, self.metadata = text, {"source": source, "tables_html": []}


SRC = "acme/oncology/2025/yolo.pdf"
DOCS = [Doc("The YOLOv11 model with curriculum learning reached 94.2 percent mAP on the lung nodule dataset.", SRC)]
Q = "How accurate is YOLOv11 on lung nodule detection?"


class JudgeTests(unittest.TestCase):
    def test_good_answer_passes(self):
        a = f"The YOLOv11 model with curriculum learning reached 94.2 percent mAP on the lung nodule dataset. [{SRC}]"
        r = judge_answer(Q, Q, a, DOCS)
        self.assertEqual(r["verdict"], "pass", r["issues"])
        self.assertEqual(r["valid_citations"], [SRC])
        self.assertGreater(r["quality_score"], 0.9)

    def test_invented_number_is_ungrounded(self):
        a = f"The YOLOv11 model with curriculum learning reached 99.7 percent mAP on the lung nodule dataset. [{SRC}]"
        r = judge_answer(Q, Q, a, DOCS)
        self.assertEqual(r["verdict"], "retry")
        self.assertIn("ungrounded", r["issues"])

    def test_fabricated_and_missing_citations(self):
        fab = "The YOLOv11 model with curriculum learning reached 94.2 percent mAP on the lung nodule dataset. [acme/oncology/2025/made_up.pdf]"
        self.assertIn("fabricated_citation", judge_answer(Q, Q, fab, DOCS)["issues"])
        none = "The YOLOv11 model with curriculum learning reached 94.2 percent mAP on the lung nodule dataset."
        self.assertIn("no_valid_citation", judge_answer(Q, Q, none, DOCS)["issues"])

    def test_off_topic_answer_is_low_relevance(self):
        a = f"Satellite imagery from Sentinel-2 supports vegetation monitoring. [{SRC}]"
        self.assertIn("low_relevance", judge_answer(Q, Q, a, DOCS)["issues"])

    def test_honest_abstention_is_never_punished(self):
        r = judge_answer(Q, Q, "The evidence does not contain enough information to answer that.", DOCS)
        self.assertEqual(r["verdict"], "abstain")
        self.assertEqual(r["issues"], [])

    def test_llm_judge_verdict_is_used(self):
        a = f"The YOLOv11 model with curriculum learning reached 94.2 percent mAP on the lung nodule dataset. [{SRC}]"
        r = judge_answer(Q, Q, a, DOCS, llm_judge=lambda q, ans, docs: {"faithful": False, "answers_question": True})
        self.assertIn("llm_unfaithful", r["issues"])
        self.assertEqual(r["verdict"], "retry")


class RepairPlanTests(unittest.TestCase):
    def test_sequence_and_stop(self):
        tried = set()
        self.assertEqual(plan_repair(["low_relevance", "ungrounded"], tried), "widen")
        tried.add("widen")
        self.assertEqual(plan_repair(["low_relevance", "ungrounded"], tried), "strict")
        tried.add("strict")
        self.assertIsNone(plan_repair(["low_relevance", "ungrounded"], tried))

    def test_ungrounded_goes_strict_first(self):
        self.assertEqual(plan_repair(["ungrounded"], set()), "strict")
        self.assertIn("verbatim", STRICT_INSTRUCTION)


HIST = [
    {"role": "user", "content": "How does YOLOv11 with curriculum learning detect lung nodules?"},
    {"role": "assistant", "content": "It trains on easy samples first.", "doc_ids": ["acme_yolov11_nodule_2025", "acme_yolov11_nodule_2025"]},
]


class HistoryTests(unittest.TestCase):
    def test_followup_detection(self):
        self.assertTrue(is_followup("What datasets did it use?", HIST))
        self.assertTrue(is_followup("And the results?", HIST))                       # very short question
        self.assertFalse(is_followup("What are the reported results of the land cover study?", HIST))
        self.assertFalse(is_followup("What datasets did it use?", []))

    def test_heuristic_rewrite_pulls_entities_from_history(self):
        q, n = contextualize("What datasets did it use?", HIST)
        self.assertIn("yolov11", q.lower())
        self.assertEqual(n, 2)

    def test_llm_rewrite_wins_when_available(self):
        q, _ = contextualize("What datasets did it use?", HIST, rewrite_fn=lambda question, turns: "datasets used by the YOLOv11 lung nodule study")
        self.assertEqual(q, "datasets used by the YOLOv11 lung nodule study")

    def test_llm_failure_falls_back_to_heuristic(self):
        q, _ = contextualize("What datasets did it use?", HIST, rewrite_fn=lambda question, turns: None)
        self.assertIn("yolov11", q.lower())

    def test_standalone_question_is_left_alone(self):
        q, n = contextualize("What are the reported results of the land cover study?", HIST)
        self.assertEqual(q, "What are the reported results of the land cover study?")
        self.assertEqual(n, 2)

    def test_prior_doc_ids(self):
        self.assertEqual(prior_doc_ids(HIST), ["acme_yolov11_nodule_2025"])           # de-duplicated
        self.assertEqual(prior_doc_ids([{"role": "user", "content": "hi"}]), [])
        self.assertEqual(prior_doc_ids(None), [])


if __name__ == "__main__":
    unittest.main()
