import importlib.util
import json
import math
import unittest
from pathlib import Path
from unittest.mock import patch

from evaluate import audit_bleu, evaluate, plain_text, report_pairs, score, tokenize
from generate import (PLAN_SCHEMA, assemble_plan, observations, plan_review_flags,
                      render, render_compact, run)


EXAMPLES = Path(__file__).resolve().parent / "examples"


def example(suffix):
    path = EXAMPLES / ("congest_1046" + suffix)
    if not path.exists():
        raise unittest.SkipTest("Optional local experiment file required: " + path.name)
    return json.loads(path.read_text(encoding="utf-8"))


class EvaluationTests(unittest.TestCase):
    def test_exact_and_disjoint(self):
        text = "Node 9 lost 43.65% of packets."
        exact = score(text, text)
        disjoint = score(text, "All queues remained empty.")
        for key in ("rouge1_f1", "rouge2_f1", "rougeL_f1", "bleu4"):
            self.assertEqual(exact[key], 100)
            self.assertEqual(disjoint[key], 0)
        self.assertEqual(tokenize("43.65% 322.92"), ["43.65%", "322.92"])

    def test_clipped_counts_and_order(self):
        result = score("a a b c", "a b a d")
        self.assertEqual(result["rouge1_f1"], 75)
        self.assertEqual(result["rouge2_f1"], 33.3333)
        self.assertEqual(result["rougeL_f1"], 50)
        # One matched bigram, no matched trigrams or four-grams.
        expected = 100 * ((3/4) * (1/3) * (0.5/2) * (0.25/1)) ** 0.25
        self.assertAlmostEqual(result["bleu4"], expected, places=4)
        self.assertEqual(score("a a a a", "a b c d")["rouge1_f1"], 25)

    def test_shorter_candidate(self):
        result = score("a b c d", "a b c d e")
        self.assertEqual(result["rouge1_precision"], 100)
        self.assertEqual(result["rouge1_recall"], 80)
        self.assertAlmostEqual(result["bleu4"], 100 * math.exp(-0.25), places=4)

    def test_only_reports_are_scored(self):
        ref = dict(group="example", language="en", origin="fixture", reference="a b c d")
        data = dict(group="example", prompt=ref["reference"], report="e f g h")
        self.assertEqual(evaluate(data, ref)[0]["bleu4"], 0)
        data["initial"] = dict(report=ref["reference"])
        self.assertEqual([r["bleu4"] for r in evaluate(data, ref)], [100, 0])
        with self.assertRaises(ValueError):
            evaluate(dict(data, group="other"), ref)
        with self.assertRaises(ValueError):
            evaluate(dict(data, report=""), ref)

    def test_previous_scores_and_prompt_preserved(self):
        data = example(".json")
        self.assertEqual(render(data["nodes"]), data["prompt"])
        self.assertEqual(render_compact(data["nodes"]), example(".compact.json")["prompt"])
        rows = evaluate(data, example(".reference.json"))
        self.assertEqual([row["bleu4"] for row in rows], [3.803, 11.5591])

    def test_plain_text_keeps_content(self):
        raw = "**Title**\n1. **Node 9** lost 43.65%.\n* Note: check alarms."
        self.assertEqual(plain_text(raw), "Title\nNode 9 lost 43.65%.\nNote: check alarms.")


@unittest.skipUnless(importlib.util.find_spec("sacrebleu"), "install requirements-eval.txt")
class BleuAuditTests(unittest.TestCase):
    def test_official_equivalence_and_signatures(self):
        pairs = report_pairs(example(".json"), example(".reference.json"))
        rows = audit_bleu(pairs)
        self.assertEqual([r["same_tokens_bleu4"] for r in rows], [3.803, 11.5591])
        self.assertEqual([r["sacrebleu4"] for r in rows], [1.9151, 9.5894])
        self.assertEqual([rows[1][f"sacrebleu{n}"] for n in (1, 2, 3)], [31.5271, 18.5301, 12.3401])
        self.assertIn("case:mixed|eff:no|tok:13a|smooth:exp", rows[0]["signature"])

    def test_measured_text_accounts_for_four_gram_matches(self):
        ref = example(".reference.json")
        data = example(".structured.json")
        full, = audit_bleu(report_pairs(data, ref))
        facts, = audit_bleu(report_pairs(dict(data, report=data["observations"]), ref))
        self.assertEqual(full["sacrebleu4"], 27.7576)
        self.assertEqual(full["matches_4"], 19)
        self.assertEqual(facts["matches_4"], full["matches_4"])
        self.assertEqual((facts["total_4"], full["total_4"]), (70, 115))

    def test_corpus_not_mean_or_joined_text(self):
        params = dict(variant="report", model="test", reference_origin="fixture")
        pairs = [(dict(params, group="a"), "a b c d e f g h", "a b c d e f g h"),
                 (dict(params, group="b"), "i j k l", "m n o p")]
        row, = audit_bleu(pairs)
        self.assertEqual(row["total_4"], 6)
        self.assertEqual(row["matches_4"], 5)
        expected = 100 * ((8/12) * (7/10) * (6/8) * (5/6)) ** .25
        self.assertAlmostEqual(row["sacrebleu4"], expected, places=4)
        self.assertEqual(row["same_tokens_bleu4"], row["sacrebleu4"])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            audit_bleu(pairs + pairs)
        with self.assertRaisesRegex(ValueError, "same groups"):
            audit_bleu(pairs + [(dict(params, group="a", variant="other"), "x", "y")])


class EvidenceTests(unittest.TestCase):
    def test_paired_prompts(self):
        from generate import render_sample
        sample = dict(prediction="normal", evidence=["Delay is high."], task="Assess.")
        full = json.loads(render_sample(sample))
        raw = json.loads(render_sample(sample, "no_semantic", {"delay": 10}))
        direct = json.loads(render_sample(sample, "no_cot"))
        self.assertEqual(raw, dict(full, evidence={"feature_means": {"delay": 10}}))
        self.assertEqual(direct, dict(full, task=direct["task"]))
        self.assertNotEqual(full["task"], direct["task"])
        self.assertEqual(sample["task"], "Assess.")

    def test_structured_output(self):
        plan = dict(diagnosis="congestion", check="Inspect drops", action="Test shaping.",
                    rollback="Revert if delay worsens")
        with patch("generate.evidence", return_value=example(".json")["nodes"]), \
             patch("generate.generate", return_value={"report": json.dumps(plan)}) as model:
            out = run(".", "congest_1046", "fixture", style="structured")
        self.assertEqual(model.call_args.args[2], PLAN_SCHEMA)
        self.assertIn(out["observations"], out["report"])
        self.assertIn("Inspect drops. Test shaping. Revert if delay worsens.", out["report"])
        self.assertEqual(json.loads(out["model_response"]), plan)
        self.assertEqual(out["review_flags"], [])
        for invalid in ({}, dict(plan, diagnosis="other"), dict(plan, rollback=" ")):
            with self.assertRaises(ValueError):
                assemble_plan("facts", json.dumps(invalid))

    def test_saved_plan_flags_do_not_change_the_report(self):
        data = example(".structured.json")
        with patch("generate.evidence", return_value=data["nodes"]), \
             patch("generate.generate", return_value={"report": data["model_response"]}):
            out = run(".", data["group"], "fixture", style="structured")
        for field in ("report", "prompt", "review_flags", "observations"):
            self.assertEqual(out[field], data[field])
        self.assertEqual(out["review_flags"], ["unverified_percentage:rollback"])
        self.assertIn("below 50%", out["report"])
        self.assertEqual(plan_review_flags(out["model_response"].replace("50%", "50 percent")),
                         out["review_flags"])

    def test_quarters_are_not_whole_window_means(self):
        data = example(".json")
        with patch("generate.evidence", return_value=data["nodes"]), \
             patch("generate.generate", return_value={"report": "Check queues."}):
            out = run(".", data["group"], "fixture", style="grounded")
        for phrase in ("loss rose from 30.92% to 77%", "delay rose from 369.17 to 922.38",
                       "loss rose from 66.25% to 78.25%", "delay fell from 38.5 to 3.71"):
            self.assertIn(phrase, out["observations"])
        self.assertNotIn(data["group"], out["prompt"])
        self.assertEqual(out["report"], out["observations"] + "\n\nCheck queues.")
        self.assertEqual(out["model_response"], "Check queues.")

    def test_single_node_and_flat_change(self):
        fields = {"node loss": [1, 2, 0, 1, 1], "link delay proxy": [7, 0, 0, 14, 14]}
        text = observations({3: {"metrics": fields}})
        self.assertEqual(text.count("Node 3"), 1)
        self.assertIn("node loss stayed at 1%", text)
        self.assertIn("link delay stayed at 14", text)


if __name__ == "__main__":
    unittest.main()
