from __future__ import annotations

import csv
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from rag_utils import load_numbered_module


class PromptingAndEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prompting = load_numbered_module("07_prompting.py", "test_prompting_module")
        cls.sample_package = {
            "retriever": "hybrid",
            "num_sources": 1,
            "context_text": "[Source 1]\nWebsite: Jumia Egypt\nContent: متجر إلكتروني.",
            "sources": [{"rank": 1, "website_name": "Jumia Egypt", "url": "https://example.com"}],
        }

    def test_three_prompt_styles(self):
        for style in ("weak", "better", "strict"):
            messages = self.prompting.build_messages("ما الموقع المناسب؟", self.sample_package, style)
            self.assertEqual(len(messages), 2)
            self.assertEqual(messages[0]["role"], "system")
            self.assertEqual(messages[1]["role"], "user")

    def test_strict_prompt_is_production_default(self):
        messages = self.prompting.build_messages(
            "ما الموقع المناسب؟", self.sample_package
        )
        self.assertEqual(
            messages[0]["content"], self.prompting.SYSTEM_PROMPTS["strict"]
        )

    def test_missing_api_key_is_safe(self):
        with mock.patch.dict("os.environ", {"OPENROUTER_API_KEY": ""}):
            result = self.prompting.generate_answer(
                "ما الموقع المناسب؟", self.sample_package, api_key=""
            )
        self.assertEqual(result.status, "configuration_error")
        self.assertEqual(result.answer, "")
        self.assertIn("OPENROUTER_API_KEY", result.error)

    def test_empty_context_does_not_call_llm(self):
        with mock.patch.object(self.prompting, "call_openrouter") as call:
            result = self.prompting.generate_answer(
                "ما حالة الطقس؟",
                {
                    "retriever": "hybrid",
                    "num_sources": 0,
                    "context_text": "",
                    "sources": [],
                },
                api_key="not-used",
            )
        call.assert_not_called()
        self.assertEqual(result.status, "insufficient_context")
        self.assertTrue(result.answer)

    def test_api_error_is_returned_safely(self):
        with mock.patch.object(
            self.prompting,
            "call_openrouter",
            side_effect=RuntimeError("synthetic API failure"),
        ):
            result = self.prompting.generate_answer(
                "ما الموقع المناسب؟",
                self.sample_package,
                api_key="test-only-placeholder",
            )
        self.assertEqual(result.status, "request_error")
        self.assertIn("synthetic API failure", result.error)
        self.assertEqual(result.answer, "")

    def test_evaluation_outputs_exist(self):
        outputs = PROJECT_DIR / "evaluation" / "outputs"
        expected = [
            "retrieval_results.csv",
            "metrics_summary.csv",
            "alpha_comparison.csv",
            "context_experiments.json",
            "prompt_comparison.json",
            "error_analysis.json",
        ]
        for filename in expected:
            self.assertTrue((outputs / filename).is_file(), filename)

        with (outputs / "metrics_summary.csv").open(encoding="utf-8-sig") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual({row["retriever"] for row in rows}, {"tfidf", "bm25", "semantic", "hybrid"})

        with (PROJECT_DIR / "data" / "runtime_config.json").open(encoding="utf-8") as file:
            runtime = json.load(file)
        self.assertEqual(runtime["retriever"], "hybrid")
        self.assertIn(runtime["hybrid_alpha"], [0.2, 0.35, 0.5, 0.65, 0.8])
        self.assertEqual(runtime["hybrid_alpha"], 0.65)
        self.assertEqual(runtime["prompt_style"], "strict")

        with (outputs / "context_experiments.json").open(encoding="utf-8") as file:
            contexts = json.load(file)
        with (outputs / "prompt_comparison.json").open(encoding="utf-8") as file:
            prompts = json.load(file)
        with (outputs / "error_analysis.json").open(encoding="utf-8") as file:
            analyses = json.load(file)
        self.assertEqual(len(contexts), 5)
        self.assertEqual(
            [row["style"] for row in prompts["comparisons"]],
            ["weak", "better", "strict"],
        )
        self.assertTrue(all(row["output"] for row in prompts["comparisons"]))
        self.assertEqual(len(analyses), 3)


if __name__ == "__main__":
    unittest.main()
