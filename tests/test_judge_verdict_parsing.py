import unittest
from types import SimpleNamespace
from unittest.mock import patch

import litellm

from evaluation_harness.helper_functions import (
    _ask_judge,
    _parse_judge_verdict,
    get_judge_calls,
    llm_fuzzy_match,
    llm_ua_match,
    reset_judge_calls,
)


class ParseJudgeVerdictTest(unittest.TestCase):
    def test_clean_json(self):
        self.assertEqual(
            _parse_judge_verdict(
                '{"verdict": "correct", "explanation": "matches"}',
                {"correct", "incorrect"},
            ),
            ("correct", "matches"),
        )

    def test_fenced_json(self):
        text = '```json\n{"verdict": "incorrect", "explanation": "wrong"}\n```'
        self.assertEqual(
            _parse_judge_verdict(text, {"correct", "incorrect"}),
            ("incorrect", "wrong"),
        )

    def test_prose_wrapped_json(self):
        text = 'Judgement follows.\n{"verdict": "same", "explanation": "aligned"}\nEnd.'
        self.assertEqual(
            _parse_judge_verdict(text, {"same", "different"}), ("same", "aligned")
        )

    def test_verdict_value_is_case_insensitive(self):
        self.assertEqual(
            _parse_judge_verdict('{"verdict": "Correct"}', {"correct"}), ("correct", "")
        )

    def test_unknown_verdict_returns_none(self):
        self.assertEqual(
            _parse_judge_verdict('{"verdict": "unknown"}', {"correct", "incorrect"}),
            (None, ""),
        )

    def test_non_json_returns_none(self):
        self.assertEqual(
            _parse_judge_verdict("correct. the values match fully.", {"correct"}),
            (None, ""),
        )

    def test_malformed_json_returns_none(self):
        self.assertEqual(
            _parse_judge_verdict("{verdict: correct}", {"correct"}), (None, "")
        )


class JudgeWrapperTest(unittest.TestCase):
    @staticmethod
    def _run(func, response, args):
        with patch(
            "evaluation_harness.helper_functions._ask_judge",
            return_value=response,
        ):
            return func(*args)

    def test_fuzzy_json_correct(self):
        score = self._run(llm_fuzzy_match, '{"verdict": "correct", "explanation": "both key points included"}', ("21 orders, $1234.50", "21 orders; $1234.50 total spend", "how many?"))
        self.assertEqual(score, 1.0)

    def test_fuzzy_json_incorrect(self):
        score = self._run(llm_fuzzy_match, '{"verdict": "incorrect", "explanation": "wrong count"}', ("9 orders", "6 orders", "how many?"))
        self.assertEqual(score, 0.0)

    def test_fuzzy_json_partially_scores_zero(self):
        score = self._run(llm_fuzzy_match, '{"verdict": "partially correct", "explanation": "one of two"}', ("21 orders", "21 orders; $1234.50", "q"))
        self.assertEqual(score, 0.0)

    def test_fuzzy_no_false_negative_from_explanation_phrasing(self):
        score = self._run(llm_fuzzy_match, '{"verdict": "correct", "explanation": "no incorrect information is added"}', ("x", "y", "q"))
        self.assertEqual(score, 1.0)

    def test_fuzzy_legacy_fallback_negative(self):
        score = self._run(llm_fuzzy_match, "incorrect. the count is wrong.", ("9", "6", "q"))
        self.assertEqual(score, 0.0)

    def test_fuzzy_legacy_fallback_positive(self):
        score = self._run(llm_fuzzy_match, "correct. the values match.", ("6", "6", "q"))
        self.assertEqual(score, 1.0)

    def test_ua_json_same(self):
        score = self._run(llm_ua_match, '{"verdict": "same", "explanation": "aligned"}', ("no such order", "no matching order", "q"))
        self.assertEqual(score, 1.0)

    def test_ua_json_different(self):
        score = self._run(llm_ua_match, '{"verdict": "different", "explanation": "unrelated"}', ("x", "y", "q"))
        self.assertEqual(score, 0.0)

    def test_ua_legacy_fallback(self):
        score = self._run(llm_ua_match, "different.", ("x", "y", "q"))
        self.assertEqual(score, 0.0)


class JudgeRateLimitTest(unittest.TestCase):
    """A rate-limited judge call is sent again after a wait; the last refusal is raised."""

    LIMITED = litellm.RateLimitError("slow down", llm_provider="openai", model="judge")

    def _ask(self, outcomes):
        with (
            patch("evaluation_harness.helper_functions.completion", side_effect=outcomes) as call,
            patch("evaluation_harness.helper_functions.time.sleep") as sleep,
        ):
            try:
                return _ask_judge([{"role": "user", "content": "q"}]), call.call_count, sleep.call_count
            except litellm.RateLimitError:
                return "raised", call.call_count, sleep.call_count

    def test_answers_after_a_rate_limit(self):
        reply = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"), finish_reason="stop")])
        self.assertEqual(self._ask([self.LIMITED, reply]), ("ok", 2, 1))

    def test_gives_up_after_the_last_wait(self):
        self.assertEqual(self._ask([self.LIMITED] * 4), ("raised", 4, 3))


class JudgeCallRegistryTest(unittest.TestCase):
    def setUp(self):
        reset_judge_calls()

    def tearDown(self):
        reset_judge_calls()

    def test_records_verdict_explanation_and_score(self):
        with patch(
            "evaluation_harness.helper_functions._ask_judge",
            return_value='{"verdict": "correct", "explanation": "values match"}',
        ):
            llm_fuzzy_match("6 orders", "6 orders", "q")
        calls = get_judge_calls()
        self.assertEqual(len(calls), 1)
        call = calls[0]
        self.assertEqual(call["kind"], "fuzzy_match")
        self.assertEqual(call["verdict"], "correct")
        self.assertEqual(call["explanation"], "values match")
        self.assertEqual(call["score"], 1.0)
        self.assertIn("model", call)
        self.assertEqual(call["reference"], "6 orders")

    def test_records_api_error_and_reraises(self):
        with patch(
            "evaluation_harness.helper_functions._ask_judge",
            side_effect=RuntimeError("empty response"),
        ):
            with self.assertRaises(RuntimeError):
                llm_ua_match("x", "y", "q")
        calls = get_judge_calls()
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["kind"], "ua_match")
        self.assertIn("empty response", calls[0]["error"])

    def test_reset_clears_records(self):
        with patch(
            "evaluation_harness.helper_functions._ask_judge",
            return_value='{"verdict": "same", "explanation": ""}',
        ):
            llm_ua_match("x", "y", "q")
        self.assertEqual(len(get_judge_calls()), 1)
        reset_judge_calls()
        self.assertEqual(get_judge_calls(), [])
