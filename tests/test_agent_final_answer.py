import pandas as pd
import unittest

from sqlact.agent import Agent


class FakeLLM:
    def __init__(self, response="synthesized answer"):
        self.response = response
        self.prompts = []

    def generate(self, prompt="", system_prompt=None, **kwargs):
        self.prompts.append((system_prompt + "\n" if system_prompt else "") + prompt)
        return self.response


def _agent_with_llm(response="synthesized answer"):
    agent = Agent.__new__(Agent)
    agent.llm = FakeLLM(response)
    return agent


class FormatFinalAnswerTest(unittest.TestCase):
    def test_single_cell_unwraps_to_untruncated_scalar(self):
        long_name = "A" * 200 + " Color Mist 1624"
        result = pd.DataFrame([{"product_name": long_name}])
        self.assertEqual(Agent._format_final_answer(result), long_name)

    def test_integral_float_formats_as_int(self):
        self.assertEqual(Agent._format_final_answer(pd.DataFrame([{"total": 0.0}])), "0")
        self.assertEqual(Agent._format_final_answer(pd.DataFrame([{"count": 21.0}])), "21")
        self.assertEqual(Agent._format_final_answer(pd.DataFrame([{"total": 47.41}])), "47.41")

    def test_multi_row_table_keeps_full_values(self):
        long_name = "B" * 200
        result = pd.DataFrame(
            [{"name": long_name, "price": 1.5}, {"name": "short", "price": 2.0}]
        )
        text = Agent._format_final_answer(result)
        self.assertIn(long_name, text)
        self.assertNotIn("...", text)

    def test_wide_table_keeps_long_text_contiguous(self):
        """Wide tables must not line-wrap inside verbatim text."""
        sentence = (
            "They run small, so order one size up. "
            "Padding to make the row realistically wide enough to wrap."
        )
        result = pd.DataFrame(
            [{"reviewer": "k.d.", "rating": 2, "summary": "So cute",
              "content": sentence}]
        )
        self.assertIn(sentence, Agent._format_final_answer(result))

    def test_embedded_quotes_survive_unescaped(self):
        """Both quote characters must stay verbatim (no JSON/backslash escaping)."""
        text = '''For the $176 I paid, there isn't a fax component. I guess the "PLUS" part of it's name.'''
        result = pd.DataFrame([{"content": text, "rating": 1}, {"content": "x", "rating": 5}])
        self.assertIn(text, Agent._format_final_answer(result))

    def test_non_dataframe_passthrough(self):
        self.assertEqual(Agent._format_final_answer("N/A"), "N/A")
        self.assertEqual(Agent._format_final_answer("Task completed in browser"), "Task completed in browser")



class SynthesizeAnswerTest(unittest.TestCase):
    def test_non_empty_result_keeps_evidence_out_of_answer(self):
        agent = _agent_with_llm("The size is 16x24.")
        result = pd.DataFrame([{"product_name": 'Frame Size16"x24" Color Mist'}])
        text = agent._synthesize_answer("size of the frame?", result)
        self.assertEqual(text, 'The size is 16x24.')
        self.assertIn("size of the frame?", agent.llm.prompts[0])
        self.assertIn('Frame Size16"x24" Color Mist', agent.llm.prompts[0])

    def test_empty_result_returns_synthesis_only(self):
        agent = _agent_with_llm("0")
        text = agent._synthesize_answer("how much refund?", pd.DataFrame())
        self.assertEqual(text, "0")
        self.assertIn("(empty result)", agent.llm.prompts[0])

    def test_synthesis_prompt_includes_executed_query(self):
        agent = _agent_with_llm("N/A")
        text = agent._synthesize_answer(
            "total cost of my latest processing order?",
            pd.DataFrame(),
            sql_text="SELECT grand_total FROM orders WHERE status = 'Processing'",
        )
        self.assertEqual(text, "N/A")
        self.assertIn(
            "WHERE status = 'Processing'", agent.llm.prompts[0]
        )

    def test_empty_result_falls_back_to_na_when_llm_fails(self):
        agent = _agent_with_llm("")
        self.assertEqual(agent._synthesize_answer("refund?", pd.DataFrame()), "N/A")

    def test_non_empty_result_falls_back_to_mechanical_when_llm_fails(self):
        agent = _agent_with_llm("")
        result = pd.DataFrame([{"total": 47.41}])
        self.assertEqual(agent._synthesize_answer("total?", result), "47.41")

    def test_large_result_skips_prose_synthesis_without_dropping_rows(self):
        agent = _agent_with_llm("should not be called")
        result = pd.DataFrame({"name": ["product-" + "x" * 80 for _ in range(200)]})
        text = agent._synthesize_answer("list products", result)
        self.assertEqual(len(agent.llm.prompts), 0)
        self.assertEqual(text.count("product-"), 200)

    def test_non_dataframe_skips_llm(self):
        agent = _agent_with_llm("unused")
        self.assertEqual(agent._synthesize_answer("t", "N/A"), "N/A")
        self.assertEqual(agent.llm.prompts, [])


if __name__ == "__main__":
    unittest.main()


class NumericAnswerTest(unittest.TestCase):
    def test_binary_float_noise_is_removed_without_losing_precision(self):
        fmt = Agent._format_final_answer
        self.assertEqual(fmt(pd.DataFrame([{"total": 32.410000000000004}])), "32.41")
        self.assertEqual(fmt(pd.DataFrame([{"total": 845.4899999999999}])), "845.49")
        self.assertEqual(fmt(pd.DataFrame([{"total": 359.546}])), "359.546")
        rows = fmt(pd.DataFrame([{"month": "2023-03", "spent": 83.30999999999999}, {"month": "2023-02", "spent": 1.0}]))
        self.assertIn("spent: 83.31", rows)
        self.assertIn("spent: 1}", rows)

    def test_numeric_scalar_is_answered_without_prose(self):
        agent = _agent_with_llm("You spent $0.0.")
        self.assertEqual(agent._synthesize_answer("how much?", pd.DataFrame([{"spent": 0.0}])), "0")
        self.assertEqual(agent._synthesize_answer("how much?", pd.DataFrame([{"spent": 32.410000000000004}])), "32.41")
        self.assertEqual(agent.llm.prompts, [])

    def test_text_and_null_scalars_still_use_synthesis(self):
        agent = _agent_with_llm("16x24")
        agent._synthesize_answer("size?", pd.DataFrame([{"name": 'Frame 16"x24"'}]))
        agent._synthesize_answer("total?", pd.DataFrame([{"total": None}]))
        agent._synthesize_answer("in stock?", pd.DataFrame([{"ok": True}]))
        self.assertEqual(len(agent.llm.prompts), 3)


class NullAggregateAnswerTest(unittest.TestCase):
    def test_all_null_result_follows_the_empty_result_rule(self):
        agent = _agent_with_llm("0")
        text = agent._synthesize_answer("how much did I spend?", pd.DataFrame([{"spent": float("nan")}]))
        self.assertEqual(text, "0")
        self.assertIn("(empty result)", agent.llm.prompts[0])
        self.assertEqual(_agent_with_llm("")._synthesize_answer("x?", pd.DataFrame([{"a": None}])), "N/A")


class TextFloatNoiseTest(unittest.TestCase):
    """Numbers that SQL printed into text (CAST(sum AS VARCHAR)) carry binary-float noise."""

    def test_noise_inside_text_cells_is_cleaned(self):
        fmt = Agent._format_final_answer
        self.assertEqual(fmt(pd.DataFrame([{"answer": "[96.40000000000002, 64.12]"}])), "[96.4, 64.12]")
        self.assertEqual(fmt(pd.DataFrame([{"answer": "[12.600000000000001, 45.279999999999994]"}])), "[12.6, 45.28]")
        rows = fmt(pd.DataFrame([{"label": "total -0.30000000000000004 USD", "n": 1}, {"label": "x", "n": 2}]))
        self.assertIn("label: total -0.3 USD", rows)

    def test_legitimate_numbers_in_text_are_untouched(self):
        for text in [
            "0.10", "1.0000001", "359.546", "3.14159265358979", "order 000000123", "SKU MH01-XS-0000001",
            "1000000000000001", "1.0000000000000002e-05", "version 1.2.30000000000000004", "10.0.0.1",
        ]:
            self.assertEqual(Agent._format_final_answer(pd.DataFrame([{"v": text}])), text)

    def test_noise_is_cleaned_in_the_answer_step_input_and_its_answer(self):
        agent = _agent_with_llm("[96.40000000000002, 64.12]")
        text = agent._synthesize_answer("discounts?", pd.DataFrame([{"answer": "[96.40000000000002, 64.12]"}]))
        self.assertEqual(text, "[96.4, 64.12]")
        self.assertIn("Result:\n[96.4, 64.12]", agent.llm.prompts[0])


class LongTextAnswerTest(unittest.TestCase):
    """A few rows of long text still reach the answer step, e.g. a whole README."""

    def test_few_long_rows_are_read_by_the_answer_step(self):
        readme = "Intro. " * 2800 + "Run mkdir /opt/x && cd /opt/x first. " + "More. " * 600
        agent = _agent_with_llm("mkdir /opt/x && cd /opt/x")
        result = pd.DataFrame([{"content": readme}, {"content": readme}])
        self.assertGreater(len(Agent._format_final_answer(result)), 12_000)
        text = agent._synthesize_answer("first command?", result)
        self.assertEqual(text, "mkdir /opt/x && cd /opt/x")
        self.assertEqual(agent.llm.prompts[0].count(readme), 2)
        self.assertNotIn("more characters not shown", agent.llm.prompts[0])

    def test_longest_cells_are_cut_with_a_marker(self):
        agent = _agent_with_llm("answer")
        result = pd.DataFrame([{"path": "README.md", "content": "y" * 150_000}])
        agent._synthesize_answer("what does it say?", result)
        prompt = agent.llm.prompts[0]
        self.assertIn("path: README.md, content: " + "y" * 1000, prompt)
        self.assertIn(f"[... {150_000 - (60_000 - len('README.md'))} more characters not shown]", prompt)
        self.assertLess(len(prompt), 75_000)

    def test_cell_cap_keeps_short_cells_whole(self):
        self.assertIsNone(Agent._cell_cap([10, 20], 100))
        self.assertEqual(Agent._cell_cap([10, 100, 100], 150), 70)
        self.assertEqual(Agent._cell_cap([], 100), None)
