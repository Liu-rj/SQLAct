import json
import tempfile
import unittest
from unittest import mock

from evaluation_harness.evaluators import HTMLContentEvaluator
from evaluation_harness.helper_functions import PseudoPage


PAGE1 = "Tide PODS Spring Meadow Scent HE Turbo Laundry Detergent Pacs"
PAGE2 = "2 Hawaiian Bamboo Orchid Roots #zc50"


class FakePage(PseudoPage):
    """Two wishlist pages linked by a next control."""

    def __init__(self):
        super().__init__(original_page=None, url="http://shop.example/wishlist/")
        self.index = 0
        self.pages = [PAGE1, PAGE2]
        self.gotos = []

    def goto(self, url):
        self.gotos.append(url)
        self.index = 1 if url.endswith("?p=2") else 0

    def evaluate(self, fn):
        if "querySelector" in fn and "next" in fn:
            if self.index == 0:
                return "http://shop.example/wishlist/?p=2"
            return None
        return self.pages[self.index]

    def content(self):
        return self.pages[self.index]


def make_config(pagination, next_locator="a.action.next"):
    target = {
        "url": "http://shop.example/wishlist/",
        "locator": "document.querySelector('.products-grid.wishlist').outerText",
        "required_contents": {"must_include": [PAGE2]},
    }
    if pagination is not None:
        target["pagination"] = pagination
    if next_locator is not None:
        target["next_page_locator"] = next_locator
    tmp = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
    json.dump({"intent": "x", "eval": {"program_html": [target]}}, tmp)
    tmp.close()
    return tmp.name


class ProgramHtmlPaginationTest(unittest.TestCase):
    def evaluate(self, pagination, next_locator="a.action.next"):
        evaluator = HTMLContentEvaluator.__new__(HTMLContentEvaluator)
        with mock.patch("evaluation_harness.evaluators.time.sleep"):
            return evaluator.__call__(
                trajectory=[],
                config_file=make_config(pagination, next_locator),
                page=FakePage(),
            )

    def test_pagination_finds_content_on_later_page(self):
        self.assertEqual(self.evaluate(True), 1.0)

    def test_pagination_uses_default_next_locator(self):
        self.assertEqual(self.evaluate(True, next_locator=None), 1.0)

    def test_opted_out_target_stays_on_first_page(self):
        self.assertEqual(self.evaluate(None), 0.0)
        self.assertEqual(self.evaluate(False), 0.0)


class LastPageSettleTest(unittest.TestCase):
    """The agent's last page may render by script after load (Magento Admin forms)."""

    def evaluate(self, wait_error=None):
        original = mock.Mock()
        original.wait_for_load_state.side_effect = wait_error
        original.evaluate.side_effect = lambda fn: "60.00" if "price" in fn else "Shirt"
        page = PseudoPage(original_page=original, url="http://admin.example/product/edit/id/1/")
        targets = [
            {"url": "last", "locator": "document.querySelector('[name=\"product[price]\"]').value",
             "required_contents": {"exact_match": "60.00"}},
            {"url": "last", "locator": "document.querySelector('[name=\"product[name]\"]').value",
             "required_contents": {"must_include": ["Shirt"]}},
        ]
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tmp:
            json.dump({"intent": "x", "eval": {"program_html": targets}}, tmp)
        evaluator = HTMLContentEvaluator.__new__(HTMLContentEvaluator)
        return evaluator.__call__(trajectory=[], config_file=tmp.name, page=page), original

    def test_last_page_settles_once_before_its_locators(self):
        score, original = self.evaluate()
        self.assertEqual(score, 1.0)
        original.goto.assert_not_called()
        original.wait_for_load_state.assert_called_once_with("networkidle", timeout=10000)

    def test_a_page_that_never_idles_is_still_evaluated(self):
        score, original = self.evaluate(TimeoutError("networkidle timeout"))
        self.assertEqual(score, 1.0)


class FixedUrlLoadTest(unittest.TestCase):
    """A fixed-URL target is fetched fresh and may render by script after load (Magento's product form)."""

    def evaluate(self, wait_error=None):
        original = mock.Mock()
        original.wait_for_load_state.side_effect = wait_error
        original.evaluate.return_value = "0"
        page = PseudoPage(original_page=original, url="http://admin.example/dashboard/")
        target = {"url": "http://admin.example/product/edit/id/350/",
                  "locator": "document.querySelector('[name=\"product[stock]\"]').value",
                  "required_contents": {"exact_match": "0"}}
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tmp:
            json.dump({"intent": "x", "eval": {"program_html": [target]}}, tmp)
        evaluator = HTMLContentEvaluator.__new__(HTMLContentEvaluator)
        with mock.patch("evaluation_harness.evaluators.time.sleep") as sleep:
            score = evaluator.__call__(trajectory=[], config_file=tmp.name, page=page)
        return score, original, sleep

    def test_target_is_fetched_fresh_and_settles_before_its_locator(self):
        score, original, sleep = self.evaluate()
        self.assertEqual(score, 1.0)
        original.set_extra_http_headers.assert_called_once_with({"Cache-Control": "no-cache"})
        original.goto.assert_called_once_with("http://admin.example/product/edit/id/350/")
        original.wait_for_load_state.assert_called_once_with("networkidle", timeout=10000)
        # A page that idles at once still gets the 3 s of the original benchmark.
        self.assertAlmostEqual(sleep.call_args.args[0], 3, delta=0.5)

    def test_a_target_that_never_idles_is_still_evaluated(self):
        score, _original, _sleep = self.evaluate(TimeoutError("networkidle timeout"))
        self.assertEqual(score, 1.0)


if __name__ == "__main__":
    unittest.main()
