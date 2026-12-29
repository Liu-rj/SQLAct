# Modified from WebArena and AgentOccam (Apache License 2.0) for SQLAct; see NOTICE.
"""base class for evaluation"""
# answer string match
import collections
import html
import importlib
import json
import time
import urllib
from pathlib import Path
from typing import Any, Tuple, Union, Optional

from beartype import beartype
import nltk
# nltk.download('punkt')
from nltk.tokenize import word_tokenize  # type: ignore

from playwright.sync_api import CDPSession, Page
from playwright.sync_api import Error as PlaywrightError

from browser_env.actions import Action
from browser_env.utils import StateInfo
from evaluation_harness.helper_functions import (
    PseudoPage,
    gitlab_get_project_memeber_role,
    llm_fuzzy_match,
    llm_ua_match,
    reddit_get_post_url,
    shopping_get_latest_order_url,
    shopping_get_sku_latest_review_author,
    shopping_get_sku_latest_review_rating,
)

Trajectory = list[Union[Action, StateInfo]]


def _log_excerpt(value: str, max_chars: int = 500) -> str:
    """Return a bounded single-line value for evaluator diagnostics."""
    compact = " ".join(value.split())
    if len(compact) <= max_chars:
        return compact
    return f"{compact[:max_chars]}... [{len(compact) - max_chars} chars truncated]"


def _log_full_selected(url: str, locator: str, text: str) -> None:
    """Print the whole text a program_html check read (the previews are cut at 500 characters and lose line
    breaks), so a run can be rescored later against corrected required contents."""
    print("[program_html selected element full] "
          + json.dumps({"url": url, "locator": locator, "text": text[:200000]}, ensure_ascii=False))


class Evaluator(object):
    def __init__(self, eval_tag: str = "") -> None:
        self.eval_tag = eval_tag

    @beartype
    def __call__(
        self,
        trajectory: Trajectory,
        config_file: Path | str,
        page: Page | PseudoPage,
        client: CDPSession,
    ) -> float:
        raise NotImplementedError

    @staticmethod
    def get_last_action(trajectory: Trajectory) -> Action:
        try:
            # is_bearable(trajectory[-1], Action)
            last_action = trajectory[-1]
        except Exception:
            raise ValueError(
                "The last element of trajectory should be an action, add a fake stop action if needed"
            )

        return last_action  # type: ignore[return-value]

    @staticmethod
    def get_last_state(trajectory: Trajectory) -> StateInfo:
        try:
            # is_bearable(trajectory[-2], StateInfo)
            last_state = trajectory[-2]
        except Exception:
            raise ValueError(
                "The second last element of trajectory should be a state, add a fake stop action if needed"
            )

        return last_state  # type: ignore[return-value]


class StringEvaluator(Evaluator):
    """Check whether the answer is correct with:
    exact match: the answer is exactly the same as the reference answer
    must include: each phrase in the reference answer must be included in the answer
    fuzzy match: the answer is similar to the reference answer, using LLM judge
    """

    @staticmethod
    @beartype
    def clean_answer(answer: str) -> str:
        answer = answer.strip()
        if answer.startswith("'") and answer.endswith("'"):
            answer = answer[1:-1]
        elif answer.startswith('"') and answer.endswith('"'):
            answer = answer[1:-1]
        return answer.lower()

    @staticmethod
    @beartype
    def exact_match(ref: str, pred: str) -> float:
        return float(
            StringEvaluator.clean_answer(pred)
            == StringEvaluator.clean_answer(ref)
        )

    @staticmethod
    @beartype
    def must_include(ref: str, pred: str, tokenize: bool = False) -> float:
        clean_ref = StringEvaluator.clean_answer(ref)
        clean_pred = StringEvaluator.clean_answer(pred)
        # tokenize the answer if the ref is a single word
        # prevent false positive (e.g, 0)
        if " |or| " in clean_ref or " |OR| " in clean_ref:
            refs = clean_ref.split(" |or| ") if " |or| " in clean_ref else clean_ref.split(" |OR| ")
            refs = [r.strip() for r in refs]
            for r in refs:
                if (
                    tokenize
                    and len(r) == 1
                    and len(word_tokenize(r)) == 1
                ):
                    tok_pred = word_tokenize(r)
                    if r in tok_pred:
                        return float(r in tok_pred)
                else:
                    if r in clean_pred:
                        return float(r in clean_pred)
            return 0.0
        if (
            tokenize
            and len(clean_ref) == 1
            and len(word_tokenize(clean_ref)) == 1
        ):
            tok_pred = word_tokenize(clean_pred)
            return float(clean_ref in tok_pred)
        else:
            return float(clean_ref in clean_pred)

    @staticmethod
    @beartype
    def fuzzy_match(ref: str, pred: str, intent: str) -> float:
        return llm_fuzzy_match(pred, ref, intent)

    @staticmethod
    @beartype
    def ua_match(ref: str, pred: str, intent: str) -> float:
        return llm_ua_match(pred, ref, intent)

    def __call__(
        self,
        trajectory: Trajectory,
        config_file: Path | str,
        page: Page | PseudoPage | None = None,
        client: CDPSession | None = None,
    ) -> float:
        with open(config_file, "r") as f:
            configs = json.load(f)

        last_action = self.get_last_action(trajectory)
        pred = self.clean_answer(last_action["answer"])

        score = 1.0
        for approach, value in configs["eval"]["reference_answers"].items():
            match approach:
                case "exact_match":
                    score *= self.exact_match(ref=value, pred=pred)

                case "must_include":
                    assert isinstance(value, list)
                    must_include_score = 0.
                    for must_value in value:
                        must_include_score += self.must_include(
                            ref=must_value,
                            pred=pred,
                            tokenize=(len(value) == 1),
                        )
                    must_include_score /= len(value)
                    score *= must_include_score
                case "fuzzy_match":
                    intent = configs["intent"]
                    if value == "N/A":
                        # if the instruction only asks the model to generate N/A when encountering an unachievable task
                        # without more concrete reasons
                        score *= self.exact_match(ref=value, pred=pred)
                        # if the instruction also asks the model to generate the reason why the task is unachievable
                        # this should be the default as it will prevent false positive N/A`
                        if score != 1:
                            score = 1.0 * self.ua_match(
                                intent=configs["intent"],
                                ref=configs["eval"]["string_note"],
                                pred=pred,
                            )
                    else:
                        if isinstance(value, list):
                            fuzzy_match_value = "; ".join(value)
                        else:
                            fuzzy_match_value = value
                        fuzzy_match_score = self.fuzzy_match(
                            ref=fuzzy_match_value, pred=pred, intent=intent
                        )
                        score *= fuzzy_match_score
        return score


class URLEvaluator(Evaluator):
    """Check URL matching"""

    @beartype
    def __call__(
        self,
        trajectory: Trajectory,
        config_file: Path | str,
        page: Page | PseudoPage,
        client: CDPSession | None = None,
    ) -> float:
        with open(config_file, "r") as f:
            configs = json.load(f)

        def clean_url(url: str) -> str:
            url = str(url)
            url = url.rstrip("/")
            url = url.lower()
            return url

        def parse_url(url: str) -> tuple[str, dict[str, list[str]]]:
            """Parse a URL into its base, path, and query components."""
            parsed_url = urllib.parse.urlparse(url)
            base_path = parsed_url.netloc + parsed_url.path
            query = urllib.parse.parse_qs(parsed_url.query)
            return base_path, query

        def parse_urls(
            urls: list[str],
        ) -> tuple[list[str], dict[str, set[str]]]:
            """Parse a list of URLs."""
            base_paths = []
            queries = collections.defaultdict(set)
            for url in urls:
                base_path, query = parse_url(url)
                base_paths.append(base_path)
                for k, v in query.items():
                    queries[k].update(v)
            return base_paths, queries

        pred = clean_url(page.url)
        matching_rule = configs["eval"].get("url_note", "GOLD in PRED")
        if matching_rule == "GOLD in PRED":
            if "or" in configs["eval"].keys():
                or_ref_urls_list = [configs["eval"]["reference_url"]] + [item["reference_url"] for item in configs["eval"]["or"]]
            else:
                or_ref_urls_list = [configs["eval"]["reference_url"]]
            or_score_list = []
            for or_ref_urls in or_ref_urls_list:
                ref_urls = or_ref_urls.split(" |OR| ")
                ref_urls = [clean_url(url) for url in ref_urls]
                ref_base_paths, ref_queries = parse_urls(ref_urls)
                pred_base_paths, pred_query = parse_url(pred)

                base_score = float(
                    any(
                        [
                            ref_base_path in pred_base_paths
                            for ref_base_path in ref_base_paths
                        ]
                    )
                )
                query_score = 1.0
                for k, possible_values in ref_queries.items():
                    query_score *= float(
                        any(
                            possible_ref_value in pred_query.get(k, [])
                            for possible_ref_value in possible_values
                        )
                    )
                or_score_list.append(base_score * query_score)
            score = max(or_score_list)

        else:
            raise ValueError(f"Unknown matching rule: {matching_rule}")

        return score


# A GitLab project still being imported (made from a template, or a fork)
# answers with its /-/import page, which reloads itself 5 s after it loads.
# A page load the evaluator starts while the browser is still on such a page can
# fail with net::ERR_ABORTED, so it is tried again for up to this many seconds:
# imports of templates and of small forks finish within a few seconds.
IMPORT_RETRY_SEC = 30


def _gitlab_import_page(landed: str, target: str) -> bool:
    """Whether a load of target ended on a GitLab /-/import page instead."""
    path = landed.split("?")[0].split("#")[0].rstrip("/")
    return path.endswith("/-/import") and not target.rstrip("/").endswith("/-/import")


def _load_target(page, url: str) -> None:
    """Open a target URL and let it render before its locators run.

    Pages can finish rendering by script after the load event (Magento Admin's
    product form fills its stock and variant fields after its XHRs return), so
    wait for network idle, at most 10 s, and never less than the original 3 s.

    A load aborted with net::ERR_ABORTED, or ending on a GitLab /-/import page
    the target is not, is tried again every second for up to IMPORT_RETRY_SEC;
    after that the last load stands (an aborted one raises, as before).
    """
    deadline = time.monotonic() + IMPORT_RETRY_SEC
    while True:
        try:
            page.goto(url)
        except PlaywrightError as error:
            if "net::ERR_ABORTED" not in str(error) or time.monotonic() >= deadline:
                raise
            time.sleep(1)
            continue
        if not _gitlab_import_page(page.url, url) or time.monotonic() >= deadline:
            break
        time.sleep(1)
    started = time.monotonic()
    try:
        page.wait_for_load_state("networkidle", timeout=10000)
    except Exception:
        pass
    time.sleep(max(0.0, 3 - (time.monotonic() - started)))


class HTMLContentEvaluator(Evaluator):
    """Check whether the contents appear in the page"""

    @beartype
    def __call__(
        self,
        trajectory: Trajectory,
        config_file: Path | str,
        page: Page | PseudoPage,
        client: CDPSession | None = None,
    ) -> float:
        with open(config_file, "r") as f:
            configs = json.load(f)

        targets = configs["eval"]["program_html"]

        score = 1.0
        settled = False
        # Load every target from the site, not the browser's HTTP cache: the agent may have viewed the page
        # shortly before (GitLab serves /-/raw/ files with max-age=60), and a cached copy hides its later edits.
        if hasattr(page, "set_extra_http_headers"):
            page.set_extra_http_headers({"Cache-Control": "no-cache"})
        for target in targets:
            if "or" in target.keys():
                or_target_list = [target] + [t for t in target["or"]]
            else:
                or_target_list = [target]
            or_score_list = []
            for or_target in or_target_list:
                target_url: str = or_target["url"]  # which url to check
                if target_url.startswith("func"):
                    func = target_url.split("func:")[1]
                    func = func.replace("__last_url__", page.url)
                    target_url = eval(func)

                locator: str = or_target["locator"]  # js element locator

                # navigate to that url
                if target_url != "last":
                    _load_target(page, target_url)
                elif not settled:
                    # The agent's last page may still be rendering by script
                    # (e.g. Magento Admin forms and grids); let it settle once.
                    try:
                        page.wait_for_load_state("networkidle", timeout=10000)
                    except Exception:
                        pass
                    settled = True

                def _select_element() -> str:
                    """Evaluate the target's locator against the current page."""
                    # empty, use the full page
                    if not locator.strip():
                        return page.content()
                    # use JS to select the element
                    if locator.startswith("document.") or locator.startswith(
                        "[...document."
                    ):
                        if "prep_actions" in or_target:
                            try:
                                for prep_action in or_target["prep_actions"]:
                                    page.evaluate(f"() => {prep_action}")
                            except Exception:
                                pass
                        try:
                            selected = str(page.evaluate(f"() => {locator}"))
                            return selected if selected else ""
                        except Exception:
                            # the page is wrong, return empty
                            return ""
                    # run program to call API
                    if locator.startswith("func:"):  # a helper function
                        func = locator.split("func:")[1]
                        func = func.replace("__page__", "page")
                        return eval(func)
                    raise ValueError(f"Unknown locator: {locator}")

                selected_element = html.unescape(_select_element())
                _log_full_selected(target_url, locator, selected_element)

                if "exact_match" in or_target["required_contents"]:
                    required_contents = or_target["required_contents"]["exact_match"]
                    cur_score = StringEvaluator.exact_match(
                        ref=required_contents, pred=selected_element
                    )
                    or_score_list.append(cur_score)
                    print(
                        f"[exact match] {cur_score}, selected element preview: "
                        f"{_log_excerpt(selected_element)}, required contents: "
                        f"{required_contents}"
                    )
                elif "must_include" in or_target["required_contents"]:
                    required_contents = or_target["required_contents"]["must_include"]
                    assert isinstance(required_contents, list)

                    def _must_include_scores(element_text: str) -> list:
                        scores = []
                        for content in required_contents:
                            content_or = content.split(" |OR| ")
                            cur_score = any(
                                [
                                    StringEvaluator.must_include(
                                        ref=content,
                                        pred=element_text,
                                        tokenize=False,
                                    )
                                    for content in content_or
                                ]
                            )
                            scores.append(cur_score)
                            print(
                                f"[must include] {cur_score}, selected element preview: "
                                f"{_log_excerpt(element_text)}, required contents: "
                                f"{content_or}"
                            )
                        return scores

                    content_score_list = _must_include_scores(selected_element)

                    # Paginated listings may place later items on subsequent
                    # pages; targets opt into checking them with pagination:
                    # true and may name the pager control with next_page_locator.
                    next_locator = or_target.get(
                        "next_page_locator", "a[rel='next']"
                    )
                    page_advances = 0
                    while (
                        or_target.get("pagination")
                        and not all(content_score_list)
                        and page_advances < 5
                    ):
                        try:
                            next_href = page.evaluate(
                                "() => { const n = document.querySelector("
                                + json.dumps(next_locator)
                                + "); return n ? n.href : null; }"
                            )
                        except Exception:
                            next_href = None
                        if not next_href:
                            break
                        _load_target(page, next_href)
                        selected_element = html.unescape(_select_element())
                        _log_full_selected(next_href, locator, selected_element)
                        content_score_list = _must_include_scores(selected_element)
                        page_advances += 1

                    or_score_list.append(sum(content_score_list)/len(content_score_list))
                else:
                    raise ValueError(
                        f"Unknown required_contents: {or_target['required_contents'].keys()}"
                    )
            or_score = max(or_score_list)
            score *= or_score

        return score


class EvaluatorComb:
    def __init__(self, evaluators: list[Evaluator]) -> None:
        self.evaluators = evaluators

    @beartype
    def __call__(
        self,
        trajectory: Trajectory,
        config_file: Path | str,
        page: Optional[Page | PseudoPage] = None,
        client: Optional[CDPSession] = None,
    ) -> float:
        score = 1.0
        for evaluator in self.evaluators:
            cur_score = evaluator(trajectory, config_file, page, client)
            score *= cur_score
        return score


@beartype
def evaluator_router(config_file: Path | str) -> EvaluatorComb:
    """Router to get the evaluator class"""
    with open(config_file, "r") as f:
        configs = json.load(f)

    eval_types = configs["eval"]["eval_types"]
    evaluators: list[Evaluator] = []
    for eval_type in eval_types:
        match eval_type:
            case "string_match":
                evaluators.append(StringEvaluator())
            case "url_match":
                evaluators.append(URLEvaluator())
            case "program_html":
                evaluators.append(HTMLContentEvaluator())
            case _:
                raise ValueError(f"eval_type {eval_type} is not supported")

    return EvaluatorComb(evaluators)
