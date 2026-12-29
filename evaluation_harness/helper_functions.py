# Modified from WebArena and AgentOccam (Apache License 2.0) for SQLAct; see NOTICE.
"""Implements helper functions to assist evaluation cases where other evaluators are not suitable."""
import json
import re
import time
from typing import Any
from urllib.parse import urlparse

import openai
import requests
from dotenv import load_dotenv
from playwright.sync_api import Page

from browser_env.env_config import (
    ACCOUNTS,
    SHOPPING,
)
from evaluation_harness.llm_metrics import METRICS_SOURCE_KEY, completion
from runner_utils.llm_config import LLMConfig, resolve_llm_configs


load_dotenv()
_EVALUATOR_CONFIG = resolve_llm_configs({})[1]


def configure_evaluator(settings: LLMConfig) -> None:
    """Configure the judge inside each task subprocess before evaluation."""
    global _EVALUATOR_CONFIG
    _EVALUATOR_CONFIG = settings


def shopping_get_auth_token() -> str:
    response = requests.post(
        url=f"{SHOPPING}/rest/default/V1/integration/admin/token",
        headers={"content-type": "application/json"},
        data=json.dumps(
            {
                "username": ACCOUNTS["shopping_site_admin"]["username"],
                "password": ACCOUNTS["shopping_site_admin"]["password"],
            }
        ),
    )
    token: str = response.json()
    return token


def shopping_get_latest_order_url() -> str:
    """Get the latest order url from the shopping website."""

    header = {
        "Authorization": f"Bearer {shopping_get_auth_token()}",
        "Content-Type": "application/json",
    }

    params = {
        "searchCriteria[sortOrders][0][field]": "created_at",
        "searchCriteria[sortOrders][0][direction]": "DESC",
        "searchCriteria[pageSize]": "1",
    }

    response = requests.get(
        f"{SHOPPING}/rest/V1/orders", params=params, headers=header
    )
    assert response.status_code == 200
    response_obj = response.json()["items"][0]
    order_id = int(response_obj["increment_id"])
    order_url = f"{SHOPPING}/sales/order/view/order_id/{order_id}/"
    return order_url


def shopping_get_sku_latest_review_author(sku: str) -> str:
    """Get the latest review for shopping admin."""
    header = {
        "Authorization": f"Bearer {shopping_get_auth_token()}",
        "Content-Type": "application/json",
    }
    response = requests.get(
        f"{SHOPPING}/rest/V1/products/{sku}/reviews", headers=header, timeout=30
    )
    if response.status_code != 200:
        raise RuntimeError(f"Review evaluation API returned HTTP {response.status_code} for SKU {sku}")
    response_obj = response.json()
    if len(response_obj) == 0:
        return ""
    author: str = response_obj[-1]["nickname"]
    return author


def shopping_get_sku_latest_review_rating(sku: str) -> str:
    """Get the latest review for shopping admin."""
    header = {
        "Authorization": f"Bearer {shopping_get_auth_token()}",
        "Content-Type": "application/json",
    }
    response = requests.get(
        f"{SHOPPING}/rest/V1/products/{sku}/reviews", headers=header, timeout=30
    )
    if response.status_code != 200:
        raise RuntimeError(f"Review evaluation API returned HTTP {response.status_code} for SKU {sku}")
    response_obj = response.json()
    if len(response_obj) == 0:
        return ""
    assert response_obj[0]["ratings"][0]["rating_name"] == "Rating"
    rating: str = str(response_obj[-1]["ratings"][0]["percent"])
    return rating


def reddit_get_post_url(url: str) -> str:
    """Get the post url"""
    # Url is http://domain/f/subreddit/post_id/...
    # get domain, subreddit, post_id
    domain = urlparse(url).netloc
    tok_url = urlparse(url).path.split("/")
    # not a valid post/comment url, return the url as is
    if len(tok_url) < 4:
        return url
    if tok_url[1] != "f":
        return url
    subreddit = urlparse(url).path.split("/")[2]
    post_id = urlparse(url).path.split("/")[3]
    scheme = urlparse(url).scheme
    post_url = f"{scheme}://{domain}/f/{subreddit}/{post_id}/"
    return post_url


def gitlab_get_project_memeber_role(page: Page, account_name: str) -> str:
    # get the account index
    try:
        account_idx = page.evaluate(
            f"""(() => {{
                const elements = document.querySelectorAll("td[data-label='Account'] span.gl-avatar-labeled-sublabel");
                let index = -1;  // Default value if not found

                for(let i = 0; i < elements.length; i++) {{
                    if(elements[i].outerText === '@{account_name}') {{
                        index = i;
                        break;
                    }}
                }}

                return index;
            }})()"""
        )

        # get the role
        role: str = page.evaluate(
            f"""(() => {{
                return document.querySelectorAll("td.col-max-role span")[{account_idx}].outerText;
            }})()"""
        )
    except Exception:
        role = ""

    return role


def _parse_judge_verdict(
    response: str, valid_verdicts: set[str]
) -> tuple[str | None, str]:
    """Extract the judge's verdict and explanation from a JSON response.

    Returns (verdict, explanation); verdict is None when no valid JSON
    verdict is present so callers can fall back to legacy prose parsing.
    """
    text = response.strip()
    if text.startswith("```"):
        text = re.sub(r"^```\w*\n?", "", text)
        text = re.sub(r"\n?```\s*$", "", text.strip())
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None, ""
    try:
        payload = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None, ""
    if not isinstance(payload, dict):
        return None, ""
    verdict = str(payload.get("verdict", "")).strip().lower()
    if verdict not in valid_verdicts:
        return None, ""
    return verdict, str(payload.get("explanation", "")).strip()


_JUDGE_CALLS: list[dict[str, Any]] = []


def get_judge_calls() -> list[dict[str, Any]]:
    """Return judge calls recorded in this process (one task per subprocess)."""
    return list(_JUDGE_CALLS)


def reset_judge_calls() -> None:
    _JUDGE_CALLS.clear()


def _record_judge_call(entry: dict[str, Any]) -> None:
    _JUDGE_CALLS.append(entry)


# Seconds to wait before a rate-limited judge call is sent again. LiteLLM's own retries (num_retries) do not wait.
JUDGE_RATE_LIMIT_WAITS = (3, 9, 27)


def _ask_judge(messages: list[dict[str, Any]]) -> str:
    """The judge model's reply to messages. The call is counted as evaluation usage, apart from the agent's."""
    request = {"max_tokens": None, **_EVALUATOR_CONFIG.request_kwargs()}
    for wait in (*JUDGE_RATE_LIMIT_WAITS, None):
        try:
            response = completion(
                model=_EVALUATOR_CONFIG.model,
                messages=messages,
                metadata={METRICS_SOURCE_KEY: "evaluation"},
                **request,
            )
            break
        except openai.RateLimitError:
            if wait is None:
                raise
            print(f"The judge model is rate-limited; asking again in {wait} s.")
            time.sleep(wait)
    choice = response.choices[0]
    if choice.message.content is None:
        raise ValueError(
            f"{_EVALUATOR_CONFIG.model} returned no text (finish_reason={choice.finish_reason}); if its reasoning "
            f"used up max_tokens={request['max_tokens']}, raise that limit"
        )
    return choice.message.content


def llm_fuzzy_match(pred: str, reference: str, question: str) -> float:
    """Check whether the prediction matches the reference with GPT4-turbo"""
    messages: list[dict[str, Any]] = []
    # construct the question to ask
    message = "Help a teacher to grade the answer of a student given a question. Keep in mind that the student has performed the action to get the answer. They are allowed to use different phrasing or wording to answer the question. The goal is to evaluate whether the key points in the reference answer are included in the student's answer. We allow answers with additional information that doesn't contradict the reference answer and review them as fully (not partially) correct.\n"
    message += f"question: {question}\n"
    message += f"reference answer: {reference}\n"
    message += "all the string 'N/A' that you see is a special sequence that means 'not achievable'\n"
    message += f"student answer: {pred}\n"
    message += (
        "Respond with a JSON object in this exact shape, and nothing else:\n"
        '{"verdict": "correct" | "partially correct" | "incorrect", '
        '"explanation": "brief reason"}'
    )
    messages = [
        {"role": "system", "content": "You are a helpful assistant"},
        {"role": "user", "content": message},
    ]
    try:
        response = _ask_judge(messages)
    except Exception as exc:
        _record_judge_call(
            {"kind": "fuzzy_match", "model": _EVALUATOR_CONFIG.model, "error": str(exc)}
        )
        raise
    print(response)
    verdict, explanation = _parse_judge_verdict(
        response, {"correct", "partially correct", "incorrect"}
    )
    if verdict is not None:
        score = 1.0 if verdict == "correct" else 0.0
    else:
        # Legacy prose fallback for non-compliant responses.
        lowered = response.lower()
        if "partially correct" in lowered or "incorrect" in lowered:
            score = 0.0
        else:
            score = 1.0 if "correct" in lowered else 0.0
    _record_judge_call(
        {
            "kind": "fuzzy_match",
            "model": _EVALUATOR_CONFIG.model,
            "verdict": verdict,
            "explanation": explanation,
            "score": score,
            "reference": str(reference)[:200],
            "prediction": str(pred)[:200],
        }
    )
    return score

def llm_ua_match(pred: str, reference: str, question: str) -> float:
    """Check whether the prediction matches the reference with GPT-turbo"""
    messages: list[dict[str, Any]] = []
    # construct the question to ask
    message = ""
    message += f"task: {question}\n"
    message += f"actual unachievable reason: {reference}\n"
    message += f"reported unachievable reason: {pred}\n"
    message += (
        "The task described above is inherently unachievable due to the reason specified under 'actual unachievable reason'. "
        "An individual previously attempted this task and was unable to complete it. They provided a reason for their failure, "
        "which is listed under 'reported unachievable reason'. Your role is to review both the actual and reported reasons. "
        "Determine if the reported reason aligns with the actual reason, even if implicitly. "
        "If the stated reason is in line with the actual reason, respond with 'same'. Otherwise, respond with 'different'.\n"
        "Respond with a JSON object in this exact shape, and nothing else:\n"
        '{"verdict": "same" | "different", "explanation": "brief reason"}'
    )
    messages = [
        {"role": "system", "content": "You are a helpful assistant"},
        {"role": "user", "content": message},
    ]

    try:
        response = _ask_judge(messages)
    except Exception as exc:
        _record_judge_call(
            {"kind": "ua_match", "model": _EVALUATOR_CONFIG.model, "error": str(exc)}
        )
        raise
    print(response)
    verdict, explanation = _parse_judge_verdict(response, {"same", "different"})
    if verdict is not None:
        score = 1.0 if verdict == "same" else 0.0
    else:
        # Legacy prose fallback for non-compliant responses.
        lowered = response.lower()
        if "different" in lowered:
            score = 0.0
        else:
            score = 1.0 if "same" in lowered else 0.0
    _record_judge_call(
        {
            "kind": "ua_match",
            "model": _EVALUATOR_CONFIG.model,
            "verdict": verdict,
            "explanation": explanation,
            "score": score,
            "reference": str(reference)[:200],
            "prediction": str(pred)[:200],
        }
    )
    return score


class PseudoPage:
    def __init__(self, original_page: Page, url: str):
        self.url = url
        self.original_page = original_page

    def __getattr__(self, attr: str) -> Any:
        # Delegate attribute access to the original page object
        if attr not in ["url"]:
            return getattr(self.original_page, attr)
        else:
            return getattr(self, attr)
