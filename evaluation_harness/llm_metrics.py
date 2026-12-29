"""Lightweight LLM usage accounting for e2e runs."""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from datetime import datetime
import hashlib
import json
from threading import Lock
from typing import Any
import time
from runner_utils.llm_backends import (
    CACHE_MARK,
    CACHE_MIN_TOKENS,
    apply_cache_marks,
    cache_family,
    prepare_request_kwargs,
)


_CALLS: list[dict[str, Any]] = []
_LOCK = Lock()
_LITELLM_LOGGER_INSTALLED = False
_SHARED_STATE = None
_TOTALS = None
_BY_SOURCE = defaultdict(dict)
_BY_MODEL = defaultdict(dict)
# Cacheable prefixes this task has already sent: prefix hash -> prompt tokens.
# Task-scoped (reset with the metrics), so the per-call "estimate" is the cost of
# the task on its own: nothing is assumed cached from other tasks or runs.
_PREFIXES: dict[str, int] = {}

# Metadata key used to tag the metrics source of a litellm call. Code that
# calls litellm outside the agent (e.g. LLM-based evaluation) passes
# metadata={METRICS_SOURCE_KEY: "evaluation"} so its usage is not attributed
# to the agent. The synchronous wrapper reads it before returning the response;
# LiteLLM consumes metadata locally rather than sending it to the API.
METRICS_SOURCE_KEY = "llm_metrics_source"


def _record_source(kwargs: dict[str, Any]) -> str:
    litellm_params = kwargs.get("litellm_params") or {}
    metadata = litellm_params.get("metadata") or kwargs.get("metadata") or {}
    return metadata.get(METRICS_SOURCE_KEY) or "litellm"


def _plain_dict(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return dict(value)
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if hasattr(value, "dict"):
        return value.dict()
    if hasattr(value, "__dict__"):
        return dict(value.__dict__)
    return {}


def _usage_dict(usage: Any) -> dict[str, Any]:
    data = _plain_dict(usage)
    completion_details = _plain_dict(data.get("completion_tokens_details"))
    prompt_details = _plain_dict(data.get("prompt_tokens_details"))

    prompt_tokens = int(data.get("prompt_tokens") or 0)
    completion_tokens = int(data.get("completion_tokens") or 0)
    total_tokens = int(data.get("total_tokens") or prompt_tokens + completion_tokens)
    reasoning_tokens = int(completion_details.get("reasoning_tokens") or 0)
    cached_tokens = int(prompt_details.get("cached_tokens") or 0)
    cache_write_tokens = int(prompt_details.get("cache_write_tokens") or 0)
    # LiteLLM's direct Anthropic usage reports cache writes only as cache_creation_input_tokens and leaves them out
    # of prompt_tokens (uncached input plus cache reads). Count them as written input, as the OpenRouter route's
    # prompt_tokens_details.cache_write_tokens does.
    anthropic_writes = int(data.get("cache_creation_input_tokens") or 0)
    if anthropic_writes and "cache_write_tokens" not in prompt_details:
        cache_write_tokens = anthropic_writes
        prompt_tokens += anthropic_writes
        total_tokens += anthropic_writes

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "reasoning_tokens": reasoning_tokens,
        "cached_tokens": cached_tokens,
        "cache_write_tokens": cache_write_tokens,
    }


def _elapsed_seconds(start_time: Any, end_time: Any) -> float | None:
    if start_time is None or end_time is None:
        return None
    try:
        if isinstance(start_time, datetime) and isinstance(end_time, datetime):
            return (end_time - start_time).total_seconds()
        return float(end_time) - float(start_time)
    except Exception:
        return None


def reset_llm_metrics() -> None:
    """Clear all call records for the next task."""
    with _LOCK:
        _CALLS.clear()
        _PREFIXES.clear()
        global _TOTALS
        _TOTALS = _empty_totals()
        _BY_SOURCE.clear()
        _BY_MODEL.clear()


def set_shared_accounting(state=None):
    global _SHARED_STATE
    _SHARED_STATE = state


def cache_plan(messages):
    """Note, before sending, which marked prefixes of a request this task already sent.

    Hashes the request's messages up to each CACHE_MARK and counts characters;
    no text is stored. Returns None when nothing is marked.
    """
    if not messages or not any(isinstance(m, dict) and m.get(CACHE_MARK) for m in messages):
        return None
    digest, chars, boundaries = hashlib.blake2b(digest_size=16), 0, []
    for message in messages:
        content = message.get("content")
        text = content if isinstance(content, str) else json.dumps(content, sort_keys=True, default=str)
        digest.update(f"{message.get('role')}\0{text}\0".encode())
        chars += len(text)
        if message.get(CACHE_MARK):
            boundaries.append((digest.hexdigest(), chars))
    with _LOCK:
        cached = max((_PREFIXES[key] for key, _ in boundaries if key in _PREFIXES), default=0)
        whole = boundaries[-1][0] in _PREFIXES
    # A marked leading system message is fixed text, the same in every task.
    first = messages[0]
    fixed = boundaries[0][1] if isinstance(first, dict) and first.get("role") == "system" and first.get(CACHE_MARK) else 0
    return {"boundaries": boundaries, "chars": chars, "cached_tokens": cached, "all_cached": whole,
            "fixed_chars": fixed}


def cache_split(plan, model, prompt_tokens):
    """Task-independent split of one call's prompt: cache read, cache write, plain input.

    Cold start (cache_read, cache_write, input): the task starts with an empty
    cache. The longest marked prefix the task sent before is read; marked text up
    to the last mark that is new is written; the rest is plain input. Warm start
    (warm_cache_read, warm_cache_write; input is the same): the task starts with
    the fixed system messages, which every task sends, already cached. Token
    counts of prefixes are the character share of the reported prompt tokens (no
    tokenizer on the agent's path). Prefixes below the provider's minimum are not
    cached.
    """
    minimum = CACHE_MIN_TOKENS.get(cache_family(model))
    if plan is None or minimum is None or not plan["chars"] or not prompt_tokens:
        return {"cache_read": 0, "cache_write": 0, "input": prompt_tokens,
                "warm_cache_read": 0, "warm_cache_write": 0}
    scale = prompt_tokens / plan["chars"]
    read = min(plan["cached_tokens"], prompt_tokens)
    marked = round(plan["boundaries"][-1][1] * scale)
    # Nothing new is written when the whole marked prefix was sent before.
    write = marked - read if not plan["all_cached"] and marked >= max(minimum, 1) and marked > read else 0
    fixed = round(plan["fixed_chars"] * scale)
    warm = min(fixed, read + write) - read if write and fixed >= max(minimum, 1) and fixed > read else 0
    with _LOCK:
        for key, chars in plan["boundaries"]:
            tokens = round(chars * scale)
            if tokens >= max(minimum, 1):
                _PREFIXES.setdefault(key, tokens)
    return {"cache_read": read, "cache_write": write, "input": prompt_tokens - read - write,
            "warm_cache_read": read + warm, "warm_cache_write": write - warm}


def record_response(response, *, source="litellm", model=None, elapsed_sec=None, plan=None):
    """Synchronously account a returned response before returning to the agent."""
    if getattr(response, "cache_hit", False):
        return  # A response from a local cache: no provider request was made.
    hidden = getattr(response, "_hidden_params", {}) or {}
    usage = _plain_dict(getattr(response, "usage", None))
    # OpenRouter returns the charged amount in usage.cost. Prefer that over
    # LiteLLM's estimate, which can use an older model/pricing catalog.
    cost = usage.get("cost")
    cost_source = "provider_reported" if cost is not None else "litellm_estimate"
    if cost is None:
        cost = hidden.get("response_cost")
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    record_llm_call(source=source, model=model, response_model=getattr(response, "model", None),
                    usage=getattr(response, "usage", None), elapsed_sec=elapsed_sec,
                    cost=cost, cached=False,
                    response_id=getattr(response, "id", None),
                    provider=getattr(response, "provider", None),
                    cost_source=cost_source if cost is not None else None,
                    estimate=cache_split(plan, model, prompt_tokens))


def completion(*args, **kwargs):
    """Count direct agent/evaluator calls, including completed empty responses."""
    import litellm
    kwargs = prepare_request_kwargs(kwargs.get("model"), kwargs)
    plan = cache_plan(kwargs.get("messages"))
    if plan is not None:
        kwargs["messages"] = apply_cache_marks(kwargs.get("model"), kwargs["messages"])
    start = time.monotonic()
    response = litellm.completion(*args, **kwargs)
    record_response(response, source=_record_source(kwargs), model=kwargs.get("model"),
                    elapsed_sec=time.monotonic() - start, plan=plan)
    return response


def record_llm_call(
    *,
    source: str,
    model: str | None = None,
    response_model: str | None = None,
    usage: Any = None,
    elapsed_sec: float | None = None,
    cost: float | None = None,
    cached: bool | None = None,
    response_id: str | None = None,
    provider: str | None = None,
    cost_source: str | None = None,
    estimate: dict[str, int] | None = None,
) -> None:
    """Record one completed model call."""
    usage_data = _usage_dict(usage)
    record = {
        "source": source,
        "model": model or response_model or "unknown",
        "response_model": response_model or model or "unknown",
        "elapsed_sec": elapsed_sec,
        "cost": cost,
        "cached": cached,
        "response_id": response_id,
        "provider": provider,
        "cost_source": cost_source,
        **usage_data,
        "estimate": estimate,
    }
    with _LOCK:
        _CALLS.append(record)
        global _TOTALS
        if _TOTALS is None:
            _TOTALS = _empty_totals()
        _add_to_totals(_TOTALS, record)
        for mapping, key in ((_BY_SOURCE, source), (_BY_MODEL, record["response_model"])):
            if not mapping[key]:
                mapping[key] = _empty_totals()
            _add_to_totals(mapping[key], record)
        if _SHARED_STATE is not None:
            _SHARED_STATE.update(llm={**_TOTALS, "by_source": dict(_BY_SOURCE), "by_model": dict(_BY_MODEL)})


def _empty_totals() -> dict[str, Any]:
    return {
        "calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "reasoning_tokens": 0,
        "cached_tokens": 0,
        "cache_write_tokens": 0,
        "cost": 0.0,
        "elapsed_sec": 0.0,
        "estimate": {"cache_read": 0, "cache_write": 0, "input": 0, "warm_cache_read": 0, "warm_cache_write": 0},
    }


def _add_to_totals(totals: dict[str, Any], record: dict[str, Any]) -> None:
    totals["calls"] += 1
    estimate = record.get("estimate") or {"input": record.get("prompt_tokens") or 0}
    totals["estimate"] = {key: totals["estimate"][key] + int(estimate.get(key) or 0)
                          for key in totals["estimate"]}
    for key in (
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "reasoning_tokens",
        "cached_tokens",
        "cache_write_tokens",
    ):
        totals[key] += int(record.get(key) or 0)
    if record.get("cost") is not None:
        totals["cost"] += float(record["cost"])
    if record.get("elapsed_sec") is not None:
        totals["elapsed_sec"] += float(record["elapsed_sec"])


def get_llm_metrics(include_calls: bool = False) -> dict[str, Any]:
    """Return aggregate LLM metrics since the last reset."""
    with _LOCK:
        calls = deepcopy(_CALLS)

    totals = _empty_totals()
    by_source: dict[str, dict[str, Any]] = defaultdict(_empty_totals)
    by_model: dict[str, dict[str, Any]] = defaultdict(_empty_totals)

    for record in calls:
        _add_to_totals(totals, record)
        _add_to_totals(by_source[record.get("source") or "unknown"], record)
        _add_to_totals(by_model[record.get("response_model") or record.get("model")], record)

    snapshot = {
        **totals,
        "by_source": dict(by_source),
        "by_model": dict(by_model),
    }
    if include_calls:
        snapshot["call_records"] = calls
    return snapshot


def install_litellm_metrics_callback() -> None:
    """Compatibility entry point: accounting now occurs synchronously at call sites."""
    return None
