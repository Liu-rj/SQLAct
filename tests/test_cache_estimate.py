"""Task-independent prompt-cache estimate recorded with every agent call."""

from types import SimpleNamespace

import pytest

from evaluation_harness import llm_metrics as metrics
from evaluation_harness.llm_metrics import cache_plan, cache_split
from runner_utils.llm_backends import CACHE_MARK

GPT = "openrouter/openai/gpt-6.1-sol"
DEEPSEEK = "openrouter/deepseek/deepseek-v4.1-flash"


@pytest.fixture(autouse=True)
def fresh_task():
    metrics.reset_llm_metrics()
    yield
    metrics.reset_llm_metrics()


def request(*parts):
    """Messages from (role, text, marked) parts."""
    return [{"role": role, "content": text, **({CACHE_MARK: True} if marked else {})} for role, text, marked in parts]


FIXED = ("system", "F" * 3000, True)


def split(read, write, plain, warm_read=None, warm_write=None):
    """A cache_split result; warm start defaults to the cold split."""
    return {"cache_read": read, "cache_write": write, "input": plain,
            "warm_cache_read": read if warm_read is None else warm_read,
            "warm_cache_write": write if warm_write is None else warm_write}


def test_first_call_writes_the_marked_prefix_and_later_calls_read_it():
    first = cache_split(cache_plan(request(FIXED, ("user", "a" * 1000, False))), GPT, 4000)
    assert first == split(0, 3000, 1000, warm_read=3000, warm_write=0)
    second = cache_split(cache_plan(request(FIXED, ("user", "b" * 2000, False))), GPT, 5000)
    assert second == split(3000, 0, 2000)
    # The provider's token count for the same prefix can differ slightly between
    # calls; a fully cached prefix still writes nothing.
    third = cache_split(cache_plan(request(FIXED, ("user", "c" * 1000, False))), GPT, 4003)
    assert third == split(3000, 0, 1003)


def test_an_extended_conversation_reads_its_earlier_turns_and_writes_the_new_ones():
    task = ("user", "t" * 1000, True)
    cache_split(cache_plan(request(FIXED, task)), GPT, 4000)
    follow_up = request(FIXED, task, ("assistant", "s" * 500, True), ("user", "r" * 500, True))
    assert cache_split(cache_plan(follow_up), GPT, 5000) == split(4000, 1000, 0)


def test_prefixes_below_the_provider_minimum_are_plain_input():
    small = request(("system", "F" * 300, True), ("user", "a" * 700, False))
    assert cache_split(cache_plan(small), GPT, 1000) == split(0, 0, 1000)
    assert cache_split(cache_plan(small), GPT, 1000)["cache_read"] == 0  # nothing was stored
    assert cache_split(cache_plan(small), DEEPSEEK, 1000) == split(0, 300, 700, warm_read=300, warm_write=0)


def test_warm_start_reads_only_the_fixed_system_message():
    task = ("user", "t" * 1000, True)
    # The task message is new in every task, so it is written even at warm start.
    assert cache_split(cache_plan(request(FIXED, task)), GPT, 4000) == split(0, 4000, 0, warm_read=3000,
                                                                             warm_write=1000)
    metrics.reset_llm_metrics()
    # A leading user message is task text, not a fixed prompt.
    assert cache_split(cache_plan(request(("user", "u" * 3000, True), task)), GPT, 4000) == split(0, 4000, 0)


def test_concurrent_first_calls_both_write():
    one, two = cache_plan(request(FIXED, ("user", "a", False))), cache_plan(request(FIXED, ("user", "b", False)))
    assert cache_split(one, GPT, 3001)["cache_write"] == 3000
    assert cache_split(two, GPT, 3001)["cache_write"] == 3000


def test_unmarked_calls_unknown_providers_and_new_tasks_start_cold():
    assert cache_plan(request(("user", "x" * 4000, False))) is None
    assert cache_split(None, GPT, 4000) == split(0, 0, 4000)
    plan = cache_plan(request(FIXED, ("user", "a" * 1000, False)))
    assert cache_split(plan, "other/model", 4000) == split(0, 0, 4000)
    cache_split(cache_plan(request(FIXED, ("user", "a" * 1000, False))), GPT, 4000)
    metrics.reset_llm_metrics()  # the next task shares nothing with this one
    assert cache_split(cache_plan(request(FIXED, ("user", "a" * 1000, False))), GPT, 4000)["cache_read"] == 0


def test_generate_marks_the_system_prompt_and_the_latest_conversation_turns(monkeypatch):
    import sqlact.llm as llm_module
    from runner_utils.llm_config import LLMConfig

    sent = []

    def fake_completion(model, messages, **kwargs):
        sent.append(messages)
        return llm_module.ModelResponse(choices=[{"message": {"role": "assistant", "content": "ok"},
                                                  "finish_reason": "stop"}])

    monkeypatch.setattr(llm_module, "completion", fake_completion)
    llm = llm_module.LLM(GPT, settings=LLMConfig(model=GPT, thinking="enabled", reasoning_effort="low"))
    llm.generate("next", system_prompt="fixed", history_messages=[("user", "t1"), ("assistant", "s1"),
                                                                    ("user", "t2"), ("assistant", "s2")],
                 cache_conversation=True)
    marks = [bool(m.get(CACHE_MARK)) for m in sent[-1]]
    assert marks == [True, False, False, True, True, True]  # system + last three turns: four marks
    llm.generate("plain", system_prompt="fixed")
    assert [bool(m.get(CACHE_MARK)) for m in sent[-1]] == [True, False]


def test_record_response_stores_the_split_with_the_call():
    plan = cache_plan(request(FIXED, ("user", "a" * 1000, False)))
    response = SimpleNamespace(usage={"prompt_tokens": 4000, "completion_tokens": 10}, model=GPT, id="r1")
    metrics.record_response(response, model=GPT, plan=plan)
    snapshot = metrics.get_llm_metrics(include_calls=True)
    assert snapshot["call_records"][0]["estimate"] == split(0, 3000, 1000, warm_read=3000, warm_write=0)
    assert snapshot["estimate"] == split(0, 3000, 1000, warm_read=3000, warm_write=0)
