"""Exercise OpenRouter parameters and usage through the real SDK/LiteLLM path."""

import json
import os
from pathlib import Path

import httpx
import pytest
import yaml
from litellm.types.utils import ModelResponse

from runner_utils.llm_backends import (
    CACHE_MARK,
    apply_cache_marks,
    load_model_credentials,
    prepare_request_kwargs,
    proxy_bypass_value,
)
from runner_utils.llm_config import AGENT_STAGES, LLMConfig, resolve_agent_stages, resolve_llm_configs
from evaluation_harness import llm_metrics as metrics


MODEL = "openrouter/openai/gpt-6.1-sol"


def test_openrouter_credentials_load_standard_dotenv_name(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    dotenv = tmp_path / ".env"
    dotenv.write_text("OPENROUTER_API_KEY=fixture-only-key\n")
    load_model_credentials(dotenv)
    assert os.environ["OPENROUTER_API_KEY"] == "fixture-only-key"
    monkeypatch.setenv("OPENROUTER_API_KEY", "explicit-key")
    load_model_credentials(dotenv)
    assert os.environ["OPENROUTER_API_KEY"] == "explicit-key"


def test_parameters_preserve_deepseek_and_map_openrouter_without_mutation():
    original = {"max_tokens": 32000,
                "extra_body": {"thinking": {"type": "enabled"}, "reasoning_effort": "xhigh"}}
    before = json.dumps(original, sort_keys=True)
    assert prepare_request_kwargs("deepseek/deepseek-flash", original) == original
    mapped = prepare_request_kwargs(MODEL, original)
    assert "max_tokens" not in mapped and mapped["max_completion_tokens"] == 32000
    assert mapped["extra_body"]["reasoning"] == {"effort": "xhigh", "enabled": True}
    assert "thinking" not in mapped["extra_body"]
    assert mapped["extra_body"]["provider"]["require_parameters"] is True
    assert prepare_request_kwargs(MODEL, mapped) == mapped
    assert json.dumps(original, sort_keys=True) == before


def test_prompt_caching_is_explicit_for_gpt_and_marker_based_for_anthropic():
    opus = prepare_request_kwargs("openrouter/anthropic/claude-opus-5.5",
                                  {"max_tokens": 65536, "reasoning_effort": "high"})
    assert "cache_control" not in opus["extra_body"]  # only marked messages are cached
    assert opus["extra_body"]["reasoning"] == {"effort": "high"}
    assert opus["max_tokens"] == 65536
    assert prepare_request_kwargs(MODEL, {})["extra_body"]["prompt_cache_options"] == {"mode": "explicit"}
    deepseek = prepare_request_kwargs("openrouter/deepseek/deepseek-v4.1-flash", {})
    assert "prompt_cache_options" not in deepseek["extra_body"]


def test_cache_marks_become_provider_syntax_and_never_reach_prompt_text():
    messages = [{"role": "system", "content": "fixed", CACHE_MARK: True}, {"role": "user", "content": "task"}]
    gpt = apply_cache_marks(MODEL, messages)
    assert gpt[0]["content"] == [{"type": "text", "text": "fixed", "prompt_cache_breakpoint": {"mode": "explicit"}}]
    assert gpt[1] == {"role": "user", "content": "task"}
    opus = apply_cache_marks("openrouter/anthropic/claude-opus-5.5", messages)
    assert opus[0]["content"] == [{"type": "text", "text": "fixed", "cache_control": {"type": "ephemeral"}}]
    deepseek = apply_cache_marks("openrouter/deepseek/deepseek-v4.1-flash", messages)
    assert deepseek == [{"role": "system", "content": "fixed"}, {"role": "user", "content": "task"}]
    assert messages[0][CACHE_MARK] is True  # the caller's messages are not mutated
    plain = [{"role": "user", "content": "task"}]
    assert apply_cache_marks(MODEL, plain) is plain


def test_proxy_routes_model_but_bypasses_website_and_evaluator(monkeypatch):
    from requests.utils import get_environ_proxies

    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.test:8888")
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.test:8888")
    monkeypatch.setenv("https_proxy", "http://proxy.test:8888")
    monkeypatch.setenv("http_proxy", "http://proxy.test:8888")
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("SHOPPING", "http://shopping.invalid:7770")
    bypass = proxy_bypass_value()
    monkeypatch.setenv("NO_PROXY", bypass)
    monkeypatch.setenv("no_proxy", bypass)
    assert "*" not in bypass.split(",")
    assert not get_environ_proxies("http://shopping.invalid:7770/")
    assert not get_environ_proxies("https://api.deepseek.com/chat/completions")
    assert get_environ_proxies("https://openrouter.ai/api/v1/chat/completions")["https"] == "http://proxy.test:8888"
    with httpx.Client() as client:
        assert client._transport_for_url(httpx.URL("http://shopping.invalid:7770/")) is client._transport
        assert client._transport_for_url(httpx.URL("https://api.deepseek.com/")) is client._transport
        assert client._transport_for_url(httpx.URL("https://openrouter.ai/")) is not client._transport


@pytest.mark.parametrize("thinking,effort", [("disabled", None), ("enabled", "none"), ("enabled", "minimal")])
def test_gpt_sol_rejects_unsupported_reasoning(thinking, effort):
    with pytest.raises(ValueError, match="requires reasoning"):
        LLMConfig(model=MODEL, thinking=thinking, reasoning_effort=effort).request_kwargs()


@pytest.mark.parametrize("name,model", [
    ("deepseek-v4.1-flash", "openrouter/deepseek/deepseek-v4.1-flash"), ("gpt-6-luna", "openai/gpt-6-luna"),
    ("gpt-6.1-sol", MODEL.removeprefix("openrouter/")), ("opus-5.5", "openrouter/anthropic/claude-opus-5.5"),
    ("sonnet-5.5", "openrouter/anthropic/claude-sonnet-5.5")])
def test_run_configs_use_one_model_at_low_effort_and_the_same_judge(name, model):
    config = yaml.safe_load(Path(f"run_configs/{name}.yml").read_text())
    agent, evaluator = resolve_llm_configs(config)
    stages = resolve_agent_stages(config, agent)
    assert set(stages) == set(AGENT_STAGES)
    assert {settings.reasoning_effort for settings in stages.values()} == {"low"}
    assert {settings.model for stage, settings in stages.items() if stage != "semantic"} == {model}
    # Yes/no judgments on rows run on DeepSeek at a fixed provider, except in the configuration that is all Luna.
    semantic = stages["semantic"]
    if name == "gpt-6-luna":
        assert semantic.model == model
    else:
        assert semantic.model == "openrouter/deepseek/deepseek-v4.1-flash"
        assert semantic.request_kwargs()["extra_body"]["provider"] == {
            "order": ["Together"], "allow_fallbacks": False, "require_parameters": True}
    assert (evaluator.model, evaluator.thinking, evaluator.reasoning_effort) == ("openai/gpt-6.1-sol", "enabled", "high")
    # A task process rebuilds the settings from what the runner saved.
    saved = {"agent": {"model": agent.model, "stages": {key: value.to_dict() for key, value in stages.items()}},
             "evaluator": evaluator.to_dict()}
    assert "api_key" not in json.dumps(saved)
    rebuilt, judge = resolve_llm_configs(saved)
    assert resolve_agent_stages(saved, rebuilt) == stages and judge == evaluator


def test_provider_preferences_are_only_for_openrouter():
    with pytest.raises(ValueError, match="only to OpenRouter"):
        LLMConfig(model="deepseek/deepseek-flash", provider={"sort": "throughput"})


@pytest.mark.parametrize("section", ["agent", "evaluator", "stage"])
def test_sampling_settings_are_rejected(section):
    stages = {name: {"thinking": "enabled", "reasoning_effort": "low"} for name in AGENT_STAGES}
    config = {"agent": {"model": MODEL, "stages": stages}, "evaluator": {}}
    if section == "stage":
        stages["rewrite"]["temperature"] = 0.0
    else:
        config[section]["top_p"] = 1.0
    with pytest.raises(ValueError, match="sampling settings are not configurable"):
        agent, _ = resolve_llm_configs(config)
        resolve_agent_stages(config, agent)


@pytest.fixture
def openrouter_wire(monkeypatch):
    """Intercept HTTP at the SDK boundary; no sockets or real API keys used."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-openrouter-key")
    monkeypatch.setenv("OPENROUTER_API_BASE", "https://openrouter.test/api/v1")
    seen = []

    def response(request):
        assert request.url.host == "openrouter.test", "Unexpected external request"
        assert request.url.path == "/api/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer fixture-openrouter-key"
        assert request.headers["X-OpenRouter-Cache"] == "false"
        body = json.loads(request.content)
        assert body["model"] == "openai/gpt-6.1-sol"
        assert body["reasoning"] == {"effort": "xhigh", "enabled": True}
        assert body["provider"]["require_parameters"] is True
        assert "thinking" not in body and "reasoning_effort" not in body
        assert "temperature" not in body and "top_p" not in body
        seen.append(body)
        return httpx.Response(200, request=request, json={
            "id": f"gen-fixture-{len(seen)}", "object": "chat.completion",
            "created": 1791250000, "model": "openai/gpt-6.1-sol", "provider": "OpenAI",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "pong"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120,
                      "prompt_tokens_details": {"cached_tokens": 60, "cache_write_tokens": 10},
                      "completion_tokens_details": {"reasoning_tokens": 8}, "cost": 0.00031},
        })

    def send(self, request, *args, **kwargs):
        return response(request)

    async def asend(self, request, *args, **kwargs):
        return response(request)

    monkeypatch.setattr(httpx.Client, "send", send)
    monkeypatch.setattr(httpx.AsyncClient, "send", asend)
    metrics.reset_llm_metrics()
    yield seen
    metrics.reset_llm_metrics()


def test_real_litellm_direct_and_endpoint_paths_account_usage(openrouter_wire):
    from sqlact.llm import LLM
    from sqlact.sql.contracts import ExecutionContext

    settings = LLMConfig(model=MODEL, thinking="enabled", reasoning_effort="xhigh", timeout=5, num_retries=0)
    assert LLM(MODEL, settings=settings).generate("Reply pong") == "pong"
    endpoint = LLM(MODEL, settings=settings, stage="endpoint")  # the endpoint tool loop's path
    endpoint.context = ExecutionContext()
    assert endpoint.generate("Reply pong") == "pong"
    counted = metrics.get_llm_metrics(include_calls=True)
    assert len(openrouter_wire) == counted["calls"] == 2
    assert counted["prompt_tokens"] == 200
    assert counted["cached_tokens"] == 120
    assert counted["cache_write_tokens"] == 20
    assert counted["completion_tokens"] == 40
    assert counted["reasoning_tokens"] == 16
    assert counted["total_tokens"] == 240
    assert counted["cost"] == pytest.approx(2 * 0.00031)
    assert all(call["cost_source"] == "provider_reported" for call in counted["call_records"])
    assert all(call["response_id"].startswith("gen-fixture-") for call in counted["call_records"])


def test_system_prompt_is_sent_with_an_explicit_cache_breakpoint(openrouter_wire):
    from sqlact.llm import LLM

    settings = LLMConfig(model=MODEL, thinking="enabled", reasoning_effort="xhigh", timeout=5, num_retries=0)
    assert LLM(MODEL, settings=settings).generate("Reply pong", system_prompt="Fixed rules.") == "pong"
    body = openrouter_wire[-1]
    assert body["prompt_cache_options"] == {"mode": "explicit"}
    assert body["messages"][0] == {"role": "system", "content": [
        {"type": "text", "text": "Fixed rules.", "prompt_cache_breakpoint": {"mode": "explicit"}}]}
    assert body["messages"][1] == {"role": "user", "content": "Reply pong"}
    call = metrics.get_llm_metrics(include_calls=True)["call_records"][-1]
    assert call["estimate"]["cache_read"] + call["estimate"]["cache_write"] + call["estimate"]["input"] == 100


def test_provider_cost_is_authoritative_even_when_zero():
    metrics.reset_llm_metrics()
    response = ModelResponse(usage={"prompt_tokens": 10, "completion_tokens": 2, "cost": 0})
    response._hidden_params["response_cost"] = 99
    metrics.record_response(response, model=MODEL)
    counted = metrics.get_llm_metrics(include_calls=True)
    assert counted["cost"] == 0
    assert counted["call_records"][0]["cost_source"] == "provider_reported"
    metrics.reset_llm_metrics()
