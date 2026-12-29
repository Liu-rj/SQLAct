"""Direct Anthropic requests (anthropic/<model>): the shared settings mapped to the parameters Claude Opus 5.5 accepts."""
import pytest

from runner_utils import llm_backends as lb


@pytest.fixture(autouse=True)
def fake_key(monkeypatch):
    monkeypatch.setattr(lb, "load_model_credentials", lambda dotenv_path=None: None)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-not-a-real-key")


SETTINGS = {"timeout": 300, "num_retries": 2, "max_tokens": 65536, "reasoning_effort": "low",
            "extra_body": {"thinking": {"type": "enabled"}}}


def test_direct_opus_request_uses_adaptive_thinking_and_effort():
    out = lb.prepare_request_kwargs("anthropic/claude-opus-5-5", SETTINGS)
    assert out["api_key"] == "test-not-a-real-key"
    assert out["output_config"] == {"effort": "low"}
    assert "reasoning_effort" not in out and "thinking" not in out and "extra_body" not in out
    assert out["max_tokens"] == 65536 and out["timeout"] == 300


def test_mapping_is_idempotent():
    once = lb.prepare_request_kwargs("anthropic/claude-opus-5-5", SETTINGS)
    assert lb.prepare_request_kwargs("anthropic/claude-opus-5-5", once) == once


def test_json_mode_is_not_sent():
    out = lb.prepare_request_kwargs("anthropic/claude-opus-5-5", SETTINGS | {"response_format": {"type": "json_object"}})
    assert "response_format" not in out


def test_disabled_thinking_is_refused():
    with pytest.raises(ValueError):
        lb.prepare_request_kwargs("anthropic/claude-opus-5-5", {"extra_body": {"thinking": {"type": "disabled"}}})


def test_caller_settings_are_not_mutated():
    settings = {"max_tokens": 10, "reasoning_effort": "low", "extra_body": {"thinking": {"type": "enabled"}}}
    lb.prepare_request_kwargs("anthropic/claude-opus-5-5", settings)
    assert settings == {"max_tokens": 10, "reasoning_effort": "low", "extra_body": {"thinking": {"type": "enabled"}}}


def test_missing_claude_prices_are_registered_without_overriding(monkeypatch):
    import litellm

    table = {}
    monkeypatch.setattr(litellm, "model_cost", table)
    monkeypatch.setattr(litellm, "register_model", lambda entries: table.update(entries))
    lb.register_anthropic_direct_prices()
    assert table["claude-opus-5-5"]["output_cost_per_token"] == 2e-05
    assert table["claude-opus-5-5"]["cache_read_input_token_cost"] == 2e-07
    table["claude-opus-5-5"]["input_cost_per_token"] = 9.0
    lb.register_anthropic_direct_prices()
    assert table["claude-opus-5-5"]["input_cost_per_token"] == 9.0  # a listed price stays


def test_cache_marks_use_anthropic_syntax():
    out = lb.apply_cache_marks("anthropic/claude-opus-5-5", [{"role": "system", "content": "fixed", lb.CACHE_MARK: True}])
    assert out == [{"role": "system", "content": [{"type": "text", "text": "fixed", "cache_control": {"type": "ephemeral"}}]}]


def test_anthropic_cache_writes_are_counted_as_input():
    from evaluation_harness.llm_metrics import _usage_dict

    # LiteLLM's direct Anthropic usage: prompt_tokens leaves out the cache writes it reports separately.
    direct = _usage_dict({"prompt_tokens": 34, "completion_tokens": 17, "total_tokens": 51,
                          "prompt_tokens_details": {"cached_tokens": 0}, "cache_creation_input_tokens": 818})
    assert (direct["prompt_tokens"], direct["cache_write_tokens"], direct["total_tokens"]) == (852, 818, 869)
    # OpenRouter's usage already counts writes in prompt_tokens and names them: unchanged.
    routed = _usage_dict({"prompt_tokens": 100, "completion_tokens": 5, "total_tokens": 105,
                          "prompt_tokens_details": {"cached_tokens": 60, "cache_write_tokens": 10},
                          "cache_creation_input_tokens": 10})
    assert (routed["prompt_tokens"], routed["cache_write_tokens"], routed["total_tokens"]) == (100, 10, 105)


def test_openrouter_opus_route_is_unchanged():
    out = lb.prepare_request_kwargs("openrouter/anthropic/claude-opus-5.5", {"max_tokens": 10, "reasoning_effort": "low"})
    assert "api_key" not in out and "output_config" not in out
    assert out["extra_body"]["reasoning"]["effort"] == "low"
