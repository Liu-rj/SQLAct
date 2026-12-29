"""Direct OpenAI requests (openai/<model>): the shared settings mapped to the parameters OpenAI's API accepts."""
import pytest

from runner_utils import llm_backends as lb


@pytest.fixture(autouse=True)
def fake_key(monkeypatch):
    monkeypatch.setattr(lb, "load_model_credentials", lambda dotenv_path=None: None)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-a-real-key")


def test_direct_sol_request_uses_openai_parameters():
    out = lb.prepare_request_kwargs(
        "openai/gpt-6.1-sol",
        {"max_tokens": 100, "reasoning_effort": "low", "extra_body": {"thinking": {"type": "enabled"}}},
    )
    assert out["api_key"] == "sk-test-not-a-real-key"
    assert out["allowed_openai_params"] == ["reasoning_effort"]
    assert out["reasoning_effort"] == "low"
    assert out["max_completion_tokens"] == 100 and "max_tokens" not in out
    assert out["extra_body"] == {"prompt_cache_options": {"mode": "explicit"}}


def test_direct_model_without_explicit_cache_sends_no_extra_body():
    out = lb.prepare_request_kwargs("openai/gpt-6-luna", {"max_tokens": 50, "extra_body": {"thinking": {"type": "enabled"}}})
    assert "extra_body" not in out and out["max_completion_tokens"] == 50


def test_direct_sol_rejects_disabled_reasoning():
    with pytest.raises(ValueError):
        lb.prepare_request_kwargs("openai/gpt-6.1-sol", {"extra_body": {"thinking": {"type": "disabled"}}})


def test_caller_settings_are_not_mutated():
    settings = {"max_tokens": 10, "extra_body": {"thinking": {"type": "enabled"}}}
    lb.prepare_request_kwargs("openai/gpt-6.1-sol", settings)
    assert settings == {"max_tokens": 10, "extra_body": {"thinking": {"type": "enabled"}}}


def test_missing_gpt6_prices_are_registered_without_overriding(monkeypatch):
    import litellm

    table = {"gpt-6-luna": {"input_cost_per_token": 9.0, "litellm_provider": "openai", "mode": "chat"}}
    monkeypatch.setattr(litellm, "model_cost", table)
    monkeypatch.setattr(litellm, "register_model", lambda entries: table.update(entries))
    lb.register_openai_direct_prices()
    assert table["gpt-6.1-sol"]["input_cost_per_token"] == 2e-06
    assert table["gpt-6.1-sol"]["cache_read_input_token_cost"] == 1e-07
    assert table["gpt-6-luna"]["input_cost_per_token"] == 9.0  # a listed price stays


def test_openrouter_route_is_unchanged():
    out = lb.prepare_request_kwargs("openrouter/openai/gpt-6.1-sol", {"max_tokens": 10, "reasoning_effort": "low"})
    assert "api_key" not in out
    assert out["max_completion_tokens"] == 10
    assert out["extra_body"]["reasoning"]["effort"] == "low"
