"""Provider request adapters shared by every LiteLLM call.

Credentials stay in the process environment, never in serialized LLMConfig.
OpenRouter uses its native LiteLLM provider (openrouter/<provider>/<model>).
"""

import os
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import load_dotenv


WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def load_model_credentials(dotenv_path=None):
    """Load provider credentials from workspace .env using standard key names."""
    load_dotenv(dotenv_path or WORKSPACE_ROOT / ".env")


def proxy_bypass_value():
    """Keep website/evaluator traffic direct when the model needs a proxy."""
    load_model_credentials()
    inherited = os.environ.get("NO_PROXY") or os.environ.get("no_proxy") or ""
    hosts = [value.strip() for value in inherited.split(",") if value.strip() not in ("", "*")]
    hosts.extend(("localhost", "127.0.0.1", "::1", "api.deepseek.com"))
    for key in ("SHOPPING", "SHOPPING_ADMIN", "REDDIT", "GITLAB", "WIKIPEDIA", "MAP", "HOMEPAGE", "DEEPSEEK_API_BASE"):
        host = urlsplit(os.environ.get(key, "")).hostname
        if host:
            hosts.append(host)
    return ",".join(dict.fromkeys(hosts))


# Per-token prices of the GPT-6 models SQLAct calls directly, as LiteLLM's downloaded price table lists them
# (as of 2026-11-03). LiteLLM's bundled fallback table predates these models, so a task process that does not download
# the table would record no cost.
OPENAI_DIRECT_PRICES = {
    "gpt-6.1-sol": {"input_cost_per_token": 2e-06, "output_cost_per_token": 1e-05,
                    "cache_read_input_token_cost": 1e-07, "cache_creation_input_token_cost": 2.5e-06},
    "gpt-6-luna": {"input_cost_per_token": 1e-07, "output_cost_per_token": 5e-07,
                   "cache_read_input_token_cost": 1e-08, "cache_creation_input_token_cost": 1.25e-07},
}


def register_openai_direct_prices():
    """Add the GPT-6 prices LiteLLM's table lacks (a listed price is never overridden)."""
    import litellm

    missing = {
        name: {**price, "litellm_provider": "openai", "mode": "chat", "max_output_tokens": 128000,
               "supports_reasoning": True}
        for name, price in OPENAI_DIRECT_PRICES.items()
        if name not in litellm.model_cost
    }
    if missing:
        litellm.register_model(missing)


def direct_openai_request(result, model=None):
    """Direct OpenAI models (openai/<model>), paid with OPENAI_API_KEY.

    LiteLLM 1.76 does not know the GPT-6 models as reasoning models and rejects reasoning_effort for them unless it is
    allowed explicitly.

    The shared settings are also mapped to OpenAI's own parameters, as the OpenRouter route does for GPT-6.1 Sol:
    the thinking switch is OpenRouter's (OpenAI rejects it; reasoning_effort sets the reasoning), the models take
    max_completion_tokens instead of max_tokens, and explicit-cache models write only the marked prefixes
    (prompt_cache_options explicit).
    """
    load_model_credentials()
    register_openai_direct_prices()
    key = os.environ.get("OPENAI_API_KEY")
    if key:
        result.setdefault("api_key", key)
    if result.get("reasoning_effort") is not None:
        allowed = list(result.get("allowed_openai_params") or [])
        if "reasoning_effort" not in allowed:
            allowed.append("reasoning_effort")
        result["allowed_openai_params"] = allowed
    extra = dict(result.get("extra_body") or {})
    thinking = extra.pop("thinking", None)
    if (model or "").startswith("openai/gpt-6.1-sol") and (thinking or {}).get("type") == "disabled":
        raise ValueError("GPT-6.1 Sol requires reasoning: choose low, medium, high, xhigh or max")
    maximum = result.pop("max_tokens", None)
    if maximum is not None:
        result.setdefault("max_completion_tokens", maximum)
    if model and explicit_openai_cache(model):
        extra.setdefault("prompt_cache_options", {"mode": "explicit"})
    if extra:
        result["extra_body"] = extra
    else:
        result.pop("extra_body", None)
    return result


# Per-token prices of the Claude models SQLAct calls directly, as LiteLLM's downloaded price table lists them
# (as of 2026-11-05: Claude Opus 5.5 $4 / $20 per million input / output tokens, cache reads $0.20, 5-minute cache writes $5).
# Registered only when the table a task process loaded lacks them, as for the GPT-6 models above.
ANTHROPIC_DIRECT_PRICES = {
    "claude-opus-5-5": {"input_cost_per_token": 4e-06, "output_cost_per_token": 2e-05,
                        "cache_read_input_token_cost": 2e-07, "cache_creation_input_token_cost": 5e-06},
}


def register_anthropic_direct_prices():
    """Add the Claude prices LiteLLM's table lacks (a listed price is never overridden)."""
    import litellm

    missing = {
        name: {**price, "litellm_provider": "anthropic", "mode": "chat", "max_output_tokens": 128000,
               "supports_reasoning": True}
        for name, price in ANTHROPIC_DIRECT_PRICES.items()
        if name not in litellm.model_cost
    }
    if missing:
        litellm.register_model(missing)


def direct_anthropic_request(result, model=None):
    """Direct Anthropic models (anthropic/<model>), paid with ANTHROPIC_API_KEY.

    Claude Opus 5.5 always thinks (adaptive thinking) and answers 400 to a
    thinking type or budget, so the shared thinking switch is dropped (a disabled one is refused here) and
    reasoning_effort becomes output_config.effort, the API's own effort setting (the OpenRouter route sends it as
    reasoning.effort). LiteLLM 1.76 would turn reasoning_effort into a thinking budget and a JSON response_format
    into a forced tool call, both 400s on this model, so neither reaches it: the JSON-mode callers read the first
    JSON object of the reply text and ask again when there is none.
    """
    load_model_credentials()
    register_anthropic_direct_prices()
    key = os.environ.get("ANTHROPIC_API_KEY")
    if key:
        result.setdefault("api_key", key)
    extra = dict(result.get("extra_body") or {})
    thinking = extra.pop("thinking", None)
    if (thinking or {}).get("type") == "disabled":
        raise ValueError("Direct Claude models think adaptively: set an effort (low to max), not thinking disabled")
    effort = result.pop("reasoning_effort", None)
    extra_effort = extra.pop("reasoning_effort", None)
    effort = effort if effort is not None else extra_effort
    if effort is not None:
        result["output_config"] = {**(result.get("output_config") or {}), "effort": effort}
    if isinstance(result.get("response_format"), dict) and result["response_format"].get("type") == "json_object":
        result.pop("response_format")
    # LiteLLM's Anthropic route sends extra_body itself as a request field (a 400) and passes other keyword
    # arguments into the request body, so what remains of extra_body goes in as keyword arguments.
    result.pop("extra_body", None)
    for name, value in extra.items():
        result.setdefault(name, value)
    return result


def prepare_request_kwargs(model, kwargs):
    """Map provider-specific parameters without mutating the caller's settings."""
    result = dict(kwargs)
    if model and model.startswith("openai/"):
        return direct_openai_request(result, model)
    if model and model.startswith("anthropic/"):
        return direct_anthropic_request(result, model)
    if not model or not model.startswith("openrouter/"):
        return result

    extra = dict(result.get("extra_body") or {})
    reasoning = dict(extra.get("reasoning") or {})
    thinking = extra.pop("thinking", None)
    effort = result.pop("reasoning_effort", None)
    extra_effort = extra.pop("reasoning_effort", None)
    if effort is None:
        effort = extra_effort
    if effort is not None:
        reasoning["effort"] = effort
    if thinking is not None:
        reasoning["enabled"] = thinking.get("type") == "enabled"

    model_name = model.removeprefix("openrouter/")
    if model_name.startswith("openai/gpt-6.1-sol"):
        if reasoning.get("enabled") is False or reasoning.get("effort") in (
            "none", "minimal"
        ):
            raise ValueError("GPT-6.1 Sol requires reasoning: choose low, medium, high, xhigh or max")
        maximum = result.pop("max_tokens", None)
        if maximum is not None:
            result.setdefault("max_completion_tokens", maximum)
    if explicit_openai_cache(model):
        # Cache only the prefixes marked with CACHE_MARK (see apply_cache_marks):
        # automatic mode would also write every task-specific tail at 1.25x input.
        extra.setdefault("prompt_cache_options", {"mode": "explicit"})

    if reasoning:
        extra["reasoning"] = reasoning
    provider = dict(extra.get("provider") or {})
    # Require a route which supports requested reasoning/output parameters.
    provider.setdefault("require_parameters", True)
    extra["provider"] = provider
    result["extra_body"] = extra
    result.setdefault("api_base", os.environ.get("OPENROUTER_API_BASE") or OPENROUTER_BASE_URL)
    headers = dict(result.get("extra_headers") or {})
    # Provider prompt caching remains available; do not reuse full responses.
    headers.setdefault("X-OpenRouter-Cache", "false")
    result["extra_headers"] = headers
    return result


# A message carrying CACHE_MARK ends a prompt prefix worth caching: a fixed
# instruction message shared by many calls, or a conversation that the next
# call extends. The mark is metadata, never prompt text, and is stripped here.
CACHE_MARK = "cache"
# Shortest prefix each provider caches; DeepSeek documents no minimum.
CACHE_MIN_TOKENS = {"openai": 1024, "anthropic": 512, "deepseek": 0}


def explicit_openai_cache(model):
    """GPT-5.6+ models whose caching we switch to explicit breakpoints."""
    return (model or "").removeprefix("openrouter/").startswith("openai/gpt-6.1-sol")


def cache_family(model):
    name = (model or "").removeprefix("openrouter/")
    for family in CACHE_MIN_TOKENS:
        if name.startswith(family + "/") or name.startswith(family + "-"):
            return family
    return None


def apply_cache_marks(model, messages):
    """Translate CACHE_MARK into the provider's cache syntax and strip it.

    GPT-6.1-sol (explicit mode, see prepare_request_kwargs) and Anthropic cache
    only up to marked text blocks; DeepSeek caches prefixes automatically.
    """
    if not any(isinstance(message, dict) and message.get(CACHE_MARK) for message in messages or []):
        return messages
    family = cache_family(model)
    if family == "openai" and explicit_openai_cache(model):
        marker = {"prompt_cache_breakpoint": {"mode": "explicit"}}
    elif family == "anthropic":
        marker = {"cache_control": {"type": "ephemeral"}}
    else:
        marker = None
    result = []
    for message in messages:
        marked = message.get(CACHE_MARK)
        message = {key: value for key, value in message.items() if key != CACHE_MARK}
        if marked and marker and isinstance(message.get("content"), str):
            message["content"] = [{"type": "text", "text": message["content"], **marker}]
        result.append(message)
    return result


def check_configuration(config_path, require_credentials=True):
    """Validate launch settings without a model call or printing credentials."""
    import yaml
    from runner_utils.llm_config import resolve_agent_stages, resolve_llm_configs

    load_model_credentials()
    config = yaml.safe_load(Path(config_path).read_text())
    agent, evaluator = resolve_llm_configs(config)
    settings = list(resolve_agent_stages(config, agent).values()) + [evaluator]
    keys = {
        "openrouter": "OPENROUTER_API_KEY",
        "deepseek": "DEEPSEEK_API_KEY",
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
    }
    for item in settings:
        item.request_kwargs()
        key = keys.get(item.model.split("/", 1)[0])
        if require_credentials and key and not os.environ.get(key):
            raise ValueError(f"Missing {key} in environment or workspace .env")
    return agent.model, evaluator.model


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Check model settings and .env credentials; no API calls")
    parser.add_argument("--config", required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        agent, evaluator = check_configuration(args.config, not args.dry_run)
    except ValueError as exc:
        parser.exit(2, f"{exc}\n")
    print(f"Validated model configuration: agent={agent}, evaluator={evaluator}")
