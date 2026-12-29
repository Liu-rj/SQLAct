"""Serializable model settings shared by the runner, agent and evaluator."""

from dataclasses import asdict, dataclass
from runner_utils.llm_backends import prepare_request_kwargs


DEFAULT_AGENT_MODEL = "deepseek/deepseek-flash"
DEFAULT_EVALUATOR_MODEL = "deepseek/deepseek-flash"
AGENT_STAGES = (
    "initial_sql",
    "rewrite",
    "repair",
    "semantic",
    "endpoint",
    "answer",
    "navigation",
)
REASONING_FIELDS = ("thinking", "reasoning_effort")
# Sampling is left to the provider: reasoning models ignore or reject these
# settings.
SAMPLING_FIELDS = ("temperature", "top_p", "top_k")


def reject_sampling(settings: dict, where: str):
    found = sorted(set(SAMPLING_FIELDS) & set(settings))
    if found:
        raise ValueError(
            f"{where}: remove {found}; sampling settings are not configurable"
        )


@dataclass(frozen=True)
class LLMConfig:
    model: str = DEFAULT_AGENT_MODEL
    thinking: str | None = None
    reasoning_effort: str | None = None
    max_tokens: int | None = None
    timeout: float = 300
    num_retries: int = 2
    # OpenRouter provider preferences (order, sort, ignore, ...); None = default routing.
    provider: dict | None = None

    def __post_init__(self):
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("LLM model must be a non-empty string")
        if self.thinking not in (None, "enabled", "disabled"):
            raise ValueError("thinking must be null, enabled or disabled")
        if self.reasoning_effort not in (
            None,
            "none",
            "minimal",
            "low",
            "medium",
            "high",
            "xhigh",
            "max",
        ):
            raise ValueError("Unknown reasoning_effort")
        if self.reasoning_effort == "none":
            object.__setattr__(self, "thinking", "disabled")
        if self.thinking == "disabled":
            object.__setattr__(self, "reasoning_effort", None)
        if self.max_tokens is not None and self.max_tokens <= 0:
            raise ValueError("max_tokens must be positive or null")
        if self.timeout <= 0 or self.num_retries < 0:
            raise ValueError("timeout must be positive and num_retries non-negative")
        if self.provider is not None and (
            not isinstance(self.provider, dict) or not self.model.startswith("openrouter/")
        ):
            raise ValueError("provider must be a mapping and applies only to OpenRouter models")

    def to_dict(self):
        # None means provider default, not disabled or unlimited.
        return asdict(self)

    def request_kwargs(self):
        result = {"timeout": self.timeout, "num_retries": self.num_retries}
        if self.max_tokens is not None:
            result["max_tokens"] = self.max_tokens
        extra = {}
        if self.thinking is not None:
            extra["thinking"] = {"type": self.thinking}
        if self.reasoning_effort is not None:
            if self.model.startswith("deepseek/"):
                # LiteLLM 1.76 rejects DeepSeek effort as a top-level argument.
                extra["reasoning_effort"] = self.reasoning_effort
            else:
                result["reasoning_effort"] = self.reasoning_effort
        if self.provider:
            extra["provider"] = dict(self.provider)
        if extra:
            result["extra_body"] = extra
        return prepare_request_kwargs(self.model, result)


def resolve_llm_configs(config, agent_model=None, evaluator_model=None):
    """CLI overrides YAML; each role then has its own independent default."""
    if hasattr(config, "to_dict"):
        config = config.to_dict()
    agent = dict(config.get("agent") or {})
    agent.pop("stages", None)
    reject_sampling(agent, "agent")
    reject_sampling(config.get("evaluator") or {}, "evaluator")
    misplaced = set(REASONING_FIELDS) & set(agent)
    if misplaced:
        raise ValueError(
            f"Agent reasoning settings belong in agent.stages, not agent: {sorted(misplaced)}"
        )
    # Existing external runner configs may still use the top-level model key.
    agent.setdefault("model", config.get("model", DEFAULT_AGENT_MODEL))
    evaluator = {"model": DEFAULT_EVALUATOR_MODEL}
    evaluator.update(config.get("evaluator") or {})
    if agent_model is not None:
        agent["model"] = agent_model
    if evaluator_model is not None:
        evaluator["model"] = evaluator_model
    return LLMConfig(**agent), LLMConfig(**evaluator)


def shared_agent_config(settings):
    """Shared model/transport options, without implicit stage reasoning defaults."""
    return {
        key: value
        for key, value in settings.to_dict().items()
        if key not in REASONING_FIELDS
    }


def resolve_agent_stages(config, base):
    if hasattr(config, "to_dict"):
        config = config.to_dict()
    overrides = (config.get("agent") or {}).get("stages") or {}
    unknown = set(overrides) - set(AGENT_STAGES)
    if unknown:
        raise ValueError(f"Unknown agent stages: {sorted(unknown)}")
    missing = set(AGENT_STAGES) - set(overrides)
    if missing:
        raise ValueError(f"Missing agent.stages configuration: {sorted(missing)}")
    stages = {}
    for name in AGENT_STAGES:
        spec = overrides[name]
        if not isinstance(spec, dict):
            raise ValueError(f"agent.stages.{name} must be a mapping")
        reject_sampling(spec, f"agent.stages.{name}")
        missing_fields = set(REASONING_FIELDS) - set(spec)
        if missing_fields:
            raise ValueError(
                f"agent.stages.{name} requires explicit {sorted(missing_fields)}"
            )
        stages[name] = LLMConfig(**(shared_agent_config(base) | spec))
    return stages
