import json
from unittest.mock import patch

import pandas as pd
import pytest
from litellm.types.utils import ModelResponse
from litellm.utils import get_optional_params

from sqlact.agent import Agent
from runner_utils.llm_config import (
    AGENT_STAGES,
    LLMConfig,
    resolve_agent_stages,
    resolve_llm_configs,
    shared_agent_config,
)


def configured_stages(**overrides):
    return {
        name: {
            "thinking": "enabled",
            "reasoning_effort": "high",
            **overrides.get(name, {}),
        }
        for name in AGENT_STAGES
    }


@pytest.mark.parametrize(
    "responses,expected_calls", [([None, "SELECT 1"], 2), ([None, "", None], 3)]
)
def test_empty_completed_text_retry_is_bounded_and_uses_remaining_deadline(
    monkeypatch, responses, expected_calls
):
    from sqlact.llm import LLM
    from sqlact.sql.contracts import ExecutionContext

    lm = LLM(
        "deepseek/deepseek-flash", settings=LLMConfig(num_retries=2), stage="rewrite"
    )
    lm.context = ExecutionContext()
    remaining = iter([60, 50, 40])
    monkeypatch.setattr(lm.context, "remaining", lambda maximum: next(remaining))
    calls, replies = [], iter(responses)

    def completion(**kwargs):
        calls.append(kwargs)
        return ModelResponse(
            choices=[
                {
                    "message": {"role": "assistant", "content": next(replies)},
                    "finish_reason": "stop",
                }
            ]
        )

    monkeypatch.setattr("sqlact.llm.completion", completion)
    if any(responses):
        assert lm.generate("original SQL prompt") == "SELECT 1"
    else:
        with pytest.raises(RuntimeError, match="no text"):
            lm.generate("original SQL prompt")
    assert len(calls) == expected_calls
    assert [c["timeout"] for c in calls] == [60, 50, 40][:expected_calls]
    assert all(c["num_retries"] == 0 for c in calls)
    assert all(c["messages"] == calls[0]["messages"] for c in calls)
    assert [e["attempt"] for e in lm.context.trace] == list(
        range(1, expected_calls + 1)
    )


def test_a_provider_error_finish_is_retried(monkeypatch):
    from sqlact.llm import LLM

    replies = iter([("", "error"), ("SELECT 1", "stop")])

    def completion(**kwargs):
        content, finish = next(replies)
        return ModelResponse(choices=[{"message": {"role": "assistant", "content": content}, "finish_reason": finish}])

    monkeypatch.setattr("sqlact.llm.completion", completion)
    assert LLM("deepseek/deepseek-flash", settings=LLMConfig(num_retries=2)).generate("prompt") == "SELECT 1"


def test_empty_length_response_is_not_retried(monkeypatch):
    from sqlact.llm import LLM

    with patch(
        "sqlact.llm.completion",
        return_value=ModelResponse(
            choices=[
                {
                    "message": {"role": "assistant", "content": ""},
                    "finish_reason": "length",
                }
            ]
        ),
    ) as complete:
        with pytest.raises(RuntimeError, match="finish_reason=length"):
            LLM("deepseek/deepseek-flash").generate("prompt")
        assert complete.call_count == 1


def test_cli_yaml_defaults_and_environment_have_independent_roles(monkeypatch):
    monkeypatch.setenv("EVAL_LLM_MODEL", "unexpected/environment-model")
    config = {
        "model": "legacy/agent",
        "agent": {
            "model": "yaml/agent",
        },
        "evaluator": {"model": "yaml/judge", "max_tokens": None},
    }
    agent, judge = resolve_llm_configs(config, agent_model="cli/agent")
    assert agent.model == "cli/agent"
    assert judge.model == "yaml/judge"
    assert judge.max_tokens is None
    assert (
        resolve_llm_configs(config, evaluator_model="cli/judge")[1].model == "cli/judge"
    )
    assert resolve_llm_configs({"model": "old/model"})[0].model == "old/model"
    assert (
        resolve_llm_configs({}, agent_model="new/agent")[1].model
        == "deepseek/deepseek-flash"
    )


def test_disabled_stage_omits_effort_and_adapter_accepts_parameters():
    base = LLMConfig(thinking="enabled", reasoning_effort="high")
    stages = resolve_agent_stages(
        {
            "agent": {
                "stages": configured_stages(
                    semantic={"thinking": "disabled", "reasoning_effort": None}
                )
            }
        },
        base,
    )
    semantic = stages["semantic"]
    assert semantic.reasoning_effort is None
    assert semantic.request_kwargs()["extra_body"] == {"thinking": {"type": "disabled"}}
    assert stages["rewrite"].reasoning_effort == "high"
    mapped = get_optional_params(
        model="deepseek-flash",
        custom_llm_provider="deepseek",
        extra_body=base.request_kwargs()["extra_body"],
    )
    assert mapped["extra_body"] == {
        "thinking": {"type": "enabled"},
        "reasoning_effort": "high",
    }
    assert "max_tokens" not in base.request_kwargs()


def test_stage_settings_reach_initial_rewrite_semantic_and_answer(
    tmp_path,
):
    config_path = tmp_path / "catalog.json"
    config_path.write_text(json.dumps({"schema": "", "tables": {}}))
    base = LLMConfig()
    stages = resolve_agent_stages(
        {
            "agent": {
                "stages": configured_stages(
                    initial_sql={"reasoning_effort": "high"},
                    rewrite={"reasoning_effort": "max"},
                    semantic={"reasoning_effort": "low", "max_tokens": 9000},
                    answer={"reasoning_effort": "low"},
                    navigation={"thinking": "disabled", "reasoning_effort": None},
                )
            }
        },
        base,
    )
    responses = iter(
        [
            "```sql\nSELECT 1 AS answer;\n```",
            "```sql\nSELECT 1 AS answer;\n```",
            '{"matching_ids": [0], "input_count": 1}',
            "1",
            '{"destination_index": null}',
        ]
    )
    calls = []

    def completion(**kwargs):
        calls.append(kwargs)
        return ModelResponse(
            choices=[
                {
                    "message": {"role": "assistant", "content": next(responses)},
                    "finish_reason": "stop",
                }
            ]
        )

    with (
        patch("sqlact.llm.completion", completion),
    ):
        agent = Agent(
            base.model, str(config_path), llm_config=base, stage_configs=stages
        )
        try:
            initial = agent._gen_initial_sql("Return one", "")
            agent._rewrite_sql("Return one", "", initial)
            assert agent.semantic.judge_many("semantic_like", [("apple", "fruit")]) == [
                True
            ]
            assert (
                agent._synthesize_answer("Return one", pd.DataFrame({"answer": ["one"]}))
                == "1"
            )
        finally:
            agent.conn.close()
    assert [call.get("extra_body") for call in calls] == [
        {"thinking": {"type": "enabled"}, "reasoning_effort": "high"},
        {"thinking": {"type": "enabled"}, "reasoning_effort": "max"},
        {"thinking": {"type": "enabled"}, "reasoning_effort": "low"},
        {"thinking": {"type": "enabled"}, "reasoning_effort": "low"},
    ]
    assert calls[2]["max_tokens"] == 9000


def test_unknown_stage_fails_before_a_run():
    with pytest.raises(ValueError, match="Unknown agent stages"):
        resolve_agent_stages({"agent": {"stages": {"semnatic": {}}}}, LLMConfig())


@pytest.mark.parametrize("field", ["thinking", "reasoning_effort"])
def test_agent_shared_reasoning_defaults_are_rejected(field):
    with pytest.raises(ValueError, match="belong in agent.stages"):
        resolve_llm_configs({"agent": {field: None}})


@pytest.mark.parametrize("stage", AGENT_STAGES)
def test_every_stage_must_be_configured(stage):
    stages = configured_stages()
    stages.pop(stage)
    with pytest.raises(ValueError, match="Missing agent.stages"):
        resolve_agent_stages({"agent": {"stages": stages}}, LLMConfig())


@pytest.mark.parametrize("field", ["thinking", "reasoning_effort"])
def test_stage_reasoning_fields_cannot_be_omitted(field):
    stages = configured_stages()
    stages["semantic"].pop(field)
    with pytest.raises(ValueError, match="semantic requires explicit"):
        resolve_agent_stages({"agent": {"stages": stages}}, LLMConfig())


def test_resolved_configuration_round_trip_keeps_reasoning_only_in_stages():
    config = {
        "agent": {"model": "deepseek/deepseek-flash", "stages": configured_stages()}
    }
    agent, evaluator = resolve_llm_configs(config)
    stages = resolve_agent_stages(config, agent)
    serialized = {
        "agent": shared_agent_config(agent)
        | {"stages": {name: value.to_dict() for name, value in stages.items()}},
        "evaluator": evaluator.to_dict(),
    }
    assert "thinking" not in serialized["agent"]
    assert "reasoning_effort" not in serialized["agent"]
    resolved_agent, _ = resolve_llm_configs(serialized)
    assert resolve_agent_stages(serialized, resolved_agent) == stages
