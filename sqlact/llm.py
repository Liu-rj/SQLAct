import logging
import os

# LiteLLM's settings for every run. Prices come from the list in the installed package, not from a download at start
# (LiteLLM reads this variable when it is imported; the task processes inherit it). Its log shows errors only.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import litellm
from litellm._logging import verbose_logger
from litellm.types.utils import ModelResponse
from typing import List, Tuple

from evaluation_harness.llm_metrics import completion
from runner_utils.llm_backends import CACHE_MARK, load_model_credentials
from runner_utils.llm_config import LLMConfig

litellm.telemetry = False
litellm.suppress_debug_info = True
verbose_logger.setLevel(logging.ERROR)
for _handler in verbose_logger.handlers:
    _handler.setLevel(logging.ERROR)

load_model_credentials()


class LLM:
    def __init__(
        self,
        model: str,
        settings: LLMConfig | None = None,
        stage: str | None = None,
    ):
        self.model = model
        self.settings = settings or LLMConfig(model=model)
        self.context = None
        self.stage = stage

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        history_messages: List[Tuple[str, str]] | None = None,
        cache_conversation: bool = False,
        **kwargs,
    ) -> str:
        """Send one chat request.

        system_prompt must be fixed text (instructions, schema): it is marked for
        caching and shared by every call that sends it. With cache_conversation,
        the latest turns are marked too, because the next call extends this
        conversation (at most four marks in total, Anthropic's limit).
        """
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt, CACHE_MARK: True})

        history_messages = [
            {"role": r, "content": m} for r, m in (history_messages or [])
        ]

        messages.extend(history_messages)
        messages.append({"role": "user", "content": prompt})
        if cache_conversation:
            turns = messages[1:] if system_prompt else messages
            for message in turns[-3:]:
                message[CACHE_MARK] = True
        defaults = self.settings.request_kwargs()
        if "extra_body" in defaults and "extra_body" in kwargs:
            kwargs["extra_body"] = defaults["extra_body"] | kwargs["extra_body"]
        kwargs = defaults | kwargs
        # Bounded waits: a stalled provider connection must fail and retry,
        # not wedge the trajectory on a dead socket indefinitely.
        kwargs.setdefault("timeout", 300)
        kwargs.setdefault("num_retries", 2)
        empty_retries = min(2, max(0, int(kwargs["num_retries"])))
        timeout = float(kwargs["timeout"])
        for attempt in range(empty_retries + 1):
            if self.context is not None:
                kwargs["timeout"] = self.context.remaining(timeout)
                kwargs["num_retries"] = 0
            response = completion(model=self.model, messages=messages, **kwargs)
            assert isinstance(response, ModelResponse)
            choice = response.choices[0]
            if self.context is not None:
                self.context.record(
                    "llm_response",
                    stage=self.stage,
                    attempt=attempt + 1,
                    request_config={
                        key: kwargs.get(key)
                        for key in (
                            "max_tokens",
                            "timeout",
                            "num_retries",
                            "reasoning_effort",
                            "extra_body",
                        )
                    },
                    finish_reason=choice.finish_reason,
                    content_chars=len(choice.message.content or ""),
                    response_model=response.model,
                )
            if choice.message.content and choice.message.content.strip():
                return choice.message.content
            # Retry an empty completed response, or a provider error reported
            # inside a successful response (finish_reason "error"), which the
            # transport retries never see. This does not rerun SQL, tools or
            # writes, and every attempt shares the task deadline.
            if choice.finish_reason not in ("stop", "error") or attempt == empty_retries:
                raise RuntimeError(
                    f"LLM returned no text (finish_reason={choice.finish_reason})"
                )
