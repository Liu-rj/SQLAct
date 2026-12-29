import json
import multiprocessing as mp
import os
import signal
import time
from types import SimpleNamespace

from litellm.types.utils import ModelResponse

from evaluation_harness import llm_metrics as metrics
from runner_utils.task_accounting import TaskAccounting, supervision_expired


def test_response_is_accounted_before_caller_receives_it(monkeypatch):
    import litellm
    metrics.reset_llm_metrics()
    response = ModelResponse(usage={"prompt_tokens": 20, "completion_tokens": 10,
                                    "total_tokens": 30, "prompt_cache_hit_tokens": 10,
                                    "completion_tokens_details": {"reasoning_tokens": 4}})
    monkeypatch.setattr(litellm, "completion", lambda **_: response)
    metrics.install_litellm_metrics_callback()
    assert metrics.completion(model="deepseek/fixture") is response
    counted = metrics.get_llm_metrics(include_calls=True)
    assert counted["calls"] == 1
    assert counted["total_tokens"] == 30
    assert counted["cached_tokens"] == 10
    assert counted["reasoning_tokens"] == 4


def test_local_cache_hit_does_not_count_a_provider_call():
    metrics.reset_llm_metrics()
    metrics.record_response(SimpleNamespace(cache_hit=True, usage={}), model="deepseek/fixture")
    assert metrics.get_llm_metrics()["calls"] == 0


def test_agent_deadline_does_not_apply_to_evaluation_or_finalization(tmp_path):
    with TaskAccounting(tmp_path / "state", create=True) as state:
        start = state.start_agent(.001)
        state.stop_agent(ended=start + .0005)
        time.sleep(.01)
        state.update(phase="evaluation", evaluation_started=time.monotonic())
        assert supervision_expired(state.read(), .001, evaluation_limit=1) is None
        state.update(phase="finalizing")
        assert supervision_expired(state.read(), .001) is None


def _frozen_worker(path, connection):
    with TaskAccounting(path) as state:
        metrics.reset_llm_metrics()
        metrics.set_shared_accounting(state)
        state.start_agent(.1)
        metrics.record_llm_call(source="litellm", usage={"prompt_tokens": 15, "completion_tokens": 10})
        connection.send("ready")
        # A task stuck in native code cannot execute a finally/save handler.
        os.kill(os.getpid(), signal.SIGSTOP)


def test_parent_recovers_known_usage_after_hard_kill(tmp_path):
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    with TaskAccounting(tmp_path / "state", create=True) as state:
        process = ctx.Process(target=_frozen_worker, args=(str(state.path), child))
        process.start()
        try:
            assert parent.poll(20)
            assert parent.recv() == "ready"
            process.kill()
            process.join(timeout=5)
            snapshot = state.read()
            assert snapshot["llm"]["total_tokens"] == 25
            assert snapshot["llm"]["calls"] == 1
            assert snapshot["phase"] == "agent"
        finally:
            if process.is_alive():
                process.kill()
                process.join()


def test_worker_timing_excludes_artifacts_evaluation_and_cleanup(tmp_path, monkeypatch):
    import run
    import yaml
    from pathlib import Path
    config = run.DotDict(yaml.safe_load(Path("run_configs/gpt-6.1-sol.yml").read_text()))
    config.e2e.task_timeout_sec = 6
    clock = SimpleNamespace(value=1.0)
    monkeypatch.setattr(run.time, "monotonic", lambda: clock.value)

    class Env:
        def __init__(self, **kwargs):
            clock.value += 20
            self.reward = 0
            self.steps = 0
        def get_objective(self): return "fixture"
        def get_url(self): return "http://fixture"
        def status(self): return {"reward": self.reward}
        def evaluate(self):
            assert self.task_deadline is None
            clock.value += 60
            self.reward = 1
            self.eval_status, self.eval_error = "completed", None
        def close(self): clock.value += 50

    class Agent:
        def __init__(self, *args, **kwargs): self.context = SimpleNamespace(deadline=None)
        def act(self, objective, env):
            clock.value += 5
            metrics.record_llm_call(source="litellm", usage={"prompt_tokens": 10, "completion_tokens": 20})
            env.on_agent_finished()
            clock.value += 3  # Return unwinding/terminal diagnostic work.
            return "answer"
        def save_artifacts(self, env): clock.value += 40

    monkeypatch.setattr(run, "WebArenaEnvironmentWrapper", Env)
    monkeypatch.setattr(run, "Agent", Agent)
    task = tmp_path / "1.json"
    task.write_text(json.dumps({"task_id": 1, "intent": "fixture", "sites": ["shopping"]}))
    result = run._run_one_task(config_file=task, config=config, model=config.agent.model,
                               exploration_config="unused", include_call_details=True, artifact_dir=tmp_path)
    assert result["agent_elapsed_sec"] == 5
    assert result["elapsed_sec"] == 5
    assert result["evaluation_elapsed_sec"] == 60
    assert result["cleanup_elapsed_sec"] == 50
    assert result["total_elapsed_sec"] == 178
    assert result["reward"] == 1
    assert not result["timed_out"]
    assert result["llm"]["total_tokens"] == 30
