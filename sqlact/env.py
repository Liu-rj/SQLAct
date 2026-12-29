# Modified from AgentOccam (Apache License 2.0) for SQLAct; see NOTICE.
import base64
import json
import time
from pathlib import Path

from browser_env import (
    create_id_based_action,
    create_id_based_actions,
    StateInfo,
    Trajectory,
    ActionTypes,
    ScriptBrowserEnv,
)
from browser_env.processors import TreeNode
from browser_env.utils import DetachedPage
from evaluation_harness.evaluators import evaluator_router
from .obs_opt import (
    prune_tree,
    translate_node_to_str,
)


class MaxStepsExceededError(BaseException):
    """Raised when the browser trajectory exceeds its hard step budget."""


class TrajectoryTerminatedError(BaseException):
    """Raised when an action is attempted after trajectory termination."""


class WebArenaEnvironmentWrapper:
    def __init__(
        self,
        config_file,
        max_browser_rows=300,
        max_steps=50,
        slow_mo=1,
        observation_type="accessibility_tree",
        current_viewport_only=False,
        viewport_size={"width": 1280, "height": 720},
        headless=False,
        global_config=None,
        artifact_dir=None,
    ):
        env_config = getattr(global_config, "env", None)
        self.webarena_env = ScriptBrowserEnv(
            headless=headless,
            slow_mo=slow_mo,
            observation_type=observation_type,
            current_viewport_only=current_viewport_only,
            viewport_size=viewport_size,
            global_config=global_config,
            # The text agent consumes neither set-of-mark labels nor full-page
            # screenshots; the load event plus a short settle replaces 5 s sleeps.
            sleep_after_execution=float(
                getattr(env_config, "sleep_after_execution", 0.5)
            ),
            annotate_page=bool(getattr(env_config, "annotate_page", False)),
        )
        self.config_file = config_file
        with open(self.config_file, "r") as f:
            self.config = json.load(f)
        self.global_config = global_config

        self.obs, self.info = self.webarena_env.reset(
            options={"config_file": self.config_file}
        )
        self.terminated = False
        self.objective = self.config["intent"]
        self.url = self.config["start_url"]
        self.max_browser_rows = max_browser_rows
        self.max_steps = max_steps
        self.steps = 0
        self.is_done = False
        self.reward = 0.0

        self.trajectory: Trajectory = []
        self.update_webarena_metrics()
        self._initialize_artifact_capture(artifact_dir)

    def reset(self):
        self.obs, self.info = self.webarena_env.reset(
            options={"config_file": self.config_file}
        )

    def close(self):
        self.webarena_env.close()

    def _initialize_artifact_capture(self, artifact_dir) -> None:
        self.artifact_dir = Path(artifact_dir) if artifact_dir else None
        self.steps_summary_path = None
        if self.artifact_dir is None:
            return

        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.steps_summary_path = self.artifact_dir / "steps.txt"
        self.steps_summary_path.write_text(f"[Initial] {self.webarena_env.page.url}\n")
        self._capture_step_screenshot("step_000_initial.png")

    def _append_step_summary(self, action: str) -> None:
        summary_path = getattr(self, "steps_summary_path", None)
        if summary_path is None:
            return
        if getattr(self, "defer_artifacts", False):
            self.__dict__.setdefault("_pending_steps", []).append(f"[Step {self.steps}] {action}\n")
            return
        with summary_path.open("a") as f:
            f.write(f"[Step {self.steps}] {action}\n")

    def _capture_step_screenshot(self, filename: str) -> None:
        artifact_dir = getattr(self, "artifact_dir", None)
        if artifact_dir is None:
            return
        try:
            screenshot_path = artifact_dir / filename
            raw_image = self.info.get("images", {}).get("raw_image")
            if getattr(self, "defer_artifacts", False):
                content = base64.b64decode(raw_image) if raw_image else self.webarena_env.page.screenshot(full_page=False, timeout=3000)
                self.__dict__.setdefault("_pending_images", {})[filename] = content
                return
            if raw_image:
                screenshot_path.write_bytes(base64.b64decode(raw_image))
            else:
                self.webarena_env.page.screenshot(
                    path=str(screenshot_path),
                    full_page=False,
                    timeout=3000,
                )
        except Exception as exc:
            print(f"Warning: could not capture {filename}: {exc}")

    def save_artifacts(self):
        pending = self.__dict__.pop("_pending_steps", [])
        if pending:
            with self.steps_summary_path.open("a") as stream:
                stream.writelines(pending)
        for filename, content in self.__dict__.pop("_pending_images", {}).items():
            (self.artifact_dir / filename).write_bytes(content)

    def get_url(self):
        return self.url

    def get_page_contexts(self) -> list[dict[str, object]]:
        """Return URL and AX-tree context for every open browser tab."""
        browser_env = self.webarena_env
        current_page = browser_env.page
        pages = list(current_page.context.pages)
        text_processor = browser_env.observation_handler.text_processor
        contexts: list[dict[str, object] | None] = [None] * len(pages)

        # Process the active page last so AX-tree element metadata remains aligned
        # with the page browser tools will act on next.
        ordered_pages = [page for page in pages if page is not current_page]
        ordered_pages.append(current_page)
        for page in ordered_pages:
            text_obs = text_processor.process(
                page,
                browser_env.get_page_client(page),
                "",
            )
            if page is current_page and hasattr(self, "obs"):
                self.obs["text"] = text_obs
            if self.global_config and self.global_config.env.prune:
                root_node = text_obs[1]
                assert isinstance(root_node, TreeNode)
                pruned_root = prune_tree(self.objective, root_node, mode="node")
                assert isinstance(pruned_root, TreeNode)
                page_text = translate_node_to_str(
                    node=pruned_root,
                    mode="concise",
                )
            else:
                page_text = text_obs[0] if isinstance(text_obs, tuple) else text_obs
                if self.max_browser_rows > 0:
                    page_text = "\n".join(
                        page_text.split("\n")[: self.max_browser_rows]
                    )

            index = pages.index(page)
            contexts[index] = {
                "url": page.url,
                "title": page.title(),
                "is_current": page is current_page,
                "axtree": page_text,
            }

        self.url = current_page.url
        return [context for context in contexts if context is not None]

    def get_objective(self):
        return self.objective

    def get_sites(self):
        return self.config["sites"]

    def resolve_link_href(self, element_id: str) -> str | None:
        """Resolve an accessibility-tree element ID to its enclosing link URL."""
        text_processor = self.webarena_env.observation_handler.text_processor
        node_info = text_processor.obs_nodes_info.get(str(element_id))
        if not node_info or node_info.get("backend_id") is None:
            return None

        try:
            client = self.webarena_env.get_page_client(self.webarena_env.page)
            remote_object = client.send(
                "DOM.resolveNode",
                {"backendNodeId": int(node_info["backend_id"])},
            )
            response = client.send(
                "Runtime.callFunctionOn",
                {
                    "objectId": remote_object["object"]["objectId"],
                    "functionDeclaration": """
                        function() {
                            const element = this.nodeType === 1
                                ? this
                                : this.parentElement;
                            const link = element && element.closest("a[href]");
                            return link ? link.href : null;
                        }
                    """,
                    "returnByValue": True,
                },
            )
        except Exception as e:
            print(f"Warning: Could not resolve link ID '{element_id}': {e}")
            return None

        href = response.get("result", {}).get("value")
        return str(href) if href else None

    def observation(self):
        self.url = self.webarena_env.page.url
        if self.global_config and self.global_config.env.prune:
            root_node = self.obs["text"][1]
            assert isinstance(root_node, TreeNode)
            DOM_root_node = prune_tree(self.objective, root_node, mode="node")
            assert isinstance(DOM_root_node, TreeNode)
            DOM_str = translate_node_to_str(node=DOM_root_node, mode="concise")
            return {"text": DOM_str, "image": self.obs["image"], "node": DOM_root_node}
        else:
            browser_content = self.obs["text"][0]
            if self.max_browser_rows > 0:
                browser_content = browser_content.split("\n")[: self.max_browser_rows]
                browser_content = "\n".join(browser_content)
            return {"text": browser_content}

    def done(self):
        if self.is_done:
            return True
        return False

    def status(self):
        return {
            "done": self.is_done,
            "reward": self.reward,
            "success": float(self.reward == 1.0),
            "num_actions": self.steps,
        }

    def stop_with_answer(self, answer: str):
        """Record a terminal answer and run evaluation without consuming steps.

        Used when the agent finishes without a browser-level stop (an
        unrecoverable failure or a declined task): the step budget may
        already be exhausted, so this bypasses step() and closes the
        trajectory directly.
        """
        if self.is_done:
            return
        self.update_webarena_metrics(
            {"action_type": ActionTypes.STOP, "answer": answer}
        )

    def navigate_final(self, url: str):
        """Land after SQL execution without rebuilding browser action markers.

        No later agent action consumes an AX tree. Avoid the expensive full-page
        screenshot/DOM instrumentation used by an interactive browser step.
        """
        if self.is_done:
            raise TrajectoryTerminatedError("Browser trajectory has already terminated")
        if self.steps >= self.max_steps:
            raise MaxStepsExceededError("No browser step remains for final navigation")
        self.steps += 1
        action = f"goto [{url}] [0]"
        self._append_step_summary(action)
        print(f"[Step {self.steps}] {action}")
        remaining = (
            max(0.1, getattr(self, "task_deadline", None) - time.monotonic())
            if getattr(self, "task_deadline", None)
            else 30
        )
        page = self.webarena_env.page
        try:
            page.goto(url, wait_until="domcontentloaded", timeout=min(30, remaining) * 1000)
        except Exception:
            # A slow page has often committed the navigation already; URL
            # evaluators need only that. Otherwise wait for the commit once more.
            if page.url != url:
                remaining = (
                    max(0.1, self.task_deadline - time.monotonic())
                    if getattr(self, "task_deadline", None)
                    else 30
                )
                page.goto(url, wait_until="commit", timeout=min(30, remaining) * 1000)
        finally:
            self.url = page.url
        self.obs = {"text": f"Final page: {self.url}"}
        try:
            content = page.content()
        except Exception:
            content = ""
        self.info = {"page": DetachedPage(self.url, content)}
        self.update_webarena_metrics(create_id_based_action(action))
        artifact = getattr(self, "artifact_dir", None)
        if artifact:
            self._capture_step_screenshot(f"step_{self.steps:03d}.png")
        return self.status()

    def step(self, action):
        if self.is_done:
            raise TrajectoryTerminatedError(
                "Browser trajectory has already terminated; no further actions are allowed."
            )
        self.steps = self.steps + 1
        print(f"[Step {self.steps}] {action}")
        print("*" * 50)
        self._append_step_summary(action)
        try:
            if self.steps > self.max_steps:
                message = (
                    f"Trajectory failed: did not finish within maximum allowed "
                    f"steps ({self.max_steps}); attempted step {self.steps}."
                )
                print(message)
                # The terminal answer recorded for evaluation is the
                # benchmark's unachievable token; the error detail stays in
                # the log and the run record via the raised exception.
                action_cmd = create_id_based_action("stop [N/A]")
                self.update_webarena_metrics(action_cmd)
                raise MaxStepsExceededError(message)

            if action is None or action == "":
                action_cmds = []
            else:
                try:
                    action_cmds = create_id_based_actions(action)
                    if not action_cmds:
                        return False
                except Exception as e:
                    print(f"Invalid action syntax: {e}")
                    action_cmds = []

            for action_cmd in action_cmds:
                if self.is_done:
                    raise TrajectoryTerminatedError(
                        "Browser trajectory terminated before all actions were executed."
                    )
                try:
                    if action_cmd["action_type"] == ActionTypes.STOP:
                        self.update_webarena_metrics(action_cmd)
                        continue
                    self.obs, _, self.terminated, _, self.info = self.webarena_env.step(
                        action_cmd
                    )
                    # Endpoint-backed reads can finish without calling the
                    # wrapper's observation() helper.  Keep task metadata and
                    # URL evaluators aligned with the page actually navigated.
                    self.url = self.webarena_env.page.url
                    self.update_webarena_metrics(action_cmd)
                except Exception as e:
                    print(f"Error occurred while taking step: {e}")

            return self.status()
        finally:
            self._capture_step_screenshot(f"step_{self.steps:03d}.png")

    def update_webarena_metrics(self, action_cmd=None):
        # Append action (if any) and resulting sate
        was_done = self.is_done
        if action_cmd:
            self.trajectory.append(action_cmd)
            if action_cmd["action_type"] == ActionTypes.STOP:
                self.is_done = True

        if not self.is_done:  # If we are done, no need to append state
            state_info: StateInfo = {"observation": self.obs, "info": self.info}
            self.trajectory.append(state_info)

        if self.is_done and not was_done:
            callback = getattr(self, "before_evaluation", None)
            if callback:
                callback()
            finished = getattr(self, "on_agent_finished", None)
            if finished:
                finished()
            if getattr(self, "defer_evaluation", False):
                return
            self.evaluate()

    def evaluate(self):
        """Evaluate the terminal trajectory independently of the agent deadline."""
        self.eval_status = "completed"
        self.eval_error = None
        try:
            evaluator = evaluator_router(self.config_file)
            self.reward = evaluator(
                trajectory=self.trajectory,
                config_file=self.config_file,
                page=self.webarena_env.page,
                client=self.webarena_env.get_page_client(self.webarena_env.page),
            )
        except Exception as e:
            self.eval_status = "error"
            self.eval_error = repr(e)
            self.reward = 0
