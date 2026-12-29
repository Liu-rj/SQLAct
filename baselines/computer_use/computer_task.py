"""Run one web task with OpenAI's `computer` tool (Responses API). Runs inside the sandbox.

The loop is the one in OpenAI's guide (developers.openai.com/api/docs/guides/tools-computer-use, "Use the computer
tool", and the integration guide's "Repeat the computer-use loop"): send the task with the `computer` tool enabled;
while the response holds a computer_call, carry out its actions on the browser, take a screenshot of the page and
return it as the computer_call_output, continuing the conversation with previous_response_id; the first response
without a tool call is the model's answer.

Added to that loop (see browser_driver.py): the browser controls that a page screenshot lacks, as function tools
(open_url, go_back, go_forward, list_tabs, switch_tab, open_tab, close_tab), and notices for what a visible browser
would show but a screenshot does not (a tab opened by the page, a page dialog). ledger.json records the token use of
each request.

Usage: python computer_task.py REQUEST.json
"""

import base64
import json
import os
import socket
import sys
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path

MARKS = {"process_start": time.time()}
API_URL = "https://api.openai.com/v1/responses"
RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504, 520, 522, 524, 529}
# Never retried: the account cannot pay, or the key is wrong.
FATAL_MARKERS = ("insufficient_quota", "invalid_api_key", "incorrect api key", "billing_hard_limit")


class ApiError(Exception):
    pass


class TimeUp(Exception):
    pass


class Ledger:
    """One record per HTTP request to the model API (retries included), with the provider-reported usage."""

    def __init__(self, path):
        self.path = Path(path)
        self.records = []

    def add(self, role, status_code, started, data=None, error=None):
        record = {"role": role, "status_code": status_code, "started_at_unix": started, "ended_at_unix": time.time(),
                  "api": "responses"}
        if isinstance(data, dict):
            record.update(model=data.get("model"), usage=data.get("usage"), finish_reason=data.get("status"),
                          response_id=data.get("id"))
            if data.get("error"):
                record["error"] = str(data["error"])[:1000]
        if error:
            record["error"] = str(error)[:1000]
        self.records.append(record)
        self.write()

    def write(self):
        self.path.write_text(json.dumps({"requests": self.records}, indent=1))


class Api:
    def __init__(self, key, ledger, deadline, timeout=300, retries=5):
        self.key, self.ledger, self.deadline, self.timeout, self.retries = key, ledger, deadline, timeout, retries

    def create(self, body, role="agent"):
        data = json.dumps(body).encode()
        for attempt in range(self.retries + 1):
            remaining = self.deadline - time.time()
            if remaining <= 1:
                raise TimeUp("The task's time limit was reached before a model request")
            started = time.time()
            request = urllib.request.Request(API_URL, data=data, method="POST", headers={
                "Authorization": f"Bearer {self.key}", "Content-Type": "application/json"})
            retry_after = None
            try:
                with urllib.request.urlopen(request, timeout=min(self.timeout, remaining)) as response:
                    result = json.loads(response.read())
                    self.ledger.add(role, response.status, started, data=result)
                    return result
            except urllib.error.HTTPError as exc:
                text = exc.read().decode("utf-8", "replace")
                self.ledger.add(role, exc.code, started, error=text)
                fatal = any(marker in text.lower() for marker in FATAL_MARKERS)
                if exc.code not in RETRY_STATUS or fatal or attempt == self.retries:
                    raise ApiError(f"HTTP {exc.code}: {text[:1500]}") from None
                retry_after = exc.headers.get("Retry-After")
            except (urllib.error.URLError, TimeoutError, socket.timeout, ConnectionError, ValueError) as exc:
                self.ledger.add(role, None, started, error=f"{type(exc).__name__}: {exc}")
                if time.time() >= self.deadline - 1:
                    raise TimeUp("The task's time limit was reached during a model request") from None
                if attempt == self.retries:
                    raise ApiError(f"Model request failed: {type(exc).__name__}: {exc}") from None
            try:
                pause = float(retry_after) if retry_after else 2.0 * 2 ** attempt
            except ValueError:
                pause = 2.0 * 2 ** attempt
            pause = min(pause, 60.0)
            if time.time() + pause >= self.deadline - 1:
                raise TimeUp("The task's time limit was reached while waiting to retry a model request")
            time.sleep(pause)
        raise ApiError("Model request failed")


def message_text(response):
    parts = []
    for item in response.get("output") or []:
        if item.get("type") == "message":
            for part in item.get("content") or []:
                if part.get("type") in ("output_text", "text") and part.get("text"):
                    parts.append(part["text"])
    return "\n".join(parts).strip()


def tool_calls(response):
    return [item for item in response.get("output") or [] if item.get("type") in ("computer_call", "function_call")]


def request_body(model, tools, **fields):
    """No sampling settings; one tool call per turn (a computer_call already batches its actions)."""
    body = {"model": model["name"], "tools": tools, "max_output_tokens": model["max_output_tokens"],
            "parallel_tool_calls": False, **fields}
    if model.get("effort"):
        body["reasoning"] = {"effort": model["effort"]}
    return body


def check_response(response):
    status = response.get("status")
    if status in (None, "completed"):
        return
    if status == "incomplete" and tool_calls(response):
        return  # cut after a complete tool call: carry it out
    detail = response.get("incomplete_details") or response.get("error")
    raise ApiError(f"The model's response ended with status {status}: {json.dumps(detail)[:500]}")


def run_task(request, output):
    from playwright.sync_api import sync_playwright
    from browser_driver import Browser, function_tools

    settings, model = request["computer"], request["model"]
    ledger = Ledger(output / "ledger.json")
    shots = output / "shots"
    if settings.get("save_screenshots"):
        shots.mkdir(exist_ok=True)
    counts = {"model_calls": 0, "computer_calls": 0, "actions": {}, "function_calls": {}, "action_errors": 0,
              "function_errors": 0, "safety_checks": [], "notices": 0, "screenshots": 0}
    summary = {"status": "agent_error", "answer": ""}
    deadline = MARKS["process_start"] + request["time_limit_sec"] - 5
    api = Api(os.environ["OPENAI_API_KEY"], ledger, deadline,
              timeout=settings["request_timeout_sec"], retries=settings["request_retries"])
    tools = [{"type": "computer"}, *function_tools()]
    trace = (output / "trace.jsonl").open("a")

    def log(record):
        trace.write(json.dumps(record, ensure_ascii=False) + "\n")
        trace.flush()

    with sync_playwright() as playwright:
        browser = Browser(playwright, request["cdp_url"], request["initial_target_id"],
                          settle_ms=settings["settle_ms"], select_shim=settings["select_shim"],
                          accept_dialogs=settings["accept_dialogs"], start_urls=request.get("start_urls") or ())
        MARKS["ready"] = time.time()

        def picture():
            png = browser.screenshot()
            counts["screenshots"] += 1
            if settings.get("save_screenshots"):
                (shots / f"{counts['screenshots']:03d}.png").write_bytes(png)
            return "data:image/png;base64," + base64.b64encode(png).decode()

        def finish(status, **extra):
            MARKS.setdefault("agent_done", time.time())
            try:
                browser.finish()
                page = browser.current()
                extra.update(final_target_id=browser.final_target_id(), final_url=page.url,
                             viewport=list(browser.size), tabs=len(browser.pages()))
            except Exception as exc:
                extra["final_page_error"] = f"{type(exc).__name__}: {exc}"
            return {**summary, "status": status, **counts, "dialogs": browser.dialogs, **extra}

        try:
            MARKS["agent_start"] = time.time()
            response = api.create(request_body(model, tools, input=request["prompt"]))
            while True:
                counts["model_calls"] += 1
                check_response(response)
                calls = tool_calls(response)
                record = {"model_call": counts["model_calls"], "response_id": response.get("id"),
                          "at_unix": time.time(), "usage": response.get("usage"), "text": message_text(response)[:2000],
                          "calls": []}
                if not calls:
                    log(record)
                    break
                if counts["model_calls"] >= settings["max_model_calls"]:
                    log(record)
                    raise ApiError(f"Stopped after {settings['max_model_calls']} model calls (max_model_calls)")
                outputs = []
                for item in calls:
                    if item["type"] == "computer_call":
                        counts["computer_calls"] += 1
                        actions = item.get("actions") or ([item["action"]] if item.get("action") else [])
                        done = []
                        for action in actions:
                            kind = action.get("type")
                            counts["actions"][kind] = counts["actions"].get(kind, 0) + 1
                            try:
                                browser.act(action)
                                done.append(action)
                            except Exception as exc:
                                counts["action_errors"] += 1
                                error = f"{type(exc).__name__}: {str(exc)[:300]}"
                                done.append({**action, "error": error})
                                browser.notices.append(
                                    f"The action {json.dumps(action)[:300]} could not be carried out ({error}); "
                                    "the actions after it in the same batch were skipped.")
                                break
                        browser.settle()
                        result = {"type": "computer_call_output", "call_id": item["call_id"],
                                  "output": {"type": "computer_screenshot", "image_url": picture(),
                                             "detail": "original"}}
                        checks = item.get("pending_safety_checks") or []
                        if checks:
                            counts["safety_checks"].extend(checks)
                            if settings["acknowledge_safety_checks"]:
                                result["acknowledged_safety_checks"] = checks
                        outputs.append(result)
                        record["calls"].append({"type": "computer_call", "actions": done, "safety_checks": checks})
                    else:
                        name = item.get("name")
                        counts["function_calls"][name] = counts["function_calls"].get(name, 0) + 1
                        with_picture = True
                        try:
                            arguments = json.loads(item.get("arguments") or "{}")
                            text, with_picture = browser.call(name, arguments)
                        except Exception as exc:
                            counts["function_errors"] += 1
                            arguments = item.get("arguments")
                            text = f"Error: {type(exc).__name__}: {str(exc)[:400]}"
                        content = [{"type": "input_text", "text": text}]
                        if with_picture:
                            content.append({"type": "input_image", "image_url": picture(), "detail": "original"})
                        outputs.append({"type": "function_call_output", "call_id": item["call_id"], "output": content})
                        record["calls"].append({"type": "function_call", "name": name, "arguments": arguments,
                                                "result": text[:500]})
                notices = browser.drain_notices()
                if notices:
                    counts["notices"] += len(notices)
                    record["notices"] = notices
                    outputs.append({"role": "user", "content": [
                        {"type": "input_text", "text": "[browser notice] " + " ".join(notices)}]})
                try:
                    record["url"] = browser.current().url
                except Exception:
                    pass
                log(record)
                response = api.create(request_body(model, tools, previous_response_id=response["id"], input=outputs))
            MARKS["agent_done"] = time.time()
            return finish("completed", answer=message_text(response))
        except TimeUp as exc:
            return finish("timed_out", error=str(exc))
        except ApiError as exc:
            return finish("agent_error", error=str(exc))
        except Exception as exc:
            return finish("agent_error", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()[-6000:])
        finally:
            ledger.write()
            trace.close()


def main():
    request = json.loads(Path(sys.argv[1]).read_text())
    output = Path(request["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    result = {"status": "agent_error", "answer": ""}
    try:
        result = run_task(request, output)
    except BaseException as exc:  # agent.py reads the error from the result
        result = {"status": "agent_error", "answer": "", "error": f"{type(exc).__name__}: {exc}",
                  "traceback": traceback.format_exc()[-6000:]}
    finally:
        MARKS["finished"] = time.time()
        result["timing"] = MARKS
        (output / "result.json").write_text(json.dumps(result, indent=1, default=str))
        print(json.dumps({"status": result.get("status"), "answer": result.get("answer")}))
    return 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    # Leave without the interpreter's shutdown: a Playwright connection to a running browser can keep the process alive.
    os._exit(code)
