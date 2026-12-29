"""One builder call of the refinement: a task of the stream failed twice, and a Claude Code session decides why and,
when a better table spec would have led to success, improves the spec.

Started by refine_stream.py: python -m spec_refine.refine_call SITE_CONFIG --workspace DIR --call-id ID

refine_stream.py prepares DIR/work, the session's /work:
  table_specs/SITE_config.json   the current spec, which the session edits in place
  failure/                       the task with its ground truth, both attempts, and the spec before the call
and reads back work/verdict.json and the spec. DIR/work/notes/ carries over between calls. DIR/session/call_ID/ keeps
the call's transcript and summary.json.

The session follows REFINE_GUIDE.md. It gets no agent model, but it can ask for the failed task to be run again on its
changed spec: run_task.py leaves a request in work/failure/, and refine_stream.py carries the run out and answers.
"""

import argparse
import time
from pathlib import Path

from runner_utils.llm_backends import load_model_credentials
from runner_utils.sandbox.claude_cli import STOP, run_cli
from runner_utils.sandbox.claude_sandbox import claude_provider
from runner_utils.site_config import load_site
from spec_build.session import MODEL, ROOT, TOOLS, copy_engine, guide_fields, open_sandbox, write_summary

HERE = Path(__file__).resolve().parent
EFFORT = "high"
MINUTES = 60          # the call's time; then the session is asked to finish
GRACE_MINUTES = 6     # the time to finish after that; then the call is stopped
TASK_RUNS = 5         # runs of the failed task that the session may ask for

PROMPT = ("This is one call of an unattended series; nobody will answer questions. Read /engine/SESSION_GUIDE.md and "
          "follow it: the failed task is in /work/failure/. You have about {minutes} minutes for this call, until about "
          "{until} UTC (`date` shows the time).")
WRAPUP = ("The call's time is up. Finish the step you are on, make sure the config loads, write /work/verdict.json and "
          "end your turn. You have {minutes} minutes; then the call is stopped.")
CONTINUE = ("The call is not finished: /work/verdict.json does not exist. Finish, write it as the guide says, and end "
            "your turn.")


class CallControl:
    """Asks the session to finish when the call's time is up, stops it after the grace time, and asks it to go on when
    it ends its turn without a verdict."""

    def __init__(self, work, soft, grace):
        self.work, self.soft, self.grace = work, soft, grace
        self.start = time.monotonic()
        self.wrapup_at = None
        self.continues = 0

    def tick(self):
        now = time.monotonic()
        if self.wrapup_at is None and now - self.start >= self.soft:
            self.wrapup_at = now
            return WRAPUP.format(minutes=f"{self.grace / 60:g}")
        if self.wrapup_at is not None and now - self.wrapup_at >= self.grace:
            return STOP
        return None

    def on_result(self, event):
        if event.get("is_error") or (self.work / "verdict.json").exists() or self.continues >= 2:
            return None
        self.continues += 1
        return CONTINUE


def render_guide(site):
    return (HERE / "REFINE_GUIDE.md").read_text().format(
        **guide_fields(site), task_runs=TASK_RUNS,
        auth_note=("The site needs no login." if not site.login else
                   f"`run_sql.py` signs in and writes the login state\n`/work/.auth/{site.name}_state.json` when it is missing "
                   "or no longer valid."))


def main():
    parser = argparse.ArgumentParser(description="One builder call of the refinement (started by refine_stream.py).")
    parser.add_argument("site", type=load_site, metavar="SITE_CONFIG")
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--call-id", required=True)
    parser.add_argument("--api-key", action="store_true")
    args = parser.parse_args()

    load_model_credentials()
    provider = claude_provider(MODEL, args.api_key)
    base = args.workspace.resolve()
    work, folder = base / "work", base / f"session/call_{args.call_id}"
    folder.mkdir(parents=True)
    for name in ("table_specs", "notes", ".auth", "failure"):
        (work / name).mkdir(parents=True, exist_ok=True)
    copy_engine(base / "engine", args.site, render_guide(args.site),
                [ROOT / "spec_build/tools/run_sql.py", HERE / "run_task.py"])
    (work / "verdict.json").unlink(missing_ok=True)

    soft, grace = MINUTES * 60, GRACE_MINUTES * 60
    with open_sandbox(base, args.site, provider) as sandbox:
        prompt = PROMPT.format(minutes=MINUTES, until=time.strftime("%H:%M", time.gmtime(time.time() + soft)))
        summary = run_cli(sandbox, provider, prompt, folder, soft + grace + 120, effort=EFFORT, tools=TOOLS,
                          controller=CallControl(work, soft, grace))
    summary["verdict_written"] = (work / "verdict.json").exists()
    write_summary(folder, summary)


if __name__ == "__main__":
    main()
