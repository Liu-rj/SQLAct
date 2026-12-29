"""Build a table spec from a survey of one website alone.

Usage: python -m spec_refine.survey_build SITE_CONFIG [--reset-command CMD] [options]

An unattended Claude Code session browses the website and writes the spec, following SURVEY_GUIDE.md. Unlike
spec_build/build.py it writes no tasks and gets no agent model: it checks its tables with SQL through the engine
(run_sql.py). Such a spec is the "survey spec" that the refinement on a stream of tasks can start from
(refine_stream.py).

The build lives in one folder (--workspace) with the same layout as in spec_build/build.py. The session works in
rounds of --round-hours; each round after the first starts with a fresh context and reads /work/PROGRESS.md. The
session ends when it writes /work/DONE or its time is up. A build that was stopped continues when the same command is
given again.
"""

import argparse
import time
from pathlib import Path

from runner_utils.llm_backends import load_model_credentials
from runner_utils.sandbox.claude_cli import run_cli
from runner_utils.sandbox.claude_sandbox import claude_provider
from runner_utils.site_config import load_site
from spec_build.session import (FIRST_ROUND, MODEL, NEXT_ROUND, READ_ONLY, ROOT, TOOLS, RoundControl, copy_engine,
                                guide_fields, make_log, modified, open_sandbox, reset_site, smoke, write_summary)

HERE = Path(__file__).resolve().parent
EFFORT = "xhigh"
WRAPUP_MINUTES = 30
OVERRUN = 600         # seconds after the wrap-up time until the round is stopped

_FINISH = ("Start no new work. Finish the step you are on and bring /work/PROGRESS.md up to date{what}. You have "
           "{{minutes}} minutes for this, until about {{until}} UTC (`date` shows the time). Then end your turn.")
WRAPUP = {
    "round": "This round's time is up. " + _FINISH.format(what=": the state of the config and the next steps")
             + " The next round starts from PROGRESS.md.",
    "last": "The session's time is nearly up, and this is its last round. " + _FINISH.format(
        what=" with a final summary: what the config covers and the gaps you know of"),
}
ROUND_INFO = (" This round runs until about {round_end} UTC; then you will be asked to wrap up within {wrapup} "
              "minutes. Keep track of the time yourself: note the round's end in PROGRESS.md and check `date` "
              "between steps.")


def render_guide(site, hours, round_hours):
    """SURVEY_GUIDE.md for this website and this session's length."""
    return (HERE / "SURVEY_GUIDE.md").read_text().format(
        **guide_fields(site), hours=f"{hours:g}", round_hours=f"{round_hours:g}", wrapup_minutes=f"{WRAPUP_MINUTES:g}",
        auth_note=("The site needs no login." if not site.login else
                   f"`run_sql.py` signs in and writes the login state\n`/work/.auth/{site.name}_state.json` when it is missing "
                   "or no longer valid."),
        write_note=(
            READ_ONLY if site.read_only else
            "run it once with `--write` on a record you can spare, then look at the page that shows the result, and "
            "undo it where the site lets you (remove what you added, restore what you changed). Your actions change "
            "the live site and nobody resets it during the session, so keep such tests few; the site is reset after "
            "the session. Do not run an action that ends the login or that you cannot undo and that would hide other "
            "records from your later checks (for example deleting the account or its data wholesale): model it from "
            "its form and say in PROGRESS.md that it was not run."))


def run_rounds(args, base, sandbox, provider, log):
    work, session = base / "work", base / "session"
    deadline = time.time() + args.hours * 3600
    log(f"session start: {args.site.name}, {MODEL} {EFFORT}, {args.hours:g} h, survey only")
    number = len(list(session.glob("round_*")))
    while True:
        remaining = deadline - time.time()
        if (work / "DONE").exists():
            log("the session wrote DONE")
            return
        if remaining < 600:
            log("the session's time is up")
            return
        number += 1
        first = number == 1 and not (work / "PROGRESS.md").exists()
        tail = WRAPUP_MINUTES * 60 + OVERRUN        # the last round's wrap-up stays inside the session's time
        soft = max(0.0, min(args.round_hours * 3600, remaining - tail))
        prompt = (FIRST_ROUND if first else NEXT_ROUND).format(round=number, hours=round(remaining / 3600, 1))
        prompt += ROUND_INFO.format(round_end=time.strftime("%H:%M", time.gmtime(time.time() + soft)),
                                    wrapup=f"{WRAPUP_MINUTES:g}")
        folder = session / f"round_{number:02d}"
        folder.mkdir()
        progress = modified(work / "PROGRESS.md")
        control = RoundControl(work, log, WRAPUP, soft, WRAPUP_MINUTES * 60, OVERRUN,
                               time_reason="last" if soft < args.round_hours * 3600 else "round")
        log(f"round {number} starts ({remaining / 3600:.1f} h left)")
        # The control ends the round; the timeout is only a backstop a minute later.
        summary = run_cli(sandbox, provider, prompt, folder, soft + tail + 60, effort=EFFORT, tools=TOOLS,
                          controller=control)
        write_summary(folder, summary)
        log(f"round {number} ended: {summary.get('execution_status')}, {summary.get('num_turns')} turns")
        if summary.get("execution_status") == "cli_error" and modified(work / "PROGRESS.md") == progress:
            log("the round failed without progress (a usage limit or an error of Claude Code); stopping")
            return


def main():
    parser = argparse.ArgumentParser(description="Build a table spec from a survey of one website alone, with an "
                                                 "unattended Claude Code session.")
    parser.add_argument("site", type=load_site, metavar="SITE_CONFIG",
                        help="the file that describes the website, such as site_configs/shopping.yml")
    parser.add_argument("--reset-command", metavar="CMD",
                        help="your command that resets a website; it gets the website's name as its last argument. The "
                             "website is reset before and after the session.")
    parser.add_argument("--workspace", help="the build's folder (default: results/spec_survey/NAME)")
    parser.add_argument("--hours", type=float, default=8, help="the session's time (default: 8; most need 1 to 2)")
    parser.add_argument("--round-hours", type=float, default=3, help="the time of one round (default: 3)")
    parser.add_argument("--api-key", action="store_true",
                        help="run Claude Code on ANTHROPIC_API_KEY instead of its login on this machine")
    parser.add_argument("--smoke", action="store_true", help="check the sandbox, then stop")
    args = parser.parse_args()

    load_model_credentials()
    provider = claude_provider(MODEL, args.api_key)
    base = Path(args.workspace or ROOT / "results/spec_survey" / args.site.name).resolve()
    work, session = base / "work", base / "session"
    session.mkdir(parents=True, exist_ok=True)
    for name in ("table_specs", "notes", ".auth"):
        (work / name).mkdir(parents=True, exist_ok=True)
    log = make_log(session / "launcher.log")
    copy_engine(base / "engine", args.site, render_guide(args.site, args.hours, args.round_hours),
                [ROOT / "spec_build/tools/run_sql.py"])

    def reset():
        if args.reset_command and not args.site.read_only:
            log(f"resetting {args.site.name}")
            if not reset_site(args.reset_command, args.site, session / "resets.log"):
                raise SystemExit(f"The reset failed: see {session / 'resets.log'}")

    if not args.smoke and not (work / "PROGRESS.md").exists():
        reset()
    with open_sandbox(base, args.site, provider) as sandbox:
        if args.smoke:
            smoke(sandbox, args.site)
            return
        run_rounds(args, base, sandbox, provider, log)
    reset()
    log(f"session end. The table spec: {work / args.site.session_spec}")


if __name__ == "__main__":
    main()
