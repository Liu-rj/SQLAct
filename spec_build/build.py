"""Build the table spec of one website from scratch, with an unattended Claude Code session.

Usage: python -m spec_build.build SITE_CONFIG [--reset-command CMD] [options]

SITE_CONFIG describes the website: a file in site_configs/. Following SESSION_GUIDE.md, the session surveys the website, writes the spec, invents its own tasks, runs SQLAct on
them and repairs the spec, on a clock. It never sees the benchmarks' tasks or the released spec of this website. This
launcher sets the session up, keeps it to its time and allowances, and checks its finish.

A build lives in one folder (--workspace):
  work/     the session's own folder (/work): table_specs/SITE_config.json, its tasks, notes and runs, PROGRESS.md
  engine/   what the session may read and run (/engine): SQLAct, the guide, the tools, a template of a table spec, and
            the released specs of the other websites as examples of the format
  session/  the launcher's log, the session's transcripts and its network log
A build that was stopped continues when the same command is given again.

Rounds: a round is one Claude Code run with a fresh context. The session keeps its state in /work/PROGRESS.md, so a
later round can go on from there. A build is normally one or two rounds.

The finish is checked by a program. When the session writes /work/DONE, tools/coverage.py lists the reads, filters and
writes of the spec that lack passed tasks. While there are some, and time and tokens are left, the launcher sets the
DONE aside and starts another round, at most MAX_REFUSALS times.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from runner_utils.llm_backends import load_model_credentials
from runner_utils.sandbox.claude_cli import STOP, run_cli
from runner_utils.sandbox.claude_sandbox import claude_provider
from runner_utils.sandbox.sandbox import PYTHON
from runner_utils.site_config import load_site
from spec_build.session import (FIRST_ROUND, HERE, MODEL, NEXT_ROUND, READ_ONLY, ROOT, TOOLS, Resetter, RoundControl, copy_engine,
                                fill_addresses, guide_fields, make_log, modified, open_sandbox, reset_site, smoke,
                                write_summary)

EFFORT = "xhigh"
TEST_CONFIG, TEST_MODEL, TEST_COST = "gpt-6-luna.yml", "GPT-6 Luna", "half a US cent"
TOOL_FILES = [HERE / "tools" / name for name in ("run_sql.py", "view.py", "report.py", "profile.py", "coverage.py")]
RELEASED = ("shopping", "shopping_admin", "gitlab", "reddit", "map", "wikipedia")      # the specs given as examples
MAX_REFUSALS = 5
WRAPUP_MINUTES = 7
OVERRUN = 180         # seconds after the wrap-up time until the round is stopped
WINDOW_STOP = 0.9     # wrap up when the login's five-hour usage window is this full

# The guide's clock: the share of the session's time by which each step should be done (survey, first complete spec,
# first test round, further test rounds; the rest is the last step). A time check is sent at the last three.
STEPS = {"t_survey": 0.10, "t_spec": 0.25, "t_batch1": 0.45, "t_batch2": 0.86}
CLOCK = {
    "t_spec": "Time check: {minutes} minutes have passed, {left} are left. By the guide's clock the first complete "
              "config should load now, with its tables checked by `run_sql.py`, and the first batch of tasks should be "
              "written. If the config is not complete, do not keep polishing it: start the first test run on what "
              "exists within the next few minutes and add the missing parts while it runs.",
    "t_batch1": "Time check: {minutes} minutes have passed, {left} are left. By the guide's clock the first batch's "
                "failures should be fixed now. Run coverage.py: the next batches are aimed at its open lines, the "
                "bindings of the site's main records first, and should be running or about to.",
    "t_batch2": "Time check: {minutes} minutes have passed, {left} are left. Run coverage.py. Tasks for the open "
                "bindings come before any other new work; then do the guide's last step: rerun all your tasks once, "
                "run the fact check of the logical view, make sure the config loads, update PROGRESS.md and write "
                "/work/DONE. A DONE written while bindings are open and time is left is set aside.",
}
LAST_STEP = (" The guide's last step reruns all your tasks: with several hundred tasks that takes about an hour, so "
             "start it that long before the session's end.")
OPEN_BINDINGS = (
    "This is round {round} of an unattended session; nobody will answer questions. You have no memory of the earlier "
    "rounds. The last round wrote `/work/DONE` while bindings of the config still lacked tasks, so the launcher set "
    "it aside as `/work/{kept}` and the session goes on for about {hours} more hours. The check said: {note}\n\n"
    "Read `/engine/SESSION_GUIDE.md` (its part \"Every binding gets tasks\" and its step 5 hold as written), then "
    "`/work/PROGRESS.md` and `/work/{kept}`. Run `cd /work && python3 /engine/coverage.py table_specs/*_config.json "
    "--out notes/coverage.tsv` and go on: have task writers write the tasks the open bindings lack, run them, and "
    "repair what fails, the bindings of the site's main records first. A binding that cannot be covered on this site "
    "goes into `notes/coverage_exempt.tsv` with its reason." + LAST_STEP + " Write `/work/DONE` then, with every "
    "binding that is still open named as open.")
ROUND_INFO = (" The session started at {start} UTC (also in /work/clock) and ends at {end} UTC; about {wrapup} "
              "minutes before the end you will be asked to wrap up. Check `date -u` between steps and keep to the "
              "guide's clock.")
# The same when an earlier build is continued: the minutes the guide gives for its steps have passed.
RELAUNCH_INFO = (" This launch continues a session that was stopped earlier, so the minutes the guide gives for its "
                 "steps have passed; the steps themselves hold. This launch started at {start} UTC (also in "
                 "/work/clock) and ends at {end} UTC; about {wrapup} minutes before the end you will be asked to wrap "
                 "up. Check `date -u` between steps.")
_FINISH = ("Let the runs you started finish, or stop them if they cannot finish within a few minutes. Make sure the "
           "config loads, bring /work/PROGRESS.md up to date, write /work/DONE as the guide says, and end your turn. "
           "You have {minutes} minutes for this, until about {until} UTC; the session is stopped shortly after that.")
WRAPUP = {
    "time": "The session's time is nearly up. Start no new work. " + _FINISH,
    "tokens": "The session's token allowance is used up. Start no new work and no new subagent. " + _FINISH,
    "window": ("The account's usage window is nearly full, so the session ends now. Start no new work and no new "
               "subagent. " + _FINISH),
    "budget": "The session's budget for test runs is nearly used up. Start no new work and no new test run. " + _FINISH,
}
TOKEN_CHECK = ("Token check: the session has used {share}% of its token allowance after {minutes} of its {total} "
               "minutes ({lead}% of the use is your own steps, {sub}% your subagents'). At 100% you are asked to wrap "
               "up, whatever the clock says. Each step of an agent re-reads all that agent has read so far, so what "
               "costs is many steps on a long history: yours, and those of subagents that run long. {advice}")
WITHIN_PACE = "You are within the allowance for this point of the session; carry on as planned."
OVER_PACE = ("That is more than this point of the session allows. From now on: no subagent runs past about 40 steps "
             "(have it write what it has and what is left to its file and end; start a new one only for what still "
             "matters most); print counts and the few lines you need instead of whole files and logs; do in one "
             "command what you would do in several; wait for a run with one blocking command, not with checks. "
             "Drop the least valuable remaining work rather than the final rerun and checks.")


class TokenMeter:
    """The session's own token use, counted from its events as they arrive, in millions of weighted tokens: each kind
    of token counts by its price relative to an uncached input token (cache write 1.25, cache read 0.1, output 5).
    The events report a message's output only in part, so output is undercounted. `window` is how full the login's
    five-hour usage window is, as Claude Code last reported it (None with an API key)."""

    def __init__(self):
        self.messages, self.window = {}, None

    def add(self, event):
        if event.get("type") == "assistant":
            message = event.get("message") or {}
            usage = message.get("usage") or {}
            weight = (usage.get("input_tokens", 0) + 1.25 * usage.get("cache_creation_input_tokens", 0)
                      + 0.1 * usage.get("cache_read_input_tokens", 0) + 5 * usage.get("output_tokens", 0))
            self.messages[message.get("id")] = (weight, event.get("parent_tool_use_id") is not None)
        elif event.get("type") == "rate_limit_event":
            info = event.get("rate_limit_info") or {}
            window = ((info.get("unifiedWindows") or {}).get("five_hour") or {}).get("utilization")
            if window is None and info.get("rateLimitType") == "five_hour":
                window = info.get("utilization")
            if window is not None:
                self.window = float(window)

    def used(self):
        """(in all, by the lead agent, by its subagents)"""
        lead = sum(weight for weight, is_sub in self.messages.values() if not is_sub) / 1e6
        sub = sum(weight for weight, is_sub in self.messages.values() if is_sub) / 1e6
        return lead + sub, lead, sub


class Spend:
    """What the session's test runs have cost since this launch, by the cost each finished run records."""

    def __init__(self, work):
        self.results, self.costs = work / "results", {}
        self.start = self.total()

    def total(self):
        for path in self.results.glob("*/**/result.json"):
            if path not in self.costs:
                try:
                    self.costs[path] = float((json.loads(path.read_text()).get("llm") or {}).get("cost") or 0)
                except (OSError, ValueError):
                    continue  # still being written; read next time
        return sum(self.costs.values())

    def spent(self):
        return self.total() - self.start


class BuildControl(RoundControl):
    """A round of a build: besides the time, it watches the guide's clock, the token allowance, the login's usage
    window and the cost of the test runs."""

    def __init__(self, work, log, soft, hours, session_start, clock, meter, token_budget, spend, spend_cap):
        super().__init__(work, log, WRAPUP, soft, WRAPUP_MINUTES * 60, OVERRUN)
        self.hours, self.session_start, self.clock = hours, session_start, clock
        self.meter, self.token_budget, self.spend, self.spend_cap = meter, token_budget, spend, spend_cap
        self.token_marks = [0.5, 0.75]  # shares of the allowance at which the session is told its use
        self.next_check = self.start + 60

    def watch(self):
        now = time.monotonic()
        if self.clock and self.wrapup_at is None and time.time() - self.session_start >= self.clock[0][0]:
            _at, message = self.clock.pop(0)
            self.log("time check sent: " + message[:60])
            return message
        if now < self.next_check:
            return None
        self.next_check = now + 60
        if self.spend.spent() >= self.spend_cap:
            self.log("spend cap reached during the round; stopping it")
            return STOP
        if self.wrapup_at is not None:
            return None
        return self.check_tokens() or (
            self.wrapup("budget") if self.spend.spent() >= soft_cap(self.spend_cap) else None)

    def check_tokens(self):
        total, lead, sub = self.meter.used()
        share = total / self.token_budget
        use = f"{total:.1f}M of {self.token_budget:g}M weighted tokens (lead {lead:.1f}M, subagents {sub:.1f}M)"
        if share >= 1:
            self.log(f"token allowance used up: {use}")
            return self.wrapup("tokens")
        if window_full(self.meter):
            self.log(f"the login's five-hour usage window is {self.meter.window:.0%} full; {use}")
            return self.wrapup("window")
        if not self.token_marks or share < self.token_marks[0]:
            return None
        self.token_marks = [mark for mark in self.token_marks if mark > share]
        elapsed = (time.time() - self.session_start) / (self.hours * 3600)
        over = share > elapsed + 0.10
        self.log(f"token check sent at {elapsed:.0%} of the time: {use}" + ("; over the pace" if over else ""))
        return TOKEN_CHECK.format(share=round(share * 100), minutes=round(elapsed * self.hours * 60),
                                  total=round(self.hours * 60), lead=round(100 * lead / total),
                                  sub=round(100 * sub / total), advice=OVER_PACE if over else WITHIN_PACE)


def window_full(meter):
    return meter.window is not None and meter.window >= WINDOW_STOP


def soft_cap(spend_cap):
    """The cost of test runs at which the session is asked to wrap up, so that running ones can still finish."""
    return spend_cap - max(2.0, 0.05 * spend_cap)


def references(site):
    """The websites whose released specs the session gets as examples: never its own, nor those that hide_specs of
    the site config names."""
    return [name for name in RELEASED if name != site.name and name not in site.hide_specs]


def render_guide(site, hours, spend_cap, batch_tasks, can_reset):
    """SESSION_GUIDE.md for this website and this session's length."""
    if site.read_only:
        state_note = ("Nothing you do changes the site's data: its tasks read it, or end on a page it shows (for "
                      "example a route drawn on the map).")
        write_note = READ_ONLY
    else:
        state_note = (
            "Your actions change the live site (for example carts, orders, lists or posts). To return it to its "
            "original state, create the file /work/reset/request: the host resets the site (it is unavailable for "
            f"{site.reset_time}), deletes your login state, and writes "
            "/work/reset/done with the time. Use it sparingly, for example before testing actions whose expected "
            "result depends on the starting state." if can_reset else
            "Your actions change the live site (for example carts, orders, lists or posts), and nobody resets it "
            "during the session. Keep that in mind when you write expected answers for tasks that depend on the "
            "site's state.")
        write_note = (
            "run it once with `--write` on a record you can spare, then look at the page that shows the result, and "
            "undo it where the site lets you. The site is a private copy made for this work: nothing done on it "
            "reaches a real person (its messages and mail go nowhere) and a reset restores it, so that a write sends "
            "or publishes something is no reason to leave it untested. The only writes not to run are those that end "
            "the login, or that cannot be undone and would hide other records from your later checks (for example "
            "deleting the account): model those from their forms and say in PROGRESS.md that they were not run.")
    return (HERE / "SESSION_GUIDE.md").read_text().format(
        **guide_fields(site), hours=f"{hours:g}", spend_cap=f"{spend_cap:g}", batch_tasks=batch_tasks,
        state_note=state_note, write_note=write_note,
        auth_note=("The site needs no login." if not site.login else
                   f"`--refresh-auth` creates the login state `/work/.auth/{site.name}_state.json` when it is missing, and "
                   "`run_sql.py` signs in\nwhen it is missing or no longer valid."),
        storage_state=f'"./.auth/{site.name}_state.json"' if site.login else "null",
        reference_list=", ".join(f"`{name}_config.json`" for name in references(site)),
        **{step: step_minute(hours, step) for step in STEPS}, t_end=round(hours * 60),
        wrapup_minutes=f"{WRAPUP_MINUTES + OVERRUN / 60:g}", example_profile=TEST_CONFIG,
        profile_list=f"`/engine/run_configs/{TEST_CONFIG}` ({TEST_MODEL})",
        profile_costs=f"about {TEST_COST} with the {TEST_MODEL} profile")


def step_minute(hours, step):
    return round(hours * 60 * STEPS[step] / 5) * 5


def prepare_engine(engine, site, guide):
    """The session's /engine: SQLAct, the guide, the tools, and the other websites' released specs as examples."""
    if engine.exists():
        return
    copy_engine(engine, site, guide, TOOL_FILES)
    (engine / "reference_specs").mkdir()
    for name in references(site):
        spec = (ROOT / f"table_specs/{name}_config.json").read_text()
        (engine / f"reference_specs/{name}_config.json").write_text(fill_addresses(spec))


def open_bindings(site, work):
    """What tools/coverage.py finds open in the session's spec (its summary and first lines), or None. A spec that the
    tool cannot read counts as open."""
    check = subprocess.run([sys.executable, str(HERE / "tools/coverage.py"), site.session_spec,
                            "--out", "notes/coverage.tsv"], capture_output=True, text=True, cwd=work)
    if check.returncode == 0:
        return None
    lines = check.stdout.strip().splitlines() or check.stderr.strip().splitlines()[-1:]
    return " ".join(lines[-1:] + lines[:15])


def run_rounds(args, base, sandbox, provider, log):
    work, session = base / "work", base / "session"
    meter, spend = TokenMeter(), Spend(work)
    start, length = time.time(), args.hours * 3600
    relaunch = (work / "PROGRESS.md").exists()

    def utc(seconds, layout="%H:%M"):
        return time.strftime(layout, time.gmtime(seconds))

    day = "%Y-%m-%d %H:%M:%S"
    (work / "clock").write_text(f"session start: {utc(start, day)} UTC\nsession end:   {utc(start + length, day)} UTC\n")
    log(f"session start: {args.site.name}, {MODEL} {EFFORT}, {args.hours:g} h, {args.token_budget:g}M weighted tokens, "
        f"${args.spend_cap:g} for test runs" + (", continuing an earlier launch" if relaunch else ""))
    number = len(list(session.glob("round_*")))
    refusals = 0
    while True:
        remaining = start + length - time.time()
        refused = None
        if (work / "DONE").exists():
            out_of_tokens = meter.used()[0] >= args.token_budget or window_full(meter)
            still_open = (open_bindings(args.site, work)
                          if remaining > 900 and refusals < MAX_REFUSALS and not out_of_tokens else None)
            if still_open is None:
                log("the session wrote DONE")
                return
            refusals += 1
            kept = f"DONE.open_{len(list(work.glob('DONE.open_*'))) + 1:02d}"
            (work / "DONE").rename(work / kept)
            refused = {"kept": kept, "note": still_open}
            log(f"DONE set aside as {kept}, bindings lack tasks: {still_open[:160]}")
        if remaining < 600:
            log("the session's time is up")
            return
        if spend.spent() >= soft_cap(args.spend_cap):
            log(f"the test runs have cost ${spend.spent():.2f} of ${args.spend_cap:g}")
            return
        number += 1
        first = number == 1 and not relaunch
        prompt = OPEN_BINDINGS if refused else FIRST_ROUND if first else NEXT_ROUND + LAST_STEP
        prompt = prompt.format(round=number, hours=round(remaining / 3600, 1), **(refused or {}))
        prompt += (RELAUNCH_INFO if relaunch else ROUND_INFO).format(
            start=utc(start), end=utc(start + length), wrapup=f"{WRAPUP_MINUTES + OVERRUN / 60:g}")
        tail = WRAPUP_MINUTES * 60 + OVERRUN     # the wrap-up stays inside the session's time
        soft = max(0.0, remaining - tail)
        clock = []                               # the guide's time checks that are still ahead
        for step in CLOCK if not relaunch else ():
            minute = step_minute(args.hours, step)
            if time.time() - start < minute * 60 < time.time() - start + soft:
                clock.append((minute * 60, CLOCK[step].format(minutes=minute, left=round(args.hours * 60 - minute))))
        folder = session / f"round_{number:02d}"
        folder.mkdir()
        progress = modified(work / "PROGRESS.md")
        control = BuildControl(work, log, soft, args.hours, start, clock, meter, args.token_budget, spend, args.spend_cap)
        log(f"round {number} starts ({remaining / 3600:.1f} h left)")
        # The control ends the round; the timeout is only a backstop a minute later.
        summary = run_cli(sandbox, provider, prompt, folder, soft + tail + 60, effort=EFFORT, tools=TOOLS,
                          controller=control, on_event=meter.add)
        write_summary(folder, summary)
        total, lead, sub = meter.used()
        log(f"round {number} ended: {summary.get('execution_status')}, {summary.get('num_turns')} turns, "
            f"${spend.spent():.2f} of test runs, {total:.1f}M weighted tokens (lead {lead:.1f}M, subagents {sub:.1f}M)")
        if summary.get("execution_status") == "cli_error" and modified(work / "PROGRESS.md") == progress:
            log("the round failed without progress (a usage limit or an error of Claude Code); stopping")
            return
        if control.reason in ("tokens", "window", "budget"):
            log("stopping: " + {"tokens": "the token allowance is used up", "budget": "the test-run budget is used up",
                                "window": "the login's usage window is nearly full"}[control.reason])
            return


def main():
    parser = argparse.ArgumentParser(description="Build the table spec of one website from scratch, with an unattended "
                                                 "Claude Code session. Give the same command again to continue a build.")
    parser.add_argument("site", type=load_site, metavar="SITE_CONFIG",
                        help="the file that describes the website, such as site_configs/shopping.yml")
    parser.add_argument("--reset-command", metavar="CMD",
                        help="your command that resets a website; it gets the website's name as its last argument. The "
                             "website is reset before the build and when the session asks for it. Without it, nothing "
                             "is reset.")
    parser.add_argument("--workspace", help="the build's folder (default: results/spec_build/NAME)")
    parser.add_argument("--hours", type=float, default=7, help="the session's time (default: 7)")
    parser.add_argument("--token-budget", type=float, default=35, metavar="M",
                        help="the session's own tokens in millions, weighted by price (default: 35)")
    parser.add_argument("--spend-cap", type=float, default=10, metavar="USD",
                        help="what the session's test runs may cost (default: 10)")
    parser.add_argument("--batch-tasks", type=int, default=40, metavar="N",
                        help="tasks per test batch (default: 40)")
    parser.add_argument("--api-key", action="store_true",
                        help="run Claude Code on ANTHROPIC_API_KEY instead of its login on this machine")
    parser.add_argument("--smoke", action="store_true", help="check the sandbox and the test model, then stop")
    args = parser.parse_args()

    load_model_credentials()
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set: the session runs its test tasks on GPT-6 Luna.")
    provider = claude_provider(MODEL, args.api_key)
    base = Path(args.workspace or ROOT / "results/spec_build" / args.site.name).resolve()
    work, session = base / "work", base / "session"
    session.mkdir(parents=True, exist_ok=True)
    for name in ("table_specs", "task_configs/mytasks", "task_configs/heldout", "notes", ".auth"):
        (work / name).mkdir(parents=True, exist_ok=True)
    log = make_log(session / "launcher.log")
    can_reset = bool(args.reset_command) and not args.site.read_only
    prepare_engine(base / "engine", args.site,
                   render_guide(args.site, args.hours, args.spend_cap, args.batch_tasks, can_reset))
    if can_reset and not args.smoke and not (work / "PROGRESS.md").exists():
        log(f"resetting {args.site.name}")
        if not reset_site(args.reset_command, args.site, session / "resets.log"):
            raise SystemExit(f"The reset failed: see {session / 'resets.log'}")

    with open_sandbox(base, args.site, provider, api_hosts={"api.openai.com"},
                      variables={"OPENAI_API_KEY": os.environ["OPENAI_API_KEY"]}) as sandbox:
        if args.smoke:
            smoke(sandbox, args.site)
            call = sandbox.run([PYTHON, "-c", (
                "import sys; sys.path.insert(0, '/engine'); import litellm; from runner_utils import llm_backends; "
                "options = llm_backends.direct_openai_request({'reasoning_effort': 'low', 'max_tokens': 512}, "
                "'openai/gpt-6-luna'); print(litellm.completion(model='openai/gpt-6-luna', messages=[{'role': 'user', "
                "'content': 'Reply with the word ok.'}], **options).choices[0].message.content)")], timeout=180)
            print("test model:", " ".join(call.stdout.split()[-5:])
                  or call.stderr[-1500:].replace(os.environ["OPENAI_API_KEY"], "<redacted>"))
            return
        resetter = Resetter(args.reset_command, args.site, work, session / "resets.log", log) if can_reset else None
        if resetter:
            resetter.start()
        run_rounds(args, base, sandbox, provider, log)
        if resetter:
            resetter.stopped.set()
    log(f"session end. The table spec: {work / args.site.session_spec}")


if __name__ == "__main__":
    main()
