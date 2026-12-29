"""Run the failed task again, with the agent model, on the config as it stands now.

usage: python3 /engine/run_task.py

The task in /work/failure/ is attempted exactly as the stream attempts it (the same agent model and settings, the
same grader's check), on /work/table_specs/<site>_config.json as it is when you give the command. The run is carried
out outside this sandbox: the site is first returned to its original state when anything changed it, and the attempt
is graded there.

It prints whether the run passed the grader's check, the answer and the page the browser ended on, and leaves the
attempt in /work/failure/rerun_NN/ (task.log, execution_trace.jsonl, agent_outcome.json, answer.txt, result.json:
the same files as /work/failure/attempt/). The number of runs per call is limited; the output says how many are left.

A run usually takes one to three minutes and can take up to twenty. Give the command a timeout of 10 minutes. When it
reports that the run is still going, give the same command again: it waits for that run and starts no new one.
Do not use the site while a run is going (no run_sql.py, no browsing): one job may use the site at a time.
"""

import json
import os
import sys
import time
from pathlib import Path

FAILURE = Path(os.environ.get("RUN_TASK_FOLDER", "/work/failure"))    # the variable is for tests of this command
REQUEST = FAILURE / "rerun_request.json"
WAITING = FAILURE / "rerun_waiting"       # the request this command is waiting for (kept when the wait times out)
WAIT_SECONDS = 560


def main():
    if len(sys.argv) > 1:
        print(__doc__)
        return 0
    if not FAILURE.is_dir():
        print("There is no failed task in /work/failure/.")
        return 2
    ident = WAITING.read_text().strip() if WAITING.exists() else ""
    if not ident:
        ident = os.urandom(6).hex()
        WAITING.write_text(ident)
        partial = FAILURE / f"rerun_request.{ident}.tmp"
        partial.write_text(json.dumps({"id": ident, "asked": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}))
        partial.rename(REQUEST)
        print("The run is starting (the site is reset first when something changed it).", flush=True)
    else:
        print("Waiting for the run that was already asked for.", flush=True)
    answer = FAILURE / f"rerun_response_{ident}.json"
    end = time.monotonic() + WAIT_SECONDS
    while not answer.exists():
        if time.monotonic() > end:
            print("The run is still going. Give the same command again to keep waiting; it starts no new run.")
            return 3
        time.sleep(2)
    time.sleep(0.2)
    response = json.loads(answer.read_text())
    WAITING.unlink(missing_ok=True)
    if not response.get("ok"):
        print(response.get("message") or "The run did not happen.")
        return 1
    print(f"run {response['run']}: {'PASSED the check' if response['passed'] else 'FAILED the check'} "
          f"(reward {response['reward']:g}; a pass is 1)")
    print(f"how the run ended: {response.get('execution_status')}"
          + (" | the run changed the site" if response.get("wrote_site") else ""))
    print(f"answer: {response.get('answer')}")
    print(f"final page: {response.get('final_url')}")
    print(f"files: {response['folder']}/ (read task.log for the statements the model wrote)")
    print(f"runs left in this call: {response['runs_left']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
