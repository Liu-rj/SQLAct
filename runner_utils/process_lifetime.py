"""Keep internal worker processes from outliving the runner that started them.

Each task runs in a process with its own session, so a timeout can kill its
browser and programs without touching other tasks. Signals sent to the runner
do not reach these processes, so they watch for the end of the runner and stop
by themselves.
"""

import os
import signal
import threading
import time


def exit_with_parent(grace_sec=10.0, interval_sec=1.0):
    """Stop this process, and the process group it leads, once its parent is gone.

    Polling the parent id also covers a parent that was SIGKILLed or crashed,
    which no signal handler can. SIGTERM comes first so the worker's own handlers
    can flush logs; SIGKILL follows after ``grace_sec``. The group is signalled
    only when this process leads it, so a worker that is not isolated never
    signals its parent's group.
    """
    parent = os.getppid()

    def watch():
        while os.getppid() == parent:
            time.sleep(interval_sec)
        leader = os.getpgrp() == os.getpid()
        for sig in (signal.SIGTERM, signal.SIGKILL):
            if leader:
                os.killpg(os.getpid(), sig)
            else:
                os.kill(os.getpid(), sig)
            time.sleep(grace_sec)

    threading.Thread(target=watch, name="exit-with-parent", daemon=True).start()
