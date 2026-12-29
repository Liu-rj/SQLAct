"""Task-local shared snapshots for deadlines and hard-termination accounting.

The worker publishes by memory writes to a shared mmap, without flush/fsync.
Two slots preserve the previous complete snapshot if the worker dies mid-write.
Only host runner processes map this file; it is never mounted into an agent.
"""

import json
import fcntl
import mmap
from pathlib import Path
import struct
import time


class TaskAccounting:
    SLOT = 32768
    SIZE = 1 + 2 * SLOT

    def __init__(self, path, create=False):
        self.path = Path(path)
        self.file = self.path.open("w+b" if create else "r+b")
        if create:
            self.file.truncate(self.SIZE)
        self.memory = mmap.mmap(self.file.fileno(), self.SIZE)
        self.last_snapshot = {}
        if create:
            self.last_snapshot = {"phase": "setup", "created_at": time.monotonic()}
            self.publish(self.last_snapshot)
        else:
            self.last_snapshot = self.read()

    def read(self):
        try:
            fcntl.flock(self.file, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return dict(self.last_snapshot)
        try:
            self.last_snapshot = self._read()
            return dict(self.last_snapshot)
        finally:
            fcntl.flock(self.file, fcntl.LOCK_UN)

    def _read(self):
        offset = 1 + self.memory[0] * self.SLOT
        length = struct.unpack_from("I", self.memory, offset)[0]
        return json.loads(self.memory[offset + 4:offset + 4 + length]) if length else {}

    def publish(self, values):
        fcntl.flock(self.file, fcntl.LOCK_EX)
        try:
            self._publish(values)
        finally:
            fcntl.flock(self.file, fcntl.LOCK_UN)

    def _publish(self, values):
        data = json.dumps(values, separators=(",", ":")).encode()
        if len(data) + 4 > self.SLOT:
            raise ValueError("Task accounting snapshot exceeds shared slot capacity")
        slot = 1 - self.memory[0]
        offset = 1 + slot * self.SLOT
        self.memory[offset:offset + 4 + len(data)] = struct.pack("I", len(data)) + data
        self.memory[0] = slot  # Commit only after the whole inactive slot is written.

    def update(self, **values):
        fcntl.flock(self.file, fcntl.LOCK_EX)
        try:
            state = self._read()
            if "phase" in values and values["phase"] != state.get("phase"):
                values["phase_started"] = time.monotonic()
            state.update(values)
            self._publish(state)
        finally:
            fcntl.flock(self.file, fcntl.LOCK_UN)

    def start_agent(self, budget):
        started = time.monotonic()
        self.update(phase="agent", agent_started=started,
                    agent_deadline=started + budget if budget and budget > 0 else None)
        return started

    def stop_agent(self, status="completed", ended=None):
        state = self.read()
        if state.get("agent_ended") is None:
            ended = time.monotonic() if ended is None else ended
            self.update(phase="post_agent", agent_ended=ended,
                        agent_elapsed_sec=ended - state["agent_started"], execution_status=status)

    def close(self):
        self.memory.close()
        self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def supervision_expired(state, budget, setup_limit=120, evaluation_limit=120, finalize_limit=60):
    """Which independent phase exceeded its budget, if any?"""
    now = time.monotonic()
    phase = state.get("phase", "setup")
    if phase == "agent":
        deadline = state.get("agent_deadline")
        return "agent" if deadline and now >= deadline else None
    if phase == "setup":
        return "setup" if now - state.get("created_at", now) >= setup_limit else None
    if phase == "evaluation":
        return "evaluation" if now - state.get("evaluation_started", now) >= evaluation_limit else None
    return "post_agent" if now - state.get("phase_started", state.get("agent_ended", now)) >= finalize_limit else None
