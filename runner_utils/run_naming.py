"""Timestamp-first experiment directory names, using a common UTC time base."""

from datetime import datetime, timezone
from pathlib import Path
import re


def run_name(note, *, when=None):
    label = re.sub(r"[^\w.-]+", "_", str(note)).strip("_.-")
    if not label:
        raise ValueError("Run label must contain letters or numbers")
    stamp = when or datetime.now(timezone.utc)
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return stamp.astimezone(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + label


def create_run_dir(results_dir, requested=None, note="sqlact"):
    """Reserve a unique automatic directory; explicit paths retain resume semantics."""
    if requested:
        path = Path(requested)
        path.mkdir(parents=True, exist_ok=True)
        return path
    root = Path(results_dir)
    root.mkdir(parents=True, exist_ok=True)
    name = run_name(note)
    for suffix in range(1000):
        path = root / (name if suffix == 0 else f"{name}_{suffix:02d}")
        try:
            path.mkdir()
            return path
        except FileExistsError:
            continue
    raise RuntimeError(f"Could not create a unique run directory under {root}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("note")
    print(run_name(parser.parse_args().note))
