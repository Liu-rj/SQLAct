"""Read-only website functions for the current browser session."""

import json
import socket
from collections.abc import Iterator

_SOCKET = "/run/net/site-api.sock"


class IncompleteRead(RuntimeError):
    """The requested data could not be retrieved reliably."""


def _scalar(value):
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Expected a scalar or list, got {type(value).__name__}")


def _call(op, **args):
    request = json.dumps(dict(op=op, **args), default=_scalar, allow_nan=False).encode()
    with socket.socket(socket.AF_UNIX) as sock:
        sock.connect(_SOCKET)
        sock.sendall(request + b"\n")
        with sock.makefile("rb") as stream:
            reply = json.loads(stream.readline())
            if "error" in reply:
                raise IncompleteRead(reply["error"])
            return reply["value"]


def _pages(name, args):
    cursor = _call("open", resource=name, args=args)
    try:
        while True:
            page = _call("next", cursor=cursor)
            if page is None:
                return
            yield page
    finally:
        _call("close", cursor=cursor)


def semantic_like(contents: list[str], topic: str) -> list[bool | None]:
    """Batched semantic topic matches, including synonyms. Nulls produce None."""
    return _call("semantic_like", contents=list(contents), text=topic)


def satisfy(contents: list[str], constraint: str) -> list[bool | None]:
    """Batched checks of whether each input gives evidence satisfying the constraint."""
    return _call("satisfy", contents=list(contents), text=constraint)


def clear_cache():
    """Discard cached website responses after manual browser or HTTP changes."""
    _call("clear_cache")
