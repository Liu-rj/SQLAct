"""Network allowlist for the sandboxed CLI and browser.

Each sandbox runs in its own network namespace that has only loopback, so nothing
inside can reach the host network or the internet directly. netshim.py, started
first inside the sandbox, exposes this gateway's Unix sockets as loopback ports:

- An HTTP proxy that admits the named websites (any port, CONNECT or plain HTTP) and
  the model API hosts (CONNECT to port 443 only). Everything else, the public internet
  included, gets a 403 and is logged; nothing is contacted for a refused request.
- Relays: a port of the sandbox's loopback that leads to one address and nothing else,
  for a program that connects to a website without a proxy, as SQLAct's reads do.
- The browser's DevTools port, so that programs inside and outside the sandbox reach
  the one browser at the same ws://127.0.0.1:<port> address.

The browser's own sandbox creates cdp.sock in the shared directory; the CLI's sandbox
mounts it read-only, so the agent cannot replace a socket the harness connects to.
"""

import asyncio
from collections import Counter
import json
from pathlib import Path
import re
import socket
import threading
import time
from urllib.parse import urlsplit

PROXY_PORT = 3128
SANDBOX_DIRECTORY = "/run/net"
BLOCKED = "Blocked by the task's network allowlist"
HOP_HEADERS = {"connection", "keep-alive", "proxy-connection", "proxy-authorization", "proxy-authenticate"}


class Egress:
    """The gateway of one sandbox. sites and api_hosts: the host names the proxy admits. relays: (host, port) of the
    addresses that get a relay, each on the same port of the sandbox's loopback."""

    def __init__(self, directory, sites, api_hosts, log_path, relays=()):
        self.directory = Path(directory)
        self.sites = {host.lower() for host in sites}
        self.relays = list(relays)
        self.low_ports = any(port < 1024 for _host, port in self.relays)
        self.api_hosts = {host.lower() for host in api_hosts}
        self.log_path = Path(log_path)
        self.proxy_path = self.directory / "proxy.sock"
        self.cdp_path = self.directory / "cdp.sock"
        self.cdp_port = None
        self.site_requests = Counter()
        self.api_tunnels = Counter()
        self.denied = Counter()
        self.loop = self.thread = None

    # The sandbox needs these to start its forwarder.
    def shim_arguments(self, browser):
        proxy = ["--tcp", f"127.0.0.1:{PROXY_PORT}={SANDBOX_DIRECTORY}/proxy.sock"]
        for _host, port in self.relays:
            proxy += ["--tcp", f"127.0.0.1:{port}={SANDBOX_DIRECTORY}/site-{port}.sock"]
        if browser:
            return [*proxy, "--unix", f"{SANDBOX_DIRECTORY}/cdp.sock=127.0.0.1:{self.cdp_port}"]
        return [*proxy, "--tcp", f"127.0.0.1:{self.cdp_port}={SANDBOX_DIRECTORY}/cdp.sock"]

    def environment(self):
        proxy = f"http://127.0.0.1:{PROXY_PORT}"
        env = {key: proxy for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
                                      "http_proxy", "https_proxy", "all_proxy")}
        env["NO_PROXY"] = env["no_proxy"] = "localhost,127.0.0.1,::1"
        return env

    def __enter__(self):
        self.directory.mkdir(mode=0o700)
        self.log = self.log_path.open("a")
        self.loop = asyncio.new_event_loop()
        started, errors = threading.Event(), []

        def run():
            asyncio.set_event_loop(self.loop)
            try:
                self.loop.run_until_complete(self._start())
            except BaseException as exc:
                errors.append(exc)
                return
            finally:
                started.set()
            self.loop.run_forever()

        self.thread = threading.Thread(target=run, name="egress", daemon=True)
        self.thread.start()
        started.wait()
        if errors:
            self.__exit__(None, None, None)
            raise errors[0]
        return self

    async def _start(self):
        self.proxy_server = await asyncio.start_unix_server(self._proxy, path=str(self.proxy_path))
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        self.cdp_port = listener.getsockname()[1]
        self.cdp_server = await asyncio.start_server(self._devtools, sock=listener)
        self.relay_servers = [
            await asyncio.start_unix_server(self._relay_to(host, port), path=str(self.directory / f"site-{port}.sock"))
            for host, port in self.relays]

    def _relay_to(self, host, port):
        async def handle(reader, writer):
            try:
                upstream = await asyncio.wait_for(self._open(host, port), 15)
            except (OSError, asyncio.TimeoutError):
                writer.close()
                return
            self.site_requests[f"{host}:{port} relay"] += 1
            await relay((reader, writer), upstream)
        return handle

    def allows_site(self, host):
        return host in self.sites

    def summary(self):
        return {"mode": "allowlist", "sites": sorted(self.sites), "api_hosts": sorted(self.api_hosts),
                "site_requests": dict(self.site_requests), "api_tunnels": dict(self.api_tunnels),
                "denied": dict(self.denied)}

    def __exit__(self, *_):
        if self.loop and self.thread and self.thread.is_alive():
            async def stop():
                for server in (getattr(self, "proxy_server", None), getattr(self, "cdp_server", None),
                               *getattr(self, "relay_servers", ())):
                    if server:
                        server.close()
                tasks = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
            asyncio.run_coroutine_threadsafe(stop(), self.loop).result(timeout=10)
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.thread.join(timeout=10)
        if self.loop and not self.loop.is_running():
            self.loop.close()
        if getattr(self, "log", None) and not self.log.closed:
            self._log({"event": "summary", **self.summary()})
            self.log.close()

    def _log(self, event):
        self.log.write(json.dumps({"time": round(time.time(), 3), **event}) + "\n")
        self.log.flush()

    def _open(self, host, port):
        return asyncio.open_connection(host, port)

    async def _devtools(self, reader, writer):
        try:
            upstream = await asyncio.open_unix_connection(str(self.cdp_path))
        except OSError:
            writer.close()
            return
        await relay((reader, writer), upstream)

    async def _proxy(self, reader, writer):
        try:
            await self._serve(reader, writer)
        except Exception as exc:  # an unexpected error must not leave the client waiting unanswered
            self._log({"event": "proxy_error", "error": repr(exc)[:300]})
            writer.close()

    async def _serve(self, reader, writer):
        try:
            head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 30)
            line, *headers = head[:-4].decode("latin-1").split("\r\n")
            method, target, version = line.split(" ", 2)
        except (asyncio.IncompleteReadError, asyncio.LimitOverrunError, asyncio.TimeoutError, ValueError):
            writer.close()
            return
        if method.upper() == "CONNECT":
            host, _, port = target.rpartition(":")
            host = host.strip("[]").lower()
            port = int(port) if port.isdigit() else 0
            site = self.allows_site(host)
            if not (site or (host in self.api_hosts and port == 443)):
                return await self._deny(writer, method, host, port)
            if not 0 < port < 65536:
                return await self._bad_request(writer, method, target, "port out of range")
            started, sizes = time.monotonic(), [0, 0]
            try:
                upstream = await asyncio.wait_for(self._open(host, port), 15)
            except (OSError, asyncio.TimeoutError) as exc:
                return await self._fail(writer, method, host, port, exc)
            except ValueError as exc:  # a name that cannot be looked up, e.g. a label over 63 characters
                return await self._bad_request(writer, method, target, exc)
            writer.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            await relay((reader, writer), upstream, sizes)
            if site:
                self.site_requests[f"{host}:{port}"] += 1
            else:
                self.api_tunnels[f"{host}:{port}"] += 1
                self._log({"event": "tunnel", "host": host, "port": port, "sent": sizes[0],
                           "received": sizes[1], "seconds": round(time.monotonic() - started, 2)})
            return
        parts = urlsplit(target)
        try:
            host, port = (parts.hostname or "").lower(), parts.port or 80
        except ValueError as exc:  # a port that is not a number from 0 to 65535
            return await self._bad_request(writer, method, target, exc)
        if parts.scheme != "http" or not self.allows_site(host):
            return await self._deny(writer, method, host or target[:200], port)
        # Plain HTTP: forward the request in origin form and close after the response,
        # so the bytes can be relayed without parsing message bodies. The response head
        # tells the client so (see pipe_response).
        path = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
        kept = [h for h in headers if h and h.split(":", 1)[0].strip().lower() not in HOP_HEADERS]
        request = "\r\n".join([f"{method} {path} {version}", *kept, "Connection: close", "", ""])
        try:
            upstream = await asyncio.wait_for(self._open(host, port), 15)
        except (OSError, asyncio.TimeoutError) as exc:
            return await self._fail(writer, method, host, port, exc)
        except ValueError as exc:
            return await self._bad_request(writer, method, target, exc)
        upstream[1].write(request.encode("latin-1"))
        self.site_requests[f"{host}:{port}"] += 1
        await relay((reader, writer), upstream, close_with_response=True)

    async def _deny(self, writer, method, host, port):
        self.denied[f"{host}:{port}"] += 1
        self._log({"event": "denied", "method": method, "host": host, "port": port})
        body = f"{BLOCKED}: {host}:{port}\n".encode()
        writer.write(b"HTTP/1.1 403 Forbidden\r\nContent-Type: text/plain\r\nConnection: close\r\n"
                     + f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
        await close(writer)

    async def _bad_request(self, writer, method, target, exc):
        self._log({"event": "bad_request", "method": method, "target": target[:200], "error": str(exc)[:200]})
        writer.write(b"HTTP/1.1 400 Bad Request\r\nConnection: close\r\nContent-Length: 0\r\n\r\n")
        await close(writer)

    async def _fail(self, writer, method, host, port, exc):
        self._log({"event": "upstream_error", "method": method, "host": host, "port": port, "error": str(exc)})
        writer.write(b"HTTP/1.1 502 Bad Gateway\r\nConnection: close\r\nContent-Length: 0\r\n\r\n")
        await close(writer)


async def close(writer):
    try:
        await writer.drain()
    except OSError:
        pass
    writer.close()


async def pipe(reader, writer, sizes=None, index=0):
    try:
        while data := await reader.read(65536):
            writer.write(data)
            if sizes is not None:
                sizes[index] += len(data)
            await writer.drain()
        if writer.can_write_eof():
            writer.write_eof()
    except (OSError, RuntimeError):
        pass


async def pipe_response(reader, writer):
    """Copy a plain-HTTP response whose head says Connection: close. The gateway closes the
    client's connection after every response; a client that keeps connections alive
    (requests' Session, urllib3 pools) would otherwise send its next request on a
    connection about to close and lose it. Interim 1xx heads pass unchanged."""
    try:
        while True:
            try:
                head = await reader.readuntil(b"\r\n\r\n")
            except asyncio.IncompleteReadError as exc:
                writer.write(exc.partial)
                break
            except asyncio.LimitOverrunError:
                break  # a head over the reader's limit is relayed as it is
            status, *fields = head[:-4].split(b"\r\n")
            interim = re.match(rb"HTTP/\S+ 1\d\d\b", status) is not None
            if not interim:
                fields = [f for f in fields
                          if f.split(b":", 1)[0].strip().lower() not in (b"connection", b"keep-alive")]
                fields.append(b"Connection: close")
            writer.write(b"\r\n".join([status, *fields]) + b"\r\n\r\n")
            await writer.drain()
            if not interim:
                break
        await pipe(reader, writer)
    except (OSError, RuntimeError):
        pass


async def relay(client, upstream, sizes=None, close_with_response=False):
    """Copy both ways until both sides finish (or, for plain HTTP, the response ends)."""
    up = asyncio.ensure_future(pipe(client[0], upstream[1], sizes, 0))
    down = asyncio.ensure_future(pipe_response(upstream[0], client[1]) if close_with_response
                                 else pipe(upstream[0], client[1], sizes, 1))
    try:
        if close_with_response:
            await down
            up.cancel()
        else:
            await asyncio.gather(up, down)
    finally:
        for task in (up, down):
            task.cancel()
        for writer in (client[1], upstream[1]):
            writer.close()
