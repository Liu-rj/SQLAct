"""Loopback forwarder that starts a command inside a network-isolated sandbox.

Usage: netshim.py [--tcp HOST:PORT=SOCKET | --unix SOCKET=HOST:PORT]... -- COMMAND...

--tcp listens on a loopback TCP port and forwards each connection to a Unix socket
(the host gateway); --unix listens on a Unix socket and forwards to a loopback port
(exposing the browser's DevTools port to the host). Listeners are bound before the
command starts, which inherits stdio; the forwarder exits with the command's status.
Standard library only: it runs under the runtime Python with -I.
"""

import signal
import socket
import subprocess
import sys
import threading


def pump(source, target):
    try:
        while data := source.recv(65536):
            target.sendall(data)
    except OSError:
        pass
    finally:
        try:
            target.shutdown(socket.SHUT_WR)
        except OSError:
            pass


def bridge(client, connect):
    try:
        upstream = connect()
    except OSError:
        client.close()
        return
    back = threading.Thread(target=pump, args=(upstream, client), daemon=True)
    back.start()
    pump(client, upstream)
    back.join()
    client.close()
    upstream.close()


def serve(listener, connect):
    while True:
        try:
            client, _ = listener.accept()
        except OSError:
            return
        threading.Thread(target=bridge, args=(client, connect), daemon=True).start()


def unix_client(path):
    def connect():
        sock = socket.socket(socket.AF_UNIX)
        try:
            sock.connect(path)
        except OSError:
            sock.close()
            raise
        return sock
    return connect


def listeners(specs):
    if len(specs) % 2:
        raise SystemExit("netshim: each --tcp/--unix needs one SOURCE=TARGET argument")
    result = []
    for flag, spec in zip(specs[::2], specs[1::2]):
        source, target = spec.split("=", 1)
        if flag == "--tcp":
            host, port = source.rsplit(":", 1)
            result.append((socket.create_server((host, int(port)), backlog=128), unix_client(target)))
        elif flag == "--unix":
            host, port = target.rsplit(":", 1)
            listener = socket.socket(socket.AF_UNIX)
            listener.bind(source)
            listener.listen(128)
            result.append((listener, lambda address=(host, int(port)): socket.create_connection(address)))
        else:
            raise SystemExit(f"netshim: unknown option {flag}")
    return result


def main(argv):
    if "--" not in argv:
        raise SystemExit("netshim: missing -- before the command")
    split = argv.index("--")
    for listener, connect in listeners(argv[:split]):
        threading.Thread(target=serve, args=(listener, connect), daemon=True).start()
    child = subprocess.Popen(argv[split + 1:])
    for number in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(number, lambda received, _: child.send_signal(received))
    code = child.wait()
    sys.exit(128 - code if code < 0 else code)


if __name__ == "__main__":
    main(sys.argv[1:])
