"""Fail-closed Bubblewrap runtime for both the CLI and Chromium.

No host root, repo, user home, host /tmp, host /proc or sockets are mounted.
With a network gateway (egress.py), each sandbox gets its own network namespace
with only loopback, and reaches the task website and the model API through the
gateway's allowlist proxy. Without one, the host network is shared: then this is
filesystem/process isolation only.
"""

from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig

ROOT = Path(__file__).resolve().parents[2]
PYTHON = "/runtime/python/bin/python3"
# For relays on ports below 1024, which public websites use: the right to open them on the sandbox's own loopback
# interface. It counts only in the user namespace that owns the network, and bwrap's own /dev would lead to a second
# one, so /dev is put together here, without pseudo-terminals.
LOW_PORTS = ["--cap-add", "CAP_NET_BIND_SERVICE", "--tmpfs", "/dev", "--tmpfs", "/dev/shm",
             *(word for name in ("null", "zero", "full", "random", "urandom") for word in
               ("--dev-bind", f"/dev/{name}", f"/dev/{name}")),
             *(word for number, name in enumerate(("stdin", "stdout", "stderr")) for word in
               ("--symlink", f"/proc/self/fd/{number}", f"/dev/{name}")), "--symlink", "/proc/self/fd", "/dev/fd"]
SHIM = Path(__file__).with_name("netshim.py")
# Run inside the CLI's sandbox before the agent starts: the internet must be unreachable
# directly and through the proxy, and the website reachable through the proxy.
NETWORK_PROBE = r"""
import json, os, socket, sys, urllib.error, urllib.request
result = {}
try:
    socket.create_connection(("1.1.1.1", 443), timeout=3).close()
    result["direct_internet"] = "connected"
except OSError as exc:
    result["direct_internet"] = str(exc)
try:
    socket.getaddrinfo("example.com", 443)
    result["dns"] = "resolved"
except OSError as exc:
    result["dns"] = str(exc)
proxies = {"http": os.environ["HTTP_PROXY"], "https": os.environ["HTTPS_PROXY"]}
opener = urllib.request.build_opener(urllib.request.ProxyHandler(proxies))
def fetch(url, timeout=20):
    try:
        with opener.open(url, timeout=timeout) as response:
            return response.status
    except urllib.error.HTTPError as exc:
        return exc.code
    except OSError as exc:
        return str(exc)
result["outside_http"] = fetch("http://example.com/")
result["outside_https"] = fetch("https://example.com/")
# The site gets the browser's own page-load budget, so this check is never the stricter one.
result["site"] = fetch(sys.argv[1], timeout=float(sys.argv[2])) if len(sys.argv) > 2 else None
print(json.dumps(result))
"""


@dataclass
class Sandbox:
    work: Path
    chromium: Path
    executable: Path
    network: object = None  # an egress.Egress gateway; None shares the host network

    runtime_name = "agent"

    @classmethod
    def discover(cls, work):
        if not shutil.which("bwrap"):
            raise RuntimeError("Bubblewrap is required; refusing an unisolated run")
        executable = shutil.which(cls.runtime_name)
        if not executable:
            raise RuntimeError(f"{cls.runtime_name} executable not found in PATH")
        from playwright.sync_api import sync_playwright
        with sync_playwright() as pw:
            chromium = Path(pw.chromium.executable_path)
        if not chromium.is_file():
            raise RuntimeError("Playwright Chromium is missing; run uv run playwright install chromium")
        return cls(Path(work).resolve(), chromium, Path(executable).resolve())

    @property
    def runtime_root(self):
        # Support runtime packages with either a bin/ executable or a top-level entry point.
        return self.executable.parent.parent if self.executable.parent.name == "bin" else self.executable.parent

    @property
    def cli_command(self):
        return f"/runtime/{self.runtime_name}/" + str(self.executable.relative_to(self.runtime_root))

    def environment(self, provider=None):
        return {
            "PATH": "/runtime/python/bin:/runtime/bin:/usr/bin:/bin",
            "HOME": "/home/agent", "TMPDIR": "/tmp", "LANG": "C.UTF-8",
            "PYTHONPATH": "/runtime/site-packages", "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1", "NO_PROXY": "*", "no_proxy": "*",
            **(provider or {}),
            **(self.network.environment() if self.network is not None else {}),
        }

    def command(self, argv):
        # Reject broad dependency roots that would expose project/home data under
        # a different mount name, even if the original host path is absent.
        runtime_roots = [Path(sys.base_prefix).resolve(),
                         Path(sysconfig.get_paths()["purelib"]).resolve(),
                         self.chromium.parent.resolve(), self.runtime_root.resolve()]
        for source in runtime_roots:
            if ROOT.is_relative_to(source) or Path.home().is_relative_to(source):
                raise RuntimeError(f"Dependency mount is too broad for isolation: {source}")
        cmd = [
            shutil.which("bwrap"), "--unshare-all", *(["--share-net"] if self.network is None else []),
            "--die-with-parent",
            "--new-session", "--cap-drop", "ALL",
            "--ro-bind", "/usr", "/usr",
            "--symlink", "usr/bin", "/bin", "--symlink", "usr/sbin", "/sbin",
            "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
            "--proc", "/proc", *(LOW_PORTS if self.network and self.network.low_ports else ["--dev", "/dev"]),
            "--tmpfs", "/tmp",
            "--tmpfs", "/home", "--dir", "/home/agent",
            "--ro-bind", str(Path(sys.base_prefix).resolve()), "/runtime/python",
            "--ro-bind", sysconfig.get_paths()["purelib"], "/runtime/site-packages",
            "--ro-bind", str(self.chromium.parent), "/runtime/chromium",
            "--ro-bind", str(self.runtime_root), f"/runtime/{self.runtime_name}",
            "--bind", str(self.work), "/work", "--chdir", "/work",
        ]
        node = shutil.which("node")
        if node:
            cmd += ["--ro-bind", str(Path(node).resolve()), "/runtime/bin/node"]
        for path in ("/etc/resolv.conf", "/etc/hosts", "/etc/nsswitch.conf",
                     "/etc/ssl/certs", "/etc/fonts", "/etc/localtime"):
            if Path(path).exists():
                cmd += ["--ro-bind", path, path]
        if self.network is not None:
            # Only the browser's sandbox may create its DevTools socket there.
            browser = str(argv[0]).startswith("/runtime/chromium/")
            cmd += ["--bind" if browser else "--ro-bind", str(self.network.directory), "/run/net",
                    "--ro-bind", str(SHIM), "/runtime/netshim.py"]
            argv = [PYTHON, "-I", "/runtime/netshim.py", *self.network.shim_arguments(browser), "--", *argv]
        return cmd + ["--", *argv]

    def run(self, argv, *, provider=None, timeout=30, **kwargs):
        return subprocess.run(
            self.command(argv), env=self.environment(provider), capture_output=True,
            text=True, timeout=timeout, start_new_session=True, **kwargs,
        )

    def check(self, forbidden):
        code = (
            "import json,pathlib; import playwright.sync_api; "
            f"paths={list(map(str, forbidden))!r}; "
            "visible=[p for p in paths if pathlib.Path(p).exists()]; "
            "print(json.dumps({'visible':visible})); assert not visible"
        )
        result = self.run([PYTHON, "-c", code])
        if result.returncode:
            raise RuntimeError("Sandbox isolation/dependencies check failed: " + result.stderr[-1500:])
        return json.loads(result.stdout)

    def check_network(self, site_url=None, site_timeout=30):
        """Refuse to run unless the internet is unreachable, outside names do not resolve, and
        the website is reachable within site_timeout seconds (the browser's page-load budget)."""
        site = [site_url, str(site_timeout)] if site_url else []
        result = self.run([PYTHON, "-c", NETWORK_PROBE, *site], timeout=site_timeout + 90)
        if result.returncode:
            raise RuntimeError("Sandbox network check failed: " + result.stderr[-1500:])
        probe = json.loads(result.stdout)
        if probe["direct_internet"] == "connected":
            raise RuntimeError("Sandbox reached the internet directly; refusing to run")
        if probe["dns"] == "resolved":
            # A resolver the sandbox can query is a channel to the outside.
            raise RuntimeError("Sandbox resolved an outside name; refusing to run")
        if probe["outside_http"] != 403 or "403" not in str(probe["outside_https"]):
            raise RuntimeError(f"Network allowlist admitted an outside host: {probe}")
        if site_url and (not isinstance(probe["site"], int) or probe["site"] >= 500):
            raise RuntimeError(f"Website unreachable through the network allowlist: {probe}")
        return probe
