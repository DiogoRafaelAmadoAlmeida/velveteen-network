"""Private desktop supervisor. Only its stdin can request a change of mode."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import http.client
import json
import os
from pathlib import Path
import queue
import re
import secrets
import signal
import socket
import stat
import subprocess
import sys
import threading
import time

PAYLOAD = Path(__file__).resolve().parent
APP = "velveteen_network"
HAPP_SHA256 = "09d49f70a66ae6ce7bc0845693950b565d099b0398868374b75eb18ee1525d7c"
SYNC_HAPP_SHA256 = "18923af484a9383026045c89eae788a895cecaf845d492b732b35d9373050662"
NETWORK = ("velveteen-network-v1", "https://dev-test-bootstrap2.holochain.org/",
           "https://use1-1.relay.n0.iroh-canary.iroh.link./")
HOST = "127.0.0.1"


def report(state, mode, message, **extra):
    print(json.dumps(dict(state=state, mode=mode, message=message, **extra)), flush=True)


def read_commands(commands, source):
    try:
        for line in source:
            try:
                request = json.loads(line)
            except (ValueError, RecursionError):
                continue
            if isinstance(request, dict) and request.get("command") in ("quit", "local", "share", "parallel"):
                if request["command"] == "quit":
                    return
                commands.put(request["command"])
    finally:
        commands.put("quit")


def available_port(port=0):
    with socket.socket() as test:
        if port:
            # Just-closed connections can remain in TIME_WAIT. Match the
            # conductor's listener semantics, but still reject a live listener.
            test.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        test.bind((HOST, port))
        return test.getsockname()[1]


def api(port, route, body=None, timeout=1.5):
    """Talk only to our local dashboard, with no proxy or redirect handling."""
    connection = http.client.HTTPConnection(HOST, port, timeout=timeout)
    try:
        if body is None:
            connection.request("GET", route)
        else:
            connection.request("POST", route, json.dumps(body), {"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status // 100 == 2:
            result = json.loads(response.read(256 * 1024))
            if isinstance(result, dict):
                return result
    except (OSError, ValueError, http.client.HTTPException):
        pass
    finally:
        connection.close()
    return {}


def stop_learning(port):
    deadline = time.monotonic() + 10
    job = api(port, "/api/training").get("job", {})
    if job.get("status") in ("queued", "running") and job.get("id"):
        api(port, "/api/training/stop", {"job_id": job["id"]})
        while time.monotonic() < deadline:
            if api(port, "/api/training").get("job", {}).get("status") not in ("queued", "running"):
                break
            time.sleep(0.1)


def stop_child(child):
    # Every child starts a new session. While its leader is unreaped the group
    # ID cannot be recycled. Never look up other installations or saved PIDs.
    for sig, timeout in ((signal.SIGINT, 4), (signal.SIGKILL, 2)):
        if child.poll() is not None:
            return
        try:
            os.killpg(child.pid, sig)
            child.wait(timeout=timeout)
            return
        except ProcessLookupError:
            child.wait(timeout=timeout)
            return
        except subprocess.TimeoutExpired:
            continue


def watch_output(stream, pattern, result):
    # Keep draining after startup. Raw CLI/bridge output can include private
    # paths or keys and must never reach renderer IPC or an on-disk log.
    with stream:
        for line in stream:
            if pattern is not None and (match := pattern.search(line.rstrip())):
                result.put(match[1] if match.lastindex else True)
                pattern = None


class Switch(Exception):
    """Interrupt startup as well as a running session on a new command."""


class Runtime:
    def __init__(self, data, commands):
        self.workspace = data
        self.select_workspace(parallel=False)
        self.commands = commands
        self.children = []
        self.web_port = None
        self.seed = PAYLOAD / "seed-run"
        self.cli = [sys.executable, "-P", "-s", "-u", "-m", "velveteen"]
        self.env = {k: v for k, v in os.environ.items()
                    if not k.startswith(("PYTHON", "NODE_", "HC_"))}
        self.env.pop("SSL_CERT_DIR", None)
        self.env["SSL_CERT_FILE"] = str(PAYLOAD / "python/certifi.pem")
        self.env.update(PYTHONPATH=str(PAYLOAD / "src"), PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1",
                        PATH=f"{PAYLOAD / 'bin'}:/usr/bin:/bin", OMP_NUM_THREADS="2",
                        OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")

    def select_workspace(self, *, parallel):
        # hc writes its .hc marker in the working directory. Isolate that too,
        # along with the signing identity, app port, tokens and model history.
        data = self.workspace / "parallel" if parallel else self.workspace
        if parallel:
            data.mkdir(mode=0o700, exist_ok=True)
            if data.is_symlink() or data.stat().st_mode & 0o077:
                raise ValueError("invalid private parallel workspace")
        self.parallel = parallel
        self.data = data
        self.identity = data / "identity.ed25519"
        self.network = data / "holochain"
        self.evolution = data / "evolution"

    def check(self, delay=0, *, pending=None):
        try:
            command = self.commands.get(timeout=delay)
        except queue.Empty:
            pass
        else:
            raise Switch(command)
        if any(child.poll() is not None for child in self.children if child is not pending):
            raise RuntimeError("child exited")

    def spawn(self, args, *, marker=None, secret=None, timeout=120):
        """Wait for a specific child startup marker, or a one-shot command to exit."""
        self.check()
        child = subprocess.Popen(
            args, cwd=self.data, env=self.env, start_new_session=True,
            stdin=subprocess.PIPE if secret else subprocess.DEVNULL,
            stdout=subprocess.PIPE if marker else subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        self.children.append(child)
        try:
            if secret:
                with child.stdin:
                    child.stdin.write(secret)
            result = queue.SimpleQueue()
            if marker:
                threading.Thread(target=watch_output, args=(child.stdout, re.compile(marker), result),
                                 daemon=True).start()
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                if not marker and child.poll() is not None:
                    if child.returncode:
                        raise RuntimeError("setup failed")
                    self.children.remove(child)
                    return
                if marker and not result.empty():
                    self.check()
                    return result.get()
                # A successful one-shot exit between polls is expected.
                self.check(0.1, pending=None if marker else child)
            raise TimeoutError
        except BaseException:
            stop_child(child)
            self.children.remove(child)
            raise

    def prepare_identity(self):
        from velveteen.identity import create_identity, load_identity

        if not os.path.lexists(self.identity):
            if ((self.parallel and any(self.data.iterdir()))
                    or any(os.path.lexists(path) for path in (self.evolution, self.network, self.data / ".hc"))):
                raise ValueError("missing existing identity")
            create_identity(self.identity)
        load_identity(self.identity)

    def start_network(self):
        self.stage = "verify the bundled Holochain tools"
        network = self.network
        hc = self.data / ".hc"
        sandbox = network / "local"
        config = sandbox / "conductor-config.yaml"
        password = network / "passphrase"
        port_file = network / "app.port"
        token = network / "app.token"
        bundle, digest = (("velveteen_sync.happ", SYNC_HAPP_SHA256) if self.parallel
                          else (f"{APP}.happ", HAPP_SHA256))
        happ = PAYLOAD / "holochain" / "happ" / bundle
        if happ.is_symlink() or hashlib.sha256(happ.read_bytes()).hexdigest() != digest:
            raise ValueError("unexpected Holochain app")
        for binary in ("node", "hc", "holochain"):
            if not os.access(PAYLOAD / "bin" / binary, os.X_OK):
                raise ValueError("missing bundled tool")
        self.stage = "open the private Holochain installation"
        network.mkdir(mode=0o700, exist_ok=True)
        if network.is_symlink() or network.stat().st_mode & 0o077:
            raise ValueError("invalid network directory")
        if not os.path.lexists(hc):
            if any(network.iterdir()):
                raise ValueError("incomplete saved sandbox")
            with password.open("xb") as file:
                file.write(secrets.token_hex(32).encode("ascii"))
                file.flush()
                os.fsync(file.fileno())
            seed, bootstrap, relay = NETWORK
            if self.parallel:
                seed = ("velveteen-network-model-parallel-v1" if seed == "velveteen-network-v1"
                        else "parallel-" + seed)
            # Generate once without --run. hc installs the hApp and stops its
            # temporary process. Every subsequent conductor is our direct child.
            self.stage = "install the Holochain app"
            try:
                self.spawn([PAYLOAD / "bin/hc", "sandbox", "--piped", "--holochain-path",
                            PAYLOAD / "bin/holochain", "generate", "--app-id", APP,
                            "--network-seed", seed, "--root", network, "--directories", "local",
                            "--in-process-lair", happ, "network", "--bootstrap", bootstrap, "quic", relay],
                           secret=password.read_bytes())
            except BaseException:
                # A cancelled first install has never published a profile. Keep
                # its files for recovery, without blocking a clean second try.
                if not os.path.lexists(hc):
                    network.rename(self.data / ("unfinished-" + secrets.token_hex(8)))
                raise
        if (hc.is_symlink() or hc.read_text().splitlines() != [str(sandbox)]
                or sandbox.is_symlink() or config.is_symlink() or not config.is_file()):
            raise ValueError("unexpected sandbox")
        info = password.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077 or info.st_size != 64:
            raise ValueError("invalid sandbox secret")
        # Holochain persists attached app interfaces. Refuse an occupied port
        # instead of sending a token to a listener from a different installation.
        self.stage = "open the saved Holochain app port"
        if os.path.lexists(port_file):
            if port_file.is_symlink() or not 1024 <= (app := int(port_file.read_text())) <= 65535:
                raise ValueError("invalid app port")
            available_port(app)
        else:
            app = available_port()
            with port_file.open("x") as file:
                file.write(str(app))
        self.stage = "start the Holochain conductor"
        admin = int(self.spawn(
            [PAYLOAD / "bin/holochain", "--piped", "--structured=Log", "--config-path", config],
            marker=rb"^###ADMIN_PORT:(\d{1,5})###$", secret=password.read_bytes(),
        ))
        if not 1 <= admin <= 65535 or app == admin:
            raise ValueError("invalid conductor ports")
        # The existing token issuer checks the enabled app, attaches the app
        # interface when missing and atomically renews only the private token.
        self.stage = "authorize the saved Holochain app"
        admin_url = f"ws://{HOST}:{admin}"
        self.spawn([*self.cli, "peer", "issue-token", "--admin-url", admin_url,
                    "--app-id", APP, "--app-port", str(app), "--output", token, "--replace"])
        connection = ["--admin-url", admin_url, "--app-url", f"ws://{HOST}:{app}",
                      "--app-token-file", token]
        if self.parallel:
            # The parallel service owns discovery and checkpoint signals.
            return connection
        connection.extend(["--shared-dir", self.data / "shared", "--network-status-file", network / "status.json"])
        # peer run validates or publishes the signed profile before announcing
        # peer_online. Only then may the dashboard use the signing credentials.
        self.stage = "connect the signed Holochain profile"
        self.spawn([*self.cli, "peer", "run", "--open-network", "--evolution", "--experts", "--base-run", self.seed,
                    "--identity", self.identity, "--incoming-dir", self.data / "incoming", *connection],
                   marker=rb'^\{"status": "peer_online", "transport": "holochain-p2p",')
        return connection

    def start(self, mode):
        self.stage = "open the local signing key"
        self.select_workspace(parallel=mode == "parallel")
        self.prepare_identity()
        connection = (self.start_network() if mode in ("share", "parallel") else
                      ["--network-status-file", self.data / "offline-status.json"])
        self.stage = "start the local dashboard"
        port = available_port()
        url = f"http://{HOST}:{port}/"
        if self.parallel:
            args = [*self.cli, "parallel", "desktop", "--root", self.data, "--identity", self.identity,
                    "--from-run", self.seed, "--evaluation", PAYLOAD / "datasets/evaluation",
                    "--port", str(port), *connection, "--confirm-network", "--allow-training"]
        else:
            args = [*self.cli, "serve", "--port", str(port), "--run", self.seed,
                    "--identity", self.identity, "--contribute-dataset", PAYLOAD / "datasets/train",
                    "--evaluation-dataset", PAYLOAD / "datasets/evaluation", "--evolution-dir", self.evolution,
                    "--internet-education", "--discover-books", "--experts", *connection]
        self.spawn(args, marker=rb"^Velveteen dashboard: " + re.escape(url[:-1].encode()) + rb"$")
        self.web_port = port
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            self.check()
            status = api(port, "/api/health")
            ready = (status.get("parallel") is True if self.parallel else
                     status.get("training_available") is True
                     and status.get("pilot", {}).get("status") in ("evolving", "rolled_back"))
            if status.get("status") == "ready" and ready:
                self.check()
                return url
            self.check(0.2)
        raise TimeoutError

    def close(self):
        if self.web_port is not None and self.children and self.children[-1].poll() is None:
            stop_learning(self.web_port)
        self.web_port = None
        while self.children:
            stop_child(self.children.pop())

    def run(self, *, online=False):
        # The installed window enters its existing shared workspace directly
        # after consent. The compatibility drill can still exercise upgrades
        # from a previous installation without exporting its private history.
        mode = "parallel" if online else "local"
        while mode != "quit":
            if online:
                mode = "parallel"
            self.stage = "start sharing"
            try:
                report("starting", mode, "Opening Velveteen…" if mode == "local" else "Connecting to Holochain…")
                url = self.start(mode)
                self.stage = "keep the sharing services running"
                report("ready", mode, "Velveteen is ready.", url=url)
                while True:
                    self.check(0.4)
            except Switch as request:
                mode = request.args[0]
                continue
            except (OSError, ValueError, RuntimeError, ImportError, subprocess.SubprocessError):
                pass
            finally:
                self.close()
            report("error", mode, f"Could not {self.stage}. Check your connection and retry." if mode != "local"
                   else "Could not open the local model. Check storage and the app installation, then retry.")
            mode = self.commands.get()


def main():
    global NETWORK
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--online", action="store_true")
    parser.add_argument("--smoke-network", help=argparse.SUPPRESS)
    args = parser.parse_args()
    data = args.data_dir
    if args.smoke_network is not None:
        # Never connect a test to an installed profile or to the public DNA.
        match = re.fullmatch(r"http://127\.0\.0\.1:([1-9][0-9]{3,4})/", args.smoke_network)
        if not (args.online and match and 1024 <= int(match[1]) <= 65535 and not os.path.lexists(data)):
            parser.error("the desktop test requires a fresh workspace and loopback Kitsune")
        NETWORK = ("desktop-window-" + secrets.token_hex(24), args.smoke_network, args.smoke_network)
    os.umask(0o077)
    sys.path.insert(0, str(PAYLOAD / "src"))
    commands = queue.SimpleQueue()
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: commands.put("quit"))
    try:
        if not data.is_absolute() or data.is_symlink():
            raise ValueError("invalid data directory")
        data.mkdir(mode=0o700, parents=True, exist_ok=True)
        if data.stat().st_mode & 0o077:
            raise ValueError("private data directory required")
        data = data.resolve()
        with (data / "runtime.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            # A signal can arrive with the Electron pipe still open. Keep the
            # reader off sys.stdin's buffered lock during interpreter shutdown.
            source = os.fdopen(os.dup(sys.stdin.fileno()), "rb", buffering=0)
            threading.Thread(target=read_commands, args=(commands, source), daemon=True).start()
            Runtime(data, commands).run(online=args.online)
    except BrokenPipeError:
        return 0
    except (OSError, ValueError):
        report("error", "parallel" if args.online else "local",
               "Cannot open the private data folder. Close other copies and check access.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
