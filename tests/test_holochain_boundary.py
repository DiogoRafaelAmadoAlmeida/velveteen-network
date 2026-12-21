"""Regression tripwires for participant transport. These do not prove absence of all side channels."""
import ast
from pathlib import Path
import re
import sys
import tomllib
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "src/velveteen"
CLIENT = ROOT / "holochain/client"
# These runtime exceptions are for a local UI, the local app bridge, CPU metrics
# and pinned educational downloads. New network-capable imports require review.
ALLOWED = {
    "server.py": {"socket", "http.server", "subprocess"},
    "training.py": {"subprocess"},
    "parallel_capacity.py": {"subprocess"},  # Only the read-only macOS hardware query below.
    "holochain_bridge.py": {"subprocess"},
    "language_data.py": {"http.client", "socket", "urllib.error", "urllib.request"},
}
NETWORK = {"socket", "socketserver", "http", "urllib", "ssl", "ftplib", "smtplib", "telnetlib",
           "xmlrpc", "asyncio", "subprocess", "multiprocessing", "imaplib", "poplib"}
VENDORS = {"cryptography", "numpy", "safetensors", "torch", "velveteen"}


def imports(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and not node.level:
            yield node.module


def violations(source, relative):
    tree = ast.parse(source)
    for name in imports(tree):
        root = name.split(".")[0]
        if name == "urllib.parse":
            continue
        if (root in NETWORK and name not in ALLOWED.get(relative, set())
                or root not in sys.stdlib_module_names | VENDORS
                or name in {"torch.distributed", "torch.hub"}):
            yield name
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = ast.unparse(node.func)
            if fn in {"__import__", "importlib.import_module", "os.system", "os.popen"}:
                yield fn
            if fn.startswith(("torch.distributed.", "torch.hub.")):
                yield fn
            if fn.startswith("subprocess."):
                cmd = node.args[0] if node.args else None
                if (relative == "parallel_capacity.py" and fn == "subprocess.check_output"
                        and len(node.args) == 1
                        and ast.unparse(cmd) == "['/usr/sbin/sysctl', '-n', 'hw.memsize']"
                        and {kw.arg for kw in node.keywords} <= {"stderr", "timeout"}):
                    continue
                if not isinstance(cmd, ast.List) or not cmd.elts or ast.unparse(cmd.elts[0]) not in {
                    "server.py": {"hc", "'ps'"}, "holochain_bridge.py": {"'node'"},
                    "training.py": {"'ps'"},
                }.get(relative, set()):
                    yield fn
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if relative not in {"server.py", "language_data.py"} and re.search(
                    r"\b(?:https?|wss?|tcp|udp|grpc|mqtt|s3)://", node.value, re.I):
                yield "endpoint literal"


def test_application_imports_and_shell_commands():
    problems = {}
    for path in APP.rglob("*.py"):
        name = path.relative_to(APP).as_posix()
        found = list(violations(path.read_text(), name))
        if found:
            problems[name] = found
    assert problems == {}


@pytest.mark.parametrize("snippet", [
    "import socket as transport", "from http.client import HTTPConnection",
    "from urllib.request import urlopen", "import requests", "import websockets",
    "from grpc import insecure_channel", "import boto3", "import redis", "import zmq",
    "from multiprocessing.connection import Listener", "import torch.distributed",
    "subprocess.run(['curl', endpoint])", "os.system(command)", "__import__('socket')",
    "target = f'https://{peer}/checkpoint'",
])
def test_tripwire_rejects_alternate_peer_paths_without_opening_them(snippet):
    assert list(violations(snippet, "parallel_transfer.py"))


@pytest.mark.parametrize("snippet", [
    "subprocess.run(['/usr/sbin/sysctl', '-n', 'hw.memsize'])",
    "subprocess.check_output(['/usr/sbin/sysctl', '-n', field])",
    "subprocess.check_output(['/usr/sbin/sysctl', '-n', 'hw.memsize'], shell=True)",
    "subprocess.check_output(['curl', endpoint])",
])
def test_hardware_reader_allows_only_the_fixed_memory_query(snippet):
    assert list(violations(snippet, "parallel_capacity.py"))


def test_dashboard_stays_on_loopback_and_rejects_remote_origins(tmp_path, monkeypatch):
    from velveteen.server import LocalHTTPServer, LocalRequestHandler, ThreadingHTTPServer

    bind = []
    monkeypatch.setattr(ThreadingHTTPServer, "__init__", lambda self, address, handler: bind.append(address))
    LocalHTTPServer(8020, None, tmp_path / "status")
    assert bind == [("127.0.0.1", 8020)]
    req = SimpleNamespace(headers={}, server=SimpleNamespace(server_port=8020))
    for host, expected in [("localhost:8020", True), ("127.0.0.1:8020", True), ("peer.example:8020", False),
                           ("192.168.10.1:8020", False), ("localhost:8080", False)]:
        req.headers = {"Host": host, "Origin": "http://" + host}
        assert LocalRequestHandler._host_is_local(req) is expected
        assert LocalRequestHandler._origin_is_local(req) is expected
    assert "connect-src 'self'" in (APP / "server.py").read_text()
    for path in (APP / "static").rglob("*.js"):
        script = path.read_text()
        assert not re.search(r"\b(WebSocket|WebTransport|XMLHttpRequest|RTCPeerConnection|sendBeacon|EventSource)\b", script)
        for target in re.findall(r"\bfetch\(\s*([^,)]+)", script):
            assert re.fullmatch(r'(?:\w+\s*\?\s*"/api/[a-z/-]+"\s*:\s*)?"/api/[a-z/-]+"', target)


def test_holochain_bridge_and_zomes_are_the_only_peer_transport():
    bridge = (CLIENT / "bridge.mjs").read_text()
    # The JS suite exercises rejection of non-loopback, ambiguous and credentialed endpoints.
    clients = re.findall(r"(?:Admin|App)Websocket\.connect\(\{\s*url:\s*([^,]+),", bridge)
    assert sorted(clients) == ["conductorUrl(input.admin_url)"]*2 + ["conductorUrl(input.app_url)"]
    assert bridge.count("Websocket.connect(") == len(clients)
    for path in CLIENT.glob("*.mjs"):
        if path.name.endswith(".test.mjs"):
            continue
        code = path.read_text()
        assert not re.search(r"\b(fetch|WebSocket|WebTransport|XMLHttpRequest|RTCPeerConnection)\s*\(", code)
        deps = re.findall(r'''(?:\bfrom\s+|\b(?:require|import)\s*\(?\s*)["']([^"']+)''', code)
        assert set(deps) <= {"node:fs", "node:readline", "@holochain/client", "./serialization.mjs", "./endpoint.mjs"}
    zomes = ROOT / "holochain/dna/zomes"
    for manifest in zomes.rglob("Cargo.toml"):
        dependencies = tomllib.loads(manifest.read_text())["dependencies"]
        assert dependencies.keys() <= {"hdk", "hdi", "serde", "sha2", "velveteen_integrity",
                                       "holochain_serialized_bytes"}
    source = "\n".join(path.read_text() for path in zomes.rglob("*.rs"))
    assert "call_remote(" in source
    assert not re.search(r"\b(?:std::net|TcpStream|UdpSocket|TcpListener|reqwest|tonic|tungstenite)\b", source)


def test_native_harness_clients_only_use_local_interfaces_and_native_bootstrap():
    ci = ROOT / "scripts/ci"
    for path in ci.glob("*.py"):
        source = path.read_text()
        tree = ast.parse(source)
        # Native harnesses may check local port availability and call their own
        # dashboard. There is no application payload on a raw peer socket.
        for module in imports(tree):
            assert module.split(".")[0] not in {"requests", "httpx", "aiohttp", "grpc", "websocket",
                                                "websockets", "socketserver", "zmq", "redis", "pika", "boto3"}
            if module == "urllib.request":
                assert path.name in {"run_education.py", "run_native_peer_exchange.py"}
        if "socket" in set(imports(tree)):
            assert not re.search(r"\.(?:sendall|sendto|recv|recvfrom|listen|accept)\(", source)
        for endpoint in re.findall(r'''\b(?:wss?|https?|grpc|tcp|udp)://[^\s"']+''', source):
            if endpoint.startswith(("http://127.0.0.1:", "ws://127.0.0.1:")):
                continue
            assert path.name == "run_native_peer_exchange.py" and endpoint in {
                "https://dev-test-bootstrap2.holochain.org/", "https://use1-1.relay.n0.iroh-canary.iroh.link./"
            }
