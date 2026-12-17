#!/usr/bin/env python3
"""Exercise a staged desktop payload with disposable data and loopback Kitsune."""
import argparse
import json
from pathlib import Path
import queue
import re
import secrets
import socket
import subprocess
import tempfile
import threading
import time

import runtime


# Override the network only in this test process. No test flag, endpoint
# override or environment switch is exposed by the shipped application.
WORKER = """
import sys
sys.path.insert(0, sys.argv.pop(1))
import runtime
seed, url = sys.argv.pop(1), sys.argv.pop(1)
assert seed.startswith("desktop-test-") and url.startswith("http://127.0.0.1:")
runtime.NETWORK = (seed, url, url)
raise SystemExit(runtime.main())
"""


def listening(port):
    try:
        with socket.create_connection((runtime.HOST, port), timeout=0.5):
            return True
    except OSError:
        return False


def until(probe, timeout=180):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if result := probe():
            return result
        time.sleep(0.2)
    raise TimeoutError("The private desktop trial timed out.")


def send(child, command):
    child.stdin.write(json.dumps({"command": command}) + "\n")
    child.stdin.flush()


def ready(events, mode):
    first = events.get(timeout=45)
    assert first["state"] == "starting" and first["mode"] == mode
    event = events.get(timeout=420)
    assert event["state"] == "ready" and event["mode"] == mode, event.get("message")
    port = int(re.fullmatch(r"http://127\.0\.0\.1:(\d+)/", event["url"])[1])
    status = runtime.api(port, "/api/training")
    assert status["evolution"] and status["internet_education"] and status["sharing"] == (mode == "share")
    assert status["job"]["status"] == "idle"
    return port


def trial(payload, data, seed, url):
    args = [payload / "python/bin/python3.12", "-I", "-B", "-u", "-c", WORKER,
            payload, seed, url, "--data-dir", data]
    with subprocess.Popen(args, cwd=data.parent, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True) as child:
        events = queue.Queue()

        def read():
            for line in child.stdout:
                events.put(json.loads(line))
            events.put({"state": "exited"})

        threading.Thread(target=read, daemon=True).start()
        try:
            local = ready(events, "local")
            assert not (data / "holochain").exists()
            before = runtime.api(local, "/api/health")
            root = data / "evolution"
            assert not (root / "readers").exists()
            assert not runtime.api(local, "/api/training", {"confirm_train": True})
            assert not (root / "readers").exists()
            assert runtime.api(local, "/api/training", {"confirm_train": True, "confirm_internet": True})["id"]

            def cycle():
                job = runtime.api(local, "/api/training").get("job", {})
                assert job.get("status") != "failed", job.get("message")
                return job.get("reader", {}).get("completed", 0) >= 3

            until(cycle, timeout=360)
            runtime.stop_learning(local)
            rounds = json.loads((root / "reading.json").read_text())["rounds"]
            assert rounds == {"pg-alice-11": 1, "pg-reader-14668": 1, "pg-aesop-21": 1}, rounds
            for name in ("alice", "pg-reader-14668", "pg-aesop-21"):
                receipt = json.loads((root / "readers" / name / "acquisition.json").read_text())
                assert receipt["status"] in ("downloaded", "resumed")
            history = json.loads((root / "active.json").read_text())["history"]
            assert history and all(entry["body"]["reader"] in rounds for entry in history)
            print("Train fetched, verified and trained on Alice, McGuffey and Aesop.", flush=True)
            learned = runtime.api(local, "/api/health")
            reply = runtime.api(local, "/api/chat", {"message": "Hello", "max_new_tokens": 4, "seed": 7})
            assert reply["checkpoint_id"] == learned["checkpoint_id"] != before["checkpoint_id"]
            print("Local learning and chat passed.", flush=True)
            private = data / "holochain"
            token = private / "app.token"
            preserved = [data / "identity.ed25519", private / "passphrase", private / "app.signing.token",
                         data / "evolution/active.json", data / "evolution/anchor.json", data / ".hc"]
            for attempt in range(2):
                send(child, "share")
                web = ready(events, "share")
                assert not listening(local) or web == local
                assert runtime.api(web, "/api/health")["checkpoint_id"] == learned["checkpoint_id"]
                until(lambda: runtime.api(web, "/api/training").get("peer", {}).get("status") == "connected")
                until(lambda: runtime.api(web, "/api/health").get("network", {}).get("connected_nodes") == 1)
                app_port = int((private / "app.port").read_text())
                assert listening(app_port)
                assert all(file.stat().st_mode & 0o077 == 0 for file in [token, *preserved])
                if not attempt:
                    originals = [file.read_bytes() for file in preserved]
                    original_token = token.read_bytes()
                    send(child, "local")
                    local = ready(events, "local")
                    assert not listening(app_port) and (local == web or not listening(web))
                    print("Private Holochain registration and offline switch passed.", flush=True)
                else:
                    assert original_token != token.read_bytes()
                    assert originals == [file.read_bytes() for file in preserved]
                    assert not runtime.api(web, "/api/training", {"confirm_share": True})
                    assert runtime.api(web, "/api/training", {"confirm_share": True, "confirm_internet": True})["id"]
                    until(lambda: runtime.api(web, "/api/training").get("job", {}).get("rounds_shared", 0) >= 1)
                    runtime.stop_learning(web)
                    job = runtime.api(web, "/api/training")["job"]
                    assert job["reader"]["status"] == "cached" and job["reader"]["completed"] >= 4
                    assert job["status"] == "cancelled"
                    print("Cached reader training and private Holochain publication passed.", flush=True)
        finally:
            if child.poll() is None:
                send(child, "quit")
                child.wait(timeout=45)
        assert child.returncode == 0 and not listening(web) and not listening(app_port)
        print("Saved profile, token renewal, idle restart and shutdown passed.", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--kitsune", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="Velveteen desktop trial ") as directory:
        port = runtime.available_port()
        with subprocess.Popen([args.kitsune.resolve(), str(port)], cwd=directory,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as kit:
            try:
                until(lambda: kit.poll() is None and listening(port), timeout=20)
                trial(args.payload.resolve(), Path(directory) / "Private profile",
                      "desktop-test-" + secrets.token_hex(24), f"http://127.0.0.1:{port}/")
            finally:
                kit.terminate()
                kit.wait(timeout=10)


if __name__ == "__main__":
    main()
