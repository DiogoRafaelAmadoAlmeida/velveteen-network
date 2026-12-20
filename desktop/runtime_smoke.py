#!/usr/bin/env python3
"""Exercise a staged desktop payload with disposable data and loopback Kitsune."""
import argparse
import json
import os
from pathlib import Path
import queue
import re
import secrets
import socket
import sqlite3
import subprocess
import tempfile
import threading
import time

import runtime


# Legacy workspace upgrade checks use their own disposable private seed.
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
    if mode == "parallel":
        health = runtime.api(port, "/api/health")
        assert health["status"] == "ready" and health["parallel"] is True
        assert runtime.api(port, "/api/training")["job"]["status"] == "idle"
        return port
    status = runtime.api(port, "/api/training")
    assert status["evolution"] and status["internet_education"] and status["book_discovery"]
    assert status["experts"]["capacity"] == 8 and not status["experts"]["damaged"]
    assert status["sharing"] == (mode == "share")
    assert status["job"]["status"] == "idle"
    return port


def parallel_trial(child, events, data, preserved, previous_web, previous_app):
    """The isolated synchronization hApp must not reuse or alter the sharing profile."""
    original = {file: file.read_bytes() for file in preserved}
    root = data / "parallel"
    assert not root.exists()
    network = root / "holochain"
    protected = [root / "identity.ed25519", root / ".hc", network / "passphrase",
                 network / "app.checkpoint-signing.token"]
    request = {"prompt": "Hello", "max_new_tokens": 2}
    for attempt in range(2):
        send(child, "parallel")
        web = ready(events, "parallel")
        app_port = int((network / "app.port").read_text())
        assert listening(app_port)
        for port in (previous_web, previous_app):
            assert port in (web, app_port) or not listening(port)
        assert (root / ".hc").read_text().splitlines() == [str((network / "local").resolve())]
        # No setup action or automatic book reader, including on restart.
        state = runtime.api(web, "/api/pool", timeout=30)
        assert state["connected"] and state["peers"] == 1 and state["readers"] == 0
        assert state["job"]["status"] == "idle"
        assert not any(root.rglob("books.sqlite3"))
        model = state["model"]
        assert state["network_generation"] == model["generation"] == 0 and len(model["placements"]) > 1
        assert all(len(row) == 1 for row in model["placements"])
        assert {row[0] for row in model["placements"]} == {state["agent"]}
        assert model["capacity_bytes"] >= model["weight_bytes"], "solo placement not ready"
        reply = runtime.api(web, "/api/chat", request, timeout=60)
        # A valid first token can be end-of-sequence. Never print chat text.
        assert isinstance(reply.get("text"), str), f"distributed chat unavailable on launch {attempt + 1}"
        assert reply["generation"] == model["generation"] and reply["revision"] and reply["peers"] == 1
        assert runtime.api(web, "/api/training")["job"]["status"] == "idle"
        assert not any(root.rglob("books.sqlite3"))
        print(f"Shared model chat with one computer passed on launch {attempt + 1}.", flush=True)
        token = network / "app.token"
        assert all(file.stat().st_mode & 0o077 == 0 for file in [token, *protected])
        assert all(file.read_bytes() == contents for file, contents in original.items())
        if not attempt:
            assert protected[0].read_bytes() != original[data / "identity.ed25519"]
            assert protected[2].read_bytes() != original[data / "holochain/passphrase"]
            saved = [file.read_bytes() for file in protected]
            first_token, first_model = token.read_bytes(), model
            send(child, "local")
            previous_web = ready(events, "local")
            previous_app = app_port
            assert previous_web == web or not listening(web)
            assert previous_web == app_port or not listening(app_port)
        else:
            assert token.read_bytes() != first_token and [file.read_bytes() for file in protected] == saved
            assert model["placements"] == first_model["placements"]
            assert model["model_id"] == first_model["model_id"]
    print("Private model-parallel initialization, chat, identity isolation and idle restart passed.", flush=True)
    return web, app_port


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
            library = root / "books.sqlite3"
            assert not library.exists()
            assert not runtime.api(local, "/api/training", {"confirm_train": True})
            old = {"confirm_train": True, "confirm_internet": True}
            assert not runtime.api(local, "/api/training", old)
            assert not library.exists()
            old["confirm_discovery"] = True
            assert not runtime.api(local, "/api/training", old)
            assert not (root / "experts/selections.json").exists()
            assert runtime.api(local, "/api/training", dict(old, confirm_experts=True))["id"]

            def cycle():
                status = runtime.api(local, "/api/training", timeout=10)
                job = status.get("job", {})
                assert job.get("status") != "failed", job.get("message")
                # Dense and expert improvements can happen in different rounds.
                # Only compare the journal and reader ledger after both commits.
                return (job.get("rounds_completed", 0) >= 3 and job.get("generation", 0) > 0
                        and job.get("reader", {}).get("discovered", 0) >= 3 and status["experts"]["local"] > 0)

            until(cycle, timeout=1080)
            runtime.stop_learning(local)
            assert runtime.api(local, "/api/training", timeout=10)["job"]["status"] == "cancelled"
            db = sqlite3.connect(library.as_uri() + "?mode=ro", uri=True)
            try:
                assert db.execute("SELECT COUNT(*) FROM schedule").fetchone()[0] > 3
                books = {n for (n,) in db.execute("SELECT id FROM editions WHERE attempts>0")}
                assert len(books) >= 3 and books.isdisjoint({11, 21, 55, 14668})
            finally:
                db.close()
            history = json.loads((root / "active.json").read_text())["history"]
            sources = {entry["body"]["book"]["source_id"] for entry in history}
            assert history and sources <= {f"pg-book-{n}" for n in books}, (len(history), sources, books)
            print("Catalog discovery and training on three distinct new books passed.", flush=True)
            learned = runtime.api(local, "/api/health")
            reply = runtime.api(local, "/api/chat", {"message": "Hello", "max_new_tokens": 4, "seed": 7}, timeout=30)
            assert reply["checkpoint_id"] == learned["checkpoint_id"] != before["checkpoint_id"]
            selected = runtime.api(local, "/api/training")["experts"]
            assert reply["expert_revision"] == learned["expert_revision"] == selected["revision"]
            assert selected["revision"] and selected["active"] == selected["local"] > 0
            print("Solo expert training and routed chat passed.", flush=True)
            private = data / "holochain"
            token = private / "app.token"
            preserved = [data / "identity.ed25519", private / "passphrase", private / "app.signing.token",
                         root / "active.json", root / "anchor.json", data / ".hc",
                         root / "experts/selections.json", root / "expert-anchor.json"]
            for attempt in range(2):
                send(child, "share")
                web = ready(events, "share")
                assert not listening(local) or web == local
                assert runtime.api(web, "/api/health")["checkpoint_id"] == learned["checkpoint_id"]
                assert runtime.api(web, "/api/health")["expert_revision"] == selected["revision"]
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
                    share = {"confirm_share": True, "confirm_internet": True}
                    assert not runtime.api(web, "/api/training", share)
                    share["confirm_discovery"] = True
                    assert not runtime.api(web, "/api/training", share)
                    assert runtime.api(web, "/api/training", dict(share, confirm_experts=True))["id"]

                    def published():
                        job = runtime.api(web, "/api/training").get("job", {})
                        assert job.get("status") != "failed", job.get("message")
                        return (job.get("rounds_completed", 0) >= 1 and job.get("rounds_shared", 0) >= 1
                                and job.get("experts_shared", 0) >= 1 and job["reader"]["discovered"] > len(books))

                    until(published, timeout=720)
                    runtime.stop_learning(web)
                    job = runtime.api(web, "/api/training")["job"]
                    assert job["reader"]["discovered"] >= 4
                    assert job["status"] == "cancelled"
                    print("Restart, continued discovery and private Holochain model and expert publication passed.", flush=True)
            web, app_port = parallel_trial(child, events, data, preserved, web, app_port)
        finally:
            if child.poll() is None:
                send(child, "quit")
                child.wait(timeout=45)
        assert child.returncode == 0 and not listening(web) and not listening(app_port)
        print("Saved profile, token renewal, idle restart and shutdown passed.", flush=True)


def main():
    parser = argparse.ArgumentParser()
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--payload", type=Path)
    target.add_argument("--window", type=Path)
    parser.add_argument("--kitsune", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="Velveteen desktop trial ") as directory:
        port = runtime.available_port()
        with subprocess.Popen([args.kitsune.resolve(), str(port)], cwd=directory,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as kit:
            try:
                until(lambda: kit.poll() is None and listening(port), timeout=20)
                url = f"http://127.0.0.1:{port}/"
                if args.window:
                    # The installed app uses a fresh profile and a random test
                    # DNA. A normal launch never receives these overrides.
                    subprocess.run([args.window.resolve(), "--desktop-smoke-test"],
                                   env=dict(os.environ, VELVETEEN_SMOKE_NETWORK=url, TMPDIR=directory),
                                   timeout=720, check=True)
                else:
                    trial(args.payload.resolve(), Path(directory) / "Private profile",
                          "desktop-test-" + secrets.token_hex(24), url)
            finally:
                kit.terminate()
                kit.wait(timeout=10)


if __name__ == "__main__":
    main()
