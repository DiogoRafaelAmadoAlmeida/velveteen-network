"""Online dashboard resource settings and interruptible storage waits."""
import json
from threading import Event, Thread
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from test_parallel_pool import CHAT, restart, sessions
from velveteen import parallel_capacity as capacity, parallel_pool
from velveteen.parallel_pool import Pool
from velveteen.parallel_worker import GIB, MIB, Worker
from velveteen.server import ParallelHandler, ThreadingHTTPServer


DISK = "/api/pool/storage"
RETENTION = "/api/pool/retention"
ENABLE = {"compact_history": True, "confirm_delete": True}
RAM = "/api/pool/memory"
START = {"confirm_train": True, "confirm_internet": True}


@pytest.fixture(autouse=True)
def hardware(monkeypatch):
    """Keep simulated resource edits independent of the test runner's filesystem."""
    host = SimpleNamespace(ram=16384, disk=713)
    monkeypatch.setattr(parallel_pool, "memory_max_mib", lambda: host.ram)
    monkeypatch.setattr(parallel_pool, "storage_max_gib", lambda root, used: host.disk)
    return host


def desktop(previous):
    """Recreate the ordinary desktop launch defaults irrespective of the last slider values."""
    worker = Worker(previous.worker.root, 64 * MIB, allow_training=True)
    return Pool(previous.root.parent, previous.identity, worker, previous.seed, previous.evaluation)


def test_nominal_linux_ram_obeys_nested_process_limits(monkeypatch, tmp_path):
    group = tmp_path / "cgroup"
    group.write_text("1:net_cls:/\n0::/users/alice\n")
    root = tmp_path / "controllers"
    leaf = root / "users/alice"
    leaf.mkdir(parents=True)
    (root / "memory.max").write_text("max")
    (leaf / "memory.max").write_text("max")
    read_limit = capacity._cgroup_limit
    monkeypatch.setattr(capacity.sys, "platform", "linux")
    monkeypatch.setattr(capacity, "_physical_bytes", lambda: 16002476 * 1024)
    monkeypatch.setattr(capacity, "_cgroup_limit", lambda: read_limit(group, root))
    assert capacity.memory_max_mib() == 16384
    (leaf.parent / "memory.max").write_text(str(3601 * MIB + 1))
    assert capacity.memory_max_mib() == 3601
    (leaf / "memory.max").write_text(str(512 * MIB))
    assert capacity.memory_max_mib() == 512
    group.write_text("4:memory:/\n")
    (root / "memory").mkdir()
    (root / "memory/memory.limit_in_bytes").write_text(str(3 * GIB))
    assert capacity.memory_max_mib() == 3072


def test_mac_memory_fallback_and_missing_readings(monkeypatch):
    monkeypatch.setattr(capacity.sys, "platform", "darwin")

    def unknown(*args, **kwargs):
        raise OSError

    monkeypatch.setattr(capacity.os, "sysconf", unknown)
    monkeypatch.setattr(capacity.subprocess, "check_output", lambda *a, **k: str(24 * GIB).encode())
    assert capacity._physical_bytes.__wrapped__() == 24 * GIB
    monkeypatch.setattr(capacity.subprocess, "check_output", unknown)
    assert capacity._physical_bytes.__wrapped__() == 0
    monkeypatch.setattr(capacity.shutil, "disk_usage", unknown)
    assert capacity.storage_max_gib(".", 4 * GIB) == 0
    assert not capacity.storage_choices(0, 128)


@pytest.mark.parametrize("maximum, expected", [
    (0, []), (1535, [1535]), (2048, [2048]), (6144, [2048, 4096, 6144]),
    (7168, [2048, 4096, 6144, 7168]), (8193, [2048, 4096, 6144, 8192, 8193]),
])
def test_memory_choices_end_at_actual_capacity(maximum, expected):
    assert capacity.memory_choices(maximum) == expected


def test_storage_capacity_includes_existing_weights_on_their_own_volume(monkeypatch, tmp_path):
    def space(root):
        assert root == tmp_path
        return SimpleNamespace(free=994 * GIB + 768 * MIB)

    monkeypatch.setattr(capacity.shutil, "disk_usage", space)
    assert capacity.storage_max_gib(tmp_path, 3 * GIB + 256 * MIB) == 998
    assert capacity.storage_max_gib(tmp_path, 3 * GIB + 256 * MIB - 1) == 997


def test_choices_and_custom_limits_follow_capacity_without_overwriting_saved_values(sessions, hardware):
    p = desktop(sessions[0])
    state = p.status()
    assert state["memory_max_mib"] == 16384 and state["storage_max_gib"] == 713
    assert state["memory_choices_mib"] == [2048, 4096, 6144, 8192, 10240, 12288, 14336, 16384]
    assert state["storage_choices_gib"] == [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 713]
    assert "memory_max_mib" not in p._hello() and "storage_max_gib" not in p._hello()
    assert p.post(RAM, {"memory_mib": 16384})["budget"] == 16 * GIB
    hardware.disk = 715
    state = p.post(DISK, {"storage_gib": 713})
    assert state["storage_choices_gib"][-2:] == [713, 715]
    assert p.post(RAM, {"memory_mib": 11501})["budget"] == 11501 * MIB
    before = p.settings.read_bytes()
    hardware.ram, hardware.disk = 8192, 490
    p = desktop(p)
    state = p.status()
    assert state["memory_choices_mib"][-1] == 8192 and state["storage_choices_gib"][-1] == 490
    assert state["budget"] == 11501 * MIB and state["storage_limit"] == 713 * GIB
    with pytest.raises(ValueError, match="490"):
        p.post(DISK, {"storage_gib": 715})
    assert p.settings.read_bytes() == before
    assert p.post(RAM, {"memory_mib": 8192})["storage_limit"] == 713 * GIB
    hardware.ram, hardware.disk = 0, 0
    assert not p.status()["memory_choices_mib"] and not p.status()["storage_choices_gib"]
    with pytest.raises(ValueError, match="RAM"):
        p.post(RAM, {"memory_mib": 128})
    with pytest.raises(ValueError, match="disk"):
        p.post(DISK, {"storage_gib": 1})
    assert p.post("/api/chat", CHAT)["revision"] == state["model"]["revision"]


def test_independent_defaults_and_saved_limits_survive_restart(sessions):
    p = desktop(sessions[0])
    assert not p.settings.exists()
    before = p.status()
    assert before["budget"] == 64 * MIB and before["storage_limit"] == GIB
    assert before["reclaimed_bytes"] == before["reclaimed_shards"] == 0
    assert not before["storage_blocked"]
    assert p.post(RAM, {"memory_mib": 4096})["storage_limit"] == GIB
    p = desktop(p)
    assert p.worker.budget == 4 * GIB and p.worker.disk_budget == GIB
    for gib in (1, 2, 4, 8, 16, 32, 64, 128, 256, 2):
        state = p.post(DISK, {"storage_gib": gib})
        assert state["budget"] == 4 * GIB and state["storage_limit"] == gib * GIB
        assert state["model"]["revision"] == before["model"]["revision"]
        assert state["storage"] == before["storage"] and state["job"]["status"] == "idle"
    assert p.post(RAM, {"memory_mib": 128})["storage_limit"] == 2 * GIB
    p = desktop(p)
    assert p.worker.budget == 128 * MIB and p.worker.disk_budget == 2 * GIB
    assert p.post("/api/chat", CHAT)["revision"] == before["model"]["revision"]


def test_saved_ram_edit_remains_visible_if_rebalancing_must_wait(sessions, monkeypatch):
    p = desktop(sessions[0])

    def unavailable():
        raise ValueError("insufficient placement capacity")

    monkeypatch.setattr(p, "_latest", unavailable)
    state = p.post(RAM, {"memory_mib": 1})
    assert state["budget"] == MIB and not state["synced"] and "RAM limit saved" in state["warning"]
    assert desktop(p).worker.budget == MIB


def test_legacy_limits_are_migrated_without_shrinking_the_store(sessions):
    for p, mib, gib in zip(sessions, [64, 2048, 4096], [1, 4, 8]):
        p.settings.write_text(json.dumps({"mib": mib}))
        p = desktop(p)
        assert p.worker.budget == mib * MIB and p.worker.disk_budget == gib * GIB
        assert p.post(RAM, {"memory_mib": 256})["storage_limit"] == gib * GIB
        assert desktop(p).worker.disk_budget == gib * GIB
        assert p.post(DISK, {"storage_gib": 32})["budget"] == 256 * MIB
        restored = desktop(p)
        assert restored.worker.budget == 256 * MIB and restored.worker.disk_budget == 32 * GIB


def test_custom_worker_and_grandfathered_overage_preserve_all_history(sessions, tmp_path):
    p, other, _ = sessions
    p.worker.set_disk_budget(64 * MIB)
    assert p.train_once(tmp_path / "lesson")["accepted"]
    tip = p.pipe.tip
    assert p.post(RAM, {"memory_mib": 128})["storage_limit"] == 64 * MIB
    assert restart(p).worker.disk_budget == 64 * MIB
    assert other.post(DISK, {"storage_gib": 8})["budget"] == MIB
    assert restart(other).worker.budget == MIB
    # Older installs could lower the implicit quota below existing usage.
    # Restoring such a setup must not require deleting a single weight.
    p.settings.write_text(json.dumps({"mib": 128, "disk_bytes": p.worker.used - 1}))
    saved = {path: path.read_bytes() for path in p.worker.root.glob("*/*.safetensors")}
    p = desktop(p)
    assert p.status()["storage_blocked"] and p.post("/api/chat", CHAT)["revision"] == tip
    assert p.post(RAM, {"memory_mib": 256})["storage_blocked"]
    assert not p.post(DISK, {"storage_gib": 1})["storage_blocked"]
    assert all(path.read_bytes() == data for path, data in saved.items())
    assert desktop(p).pipe.tip == tip


def test_invalid_or_unwritable_settings_never_change_live_limits(sessions, monkeypatch):
    p = desktop(sessions[0])
    p.post(DISK, {"storage_gib": 8})
    before = p.settings.read_bytes()
    for value in (None, True, 1.0, "4", [], {}, -1, 0, 714):
        with pytest.raises(ValueError):
            p.post(DISK, {"storage_gib": value})
    for value in (None, True, 64.0, "128", -1, 0, 16385):
        with pytest.raises(ValueError):
            p.post(RAM, {"memory_mib": value})
    with monkeypatch.context() as m:
        m.setattr(p.worker, "used", 4 * GIB + 1)
        with pytest.raises(ValueError, match="already stored"):
            p.post(DISK, {"storage_gib": 4})

    def fail(*args):
        raise OSError("private file name")
    monkeypatch.setattr(parallel_pool, "_durable_json", fail)
    for endpoint, body in [(RAM, {"memory_mib": 128}), (DISK, {"storage_gib": 4})]:
        with pytest.raises(ValueError, match="Could not save") as error:
            p.post(endpoint, body)
        assert "private file name" not in str(error.value)
    assert p.settings.read_bytes() == before
    assert p.worker.budget == 64 * MIB and p.worker.disk_budget == 8 * GIB


def test_malformed_saved_limits_and_symlinks_fail_closed(sessions, tmp_path):
    p = sessions[0]
    for limits in ([], {}, {"mib": True}, {"mib": 0}, {"disk_bytes": False}, {"disk_bytes": -1},
                   {"mib": 128, "disk_bytes": None}, {"mib": 128, "mistyped_disk_limit": 8}):
        p.settings.write_text(json.dumps(limits))
        with pytest.raises(ValueError):
            desktop(p)
    other = tmp_path / "do-not-touch"
    p.settings.rename(other)
    original = other.read_bytes()
    p.settings.symlink_to(other)
    with pytest.raises(ValueError, match="Unsafe"):
        desktop(p)
    with pytest.raises(ValueError, match="Unsafe"):
        p.post(DISK, {"storage_gib": 8})
    assert other.read_bytes() == original


def on_storage_wait(p, monkeypatch):
    paused = Event()
    wait = p._storage_change.wait

    def observe(*args):
        paused.set()
        return wait(*args)
    monkeypatch.setattr(p._storage_change, "wait", observe)
    return paused


def test_active_reader_waits_on_quota_and_resumes_with_room(sessions, monkeypatch):
    p = sessions[0]
    p.worker.set_disk_budget(64 * MIB)
    paused, resumed, attempts = on_storage_wait(p, monkeypatch), Event(), []

    def lesson(*args, **kwargs):
        attempts.append(p.worker.disk_budget)
        if len(attempts) == 1:
            with p.worker.lock:
                # Not even one extra shard would fit. No files need to be written.
                p.worker._reserve(p.worker.disk_budget - p.worker.used + 1)
        resumed.set()
        kwargs["cancel"].wait(timeout=8)
        raise InterruptedError

    monkeypatch.setattr(parallel_pool, "train", lesson)
    job = p.post("/api/training", START)
    assert paused.wait(3)
    assert p.status()["storage_blocked"] and p.job["progress"]["status"] == "storage"
    assert p.post("/api/chat", CHAT)["generation"] == 0 and not resumed.is_set()
    with p.operation:  # disk edits must not need the lock held by chat or discovery
        assert not p.post(DISK, {"storage_gib": 8})["storage_blocked"]
    assert resumed.wait(3) and attempts == [64 * MIB, 8 * GIB]
    assert p.job["progress"].get("status") != "storage"
    with pytest.raises(ValueError, match="Stop local training"):
        p.post(DISK, {"storage_gib": 4})
    with pytest.raises(ValueError, match="Stop local training"):
        p.post(RAM, {"memory_mib": 128})
    p.post("/api/training/stop", {"job_id": job["id"]})
    p.training_thread.join(3)
    assert p.job["status"] == "cancelled" and p.worker.disk_budget == 8 * GIB


def test_full_store_waits_before_opening_reader_and_stop_is_interruptible(sessions, monkeypatch):
    p, closed, _ = sessions
    opened = Event()
    monkeypatch.setattr(parallel_pool, "train", lambda *a, **k: opened.set())
    for pool in (p, closed):
        paused = on_storage_wait(pool, monkeypatch)
        pool.worker.set_disk_budget(pool.worker.used)
        job = pool.post("/api/training", START)
        assert paused.wait(3) and not opened.is_set()
        if pool is closed:
            pool.close()
        else:
            pool.post("/api/training/stop", {"job_id": job["id"]})
        pool.training_thread.join(1)
        assert not pool.training_thread.is_alive() and pool.job["status"] == "cancelled"
        assert not opened.is_set()
    assert not p.post(DISK, {"storage_gib": 2})["storage_blocked"]
    assert p.job["status"] == "cancelled" and not opened.is_set()


def test_too_little_space_for_one_stage_is_visible_on_startup(sessions, monkeypatch):
    p = sessions[0]
    minimum = min(p.pipe.describe()["weights"])
    p.settings.write_text(json.dumps({"mib": 64, "disk_bytes": p.worker.used + minimum - 1}))
    p = desktop(p)
    state = p.status()
    assert state["storage"] < state["storage_limit"] and state["storage_blocked"]
    opened = Event()
    monkeypatch.setattr(parallel_pool, "train", lambda *a, **k: opened.set())
    paused = on_storage_wait(p, monkeypatch)
    p.post("/api/training", START)
    assert paused.wait(3) and not opened.is_set()
    assert p.pipe.lock.acquire(timeout=1)
    p.pipe.lock.release()
    assert p.post("/api/chat", CHAT)["revision"] == state["model"]["revision"]
    assert not p.post(DISK, {"storage_gib": 1})["storage_blocked"]
    p.training_thread.join(3)
    assert opened.is_set() and p.job["status"] == "completed"
    p.close()


def test_chat_uses_last_verified_revision_if_growth_exceeds_disk_space(sessions, monkeypatch):
    p = sessions[0]
    expected = p.post("/api/chat", CHAT)

    def full():
        with p.worker.lock:
            p.worker._reserve(p.worker.disk_budget)
    monkeypatch.setattr(p.pipe, "rebalance", full)
    assert p.post("/api/chat", CHAT) == expected
    assert p.status()["storage_blocked"]


def test_cleanup_requires_local_consent_and_idle_state(sessions):
    p = desktop(sessions[0])
    assert not p.status()["compact_history"] and not p.retention.exists()
    for request in ({}, {"compact_history": True}, dict(ENABLE, confirm_delete=1),
                    dict(ENABLE, compact_history=1), dict(ENABLE, compact_history="true")):
        with pytest.raises(ValueError, match="permanent"):
            p.post(RETENTION, request)
    for status in ("running", "stopping"):
        p.job = dict(status=status)
        with pytest.raises(ValueError, match="Stop local"):
            p.post(RETENTION, ENABLE)
    assert not p.retention.exists()
    p.job = dict(status="idle")
    assert p.post(RETENTION, ENABLE)["compact_history"]
    p = desktop(p)
    state = p.status()
    assert state["compact_history"] and not p.settings.exists()
    assert state["reclaimed_history_bytes"] == state["reclaimed_history_shards"] == 0
    assert not {"compact_history", "reclaimed_history_bytes", "reclaimed_history_shards"} & p._hello().keys()
    assert not p.post(RETENTION, {"compact_history": False})["compact_history"]
    assert not desktop(p).pipe.compact_history


def test_untrusted_or_unsafe_cleanup_setting_never_authorizes_deletion(sessions):
    p, foreign = map(desktop, sessions[:2])
    foreign.post(RETENTION, ENABLE)
    for raw in (b'{', b'{"compact_history":true}', foreign.retention.read_bytes()):
        p.retention.write_bytes(raw)
        assert not desktop(p).pipe.compact_history
    p.retention.unlink()
    for target in (p.retention, p.retention.with_suffix(".tmp")):
        target.symlink_to(foreign.retention)
        assert not desktop(p).pipe.compact_history
        with pytest.raises(ValueError, match="Unsafe"):
            p.post(RETENTION, ENABLE)
        target.unlink()


@pytest.mark.parametrize("route,body", [(DISK, {"storage_gib": 16}), (RETENTION, ENABLE)])
def test_storage_route_is_loopback_and_same_origin_only(sessions, route, body):
    with ThreadingHTTPServer(("127.0.0.1", 0), ParallelHandler) as server:
        server.pool = p = desktop(sessions[0])
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"
        try:
            for extra in ({"Origin": "https://example.invalid"}, {"Host": "invalid.example"}, {}):
                req = Request(base + route, headers={"Content-Type": "application/json", "Origin": base, **extra},
                              data=json.dumps(body).encode())
                if extra:
                    with pytest.raises(HTTPError) as err:
                        urlopen(req, timeout=5)
                    assert err.value.code == 403 and not p.settings.exists() and not p.retention.exists()
                else:
                    with urlopen(req, timeout=5) as response:
                        info = json.load(response)
                    assert info["storage_limit"] == (16 if route == DISK else 1) * GIB and info["budget"] == 64 * MIB
                    assert info["compact_history"] == (route == RETENTION)
                    assert info["job"]["status"] == "idle" and not info["storage_blocked"]
        finally:
            server.shutdown()
            thread.join(3)
