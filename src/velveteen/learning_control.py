"""Local durable consent shared by the dashboard and one peer service per registry."""
from __future__ import annotations

import fcntl
import json
import math
import secrets
import time
from contextlib import contextmanager
from pathlib import Path

from .checkpoint_sync import _durable_json
from .dataset import canonical_json, sha256_bytes

MESSAGES = {
    "enrollment": "Waiting for a signed enrollment lease",
    "acquiring": "Acquiring and verifying educational material",
    "preparing": "Preparing verified educational material",
    "training": "Training locally",
    "checking": "Checking local learning and retention",
    "publishing": "Publishing contribution",
    "published": "Waiting for validator approval",
    "collecting": "Waiting for eligible contributions",
    "waiting_for_approval": "Waiting for validator approval",
    "waiting_for_inventory": "Waiting for the other validator",
    "waiting_for_validators": "Waiting for validators to reconnect",
    "awaiting_synchronization": "Synchronizing approved model",
    "cooldown": "Cooling down",
    "activated": "Approved model activated",
    "thermal": "Cooling down to protect this computer",
    "error": "Retrying after an interruption",
    "interrupted": "Training interrupted. Waiting to resume",
    "ineligible": "Local update failed evaluation. Waiting for the next approved model",
    "reconnecting": "Reconnecting to network",
    "evaluating": "Evaluating the candidate and checking retention",
    "blocked": "Training needs attention",
}


@contextmanager
def exclusive(path, *, wait=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        yield


def locked(path):
    try:
        with exclusive(path):
            return False
    except BlockingIOError:
        return True


def read(path, default=None):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return default


class LearningControl:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.owner = self.path.with_suffix(".peer-owner")
        self.work = self.path.with_suffix(".learner.lock")
        self.preference = self.path.with_suffix(".consent.json")
        self.guard = self.path.with_suffix(".consent.lock")
        self.pause = self.path.with_suffix(".paused")
        self.registration = self.path.with_suffix(".learner.json")
        self.status_file = self.path.with_suffix(".learning-status.json")
        self.request = self.path.with_suffix(".sync-request")

    def bind(self, agent, policy, *, legacy_enabled=False):
        registration = {"agent": agent, "policy": sha256_bytes(canonical_json(policy.export())),
                        "education": bool(policy.education), "validator": agent in policy.members}
        with exclusive(self.guard, wait=True):
            previous = read(self.registration)
            if previous is not None and registration != previous:
                raise ValueError("this registry belongs to another identity or policy")
            if previous is None:
                _durable_json(self.registration, registration)
            if not self.preference.exists():
                self._write(registration, not policy.education and legacy_enabled and not self.pause.exists())

    def _write(self, registration, enable):
        value = {"enabled": enable, "id": secrets.token_hex(16), "since": time.time(),
                 "agent": registration["agent"], "policy": registration["policy"]}
        _durable_json(self.preference, value)
        return value

    def current(self):
        value = read(self.preference, {})
        reg = read(self.registration, {})
        if (not reg or value.get("agent") != reg.get("agent") or value.get("policy") != reg.get("policy")
                or self.pause.exists() or value.get("enabled") is not True):
            return {**value, "enabled": False}
        return value

    def is_set(self):
        return not self.current()["enabled"]

    def set(self, enable, agent, job_id=None):
        with exclusive(self.guard, wait=True):
            reg = read(self.registration)
            if not reg or reg["agent"] != agent:
                raise ValueError("the dashboard identity differs from the enrolled learner")
            old = self.current()
            if enable:
                if old["enabled"] or locked(self.work) or not locked(self.owner):
                    raise ValueError("the learner is busy or its peer service is offline")
            elif old.get("id") != job_id:
                raise ValueError("this session has changed, refresh training status")
            self._write(reg, enable)
            if enable:
                self.pause.unlink(missing_ok=True)
            else:
                self.pause.touch()
            self.request.touch()
        return self.job()

    def job(self):
        pref = self.current()
        enabled = pref["enabled"]
        busy = locked(self.work)
        online = locked(self.owner)
        worker = read(self.status_file, {})
        sync = read(self.path.with_suffix(".sync-status.json"), {})
        phase = worker.get("status", "awaiting_synchronization")
        if not enabled:
            phase = "stopping" if busy else "stopped"
        elif not online:
            phase = "offline"
        elif sync.get("status") == "error" and sync.get("at", 0) > worker.get("at", 0) and not busy:
            phase = "blocked" if sync.get("needs_attention") else "reconnecting"
        elif worker.get("session") != pref.get("id"):
            phase = "awaiting_synchronization"
        elif not busy and sync.get("at", 0) > worker.get("at", 0) and sync.get("status") in {
                "provider_unavailable", "downloading", "discovering_providers"}:
            phase = "awaiting_synchronization"
        message = {"stopping": "Stopping training", "stopped": "Training stopped",
                   "offline": "Waiting for the peer service to restart"}.get(phase)
        if not message:
            message = MESSAGES.get(phase, phase.replace("_", " ").capitalize())
            if phase == "blocked" and sync.get("needs_attention"):
                message = "Check synchronization settings. " + sync.get("message", "")
            if worker.get("message") and phase == worker.get("status"):
                message = worker["message"]
        stats = dict(worker.get("stats", {}))
        if read(self.registration, {}).get("education"):
            from .education import dashboard_progress
            state = read(self.path, {})
            if state.get("active"):
                if stats.get("generation") != state["active"]["generation"]:
                    for field in ("withheld", "stream", "windows", "assignment", "verified_reader",
                                  "group", "dataset", "assigned_source", "coverage", "authorization",
                                  "acquisition", "acquired_bytes"):
                        stats.pop(field, None)
                stats.update(dashboard_progress(state))
                stats.update(latest_verified=sync.get("latest_generation"), sync=sync.get("status"),
                             providers=len(sync.get("available_providers") or []),
                             last_sync=sync.get("last_successful_sync"), sync_bytes=sync.get("transferred_bytes"),
                             disk_bytes=sync.get("storage_bytes"))
        now = time.time()
        countdown = {}
        deadline = worker.get("next_round_at")
        # Only the effective phase of this live session can advertise a
        # deadline. Older workers and waits for other participants have none.
        if phase == "cooldown" and type(deadline) in (int, float) and 0 < deadline <= 2**53 - 1:
            countdown["remaining_seconds"] = max(0, math.ceil(deadline - now))
            if isinstance(worker.get("message"), str) and worker["message"].strip():
                countdown["wait_reason"] = worker["message"]
        return {"id": pref.get("id"), "status": "running" if enabled or busy else "cancelled",
                "enabled": enabled, "phase": phase, "message": message, "worker_online": online,
                "duration": int(max(0, now-pref["since"])) if enabled else 0,
                "stats": stats, "managed": True, **countdown}
