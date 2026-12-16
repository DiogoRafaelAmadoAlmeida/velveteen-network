"""Small signed control records for isolated schema 5 cells using the synchronization hApp."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from safetensors import SafetensorError
from safetensors.torch import load_file, save_file

from . import authority, coordination as hc, enrollment as en, scheduling
from .checkpoint_sync import CheckpointStorageFull, _durable_json
from .dataset import canonical_json
from .identity import load_identity
from .parallel_reduction import RULES, FANOUT, Reduction, depth, slot, verify_manifest
from .parallel_registry import ParallelRegistry
from .parallel_transfer import ParallelTransfer
from .reduction import tensor_digest

DOMAIN = "velveteen-v5-control"


def wait_for(label, query, timeout=300, interval=1):
    """Only call with reads. Preserve a missing view as pending."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            value = query()
        except (RuntimeError, TimeoutError) as error:
            if not any(k in str(error).lower() for k in ("timed out", "unresponsive", "timeout")):
                raise
            value = None
        if value is not None and value is not False:
            return value
        if time.monotonic() >= deadline:
            raise TimeoutError("incomplete Holochain view for " + label)
        time.sleep(interval)


def delegate(client, network, eligible, key, *, rules=RULES):
    charter = authority.proposal(network, network.seed, eligible, rules=rules)
    signature = authority.endorse(network, network.seed, charter, key)
    hc.post(client, hc.topic(DOMAIN, "transition", en.digest(network.export())),
            {"charter": charter, "signature": signature})


def discover(client, pin, path, *, registry_type=ParallelRegistry):
    network = hc.discover(client, pin)
    if not network:
        return None
    address = hc.topic(DOMAIN, "transition", en.digest(network.export()))
    approvals, decisions = {}, {}
    for _, row in hc.records(client, address):
        try:
            charter, sig = row["charter"], row["signature"]
            signer = en.signer(sig, authority.TRANSITION, charter)
            if signer not in network.members:
                continue
        except (ValueError, KeyError, TypeError):
            continue
        proposal = en.digest(charter)
        if decisions.setdefault(signer, proposal) != proposal:
            raise ValueError("conflicting schema 5 delegations")
        approvals.setdefault(proposal, (charter, {}))[1][signer] = sig
    for charter, signatures in approvals.values():
        if network.members == signatures.keys():
            return registry_type(path, network, charter, list(signatures.values()))
    return None


class Channel:
    """One local identity, conductor, credential and transfer cache. No participant file exchange."""
    transfer_type = ParallelTransfer
    verify_final = staticmethod(verify_manifest)

    def __init__(self, client, key, registry, *, timeout=360):
        self.client, self.key, self.registry = client, key, registry
        self.root, self.timeout = registry.path.parent, timeout
        self.auth = registry.authority()
        self.network = self.auth.network
        self.agent = wait_for("own profile", lambda: hc.bound(client, key), timeout)
        self.bindings = {self.agent: wait_for("local Holochain identity", client.local_agent_pubkey, timeout)}
        self.transfer = self.transfer_type(registry, self.network, self.root/"cache", timeout=40, retention=16)
        self.completed = None
        self.reads = self.writes = self.control_bytes = 0

    def resolve(self, agents):
        missing = set(agents) - self.bindings.keys()
        if missing:
            def bound():
                rows = hc.profiles_by_id(self.client, missing)
                if rows.keys() == missing:
                    return {a: row["holochain_agent_pubkey"] for a, row in rows.items()}
            self.bindings.update(wait_for("bound authors", bound, self.timeout))
        return {self.bindings[a] for a in agents}

    def address(self, *parts):
        return hc.topic(DOMAIN, self.auth.policy, *parts)

    def rows(self, *parts):
        self.reads += 1
        return list(hc.records(self.client, self.address(*parts)))

    def put(self, value, *parts, cancel=None):
        raw = canonical_json(value)
        if len(raw) > 16384:
            raise ValueError("split this control record before publication")
        def present():
            return any(author == self.bindings[self.agent] and canonical_json(old) == raw
                       for author, old in self.rows(*parts))
        if present():
            return
        if cancel is not None and cancel.is_set():
            raise InterruptedError("publication cancelled")
        try:
            self.client.call("publish-generation-vote", vote={"parent_model_id": self.address(*parts),
                                                             "envelope_json": raw.decode()})
        except (RuntimeError, TimeoutError) as error:
            if not any(k in str(error).lower() for k in ("timed out", "timeout", "unresponsive")):
                raise
            # The zome may have committed before the response was lost. Observe the
            # exact local author's bytes. Never issue an automatic second write.
            wait_for("own authored publication", present, min(90, self.timeout), interval=3)
        self.writes += 1
        self.control_bytes += len(raw)

    def send(self, value, *parts, cancel=None):
        body = {"at": self.address(*parts), "value": value}
        self.put({"body": body, "signature": en.sign(load_identity(self.key), DOMAIN, body)}, *parts, cancel=cancel)

    def _records(self, sources, *parts):
        return self.rows(*parts)

    def messages(self, *parts, sources=()):
        address = self.address(*parts)
        found = {}
        for author, row in self._records(sources, *parts):
            try:
                body = row["body"]
                if body["at"] != address:
                    continue
                signer = en.signer(row["signature"], DOMAIN, body)
                entry = (author, body["value"])
            except (TypeError, ValueError, KeyError, RecursionError):
                continue
            if signer in self.bindings and self.bindings[signer] != author:
                continue
            if found.setdefault(signer, entry) != entry:
                raise ValueError("conflicting control records")
        return found

    def decide(self, parent, kind, position, result, **attachments):
        value = en.digest(result)
        ballot = {"statement": self.auth.statement(parent, kind, position, value),
                  "signature": self.auth.vote(parent, kind, position, value, self.key)}
        self.put({"ballot": ballot, "result": result, **attachments}, parent["model_id"], kind, position)

    def certified(self, parent, kind, position):
        panel = self.auth.panel(parent, kind, position)
        self.resolve(panel)
        by_digest, ballots, authors = {}, [], {}
        for author, row in self._records(panel, parent["model_id"], kind, position):
            try:
                result, ballot = row["result"], row["ballot"]
                value = en.digest(result)
                signer = en.signer(ballot["signature"], authority.BALLOT, ballot["statement"])
                if (signer not in panel or author != self.bindings[signer]
                        or ballot["statement"] != self.auth.statement(parent, kind, position, value)):
                    continue
            except (ValueError, TypeError, KeyError, RecursionError):
                continue
            by_digest[value] = result
            ballots.append(ballot)
            authors.setdefault(value, {})[signer] = row
        for value, result in by_digest.items():
            certificate = self.auth.collect(parent, kind, position, value, ballots)
            if certificate:
                return result, certificate, authors[value]
        return None

    def await_certificate(self, parent, kind, position):
        return wait_for(f"{kind} {position}", lambda: self.certified(parent, kind, position), self.timeout)

    def submission(self, active, book, lease, folder, signed, control):
        task = book["assignments"][self.agent]
        group = task["group"]
        readers = self.auth.panel(active, *slot(0, group, book["spec"]["shard"]))
        if getattr(self, "reference_auditor", None):
            readers = [*readers, self.reference_auditor]
        target = self.transfer.offer(folder/"update.safetensors", self.resolve(readers))
        if (target["bytes"], target["sha256"]) != (signed["delta_bytes"], signed["delta_sha256"]):
            raise ValueError("update differs from local signature")
        scheduling.verify_assignment(book, active, self.network.education, lease, signed)
        scheduling.claim(book, self.agent, task["id"], task["attempt"], int(time.time()))
        self.send({"manifest": signed, "reference": target}, "submission", active["model_id"], self.agent,
                  cancel=control)

    def receive_leaf(self, active, book, lease, agent, *, certified_id=None, audit=None):
        self.resolve([agent])
        def offered():
            return self.messages("submission", active["model_id"], agent, sources=(agent,)).get(agent)
        author, offer = wait_for("individual update", offered, self.timeout)
        m, ref = offer["manifest"], offer["reference"]
        if (m["agent_id"] != agent or m["delta_sha256"] != ref["sha256"]
                or m["delta_bytes"] != ref["bytes"]):
            raise ValueError("bad update author or content reference")
        plan = scheduling.verify_assignment(book, active, self.network.education, lease, m)
        # A certified handover commits the completed original claims before expiry.
        # Only the replacement itself must still be inside its new observation window.
        if certified_id is not None:
            if self.agent != getattr(self, "reference_auditor", None) or m["contribution_id"] != certified_id:
                raise ValueError("unapproved historical reference")
        elif self.completed is not None and not plan["attempt"]:
            if self.completed.get(agent) != en.digest(offer):
                raise ValueError("uncertified or conflicting late submission")
        else:
            scheduling.claim(book, agent, plan["assignment_id"], plan["attempt"], int(time.time()))
        path = wait_for("signed payload", lambda: self.transfer.fetch(self.client, author, ref),
                        min(180, self.timeout), interval=3)
        folder = self.root/"inbox"/active["model_id"][7:]/agent[7:]
        folder.mkdir(parents=True, exist_ok=True)
        _durable_json(folder/"manifest.json", m)
        delta = folder/"update.safetensors"
        if not delta.exists() or not delta.samefile(path):
            staged = folder/"verified.tmp"
            staged.unlink(missing_ok=True)
            os.link(path, staged)
            staged.replace(delta)
        if audit is not None and certified_id is not None:
            audit[agent] = offer
        return folder

    def receive_sum(self, reduction, level, index, prefix=""):
        parent = reduction.parent
        row, cert, sources = self.await_certificate(parent, *slot(level, index, prefix))
        reduction.verify_node(row, cert, level, index)
        return Channel._fetch_sum(self, row, cert, sources)

    def _fetch_sum(self, row, cert, sources, *, superseded=None):
        # A certificate can propagate before the signal route or payload is ready.
        # Keep the verified commitment fixed and retry only unavailable providers.
        pending = sorted(sources, key=lambda a: (a == self.agent, a))
        deadline = time.monotonic() + min(180, self.timeout)
        for attempt in range(3):
            retry = []
            for agent in pending:
                try:
                    ref = sources[agent]["reference"]
                    if agent == self.agent:
                        path = self.transfer.served[ref["id"]]["paths"]["payload.safetensors"]
                    else:
                        path = self.transfer.fetch(self.client, self.bindings[agent], ref)
                    values = load_file(str(path), device="cpu")
                    if tensor_digest(values) == row["tensors"]:
                        return row, cert, values
                except (TimeoutError, FileNotFoundError):
                    retry.append(agent)
                except RuntimeError as err:
                    if any(term in str(err).lower() for term in ("timeout", "timed out", "unresponsive")):
                        retry.append(agent)
                except (ValueError, KeyError, TypeError, OSError, SafetensorError):
                    continue
                # Finality can retire every root provider while a straggler
                # waits. Never use a later decision as a substitute tensor.
                if superseded is not None and superseded():
                    return None
            delay = 2 ** attempt
            if not retry or attempt == 2 or time.monotonic() + delay >= deadline:
                break
            time.sleep(delay)
            pending = retry
        raise RuntimeError("no matching certified reduction provider")

    def review(self, active, book, grants, evaluation, report):
        """One independently running reviewer. Only the assigned panels see leaves."""
        red = Reduction(self.auth, active, evaluation)
        self.resolve(self.auth.charter["eligible"])
        groups = len(book["groups"])
        height = depth(groups)
        cache = self.root/"reductions"/active["model_id"][7:]
        cache.mkdir(parents=True, exist_ok=True)
        for level in range(height+1):
            for index in range((groups+FANOUT**level-1)//FANOUT**level):
                kind, position = slot(level, index)
                if self.agent not in self.auth.panel(active, kind, position):
                    continue
                if level == 0:
                    admitted = {a: grants[a] for a in book["groups"][index]
                                if self.completed is None or a in self.completed or book["assignments"][a]["attempt"]}
                    total, result, evidence = red.work(book, index, admitted,
                        lambda a: self.receive_leaf(active, book, grants[a], a))
                else:
                    total, result, evidence = red.combine(groups, level, index,
                        lambda h, i: self.receive_sum(red, h, i))
                path = cache/f"{level}-{index}.safetensors"
                save_file(total, str(path))
                readers = self.auth.panel(active, "final", 0) if level == height else self.auth.panel(
                    active, *slot(level+1, index//FANOUT))
                reference = self.transfer.offer(path, self.resolve(readers))
                self.decide(active, kind, position, result, reference=reference, evidence=evidence)
                report.append({"position": position, "result": result, "evidence": evidence})
                del total
        if self.agent not in self.auth.panel(active, "final", 0):
            return None
        root, cert, values = self.receive_sum(red, height, 0)
        target = cache/"candidate"
        manifest = red.candidate(values, root, cert, target)
        verify_manifest(self.auth, active, manifest, cert)
        self.transfer._advertise(target, manifest)
        self.decide(active, "final", 0, manifest, root_certificate=cert)
        return target

    def finalized(self, parent):
        manifest, cert, votes = self.await_certificate(parent, "final", 0)
        for vote in votes.values():
            try:
                proof = vote["root_certificate"]
                self.verify_final(self.auth, parent, manifest, proof)
            except (KeyError, ValueError, TypeError):
                continue
            return {"manifest": manifest, "certificate": cert, "root_certificate": proof}, sorted(votes)
        raise ValueError("no authentic root proof in finalization")

    def inherit(self, records, providers, local=None):
        """Verify history before requesting tensors. Do not fetch any earlier weights."""
        started = time.monotonic()
        _, manifest = self.registry.replay(records)
        if local is None:
            self.resolve(providers)
            target = manifest["model_id"]
            self.transfer.available_providers = list(providers)
            storage_error = None
            for agent in sorted(providers, key=lambda a: en.digest([self.agent, a, target])):
                peer = self.bindings[agent]
                try:
                    raw = self.transfer._pull(self.client, peer, target, "inventory")
                    local, received = self.transfer._receive(self.client, peer, manifest, json.loads(raw))
                    self.transfer.transferred_bytes = received
                    self.transfer.received += received
                    break
                except CheckpointStorageFull as exc:
                    storage_error = exc
                except (KeyError, RuntimeError, OSError, TypeError, ValueError):
                    continue
            if local is None:
                if storage_error is not None:
                    raise storage_error
                raise RuntimeError("no verified checkpoint provider available")
        self.auth, active = self.registry.install(local, records)
        self.transfer.last_sync = time.time()
        self.transfer.sync_seconds = time.monotonic()-started
        self.transfer.last_sync_model = manifest["model_id"]
        self.transfer._status("synchronized", latest_generation=manifest["generation"])
        return active
