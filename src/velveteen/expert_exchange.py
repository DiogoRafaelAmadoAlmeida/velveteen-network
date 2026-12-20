"""One expert per transfer, using the original signed Holochain contribution channel.

Every opted-in peer pulls and re-serves verified offers. The sender of a
transfer can be a replica. The DHT author and Ed25519 signer remain the trainer.
"""
from __future__ import annotations

import json
import shutil
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from safetensors.torch import save

from . import catalog, enrollment as en, experts, peer_transport as peer
from .checkpoint import read_checkpoint_metadata
from .config import ModelConfig, TrainingConfig
from .dataset import canonical_json, sha256_bytes
from .evolution import _check_stop, _provenance
from .federation import CONTRIBUTION_SCHEMA, _global_l2_norm, load_and_verify_contribution
from .identity import load_identity, public_key_bytes
from .learning_control import exclusive

DOMAIN = "velveteen-expert-v1"
CACHE = ".experts-v1"
MAX_BUNDLES = 64
MAX_MANIFEST = 16 * 1024
MAX_BYTES = peer.TRANSFER_CHUNK_BYTES
MAX_REQUESTS = 4
MAX_AGE = 86_400
MAX_FUTURE = 60
MAX_RECORDS = 1_024


def address(seed):
    return en.digest([DOMAIN, seed["model_id"]])


def _cache(shared):
    root = Path(shared).expanduser()
    if root.is_symlink():
        raise ValueError("invalid expert sharing directory")
    return root / CACHE


def _version(seed, created):
    # The original index has no timestamp field. Include the revision in the
    # signed expert architecture ID to prefilter old offers before any requests.
    version = f"{DOMAIN}/{seed['architecture']['architecture_version']}@{created}"
    if len(version.encode()) > 128:
        raise ValueError("expert architecture identifier exceeds the hApp limit")
    return version


def _fresh(created, now):
    if not isinstance(created, str) or len(created) != 32:
        return False
    try:
        stamp = datetime.fromisoformat(created)
        return (stamp.tzinfo == timezone.utc and stamp.isoformat(timespec="microseconds") == created
                and -MAX_FUTURE <= now - stamp.timestamp() <= MAX_AGE)
    except (ValueError, OverflowError, OSError):
        return False


def _verify(path, seed, cid):
    if ((path / "manifest.json").lstat().st_size > MAX_MANIFEST
            or (path / "update.safetensors").lstat().st_size > MAX_BYTES):
        raise ValueError("expert exceeds its transfer budget")
    manifest = peer._bundle_manifest(path, verify_delta=False)
    created = manifest.get("created_utc")
    if manifest["contribution_id"] != cid or not _fresh(created, time.time()):
        raise ValueError("unexpected, stale or future expert")
    config = ModelConfig.from_dict(seed["architecture"])
    item = load_and_verify_contribution(path, expected_parent_id=address(seed),
            expected_model_config_hash=sha256_bytes(canonical_json(config.to_dict())),
            expected_architecture_version=_version(seed, created), expected_tokenizer_id=seed["tokenizer_id"],
            expected_context_length=config.context_length, base_state=experts.template(config),
            max_update_norm=experts.MAX_NORM)
    if item.manifest != manifest or manifest["local_steps"] > 100:
        raise ValueError("expert changed or exceeds its training budget")
    return item


class _Cache(peer.PeerBundleStore):
    """A replaceable transfer cache, separate from the durable local model history."""

    def __init__(self, path, agent):
        self.agent = agent
        super().__init__(path)

    def register(self, bundle_dir):
        manifest = peer._bundle_manifest(Path(bundle_dir), verify_delta=True)
        cid, agent = manifest["contribution_id"], manifest["agent_id"]
        with exclusive(self.root / ".writer.lock", wait=True):
            self.refresh()
            if self.get(cid) is not None:
                return manifest
            entries = sorted(self.list(), key=lambda row: (row["created_utc"], row["contribution_id"]))
            same = [row for row in entries if row["agent_id"] == agent]
            # Keep two revisions per identity for peers fetching during a handoff.
            victims = same[:-1]
            while len(entries) - len(victims) >= MAX_BUNDLES:
                victims.append(next(row for row in entries if row["agent_id"] != self.agent and row not in victims))
            if not victims:
                return super().register(bundle_dir)
            # Readers pin their exact files until the bridge has sent its last retry.
            with peer.shared_lease(self.root, exclusive=True):
                result = super().register(bundle_dir)
                for row in victims:
                    shutil.rmtree(self.root / self._folder_name(row["contribution_id"]))
                self.refresh()
                return result


def _training(head, active, digest, evidence):
    state = head.read()
    if active != state["active"]:
        raise ValueError("the local checkpoint changed before expert publication")
    session = state["history"][-1]["body"] if state["history"] else None
    _, metadata = read_checkpoint_metadata(Path(active["run"]))
    if metadata["checkpoint_id"] != active["checkpoint_id"]:
        raise ValueError("the selected expert checkpoint changed")
    provenance = None
    if session and session["action"] == "train":
        provenance = session["provenance"] if "reader" in session else _provenance(head.material()[0])
        if (metadata["dataset_id"] != provenance["dataset_id"]
                or metadata["dataset_manifest_hash"] != provenance["dataset_manifest_hash"]):
            raise ValueError("the signed decoder training dataset changed")
    bank = getattr(head, "experts", None)
    if evidence is not None:
        if (provenance and evidence["provenance"]["dataset_id"] == provenance["dataset_id"]
                and evidence["provenance"] != provenance):
            raise ValueError("expert provenance differs from the verified training dataset")
        if bank is not None or evidence["provenance"] != provenance:
            # Expert-only improvements can be selected even on a rejected dense round.
            if bank is None or not any(m["agent"] == head.agent and m["id"] == "sha256:" + digest
                    and m["dataset"] == evidence["provenance"]["dataset_id"]
                    for m in bank.snapshot(active).members):
                raise ValueError("expert lacks signed local training evidence")
            provenance = evidence["provenance"]
        steps, tokens = evidence["steps"], evidence["tokens"]
        config = TrainingConfig(steps=steps, batch_size=experts.BATCH_SIZE, learning_rate=experts.LEARNING_RATE,
                min_lr_ratio=1.0, warmup_steps=0, weight_decay=experts.WEIGHT_DECAY, grad_clip=experts.GRAD_CLIP,
                eval_interval=steps, eval_batches=experts.EVAL_BATCHES, checkpoint_interval=steps,
                num_threads=evidence.get("num_threads", metadata["training_config"].get("num_threads", 1)),
                seed=evidence["seed"]).to_dict()
        metrics, label = evidence["metrics"], "Velveteen expert"
    elif provenance and bank is None:
        # Without separate expert evidence only the signed decoder session can be claimed.
        steps, tokens = session["steps"], session["tokens"]
        config = dict(metadata["training_config"], steps=steps, eval_interval=steps, checkpoint_interval=steps)
        metrics = {k: metadata["metrics"][k] for k in ("train_loss", "validation_loss", "perplexity")}
        label = "Velveteen expert (decoder session metrics)"
    else:
        raise ValueError("expert publication requires signed local training evidence")
    if provenance["dataset_id"] in head.settings["evaluation"]:
        raise ValueError("expert dataset conflicts with local evaluation")
    if provenance["dataset_id"] == catalog.SPLITS["pg-alice-11"]:
        provenance = dict(provenance, dataset_license=(
            "Public-domain text after removal of Project Gutenberg header and trademark material. "
            "Verify local jurisdiction before reuse."))
    return dict(**provenance, agent_name=label, training_config=config, local_steps=steps,
                training_tokens=tokens, metrics=metrics)


def publish(head, active, tensors, shared, client, cancel, *, evidence=None):
    """Sign one private learner's tensors. Never re-sign a peer's transfer during replication."""
    _check_stop(cancel)
    data = save(tensors)
    digest = sha256_bytes(data)
    training = _training(head, active, digest, evidence)
    key = load_identity(head.identity)
    created = datetime.now(timezone.utc).isoformat(timespec="microseconds")
    with TemporaryDirectory(dir=head.root) as scratch:
        path = Path(scratch)
        (path / "update.safetensors").write_bytes(data)
        fields = dict(schema_version=CONTRIBUTION_SCHEMA, kind="velveteen-model-delta",
                agent_id=head.agent, public_key=public_key_bytes(key).hex(),
                parent_checkpoint_id=address(head.seed), local_checkpoint_id=active["checkpoint_id"],
                architecture_version=_version(head.seed, created), tokenizer_id=head.seed["tokenizer_id"],
                model_config_sha256=sha256_bytes(canonical_json(head.seed["architecture"])), **training,
                delta_bytes=len(data), delta_sha256=digest, delta_l2_norm=_global_l2_norm(tensors), created_utc=created)
        signature = key.sign(canonical_json(fields)).hex()
        cid = en.digest(dict(manifest=fields, signature=signature))
        (path / "manifest.json").write_bytes(canonical_json(dict(fields, signature=signature, contribution_id=cid)))
        item = _verify(path, head.seed, cid)
        _check_stop(cancel)
        root = _cache(shared)
        return peer._publish_verified_bundle(path, item.manifest, head.agent, root, client, cancel,
                                             _Cache(root, head.agent))


class _Window:
    """The hApp returns the whole list. Rotate bounded local work and authors within each slice."""

    def __init__(self):
        self.start = self.offset = 0
        self.cursors = {}

    def take(self, records):
        self.start = self.offset if self.offset < len(records) else 0
        end = self.start + MAX_RECORDS
        self.offset = end if end < len(records) else 0
        return records[self.start:end]

    def rotate(self, authors):
        cursor = self.cursors.get(self.start, "")
        for agent in sorted(authors, key=lambda a: (a <= cursor, a)):
            self.cursors[self.start] = agent
            yield agent


def _offers(client, seed, own, profiles, window, *, store=None, cancel=None):
    """Choose one fresh revision per bound author from the original unpaged hApp index."""
    parent = address(seed)
    records = window.take(client.list_contributions(parent))
    cached = {m["contribution_id"] for m in store.list()} if store is not None else None
    now, offers = time.time(), {}
    for row in records:
        if cancel is not None:
            _check_stop(cancel)
        entry = row.get("contribution") if isinstance(row, dict) else None
        if not isinstance(entry, dict):
            continue
        agent, cid = entry.get("agent_id"), entry.get("contribution_id")
        if not peer._is_sha256_id(agent) or agent == own or not peer._is_sha256_id(cid):
            continue
        profile = profiles.get(agent)
        version = entry.get("architecture_id")
        if (not profile or row.get("holochain_agent_pubkey") != profile["holochain_agent_pubkey"]
                or entry.get("parent_checkpoint_sha256") != parent or entry.get("tokenizer_id") != seed["tokenizer_id"]
                or not isinstance(version, str) or len(version) > 128):
            continue
        created = version.rsplit("@", 1)[-1]
        if not _fresh(created, now) or version != _version(seed, created):
            continue
        order = (created, cid)
        if agent in offers and order <= offers[agent][0]:
            continue
        if cached is not None and cid not in cached:
            continue
        offers[agent] = order, row
    return offers


class Exchange:
    """Deliver at most one verified expert per round. Selection stays with the local learner."""

    def __init__(self, head, shared):
        self.head = head
        self.store = _Cache(_cache(shared), head.agent)
        self.window = _Window()
        self.tried = {}

    def receive(self, client, cancel):
        _check_stop(cancel)
        profiles = peer._profile_map(client.list_peer_profiles())
        self.tried = {a: order for a, order in self.tried.items() if a in profiles}
        with peer.shared_lease(self.store.root):
            self.store.refresh()
            offers = _offers(client, self.head.seed, self.head.agent, profiles, self.window,
                             store=self.store, cancel=cancel)
            ready = [a for a, (order, _) in offers.items() if order > self.tried.get(a, ())]
            if not ready:
                return None
            agent = next(self.window.rotate(ready))
            order, row = offers[agent]
            self.tried[agent] = order
            _check_stop(cancel)
            item = _verify(self.store.get(order[1]), self.head.seed, order[1])
            peer._check_holochain_contribution(row, item.manifest, profiles[agent])
            if item.manifest["dataset_id"] in self.head.settings["evaluation"]:
                raise ValueError("expert dataset conflicts with local evaluation")
            _check_stop(cancel)
            return item.manifest, item.updates


class ReplicaInbox(peer.PeerTransferInbox):
    """Mirror offers into the serving cache without creating new DHT authorship."""

    manifest_limit = MAX_MANIFEST
    update_limit = MAX_BYTES

    def __init__(self, seed, agent, base_run, identity_path, shared, client):
        self.seed, self.agent = seed, agent
        self.window = _Window()
        self._receiving = threading.Lock()
        root = _cache(shared)
        super().__init__(base_run=base_run, identity_path=identity_path, output_dir=root, shared_dir=root,
                holochain=client, trusted_agent_ids=set(), open_network=True, max_update_norm=experts.MAX_NORM,
                network_parent_id=address(seed))
        self.latest = {}
        self.retries = {}
        for row in self.store.list():
            self._remember(row)

    def _remember(self, manifest):
        agent = manifest["agent_id"]
        order = manifest["created_utc"], manifest["contribution_id"]
        self.latest[agent] = max(order, self.latest.get(agent, ()))
        self.retries.pop(agent, None)

    def _make_store(self, root):
        return _Cache(root, self.agent)

    def _configure_base(self, network_parent_id):
        # The expert template is the zero reference. Do not retain a second dense decoder.
        self.network_parent_id = network_parent_id

    def _retain_verified(self, completed, manifest):
        _verify(completed, self.seed, manifest["contribution_id"])
        self.store.register(completed)
        self._remember(manifest)

    def _send_bundle(self, source_agent, contribution_id, bundle):
        _verify(bundle, self.seed, contribution_id)
        super()._send_bundle(source_agent, contribution_id, bundle)

    def handles(self, event):
        if event["event"] == "transfer":
            signal = event.get("signal")
            cid = signal.get("contribution_id") if isinstance(signal, dict) else None
            return peer._is_sha256_id(cid) and cid in self._requested_sources
        cid = event.get("contribution_id")
        return peer._is_sha256_id(cid) and (self.store.root / cid[7:]).is_dir()

    def _handle_transfer(self, event):
        with self._receiving:
            super()._handle_transfer(event)

    def sync(self, connected):
        profiles = peer._profile_map(self.holochain.list_peer_profiles())
        local = self.holochain.local_agent_pubkey()
        if profiles.get(self.agent, {}).get("holochain_agent_pubkey") != local:
            raise ValueError("expert sync requires the bound local identity")
        offers = _offers(self.holochain, self.seed, self.agent, profiles, self.window)
        self.store.refresh()
        online = {profiles[a]["holochain_agent_pubkey"] for a in connected if a in profiles} - {local}
        others = {p["holochain_agent_pubkey"] for p in profiles.values()} - online - {local}
        now = time.monotonic()
        with self._receiving:
            for cid, started in list(self._pending_requests.items()):
                if now - started > 120:
                    self._pending_requests.pop(cid)
                    self._requested_sources.pop(cid, None)
                    self.attempts.pop(cid, None)
                    self.errors.pop(cid, None)
            for path in self.output.glob(".peer-transfer-*"):
                if "sha256:" + path.name.removeprefix(".peer-transfer-") not in self._pending_requests:
                    shutil.rmtree(path, ignore_errors=True)
            self.latest = {a: order for a, order in self.latest.items() if a in profiles}
            self.retries = {a: target for a, target in self.retries.items() if a in profiles}
        requested = 0
        for agent in self.window.rotate(offers):
            order, row = offers[agent]
            cid = order[1]
            if order <= self.latest.get(agent, ()) or self.store.get(cid) is not None:
                continue
            author = row["holochain_agent_pubkey"]
            if author == local:
                continue
            with self._receiving:
                if not self.should_request(cid, retry_seconds=15):
                    continue
                # Presence is just a hint. If it is stale, try even profiles
                # missed by this poll. Progress survives a new author revision.
                targets = sorted(online - {author}) + sorted(others - {author})
                targets.insert(0 if author in online or not online else len(targets), author)
                previous = self.retries.get(agent)
                index = targets.index(previous) + 1 if previous in targets else 0
                target = targets[index % len(targets)]
                self.retries[agent] = target
                # Never mix bytes from different sources or leave a conflicting
                # partial manifest in the way of an independent replica retry.
                shutil.rmtree(self.output / f".peer-transfer-{cid[7:]}", ignore_errors=True)
                self._requested_sources[cid] = {target}
            requested += 1
            print(json.dumps(dict(status="expert_request", contribution_id=cid, source_agent=target,
                                  replica=target != author)), flush=True)
            try:
                self.holochain.request_contribution_transfer(target, cid)
            except (RuntimeError, OSError) as exc:
                self.errors[cid] = str(exc)[:240]
            if requested >= MAX_REQUESTS:
                break
