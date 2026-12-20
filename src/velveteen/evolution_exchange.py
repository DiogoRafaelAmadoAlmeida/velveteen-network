"""Exchange seed-relative models through the original Holochain contribution channel.

The fixed, domain-separated seed address lets independently evolving peers
meet again. The remote sender supplies weights, never a selection decision.
"""
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from safetensors.torch import save_file

from . import enrollment as en, peer_transport as peer
from .config import ModelConfig
from .dataset import canonical_json, sha256_bytes
from .evolution import MAX_NORM, _check_stop, _provenance, address
from .federation import CONTRIBUTION_SCHEMA, _global_l2_norm, load_and_verify_contribution
from .identity import load_identity, public_key_bytes


def publish(head, active, shared, client, cancel):
    """Publish only a checked local training result. Metrics describe its last local session."""
    _check_stop(cancel)
    state = head.read()
    if not state["history"] or state["active"] != active or state["history"][-1]["body"]["action"] != "train":
        raise ValueError("can only share the current locally trained model")
    session = state["history"][-1]["body"]
    sample, _ = head.material()
    # Reader caches can be evicted. The signed session retains the public
    # fields of its verified split. Older sessions used the pinned sample.
    provenance = session["provenance"] if "reader" in session else _provenance(sample)
    if session.get("reader") == "pg-alice-11":
        # The original hApp caps license text at 128 bytes. Alice's full
        # 133-byte notice remains in the signed history and hashed manifest.
        provenance = dict(provenance, dataset_license=(
            "Public-domain text after removal of Project Gutenberg header and trademark material. "
            "Verify local jurisdiction before reuse."))
    metadata, tokenizer, trained = peer._load_base_state(Path(active["run"]))
    _, _, seed = peer._load_base_state(head.seed_run)
    if (metadata["checkpoint_id"] != active["checkpoint_id"]
            or metadata["dataset_id"] != provenance["dataset_id"]
            or metadata["dataset_manifest_hash"] != provenance["dataset_manifest_hash"]):
        raise ValueError("selected model changed before sharing")
    tensors = {k: (trained[k] - v).contiguous() for k, v in seed.items()}
    norm = _global_l2_norm(tensors)
    if norm > MAX_NORM:
        raise ValueError("seed-relative model exceeds the network norm budget")
    key = load_identity(head.identity)
    parent = address(head.seed)
    steps = session["steps"]
    config = dict(metadata["training_config"], steps=steps, eval_interval=steps, checkpoint_interval=steps)
    with TemporaryDirectory(dir=head.root) as scratch:
        path = Path(scratch)
        delta = path / "update.safetensors"
        save_file(tensors, str(delta), metadata={"format": "velveteen-delta-v1"})
        manifest = dict(
            schema_version=CONTRIBUTION_SCHEMA, kind="velveteen-model-delta",
            agent_id=head.agent, agent_name="Velveteen cumulative model", public_key=public_key_bytes(key).hex(),
            parent_checkpoint_id=parent, local_checkpoint_id=active["checkpoint_id"],
            architecture_version=metadata["model_config"]["architecture_version"],
            model_config_sha256=sha256_bytes(canonical_json(metadata["model_config"])),
            tokenizer_id=tokenizer.tokenizer_id, **provenance, training_config=config,
            local_steps=steps, training_tokens=session["tokens"],
            metrics={k: metadata["metrics"][k] for k in ("train_loss", "validation_loss", "perplexity")},
            delta_bytes=delta.stat().st_size, delta_sha256=peer._file_sha256(delta), delta_l2_norm=norm,
            created_utc=datetime.now(timezone.utc).isoformat())
        signature = key.sign(canonical_json(manifest)).hex()
        cid = en.digest(dict(manifest=manifest, signature=signature))
        (path / "manifest.json").write_bytes(canonical_json(dict(manifest, signature=signature, contribution_id=cid)))
        _check_stop(cancel)
        result = peer.publish_contribution_bundle(bundle_dir=path, base_run=head.seed_run,
                identity_path=head.identity, share_dir=shared, holochain=client, network_parent_id=parent,
                max_update_norm=MAX_NORM, cancel=cancel)
        if isinstance(result, dict) and result.get("contribution_id") == cid:
            from .evolution_generation import _record
            try:
                _record(head, shared, active, cid, manifest["delta_sha256"])
            except (OSError, ValueError):
                pass  # The update is already published. Startup can recover its receipt.
        return result


class Exchange:
    """Rotate over authors, retaining at most one offer per identity and loading one model at a time."""

    def __init__(self, head, shared):
        self.head, self.shared = head, shared
        self.cursor = ""
        self.tried = {}

    def receive(self, client, cancel):
        _check_stop(cancel)
        head = self.head
        parent = address(head.seed)
        profiles = peer._profile_map(client.list_peer_profiles())
        store = peer.PeerBundleStore(self.shared)
        state = head.read()
        offers = {}
        now = datetime.now(timezone.utc).timestamp()
        for row in client.list_contributions(parent):
            _check_stop(cancel)
            try:
                entry = row["contribution"]
                agent, cid = entry["agent_id"], entry["contribution_id"]
                if agent == head.agent or agent not in profiles or not peer._is_sha256_id(cid):
                    continue
                path = store.get(cid)
                if path is None:
                    continue
                manifest = peer._bundle_manifest(path, verify_delta=False)
                peer._check_holochain_contribution(row, manifest, profiles[agent])
                timestamp = datetime.fromisoformat(manifest["created_utc"])
                if timestamp.tzinfo is None or not -60 <= now - timestamp.timestamp() <= 86400:
                    continue
                order = [timestamp.timestamp(), cid]
                if (order <= state["consumed"].get(agent, []) or order <= self.tried.get(agent, [])
                        or agent in offers and order <= offers[agent][0]):
                    continue
                offers[agent] = order, path
            except (OSError, ValueError, TypeError, KeyError, OverflowError):
                continue
        if not offers:
            return None
        agent = min(offers, key=lambda a: (a <= self.cursor, a))
        order, path = offers[agent]
        self.cursor = agent
        self.tried[agent] = order
        config = ModelConfig.from_dict(head.seed["architecture"])
        _, _, base = peer._load_base_state(head.seed_run)
        item = load_and_verify_contribution(path, expected_parent_id=parent,
                expected_model_config_hash=sha256_bytes(canonical_json(config.to_dict())),
                expected_architecture_version=config.architecture_version, expected_tokenizer_id=head.seed["tokenizer_id"],
                expected_context_length=config.context_length, base_state=base, max_update_norm=MAX_NORM)
        if item.manifest["agent_id"] != agent or item.manifest["contribution_id"] != order[1]:
            raise ValueError("peer model changed during verification")
        return head.merge(item, order, cancel)
