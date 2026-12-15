"""Submit invalid fixtures through an enrolled disposable conductor in acceptance tests."""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from safetensors.torch import load_file, save_file

from velveteen.config import TrainingConfig
from velveteen.dataset import canonical_json, sha256_bytes
from velveteen.federation import create_contribution
from velveteen.identity import load_identity
from velveteen.peer_transport import _contribution_record


def submit_fault(node, active, kind):
    """Use a separate disposable signing identity for each independent fault case."""
    path = node.path / "fault"
    parent = active["model_id"]
    create_contribution(base_run=Path(active["run"]), dataset_dir=node.training, identity_path=node.key,
                        output_dir=path, training_config=TrainingConfig(steps=5, batch_size=2, num_threads=1,
                        eval_interval=5, eval_batches=1), network_parent_id=parent, agent_name="Fault fixture")
    file = path / "manifest.json"
    manifest = json.loads(file.read_text())
    manifest.pop("signature")
    manifest.pop("contribution_id")
    weights = path / "update.safetensors"
    if kind == "harmful":
        save_file({key: -value for key, value in load_file(str(weights)).items()}, str(weights))
        manifest.update(delta_bytes=weights.stat().st_size, delta_sha256=sha256_bytes(weights.read_bytes()))
    elif kind == "expired":
        manifest["created_utc"] = (datetime.now(timezone.utc) - timedelta(days=8)).isoformat()

    def publish():
        signature = load_identity(node.key).sign(canonical_json(manifest)).hex()
        cid = "sha256:" + sha256_bytes(canonical_json({"manifest": manifest, "signature": signature}))
        signed = {**manifest, "signature": signature, "contribution_id": cid}
        file.write_bytes(canonical_json(signed))
        entry, dataset = _contribution_record(node.client, signed)
        # Invalid test data is authored directly, bypassing only the sender's quality checks.
        # The validator receives the normal signed metadata and runs the normal validation path.
        node.client.publish_contribution(entry, dataset)
        return cid

    cid = publish()
    if kind == "duplicate":
        manifest["agent_name"] = "Second signed update from the same participant"
        return [cid, publish()]
    # Serve this known fixture in response to authenticated validator requests, including
    # corrupt bytes a conforming sender would refuse to serve.
    if kind == "corrupt":
        with weights.open("r+b") as stream:
            stream.seek(-1, 2)
            byte = stream.read(1)
            stream.seek(-1, 2)
            stream.write(bytes([byte[0] ^ 1]))
    return [cid]


def serve_fault(node, cid, validators, stopped):
    from velveteen.peer_transport import _profile_map
    allowed = {r["holochain_agent_pubkey"] for a, r in _profile_map(node.client.list_peer_profiles()).items()
               if a in validators}
    listener = node.client.start_transfer_signal_listener()
    node.fault_listener = listener
    try:
        for line in listener.stdout:
            if stopped.is_set():
                return
            try:
                request = json.loads(line)
            except ValueError:
                continue
            if (request.get("event") == "request" and request.get("contribution_id") == cid
                    and request.get("from_agent") in allowed):
                node.client.push_contribution_transfer(remote_agent_pubkey=request["from_agent"],
                                    bundle_dir=node.path / "fault", contribution_id=cid)
    finally:
        if listener.poll() is None:
            listener.terminate()
        listener.wait(timeout=15)
