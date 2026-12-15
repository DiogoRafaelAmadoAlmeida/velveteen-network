import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from velveteen.checkpoint import save_checkpoint
from velveteen.config import ModelConfig, TrainingConfig
from velveteen.dataset import canonical_json, prepare_dataset, sha256_bytes
from velveteen.federation import create_contribution, evaluate_individual
from velveteen.generations import model_identity, signing_record
from velveteen.identity import create_identity, load_identity
from velveteen.model import VelveteenLM
from velveteen.rounds import read_inventories, select_round
from velveteen.synchronization import RoundPolicy
from velveteen.tokenizer import ByteBPETokenizer


def test_independent_gate_rejects_signed_harm_and_invalid_artifacts(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(51)
    tokenizer = ByteBPETokenizer.train(["Languages"], vocab_size=280)
    config = ModelConfig(vocab_size=tokenizer.vocab_size, context_length=16, d_model=16, n_layers=1, n_heads=2)
    model = VelveteenLM(config)
    base = tmp_path / "seed"
    tokenizer.save(base / "tokenizer.json")
    data_id = "sha256:" + "1" * 64
    save_checkpoint(base, model, torch.optim.AdamW(model.parameters()), torch.Generator(), 0, config, {},
                    tokenizer.tokenizer_id, data_id, data_id, {}, [])
    parent = model_identity(base)["model_id"]
    key = tmp_path / "external"
    agent = create_identity(key)["agent_id"]
    datasets = []
    for label in ("lessons", "holdout"):
        source = tmp_path / (label + ".txt")
        source.write_text("\n\n".join(f"{label} {i} " + "The beacon guides the keeper home. " * 7 for i in range(12)))
        target = tmp_path / label
        prepare_dataset(source, target, label, "CC0-1.0")
        datasets.append(target)
    bundle = tmp_path / "update"
    cid = create_contribution(base_run=base, dataset_dir=datasets[0], identity_path=key, output_dir=bundle,
                              training_config=TrainingConfig(steps=5, batch_size=2, num_threads=1, eval_batches=1),
                              agent_name="test", network_parent_id=parent)["contribution_id"]

    def evaluate(cid=cid, **overrides):
        args = dict(base_run=base, bundle=bundle, parent=parent, datasets=datasets[1:], agent=agent,
                    contribution=cid, max_norm=10, minimum=1e-6)
        return evaluate_individual(**(args | overrides))

    # Exercise the actual round selector with a byte-valid but expired signed submission.
    def check_age():
        from datetime import datetime, timedelta, timezone
        from velveteen.peer_transport import _loss_micros
        original = (bundle / "manifest.json").read_bytes()
        fields = json.loads(original)
        fields.pop("signature")
        fields.pop("contribution_id")
        fields["created_utc"] = (datetime.now(timezone.utc) - timedelta(days=8)).isoformat()
        sig = load_identity(key).sign(canonical_json(fields)).hex()
        stale_id = "sha256:" + sha256_bytes(canonical_json({"manifest": fields, "signature": sig}))
        manifest = {**fields, "contribution_id": stale_id, "signature": sig}
        (bundle / "manifest.json").write_bytes(canonical_json(manifest))
        shared = tmp_path / "shared"
        shared.mkdir()
        stale = shared / stale_id[7:]
        bundle.rename(stale)
        h = {"agent_id": agent, "contribution_id": stale_id, "parent_checkpoint_sha256": parent,
             "checkpoint_sha256": fields["local_checkpoint_id"], "update_sha256": "sha256:" + fields["delta_sha256"],
             "architecture_id": fields["architecture_version"], "tokenizer_id": fields["tokenizer_id"],
             "dataset_id": fields["dataset_id"], "training_steps": fields["local_steps"],
             "training_tokens": fields["training_tokens"],
             "training_loss_micros": _loss_micros(fields["metrics"], "train_loss"),
             "validation_loss_micros": _loss_micros(fields["metrics"], "validation_loss")}
        root = tmp_path / "expiry"
        root.mkdir()
        validator = tmp_path / "signer"
        voter = create_identity(validator)["agent_id"]
        worker = SimpleNamespace(policy=SimpleNamespace(rounds=RoundPolicy()), identity=validator, agent=voter,
                        members={voter, data_id}, evaluation=datasets[1:], transfer_errors={}, _status=lambda *a, **k: None)
        client = SimpleNamespace(call=lambda *a, **k: [], list_contributions=lambda parent: [
                                {"contribution": h, "holochain_agent_pubkey": "external"}])
        select_round(worker, client, shared, root, {"model_id": parent, "run": str(base)},
                     {agent: {"agent_id": agent, "holochain_agent_pubkey": "external"}})
        entry = json.loads((root / "evaluations.json").read_text())["entries"][stale_id]
        assert entry["status"] == "rejected" and "timestamp" in entry["reason"]
        assert not (root / "inventory.json").exists()
        stale.rename(bundle)
        (bundle / "manifest.json").write_bytes(original)

    check_age()
    from velveteen.peer_transport import PeerBundleStore
    reader = PeerBundleStore(tmp_path / "outbox")
    assert reader.get(cid) is None
    PeerBundleStore(tmp_path / "outbox").register(bundle)
    assert reader.get(cid) == tmp_path / "outbox" / cid[7:]
    loss, = evaluate()
    assert loss["candidate_loss"] < loss["parent_loss"]
    for args, reason in (({"parent": data_id}, "parent"), ({"max_norm": 1e-8}, "norm"),
                         ({"minimum": 8}, "holdout"), ({"agent": data_id}, "identity"),
                         ({"datasets": datasets[:1]}, "overlaps")):
        with pytest.raises(ValueError, match=reason):
            evaluate(**args)
    weights = bundle / "update.safetensors"
    manifest_file = bundle / "manifest.json"
    manifest = json.loads(manifest_file.read_text())
    for name in ("contribution_id", "signature"):
        manifest.pop(name)
    tensors = {k: -v for k, v in load_file(str(weights)).items()}

    def sign_modified():
        save_file(tensors, str(weights))
        manifest.update(delta_bytes=weights.stat().st_size, delta_sha256=sha256_bytes(weights.read_bytes()))
        signature = load_identity(key).sign(canonical_json(manifest)).hex()
        cid = "sha256:" + sha256_bytes(canonical_json({"manifest": manifest, "signature": signature}))
        manifest_file.write_bytes(canonical_json({**manifest, "signature": signature, "contribution_id": cid}))
        return cid

    with pytest.raises(ValueError, match="individual holdout"):
        evaluate(sign_modified())
    next(iter(tensors.values())).flatten()[0] = float("nan")
    bad = sign_modified()
    with pytest.raises(ValueError, match="non-finite"):
        evaluate(bad)
    weights.write_bytes(weights.read_bytes() + b"bad")
    with pytest.raises(ValueError, match="size|byte"):
        evaluate(bad)


def test_duplicate_ids_and_late_files_stay_out_of_inventory(tmp_path):
    key = tmp_path / "validator"
    agent = create_identity(key)["agent_id"]
    policy = RoundPolicy(collection_seconds=15)
    parent = "sha256:" + "a" * 64
    other = "sha256:" + "e" * 64
    profiles = {agent: {"holochain_agent_pubkey": "A"}, other: {"holochain_agent_pubkey": "B"}}
    records = [{"holochain_agent_pubkey": "B", "contribution": {
        "agent_id": other, "contribution_id": "sha256:" + digit * 64}} for digit in "12"]
    client = SimpleNamespace(list_contributions=lambda parent: records, call=lambda *args, **kwargs: [])
    worker = SimpleNamespace(policy=SimpleNamespace(rounds=policy), agent=agent, identity=key, members=set(profiles),
                             transfer_errors={}, _status=lambda *args, **kwargs: None)
    root = tmp_path / "round"
    root.mkdir()
    select_round(worker, client, tmp_path, root, {"model_id": parent}, profiles)
    audit = json.loads((root / "evaluations.json").read_text())
    assert len(audit["entries"]) == 2
    assert all(r["status"] == "rejected" and "multiple" in r["reason"] for r in audit["entries"].values())
    # Disappearing DHT rows cannot restore an ambiguous identity's eligibility.
    records.pop()
    select_round(worker, client, tmp_path, root, {"model_id": parent}, profiles)
    assert all(r["status"] == "rejected" for r in json.loads((root / "evaluations.json").read_text())["entries"].values())
    ballot = {"inventory": {"accepted": {}, "parent": parent, "policy": policy.export()}}
    signing_record(key, parent, "inventory", ballot)
    records.append({"holochain_agent_pubkey": "A", "contribution": {"agent_id": agent, "contribution_id": parent}})
    select_round(worker, client, tmp_path, root, {"model_id": parent}, profiles)
    assert json.loads((root / "evaluations.json").read_text())["entries"][parent]["reason"] == "arrived after local round close"
    # Both registry and weight-cache loss leave the key-adjacent signing decision intact.
    assert signing_record(key, parent, "inventory") == ballot
    with pytest.raises(ValueError, match="different inventory"):
        signing_record(key, parent, "inventory", {"different": True})
    assert not read_inventories([{"author": "B", "envelope_json": json.dumps(ballot)}],
                                parent, profiles, set(profiles), policy)


def test_split_inventories_reconcile_without_admitting_late_updates(tmp_path):
    from velveteen.rounds import DOMAIN, RECONCILE_DOMAIN, _reconcile
    from velveteen.identity import public_key_bytes

    keys = [tmp_path / label for label in ("first", "second", "third", "late")]
    agents = [create_identity(k)["agent_id"] for k in keys]
    members = set(agents[:2])
    profiles = {agent: {"holochain_agent_pubkey": agent} for agent in agents}
    ids = ["sha256:" + digit * 64 for digit in "1234"]
    offers = dict(zip(agents, ids))
    original = {agents[0]: {a: offers[a] for a in (agents[0], agents[2])},
                agents[1]: {a: offers[a] for a in (agents[1], agents[2])}}
    policy = RoundPolicy()
    parent = "sha256:" + "a" * 64
    rows = []
    for i, key in enumerate(keys[:2]):
        body = {"parent": parent, "policy": policy.export(), "accepted": offers}
        private = load_identity(key)
        envelope = {"reconciliation": body, "public_key": public_key_bytes(private).hex(),
                    "signature": private.sign(RECONCILE_DOMAIN + canonical_json(body)).hex()}
        rows.append({"author": agents[i], "envelope_json": json.dumps(envelope)})
    worker = SimpleNamespace(policy=SimpleNamespace(rounds=policy), agent=agents[0], identity=keys[0],
                             members=members, _status=lambda *a, **k: None)
    all_votes = _reconcile(worker, None, tmp_path, {"model_id": parent}, profiles, original, rows, {"entries": {}}, {})
    assert all_votes == {a: offers[a] for a in agents[:3]}
    # Phase signatures cannot be substituted for an initial inventory or vice versa.
    spoof = json.loads(rows[1]["envelope_json"])
    spoof["signature"] = load_identity(keys[1]).sign(DOMAIN + canonical_json(spoof["reconciliation"])).hex()
    missing = [rows[0], {"author": agents[1], "envelope_json": json.dumps(spoof)}]
    assert _reconcile(worker, None, tmp_path, {"model_id": parent}, profiles, original, missing, {"entries": {}}, {}) is None


@pytest.mark.parametrize("partial", [False, True])
def test_partial_inventory_overlap_preserves_pinned_policy(tmp_path, partial):
    from velveteen.rounds import DOMAIN, RECONCILE_DOMAIN
    from velveteen.identity import public_key_bytes

    keys = [tmp_path / label for label in ("one", "two", "three")]
    agents = [create_identity(k)["agent_id"] for k in keys]
    profiles = {a: {"holochain_agent_pubkey": a} for a in agents}
    offers = dict(zip(agents, ["sha256:" + digit * 64 for digit in "123"]))
    common = {a: offers[a] for a in agents[:2]}
    policy = RoundPolicy(reconcile_partial=partial)
    parent = "sha256:" + "f" * 64
    rows = []

    def vote(i, phase, domain, accepted):
        private = load_identity(keys[i])
        body = {"parent": parent, "policy": policy.export(), "accepted": accepted}
        envelope = {phase: body, "public_key": public_key_bytes(private).hex(),
                    "signature": private.sign(domain + canonical_json(body)).hex()}
        rows.append({"author": agents[i], "envelope_json": json.dumps(envelope)})

    vote(0, "inventory", DOMAIN, common)
    vote(1, "inventory", DOMAIN, offers)
    worker = SimpleNamespace(policy=SimpleNamespace(rounds=policy), agent=agents[0], identity=keys[0],
                             members=set(agents[:2]), transfer_errors={}, _status=lambda *a, **k: None)
    client = SimpleNamespace(list_contributions=lambda parent: [], call=lambda *args, **kwargs: rows)
    root = tmp_path / "round"
    root.mkdir()
    def select():
        return select_round(worker, client, tmp_path, root, {"model_id": parent}, profiles)

    if not partial:
        assert select() == common
        assert "reconcile_partial" not in policy.export()
        return
    assert select() is None
    assert select() is None  # Another poll while one announcement is missing.
    assert "unavailable" in json.loads((root / "evaluations.json").read_text())["entries"][offers[agents[2]]]["reason"]
    vote(0, "reconciliation", RECONCILE_DOMAIN, offers)
    assert select() is None
    vote(1, "reconciliation", RECONCILE_DOMAIN, offers)
    assert select() == offers
