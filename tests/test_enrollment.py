"""Protocol tests use disposable keys and synthetic history, never private evaluation."""
from concurrent.futures import ThreadPoolExecutor
import json
from threading import Event

import pytest

from test_continuous_education import lab
from velveteen import enrollment as en, education as ed
from velveteen.catalog import SPLITS
from velveteen.dataset import PreparedDataset, canonical_json
from velveteen.generations import sign_approval, ActiveModelRegistry
from velveteen.identity import create_identity
from velveteen.synchronization import SyncPolicy, IDENTITY_FIELDS, DYNAMIC_POLICY, _model_id


def transitioned(lab, root, active=None, quota=64):
    active = active or lab.active
    issuer = root/"issuer"
    registrar = create_identity(issuer)["agent_id"]
    body = en.proposal(lab.policy, active, [registrar], duration=4, quota=quota)
    proofs = [en.endorse(lab.policy, active, body, key) for key in lab.keys[:2]]
    return en.upgrade(lab.policy, body, proofs), issuer


def certificate(policy, parent, keys, leases):
    ids = {agent: en.digest([parent["model_id"], agent]) for agent in sorted(leases)}
    m = {k: parent[k] for k in IDENTITY_FIELDS}
    m.update(parent_model_id=parent["model_id"], generation=parent["generation"]+1,
             policy=DYNAMIC_POLICY, round_policy=policy.rounds.export(),
             evaluation_dataset_ids=list(policy.evaluation_datasets), aggregation="uniform-mean-model-delta-v1",
             contributors=[{"agent_id": a, "contribution_id": c} for a,c in ids.items()])
    m["model_id"] = _model_id(m)
    m["education"] = ed.advance(policy.education, parent, dict.fromkeys(ids, 8), [0,0], [0,0], leases=leases)
    fixture = [{"dataset_id": d, "parent_loss": 2., "candidate_loss": 1.} for d in policy.evaluation_datasets]
    approvals = [sign_approval(m, key, fixture, {cid: fixture for cid in ids.values()}) for key in keys[:2]]
    return {"manifest": m, "approvals": approvals}


def test_dual_authorization_and_immutable_decisions(lab, tmp_path):
    policy, issuer = transitioned(lab, tmp_path)
    assert policy.export()["schema"] == 4 and SyncPolicy.parse(policy.export()) == policy
    p = policy.education
    for changes in ({"catalog": en.digest("other")}, {"issuers": [lab.agents[2]]},
                    {"endorsements": [p["endorsements"][0]]*2}, {"epoch_length": True},
                    {"validators": sorted(lab.agents[2:])}, {"anchor": en.digest("fork")}):
        with pytest.raises(ValueError):
            SyncPolicy.parse({**policy.export(), "education_policy": {**p, **changes}})
    other = en.proposal(lab.policy, lab.active, [lab.agents[2]])
    for key in (lab.keys[0], lab.keys[2]):
        with pytest.raises(ValueError):
            en.endorse(lab.policy, lab.active, other, key)
    with pytest.raises(ValueError):
        en.request(p, issuer, 0)
    with pytest.raises(ValueError):
        en.verify(p, lab.agents[2], 0, "validator")


def test_concurrent_enrollment_renewal_quota_and_revocation(lab, tmp_path):
    policy, issuer = transitioned(lab, tmp_path, quota=12)
    p = policy.education
    keys = [tmp_path/f"new-{i}" for i in range(13)]
    agents = [create_identity(k)["agent_id"] for k in keys]
    applications = [en.request(p, k, 0) for k in keys]
    with ThreadPoolExecutor(max_workers=4) as pool:
        proofs = list(pool.map(lambda req: en.authorize(p, issuer, 0, req), applications[:12]*2))
    assert proofs[:12] == proofs[12:] and len(set(proofs)) == 12
    for agent, proof in zip(agents[:12], proofs[:12], strict=True):
        en.verify(p, agent, 3, proof)
        assert agent not in policy.members
    with pytest.raises(ValueError, match="capacity"):
        en.authorize(p, issuer, 0, applications[-1])
    with pytest.raises(ValueError):
        en.authorize(p, keys[0], 0, applications[0])
    with pytest.raises(ValueError):
        en.authorize(p, issuer, 0, {**applications[1], "signature": applications[0]["signature"]})
    for agent, generation in ((agents[1], 0), (agents[0], 4)):
        with pytest.raises(ValueError):
            en.verify(p, agent, generation, proofs[0])
    with pytest.raises(ValueError, match="stale"):
        en.authorize(p, issuer, 4, applications[0])
    receipt = en.authorize(p, issuer, 2, agents[0], revoke=True)
    assert en.signer(receipt["signature"], "velveteen-stop-renewal-v1", receipt["body"]) == p["issuers"][0]
    en.verify(p, agents[0], 3, proofs[0])
    with pytest.raises(ValueError, match="revoked"):
        en.authorize(p, issuer, 4, en.request(p, keys[0], 4))
    renewed = en.authorize(p, issuer, 4, en.request(p, keys[1], 4))
    en.verify(p, agents[1], 4, renewed)


def test_late_install_across_signed_transition_and_rollback(lab, tmp_path):
    old = lab.policy
    history = [certificate(old, old.seed, lab.keys, dict.fromkeys(old.members, "validator"))]
    anchor = old.verify_chain(history)
    policy, issuer = transitioned(lab, tmp_path, anchor)
    assert policy.verify_chain(history) == anchor
    agent = create_identity(tmp_path/"late")["agent_id"]
    proof = en.authorize(policy.education, issuer, 1, en.request(policy.education, tmp_path/"late", 1))
    row = certificate(policy, anchor, lab.keys, {agent: proof, lab.agents[0]: "validator"})
    history.append(row)
    receiver = ActiveModelRegistry(tmp_path/"receiver.json")
    active = receiver.install_verified(lab.seed, policy, history, None)
    assert active["generation"] == 2 and active["education"]["tokens"] == 4096
    assert "run" not in receiver.read()["history"][0]["model"]
    assert policy.verify_chain(history)["education"] == active["education"]
    assert SyncPolicy.from_registry(receiver.read()) == policy
    with pytest.raises(ValueError):
        old.verify_chain(history)
    row["manifest"]["education"]["leases"][agent] = "validator"
    with pytest.raises(ValueError):
        policy.verify_chain(history)
    assert old.verify_chain(history[:1]) == anchor


def test_reproducible_assignment_and_bounded_streams(lab, tmp_path):
    policy, issuer = transitioned(lab, tmp_path)
    p = policy.education
    first = {}
    for i in range(32):
        key = tmp_path/f"key-new-{i}"
        agent = create_identity(key)["agent_id"]
        proof = en.authorize(p, issuer, 0, en.request(p, key, 0))
        plan = ed.assignment(p, lab.active, agent, 8, 2, lease=proof)
        first.setdefault(plan["reader"], plan)
    assert set(first) == set(SPLITS)
    for k, plan in first.items():
        assert plan == ed.assignment(p, lab.active, plan["agent"], 8, 2, lease=plan["lease"])
        book = PreparedDataset(lab.book.train_documents, lab.book.validation_documents, {"dataset_id": SPLITS[k]})
        data, _, seen, _ = ed.make_lesson(p, lab.active, plan, book, lab.tokenizer, Event())
        assert any(tag.startswith("book/") for tag in seen)
        info = data.manifest
        signed = {"training_config": {"steps": 8, "batch_size": 2, "learning_rate": 5e-5,
                  "grad_clip": 0.5, "gradient_accumulation": 1}, "agent_id": plan["agent"],
                  "training_tokens": 2048, "local_steps": 8, "dataset_source": info["source"],
                  "dataset_license": info["license"], "dataset_manifest_hash": data.manifest_hash,
                  "dataset_id": info["dataset_id"]}
        assert ed.verify_assignment(p, lab.active, signed) == 16
        with pytest.raises(ValueError):
            ed.verify_assignment(p, {**lab.active, "generation": 1, "model_id": en.digest("new")}, signed)
        with pytest.raises(ValueError):
            ed.verify_assignment(p, lab.active, {**signed, "dataset_source": "changed"})
    leases = {plan["agent"]: plan["lease"] for plan in first.values()}
    row = certificate(policy, policy.seed, lab.keys, leases)
    assert len(canonical_json({"manifest": row["manifest"], "approval": row["approvals"][0]})) < 16384
    assert len(policy.verify_chain([row])["education"]["cursors"]) <= 3


def test_operator_upgrade_and_lease_commands(lab, tmp_path, monkeypatch):
    from scripts import enroll
    from velveteen import coordination as hc
    from velveteen.peer_transport import _peer_profile

    issuer = tmp_path/"registrar"
    registrar = create_identity(issuer)["agent_id"]
    keys = [*lab.keys, issuer]
    profiles = [{"profile": _peer_profile(identity_path=k, holochain_agent_pubkey=k.name),
                 "holochain_agent_pubkey": k.name} for k in keys]
    index = {}

    class Client:
        def __init__(self, path):
            self.author = path.name

        def local_agent_pubkey(self):
            return self.author

        def call(self, operation, **payload):
            if operation == "profiles-by-id":
                return [p for p in profiles if p["profile"]["agent_id"] in payload["agent_ids"]]
            if operation == "list-generation-votes":
                return index.get(payload["parent_model_id"], [])
            assert operation == "publish-generation-vote"
            vote = payload["vote"]
            index.setdefault(vote["parent_model_id"], []).append({"author": self.author, **vote})

    monkeypatch.setattr(enroll, "connection", lambda args: Client(args.token))

    def operate(*args):
        return enroll.run(enroll.parser().parse_args(list(map(str, args))))

    registry = lab.registry.path
    snapshot = registry.read_bytes()
    proposal = tmp_path/"change.json"
    proposal.write_text(json.dumps(operate("propose", "--registry", registry, "--issuer", registrar)))
    approved = operate("inspect", "--proposal", proposal)["digest"]
    pin = operate("pin", "--registry", registry)["trust_pin"]
    common = ["--registry", registry, "--proposal", proposal, "--digest", approved]
    policy = tmp_path/"approved.json"
    discover = ["discover", "--token", issuer, "--pin", pin, "--output", policy]
    for i, key in enumerate(lab.keys[:2]):
        assert operate("endorse", *common, "--key", key, "--token", key)["posted"]
        assert not operate("endorse", *common, "--key", key, "--token", key)["posted"]
        if not i:
            with pytest.raises(ValueError, match="not yet visible"):
                operate(*discover)
    assert operate(*discover)["authorized_by"] == sorted(lab.agents[:2])
    staged = tmp_path/"staged.json"
    assert not operate("stage", "--registry", registry, "--policy", policy, "--destination", staged)["consent"]
    assert ActiveModelRegistry(staged).read()["active"] == lab.active
    assert registry.read_bytes() == snapshot
    with pytest.raises(FileExistsError):
        operate("stage", "--registry", registry, "--policy", policy, "--destination", staged)
    args = ["--policy", policy, "--generation", 0]
    user, key = lab.agents[2], lab.keys[2]
    with pytest.raises(ValueError, match="binding"):
        operate("request", *args, "--key", key, "--token", issuer)
    operate("request", *args, "--key", key, "--token", key)
    auth = ["--key", issuer, "--token", issuer]
    shard = int(user[7], 16)
    box = hc.application_topic(SyncPolicy.read(policy).education, 0, registrar, shard)
    index[box][0]["author"] = "impostor"
    with pytest.raises(ValueError, match="author-bound"):
        operate("grant", *args, *auth, "--agent", user)
    index[box][0]["author"] = key.name
    assert operate("pending", *args, *auth, "--shard", shard)["requests"] == [user]
    operate("grant", *args, *auth, "--agent", user)
    assert operate("verify", *args, "--agent", user, "--token", key)["role"] == "contributor"
    operate("revoke", *args, *auth, "--agent", user)
    assert operate("verify", *args, "--agent", user, "--token", key)["nonrenewal_recorded_in_epoch"] == 0
    with pytest.raises(ValueError):
        operate("verify", *args, "--agent", lab.agents[3], "--token", key)
    index[box] *= 128
    with pytest.raises(ValueError, match="saturated"):
        operate("pending", *args, *auth, "--shard", shard)


def test_incremental_poll_checks_tip_and_rotating_old_conflicts(lab, tmp_path):
    from velveteen.synchronization import LineagePoll
    from test_checkpoint_sync import Votes
    policy, _ = transitioned(lab, tmp_path)
    chain, votes, parent = [], Votes(), policy.seed
    for _ in range(50):
        row = certificate(policy, parent, lab.keys, dict.fromkeys(policy.members, "validator"))
        chain.append(row)
        votes.add(**row)
        parent = row["manifest"]
    poll = LineagePoll(policy)
    assert poll.discover(votes, chain) == chain
    other = {**chain[0]["manifest"], "weight_hash": en.digest("conflicting weights")}
    other["model_id"] = _model_id(other)
    alt = [sign_approval(other, k, v["losses"], v["individual"]) for k,v in zip(lab.keys[:2], chain[0]["approvals"])]
    votes.add(other, alt)
    with pytest.raises(ValueError, match="conflicting"):
        poll.discover(votes, chain)
    chain[20]["manifest"]["education"]["tokens"] += 1
    with pytest.raises(ValueError, match="progression"):
        poll.discover(votes, chain)


def test_rotating_bounded_provider_samples(lab, tmp_path):
    from velveteen.checkpoint_sync import CheckpointSync
    policy, _ = transitioned(lab, tmp_path)
    service = CheckpointSync(lab.registry, policy, tmp_path/"cache")
    offers = {a: {"holochain_agent_pubkey": a} for a in list(policy.members) + [en.digest(i) for i in range(200)]}
    service.update_peers(offers, "self")
    old = set(service.providers)
    service.update_peers(offers, "self")
    assert set(policy.members) <= old & set(service.providers)
    assert len(service.providers) == len(old) == 16 and old != set(service.providers)


def test_private_adaptive_allocation_preserves_interrupted_size(tmp_path):
    from velveteen.learning import workload_steps
    slow, fast = tmp_path/"slow", tmp_path/"fast"
    slow.mkdir()
    fast.mkdir()
    measurement = tmp_path/"capacity.json"
    measurement.write_text(json.dumps({"seconds_per_step": 5}))
    assert workload_steps(tmp_path, slow, 12, 15) == 3
    measurement.write_text(json.dumps({"seconds_per_step": .2}))
    assert workload_steps(tmp_path, slow, 12, 15) == 3
    assert workload_steps(tmp_path, fast, 12, 15) == 12
    with pytest.raises(ValueError):
        workload_steps(tmp_path, slow, 2, 15)


def test_rolling_rate_has_no_epoch_population_ceiling(lab, tmp_path, monkeypatch):
    issuer = tmp_path/"rate-issuer"
    registrar = create_identity(issuer)["agent_id"]
    body = en.proposal(lab.policy, lab.active, [registrar], quota=1, rate_seconds=60)
    p = en.upgrade(lab.policy, body, [en.endorse(lab.policy, lab.active, body, k) for k in lab.keys[:2]]).education
    now = [1000.]
    monkeypatch.setattr(en.time, "time", lambda: now[0])
    first, second = [en.request(p, k, 0) for k in lab.keys[2:]]
    proof = en.authorize(p, issuer, 0, first)
    assert en.authorize(p, issuer, 0, first) == proof
    with pytest.raises(ValueError, match="rate capacity"):
        en.authorize(p, issuer, 0, second)
    now[0] += 61
    other = en.authorize(p, issuer, 0, second)
    en.verify(p, lab.agents[2], 0, proof)
    en.verify(p, lab.agents[3], 0, other)


def test_local_dashboard_scope_and_current_lane_coverage(lab, tmp_path):
    from types import SimpleNamespace
    from velveteen.learning import Learning
    from velveteen.peer_transport import _write_network_status
    from velveteen.server import LocalRequestHandler

    policy, _ = transitioned(lab, tmp_path)
    root = tmp_path/"lessons"
    agent = lab.agents[0]
    lane = ed.lane(policy.education, lab.active, agent)
    for i, current in enumerate((lane, (lane+1) % 24)):
        directory = root/str(i)
        directory.mkdir(parents=True)
        (directory/"lesson.json").write_text(json.dumps({"stage": 0, "processed": 128, "complete": True,
            "lane": current, "reader": list(SPLITS)[current//8], "seen": [i], "available": 8+i}))
    worker = SimpleNamespace(education=policy.education, root=root, agent=agent, validator=True,
                             cache=tmp_path/"cache", stats={}, lease_epoch=None, steps=4, batch=2)
    Learning._education_stats(worker, {"active": lab.active, "history": []})
    assert worker.stats["coverage"] == [1,8] and worker.stats["processed"] == 256
    assert worker.stats["stream"] == lane and worker.stats["authorization"] == "Validator"
    path = tmp_path/"local-network.json"
    _write_network_status(path, checkpoint_id=None, connected_nodes=6, poll_interval=15,
                          sampled_peers=16, known_profiles=120)
    handler = object.__new__(LocalRequestHandler)
    handler.server = SimpleNamespace(network_status_file=path, model_registry=None)
    local = handler._network_status()
    assert (local["known_profiles"], local["sampled_peers"], local["connected_nodes"]) == (120, 16, 6)


def test_schema4_falls_back_after_timeout_and_corrupt_chunk(lab, tmp_path, monkeypatch):
    from base64 import b64encode
    from test_checkpoint_sync import Votes
    from velveteen.checkpoint_sync import CHUNK_BYTES, CheckpointSync

    policy, _ = transitioned(lab, tmp_path)
    votes = Votes()
    row = certificate(policy, policy.seed, lab.keys, dict.fromkeys(policy.members, "validator"))
    votes.add(**row)
    tip = policy.verify_chain([row])
    publisher = CheckpointSync(lab.registry, policy, tmp_path/"source-cache")
    publisher._advertise(lab.seed, tip)
    files = publisher.served[tip["model_id"]]
    registry = ActiveModelRegistry(tmp_path/"received.json")
    receiver = CheckpointSync(registry, policy, tmp_path/"receiver-cache", provide=False)
    receiver.providers = {name: {"holochain_agent_pubkey": name} for name in ("lost", "corrupt", "healthy")}
    chunks = []

    def pull(client, peer, model_id, kind, payload=""):
        assert not registry.path.exists()
        assert model_id == tip["model_id"]
        if kind == "inventory":
            return json.dumps(files["inventory"])
        name, index = json.loads(payload)
        chunks.append((peer, name, index))
        if peer == "lost" and len(chunks) > 1:
            raise TimeoutError("provider left after the first chunk")
        if peer == "corrupt":
            return b64encode(b"damaged").decode()
        raw = files["paths"][name].read_bytes()
        return b64encode(raw[index*CHUNK_BYTES:(index+1)*CHUNK_BYTES]).decode()

    monkeypatch.setattr(receiver, "_pull", pull)
    result = receiver.tick(votes)
    assert result["model_id"] == tip["model_id"] and result["education"] == tip["education"]
    assert [entry[0] for entry in chunks[:4]] == ["lost", "lost", "corrupt", "healthy"]
    assert len({entry[1:] for entry in chunks[1:4]}) == 1
    assert sum(entry[1:] == chunks[0][1:] for entry in chunks) == 1
    assert not list(receiver.directory.glob(".partial-*"))


def test_keyed_profiles_page_requests_and_fail_closed_on_mixed_bindings(tmp_path):
    from velveteen import coordination as hc
    from velveteen.peer_transport import _peer_profile

    keys = [tmp_path/f"binding-{i}" for i in range(33)]
    ids = [create_identity(key)["agent_id"] for key in keys]

    def profile(key, author):
        return {"holochain_agent_pubkey": author,
                "profile": _peer_profile(identity_path=key, holochain_agent_pubkey=author)}

    index = {agent: [profile(key, key.name)] for key, agent in zip(keys, ids, strict=True)}
    index[ids[0]].append(profile(keys[0], "conflicting-author"))
    index[ids[1]] = []
    calls = []

    class Client:
        def call(self, operation, *, agent_ids):
            assert operation == "profiles-by-id"
            calls.append(agent_ids)
            return [record for agent in agent_ids for record in index[agent]]

    assert set(hc.profiles_by_id(Client(), ids + ids)) == set(ids[2:])
    assert [len(batch) for batch in calls] == [16,16,1]
    assert hc.profiles_by_id(Client(), []) == {}

    class Renewed(Client):
        def call(self, operation, *, agent_ids):
            records = super().call(operation, agent_ids=agent_ids)
            if len(records) * 65 > 1024:
                raise RuntimeError("Error: Profile lookup batch saturated")
            return records * 65

    calls.clear()
    assert set(hc.profiles_by_id(Renewed(), ids)) == set(ids[2:])
    assert len(calls) > 3 and all(1 <= len(batch) <= 16 for batch in calls)
    index[ids[4]] *= 16
    with pytest.raises(ValueError, match="saturated individual"):
        hc.profiles_by_id(Renewed(), ids)
    index[ids[3]] = index[ids[2]]
    with pytest.raises(ValueError, match="unexpected"):
        hc.profiles_by_id(Client(), [ids[3]])
    index[ids[3]] *= 1025
    with pytest.raises(ValueError, match="saturated"):
        hc.profiles_by_id(Client(), [ids[3]])
    with pytest.raises(ValueError, match="saturated"):
        hc.profiles_by_id(Client(), [en.digest(i) for i in range(128)])
