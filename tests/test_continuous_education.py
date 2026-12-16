"""Synthetic fixtures exercise policy, control and recovery, never language quality."""
from __future__ import annotations

import json
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from velveteen import education as ed
from velveteen.checkpoint import save_checkpoint
from velveteen.config import ModelConfig, TrainingConfig
from velveteen.dataset import PreparedDataset, sha256_bytes
from velveteen.federation import create_contribution
from velveteen.generations import ActiveModelRegistry, sign_approval, signing_record
from velveteen.holochain_bridge import HolochainClient
from velveteen.identity import create_identity
from velveteen.learning import Learning
from velveteen.learning_control import LearningControl, exclusive, read
from velveteen.model import VelveteenLM
from velveteen.peer_transport import _bundle_manifest, _contribution_record
from velveteen.synchronization import DYNAMIC_POLICY, IDENTITY_FIELDS, RoundPolicy, SyncPolicy, _model_id
from velveteen.tokenizer import ByteBPETokenizer


@pytest.fixture()
def lab(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    keys = [tmp_path / f"key-{i}" for i in range(4)]
    agents = [create_identity(key)["agent_id"] for key in keys]
    tokenizer = ByteBPETokenizer.train(["Harbour tales"], vocab_size=280, chat_format=True)
    config = ModelConfig(vocab_size=tokenizer.vocab_size, context_length=128, d_model=16, n_layers=1,
                         n_heads=2, dropout=0.1)
    seed = tmp_path / "seed"
    tokenizer.save(seed / "tokenizer.json")
    model = VelveteenLM(config)
    ids = ["sha256:" + i*64 for i in "12"]
    save_checkpoint(seed, model, torch.optim.AdamW(model.parameters()), torch.Generator(), 0, config, {},
                    tokenizer.tokenizer_id, ids[0], ids[0], {}, [])
    registry = ActiveModelRegistry(tmp_path / "active.json")
    active = registry.initialize(seed, set(agents[:2]), ids, round_policy=RoundPolicy(),
                                 education_policy=ed.policy_for(agents))["active"]
    policy = SyncPolicy.from_registry(registry.read())
    book = PreparedDataset([f"Story {n}. " + "A ship sails. "*10 for n in range(48)],
                           ["The gulls return to the port. "*20], {"dataset_id": ed.ALICE})
    return SimpleNamespace(**locals())


def lesson(lab, agent, steps=4):
    plan = ed.assignment(lab.policy.education, lab.active, agent, steps, 2)
    return ed.make_lesson(lab.policy.education, lab.active, plan, lab.book, lab.tokenizer, Event())


def test_approved_catalog_and_shard_boundaries(lab, tmp_path):
    policy = lab.policy
    assert policy.export()["schema"] == 3 and SyncPolicy.parse(policy.export()) == policy
    for changes in ({"roster": lab.agents[2:]}, {"catalog": "fake"}, {"retention_tolerance": .2}):
        with pytest.raises(ValueError):
            SyncPolicy.parse({**policy.export(), "education_policy": {**policy.education, **changes}})
    assert len(ed.CATALOG["lessons"]) == 7
    a, b = lab.agents[:2]
    first = lesson(lab, a)
    assert set(first[0].train_documents).isdisjoint(lesson(lab, b)[0].train_documents)
    assert torch.equal(first[1][0], lesson(lab, a)[1][0])
    assert first[1][2].any() and not first[1][2].all()
    assert ed.measure(lab.model, lab.tokenizer, 6) == [0] * 14
    with pytest.raises(ValueError, match="not enrolled"):
        ed.assignment(policy.education, lab.active, "unknown", 1, 1)
    with pytest.raises(ValueError, match="download limit"):
        ed.acquire(tmp_path/"bounded", 0, Event(), 256*1024)
    for stage in range(1, 7):
        lab.active["education"] = {"stage": stage, "cursors": {}}
        seen = lesson(lab, a, 60)[2]
        assert any(tag.startswith(f"{stage}/") for tag in seen)
        assert any(tag.split("/")[0].isdigit() and int(tag.split("/")[0]) < stage for tag in seen)


def test_promotion_requires_gain_and_retention(lab):
    policy = lab.policy.education
    windows = {agent: 10 for agent in lab.agents[:2]}
    unchanged = ed.advance(policy, lab.active, windows, [4,4], [4,4])
    assert unchanged["stage"] == 0 and unchanged["tokens"] == 20*128
    assert ed.advance(policy, lab.active, windows, [0,0], [5,3])["stage"] == 0
    promoted = ed.advance(policy, lab.active, windows, [3,4], [4,4])
    assert promoted["stage"] == 1 and not promoted["cursors"]
    parent = {**lab.active, "education": promoted}
    with pytest.raises(ValueError, match="retention"):
        ed.advance(policy, parent, windows, [4,4,0,0], [3,4,5,5])
    with pytest.raises(ValueError, match="baseline"):
        ed.advance(policy, parent, windows, [0,0,0,0], [5,5,5,5])


@pytest.mark.parametrize("phase", ["preparing", "training", "publishing", "collecting", "cooldown",
                                    "waiting_for_validators", "reconnecting", "downloading", "evaluating"])
def test_stop_survives_each_phase_and_restart(lab, phase):
    control = LearningControl(lab.registry.path)
    agent = lab.agents[2]
    with exclusive(control.owner):
        with pytest.raises(BlockingIOError), exclusive(control.owner):
            pytest.fail("duplicate owner")
        control.bind(agent, lab.policy)
        assert control.is_set() and control.job()["phase"] == "stopped"
        job = control.set(True, agent)
        with pytest.raises(ValueError):
            control.set(True, agent)
        control.status_file.write_text(json.dumps({"session": job["id"], "status": phase, "at": 1}))
        if phase == "downloading":
            lab.registry.path.with_suffix(".sync-status.json").write_text(json.dumps({"status": phase, "at": 2}))
        assert control.job()["phase"] == ("awaiting_synchronization" if phase == "downloading" else phase)
        assert control.job()["enabled"]
        with exclusive(control.work):
            assert control.set(False, agent, job["id"])["phase"] == "stopping"
            assert control.is_set()
    restored = LearningControl(lab.registry.path)
    assert not restored.job()["enabled"]
    with exclusive(restored.owner):
        restored.bind(agent, lab.policy)
        assert restored.job()["phase"] == "stopped"
        new = restored.set(True, agent)
        with pytest.raises(ValueError, match="session"):
            restored.set(False, agent, job["id"])
    assert restored.job()["phase"] == "offline" and restored.job()["enabled"]
    with exclusive(restored.owner):
        restored.bind(agent, lab.policy)
        assert restored.job()["id"] == new["id"] and restored.job()["enabled"]
    assert restored.set(False, agent, new["id"])["phase"] == "stopped"


def test_real_step_stop_resume_and_publication_guard(lab, tmp_path, monkeypatch):
    agent = lab.agents[2]
    evaluation = [PreparedDataset([], [], {"dataset_id": i}) for i in lab.ids]
    monkeypatch.setattr("velveteen.learning.load_prepared_dataset", lambda i: evaluation[i])
    monkeypatch.setattr(ed, "acquire", lambda *args: lab.book)
    monkeypatch.setattr("velveteen.resources.temperature", lambda: None)
    root = tmp_path/"rounds"
    def worker():
        return Learning(lab.registry.path, lab.keys[2], None, [0,1], root, 4, 1, 0, 15,
                        sync_policy=lab.policy, education_cache=tmp_path/"cache", memory_mib=8192)
    client = SimpleNamespace(local_agent_pubkey=lambda: "peer", list_contributions=lambda parent: [],
                             call=lambda *args, **kwargs: [])
    w = worker()
    control = w.control
    assert w.rounds == 0
    shared = tmp_path/"shared"
    directory = root/lab.active["model_id"][7:]
    with exclusive(control.owner):
        control.bind(agent, lab.policy)
        w.tick(client, shared)
        assert not directory.exists()
        job = control.set(True, agent)
        w.connected_validators = 0
        w.tick(client, shared)
        assert control.job()["phase"] == "waiting_for_validators" and not directory.exists()
        w.connected_validators = 2
        original = torch.optim.AdamW.step
        def stop_after_step(*args, **kwargs):
            result = original(*args, **kwargs)
            assert control.set(False, agent, job["id"])["phase"] == "stopping"
            return result
        with patch.object(torch.optim.AdamW, "step", stop_after_step):
            w.tick(client, shared)
        assert read(directory/"resume"/"latest.json")["step"] == 1
        assert not (directory/"local-update").exists()
        worker().tick(client, shared)
        assert read(directory/"lesson.json")["processed"] == 256
        session = control.set(True, agent)
        with patch("velveteen.federation.evaluate_local_delta", return_value=[]):
            def intercept(**kwargs):
                control.set(False, agent, session["id"])
                assert kwargs["cancel"].is_set()
                raise InterruptedError
            with patch("velveteen.learning.publish_contribution_bundle", side_effect=intercept):
                worker().tick(client, shared)
        assert control.job()["phase"] == "stopped" and not (directory/"published").exists()
        assert read(directory/"lesson.json")["processed"] == 1024
        saved = signing_record(lab.keys[2], lab.active["model_id"], "submission")
        assert saved and not lab.registry.read()["history"]
        assert control.job()["stats"]["incorporated"] == 0
        with patch("velveteen.learning.publish_contribution_bundle") as send:
            worker().tick(client, shared)
            send.assert_not_called()
            control.set(True, agent)
            worker().tick(client, shared)
            worker().tick(client, shared)
            send.assert_called_once()
    signed = _bundle_manifest(directory/"local-update", verify_delta=True)
    assert saved == signed["contribution_id"]
    assert ed.verify_assignment(lab.policy.education, lab.active, signed) == 8
    with pytest.raises(ValueError, match="assignment"):
        ed.verify_assignment(lab.policy.education, lab.active, {**signed,"dataset_id": lab.ids[0]})
    config = TrainingConfig(**signed["training_config"])
    create_contribution(base_run=lab.seed, dataset_dir=tmp_path, agent_name="educational fixture", identity_path=lab.keys[2],
                        output_dir=tmp_path/"reference", network_parent_id=lab.active["model_id"],
                        training_config=config, lesson=lesson(lab, agent))
    assert _bundle_manifest(tmp_path/"reference", verify_delta=True)["delta_sha256"] == signed["delta_sha256"]
    dht = Mock()
    dht.list_datasets.return_value = []
    cancelled = Event()
    cancelled.set()
    with pytest.raises(InterruptedError):
        _contribution_record(dht, signed, cancelled)
    dht.publish_dataset.assert_not_called()


def test_v100_inherits_signed_progress_without_training_old_generations(lab, tmp_path):
    policy = lab.policy
    history = []
    parent = policy.seed
    for generation in range(1,101):
        ids = {agent: "sha256:" + sha256_bytes(f"fixture-{generation}-{agent}".encode())
               for agent in sorted(policy.members)}
        manifest = {key: parent[key] for key in IDENTITY_FIELDS}
        manifest.update(parent_model_id=parent["model_id"], generation=generation, policy=DYNAMIC_POLICY,
                        round_policy=policy.rounds.export(), evaluation_dataset_ids=lab.ids,
                        aggregation="uniform-mean-model-delta-v1",
                        contributors=[{"agent_id": a, "contribution_id": c} for a,c in ids.items()])
        manifest["model_id"] = _model_id(manifest)
        manifest["education"] = ed.advance(policy.education, parent, {a: 40 for a in ids}, [0,0], [0,0])
        fixture = [{"dataset_id": d, "parent_loss": 2., "candidate_loss": 1.} for d in lab.ids]
        approvals = [sign_approval(manifest, key, fixture, {cid: fixture for cid in ids.values()})
                     for key in lab.keys[:2]]
        history.append({"manifest": manifest, "approvals": approvals})
        parent = manifest
    receiver = ActiveModelRegistry(tmp_path/"late.json")
    active = receiver.install_verified(lab.seed, policy, history, None)
    assert active["generation"] == 100 and active["education"]["tokens"] == 1024000
    assert all("run" not in row["model"] for row in receiver.read()["history"][:-1])
    assert ed.dashboard_progress(receiver.read())["milestones"][0]["generation"] == 98
    from velveteen.server import LocalRequestHandler
    handler = LocalRequestHandler.__new__(LocalRequestHandler)
    handler.server = SimpleNamespace(language_progress_dir=None, curriculum_ledger=None,
        curriculum_participant_id=None, network_status_file=tmp_path/"offline.json", model_registry=receiver)
    history_plot = handler._language_progress_data()["education"]
    assert len(history_plot["series"]) == 100 and history_plot["series"][-1] == [100, [1., 1.]]
    assert ed.assignment(policy.education, active, lab.agents[0], 4, 2)["offset"] == 4000
    lab.active = active
    agent = lab.agents[3]
    create_contribution(base_run=lab.seed, dataset_dir=tmp_path, agent_name="educational fixture", identity_path=lab.keys[3],
                        output_dir=tmp_path/"v101", network_parent_id=active["model_id"],
                        training_config=TrainingConfig(steps=4, batch_size=2, learning_rate=5e-5,
                            grad_clip=.5, num_threads=1), lesson=lesson(lab, agent))
    delta = _bundle_manifest(tmp_path/"v101", verify_delta=True)
    assert delta["parent_checkpoint_id"] == active["model_id"]
    assert ed.verify_assignment(policy.education, active, delta) == 8
    history[-1]["manifest"]["education"]["tokens"] += 1
    with pytest.raises(ValueError, match="progression"):
        policy.verify_chain(history)


def test_renewal_is_explicit_local_and_does_not_repeat_writes(tmp_path, monkeypatch):
    token = tmp_path/"session.token"
    token.write_text("test")
    token.chmod(0o600)
    client = HolochainClient(admin_url="ws://127.0.0.1:8001", app_url="ws://127.0.0.1:8002", token_file=token)
    request = Mock(side_effect=RuntimeError("InvalidTokenError"))
    monkeypatch.setattr(client, "_request", request)
    with patch("velveteen.holochain_bridge.issue_app_token") as renew:
        with pytest.raises(RuntimeError):
            client.call("publish-contribution")
        renew.assert_not_called()
        client.configure_education("educational", 512*1024)
        with pytest.raises(RuntimeError, match="renewed"):
            client.call("publish-contribution")
        renew.assert_called_once()
        assert request.call_count == 2
        client.admin_url = "ws://example.invalid:8001"
        with pytest.raises(ValueError, match="local"):
            client.configure_education("educational", 512*1024)

def test_registry_dashboard_http_requires_consent_and_can_stop_offline(lab, tmp_path):
    import threading
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen
    from velveteen.server import ContributionService, LocalHTTPServer

    service = ContributionService(base_run=lab.seed, dataset_dir=None, identity_path=lab.keys[2],
                                  admin_url="ws://127.0.0.1:8001", app_url="ws://127.0.0.1:8002",
                                  token_file=tmp_path/"app.token", role_name="velveteen",
                                  output_dir=tmp_path/"out", shared_dir=tmp_path/"shared",
                                  agent_name="test", steps=1, num_threads=1, model_registry=lab.registry)
    server = LocalHTTPServer(0, None, tmp_path/"network.json", service, lab.registry)
    control = LearningControl(lab.registry.path)
    def request(endpoint, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = Request(f"http://127.0.0.1:{server.server_port}/api/{endpoint}", data=data,
                      headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=15) as result:
            return json.load(result)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with exclusive(control.owner), patch.object(service,"_run") as legacy, patch.object(
                service, "peer_status", return_value={"status":"connected", "agent_id": lab.agents[2]}):
            control.bind(lab.agents[2], lab.policy)
            with pytest.raises(HTTPError) as refused:
                request("training", {"confirm_share":False})
            assert refused.value.code == 400
            with pytest.raises(HTTPError) as bypass:
                request("learning", {"paused":False})
            assert bypass.value.code == 409 and not control.job()["enabled"]
            started = request("training", {"confirm_share":True})
            assert started["managed"] and started["enabled"]
            assert request("training")["job"]["id"] == started["id"]
            with pytest.raises(HTTPError) as duplicate:
                request("training", {"confirm_share":True})
            assert duplicate.value.code == 409
            legacy.assert_not_called()
            sync = lab.registry.path.with_suffix(".sync-status.json")
            sync.write_text(json.dumps({"status":"downloading", "at": 10}))
            assert request("training")["job"]["phase"] == "awaiting_synchronization"
            with patch.object(service, "peer_status", side_effect=AssertionError("stop must not need RPC")):
                assert request("training/stop", {"job_id": started["id"]})["phase"] == "stopped"
            assert request("synchronization", {})["status"] == "synchronization_requested"
            assert request("health")["generation"] == 0
            assert not request("training")["job"]["enabled"]
    finally:
        server.shutdown()
        server.server_close()


def test_rejected_lesson_never_signs_or_publishes(lab, tmp_path, monkeypatch):
    agent = lab.agents[2]
    fixtures = [PreparedDataset([], [], {"dataset_id": i}) for i in lab.ids]
    monkeypatch.setattr("velveteen.learning.load_prepared_dataset", lambda i: fixtures[i])
    monkeypatch.setattr(ed, "acquire", lambda *args: lab.book)
    monkeypatch.setattr("velveteen.resources.temperature", lambda: None)
    root = tmp_path/"rounds"
    w = Learning(lab.registry.path, lab.keys[2], None, [0,1], root, 3, 1, 0, 15, sync_policy=lab.policy,
                 education_cache=tmp_path/"cache", memory_mib=8192)
    client = SimpleNamespace(local_agent_pubkey=lambda: "peer", list_contributions=lambda parent: [])
    with exclusive(w.control.owner), patch("velveteen.learning.publish_contribution_bundle") as send, patch(
            "velveteen.federation.evaluate_local_delta", side_effect=ValueError("holdout regression")) as score:
        w.control.bind(agent, lab.policy)
        w.control.set(True, agent)
        w.tick(client, tmp_path/"shared")
        w.tick(client, tmp_path/"shared")
        assert w.control.job()["phase"] == "ineligible"
        assert not (root/lab.active["model_id"][7:]/"local-update").exists()
        assert not signing_record(lab.keys[2], lab.active["model_id"], "submission")
        score.assert_called_once()
        send.assert_not_called()

def test_pruning_preserves_signed_decisions_and_rollback_payloads(tmp_path):
    root, shared = tmp_path / "rounds", tmp_path / "shared"
    ids = ["sha256:" + sha256_bytes(str(i).encode()) for i in range(25)]
    history = []
    worker = Learning.__new__(Learning)
    worker.root, worker.retention = root, 3
    for i, parent in enumerate(ids[:-1]):
        directory = root / parent[7:]
        for name in ("local-update", "candidate", "resume"):
            target = directory / name
            target.mkdir(parents=True)
            (target / "test-payload").write_bytes(b"fixture")
        (directory / "vote.json").write_text("{}")
        (directory / "lesson.json").write_text("{}")
        model = {"model_id": ids[i+1]}
        history.append({"action": "activate", "model": model, "manifest": {"parent_model_id":parent}})
        worker._prune_rounds({"history": history, "active": model, "previous": history[0]["model"]},shared,None)
        assert len(list(root.glob("*/candidate"))) <= 4
    assert (root / ids[0][7:] / "candidate").is_dir()
    assert (root / ids[-2][7:] / "candidate").is_dir()
    assert len(list(root.glob("*/vote.json"))) == len(history)
    assert len(list(root.glob("*/lesson.json"))) == len(history)


def test_one_verified_shard_cache_per_stage(lab):
    cache = {}
    cancel = Event()
    def sample(stage, offset):
        a = lab.agents[2]
        current = {**lab.active, "education": {"stage": stage, "cursors": {a: offset}}}
        plan = ed.assignment(lab.policy.education, current, a, 2, 1)
        return ed.make_lesson(lab.policy.education, current, plan, lab.book, lab.tokenizer, cancel, cache)
    with patch.object(ed, "_encode_shard", wraps=ed._encode_shard) as encode:
        first, second = sample(0,0), sample(0,2)
        assert encode.call_count == 1 and not torch.equal(first[1][0], second[1][0])
        assert first[1][1][-1,-1] == second[1][0][0,0]
        sample(1,0)
        assert encode.call_count == 2 and len(cache) == 1
        cancel.set()
        with pytest.raises(InterruptedError):
            sample(1,2)
