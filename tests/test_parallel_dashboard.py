"""Loopback views over disposable committee records, without conductor access."""
import json
import threading
import time
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from test_continuous_education import lab
from test_enrollment import transitioned
from velveteen import authority, education, enrollment, scheduling
from velveteen.identity import create_identity
from velveteen.learning_control import LearningControl, exclusive
from velveteen.parallel_reduction import RULES, slot
from velveteen.parallel_registry import ParallelRegistry
from velveteen.server import ContributionService, LocalHTTPServer
from velveteen.synchronization import _model_id


@pytest.fixture()
def committee(lab, tmp_path):
    network, issuer = transitioned(lab, tmp_path)
    reviewers = {}
    for i in range(4):
        path = tmp_path / f"reviewer-{i}"
        reviewers[create_identity(path)["agent_id"]] = path
    charter = authority.proposal(network, lab.active, reviewers, rules=RULES)
    votes = [authority.endorse(network, lab.active, charter, key) for key in lab.keys[:2]]
    registry = ParallelRegistry(tmp_path / "committee.json", network, charter, votes)
    auth, parent = registry.install(lab.seed, [])
    grants = {}
    for key, agent in zip(lab.keys[2:], lab.agents[2:]):
        request = enrollment.request(network.education, key, 0)
        grants[agent] = enrollment.authorize(network.education, issuer, 0, request)
    book = scheduling.schedule(parent["model_id"], 0, dict.fromkeys(grants, 2), start=0, group_size=2)
    summary = scheduling.summarize(book, parent, network.education, grants)
    root = dict(policy=auth.policy, level=0, index=0, summary=summary,
                tensors=enrollment.digest("sum"), inputs=enrollment.digest("inputs"))
    m = {k: parent[k] for k in ("architecture", "tokenizer_id", "version", "weight_hash")}
    m.update(parent_model_id=parent["model_id"], protocol=5, generation=1, policy=auth.policy,
             education=scheduling.advance_summary(parent, network.education, summary, [0, 0], [0, 0]),
             losses=[dict(dataset_id=d, parent_loss=3., candidate_loss=2.9) for d in network.evaluation_datasets],
             root=root)
    m["model_id"] = _model_id(m)

    def certify(kind, position, value):
        digest = enrollment.digest(value)
        votes = [auth.vote(parent, kind, position, digest, reviewers[k])
                 for k in auth.panel(parent, kind, position)[:3]]
        return auth.certify(parent, kind, position, digest, votes)

    record = dict(manifest=m, root_certificate=certify(*slot(0, 0), root), certificate=certify("final", 0, m))
    registry.install(lab.seed, [record])
    return registry


def test_progress_tracks_committee_milestones(committee, monkeypatch):
    state = committee.read()
    monkeypatch.setattr(education, "TARGETS", (100, 100000))
    progress = education.dashboard_progress(state, with_series=True)
    assert progress["protocol"] == 5 and progress["incorporated_total"] == 2
    assert progress["completed_groups"] == 1 and progress["aggregation_level"] == 0
    assert progress["series"] == [[0, [3., 3.]], [1, [2.9, 2.9]]]
    assert progress["milestones"][0]["generation"] == 1 and progress["next_evaluation"] == 100000
    assert progress["losses"] == state["history"][0]["manifest"]["losses"]


@pytest.fixture()
def service(committee, lab, tmp_path):
    return ContributionService(
        base_run=lab.seed, dataset_dir=None, identity_path=lab.keys[2],
        admin_url="ws://127.0.0.1:8001", app_url="ws://127.0.0.1:8002",
        token_file=tmp_path / "app.token", role_name="velveteen",
        output_dir=tmp_path / "out", shared_dir=tmp_path / "shared",
        agent_name="test", steps=1, num_threads=1, model_registry=committee,
    )


def test_committee_status_uses_only_the_bound_profile(service, lab):
    from velveteen.peer_transport import _peer_profile
    agent = lab.agents[2]
    calls = []

    def record(author):
        profile = _peer_profile(identity_path=lab.keys[2], holochain_agent_pubkey=author)
        return {"holochain_agent_pubkey": author, "profile": profile}

    rows = [record("here")]

    class Client:
        def local_agent_pubkey(self):
            return "here"

        def call(self, operation, **options):
            calls.append((operation, options))
            return rows

        def list_peer_profiles(self):
            raise AssertionError("a keyed lookup must never scan the global index")

    with patch.object(service, "_client", return_value=Client()):
        assert service.peer_status(refresh=True) == {"status": "connected", "agent_id": agent,
                                                      "holochain_agent_pubkey": "here"}
        rows.append(record("elsewhere"))
        assert service.peer_status(refresh=True)["status"] == "not_joined"
        rows.pop(0)
        assert service.peer_status(refresh=True)["status"] == "not_joined"
        rows[:] = [{**record("here"), "holochain_agent_pubkey": "spoofed"}]
        assert service.peer_status(refresh=True)["status"] == "not_joined"
        assert calls == [("profiles-by-id", {"agent_ids": [agent]})] * 4


def test_committee_dashboard_controls_and_proof(committee, lab, tmp_path, service):
    network = tmp_path / "network.json"
    server = LocalHTTPServer(0, None, network, service, committee)
    control = LearningControl(committee.path)
    peer = {"status": "connected", "agent_id": lab.agents[2]}

    def request(endpoint, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = Request(f"http://127.0.0.1:{server.server_port}/api/{endpoint}", data=data,
                      headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=15) as result:
            return json.load(result)

    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with exclusive(control.owner), patch.object(service, "_managed_peer_status", return_value=peer), \
                patch.object(service, "peer_status", return_value=peer), patch.object(service, "_run") as legacy:
            control.bind(lab.agents[2], committee)
            with pytest.raises(HTTPError) as denied:
                request("training", {"confirm_share": False})
            assert denied.value.code == 400
            with pytest.raises(HTTPError) as bypass:
                request("learning", {"paused": False})
            assert bypass.value.code == 409
            data = request("learning")
            assert data["education"] and data["managed"] and data["protocol"] == 5
            assert data["proof_status"] == "verified" and data["generation"] == 1
            assert data["history"][0]["final_votes"] == 3 and data["history"][0]["incorporated"] == 2
            assert "signatures" not in json.dumps(data) and "run" not in data["history"][0]
            assert request("language-progress")["education"]["series"][-1] == [1, [2.9, 2.9]]
            health = request("health")
            assert health["generation"] == 1
            assert health["network"]["status"] == "local" and health["network"]["connected_nodes"] == 1
            with patch.object(service, "_managed_peer_status", return_value={"status": "checking"}):
                assert request("training")["network"]["connected_nodes"] == 0
            started = request("training", {"confirm_share": True})
            now = int(time.time())
            network.write_text(json.dumps(dict(schema_version=1, connected_nodes=2, known_profiles=8, sampled_peers=4,
                                               updated_at_unix_seconds=now, valid_until_unix_seconds=now+60)))
            control.status_file.write_text(json.dumps(dict(status="training", session=started["id"], at=now,
                parent_model_id=data["model_id"], stats=dict(generation=1, group="2", step=3, steps=12,
                work_id="work", deadline=now+60, authorized=5, accepted=0, incorporated=0))))
            current = request("training")
            assert current["job"]["stats"]["work_id"] == "work"
            assert current["job"]["stats"].get("accepted") is None
            assert current["network"]["connected_nodes"] == 2 and current["network"]["sampled_peers"] == 4
            assert current["job"]["stats"]["incorporated_total"] == 2
            with patch.object(service, "peer_status", side_effect=AssertionError("stop must not need RPC")):
                assert request("training/stop", {"job_id": started["id"]})["phase"] == "stopped"
            assert not LearningControl(committee.path).current()["enabled"]
            assert not request("training")["job"]["stats"].get("work_id")
            resumed = request("training", {"confirm_share": True})
            assert resumed["id"] != started["id"] and not resumed["stats"].get("work_id")
            with pytest.raises(HTTPError) as stale:
                request("training/stop", {"job_id": started["id"]})
            assert stale.value.code == 409
            state = committee.read()
            committee.rollback(state["previous"]["model_id"])
            rolled = request("learning")
            assert rolled["rolled_back"] and rolled["verified_height"] == 1
            assert rolled["generation"] == 0 and not rolled["history"] and rolled["proof_status"] == "seed"
            progress = request("language-progress")["education"]
            assert progress["rolled_back"] and not progress["series"] and not progress["approved_tokens"]
            assert request("training")["job"]["stats"]["incorporated_total"] == 0
            state = committee.read()
            state["history"][0]["certificate"]["signatures"].pop()
            committee._write(state)
            broken = request("learning")
            assert broken["proof_status"] == "invalid" and not broken["history"] and broken["generation"] is None
            assert request("language-progress")["education"] is None
            assert not request("training")["job"]["stats"].get("incorporated_total")
            assert request("training/stop", {"job_id": resumed["id"]})["phase"] == "stopped"
            legacy.assert_not_called()
    finally:
        server.shutdown()
        server.server_close()
