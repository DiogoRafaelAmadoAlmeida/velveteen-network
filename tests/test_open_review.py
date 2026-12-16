"""One real CPU generation on synthetic lessons. Only zome delivery and polling delays are simulated."""
import base64
from collections import defaultdict
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
from pathlib import Path
from shutil import copytree
from threading import Event
import time
from types import SimpleNamespace

import pytest

from test_open_allocation import Conductor
from test_open_registry import lab, trial
from test_parallel_handover import Clock
from test_sharded_discovery import MemoryIndex
from velveteen import coordination, discovery, education, open_admission, open_receipt, parallel_network, scheduling
from velveteen.catalog import SPLITS
from velveteen.checkpoint_sync import CHUNK_BYTES, CheckpointSync
from velveteen.config import TrainingConfig
from velveteen.dataset import PreparedDataset
from velveteen.federation import create_contribution
from velveteen.open_registry import OpenRegistry
from velveteen.open_training import Allocation, OpenChannel, Review
from velveteen.prefix_reduction import plan_slot, result_slot
from scripts.ci.verify_open import check_receipt
from scripts.ci.open_reference import audit


def submit(t, channel, parent, lease):
    book, proof = Allocation(channel, parent).mine()
    assert proof == lease and set(book["assignments"]) == {channel.agent}
    plan = scheduling.lesson(book, parent, channel.agent, t.network.education, proof)
    sample = PreparedDataset(t.lab.book.train_documents, t.lab.book.validation_documents,
                             {"dataset_id": SPLITS[plan["reader"]]})
    lesson = education.make_lesson(t.network.education, parent, plan, sample, t.lab.tokenizer, Event())
    config = TrainingConfig(steps=12, batch_size=2, learning_rate=5e-5, grad_clip=.5, num_threads=1)
    output = channel.root / "update"
    create_contribution(base_run=t.lab.seed, dataset_dir=t.tmp_path, identity_path=channel.key,
                        output_dir=output, agent_name="test trainer", network_parent_id=parent["model_id"],
                        training_config=config, lesson=lesson)
    signed = json.loads((output / "manifest.json").read_text())
    channel.submission(parent, book, lease, output, signed, Event())
    return book["spec"]["shard"]


def test_four_reviewers_certify_nested_pages_and_activate_identical_weights(trial, monkeypatch):
    t = trial
    parent, policy = t.registry.checked_training_state()["active"], t.network.education
    # Two distinct keys under one first digit force at least one internal
    # branch. A third key contributes to the root through a separate branch.
    trainers = {**t.single[t.first], **next(v for k, v in t.multi.items() if k != t.first)}
    index, rows, clock = MemoryIndex(), defaultdict(list), Clock()
    address = scheduling._offer_address(parent, policy)
    clients, providers, pulls = {}, {}, []
    for agent, key in {**t.reviewers, **trainers}.items():
        clients[agent] = client = index.as_agent(key.name)
        assert discovery.register(client, key) == agent

    def pull(receiver, client, peer, target, kind, payload=""):
        # The zome authenticates the sender. Keep the actual provider's
        # per-content grants, chunk checks and complete receiver verification.
        sender = client.local_agent_pubkey()
        assert providers[sender] is receiver and peer != sender
        provider = providers[peer]
        assert provider._permitted(sender, target, kind, payload)
        available = provider._available(sender, target, kind, payload)
        pulls.append((sender, peer, kind))
        if kind == "inventory":
            return json.dumps(available["inventory"])
        assert kind == "chunk_request"
        name, i = json.loads(payload)
        with available["paths"][name].open("rb") as stream:
            stream.seek(i * CHUNK_BYTES)
            return base64.b64encode(stream.read(CHUNK_BYTES)).decode()

    monkeypatch.setattr(CheckpointSync, "_pull", pull)
    monkeypatch.setattr(parallel_network, "time", SimpleNamespace(
        time=time.time, monotonic=time.monotonic, sleep=lambda _: time.sleep(.005)))
    with ExitStack() as cleanup:
        def channel(agent, key):
            client = Conductor(clients[agent], rows, clock, address)
            path = t.tmp_path / "nodes" / agent[7:] / "registry.json"
            registry = OpenRegistry(path, t.network, t.charter, t.approvals)
            registry.install(t.lab.seed, [])
            actor = OpenChannel(client, key, registry, timeout=30)
            cleanup.callback(actor.transfer.close)
            providers[client.local_agent_pubkey()] = actor.transfer
            return actor

        reviewers = {a: Allocation(channel(a, k), parent) for a, k in t.reviewers.items()}
        leases = {}
        for agent, key in trainers.items():
            client = clients[agent]
            assert open_admission.request(client, parent, policy, key) is None
            for issuer in list(reviewers)[:3]:
                assert coordination.grant(clients[issuer], policy, t.reviewers[issuer], 0, agent)
            leases[agent] = open_admission.request(client, parent, policy, key)
            assert scheduling.publish_offer(client, parent, policy, key, leases[agent], 12, control=Event())

        proposer = reviewers[next(iter(reviewers.values())).proposer]
        root = proposer.propose(minimum=3, page_size=1, lead=0)
        assert root["assigned"] == 3 and len(root["children"]) == 2
        with ThreadPoolExecutor(max_workers=4) as pool:
            assert list(pool.map(lambda a: a.certify(), reviewers.values())) == [root] * 4
            workers = {a: channel(a, k) for a, k in trainers.items()}
            prefixes = {submit(t, ch, parent, leases[a]) for a, ch in workers.items()}
            assert len(prefixes) == 3 and sum(p.startswith(t.first) for p in prefixes) == 2
            branches = {p[:i] for p in prefixes for i in range(len(p))}
            assert any(sum(p[:-1] == b for p in prefixes) == 2 for b in branches if b)
            reviews = [Review(a, t.evaluation) for a in reviewers.values()]
            with pytest.raises(ValueError, match="unfinished"):
                reviews[0].retire()
            targets = list(pool.map(lambda r: r.visit(), reviews))

        assert sum(r.work for r in reviews) == sum(r.pages for r in reviews) == 2 * len(prefixes)
        assert sum(r.branches for r in reviews) == 2 * len(branches)
        assert {k for _, _, k in pulls} == {"inventory", "chunk_request"}
        for key in trainers.values():
            assert len({sender for sender, peer, kind in pulls if peer == key.name and kind == "inventory"}) == 2
        # Each local voter sees a certified root, verifies finality and
        # installs independently. Recheck the installed model after cleanup.
        installed = []
        for review, target in zip(reviews, targets, strict=True):
            ch = review.ch
            assert ch.registry.read()["active"]["generation"] == 0
            # Before installation or a blanket cleanup, completed subtrees
            # must already have released their group, child and inbox files.
            root_panel = ch.auth.panel(parent, *result_slot(root))
            remaining = {p.name for p in review.folder.glob("*.safetensors")}
            assert remaining == ({"root.safetensors"} if ch.agent in root_panel else set())
            assert not list((ch.root / "inbox").rglob("update.safetensors"))
            assert ch.certified(parent, *plan_slot(""))[0] == root
            result, _, _ = ch.certified(parent, *result_slot(root))
            record, voters = ch.finalized(parent)
            assert set(voters) == t.reviewers.keys()
            assert record["manifest"]["root"] == result
            assert record["root_certificate"]["layout"] == root
            active = ch.inherit([record], voters, target)
            assert active["generation"] == 1 and active["weight_hash"] != parent["weight_hash"]
            assert active["education"]["count"] == 3 and active["education"]["tokens"] == 3 * 24 * 128
            assert Path(active["run"]).parent == review.folder
            review.retire()
            ch.transfer.finish_parent()
            assert not list(review.folder.glob("*.safetensors"))
            assert not list((ch.root / "inbox").rglob("update.safetensors"))
            assert ch.registry.checked_training_state()["active"] == active
            installed.append((active["model_id"], active["weight_hash"], active["education"]))
        assert installed == [installed[0]] * 4
        # Verify a path to the authenticated manifest after all intermediate
        # tensors have left the reviewers. Never trust a bare approval label.
        observations = []
        for i, (agent, worker) in enumerate(workers.items()):
            book, _ = Allocation(worker, parent).mine()
            proof = open_receipt.collect(worker, parent, book["spec"]["shard"])
            local = json.loads((worker.root / "update" / "manifest.json").read_text())
            expected = (agent, book["assignments"][agent]["id"], local["contribution_id"])
            assert open_receipt.verify(record["manifest"], proof, *expected) == "included"
            claim = dict(agent=agent, work=expected[1], contribution=expected[2])
            report = dict(rounds=[dict(record=record, observations=[claim])])
            saved = dict(model=record["manifest"]["model_id"], proof=proof)
            assert check_receipt(report, saved, agent) == dict(generation=1, agent=agent, status="included")
            observations.append(dict(**claim, prefix=book["spec"]["shard"], step=12, first_step_ns=1,
                                     last_step_ns=2, model=active["model_id"], weight_hash=active["weight_hash"]))
            outputs = t.tmp_path / f"trainer-{i}-results"
            folder = outputs / "rounds" / parent["model_id"][7:]
            copytree(worker.root / "update", folder / "local-update")
            (outputs / "measurement.json").write_text(json.dumps(dict(role="train", agent=agent)))
            (folder / "inclusion.json").write_text(json.dumps(saved))
            with pytest.raises(ValueError, match="no observation"):
                check_receipt(report, saved, parent["model_id"])
            for change in (
                lambda p: p["nodes"].pop(),
                lambda p: p["nodes"][-1]["inputs"].reverse(),
                lambda p: p["receipts"][0].update(id=parent["model_id"]),
                lambda p: p["nodes"][-1]["result"].update(tensors=parent["model_id"]),
            ):
                bad = deepcopy(proof)
                change(bad)
                with pytest.raises(ValueError):
                    open_receipt.verify(record["manifest"], bad, *expected)
            with pytest.raises(ValueError, match="different local"):
                open_receipt.verify(record["manifest"], proof, *expected[:2], parent["model_id"])

    # Separate post-run arithmetic check. Only disposable local test outputs
    # enter the audit after all simulated channels have closed.
    copytree(t.tmp_path / "development", t.tmp_path / "evaluation")
    copytree(target, t.tmp_path / "review-0" / "reductions" / parent["model_id"][7:] / "candidate")
    public = dict(delegation=t.registry.export(), rounds=[dict(record=record, observations=observations)])
    pin = policy["previous"]
    checks, = audit(t.tmp_path, public, pin)["rounds"]
    assert checks["flat_byte_equal_tensors"] == 15 and checks["verified_updates"] == 3
    assert checks["individual_loss_pairs"] == 3 and checks["aggregate_loss_pairs"] == 1
    with pytest.raises(ValueError, match="pin"):
        audit(t.tmp_path, public, None)
    delta = folder / "local-update" / "update.safetensors"
    original = delta.read_bytes()
    delta.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    with pytest.raises(ValueError):
        audit(t.tmp_path, public, pin)
    (folder / "inclusion.json").unlink()
    with pytest.raises(FileNotFoundError):
        audit(t.tmp_path, public, pin)


def test_reviewer_does_not_retry_retired_root_after_final_quorum():
    attempts = []
    def unavailable(*_):
        attempts.append(1)
        raise TimeoutError("root retired")
    ch = SimpleNamespace(transfer=SimpleNamespace(fetch=unavailable), timeout=180, client=object(),
                         agent="local", bindings={"a": "peer-a", "b": "peer-b"})
    sources = {"a": {"reference": {}}, "b": {"reference": {}}}
    assert parallel_network.Channel._fetch_sum(ch, {}, {}, sources, superseded=lambda: True) is None
    assert len(attempts) == 1
