"""Simulated reports exercise replay only. No conductor, tensors, timing or acceptance claim."""
from copy import deepcopy
from datetime import datetime, timezone
import json

import pytest
from cryptography.exceptions import InvalidSignature

from scripts.ci.verify_parallel import load, overlap, verify
from scripts.language.education_material import prepare
from velveteen import authority, education, enrollment as en, scheduling
from velveteen.config import ModelConfig
from velveteen.dataset import canonical_json, load_prepared_dataset
from velveteen.identity import create_identity, load_identity, public_key_bytes
from velveteen.parallel_reduction import RULES, children, depth, slot, verify_manifest
from velveteen.synchronization import RoundPolicy, SyncPolicy, _model_id


def offer(key, parent, plan, start):
    identity = load_identity(key)
    data = education.provenance(plan)
    checksum = en.digest(["mock update", plan])[7:]
    config = dict(steps=12, batch_size=2, learning_rate=5e-5, grad_clip=.5, gradient_accumulation=1)
    unsigned = dict(agent_id=plan["agent"], public_key=public_key_bytes(identity).hex(),
        schema_version=2, kind="velveteen-model-delta", local_checkpoint_id=en.digest("simulated"),
        architecture_version=parent["architecture"]["architecture_version"],
        model_config_sha256=en.digest(parent["architecture"])[7:], tokenizer_id=parent["tokenizer_id"],
        parent_checkpoint_id=parent["model_id"], training_config=config, local_steps=12, training_tokens=24*128,
        delta_l2_norm=.1, delta_bytes=100, delta_sha256=checksum, dataset_id=data["dataset_id"],
        dataset_license=data["license"], dataset_source=data["source"], dataset_manifest_hash=en.digest(data)[7:],
        created_utc=datetime.fromtimestamp(start+1, timezone.utc).isoformat())
    sig = identity.sign(canonical_json(unsigned)).hex()
    cid = en.digest(dict(manifest=unsigned, signature=sig))
    target = en.digest(["velveteen-artifact-v5", dict(size=100, sha256=checksum, chunks=[checksum])])
    return dict(manifest=dict(**unsigned, signature=sig, contribution_id=cid),
                reference=dict(bytes=100, sha256=checksum, id=target))


@pytest.fixture(scope="module")
def simulated(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("replay")
    paths = {}
    def key(name):
        path = tmp/name
        agent = create_identity(path)["agent_id"]
        paths[agent] = path
        return agent
    founders = {key(f"original-{i}") for i in range(2)}
    reviewers = [key(f"review-{i}") for i in range(4)]
    trainers = [key(f"trainer-{i}") for i in range(10)]
    seed = dict(version=1, weight_hash=en.digest("fake seed"), tokenizer_id=en.digest("fake tokenizer"),
                architecture=ModelConfig(context_length=128).to_dict(), parent_model_id=None, generation=0)
    seed["model_id"] = _model_id(seed)
    held = tuple(load_prepared_dataset(p).manifest["dataset_id"] for p in prepare(tmp/"holdout"))
    old = SyncPolicy(seed, frozenset(founders), held, RoundPolicy(), education.policy_for(founders))
    change = en.proposal(old, seed, reviewers[:1], rate_seconds=3600)
    network = en.upgrade(old, change, [en.endorse(old, seed, change, paths[a]) for a in founders])
    charter = authority.proposal(network, seed, reviewers, rules=RULES)
    signatures = sorted(authority.endorse(network, seed, charter, paths[a]) for a in founders)
    auth = authority.Authority(network, charter, signatures)
    auditor = min(founders)
    actors = {}
    for i, a in enumerate([auditor, *reviewers, *trainers]):
        role = "audit" if i == 0 else "review" if i <= 4 else "train"
        actors[paths[a].name] = dict(agent=a, role=role, rounds=[], pid=500+i, stopped=True,
                seconds=900, control_reads=100, control_writes=10, control_bytes=1000, cache_bytes=5000)
    report = dict(actors=actors, environment="linux", setup_head="a"*40, commit="b"*40,
        training_population=9, conductors=16, seconds=1000,
        delegation=dict(schema=5, network=network.export(), charter=charter, endorsements=signatures))
    def certify(kind, position, value):
        digest = en.digest(value)
        votes = [auth.vote(parent, kind, position, digest, paths[a])
                 for a in auth.panel(parent, kind, position)]
        return auth.certify(parent, kind, position, digest, votes)

    parent = seed
    for height in range(1, 4):
        cohort = trainers if height == 3 else trainers[:-1]
        if height == 3:
            actors["trainer-9"]["inherited"] = dict(generation=2, model=parent["model_id"],
                                                     education=parent["education"], bytes=12345)
        start = 200*height
        rows = {a: dict(generation=height, started=start, reviewed=[], allocation_seconds=2,
                        finalized=start+160, installed=start+170, received=15000*height, install_seconds=5,
                        control_reads=20*height, control_writes=2*height, published_control_bytes=200*height)
                for a in [auditor, *reviewers, *cohort]}
        row = rows[auditor]
        p = network.education
        grants = {a: en.authorize(p, paths[reviewers[0]], height-1, en.request(p, paths[a], height-1))
                  for a in cohort}
        book = scheduling.schedule(parent["model_id"], height-1, dict.fromkeys(cohort, 12),
                start=start+10, group_size=3, lease_seconds=120 if height == 2 else 480,
                batch=2, reserve=int(height == 2), cursors=education.progress(parent)["cursors"])
        value = dict(spec=book["spec"], events=[], grants=grants)
        row.update(spec=book["spec"], grants=grants, allocation=certify("reduce", "allocation", value))
        if height == 2:
            old_owner, successor = book["groups"][0][0], book["reserve"][0]
            rows[old_owner].update(interrupted=True, abandoned=book["assignments"][old_owner]["id"])
            completed = list(book["assignments"].keys()-{old_owner})
            book = scheduling.reassign(book, start+130, completed, [successor])
            rows[successor]["reassignment_seconds"] = 2.
        row.update(offers={}, work=[], reductions=[])
        losses = [dict(dataset_id=d, parent_loss=6.-height, candidate_loss=5.-height) for d in held]
        for a, task in book["assignments"].items():
            plan = scheduling.lesson(book, parent, a, p, grants[a])
            item = row["offers"][a] = offer(paths[a], parent, plan, task["start"])
            rows[a].update(first_step_ns=task["start"]*10**9, last_step_ns=(task["start"]+1)*10**9,
                           group=str(plan["group"]+1), contribution=item["manifest"]["contribution_id"],
                           step=12, work_id=task["id"], assigned_source=plan["reader"], stream=plan["lane"],
                           attempt=task["attempt"], rss=10, cpu=90)
        if height == 2:
            receipts = {a: en.digest(row["offers"][a]) for a in completed}
            decision = dict(window=book["window"], events=book["events"], received=receipts)
            row.update(receipts=receipts, events=book["events"],
                       replacement=certify("reduce", "replacement", decision))
        nodes = {}
        n = len(book["groups"])
        for level in range(depth(n)+1):
            for i in range((n + 3**level-1)//3**level):
                if not level:
                    group = sorted(book["groups"][i])
                    evidence = [dict(agent=a, lease=grants[a], work=book["assignments"][a]["id"],
                                dataset=row["offers"][a]["manifest"]["dataset_id"], losses=losses,
                                id=row["offers"][a]["manifest"]["contribution_id"]) for a in group]
                    summary = scheduling.summarize(book, parent, p, {a: grants[a] for a in group},
                                                   first_group=i, stop_group=i+1)
                else:
                    parts = [nodes[level-1, j] for j in children(n, level, i)]
                    evidence = [en.digest(r) for r in parts]
                    summary = scheduling.merge_summaries([r["summary"] for r in parts])
                kind, position = slot(level, i)
                node = nodes[level, i] = dict(level=level, index=i, summary=summary, policy=auth.policy,
                                               tensors=en.digest(["fake sum", position]), inputs=en.digest(evidence))
                proof = certify(kind, position, node)
                row["reductions" if level else "work"].append(dict(result=node, certificate=proof, evidence=evidence))
                for reviewer in auth.panel(parent, kind, position):
                    rows[reviewer]["reviewed"].append(dict(result=node, position=position, evidence=evidence))
        model = dict(seed, protocol=5, policy=auth.policy, generation=height, parent_model_id=parent["model_id"],
                weight_hash=en.digest(["simulated weights", height]), root=node, losses=losses,
                education=scheduling.advance_summary(parent, p, summary, [0, 0], [0, 0]))
        model["model_id"] = _model_id(model)
        record = dict(manifest=model, certificate=certify("final", 0, model), root_certificate=proof)
        row.update(record=record, reference=model["weight_hash"])
        for a, event in rows.items():
            event.update(model=model["model_id"], weight_hash=model["weight_hash"])
            actors[paths[a].name]["rounds"].append(event)
        parent = auth.accept(parent, model, record["certificate"], lambda p, m: verify_manifest(auth, p, m, proof))
    return json.loads(json.dumps(report))


def test_simulated_replay(simulated):
    pin = simulated["delegation"]["network"]["education_policy"]["previous"]
    summary = verify(simulated, pin=pin)
    assert summary["incorporated"] == 9+8+10
    assert summary["approved_inputs"] == 27 * 24 * 128
    assert summary["rounds"][0]["overlap"]["peak_workers"] == 9
    assert summary["rounds"][1]["reassignment_seconds"] == 2.
    assert summary["rounds"][2]["reduction_nodes"] == 3
    assert summary["inherited_bytes"] == 12345
    with pytest.raises(ValueError, match="pin"):
        verify(simulated, pin=en.digest("wrong pin"))


def test_partial_shutdown_never_waives_signatures(simulated):
    trial = deepcopy(simulated)
    trial["actors"].pop("trainer-9")
    trial["conductors"] -= 1
    for actor in trial["actors"].values():
        del actor["rounds"][1:]
        for field in ("control_reads", "control_writes", "control_bytes", "cache_bytes", "seconds", "stopped"):
            del actor[field]
    assert verify(trial, partial=True)["incorporated"] == 9
    with pytest.raises((KeyError, ValueError)):
        verify(trial)
    audit = next(v for v in trial["actors"].values() if v["role"] == "audit")
    audit["rounds"][0]["record"]["certificate"]["signatures"] = []
    with pytest.raises(ValueError):
        verify(trial, partial=True)


def test_two_rounds_without_newcomer(simulated):
    trial = deepcopy(simulated)
    trial["actors"].pop("trainer-9")
    trial["conductors"] -= 1
    for actor in trial["actors"].values():
        del actor["rounds"][2:]
    summary = verify(trial)
    assert summary["incorporated"] == 17 and not summary["inherited_bytes"]
    assert summary["reported_persistent_stops"] == 9


def test_tampering_is_rejected(simulated):
    for change in ("offer", "receipt", "reduction", "allocation", "flat", "review", "identity", "inheritance",
                   "clock", "stopped", "author", "claim", "group", "history"):
        trial = deepcopy(simulated)
        actors = trial["actors"]
        audit = next(v for v in actors.values() if v["role"] == "audit")["rounds"]
        trainer = actors["trainer-0"]
        first = audit[0]
        if change == "offer":
            next(iter(first["offers"].values()))["manifest"]["local_steps"] = 1
        elif change == "receipt":
            receipts = audit[1]["receipts"]
            receipts[next(iter(receipts))] = en.digest("fork")
        elif change == "reduction":
            first["reductions"][0]["evidence"].reverse()
        elif change == "allocation":
            first["spec"]["start"] += 1
        elif change == "flat":
            first["reference"] = en.digest("different")
        elif change == "review":
            actors["review-0"]["rounds"][0]["reviewed"].clear()
        elif change == "identity":
            trainer["pid"] = actors["review-0"]["pid"]
        elif change == "inheritance":
            actors["trainer-9"]["inherited"]["education"]["tokens"] += 1
        elif change == "clock":
            trainer["rounds"][0]["last_step_ns"] = 0
        elif change == "stopped":
            trainer["stopped"] = False
        elif change == "author":
            trainer["agent"] = actors["review-0"]["agent"]
        elif change == "claim":
            trainer["rounds"][0]["attempt"] += 1
        elif change == "group":
            first["work"][0]["evidence"].reverse()
        else:
            del trainer["rounds"][1]
        with pytest.raises((ValueError, KeyError, InvalidSignature)):
            verify(trial)


def test_overlap_and_duplicate_keys(tmp_path):
    result = overlap([(0, 5, 0), (3, 10, 0), (10, 14, 1), (12, 16, 2)])
    assert result == dict(occupied_ns=16, peak_workers=2, peak_groups=2,
                          multiple_workers_ns=4, multiple_groups_ns=2)
    assert overlap([(0, 5, 0), (5, 10, 1)])["peak_workers"] == 1
    bad = tmp_path/"bad.json"
    bad.write_text('{"votes": [], "votes": [1]}')
    with pytest.raises(ValueError, match="duplicate"):
        load(bad)
