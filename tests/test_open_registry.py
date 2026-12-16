"""Opt-in prefix finality, using tiny real local updates on synthetic training text."""
from copy import deepcopy
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

from scripts.language.education_material import prepare
from test_continuous_education import lab
from velveteen import authority, education, enrollment, scheduling
from velveteen.catalog import SPLITS
from velveteen.config import TrainingConfig
from velveteen.dataset import PreparedDataset, canonical_json, load_prepared_dataset
from velveteen.federation import create_contribution
from velveteen.identity import create_identity
from velveteen.open_registry import OPEN_RULES, OpenRegistry, candidate, verify_manifest
from velveteen.parallel_reduction import RULES, Reduction, slot, verify_manifest as verify_single
from velveteen.parallel_registry import ParallelRegistry
from velveteen.prefix_reduction import PrefixReduction, plan_slot, result_slot
from velveteen.synchronization import SyncPolicy


@pytest.fixture()
def trial(lab, tmp_path):
    evaluation = prepare(tmp_path / "development")
    ids = [load_prepared_dataset(p).manifest["dataset_id"] for p in evaluation]
    lab.policy = SyncPolicy.parse({**lab.policy.export(), "evaluation_dataset_ids": ids,
                                   "education_policy": education.policy_for(lab.policy.members)})
    reviewers = {}
    for i in range(4):
        path = tmp_path / f"reviewer-{i}"
        reviewers[create_identity(path)["agent_id"]] = path
    proposal = enrollment.proposal(lab.policy, lab.active, reviewers, replicas=4, rate_seconds=60)
    endorsements = [enrollment.endorse(lab.policy, lab.active, proposal, k) for k in lab.keys[:2]]
    network = enrollment.upgrade(lab.policy, proposal, endorsements)
    charter = authority.proposal(network, lab.active, reviewers, rules=OPEN_RULES)
    approvals = [authority.endorse(network, lab.active, charter, k) for k in lab.keys[:2]]
    registry = OpenRegistry(tmp_path / "open.json", network, charter, approvals)
    registry.install(lab.seed, [])
    buckets = {}
    for i in range(64):
        key = tmp_path / f"trainer-{i}"
        agent = create_identity(key)["agent_id"]
        buckets.setdefault(agent[7], {})[agent] = key
        if len(buckets) >= 3 and max(map(len, buckets.values())) >= 2:
            break
    first = next(k for k in buckets if len(buckets[k]) >= 2)
    single = {first: dict(list(buckets[first].items())[:2])}
    multi = {k: dict(list(v.items())[:1]) for k, v in list(buckets.items())[:3]}
    return SimpleNamespace(**locals())


def generation(t, pages, *, exclude=0):
    history = t.registry.read()["history"]
    auth, _ = t.registry.replay(history)
    parent = t.registry.checked_training_state()["active"]
    epoch, policy = parent["generation"], t.network.education
    target = t.tmp_path / f"next-{epoch}"
    reduction = Reduction(auth, parent, t.evaluation)
    forest = PrefixReduction(reduction)

    def certify(purpose, data):
        value = enrollment.digest(data)
        proofs = [auth.vote(parent, *purpose, value, t.reviewers[a]) for a in auth.panel(parent, *purpose)]
        return auth.certify(parent, *purpose, value, proofs)

    bundles, prior, claims = {}, {}, []
    config = TrainingConfig(steps=12, batch_size=2, learning_rate=5e-5, grad_clip=.5, num_threads=1)
    for prefix, keys in sorted(pages.items()):
        book = scheduling.schedule(parent["model_id"], epoch, dict.fromkeys(keys, config.steps),
                                   start=1, batch=config.batch_size, prior=prior,
                                   shard=prefix, cursors=forest.base)
        layout = forest.layout(book)
        prior.update({k: span[1] - forest.base[k] for k, span in layout["reserved"]["lanes"].items()})
        grants, outputs = {}, {}
        for agent, key in keys.items():
            if exclude:
                exclude -= 1
                continue
            request = enrollment.request(policy, key, epoch)
            grants[agent] = "".join(sorted(enrollment.authorize(policy, path, epoch, request)
                                            for path in list(t.reviewers.values())[:3]))
            plan = scheduling.lesson(book, parent, agent, policy, grants[agent])
            sample = PreparedDataset(t.lab.book.train_documents, t.lab.book.validation_documents,
                                     {"dataset_id": SPLITS[plan["reader"]]})
            lesson = education.make_lesson(policy, parent, plan, sample, t.lab.tokenizer, Event())
            outputs[agent] = t.tmp_path / f"update-{epoch}-{agent[7:]}"
            create_contribution(base_run=Path(parent["run"]), dataset_dir=t.tmp_path,
                                identity_path=key, output_dir=outputs[agent], agent_name="test trainer",
                                network_parent_id=parent["model_id"], training_config=config, lesson=lesson)
        sums, row, receipts = reduction.work(book, 0, grants, outputs.get)
        claims.extend(dict(agent=r["agent"], work=r["work"], contribution=r["id"], prefix=prefix)
                      for r in receipts if "id" in r)
        sums, result = forest.page(book, grants, row, certify(slot(0, 0, prefix), row), sums)
        bundles[prefix] = layout, result, certify(result_slot(layout), result), sums
    layout = forest.branch("", [b[0] for b in bundles.values()])
    proof = certify(plan_slot(""), layout)
    sums, root = forest.combine(layout, proof, bundles.get)
    evidence = dict(layout=layout, layout_proof=proof, proof=certify(result_slot(layout), root))
    return SimpleNamespace(**locals())


def activate(t, g):
    manifest = candidate(g.reduction, g.sums, g.root, g.evidence, g.target)
    verify_manifest(g.auth, g.parent, manifest, g.evidence)
    record = dict(manifest=manifest, certificate=g.certify(("final", 0), manifest), root_certificate=g.evidence)
    t.registry.install(g.target, [*g.history, record])
    return record


def test_single_then_multiple_prefixes_activate_replay_and_rollback(trial):
    t = trial
    first = generation(t, t.single)
    one = activate(t, first)
    assert one["manifest"]["education"]["tokens"] == 2 * 24 * 128
    second = generation(t, t.multi, exclude=1)
    two = activate(t, second)
    from velveteen.server import LocalRequestHandler
    state = t.registry.checked_training_state()
    details = education.dashboard_progress(state, with_series=True)
    assert details["prefix_reduction"] and details["aggregation_level"] is None
    assert details["completed_groups"] == 3 and details["incorporated_total"] == 2
    row = LocalRequestHandler._committee_history(state)[-1]
    assert row["level"] is None and row["root_votes"] == 2 and row["final_votes"] >= 3
    assert len(second.layout["children"]) == 3 and second.layout["assigned"] == 3
    assert two["manifest"]["education"]["tokens"] == 4 * 24 * 128
    assert two["manifest"]["parent_model_id"] == one["manifest"]["model_id"]
    assert [row["candidate_loss"] for row in one["manifest"]["losses"]] == [
        row["parent_loss"] for row in two["manifest"]["losses"]]
    encoded = canonical_json(two["root_certificate"])
    assert len(encoded) < 16384 and all(a.encode() not in encoded for p in t.multi.values() for a in p)
    late = OpenRegistry(t.tmp_path / "late.json", t.network, t.charter, t.approvals)
    late.install(second.target, [one, two])
    assert late.checked_training_state()["active"] == t.registry.checked_training_state()["active"]
    with pytest.raises(ValueError, match="truncated"):
        late.install(first.target, [one])
    assert t.registry.rollback(one["manifest"]["model_id"])["generation"] == 1
    with pytest.raises(ValueError, match="resynchronize"):
        t.registry.checked_training_state()
    t.registry.install(second.target, [one, two])
    assert t.registry.checked_training_state()["active"]["generation"] == 2


def test_requires_independent_delegation_and_two_accepted_workers(trial):
    t = trial
    path = t.tmp_path / "wrong.json"
    assert OPEN_RULES != RULES
    old = authority.proposal(t.network, t.lab.active, t.reviewers, rules=RULES)
    with pytest.raises(ValueError, match="rules"):
        OpenRegistry(path, t.network, old, t.approvals)
    with pytest.raises(ValueError, match="rules"):
        ParallelRegistry(path, t.network, t.charter, t.approvals)
    with pytest.raises(ValueError, match="both original"):
        OpenRegistry(path, t.network, t.charter, t.approvals[:1])
    assert not path.exists()
    g = generation(t, t.single, exclude=1)
    with pytest.raises(ValueError, match="participation"):
        candidate(g.reduction, g.sums, g.root, g.evidence, g.target)
    assert not g.target.exists()


def test_root_and_final_votes_are_separate_and_evidence_is_replayed(trial):
    t = trial
    g = generation(t, t.multi)
    with pytest.raises(ValueError, match="single-page"):
        g.reduction.candidate(g.sums, g.root, g.evidence, g.target)
    with pytest.raises(ValueError, match="sum"):
        candidate(g.reduction, g.reduction.empty(), g.root, g.evidence, g.target)
    assert not g.target.exists()
    record = activate(t, g)
    with pytest.raises(ValueError):
        verify_single(g.auth, g.parent, record["manifest"], g.evidence)
    for proof in ("layout_proof", "proof", "certificate"):
        wrong = deepcopy(record)
        cert = wrong[proof] if proof == "certificate" else wrong["root_certificate"][proof]
        cert["signatures"] = cert["signatures"][:1]
        with pytest.raises(ValueError, match="quorum"):
            t.registry.replay([wrong])
    for change in (
        lambda m: m["education"].update(tokens=1),
        lambda m: m["losses"][0].update(candidate_loss=99.0),
        lambda m: m["losses"][0].pop("dataset_id"),
        lambda m: m["education"].pop("after"),
        lambda m: m.update(model_id=t.lab.active["model_id"]),
        lambda m: m.update(generation=True),
        lambda m: m["root"]["summary"].update(count=2),
        lambda m: m["root"].update(allocation=enrollment.digest("replacement")),
    ):
        bad = deepcopy(record["manifest"])
        change(bad)
        with pytest.raises(ValueError):
            verify_manifest(g.auth, g.parent, bad, g.evidence)
    for change in (
        lambda p: p.update(children={}),
        lambda p: p["prior"].update({"0": 1}),
        lambda p: p["children"].pop(min(p["children"])),
        lambda p: p["reserved"].update(stop_group=1),
    ):
        bad = deepcopy(record)
        change(bad["root_certificate"]["layout"])
        with pytest.raises(ValueError):
            t.registry.replay([bad])
