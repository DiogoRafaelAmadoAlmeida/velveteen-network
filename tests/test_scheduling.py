"""Experimental work windows use disposable keys and public synthetic educational fixtures."""
from copy import deepcopy
from threading import Event

import pytest

from test_continuous_education import lab
from test_enrollment import transitioned
from velveteen import education, enrollment, scheduling as s
from velveteen.catalog import SPLITS
from velveteen.config import TrainingConfig
from velveteen.dataset import PreparedDataset, canonical_json
from velveteen.federation import create_contribution
from velveteen.identity import create_identity
from velveteen.peer_transport import _bundle_manifest


def participants(n):
    return {enrollment.digest(["agent", i]): 12 for i in range(n)}


PARENT = enrollment.digest("exact parent")


def test_deterministic_balanced_groups_and_subdivision():
    caps = participants(64)
    first = s.schedule(PARENT, 0, caps, start=10, group_size=3, batch=2)
    assert first == s.schedule(PARENT, 0, dict(reversed(caps.items())), start=10, group_size=3, batch=2)
    assert len(first["groups"]) == 22 and {len(group) for group in first["groups"]} == {2, 3}
    assert sorted(a for g in first["groups"] for a in g) == sorted(caps)
    jobs = list(first["assignments"].values())
    assert len({j["id"] for j in jobs}) == 64
    for lane in range(24):
        offsets = sorted(j["offset"] for j in jobs if j["lane"] == lane)
        assert len(offsets) in (2, 3) and offsets == list(range(0, 24 * len(offsets), 24))
    assert len(canonical_json(first["spec"])) < 16384
    shrunk = s.schedule(PARENT, 0, participants(9), start=10, group_size=3)
    assert len(shrunk["groups"]) == 3
    with pytest.raises(ValueError, match="subdivide"):
        s.schedule(PARENT, 0, participants(65), start=10)
    with pytest.raises(ValueError, match="page"):
        s.schedule(PARENT, 0, caps, start=10, shard="f")
    with pytest.raises(ValueError):
        s.schedule(PARENT, 0, caps, start=10, batch=True)


def test_late_slow_disappearing_and_reconnected_workers():
    original = s.schedule(PARENT, 0, participants(12), start=10, group_size=3, lease_seconds=20, reserve=3)
    lost, *other = original["groups"]
    done = [a for g in other for a in g]
    live = original["reserve"]
    assert s.reassign(original, 29, done, live) == original
    assert s.reassign(original, 30, done, []) == original
    replaced = s.reassign(original, 30, done, live)
    assert replaced == s.reassign(original, 30, done[::-1], live[::-1])
    assert replaced == s.restore(original["spec"], replaced["events"])
    assert all(original["assignments"][a] == replaced["assignments"][a] for a in done)
    assert not set(lost) & replaced["assignments"].keys()
    assert sorted(replaced["groups"][0]) == sorted(live)
    for former, new in zip(lost, replaced["groups"][0], strict=True):
        task = original["assignments"][former]
        assert s.claim(original, former, task["id"], 0, 29) == task
        for book, owner, attempt, now in ((original, former, 0, 30), (replaced, former, 0, 32),
                                          (replaced, new, 0, 32), (replaced, new, 1, 50)):
            with pytest.raises(ValueError, match="claim"):
                s.claim(book, owner, task["id"], attempt, now)
        new_task = s.claim(replaced, new, task["id"], 1, 31)
        assert all(new_task[k] == task[k] for k in ("lane", "offset", "windows", "group", "batch", "steps"))
    with pytest.raises(ValueError, match="replacement"):
        s.reassign(original, 30, done, lost)
    with pytest.raises(ValueError, match="duplicate"):
        s.reassign(original, 30, done, live * 2)
    restored = s.renew(original, lost[0], 28)
    with pytest.raises(ValueError, match="renew"):
        s.renew(restored, lost[0], 29)
    with pytest.raises(ValueError, match="renew"):
        s.renew(original, lost[0], 30)
    assert s.reassign(restored, 30, done, live)["groups"][0][0] == lost[0]
    with pytest.raises(ValueError, match="out-of-order"):
        s.reassign(restored, 27, done, live)


def test_capacity_is_private_and_never_waives_policy():
    options = dict(seconds_per_step=2, lease_seconds=40, threads=2, memory_mib=256,
                   storage_mib=100, payload_kib=1024, bandwidth_kib=1024, thermal_headroom=5)
    assert s.capacity(20, **options) == 15
    assert s.capacity(12, **options) == 12
    assert s.capacity(20, **options, availability=.5) == 7
    for change in (dict(threads=0), dict(enabled=False), dict(bandwidth_kib=1), dict(memory_mib=10),
                   dict(storage_mib=2), dict(thermal_headroom=0), dict(queue_depth=1)):
        assert s.capacity(20, **{**options, **change}) == 0
    with pytest.raises(ValueError):
        s.capacity(20, **{**options, "seconds_per_step": float("nan")})
    first = s.schedule(PARENT, 0, participants(6), start=0, reserve=2)
    deferred = first["reserve"]
    second = s.schedule(PARENT, 0, participants(9), start=5, reserve=2, waiting=dict.fromkeys(deferred, 1))
    assert set(deferred) <= second["assignments"].keys()
    # Reserve with a smaller budget may not take over a larger fixed allocation.
    caps = participants(6)
    caps[deferred[0]] = 10
    limited = s.schedule(PARENT, 0, caps, start=0, reserve=2)
    assert limited == s.reassign(limited, 300, [], [deferred[0]])


def enrolled(lab, root, n):
    network, issuer = transitioned(lab, root)
    policy = network.education
    proofs, keys = {}, {}
    for i in range(n):
        key = root / f"worker-{i}"
        agent = create_identity(key)["agent_id"]
        proofs[agent] = enrollment.authorize(policy, issuer, 0, enrollment.request(policy, key, 0))
        keys[agent] = key
    return policy, proofs, keys


def test_reassigned_signed_lesson_and_stale_grants(lab, tmp_path):
    p, grants, keys = enrolled(lab, tmp_path, 4)
    book = s.schedule(lab.active["model_id"], 0, dict.fromkeys(grants, 2), start=0,
                      lease_seconds=10, reserve=1, batch=2)
    former, *others = book["assignments"]
    new = book["reserve"][0]
    replacement = s.reassign(book, 10, others, [new])
    original = s.lesson(book, lab.active, former, p, grants[former])
    plan = s.lesson(replacement, lab.active, new, p, grants[new])
    assert plan["assignment_id"] == original["assignment_id"] and plan["attempt"] == 1
    assert plan["offset"] == original["offset"] and plan["lane"] == original["lane"]
    with pytest.raises(ValueError):
        s.lesson(replacement, lab.active, former, p, grants[former])
    with pytest.raises(ValueError):
        s.lesson(replacement, lab.active, new, p, grants[former])
    fixture = PreparedDataset(lab.book.train_documents, lab.book.validation_documents,
                              {"dataset_id": SPLITS[plan["reader"]]})
    material = education.make_lesson(p, lab.active, plan, fixture, lab.tokenizer, Event())
    old = education.make_lesson(p, lab.active, original, fixture, lab.tokenizer, Event())
    assert all((a == b).all() for a, b in zip(material[1], old[1], strict=True))
    create_contribution(base_run=lab.seed, dataset_dir=tmp_path, identity_path=keys[new], agent_name="fixture",
                        training_config=TrainingConfig(steps=2, batch_size=2, learning_rate=5e-5,
                            grad_clip=.5, num_threads=1), output_dir=tmp_path/"reassigned",
                        network_parent_id=lab.active["model_id"], lesson=material)
    manifest = _bundle_manifest(tmp_path/"reassigned", verify_delta=True)
    assert s.verify_assignment(replacement, lab.active, p, grants[new], manifest) == plan
    for override in ({"dataset_id": PARENT}, {"parent_checkpoint_id": PARENT},
                     {"training_config": {**manifest["training_config"], "steps": 1, "batch_size": 4}}):
        with pytest.raises(ValueError):
            s.verify_assignment(replacement, lab.active, p, grants[new], {**manifest, **override})
    with pytest.raises(ValueError):
        s.verify_assignment(book, lab.active, p, grants[new], manifest)
    bad = deepcopy(replacement)
    bad["assignments"][new]["offset"] += 1
    with pytest.raises(ValueError, match="conflicting"):
        s.lesson(bad, lab.active, new, p, grants[new])
    late = {**lab.active, "generation": 4, "model_id": PARENT}
    with pytest.raises(ValueError, match="stale"):
        s.lesson(replacement, late, new, p, grants[new])
    with pytest.raises(ValueError):
        s.lesson(s.schedule(PARENT, 4, {new: 1}, start=1), late, new, p, grants[new])


def test_authenticated_counts_merge_without_skipping_excluded_ranges(lab, tmp_path):
    p, grants, _ = enrolled(lab, tmp_path, 51)
    caps = dict.fromkeys(grants, 12)
    book = s.schedule(lab.active["model_id"], 0, caps, start=0, group_size=4, batch=2)
    excluded = book["groups"][0][0]
    lane = str(book["assignments"][excluded]["lane"])
    del grants[excluded]
    parts = [s.summarize(book, lab.active, p, {a: grants[a] for a in group if a in grants},
                         first_group=i, stop_group=i+1) for i, group in enumerate(book["groups"])]
    root = s.merge_summaries([s.merge_summaries(parts[:5]), s.merge_summaries(parts[5:])])
    assert root == s.summarize(book, lab.active, p, grants)
    assert len(canonical_json(root)) < 2048 and root["count"] == 50
    assert root["lanes"][lane][1] > 24 and root["lanes"][lane][2] == 0
    progress = s.advance_summary(lab.active, p, root, [3, 3], [3, 3])
    assert progress == s.advance(book, lab.active, p, grants, [3, 3], [3, 3])
    assert progress["tokens"] == 50 * 24 * 128 and progress["cursors"][lane] == 0
    assert len(progress["cursors"]) == 24
    for bad in ([parts[0], parts[0]], parts[1::-1], [parts[0], parts[2]], [parts[0], {**parts[1], "count": -1}]):
        with pytest.raises(ValueError):
            s.merge_summaries(bad)
    with pytest.raises(ValueError, match="incomplete"):
        s.advance_summary(lab.active, p, parts[0], [3, 3], [3, 3])
    with pytest.raises(ValueError, match="retention"):
        s.advance_summary(lab.active, p, root, [3, 3], [2, 5])
    nxt = {**lab.active, "model_id": PARENT, "generation": 1, "education": progress}
    fresh = s.schedule(PARENT, 1, caps, start=10, cursors=progress["cursors"])
    with pytest.raises(ValueError, match="baseline"):
        s.advance(fresh, nxt, p, grants, [4, 4], [4, 4])
    promoted = s.advance(fresh, nxt, p, grants, [3, 3], [4, 4])
    assert promoted["stage"] == 1 and not any(promoted["cursors"].values())


def test_independent_prefix_pages_and_authenticated_cross_page_merge(lab, tmp_path):
    p, grants, _ = enrolled(lab, tmp_path, 32)
    rows, prior = [], {}
    for prefix in sorted({a[7] for a in grants}):
        accepted = {a: lease for a, lease in grants.items() if a[7] == prefix}
        book = s.schedule(lab.active["model_id"], 0, dict.fromkeys(accepted, 4), start=0,
                          shard=prefix, prior=prior)
        row = s.summarize(book, lab.active, p, accepted)
        rows.append(row)
        prior.update({k: span[1] for k, span in row["lanes"].items()})
    root = s.merge_summaries(rows)
    assert root["count"] == 32
    assert sum(s.advance_summary(lab.active, p, root, [0, 0], [0, 0])["cursors"].values()) == 128
    with pytest.raises(ValueError):
        s.merge_summaries([rows[1], rows[0]])
    with pytest.raises(ValueError):
        s.merge_summaries([rows[0], {**rows[0], "schedule": PARENT}])


def test_signed_holochain_availability_page_and_stop(lab, tmp_path):
    import json
    from velveteen.peer_transport import _peer_profile

    policy, proofs, keys = enrolled(lab, tmp_path, 1)
    agent, = proofs
    prefix = agent[7]

    class Client:
        rows = []
        missing = 0

        def local_agent_pubkey(self):
            return "bound"

        def call(self, operation, **kwargs):
            if operation == "profiles-by-id":
                assert kwargs["agent_ids"] == [agent]
                return [{"profile": _peer_profile(identity_path=keys[agent], holochain_agent_pubkey="bound"),
                         "holochain_agent_pubkey": "bound"}]
            if operation == "discovery-publish-v1":
                item = kwargs["item"]
                self.rows.append(dict(key=item["key"], body=json.loads(item["body_json"]), author="bound"))
                return True
            assert operation == "discovery-page-v1" and kwargs["prefix"] == prefix
            return dict(**kwargs, rows=self.rows, links=len(self.rows)+self.missing,
                        overflow=False, split=False, missing=self.missing)

    client, control = Client(), Event()
    args = (client, lab.active, policy)
    control.set()
    with pytest.raises(InterruptedError):
        s.publish_offer(*args, keys[agent], proofs[agent], 8, control=control)
    control.clear()
    assert s.publish_offer(*args, keys[agent], proofs[agent], 8, control=control)
    assert not s.publish_offer(*args, keys[agent], proofs[agent], 8, control=control)
    assert s.read_offers(*args, prefix)[1] == {agent: {"steps": 8, "lease": proofs[agent]}}
    assert set(client.rows[0]["body"]) == {"steps", "lease", "proof"}
    client.missing = 1
    assert s.read_offers(*args, prefix)[1] == {}
    client.missing = 0
    client.rows[0]["author"] = "alien"
    assert s.read_offers(*args, prefix)[1] == {}
    client.rows[0]["author"] = "bound"
    client.rows[0]["body"]["steps"] = 10
    assert s.read_offers(*args, prefix)[1] == {}


def test_completed_work_survives_takeover_but_conflicting_inventories_do_not(lab, tmp_path):
    p, grants, _ = enrolled(lab, tmp_path, 8)
    base = s.schedule(lab.active["model_id"], 0, dict.fromkeys(grants, 4), start=0, reserve=2,
                      lease_seconds=20, batch=2, group_size=3)
    completed = base["groups"][0]
    old = [s.lesson(base, lab.active, a, p, grants[a]) for a in completed]
    changed = s.reassign(base, 20, completed, base["reserve"][:1])
    assert old == [s.lesson(changed, lab.active, a, p, grants[a]) for a in completed]
    new = s.reassign(changed, 21, completed, changed["reserve"])
    assert old == [s.lesson(new, lab.active, a, p, grants[a]) for a in completed]
    with pytest.raises(ValueError):
        s.reassign(changed, 21, [], changed["reserve"])
    original_group = s.summarize(base, lab.active, p, {a: grants[a] for a in completed}, stop_group=1)
    replaced_group = s.summarize(new, lab.active, p, {a: grants[a] for a in new["groups"][1]}, first_group=1)
    with pytest.raises(ValueError, match="overlapping"):
        s.merge_summaries([original_group, replaced_group])
    renewed_group = s.summarize(new, lab.active, p, {a: grants[a] for a in completed}, stop_group=1)
    assert s.merge_summaries([renewed_group, replaced_group])["count"] == 6
