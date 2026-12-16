"""Disposable keys. This verifies agreement and delegation, not actual training."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from test_continuous_education import lab
from test_enrollment import transitioned, certificate
from velveteen import authority as ac
from velveteen.enrollment import digest, sign
from velveteen.generations import signing_record
from velveteen.identity import create_identity, load_identity
from velveteen.synchronization import _model_id


@pytest.fixture
def delegated(lab, tmp_path):
    network, issuer = transitioned(lab, tmp_path)
    keys = {}
    for i in range(8):
        path = tmp_path / f"review-{i}"
        keys[create_identity(path)["agent_id"]] = path
    parent = lab.active
    rules = digest({"fanout": 3, "minimum": 9})
    charter = ac.proposal(network, parent, keys, rules=rules)
    approvals = [ac.endorse(network, parent, charter, key) for key in lab.keys[:2]]
    auth = ac.Authority(network, charter, approvals, rules=rules)
    return SimpleNamespace(**locals())


def decide(d, parent, kind, slot, result):
    selected = d.auth.panel(parent, kind, slot)
    required = d.charter["quorum" if kind == "final" else "work_quorum"]
    proofs = [d.auth.vote(parent, kind, slot, result, d.keys[a]) for a in selected[:required]]
    return d.auth.certify(parent, kind, slot, result, proofs)


def successor(parent):
    m = {k: parent[k] for k in ("version", "architecture", "tokenizer_id")}
    m.update(parent_model_id=parent["model_id"], generation=parent["generation"]+1,
             weight_hash=digest(["synthetic", parent["model_id"]]),
             root=digest(["result", parent["model_id"]]),
             education={"tokens": parent.get("education", {}).get("tokens", 0) + 128})
    m["model_id"] = _model_id(m)
    return m


def check(parent, manifest):
    if manifest != successor(parent):
        raise ValueError("wrong synthetic educational evidence")


def test_delegation_uses_exact_legacy_authority_and_reserves_old_approval(delegated):
    d = delegated
    key = d.lab.keys[0]
    assert ac.endorse(d.network, d.parent, d.charter, key) == d.approvals[0]
    assert signing_record(key, d.parent["model_id"], "approval") == d.approvals[0]
    with pytest.raises(ValueError, match="already recorded"):
        signing_record(key, d.parent["model_id"], "approval", digest("legacy"),
                       endorsements=d.network.education["endorsements"])
    with pytest.raises(ValueError, match="already recorded"):
        ac.endorse(d.network, d.parent, {**d.charter, "rules": digest("fork")}, key)
    with pytest.raises(ValueError, match="pinned original"):
        ac.endorse(d.network, d.parent, d.charter, d.lab.keys[2])
    with pytest.raises(ValueError, match="pinned original"):
        ac.endorse(d.network, successor(d.parent), d.charter, key)
    for approvals in [d.approvals[:1], d.approvals[:1]*2, d.approvals*2]:
        with pytest.raises(ValueError, match="both original"):
            ac.Authority(d.network, d.charter, approvals)
    for modified in ({"schema": 4}, {"size": True}, {"quorum": 2}, {"work_size": 1},
                     {"work_faults": 1}, {"generation": False}, {"eligible": sorted(d.lab.agents)},
                     {"eligible": sorted(d.keys)*2}, {"anchor": digest("fork")}, {"bad": 1},
                     {"previous": digest("changed")}, {"rules": digest("changed")}):
        with pytest.raises(ValueError):
            ac.Authority(d.network, {**d.charter, **modified}, d.approvals)
    with pytest.raises(ValueError, match="unexpected"):
        ac.Authority(d.network, d.charter, d.approvals, rules=digest("wrong local settings"))
    d.auth.charter["eligible"].clear()
    assert d.auth.charter == d.charter
    assert len(d.auth.panel(d.parent, "final", 0)) == 4


def test_atomic_transition_race_and_preexisting_legacy_vote(lab, tmp_path):
    network, _ = transitioned(lab, tmp_path)
    charter = ac.proposal(network, lab.active, [digest(i) for i in range(4)])
    key = lab.keys[0]
    def attempt(mode):
        try:
            if mode == "legacy":
                return signing_record(key, lab.active["model_id"], "approval", digest(mode),
                                      endorsements=network.education["endorsements"])
            return ac.endorse(network, lab.active, charter, key)
        except ValueError:
            return None
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(attempt, ("legacy", "authority")))
    assert sum(x is not None for x in results) == 1
    assert [attempt(mode) for mode in ("legacy", "authority")] == results
    signing_record(lab.keys[1], lab.active["model_id"], "submission", digest(1))
    with pytest.raises(ValueError, match="untouched"):
        ac.endorse(network, lab.active, charter, lab.keys[1])


def test_certificate_purpose_size_rotation_and_malformed_evidence(delegated):
    d = delegated
    auth, p = d.auth, d.parent
    assert len({tuple(auth.panel(p, "work", i)) for i in range(20)}) > 1
    assert len({tuple(auth.panel(p, "reduce", f"2/{i}")) for i in range(20)}) > 1
    for kind, slot in (("final", False), ("final", "0"), ("final", 1), ("work", -1),
                       ("work", "x"*129), ("reduce", ""), ("replace", 0)):
        with pytest.raises(ValueError):
            auth.panel(p, kind, slot)
    result = digest("test")
    cert = decide(d, p, "final", 0, result)
    assert auth.verify(p, "final", 0, result, cert) == cert
    for purpose in ("work", "reduce"):
        with pytest.raises(ValueError):
            auth.verify(p, purpose, 0, result, cert)
    for changed in [{**cert, "other": 1}, {**cert, "statement": {**cert["statement"], "slot": False}},
                    {**cert, "signatures": cert["signatures"][::-1]},
                    {**cert, "signatures": cert["signatures"][:1]*3}]:
        with pytest.raises(ValueError):
            auth.verify(p, "final", 0, result, changed)
    with pytest.raises(ValueError, match="quorum"):
        auth.certify(p, "final", 0, result, cert["signatures"][:2])
    with pytest.raises(ValueError, match="outside"):
        auth.vote(p, "final", 0, result, d.lab.keys[0])
    with pytest.raises(ValueError):
        auth.verify(p, "final", 0, digest("other"), cert)
    with pytest.raises(ValueError):
        auth.verify({**p, "model_id": digest("fork")}, "final", 0, result, cert)
    with pytest.raises(ValueError):
        auth.verify(successor(p), "final", 0, result, cert)
    unauthorized = sign(load_identity(d.lab.keys[0]), ac.BALLOT, cert["statement"])
    with pytest.raises(ValueError, match="unauthorized"):
        auth.certify(p, "final", 0, result, [*cert["signatures"][:2], unauthorized])


def test_outage_and_signed_conflicting_ballots(delegated):
    d = delegated
    auth, p = d.auth, d.parent
    result = digest("test")
    cert = decide(d, p, "work", "group-1", result)
    rows = [{"statement": cert["statement"], "signature": proof} for proof in cert["signatures"]]
    def collect(items):
        return auth.collect(p, "work", "group-1", result, items)
    assert collect([{}, rows[1], rows[1]]) is None
    assert collect([rows[1], rows[0], rows[1]]) == cert
    with pytest.raises(ValueError, match="saturated"):
        collect([rows[0]]*9)
    key = d.keys[auth.panel(p, "work", "group-1")[0]]
    forged = {**cert["statement"], "result": digest("contradiction")}
    assert collect([*rows, {**rows[0], "statement": forged}]) == cert
    # Deliberately bypass the local journal to emulate a Byzantine signer.
    with pytest.raises(ValueError, match="conflicting signed"):
        collect([*rows, {"statement": forged, "signature": sign(load_identity(key), ac.BALLOT, forged)}])
    rebooted = ac.Authority(d.network, d.charter, d.approvals)
    with pytest.raises(ValueError, match="already recorded"):
        rebooted.vote(p, "work", "group-1", digest("other"), key)


def test_rotating_finality_replay_after_failure_and_conflicting_history(delegated):
    d = delegated
    auth, p = d.auth, d.parent
    records = []
    for _ in range(4):
        m = successor(p)
        panel = auth.panel(p, "final", 0)
        assert set(panel) != set(auth.panel(m, "final", 0))
        assert not set(panel) & d.network.members
        with pytest.raises(ValueError, match="verified"):
            auth.vote(m, "final", 0, digest("premature"), d.keys[auth.panel(m, "final", 0)[0]])
        cert = decide(d, p, "final", 0, digest(m))
        records.append({"manifest": m, "certificate": cert})
        with pytest.raises(ValueError, match="evidence"):
            auth.accept(p, m, cert, lambda *_: False)
        with pytest.raises(ValueError):
            auth.accept(p, {**m, "education": {"tokens": 0}}, cert, check)
        assert auth.accept(p, m, cert, check) == m
        with pytest.raises(ValueError, match="stale"):
            auth.accept(p, m, cert, check)
        p = m
    replay = ac.Authority(d.network, d.charter, d.approvals)
    with pytest.raises(ValueError):
        replay.verify_chain(d.parent, records[1:], check)
    with pytest.raises(ValueError):
        replay.verify_chain({**d.parent, "model_id": digest("fork")}, records, check)
    assert replay.verify_chain(d.parent, iter(records), check) == p
    with pytest.raises(ValueError, match="truncated"):
        replay.verify_chain(d.parent, records[:-1], check)
    with pytest.raises(ValueError, match="verified"):
        replay.vote({**p, "education": {"tokens": 0}}, "final", 0, digest("attack"), next(iter(d.keys.values())))
    # Even an otherwise valid second quorum (beyond the assumed fault model)
    # cannot silently replace a decision by changing the evidence under the same ID.
    other = {**p, "root": digest("equivocation")}
    before = records[-2]["manifest"]
    body = auth.statement(before, "final", 0, digest(other))
    signatures = [sign(load_identity(d.keys[key]), ac.BALLOT, body)
                  for key in auth.panel(before, "final", 0)]
    forged = auth.certify(before, "final", 0, digest(other), signatures)
    with pytest.raises(ValueError, match="conflicting certified"):
        replay.verify_chain(d.parent, [*records[:-1], {"manifest": other, "certificate": forged}],
                            lambda *_: True)
    assert replay.verify_chain(d.parent, records, check) == p


def test_delegation_preserves_pre_transition_history(lab, tmp_path):
    cert = certificate(lab.policy, lab.policy.seed, lab.keys, dict.fromkeys(lab.policy.members, "validator"))
    tip = lab.policy.verify_chain([cert])
    network, _ = transitioned(lab, tmp_path, active=tip)
    assert network.verify_chain([cert]) == tip
    charter = ac.proposal(network, tip, [digest(i) for i in range(4)])
    proofs = [ac.endorse(network, tip, charter, k) for k in lab.keys[:2]]
    auth = ac.Authority(network, charter, proofs)
    assert auth.verify_chain(network.verify_chain([cert]), [], check) == tip
    with pytest.raises(ValueError, match="prefix"):
        auth.verify_chain(network.seed, [], check)
    assert lab.policy.verify_chain([cert]) == tip


def test_checkpoint_summary_requires_opt_in_and_matching_archived_evidence(lab, tmp_path):
    from copy import deepcopy
    from velveteen import authority_history as hist
    network, _ = transitioned(lab, tmp_path)
    keys = {}
    for i in range(5):
        path = tmp_path / f"hist-{i}"
        keys[create_identity(path)["agent_id"]] = path
    anchor = lab.active
    charter = ac.proposal(network, anchor, keys, summaries=True)
    approvals = [ac.endorse(network, anchor, charter, key) for key in lab.keys[:2]]
    def fresh():
        return ac.Authority(network, charter, approvals)
    d = SimpleNamespace(auth=fresh(), keys=keys, charter=charter)
    p = anchor
    records = []
    for _ in range(13):
        m = successor(p)
        cert = decide(d, p, "final", 0, digest(m))
        records.append({"manifest": m, "certificate": cert})
        d.auth.accept(p, m, cert, check)
        p = m
    parent = records[-2]["manifest"]
    voters = d.auth.panel(parent, "final", 0)
    signatures = [hist.attest(d.auth, parent, p, keys[a]) for a in voters[:3]]
    with pytest.raises(ValueError, match="quorum"):
        hist.snapshot(d.auth, parent, p, cert, signatures[:2])
    with pytest.raises(ValueError, match="signers"):
        hist.snapshot(d.auth, parent, p, cert, signatures[:1]*3)
    snapshot = hist.snapshot(d.auth, parent, p, cert, signatures)
    # A lagging peer needs the prior anchor and the last two manifests only.
    reader = fresh()
    for change in ("missing", "parent", "manifest", "prefix", "signatures", "certificate"):
        altered = deepcopy(snapshot)
        if change == "missing":
            altered.pop("prefix")
        elif change == "prefix":
            altered["prefix"][0] = digest("fabricated")
        elif change in ("manifest", "parent"):
            altered[change]["education"]["tokens"] += 1
        elif change == "signatures":
            altered["signatures"].pop()
        else:
            altered["certificate"]["signatures"].pop()
        with pytest.raises(ValueError):
            reader.restore_snapshot(anchor, altered, check)
    with pytest.raises(ValueError):
        reader.restore_snapshot(anchor, snapshot, lambda *_: False)
    assert reader.restore_snapshot(anchor, snapshot, check) == p
    assert reader.summary_only
    assert reader.history == d.auth.history
    for i, record in enumerate(records, 1):
        path = hist.proof(iter(records), 0, i)
        assert hist.verify_inclusion(reader, record["manifest"], path)
        with pytest.raises(ValueError):
            hist.verify_inclusion(reader, {**record["manifest"], "root": digest(0)}, path)
        with pytest.raises(ValueError):
            hist.verify_inclusion(reader, record["manifest"], [*path, digest(0)])
    with pytest.raises(ValueError, match="fresh reader"):
        reader.restore_snapshot(anchor, snapshot, check)
    key = keys[reader.panel(p, "final", 0)[0]]
    with pytest.raises(ValueError, match="verified"):
        reader.vote(p, "final", 0, digest("unverified"), key)
    with pytest.raises(ValueError, match="fully synchronized"):
        hist.attest(reader, parent, p, keys[voters[0]])
    assert reader.verify_chain(anchor, records, check) == p
    assert not reader.summary_only
    assert hist.attest(reader, parent, p, keys[voters[0]]) == signatures[0]
    assert reader.vote(p, "final", 0, digest(successor(p)), key)


def test_absent_history_authorization_refuses_shortcut(delegated):
    with pytest.raises(ValueError, match="unauthorized"):
        delegated.auth.restore_snapshot(delegated.parent, {}, check)


def test_sibling_work_is_balanced_even_for_a_small_pool(lab, tmp_path):
    from collections import Counter
    network, _ = transitioned(lab, tmp_path)
    reviewers = [digest(i) for i in range(4)]
    charter = ac.proposal(network, lab.active, reviewers)
    votes = [ac.endorse(network, lab.active, charter, key) for key in lab.keys[:2]]
    auth = ac.Authority(network, charter, votes)
    for kind, prefix in [("work", "/0/"), ("reduce", "abc/2/")]:
        panels = [auth.panel(lab.active, kind, prefix + str(i)) for i in range(3)]
        assert set(panels[0]).isdisjoint(panels[1])
        loads = Counter(v for panel in panels for v in panel)
        assert sorted(loads.values()) == [1, 1, 2, 2]
        assert auth.panel(successor(lab.active), kind, prefix + "0") != panels[0]
