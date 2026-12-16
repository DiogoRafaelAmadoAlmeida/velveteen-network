"""Offline schedules and memory bounds. Population fixtures use real issuer signatures."""
from weakref import WeakSet

import pytest

from test_continuous_education import lab
from test_enrollment import transitioned
from velveteen import authority, enrollment, scheduling
from velveteen.identity import load_identity
from velveteen.open_schedule import books, fold, split_pages
from velveteen.parallel_reduction import OPEN_RULES
from velveteen.prefix_reduction import PrefixMetadata


def identity(prefix):
    return "sha256:" + prefix.ljust(64, "0")


def signed(policy, key, agent, steps, generation=0):
    # Synthetic identifiers have no training keys. Exercise the exact grant
    # verifier without running a registrar, network or tensor workload.
    statement = enrollment.statement(policy, agent, generation)
    proof = enrollment.sign(key, "velveteen-lease-v1", statement)
    return {"lease": proof, "steps": steps}


def test_extreme_skew_preserves_all_immediate_unary_branches():
    common = "a"*63
    rows = {identity(common + x): x for x in "fedcba9876543210"}
    leaves = list(split_pages([("a", rows)], 1))
    assert leaves == [(common+x, {identity(common+x): x}) for x in "0123456789abcdef"]
    calls = []

    def reduce(prefix, children):
        assert list(children) == sorted(children)
        assert all(child[:-1] == prefix for child in children)
        calls.append((prefix, len(children)))
        return sum(children.values())

    assert fold(((key, len(values)) for key, values in leaves), reduce) == 16
    assert calls == [(common, 16)] + [(common[:i], 1) for i in range(62, -1, -1)]
    assert fold([("f", None)], lambda p, children: sorted(children.items())) == [("f", None)]


@pytest.mark.parametrize("prefixes", [
    [], [""], ["a", "a"], ["00", "0"], ["1", "12"], ["3", "2"], ["G"], ["A"], ["1"*65],
])
def test_malformed_overlapping_or_repeated_leaves_never_form_a_root(prefixes):
    calls = []
    with pytest.raises(ValueError):
        fold(((key, None) for key in prefixes), lambda p, rows: calls.append(p))
    assert "" not in calls
    with pytest.raises(ValueError):
        list(split_pages(((p, {identity(p): 1}) for p in prefixes), 8))


def test_pending_iterator_does_not_authorize_an_incomplete_view(lab, tmp_path):
    network, path = transitioned(lab, tmp_path)
    policy, key, agent = network.education, load_identity(path), identity("01")

    def pages():
        yield "0", {agent: signed(policy, key, agent, 6)}
        raise RuntimeError("linked target pending")

    stream = books(lab.active, policy, pages(), start=1)
    book, grants = next(stream)
    assert list(grants) == [agent] and book["groups"] == [[agent]]
    with pytest.raises(RuntimeError, match="pending"):
        next(stream)
    with pytest.raises(RuntimeError, match="pending"):
        fold(pages(), lambda *args: pytest.fail("partial root"))


def test_invalid_grants_wrong_routes_and_overflow_are_rejected(lab, tmp_path):
    network, path = transitioned(lab, tmp_path)
    policy, key = network.education, load_identity(path)
    agent, other = identity("ab"), identity("ac")
    offer = signed(policy, key, agent, 7)
    for bad in (dict(offer, steps=True), dict(offer, steps=101), {"steps": 1}, {"lease": "validator", "steps": 2},
                signed(policy, key, other, 7), signed(policy, key, agent, 7, generation=4)):
        with pytest.raises(ValueError):
            next(books(lab.active, policy, [("a", {agent: bad})], start=1))
    validator = policy["validators"][0]
    with pytest.raises(ValueError, match="reserved authority"):
        next(books(lab.active, policy, [(validator[7], {validator: dict(offer, lease="validator")})], start=1))
    for pages in ([("b", {agent: offer})], [("a", {"ab": offer})], [("a", {})]):
        with pytest.raises(ValueError):
            list(split_pages(pages, 8))
    for size in (False, 0, -1, 65):
        with pytest.raises(ValueError, match="page size"):
            next(books(lab.active, policy, [("a", {agent: offer})], start=1, page_size=size))
    parent = dict(lab.active, generation=1, education={"cursors": dict.fromkeys(map(str, range(24)), 2**63-1)})
    with pytest.raises(ValueError, match="overflow"):
        next(books(parent, policy, [("a", {agent: offer})], start=1))


def test_authenticated_layout_fold_is_deterministic_across_unequal_pages(lab, tmp_path):
    network, path = transitioned(lab, tmp_path, quota=100)
    policy, key = network.education, load_identity(path)
    charter = authority.proposal(network, lab.active, [enrollment.digest(i) for i in range(4)], rules=OPEN_RULES)
    proofs = [authority.endorse(network, lab.active, charter, k) for k in lab.keys[:2]]
    auth = authority.Authority(network, charter, proofs, rules=OPEN_RULES)
    tree = PrefixMetadata(auth, lab.active)
    a = {identity(f"a{i:02x}"): i % 9 + 1 for i in range(67)}
    b = {identity("bc"): 3}
    pages = [(p, {k: signed(policy, key, k, n) for k, n in rows.items()}) for p, rows in (("a", a), ("bc", b))]
    seen = set()

    def leaves(source):
        for book, grants in books(lab.active, policy, source, start=124, group_size=4):
            assert 0 < len(grants) <= 8 and grants.keys() == book["assignments"].keys()
            assert not seen.intersection(grants)
            seen.update(grants)
            assert all(1 <= len(group) <= 4 for group in book["groups"])
            assert book["spec"]["lease_seconds"] == 1800
            yield book["spec"]["shard"], (tree.layout(book), scheduling.summarize(book, lab.active, policy, grants))

    def combine(prefix, children):
        layouts, summaries = zip(*children.values())
        return tree.branch(prefix, layouts), scheduling.merge_summaries(summaries)

    layout, summary = fold(leaves(pages), combine)
    assert layout["prefix"] == "" and layout["assigned"] == summary["count"] == len(seen) == 68
    assert layout["reserved"]["schedule"] == summary["schedule"]
    assert seen == a.keys() | b.keys()
    progress = scheduling.advance_summary(lab.active, policy, summary, [0, 0], [0, 0])
    assert progress["tokens"] == (sum(a.values()) + sum(b.values())) * 2 * 128
    seen.clear()
    shuffled = ((p, dict(reversed(rows.items()))) for p, rows in pages)
    assert fold(leaves(shuffled), combine) == (layout, summary)


def population(parent, policy, key, size):
    """Emit 16 synthetic signable offers at a time, with no global ID list."""
    cursor = parent["education"]["cursors"]
    prior = dict.fromkeys(cursor, 0)
    live, peak, seen, pages, groups = WeakSet(), 0, 0, 0, 0

    class Count:
        def __init__(self, value):
            nonlocal peak
            self.value = value
            live.add(self)
            peak = max(peak, len(live))

    def agent(i):
        return identity(f"{i//16:03x}{i%16//8:x}{i%8:x}")

    def offers():
        for start in range(0, size, 16):
            rows = {agent(i): signed(policy, key, agent(i), 1+i%100) for i in range(start, min(start+16, size))}
            yield f"{start//16:03x}", rows

    def leaves():
        nonlocal seen, pages, groups
        for book, grants in books(parent, policy, offers(), start=10):
            assert book["spec"]["prior"] == prior and book["spec"]["cursors"] == cursor
            assert len(grants) <= 8 and grants.keys() == book["assignments"].keys()
            for owner in sorted(grants):
                assert owner == agent(seen)
                assert book["assignments"][owner]["steps"] == 1+seen%100
                seen += 1
            for task in book["assignments"].values():
                lane = str(task["lane"])
                assert task["offset"] == cursor[lane] + prior[lane]
                prior[lane] += task["windows"]
            pages += 1
            groups += len(book["groups"])
            yield book["spec"]["shard"], Count(len(grants))

    def combine(prefix, children):
        assert 1 <= len(children) <= 16 and all(k[:-1] == prefix for k in children)
        return Count(sum(child.value for child in children.values()))

    assert fold(leaves(), combine).value == seen == size
    assert sum(prior.values()) == 2 * sum(1+i%100 for i in range(size))
    return pages, groups, peak


def test_over_ten_thousand_verified_grants_with_bounded_live_payloads(lab, tmp_path):
    network, path = transitioned(lab, tmp_path, quota=10240)
    parent = dict(lab.active, generation=1, education={"cursors": {str(i): i*3 for i in range(24)}})
    pages, groups, peak = population(parent, network.education, load_identity(path), 10240)
    assert (pages, groups) == (1280, 3840)
    assert peak <= 16*4 + 2  # Four prefix digits plus the combining result and current item.
