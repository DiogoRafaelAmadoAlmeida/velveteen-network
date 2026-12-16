"""Simulate delayed DHT views. No shared state is used in the native drill."""
import pytest

from velveteen import discovery as d
from velveteen.enrollment import digest


ROOT = digest("applications, issuer 8, epoch 31")


class Views:
    def __init__(self):
        self.calls = []
        self.rows = {}
        self.splits = set()
        self.missing = set()

    def call(self, operation, *, address, prefix):
        assert operation == "discovery-page-v1" and address == ROOT
        self.calls.append(prefix)
        return {"address": address, "prefix": prefix, "split": prefix in self.splits,
                "overflow": False, "links": len(self.rows.get(prefix, [])) + int(prefix in self.missing),
                "missing": int(prefix in self.missing), "rows": self.rows.get(prefix, [])}


def row(key, payload="hello", author="author"):
    return {"key": "sha256:" + key.ljust(64, "0"), "author": author,
            "body": {"application_v1": payload}}


def test_dropped_delayed_duplicate_out_of_order_links_and_early_additions():
    net = Views()
    net.rows["b"] = [row("bd"), row("b5"), row("bd")]
    net.missing.add("b")
    first = d.page(net, ROOT, "b")
    assert first.pending and first.next_prefix == "b"
    assert first.rows == [row("b5"), row("bd")]
    net.missing.clear()
    net.rows["b"] = [row("bd"), row("ba"), row("b5")]
    second = d.page(net, ROOT, first.next_prefix)
    assert second.rows == [row("b5"), row("ba"), row("bd")]
    assert second.next_prefix == "c"
    net.rows["b"].append(row("b1"))
    # Empty observations cannot certify absence. Revisit all partitions on wrap.
    cursor = second.next_prefix
    for _ in range(15):
        cursor = d.page(net, ROOT, cursor).next_prefix
    assert cursor == "b"
    assert d.page(net, ROOT, cursor).rows[0] == row("b1")
    assert len(net.calls) == 18


def test_split_retains_parent_entries_and_walks_children_before_successor():
    net = Views()
    net.rows["e"] = [row("e9")]
    net.splits.update({"e", "ef"})
    first = d.page(net, ROOT, "e")
    assert first.rows == [row("e9")] and first.next_prefix == "e0"
    assert d.page(net, ROOT, "ef").next_prefix == "ef0"
    assert d.page(net, ROOT, "eff").next_prefix == "f"
    assert d.page(net, ROOT, "f").next_prefix == "0"


def test_reject_conflicts_saturation_wrong_prefix_or_truncation():
    net = Views()
    for rows in ([row("c"), row("c", "different")], [row("c"), row("c", author="b")],
                 [row("d")], [row("c")] * (d.PAGE_SIZE + 1)):
        net.rows["c"] = rows
        with pytest.raises(ValueError):
            d.page(net, ROOT, "c")


def test_concurrent_overflow_descends_native_tag_ranges_then_physical_children():
    class Flooded(Views):
        def call(self, operation, *, address, prefix):
            page = super().call(operation, address=address, prefix=prefix)
            if prefix in {"e", "e:e9"}:
                page.update(links=24, overflow=True, split=True)
            return page

    net = Flooded()
    net.rows["e:e97"] = [row("e97")]
    net.rows["e:ef"] = [row("ef6")]
    assert d.page(net, ROOT, "e").next_prefix == "e:e0"
    assert d.page(net, ROOT, "e:e9").next_prefix == "e:e90"
    assert d.page(net, ROOT, "e:e97").rows == [row("e97")]
    assert d.page(net, ROOT, "e:e9f").next_prefix == "e:ea"
    assert d.page(net, ROOT, "e:ef").next_prefix == "e0"
    net.rows["e:ef" + "0"*62] = [row("ef")]
    assert d.lookup(net, ROOT, row("ef")["key"]) == row("ef")
    assert net.calls[-3:] == ["e", "e:ef"+"0"*62, "ef"]
    for bad in ("", "X", "0:0", "0:1", "ef:efx", "0"*65, None):
        with pytest.raises(ValueError):
            d.page(net, ROOT, bad)


def test_refuse_truncated_wrong_address_and_inconsistent_flags():
    class Broken(Views):
        def call(self, *args, **kwargs):
            return {**super().call(*args, **kwargs), **self.patch}

    net = Broken()
    for patch in ({"address": digest("other")}, {"links": 2}, {"missing": -1},
                  {"prefix": "7"}, {"overflow": True}, {"links": False}):
        net.patch = patch
        with pytest.raises(ValueError):
            d.page(net, ROOT, "1")


def test_no_cross_level_conflicts_or_pending_resolution():
    net = Views()
    net.splits.add("a")
    net.rows["a"] = [row("a1")]
    net.rows["a1"] = [row("a1", "wrong")]
    with pytest.raises(ValueError, match="conflicting"):
        d.lookup(net, ROOT, row("a1")["key"])
    net.missing.add("a")
    with pytest.raises(ValueError, match="missing"):
        d.lookup(net, ROOT, row("a1")["key"])


def test_legacy_happ_hashes_and_capability_isolation(tmp_path, monkeypatch):
    from pathlib import Path
    from hashlib import sha256
    from velveteen import holochain_bridge as bridge

    root = Path(__file__).resolve().parents[1]
    expected = {"network": "09d49f70a66ae6ce7bc0845693950b565d099b0398868374b75eb18ee1525d7c",
                "learning": "4c5397bc04e118af83ef83a90764bf48fe6532174e66ee1f6a7b53d5d4934e64",
                "sync": "18923af484a9383026045c89eae788a895cecaf845d492b732b35d9373050662"}
    for kind, checksum in expected.items():
        assert sha256((root / "holochain/happ" / f"velveteen_{kind}.happ").read_bytes()).hexdigest() == checksum
    token = tmp_path / "disposable.token"
    bridge.write_secret_file(token, "dGVzdA==")
    calls = []
    monkeypatch.setattr(bridge, "call_holochain", lambda req: calls.append(req["signing_credentials_file"]))
    client = bridge.HolochainClient(admin_url="ws://127.0.0.1:1", app_url="ws://127.0.0.1:2", token_file=token)
    for op in ("list-peer-profiles", "profiles-by-id", "discovery-page-v1", "list-peer-profiles"):
        client.call(op)
    assert len(set(calls)) == 3 and calls[0] == calls[3]
    for op in ("discovery-publish-v1", "publish-generation-vote", "keyed-profile-v1"):
        with pytest.raises(ValueError, match="not a retryable"):
            bridge.read_index(client, op)


class MemoryIndex:
    """Synthetic partition model. Calls deliberately exclude global discovery and legacy votes."""
    def __init__(self):
        self.items, self.profiles, self.max_page, self.reads = {}, [], 0, 0

    def as_agent(self, author):
        import json
        net = self

        class Agent:
            def local_agent_pubkey(self):
                return author

            def call(self, op, **args):
                if op == "profiles-by-id":
                    assert 0 < len(args["agent_ids"]) <= 16
                    return [r for r in net.profiles if r["profile"]["agent_id"] in args["agent_ids"]]
                if op == "keyed-profile-v1":
                    net.profiles.append({"holochain_agent_pubkey": author, "profile": args["profile"]})
                    return {}
                if op == "discovery-publish-v1":
                    item = args["item"]
                    rows = net.items.setdefault((item["address"], item["prefix"]), [])
                    if len(rows) >= 8:
                        return False
                    rows.append({"key": item["key"], "author": author, "body": json.loads(item["body_json"])})
                    return True
                assert op == "discovery-page-v1"
                rows = net.items.get((args["address"], args["prefix"]), [])
                net.max_page = max(net.max_page, len(rows))
                net.reads += 1
                return dict(**args, rows=rows[::-1], split=len(rows) >= 8, missing=0,
                            links=len(rows), overflow=False)

        return Agent()


def test_synthetic_growth_beyond_legacy_global_guard():
    network = MemoryIndex()
    sender = network.as_agent("one synthetic sender")
    for i in range(10_129):
        assert d.publish(sender, ROOT, digest(i), {"n": i})
    assert network.max_page == 8
    seen = set()
    cursor = "0"
    while True:
        result = d.page(sender, ROOT, cursor)
        seen.update(record["body"]["n"] for record in result.rows)
        cursor = result.next_prefix
        if cursor == "0":
            break
    assert seen == set(range(10_129))
    before = network.reads
    assert d.lookup(sender, ROOT, digest(10_128))["body"] == {"n": 10_128}
    assert network.reads - before < 8


def test_redundant_quorum_with_primary_offline_and_signed_nonrenewal(tmp_path):
    import json
    from pathlib import Path
    from velveteen import enrollment as en, coordination as hc
    from velveteen.education import policy_for
    from velveteen.identity import create_identity
    from velveteen.synchronization import SyncPolicy

    raw = json.loads((Path(__file__).resolve().parents[1] /
                      "evidence/continuous-education-v1/network.json").read_text())["policy"]
    keys = [tmp_path / f"member-{i}" for i in range(7)]
    ids = [create_identity(k)["agent_id"] for k in keys]
    members = sorted(ids[:2])
    raw.update(members=members, education_policy=policy_for(members))
    old = SyncPolicy.parse(raw)
    for replicas in (2, 5, True):
        with pytest.raises(ValueError):
            en.check_proposal(old, en.proposal(old, old.seed, ids[2:6], rate_seconds=60, replicas=replicas))
    change = en.proposal(old, old.seed, ids[2:6], rate_seconds=60, replicas=4)
    signatures = [en.endorse(old, old.seed, change, key) for key in keys[:2]]
    p = en.upgrade(old, change, signatures).education
    with pytest.raises(ValueError):
        en.upgrade(old, {**change, "prefix_index_v1": 1}, signatures)
    net = MemoryIndex()
    clients = {agent: net.as_agent(key.name) for key, agent in zip(keys, ids)}
    for k, agent in zip(keys[2:], ids[2:]):
        assert d.register(clients[agent], k) == agent
    member, key = ids[-1], keys[-1]
    client = clients[member]
    body = hc.apply(client, p, key, 0)
    primary = body["issuer"]
    delegates = en.registrars(p, member)[1:]
    for actor in delegates:
        k, voter = keys[ids.index(actor)], clients[actor]
        page, items = hc.pending_page(voter, p, k, 0, primary, member[7])
        assert member in items and not page.pending
        assert en.fetch(client, p, member, 0) is None
        assert hc.grant(voter, p, k, 0, member)
        assert not hc.grant(voter, p, k, 0, member)
    proof = en.fetch(client, p, member, 0)
    en.verify(p, member, 31, proof)
    from velveteen import education as ed
    plan = ed.assignment(p, old.seed, member, 1, 1, lease=proof)
    source = ed.provenance(plan)["source"]
    assert len(source) <= 500 and ed.proof_from({"dataset_source": source}) == proof
    for epoch, invalid in ((0, proof[:192]*3), (0, proof[:-192]), (32, proof)):
        with pytest.raises(ValueError):
            en.verify(p, member, epoch, invalid)
    address = d.directory(p, "contributions", old.seed["model_id"])
    d.publish(client, address, member, {"lease": proof, "id": digest("off-DHT payload")})
    assert d.authorized_page(client, p, "contributions", old.seed, member[7])[1][0]["key"] == member
    assert not d.authorized_page(client, p, "providers", old.seed, member[7])[1]
    hc.apply(client, p, key, 32)
    for actor in delegates:
        k, voter = keys[ids.index(actor)], clients[actor]
        assert hc.nonrenewal(client, p, 0, member) is None
        assert hc.revoke(voter, p, k, 0, member)
        with pytest.raises(ValueError, match="revoked"):
            hc.grant(voter, p, k, 32, member)
    assert hc.nonrenewal(client, p, 32, member) == 0
    assert en.fetch(client, p, member, 32) is None
    en.verify(p, member, 31, proof)


def test_incremental_retrieval_requires_exact_link_hashes_and_rechecks_empty_pages():
    class Reader:
        def __init__(self):
            self.discovery_snapshots = {}
            self.stamp = ["hash-a"]
            self.fetches = 0

        def call(self, operation, *, address, prefix, known=None):
            assert operation == "discovery-page-v1"
            same = known == self.stamp
            if not same:
                self.fetches += 1
            return {"address": address, "prefix": prefix, "overflow": False,
                    "actions": self.stamp, "unchanged": same, "missing": 0, "split": False,
                    "links": len(self.stamp),
                    "rows": [] if same or not self.stamp else [row(prefix, self.stamp[0])]}

    source = Reader()
    first = d.page(source, ROOT, "2").rows
    first[0]["body"].clear()
    assert d.page(source, ROOT, "2").rows == [row("2", "hash-a")]
    assert source.fetches == 1
    source.stamp = ["hash-b"]
    assert d.page(source, ROOT, "2").rows == [row("2", "hash-b")]
    assert source.fetches == 2
    source.stamp = []
    assert d.page(source, ROOT, "2").rows == []
    source.stamp = ["hash-b"]
    for i in range(40):
        d.page(source, digest(i), "0")
    assert len(source.discovery_snapshots) == 32


def test_index_operator_examples_parse_and_never_target_packaged_paths():
    from pathlib import Path
    import re
    import shlex
    import subprocess
    from scripts.enroll import parser
    from scripts.ci.build_discovery import build

    root = Path(__file__).resolve().parents[1]
    with pytest.raises(ValueError):
        build(root / "holochain/happ")
    guide = (root / "SHARDED_DISCOVERY.md").read_text()
    seen = set()
    for block in re.findall(r"```sh\n(.*?)```", guide, re.S):
        subprocess.run(["bash", "-n"], input=block, text=True, check=True)
        for line in block.splitlines():
            if line.startswith("python scripts/enroll.py "):
                example = line.replace("${G:?}", "0").replace("$G", "0")
                seen.add(parser().parse_args(shlex.split(example)[2:]).command)
    assert seen == {"bind-sharded", "request", "pending", "grant", "verify"}


def test_public_native_trial_replays_signatures_and_rejects_misreported_outcomes():
    from copy import deepcopy
    import json
    from scripts.ci.verify_discovery import REPORT, verify

    trial = json.loads(REPORT.read_text())
    result = verify(trial)
    assert result["trained_generations"] == 0
    assert result["observed_split"] == [8, 1]
    assert result["grant_seconds"] == 42.851
    assert trial["runner_sha256"] == "31a656455a819154308db6f133ccd726eb6ba1d16891b16fbd75d7ce415636c1"
    assert trial["happ_sha256"] == "7e7da381c8f1531a8a5d3b552bc1cc23472b61c97211a81595199f6dc377264e"
    for field in ("grant", "refusal", "agreement", "split", "timing"):
        invalid = deepcopy(trial)
        if field == "grant":
            invalid["lease"] = trial["nonrenewal"]["signature"]
        elif field == "refusal":
            invalid["nonrenewal"]["signature"] = trial["lease"]
        elif field == "agreement":
            invalid["charter"]["education_policy"]["issuance_period_seconds"] += 1
        elif field == "split":
            invalid["events"][-2]["parent_rows"] = 7
        else:
            invalid["events"][-1]["seconds"] = 0
        with pytest.raises(ValueError):
            verify(invalid)
