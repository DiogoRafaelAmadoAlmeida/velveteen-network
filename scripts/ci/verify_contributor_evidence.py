"""Verify both validators' signed measurements in public acceptance reports.

The reports identify disposable test validators. They are not a trust policy for
another network. Counterfactual and observed hashes are test observations, not votes.
"""
import argparse
import json
from pathlib import Path

from velveteen.generations import _id, verify_approvals
from velveteen.identity import agent_id_from_public_key
from velveteen.synchronization import DYNAMIC_POLICY, RoundPolicy, _model_id


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def verify_record(record, members, generation, parent):
    manifest = record["manifest"]
    require(manifest["generation"] == generation and manifest["parent_model_id"] == parent,
            "unexpected generation or parent")
    require(manifest["model_id"] == _model_id(manifest) and _id(manifest["weight_hash"]),
            "model identity mismatch")
    policy = RoundPolicy(**manifest["round_policy"])
    require(manifest["policy"] == DYNAMIC_POLICY and manifest["aggregation"] == "uniform-mean-model-delta-v1",
            "unexpected approval or aggregation policy")
    verify_approvals(manifest, record["approvals"], members)
    rows = manifest["contributors"]
    authors = {r["agent_id"]: r["contribution_id"] for r in rows}
    require(2 <= len(rows) <= policy.max_contributors and len(authors) == len(set(authors.values())) == len(rows)
            and list(authors) == sorted(authors) and all(_id(x) for x in [*authors, *authors.values()]),
            "invalid contributor list")
    return authors


def verify_single(report):
    deep = "approved" in report
    record = report["approved"] if deep else report
    members = {agent_id_from_public_key(bytes.fromhex(r["public_key"])) for r in record["approvals"]}
    manifest = record["manifest"]
    if deep:
        require(report["synthetic_generations"] == 100 and report["genuinely_trained_generations"] == [101],
                "incorrect depth trial labels")
        author = report["contributor"]
        require(set(report["activated"]) == members | {author}
                and set(report["activated"].values()) == {manifest["weight_hash"]}, "activation mismatch")
        parent = report["parent_model_id"]
    else:
        author = report["excluded_for_counterfactual"]
        require(_id(report["without_only_this_contributor"])
                and report["without_only_this_contributor"] != manifest["weight_hash"],
                "no counterfactual difference")
        parent = manifest["parent_model_id"]
    authors = verify_record(record, members, 101 if deep else 4, parent)
    require(author not in members and author in authors, "expected a non-voting contributor")
    return manifest["model_id"], authors[author]


def verify_pair(first, second):
    members = {first["validator"], second["validator"]}
    third = first["third_contributor"]
    outsiders = {first["contributor"], second["contributor"]}
    require(len(outsiders) == 2 and not outsiders & members and third in outsiders
            and third == second["third_contributor"], "missing distinct external identities")
    parent = first["generations"][0]["manifest"]["parent_model_id"]
    baseline = first["generations"][0]["manifest"]
    seen = set()
    hashes = {}
    records = [report["generations"] + [{"manifest": report["phase_f_approved"],
                                         "approvals": report["phase_f_approvals"]}]
               for report in (first, second)]
    require(all(len(chain) == 9 for chain in records), "incomplete trial")
    for generation, (left, right) in enumerate(zip(*records, strict=True), 1):
        manifest = left["manifest"]
        require(manifest == right["manifest"], "validators disagree on the manifest")
        require(all(manifest[key] == baseline[key] for key in
                    ("architecture", "tokenizer_id", "round_policy", "evaluation_dataset_ids", "version")),
                "policy or architecture changed")
        for record in (left, right):
            authors = verify_record(record, members, generation, parent)
        require(not seen.intersection(authors.values()), "replayed update")
        seen.update(authors.values())
        require(members <= authors.keys(), "missing validator fixture")
        if generation <= 3:
            require(set(authors) == members, "unexpected early contributor")
        elif generation == 4:
            require(set(authors) == members | {third}, "missing third participant in V4")
        elif generation in (5, 8):
            require(set(authors) == members | outsiders, "missing simultaneous contributions")
        elif generation in (6, 7):
            require(third in authors, "interrupted autonomous participation")
        hashes[str(generation)] = manifest["weight_hash"]
        parent = manifest["model_id"]
    require(first["v4_without_contributor"] == second["v4_without_contributor"]
            and _id(first["v4_without_contributor"]) and first["v4_without_contributor"] != hashes["4"],
            "counterfactual weight comparison failed")
    faults = first["faults"] | second["faults"]
    expected = {"stale": "different base checkpoint", "expired": "timestamp", "harmful": "holdout",
                "corrupt": "hash", "duplicate": "multiple distinct"}
    require(faults.keys() == expected.keys(), "missing fault fixture")
    for report in (first, second):
        require(report["v4_with_contributor"] == hashes["4"], "different V4 weights")
        require(report["observer_final"] == records[0][7]["manifest"]["model_id"], "V8 model mismatch")
        observed = report["contributor_activated_weights"]
        required = {"5", "7", "8", "9"}
        if report["contributor"] == third:
            required.add("4")
        require(required <= observed.keys() and all(hashes[k] == v for k, v in observed.items()),
                "contributor activation mismatch")
        for kind, ids in faults.items():
            require(len(set(ids)) == (2 if kind == "duplicate" else 1), "wrong number of fault submissions")
            for cid in ids:
                rejection = report["excluded"][cid]
                require(cid not in seen and rejection["status"] in {"excluded", "rejected"}
                        and expected[kind] in rejection["reason"].lower(), f"missing {kind} rejection evidence")
    return parent, hashes["9"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    paths = parser.parse_args().reports
    reports = [json.loads(p.read_bytes()) for p in paths]
    if len(reports) == 2 and "generations" in reports[0]:
        print("Verified both reports through V9", *verify_pair(*reports))
    else:
        for path, report in zip(paths, reports, strict=True):
            print("Verified", path, *verify_single(report))
