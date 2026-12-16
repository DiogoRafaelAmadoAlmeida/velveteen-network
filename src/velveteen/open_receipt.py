"""Optional per-learner inclusion evidence, anchored to an already verified open checkpoint.

All input lists are preimages of existing signed commitments. Nothing here
authorizes activation or treats the absence of a receipt as exclusion.
"""
from .enrollment import digest
from .generations import _id
from .parallel_reduction import slot
from .prefix_reduction import _prefix, result_slot


def _preimage(row, votes, limit):
    for vote in votes.values():
        values = vote.get("evidence")
        if isinstance(values, list) and 1 <= len(values) <= limit and digest(values) == row["inputs"]:
            return values
    return None


def collect(channel, parent, prefix):
    """Read one path of certified metadata, without polling or fetching sibling payloads."""
    if not _prefix(prefix) or not channel.agent[7:].startswith(prefix):
        raise ValueError("unrelated receipt prefix")
    found = channel.certified(parent, *slot(0, 0, prefix))
    if not found:
        return None
    work, _, votes = found
    receipts = _preimage(work, votes, 3)
    if not receipts:
        return None
    nodes = []
    for length in range(len(prefix), -1, -1):
        branch = length < len(prefix)
        position = result_slot(dict(prefix=prefix[:length], children=branch))
        found = channel.certified(parent, *position)
        if not found:
            return None
        row, _, votes = found
        inputs = _preimage(row, votes, 16) if branch else [digest(work)]
        if not inputs:
            return None
        nodes.append(dict(result=row, inputs=inputs))
    return dict(work=work, receipts=receipts, nodes=nodes)


def verify(manifest, proof, agent, assignment, contribution):
    """Check a Merkle path to the exact approved root. Caller authenticates the manifest first."""
    if not all(map(_id, (agent, assignment, contribution))) or manifest["protocol"] != 5:
        raise ValueError("invalid local contribution identifiers")
    work, receipts, nodes = proof["work"], proof["receipts"], proof["nodes"]
    summary = work["summary"]
    prefix = _prefix(summary["first_shard"])
    if (not prefix or not agent[7:].startswith(prefix) or summary["last_shard"] != prefix
            or summary["parent"] != manifest["parent_model_id"] or work["policy"] != manifest["policy"]
            or work["level"] != 0 or work["index"] != 0
            or not isinstance(receipts, list) or not 1 <= len(receipts) <= 3
            or digest(receipts) != work["inputs"] or not isinstance(nodes, list) or len(nodes) != len(prefix)+1):
        raise ValueError("unrelated work or incomplete inclusion proof")
    matches = [r for r in receipts if r["agent"] == agent]
    if len(matches) != 1:
        raise ValueError("missing or duplicate local receipt")
    receipt, = matches
    if receipt == {"agent": agent, "excluded": "outside certified collection"}:
        status = "excluded"
    elif receipt.get("id") == contribution and receipt.get("work") == assignment and "excluded" not in receipt:
        status = "included"
    else:
        raise ValueError("different local work or update")
    previous = digest(work)
    for i, node in enumerate(nodes):
        row, inputs = node["result"], node["inputs"]
        if (not isinstance(inputs, list) or not 1 <= len(inputs) <= 16 or not all(map(_id, inputs))
                or len(set(inputs)) != len(inputs) or previous not in inputs
                or digest(inputs) != row["inputs"] or not _id(row["allocation"])
                or row["summary"]["parent"] != manifest["parent_model_id"]
                or i == 0 and (len(inputs) != 1 or row["summary"] != summary or row["tensors"] != work["tensors"])):
            raise ValueError("uncommitted child on the inclusion path")
        previous = digest(row)
    if previous != digest(manifest["root"]):
        raise ValueError("receipt does not reach the installed model")
    return status
