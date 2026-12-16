"""Shadow validation only. A review certificate cannot activate a network model."""
from .enrollment import digest, sign, signer
from .generations import _id, signing_record
from .identity import load_identity, public_key_bytes, agent_id_from_public_key

GOVERNANCE = "velveteen-review-policy-v1"
DOMAIN = "velveteen-independent-review-v1"


def check(network, charter):
    expected = {"version", "network", "eligible", "size", "quorum", "faults", "panels", "start", "end"}
    pool = charter["eligible"]
    n, q, f = (charter[k] for k in ("size", "quorum", "faults"))
    if (set(charter) != expected or charter["version"] != GOVERNANCE
            or charter["network"] != digest(network.export())
            or not isinstance(pool, list) or not 1 <= len(pool) <= 256
            or not all(map(_id, pool)) or pool != sorted(set(pool)) or set(pool) & network.members
            or any(type(charter[k]) is not int for k in ("size","quorum","faults","panels","start","end"))
            or not 1 <= charter["panels"] <= 16 or not 0 <= charter["start"] < charter["end"]
            or charter["end"] - charter["start"] > 4096
            or not 3 <= n <= len(pool) or not 0 <= f < n/3 or not (n+f < 2*q <= 2*(n-f))):
        raise ValueError("invalid review charter or unsafe quorum intersection")


def authorize(network, charter, identity):
    check(network, charter)
    key = load_identity(identity)
    if agent_id_from_public_key(public_key_bytes(key)) not in network.members:
        raise ValueError("only a pinned validator can delegate review")
    # One charter per network in this experiment. No overlapping alternates during outages.
    return signing_record(identity, digest([GOVERNANCE, charter["network"]]), "review",
                          sign(key, GOVERNANCE, charter))


class Review:
    def __init__(self, network, charter, approvals):
        check(network, charter)
        if len(approvals) != 2 or {signer(p, GOVERNANCE, charter) for p in approvals} != network.members:
            raise ValueError("review requires both original validators")
        self.charter = {**charter, "eligible": tuple(charter["eligible"])}
        self.policy = digest(charter)
        self.network = network

    def panel(self, parent, index):
        c = self.charter
        if (type(index) is not int or not 0 <= index <= c["panels"] or not _id(parent["model_id"])
                or not c["start"] <= parent["generation"] < c["end"]):
            raise ValueError("review outside the authorized window")
        # Index zero is the sole candidate panel. A proposer cannot choose a fallback panel.
        seed = [self.policy, parent["model_id"], parent["generation"], index]
        return sorted(c["eligible"], key=lambda a: digest([*seed, a]))[:c["size"]]

    def statement(self, parent, subject, result, *, candidate):
        if not _id(subject) or not _id(result) or type(candidate) is not bool:
            raise ValueError("invalid review evidence")
        index = 0 if candidate else 1 + int(subject[7:], 16) % self.charter["panels"]
        panel = self.panel(parent, index)
        body = {"charter": self.policy, "parent": parent["model_id"], "generation": parent["generation"],
                "panel": index, "subject": subject, "evaluation": result}
        return body, panel

    def ballot(self, parent, subject, result, identity, *, candidate=False):
        body, panel = self.statement(parent, subject, result, candidate=candidate)
        key = load_identity(identity)
        if agent_id_from_public_key(public_key_bytes(key)) not in panel:
            raise ValueError("signer is outside the selected panel")
        slot = digest([DOMAIN, parent["model_id"], "candidate" if candidate else subject])
        return signing_record(identity, slot, "review", sign(key, DOMAIN, body))

    def verify(self, parent, subject, result, proofs, *, candidate=False):
        body, panel = self.statement(parent, subject, result, candidate=candidate)
        if not self.charter["quorum"] <= len(proofs) <= len(panel):
            raise ValueError("review quorum unavailable")
        voters = {signer(p, DOMAIN, body) for p in proofs}
        if len(voters) != len(proofs) or not voters <= set(panel):
            raise ValueError("duplicate or unauthorized reviewer")
        return {"statement": body, "signatures": sorted(proofs), "missing": sorted(set(panel)-voters)}


def publish_charter(client, network, charter, identity):
    from .coordination import bound, post, topic
    from .dataset import canonical_json

    bound(client, identity)
    if len(canonical_json(charter)) > 15000:
        raise ValueError("review charter exceeds the Holochain envelope budget")
    signature = authorize(network, charter, identity)
    return post(client, topic(GOVERNANCE, digest(network.export())),
                {"review_charter_v1": charter, "signature": signature})


def discover(client, network):
    """Return a review policy only after the two original signers agree."""
    from .coordination import records, topic

    proposals, decisions = {}, {}
    for _, row in records(client, topic(GOVERNANCE, digest(network.export()))):
        try:
            charter, proof = row["review_charter_v1"], row["signature"]
            check(network, charter)
            who = signer(proof, GOVERNANCE, charter)
            if who not in network.members:
                continue
        except (ValueError, KeyError, TypeError, RecursionError):
            continue
        choice = digest(charter)
        if decisions.setdefault(who, choice) != choice:
            raise ValueError("conflicting review charters")
        proposals.setdefault(choice, (charter, {}))[1][who] = proof
    for charter, votes in proposals.values():
        if set(votes) == network.members:
            signatures = sorted(votes.values())
            return Review(network, charter, signatures), charter, signatures
    return None


def _address(body):
    from .coordination import topic
    # All candidate proposals share a mailbox to expose candidate equivocation.
    return topic(DOMAIN, body["charter"], body["parent"],
                 body["subject"] if body["panel"] else "candidate")


def publish_review(client, review, parent, subject, result, identity, *, candidate=False):
    from .coordination import bound, post

    bound(client, identity)
    body, _ = review.statement(parent, subject, result, candidate=candidate)
    proof = review.ballot(parent, subject, result, identity, candidate=candidate)
    return post(client, _address(body), {"review_v1": body, "signature": proof})


def collect(client, review, parent, subject, result, *, candidate=False):
    """Collect only signatures for the exact independently reproduced result."""
    from .coordination import records
    from .dataset import canonical_json

    expected, panel = review.statement(parent, subject, result, candidate=candidate)
    votes, decisions = {}, {}
    for _, row in records(client, _address(expected)):
        try:
            body, proof = row["review_v1"], row["signature"]
            actual, _ = review.statement(parent, body["subject"], body["evaluation"], candidate=candidate)
            if (canonical_json(actual) != canonical_json(body)
                    or _address(actual) != _address(expected)):
                continue
            who = signer(proof, DOMAIN, actual)
            if who not in panel:
                continue
        except (ValueError, KeyError, TypeError, RecursionError):
            continue
        if decisions.setdefault(who, actual) != actual:
            raise ValueError("conflicting signed review decisions")
        if actual == expected:
            votes[who] = proof
    if len(votes) < review.charter["quorum"]:
        return None
    return review.verify(parent, subject, result, list(votes.values()), candidate=candidate)
