"""Experimental schema 5. Authority is separate from validation of the evidence it signs."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import re

from .authority_history import History, SUMMARY, verify_snapshot
from .dataset import canonical_json
from .enrollment import digest, sign, signer
from .generations import _id, signing_record
from .identity import agent_id_from_public_key, load_identity, public_key_bytes

TRANSITION = "velveteen-committee-transition-v5"
BALLOT = "velveteen-committee-ballot-v5"
# Bounded control message and signing work, independent of the contributor population.
MAX_REVIEWERS = 128
MAX_PANEL = 32
_TREE_SLOT = re.compile(r"([0-9a-f]{0,64})/(0|[1-9][0-9]*)/(0|[1-9][0-9]*)")


def _context(parent):
    if (not isinstance(parent, dict) or type(parent.get("generation")) is not int
            or not 0 <= parent["generation"] < 2**63 or not _id(parent.get("model_id"))):
        raise ValueError("invalid committee parent")
    return parent["generation"], parent["model_id"], digest(parent.get("education"))


def _check_quorum(n, q, f, available):
    if (any(type(x) is not int for x in (n, q, f)) or not 2 <= n <= min(available, MAX_PANEL)
            or not 0 <= 3*f < n or not n+f < 2*q <= 2*(n-f)):
        raise ValueError("unsafe committee size or quorum intersection")


def _check(network, charter):
    expected = {"schema", "previous", "anchor", "generation", "education", "eligible", "rules",
                "size", "quorum", "faults", "work_size", "work_quorum", "work_faults"}
    if isinstance(charter, dict) and charter.get("summaries") == SUMMARY:
        expected.add("summaries")
    if not isinstance(charter, dict) or set(charter) != expected:
        raise ValueError("invalid authority charter fields")
    pool = charter["eligible"]
    height, anchor = charter["generation"], charter["anchor"]
    if (type(charter["schema"]) is not int or charter["schema"] != 5
            or not network.rounds or not network.education
            or charter["previous"] != digest(network.export())
            or not _id(charter["rules"]) or not _id(charter["education"])
            or type(height) is not int or not 0 <= height < 2**63 or not _id(anchor)
            or height == 0 and (anchor != network.seed["model_id"] or charter["education"] != digest(None))
            or not isinstance(pool, list) or not 2 <= len(pool) <= MAX_REVIEWERS
            or not all(map(_id, pool)) or pool != sorted(set(pool)) or set(pool) & network.members):
        raise ValueError("invalid authority charter or predecessor")
    if "legacy" in network.education:
        start = network.education["generation"]
        if height < start or height == start and anchor != network.education["anchor"]:
            raise ValueError("committee transition precedes the enrollment policy")
    for prefix in ("", "work_"):
        _check_quorum(*(charter[prefix + key] for key in ("size", "quorum", "faults")), len(pool))


def proposal(network, parent, eligible, *, size=4, quorum=3, faults=1,
             work_size=2, work_quorum=2, work_faults=0, rules=None, summaries=False):
    """Prepare an exact, dual-authorized transition at a verified education parent."""
    height, anchor, education = _context(parent)
    charter = {
        "schema": 5, "previous": digest(network.export()), "anchor": anchor,
        "generation": height, "education": education, "eligible": sorted(eligible),
        "size": size, "quorum": quorum, "faults": faults,
        "work_size": work_size, "work_quorum": work_quorum, "work_faults": work_faults,
        "rules": digest(["schema-5", network.export()]) if rules is None else rules,
    }
    if type(summaries) is not bool:
        raise ValueError("history summary authorization must be explicit")
    if summaries:
        charter["summaries"] = SUMMARY
    _check(network, charter)
    return charter


def _anchor(charter):
    return charter["generation"], charter["anchor"], charter["education"]


def endorse(network, parent, charter, identity):
    """Never use a live pilot key. The lock permanently reserves its old approval slot."""
    _check(network, charter)
    key = load_identity(identity)
    if (_context(parent) != _anchor(charter)
            or agent_id_from_public_key(public_key_bytes(key)) not in network.members):
        raise ValueError("only a pinned original validator at the verified anchor may delegate")
    return signing_record(Path(identity), charter["anchor"], "authority", sign(key, TRANSITION, charter),
                          endorsements=network.education.get("endorsements", ()))


class Authority:
    """One signer or history reader for a pinned, immutable committee schedule.

    Verify the schema 1–4 prefix with its original policy before supplying its tip.
    Replay the schema 5 suffix on restart. A certificate can be checked in isolation
    for audit, but signing requires a verified tip and a persistent journal.
    """

    def __init__(self, network, charter, approvals, *, rules=None):
        charter = deepcopy(charter)
        _check(network, charter)
        if rules is not None and rules != charter["rules"]:
            raise ValueError("unexpected committee rules")
        if (not isinstance(approvals, (list, tuple)) or len(approvals) != 2
                or {signer(proof, TRANSITION, charter) for proof in approvals} != network.members):
            raise ValueError("both original validators must authorize committee finality")
        self.network = network
        self._charter = charter
        self.policy = digest(charter)
        self._head = _anchor(charter)
        self._decision = None
        self.history = History() if "summaries" in charter else None
        self.summary_only = False

    @property
    def charter(self):
        return deepcopy(self._charter)

    def panel(self, parent, kind, slot):
        """Rotations depend on the signed schedule, never a proposer-chosen candidate."""
        height, _, _ = context = _context(parent)
        c = self._charter
        if height < c["generation"] or height == c["generation"] and context != _anchor(c):
            raise ValueError("committee parent outside the authorized lineage")
        if (kind not in ("work", "reduce", "final")
                or not (type(slot) is int and 0 <= slot < 2**63 or
                        isinstance(slot, str) and 1 <= len(slot) <= 128 and slot.isascii() and slot.isprintable())
                or kind == "final" and (type(slot) is not int or slot != 0)):
            raise ValueError("invalid committee purpose or slot")
        # A fixed permutation per structural slot, cyclically rotated each height.
        # A different submission, candidate, parent hash or timeout cannot select a panel.
        size = c["size" if kind == "final" else "work_size"]
        group, offset = slot, 0
        if isinstance(slot, str) and (match := _TREE_SLOT.fullmatch(slot)):
            # Consecutive siblings consume consecutive blocks of a shared permutation.
            # Their reviewer loads differ by at most one even when the pool is uneven.
            prefix, level, index = match.groups()
            group, offset = [prefix, level], int(index) * size
        ordered = sorted(c["eligible"], key=lambda a: digest([self.policy, kind, group, a]))
        shift = (height - c["generation"] + offset) % len(ordered)
        return (ordered[shift:] + ordered[:shift])[:size]

    def statement(self, parent, kind, slot, result):
        self.panel(parent, kind, slot)
        if not _id(result):
            raise ValueError("invalid committee evidence digest")
        height, model, education = _context(parent)
        return {"policy": self.policy, "parent": model, "generation": height,
                "education": education, "kind": kind, "slot": slot, "result": result}

    def vote(self, parent, kind, slot, result, identity):
        """Sign only after local independent validation of the complete result."""
        if self.summary_only or _context(parent) != self._head:
            raise ValueError("a verified committee parent is required before voting")
        body = self.statement(parent, kind, slot, result)
        key = load_identity(identity)
        if agent_id_from_public_key(public_key_bytes(key)) not in self.panel(parent, kind, slot):
            raise ValueError("signer outside the selected committee")
        # Lock by height, not result or parent ID. Another partition cannot trick a
        # signer into voting at this height under a different parent after rollback.
        lock = digest([BALLOT, self.policy, parent["generation"], kind, slot])
        return signing_record(Path(identity), lock, "committee", sign(key, BALLOT, body))

    def certify(self, parent, kind, slot, result, proofs):
        body = self.statement(parent, kind, slot, result)
        panel = self.panel(parent, kind, slot)
        q = self._charter["quorum" if kind == "final" else "work_quorum"]
        if not isinstance(proofs, (list, tuple)) or not q <= len(proofs) <= len(panel):
            raise ValueError("committee quorum unavailable")
        voters = {signer(proof, BALLOT, body) for proof in proofs}
        if len(voters) != len(proofs) or not voters <= set(panel):
            raise ValueError("duplicate or unauthorized committee voter")
        return {"statement": body, "signatures": sorted(proofs)}

    def collect(self, parent, kind, slot, result, ballots):
        """Check one bounded Holochain result, deduplicate delivery and expose equivocation."""
        expected = self.statement(parent, kind, slot, result)
        panel = self.panel(parent, kind, slot)
        decisions, votes = {}, {}
        for index, row in enumerate(ballots):
            if index >= 4 * len(panel):
                raise ValueError("committee mailbox saturated")
            try:
                body, proof = row["statement"], row["signature"]
                actual = self.statement(parent, kind, slot, body["result"])
                if canonical_json(actual) != canonical_json(body):
                    continue
                who = signer(proof, BALLOT, actual)
                if who not in panel:
                    continue
            except (TypeError, ValueError, KeyError, RecursionError):
                continue
            if decisions.setdefault(who, actual["result"]) != actual["result"]:
                raise ValueError("conflicting signed committee ballots")
            if actual == expected:
                votes[who] = proof
        if len(votes) < self._charter["quorum" if kind == "final" else "work_quorum"]:
            return None
        return self.certify(parent, kind, slot, result, list(votes.values()))

    def verify(self, parent, kind, slot, result, certificate):
        if not isinstance(certificate, dict) or set(certificate) != {"statement", "signatures"}:
            raise ValueError("malformed committee certificate")
        expected = self.certify(parent, kind, slot, result, certificate["signatures"])
        if canonical_json(certificate) != canonical_json(expected):
            raise ValueError("noncanonical or conflicting committee certificate")
        return expected

    def _successor(self, parent, manifest, certificate, check_manifest):
        if (not isinstance(manifest, dict) or manifest.get("parent_model_id") != parent["model_id"]
                or _context(manifest)[0] != parent["generation"] + 1
                or manifest["model_id"] == parent["model_id"]):
            raise ValueError("invalid committee successor")
        self.verify(parent, "final", 0, digest(manifest), certificate)
        # Numerical / assignment / lineage checks are owned by the rule set pinned
        # in the charter, not inferred from signatures. A callback is mandatory.
        if not callable(check_manifest) or check_manifest(parent, manifest) is False:
            raise ValueError("invalid committee generation evidence")
        return manifest

    def accept(self, parent, manifest, certificate, check_manifest):
        """Advance exactly once, including the scheduled handover to the next panel."""
        if _context(parent) != self._head:
            raise ValueError("stale or conflicting committee parent")
        successor = self._successor(parent, manifest, certificate, check_manifest)
        if self.history is not None:
            self.history = self.history.append(successor)
        self._head, self._decision = _context(successor), digest(successor)
        return successor

    def verify_chain(self, anchor, records, check_manifest):
        """Stream a historical suffix. A truncated or invalid replay never resets the head."""
        if _context(anchor) != _anchor(self._charter):
            raise ValueError("historical prefix does not match the committee anchor")
        parent = anchor
        history = History() if self.history is not None else None
        for record in records:
            parent = self._successor(parent, record["manifest"], record["certificate"], check_manifest)
            if history is not None:
                history = history.append(parent)
            if parent["generation"] == self._head[0] and (
                    digest(parent) != self._decision or history != self.history):
                raise ValueError("conflicting certified committee history")
        if parent["generation"] < self._head[0]:
            raise ValueError("truncated certified committee history")
        self.history, self.summary_only = history, False
        if parent["generation"] > self._head[0]:
            self._head, self._decision = _context(parent), digest(parent)
        return parent

    def restore_snapshot(self, anchor, snapshot, check_manifest):
        """Bootstrap a fresh nonvoting reader. Full replay is required to sign again."""
        if _context(anchor) != _anchor(self._charter) or self._head != _anchor(self._charter):
            raise ValueError("history import requires a fresh reader and a verified transition anchor")
        history = verify_snapshot(self, snapshot)
        tip = self._successor(snapshot["parent"], snapshot["manifest"],
                              snapshot["certificate"], check_manifest)
        self._head, self._decision = _context(tip), digest(tip)
        self.history, self.summary_only = history, True
        return tip
