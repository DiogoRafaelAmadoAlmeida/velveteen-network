"""Logarithmic commitments to a schema 5 suffix. No historical weights required."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .dataset import canonical_json
from .enrollment import digest, sign, signer
from .generations import _id, signing_record
from .identity import agent_id_from_public_key, load_identity, public_key_bytes

SUMMARY = "velveteen-certified-history-v5"
MAX_BYTES = 64 * 1024


def _leaf(manifest):
    return digest([SUMMARY, "leaf", digest(manifest)])


def _branch(left, right):
    return digest([SUMMARY, "node", left, right])


def _append(peaks, leaf):
    """One peak per occupied bit of the leaf count, smallest tree first."""
    peaks = list(peaks)
    for i, left in enumerate(peaks):
        if left is None:
            peaks[i] = leaf
            break
        leaf, peaks[i] = _branch(left, leaf), None
    else:
        peaks.append(leaf)
    return tuple(peaks)


@dataclass(frozen=True)
class History:
    peaks: tuple = ()
    before_tip: tuple = ()
    before_parent: tuple = ()
    tip: str | None = None
    parent: str | None = None

    def append(self, manifest):
        return History(_append(self.peaks, _leaf(manifest)), self.peaks, self.before_tip,
                       digest(manifest), self.tip)


def _body(auth, history, generation):
    return {"policy": auth.policy, "generation": generation, "parent": history.parent,
            "tip": history.tip, "history": digest([SUMMARY, generation, history.peaks])}


def _current(auth, parent, manifest):
    history = auth.history
    if history is None or history.parent != digest(parent) or history.tip != digest(manifest):
        raise ValueError("summary requires two verified committee generations and explicit delegation")
    return _body(auth, history, manifest["generation"])


def attest(auth, parent, manifest, identity):
    """Only finalizers who replayed the full suffix may sign a compact history."""
    body = _current(auth, parent, manifest)
    key = load_identity(identity)
    if auth.summary_only or agent_id_from_public_key(public_key_bytes(key)) not in auth.panel(parent, "final", 0):
        raise ValueError("only a fully synchronized finalizer can attest history")
    lock = digest([SUMMARY, auth.policy, manifest["generation"]])
    return signing_record(Path(identity), lock, "committee", sign(key, SUMMARY, body))


def _verify_signatures(auth, parent, body, signatures):
    panel = auth.panel(parent, "final", 0)
    if (not isinstance(signatures, list) or not auth.charter["quorum"] <= len(signatures) <= len(panel)):
        raise ValueError("history quorum unavailable")
    voters = {signer(proof, SUMMARY, body) for proof in signatures}
    if not voters <= set(panel) or len(voters) != len(signatures) or signatures != sorted(signatures):
        raise ValueError("invalid history signers")


def snapshot(auth, parent, manifest, certificate, signatures):
    """Build a bounded proof. The corresponding reduction certificate is also needed."""
    body = _current(auth, parent, manifest)
    auth.verify(parent, "final", 0, digest(manifest), certificate)
    proofs = sorted(signatures)
    _verify_signatures(auth, parent, body, proofs)
    data = {"parent": parent, "manifest": manifest, "certificate": certificate,
            "prefix": list(auth.history.before_parent), "signatures": proofs}
    if len(canonical_json(data)) > MAX_BYTES:
        raise ValueError("history snapshot exceeds the transfer budget")
    return data


def verify_snapshot(auth, data):
    """Verify the checkpoint prefix and both terminal leaves before advancing a reader."""
    if (auth.history is None or not isinstance(data, dict)
            or set(data) != {"parent", "manifest", "certificate", "prefix", "signatures"}
            or len(canonical_json(data)) > MAX_BYTES):
        raise ValueError("invalid or unauthorized history snapshot")
    parent, manifest, peaks = data["parent"], data["manifest"], data["prefix"]
    height = manifest["generation"]
    if type(height) is not int or not auth.charter["generation"] + 2 <= height < 2**63:
        raise ValueError("invalid history height")
    count = height - auth.charter["generation"] - 2
    if (not isinstance(peaks, list) or len(peaks) != count.bit_length()
            or any(not _id(v) if count & (1 << i) else v is not None for i, v in enumerate(peaks))):
        raise ValueError("invalid history frontier")
    history = History(tuple(peaks)).append(parent).append(manifest)
    _verify_signatures(auth, parent, _body(auth, history, height), data["signatures"])
    return history


def proof(records, anchor_generation, generation):
    """An archive can stream public manifests into an inclusion path in O(log G) memory."""
    peaks, path = [], []
    count = 0
    for row in records:
        count += 1
        manifest = row["manifest"]
        if manifest["generation"] != anchor_generation + count:
            raise ValueError("noncontiguous archive")
        leaf = _leaf(manifest)
        included = manifest["generation"] == generation
        for i, left in enumerate(peaks):
            if left is None:
                peaks[i] = (leaf, included)
                break
            if left[1] or included:
                path.append(leaf if left[1] else left[0])
            leaf, included, peaks[i] = _branch(left[0], leaf), included or left[1], None
        else:
            peaks.append((leaf, included))
    if not anchor_generation < generation <= anchor_generation + count:
        raise ValueError("generation outside archive")
    return path


def verify_inclusion(auth, manifest, path):
    """Authenticate one archived manifest against the pinned, verified prefix."""
    index = manifest["generation"] - auth.charter["generation"] - 1
    if (auth.history is None or type(manifest["generation"]) is not int or index < 0
            or not isinstance(path, list) or len(path) > 62 or not all(map(_id, path))):
        raise ValueError("invalid inclusion proof")
    peaks = auth.history.peaks
    for level in reversed(range(len(peaks))):
        if peaks[level] is None:
            continue
        if index >= 1 << level:
            index -= 1 << level
            continue
        if len(path) != level:
            break
        value = _leaf(manifest)
        for i, other in enumerate(path):
            value = _branch(other, value) if index & (1 << i) else _branch(value, other)
        if value == peaks[level]:
            return True
        break
    raise ValueError("manifest is absent from the certified history")
