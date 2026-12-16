"""Local, per-parent collection of timely submissions for open work panels.

Walk the certified assignments once. Poll pending owners in batches before any
postorder vote or payload wait. Each reviewer uses its own clock and Holochain
view. No observation is imported from a peer or reused after an interruption.
"""
import sqlite3
import time

from cryptography.exceptions import InvalidSignature

from . import coordination, education, scheduling
from .dataset import canonical_json
from .enrollment import digest
from .federation import CONTRIBUTION_SCHEMA, MAX_CONTRIBUTION_BYTES
from .generations import _id
from .identity import agent_id_from_public_key, verify_signature
from .parallel_reduction import OPEN_RULES, slot


def _commitment(parent, agent, lesson, offer):
    """Check the signed manifest inside the authenticated control envelope."""
    try:
        manifest, ref = offer["manifest"], offer["reference"]
        unsigned = dict(manifest)
        contribution, signature = unsigned.pop("contribution_id"), unsigned.pop("signature")
        key, sig = bytes.fromhex(unsigned["public_key"]), bytes.fromhex(signature)
        size, sha = unsigned["delta_bytes"], unsigned["delta_sha256"]
        if (set(offer) != {"manifest", "reference"} or set(ref) != {"id", "bytes", "sha256"}
                or unsigned["agent_id"] != agent or agent_id_from_public_key(key) != agent
                or key.hex() != unsigned["public_key"] or sig.hex() != signature
                or unsigned["parent_checkpoint_id"] != parent["model_id"]
                or unsigned["tokenizer_id"] != parent["tokenizer_id"] or unsigned["dataset_id"] != lesson
                or unsigned["kind"] != "velveteen-model-delta"
                or unsigned["schema_version"] != CONTRIBUTION_SCHEMA
                or contribution != digest(dict(manifest=unsigned, signature=signature))
                or type(size) is not int or not 1 <= size <= MAX_CONTRIBUTION_BYTES
                or type(ref["bytes"]) is not int or size != ref["bytes"]
                or not _id(ref["id"]) or not _id("sha256:" + sha) or sha != ref["sha256"]):
            raise ValueError("invalid submission")
        verify_signature(key, sig, canonical_json(unsigned))
    except (InvalidSignature, ValueError, TypeError, KeyError) as exc:
        raise ValueError("invalid signed work submission") from exc
    return digest(offer)


class Observations:
    """One local work reviewer. The caller supplies only certified, assigned pages."""

    def __init__(self, channel, parent):
        self.ch, self.parent = channel, parent
        if channel.auth.charter["rules"] != OPEN_RULES or channel.completed is not None:
            raise ValueError("open observations require an independent open work channel")

    def __enter__(self):
        # An empty filename selects a private SQLite temporary file, removed
        # on close. A small page cache spills to disk, with no row-count cap.
        self.db = sqlite3.connect("")
        self.ready = False
        try:
            self.db.execute("PRAGMA cache_size = -512")
            self.db.execute("""CREATE TABLE observations (
                owner TEXT UNIQUE NOT NULL, lesson TEXT NOT NULL, start INTEGER NOT NULL,
                deadline INTEGER NOT NULL, author TEXT, seen INTEGER, commitment TEXT)""")
        except BaseException:
            self.db.close()
            raise
        return self

    def __exit__(self, *_):
        self.ready = False
        self.db.close()

    def _assignments(self, book, grants):
        ch, policy = self.ch, self.ch.network.education
        spec = book["spec"]
        if (book["events"] or spec["reserve"] or spec["waiting"] or spec["group_size"] != 3
                or spec["batch"] != 2 or not spec["shard"] or len(book["groups"]) != 1
                or not grants or grants.keys() != book["assignments"].keys()
                or set(grants).intersection(ch.auth.charter["eligible"])
                or set(grants).intersection(policy["validators"] + policy["issuers"])
                or ch.agent not in ch.auth.panel(self.parent, *slot(0, 0, spec["shard"]))):
            raise ValueError("unexpected page or unassigned work reviewer")
        for owner, lease in sorted(grants.items()):
            plan = scheduling.lesson(book, self.parent, owner, policy, lease)
            # The signed dataset ID commits the exact assignment ID (and
            # therefore window), owner, grant, parent, offsets and policy.
            yield owner, education.provenance(plan)["dataset_id"]

    def _poll(self, batch, hint_after):
        ch = self.ch
        # A missing profile must not stall the other trainers. Use one keyed
        # lookup, never Channel.resolve's wait for every requested profile.
        profiles = coordination.profiles_by_id(ch.client, [row[1] for row in batch])
        resume = None
        try:
            for index, owner, lesson, start, deadline in batch:
                ch.check_consent()
                if owner not in profiles or not start <= time.time() < deadline:
                    continue
                author = profiles[owner]["holochain_agent_pubkey"]
                ch.bindings[owner] = author
                hint = hint_after is not None and index > hint_after
                row = ch.messages("submission", self.parent["model_id"], owner,
                                  sources=(owner,) if hint else ()).get(owner)
                when = int(time.time())
                if hint and row is None:
                    # A lost trainer can consume at most one optional hint
                    # timeout this sweep. Resume after it on the next pass.
                    resume, hint_after = index, None
                if row is None or not start <= when < deadline:
                    continue
                if row[0] != author:
                    raise ValueError("unbound Holochain submission author")
                commitment = _commitment(self.parent, owner, lesson, row[1])
                self.db.execute("UPDATE observations SET author=?, seen=?, commitment=? WHERE owner=?",
                                (author, when, commitment, owner))
        finally:
            ch.forget_page()
        return resume

    def collect(self, pages):
        """Freeze only after a complete sweep, or propagate any storage/validation error."""
        self.ready = False
        with self.db:
            for book, grants in pages:
                self.ch.check_consent()
                for owner, lesson in self._assignments(book, grants):
                    task = book["assignments"][owner]
                    self.db.execute("INSERT INTO observations(owner, lesson, start, deadline) VALUES(?,?,?,?)",
                                    (owner, lesson, task["start"], task["deadline"]))
        # Check the whole DHT view before spending time on optional inventory
        # hints for missing trainers. No per-owner wait, payload or vote here.
        hint_after = None
        while True:
            self.ch.check_consent()
            cursor, resume = 0, None
            while True:
                now = int(time.time())
                rows = self.db.execute("""SELECT rowid, owner, lesson, start, deadline FROM observations
                    WHERE rowid > ? AND seen IS NULL AND start <= ? AND ? < deadline
                    ORDER BY rowid LIMIT 16""", (cursor, now, now)).fetchall()
                if not rows:
                    break
                cursor = rows[-1][0]
                with self.db:
                    missed = self._poll(rows, hint_after if resume is None else None)
                    if missed is not None:
                        resume = missed
            if not self.db.execute("SELECT 1 FROM observations WHERE seen IS NULL AND deadline > ? LIMIT 1",
                                   (int(time.time()),)).fetchone():
                self.ready = True
                return
            if not cursor or hint_after is not None:
                time.sleep(1)
            hint_after = (resume or 0) if cursor else None

    def receive(self, book, grants):
        """Fetch one page only. Revalidate binding, offer, assignment and all transfer checks."""
        if not self.ready or self.ch.completed is not None:
            raise ValueError("incomplete or conflicting local observations")
        ch, received = self.ch, {}
        for owner, lesson in self._assignments(book, grants):
            ch.check_consent()
            row = self.db.execute("SELECT lesson, author, seen, commitment FROM observations WHERE owner=?",
                                  (owner,)).fetchone()
            if row is None or row[0] != lesson:
                raise ValueError("missing or changed observation assignment")
            _, author, when, commitment = row
            if when is None:
                continue  # Explicitly excluded by Review's independent receipt intersection.
            scheduling.claim(book, owner, book["assignments"][owner]["id"], 0, when)
            ch.resolve([owner])
            if ch.bindings[owner] != author or not _id(commitment):
                raise ValueError("changed observation author or missing commitment")
            # Reuse the exact-digest gate in Channel.receive_leaf. No other
            # owner or attempt gets permission to bypass its local deadline.
            ch.completed = {owner: commitment}
            try:
                received[owner] = ch.receive_leaf(self.parent, book, grants[owner], owner)
            finally:
                ch.completed = None
                ch.forget_page()
        return received
