"""Opt-in sharded Holochain admission and streaming availability for an isolated network.

Callers supply the pinned, verified enrollment policy and an independently verified
parent. A discovery sweep by itself never establishes quorum or completeness.
"""
from copy import deepcopy

from . import coordination as hc, discovery, enrollment as en, scheduling
from .dataset import canonical_json
from .generations import _id
from .identity import agent_id_from_public_key, load_identity, public_key_bytes


class Pending(RuntimeError):
    """Retry the observation after incomplete Holochain data has propagated."""


def _check_policy(policy):
    # Never fall back to the historical registry or its broad mailbox on this path.
    replicas = policy.get("prefix_index_v1")
    if (policy.get("version") != en.VERSION or type(replicas) is not int or replicas not in (1, 3, 4)
            or not replicas <= len(policy["issuers"]) <= 64
            or type(policy.get("issuance_period_seconds")) is not int):
        raise ValueError("explicit, rate-limited sharded enrollment required")
    # The caller pins the founder set via SyncPolicy. Recheck the exact settings
    # before unattended actions, including the grant budget and replication factor.
    body = {k: v for k, v in policy.items() if k not in ("legacy", "endorsements")}
    signatures = policy.get("endorsements", ())
    if (len(signatures) != 2 or len(set(policy["validators"])) != 2
            or {en.signer(s, "velveteen-transition-v1", body) for s in signatures} != set(policy["validators"])):
        raise ValueError("missing validator endorsements")


def _epoch(policy, parent):
    if not _id(parent["model_id"]) or en.current(policy, parent) is not policy:
        raise ValueError("invalid or pre-enrollment parent")
    return en.epoch(policy, parent["generation"])


def request(client, parent, policy, key):
    """Poll a keyed lease. Publish an application only when its exact branch is empty."""
    _check_policy(policy)
    _epoch(policy, parent)
    generation = parent["generation"]
    agent = agent_id_from_public_key(public_key_bytes(load_identity(key)))
    proof = en.fetch(client, policy, agent, generation)
    if proof is not None:
        # A late fourth registrar can change the sorted three-share subset.
        # Preserve the exact signed offer across restarts and repeated polls.
        existing = _known_offer(client, parent, policy, agent)
        return existing["lease"] if existing is not None else proof
    address = hc.application_index(policy, generation, en.issuer(policy, agent))
    try:
        existing = discovery.lookup(client, address, agent)
        if existing is None:
            hc.apply(client, policy, key, generation)
        elif (existing["author"] != client.local_agent_pubkey()
              or canonical_json(existing["body"]) != canonical_json({"application_v1": en.request(policy, key, generation)})):
            raise ValueError("conflicting enrollment application")
    except discovery.MissingTarget as exc:
        raise Pending("application target has not propagated") from exc
    except ValueError as exc:
        if str(exc) != "discovery cell just split, recheck before publishing":
            raise
        raise Pending("application branch changed before publication") from exc
    return None


class Registrar:
    """One bounded page per step. Automatic authorization is a disposable lab option only."""

    def __init__(self, client, policy, key, *, test_only_auto_grant=False, vet=None):
        _check_policy(policy)
        if type(test_only_auto_grant) is not bool or vet is not None and not callable(vet):
            raise ValueError("invalid test admission settings")
        self.client, self.policy, self.key = client, deepcopy(policy), key
        self.auto, self.vet = test_only_auto_grant, vet
        self.agent = hc.bound(client, key)
        ring = policy["issuers"]
        if self.agent not in ring:
            raise ValueError("not a designated registrar")
        index = ring.index(self.agent)
        self.primaries = tuple(ring[(index-i) % len(ring)] for i in range(policy["prefix_index_v1"]))
        self.epoch = None

    def step(self, parent):
        epoch = _epoch(self.policy, parent)
        if self.epoch is not None and epoch < self.epoch:
            raise ValueError("stale enrollment epoch")
        if epoch != self.epoch:
            self.epoch, self.turn = epoch, 0
            self.cursors = dict.fromkeys(self.primaries, "0")
        primary = self.primaries[self.turn]
        self.turn = (self.turn + 1) % len(self.primaries)
        prefix = self.cursors[primary]
        generation = parent["generation"]
        address = hc.application_index(self.policy, generation, primary)
        page = discovery.page(self.client, address, prefix)
        # Revisit a stalled page on the next sweep. A perpetually missing target
        # must not starve other applicants on this same primary.
        if page.pending:
            base, tag = discovery._validate(address, prefix)
            self.cursors[primary] = discovery._advance(base, tag, page.overflow, page.split)
        else:
            self.cursors[primary] = page.next_prefix
        # As in hc.pending_page, authenticate only applicants on this particular
        # page. Avoid spawning a keyed profile lookup on every empty bucket.
        applications = {} if page.pending else hc._eligible(
            self.client, self.policy, generation, primary, self.agent, page.rows)
        eligible = tuple(sorted(applications))
        pending, limited = page.pending, False
        granted, revoked = [], []
        for agent in eligible:
            if not self.auto or self.vet is not None and self.vet(agent) is not True:
                continue
            try:
                # A signed local decision may already have reached the DHT.
                # If it has not, hc.grant rechecks the full application route,
                # local author and durable SQLite decision before publishing.
                row = discovery.lookup(self.client, en.mailbox(self.policy, agent, generation), self.agent)
                if row is not None:
                    proof = row["body"].get("lease_v1")
                    body = en.statement(self.policy, agent, generation)
                    if en.signer(proof, "velveteen-lease-v1", body) != self.agent:
                        raise ValueError("conflicting registrar grant")
                    continue
                if hc.grant(self.client, self.policy, self.key, generation, agent):
                    granted.append(agent)
            except discovery.MissingTarget:
                pending = True
            except ValueError as exc:
                # Do not mask a conflicting application, key, signature or route.
                if str(exc) == "issuer rate capacity exhausted":
                    limited = True
                    break
                if str(exc) == "membership revoked for renewal":
                    revoked.append(agent)
                elif str(exc) in ("no author-bound application visible for this epoch",
                                  "discovery cell just split, recheck before publishing"):
                    pending = True
                else:
                    raise
        return dict(primary=primary, prefix=prefix, next_prefix=self.cursors[primary], pending=pending,
                    eligible=eligible, granted=tuple(granted), rate_limited=limited, revoked=tuple(revoked))


def _check_capacity(policy, parent, agent, expected):
    if (not _id(agent) or agent in policy["validators"] or agent in policy["issuers"]
            or not isinstance(expected, dict) or set(expected) != {"steps", "lease"}
            or type(expected["steps"]) is not int or not 1 <= expected["steps"] <= 100):
        raise ValueError("invalid expected contributor or capacity")
    en.verify(policy, agent, parent["generation"], expected["lease"])


def _known_offer(client, parent, policy, agent):
    address = scheduling._offer_address(parent, policy)
    try:
        row = discovery.lookup(client, address, agent)
    except discovery.MissingTarget as exc:
        raise Pending("linked offer has not propagated") from exc
    if row is None:
        return None
    body = row["body"]
    if set(body) != {"proof", "steps", "lease"}:
        raise ValueError("invalid capacity record")
    offer = {"steps": body["steps"], "lease": body["lease"]}
    _check_capacity(policy, parent, agent, offer)
    if en.signer(body["proof"], scheduling.VERSION, [address, agent, offer]) != agent:
        raise ValueError("capacity offer signer differs from applicant")
    profile = hc.profiles_by_id(client, [agent]).get(agent)
    if not profile:
        raise Pending("no unique live applicant binding")
    if row["author"] != profile["holochain_agent_pubkey"]:
        raise ValueError("capacity author differs from the live applicant binding")
    return offer


def verify_offer(client, parent, policy, agent, expected):
    """Authenticate one proposed assignment against its exact route, without a population scan."""
    _check_policy(policy)
    _epoch(policy, parent)
    _check_capacity(policy, parent, agent, expected)
    actual = _known_offer(client, parent, policy, agent)
    if actual is None:
        raise Pending("capacity offer not yet visible")
    if canonical_json(actual) != canonical_json(expected):
        raise ValueError("offer differs from the proposed capacity or lease")
    return True


def _merge(prefix, sources):
    """Return one disjoint leaf, or request a finer logical split without retaining a larger map."""
    seen, offers = {}, {}
    for page, verified in sources:
        for row in page.rows:
            agent = row["key"]
            if not agent[7:].startswith(prefix):
                continue
            if agent in seen and canonical_json(seen[agent]) != canonical_json(row):
                raise ValueError("conflicting capacity offers across discovery levels")
            seen[agent] = row
            if len(seen) > discovery.PAGE_SIZE:
                return None
            if agent in verified:
                offers[agent] = verified[agent]
    return {agent: offers[agent] for agent in sorted(offers)}


def offer_pages(client, parent, policy):
    """Yield disjoint, sorted scheduling prefixes. Finish the sweep before certifying a plan.

    Every retained source is one authenticated page or one overflowed physical
    base awaiting a narrower tag query. Ancestor records stay at the original
    base when a writer splits. Partition them logically among the descendants.
    """
    _check_policy(policy)
    _epoch(policy, parent)

    def visit(prefix, inherited, physical):
        sources = []
        descend = narrow = False
        for source in (*inherited, prefix) if physical else inherited:
            if not isinstance(source, str):
                sources.append(source)
                continue
            cursor = prefix if source == prefix else source + ":" + prefix
            page, valid = scheduling.read_offers(client, parent, policy, cursor)
            if page.pending:
                raise Pending(f"incomplete offer page {cursor}")
            if source == prefix:
                descend = page.split or page.overflow
            if page.overflow:
                narrow = True
                sources.append(source)
            elif page.rows:
                # The historical validator sentinel is not a contributor lease.
                for validator in policy["validators"]:
                    valid.pop(validator, None)
                sources.append((page, valid))
        offers = None if descend or narrow else _merge(prefix, sources)
        if offers is None:
            if len(prefix) == 64:
                raise ValueError("saturated exact offer key")
            for digit in discovery.HEX:
                yield from visit(prefix + digit, sources, descend)
        elif offers:
            yield prefix, offers

    for digit in discovery.HEX:
        yield from visit(digit, (), True)
