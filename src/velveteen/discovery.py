"""Experimental, opt-in Holochain prefix index. An empty page never proves absence."""
from copy import deepcopy
from dataclasses import dataclass

from .dataset import canonical_json
from .enrollment import digest
from .generations import _id
from .holochain_bridge import read_index

PAGE_SIZE = 16
HEX = "0123456789abcdef"


class MissingTarget(ValueError):
    """Retry this index after a visible link target propagates."""


@dataclass(frozen=True)
class Page:
    rows: list[dict]
    next_prefix: str
    pending: bool
    split: bool
    overflow: bool


def _validate(address, prefix):
    if not _id(address) or not isinstance(prefix, str):
        raise ValueError("invalid index or prefix")
    base, sep, tag = prefix.partition(":")
    if (not 1 <= len(base) <= 64 or set(base) - set(HEX)
            or sep and (not len(base) < len(tag) <= 64 or not tag.startswith(base) or set(tag) - set(HEX))):
        raise ValueError("invalid discovery cursor")
    return base, tag or base


def _next(prefix):
    shorter = prefix.rstrip("f")
    if not shorter:
        return "0"
    return shorter[:-1] + HEX[int(shorter[-1], 16) + 1]


def _advance(base, tag, overflow, split):
    if overflow:
        if len(tag) == 64:
            raise ValueError("saturated exact key, cannot safely resolve this branch")
        return base + ":" + tag + "0"
    if tag != base:
        later = _next(tag)
        if later.startswith(base) and len(later) > len(base):
            return base + ":" + later
        # Finished partitioning the concurrently filled base. Now visit physical children.
        return base + "0"
    if split and len(base) < 64:
        return base + "0"
    return _next(base)


def page(client, address, prefix="0"):
    """Read one physical bucket or one tag range; never hide a missing target."""
    base, tag = _validate(address, prefix)
    cache = getattr(client, "discovery_snapshots", None)
    index = (address, prefix)
    previous = cache.get(index) if cache is not None else None
    options = {"known": previous[0]} if previous else {}
    result = read_index(client, "discovery-page-v1", address=address, prefix=prefix, **options)
    if not isinstance(result, dict):
        raise ValueError("invalid discovery page")
    missing, split = result.get("missing"), result.get("split")
    rows, overflow, links = result.get("rows"), result.get("overflow"), result.get("links")
    actions = result.get("actions")
    if cache is not None and (not isinstance(actions, list) or len(actions) > PAGE_SIZE
                              or any(not isinstance(a, str) or not 1 <= len(a) <= 64 for a in actions)):
        raise ValueError("invalid discovery link stamp")
    if result.get("unchanged"):
        if (previous is None or previous[0] != actions or rows != [] or missing or overflow
                or links != len(actions)):
            raise ValueError("inconsistent cached discovery view")
        rows = deepcopy(previous[1])
    if (result.get("address") != address or result.get("prefix") != prefix
            or type(missing) is not int or missing < 0 or type(split) is not bool
            or type(overflow) is not bool or not isinstance(rows, list) or type(links) is not int
            or len(rows) > PAGE_SIZE or overflow != (links > PAGE_SIZE)
            or (overflow and (rows or missing)) or (not overflow and links != len(rows) + missing)):
        raise ValueError("invalid or truncated discovery page")
    indexed = {}
    for row in rows:
        if (not isinstance(row, dict) or set(row) != {"key", "body", "author"} or not _id(row["key"])
                or not row["key"][7:].startswith(tag) or not isinstance(row["author"], str)
                or not 1 <= len(row["author"]) <= 64 or not isinstance(row["body"], dict)
                or len(canonical_json(row["body"])) > 4096):
            raise ValueError("invalid discovery route, author or body")
        previous = indexed.setdefault(row["key"], row)
        if previous is not row and canonical_json(previous) != canonical_json(row):
            raise ValueError("conflicting discovery records for a single key")
    if cache is not None and not missing and not overflow:
        if len(actions) != len(rows) or len(set(actions)) != len(actions):
            raise ValueError("incomplete discovery link stamp")
        if actions and not result.get("unchanged"):
            if len(cache) >= 32 and index not in cache:
                cache.pop(next(iter(cache)))
            cache[index] = (actions, deepcopy(rows))
    cursor = prefix if missing else _advance(base, tag, overflow, split)
    return Page([indexed[k] for k in sorted(indexed)], cursor, bool(missing), split, overflow)


def _branch(client, address, key):
    """Descend one exact route. Recheck ancestors to handle splits racing a write."""
    if not _id(key):
        raise ValueError("invalid discovery key")
    found = None
    for length in range(1, 65):
        prefix = key[7:7+length]
        current = page(client, address, prefix)
        split = current.split
        if current.overflow:
            if length == 64:
                raise ValueError("saturated discovery key")
            current = page(client, address, prefix + ":" + key[7:])
            split = True
        if current.pending:
            raise MissingTarget("missing linked record, retry when the DHT converges")
        for row in current.rows:
            if row["key"] == key:
                if found is not None and canonical_json(found) != canonical_json(row):
                    raise ValueError("conflicting records across discovery levels")
                found = row
        if not split or length == 64:
            return found, prefix
    raise ValueError("invalid discovery depth")


def lookup(client, address, key):
    return _branch(client, address, key)[0]


def publish(client, address, key, body):
    """Idempotent local publication. Never automatically retry a dispatched write."""
    if not isinstance(body, dict) or len(canonical_json(body)) > 4096:
        raise ValueError("discovery item exceeds the metadata budget")
    prior, prefix = _branch(client, address, key)
    if prior:
        if prior["author"] != client.local_agent_pubkey() or canonical_json(prior["body"]) != canonical_json(body):
            raise ValueError("conflicting publication for this key")
        return False
    item = {"address": address, "prefix": prefix, "key": key, "body_json": canonical_json(body).decode()}
    if client.call("discovery-publish-v1", item=item) is not True:
        raise ValueError("discovery cell just split, recheck before publishing")
    return True


def register(client, identity):
    """Bind the existing key without reading or writing a global profile directory."""
    from .peer_transport import _peer_profile, _verified_profile_record
    profile = _peer_profile(identity_path=identity, holochain_agent_pubkey=client.local_agent_pubkey())
    agent = profile["agent_id"]
    rows = read_index(client, "profiles-by-id", agent_ids=[agent])
    if not isinstance(rows, list) or len(rows) > 1024:
        raise ValueError("invalid keyed profile response")
    for record in rows:
        if not isinstance(record, dict):
            raise ValueError("invalid keyed profile")
        verified = _verified_profile_record(record)
        if verified and (verified["agent_id"] != agent or
                         verified["holochain_agent_pubkey"] != profile["holochain_agent_pubkey"]):
            raise ValueError("conflicting identity binding")
    client.call("keyed-profile-v1", profile=profile)
    return agent


def directory(policy, kind, parent):
    if kind not in {"providers", "contributions"} or not _id(parent):
        raise ValueError("expected an exact approved parent and directory kind")
    return digest(["velveteen-discovery-v1", digest(policy), kind, parent])


def authorized_page(client, policy, kind, active, prefix="0", *, limit=8, turn=0):
    """Filter announcements BEFORE remote transfers. No payloads or unverified learning credit."""
    from .coordination import profiles_by_id
    from .enrollment import verify
    if type(limit) is not int or not 1 <= limit <= PAGE_SIZE or type(turn) is not int or turn < 0:
        raise ValueError("invalid transfer window")
    result = page(client, directory(policy, kind, active["model_id"]), prefix)
    if result.pending:
        return result, []
    verified = {}
    for row in result.rows:
        body, agent = row["body"], row["key"]
        try:
            verify(policy, agent, active["generation"], body["lease"])
            if set(body) != {"lease", "id"} or not _id(body["id"]):
                continue
            if kind == "providers" and body["id"] != active["model_id"]:
                continue
        except (ValueError, KeyError, TypeError):
            continue
        verified[agent] = row
    bindings = profiles_by_id(client, verified)
    eligible = [row for agent, row in verified.items()
                if bindings.get(agent, {}).get("holochain_agent_pubkey") == row["author"]]
    # Advancing the window lets a stable overflow receive service on the next sweep.
    offset = turn * limit % max(1, len(eligible))
    return result, (eligible[offset:] + eligible[:offset])[:limit]
