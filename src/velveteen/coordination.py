"""Small, domain-separated control records on the existing synchronization DNA."""
import json

from . import enrollment as en
from .dataset import canonical_json
from .generations import _id
from .holochain_bridge import read_index
from .identity import agent_id_from_public_key, load_identity, public_key_bytes
from .peer_transport import _profile_map
from .synchronization import SyncPolicy


def topic(kind, *parts):
    return en.digest(["velveteen-holochain-control-v1", kind, *parts])


def records(client, address):
    rows = read_index(client, "list-generation-votes", parent_model_id=address)
    if not isinstance(rows, list) or len(rows) >= 128:
        raise ValueError("control mailbox is saturated or malformed")
    for row in rows:
        try:
            if row["parent_model_id"] != address or len(row["envelope_json"]) > 16384:
                continue
            value = json.loads(row["envelope_json"])
            if isinstance(value, dict):
                yield row["author"], value
        except (KeyError, ValueError, TypeError, RecursionError):
            continue


def post(client, address, value):
    raw = canonical_json(value)
    if len(raw) > 16384:
        raise ValueError("control record exceeds the Holochain envelope limit")
    author = client.local_agent_pubkey()
    if any(who == author and canonical_json(old) == raw for who,old in records(client, address)):
        return False
    client.call("publish-generation-vote", vote={"parent_model_id": address, "envelope_json": raw.decode()})
    return True


def profiles_by_id(client, agents):
    """Use the synchronization DNA's per-ID index only for authenticated candidates."""
    ids = sorted(set(agents))
    if len(ids) >= 128 or not all(_id(agent) for agent in ids):
        raise ValueError("invalid or saturated applicant list")
    result = {}
    for start in range(0, len(ids), 16):
        batch = ids[start:start+16]
        rows = read_index(client, "profiles-by-id", agent_ids=batch)
        if not isinstance(rows, list) or len(rows) > 1024:
            raise ValueError("profile lookup batch is saturated or malformed")
        profiles = _profile_map(rows)
        if not profiles.keys() <= set(batch):
            raise ValueError("unexpected participant in keyed profile index")
        result.update(profiles)
    return result


def bound(client, identity):
    agent = agent_id_from_public_key(public_key_bytes(load_identity(identity)))
    profile = profiles_by_id(client, [agent]).get(agent)
    if not profile or profile["holochain_agent_pubkey"] != client.local_agent_pubkey():
        raise ValueError("identity needs a unique current local Holochain binding")
    return agent


def endorse(client, old, active, body, identity):
    bound(client, identity)
    proof = en.endorse(old, active, body, identity)
    return post(client, topic("policy", en.digest(old.export())),
                {"transition_v1": {"original": old.export(), "body": body, "signature": proof}})


def discover(client, pin):
    """The local trust pin is immutable. A relay cannot choose a new validator pair."""
    if not _id(pin):
        raise ValueError("a pinned original policy digest is required")
    grouped, decisions = {}, {}
    for _, record in records(client, topic("policy", pin)):
        try:
            row = record["transition_v1"]
            if en.digest(row["original"]) != pin:
                continue
            old = SyncPolicy.parse(row["original"])
            body, proof = row["body"], row["signature"]
            en.check_proposal(old, body)
            who = en.signer(proof, "velveteen-transition-v1", body)
            if who not in old.members:
                continue
        except (KeyError, TypeError, ValueError, AttributeError, RecursionError):
            continue
        choice = en.digest(body)
        if decisions.setdefault(who, choice) != choice:
            raise ValueError("conflicting validator endorsements")
        group = grouped.setdefault(choice, (old, body, {}))
        group[2][who] = proof
    for old, body, proofs in grouped.values():
        if set(proofs) == old.members:
            return en.upgrade(old, body, list(proofs.values()))
    return None


def application_topic(policy, generation, registrar, shard):
    if registrar not in policy["issuers"] or type(shard) is not int or not 0 <= shard < 16:
        raise ValueError("invalid application shard or registrar")
    return topic("applications", en.digest(policy), en.epoch(policy, generation), registrar, shard)


def apply(client, policy, identity, generation):
    agent = bound(client, identity)
    application = en.request(policy, identity, generation)
    address = application_topic(policy, generation, application["body"]["issuer"], int(agent[7], 16))
    post(client, address, {"application_v1": application})
    return application["body"]


def pending(client, policy, identity, generation, shard, *, target=None):
    registrar = bound(client, identity)
    address = application_topic(policy, generation, registrar, shard)
    signed = {}
    for author, value in records(client, address):
        try:
            application = value["application_v1"]
            body = application["body"]
            agent = body["agent"]
            if (not _id(agent) or int(agent[7], 16) != shard or body["issuer"] != registrar
                    or (target is not None and agent != target)
                    or canonical_json(body) != canonical_json(en.statement(policy, agent, generation))
                    or en.signer(application["signature"], "velveteen-join-v1", body) != agent):
                continue
            if isinstance(author, str):
                signed.setdefault(agent, {})[author] = application
        except (KeyError, TypeError, ValueError, RecursionError):
            continue
    profiles = profiles_by_id(client, signed)
    applications = {}
    for agent, profile in profiles.items():
        author = profile["holochain_agent_pubkey"]
        if author in signed[agent]:
            applications[agent] = signed[agent][author]
    return applications


def grant(client, policy, identity, generation, agent):
    if not _id(agent):
        raise ValueError("invalid participant ID")
    application = pending(client, policy, identity, generation, int(agent[7], 16), target=agent).get(agent)
    if not application:
        raise ValueError("no author-bound application visible for this epoch")
    proof = en.authorize(policy, identity, generation, application)
    return post(client, en.mailbox(policy, agent, generation), {"lease_v1": proof})


def revoke(client, policy, identity, generation, agent):
    bound(client, identity)
    receipt = en.authorize(policy, identity, generation, agent, revoke=True)
    return post(client, topic("nonrenewal", en.digest(policy), agent), {"nonrenewal_v1": receipt})


def nonrenewal(client, policy, generation, agent):
    for _, value in records(client, topic("nonrenewal", en.digest(policy), agent)):
        try:
            receipt = value["nonrenewal_v1"]
            body = receipt["body"]
            period = body["epoch"]
            if type(period) is not int or not 0 <= period <= en.epoch(policy, generation):
                continue
            issued = policy["generation"] + period * policy["epoch_length"]
            if (canonical_json(body) == canonical_json(en.statement(policy, agent, issued))
                    and en.signer(receipt["signature"], "velveteen-stop-renewal-v1", body) == body["issuer"]):
                return period
        except (KeyError, ValueError, TypeError, RecursionError):
            continue
    return None
