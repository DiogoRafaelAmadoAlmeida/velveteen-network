"""Experimental, pure scheduling rules for signed Holochain collection windows.

A page is a bounded, authenticated view of one identity prefix. Recompute it
from the same signed offers and handovers on each participating device. No
authority is created by a clock, a capacity report, or a call to this module.
"""
from __future__ import annotations

import math
from copy import deepcopy

from . import education, enrollment
from .catalog import SPLITS
from .dataset import canonical_json
from .enrollment import digest
from .generations import _id

VERSION = "velveteen-parallel-window-v1"
PAGE_SIZE = 64
LANES = 8 * len(SPLITS)
_KEYS = {str(i) for i in range(LANES)}


def _integer(value, low=0, high=2**63 - 1):
    return type(value) is int and low <= value <= high


def capacity(max_steps, *, seconds_per_step, lease_seconds, threads, memory_mib,
             storage_mib, payload_kib, bandwidth_kib, thermal_headroom, enabled=True,
             queue_depth=0, availability=1.0, tensor_copies=18):
    """Private, conservative step budget. Only share the resulting integer."""
    if (not _integer(max_steps, 1, 100) or not _integer(lease_seconds, 1, 86400)
            or not _integer(threads, 0, 4) or not _integer(memory_mib)
            or not _integer(storage_mib) or not _integer(bandwidth_kib)
            or not _integer(payload_kib, 1, 131072) or not _integer(queue_depth)
            or not _integer(tensor_copies, 1, 128) or type(enabled) is not bool
            or any(type(x) not in (int, float) or not math.isfinite(x)
                   for x in (availability, seconds_per_step, thermal_headroom))
            or not 0 <= availability <= 1 or not 0.000001 <= seconds_per_step <= 3600):
        raise ValueError("invalid private resource budget")
    if (not enabled or not threads or not bandwidth_kib or queue_depth or thermal_headroom <= 0
            or memory_mib * 1024 < payload_kib * tensor_copies or storage_mib * 1024 < 3 * payload_kib):
        return 0
    # Reserve 20% for jitter, and one upload and one catch-up download.
    seconds = .8 * lease_seconds * availability - 2 * payload_kib / bandwidth_kib
    return max(0, min(max_steps, int(seconds / seconds_per_step)))


def _offsets(values):
    if (not isinstance(values, dict) or not values.keys() <= _KEYS
            or not all(_integer(v) for v in values.values())):
        raise ValueError("invalid educational cursor vector")
    return {str(i): values.get(str(i), 0) for i in range(LANES)}


def _base(active, policy):
    if enrollment.current(policy, active)["version"] != enrollment.VERSION:
        raise ValueError("parallel work requires an authorized enrollment transition")
    # At the schema 3 boundary there may still be legacy per-identity offsets.
    return _offsets({} if active["generation"] == policy["generation"]
                    else education.progress(active)["cursors"])


def schedule(parent, epoch, capacities, *, start, lease_seconds=300, group_size=4,
             batch=1, cursors=None, reserve=0, shard="", waiting=None, prior=None):
    """Split/merge one prefix at an approved parent. prior counts earlier pages' reservations."""
    waiting = {} if waiting is None else waiting
    if (not _id(parent) or not _integer(epoch) or not _integer(start)
            or not _integer(lease_seconds, 1, 86400) or not _integer(batch, 1, 8)
            or not _integer(group_size, 2, 16) or not isinstance(capacities, dict)
            or not 1 <= len(capacities) <= PAGE_SIZE or not _integer(reserve, 0, len(capacities)-1)
            or not isinstance(shard, str) or len(shard) > 64
            or any(c not in "0123456789abcdef" for c in shard)
            or not isinstance(waiting, dict) or not waiting.keys() <= capacities.keys()
            or not all(_integer(age) for age in waiting.values())
            or any(not _id(a) or not a[7:].startswith(shard) or not _integer(n, 1, 100)
                   for a, n in capacities.items())):
        raise ValueError("invalid or full scheduling page, subdivide into identity prefixes")
    base = _offsets({} if cursors is None else cursors)
    prior = _offsets({} if prior is None else prior)
    spec = dict(parent=parent, epoch=epoch, start=start, capacities=dict(capacities),
                lease_seconds=lease_seconds, group_size=group_size, batch=batch,
                cursors=base, reserve=reserve, shard=shard, waiting=dict(waiting), prior=prior)
    window = digest([VERSION, spec])
    ranked = sorted(capacities, key=lambda a: (-waiting.get(a, 0), digest([VERSION, parent, epoch, a])))
    selected = ranked[:len(ranked)-reserve]
    count = (len(selected) + group_size - 1) // group_size
    # Balance the last two groups too. Every owner has exactly one slot.
    groups = [selected[i::count] for i in range(count)]
    next_offset = {k: base[k] + prior[k] for k in base}
    assignments = {}
    priority = {k: digest([VERSION, parent, k]) for k in next_offset}
    for group, members in enumerate(groups):
        for slot, agent in enumerate(members):
            # Prefer contiguous, under-studied ranges. The tie break rotates with the parent.
            key = min(next_offset, key=lambda k: (next_offset[k], priority[k]))
            steps = capacities[agent]
            windows = steps * batch
            assignments[agent] = dict(id=digest([window, group, slot]), group=group, owner=agent,
                                      lane=int(key), offset=next_offset[key], steps=steps,
                                      windows=windows, batch=batch, attempt=0, start=start,
                                      deadline=start + lease_seconds, renewed=False)
            next_offset[key] += windows
    return dict(version=VERSION, parent=parent, epoch=epoch, window=window, spec=spec, groups=groups,
                assignments=assignments, reserve=ranked[len(selected):], events=[])


def _indices(book, agents):
    if not isinstance(agents, (list, tuple, set, frozenset)) or len(agents) != len(set(agents)):
        raise ValueError("duplicate or malformed availability evidence")
    order = sorted(book["spec"]["capacities"])
    return sorted(order.index(a) for a in agents)


def _evolve(book, event):
    """Replay only certified events. No worker may rejoin after relinquishing its slot."""
    kind, now, *args = event
    if len(event) > 4:
        raise ValueError("invalid lease event")
    spec, assignments = book["spec"], book["assignments"]
    order = sorted(spec["capacities"])
    period = spec["lease_seconds"]
    if not _integer(now, book["events"][-1][1] if book["events"] else spec["start"]):
        raise ValueError("out-of-order lease decision")

    def agents(indices):
        if (not isinstance(indices, list) or len(indices) > PAGE_SIZE
                or not all(_integer(i, 0, len(order)-1) for i in indices) or sorted(set(indices)) != indices):
            raise ValueError("invalid claim indices")
        return {order[i] for i in indices}

    if kind == "renew":
        (owner,) = agents(args)
        task = assignments.get(owner)
        if task is None or task["renewed"] or not task["start"] <= now < task["deadline"]:
            raise ValueError("lease cannot be renewed")
        task.update(renewed=True, deadline=task["deadline"] + period)
    elif kind == "replace":
        finished, online = map(agents, args)
        previous_done = next((agents(e[2]) for e in reversed(book["events"]) if e[0] == "replace"), set())
        if not previous_done <= finished <= assignments.keys() or not online <= set(book["reserve"]):
            raise ValueError("unknown completion or replacement")
        expired = [t for a, t in assignments.items() if a not in finished and t["deadline"] <= now]
        changed = False
        for task in sorted(expired, key=lambda t: (t["deadline"], -t["steps"], t["id"])):
            matches = [a for a in online if spec["capacities"][a] >= task["steps"]]
            if not matches:
                continue
            new = min(matches, key=lambda a: (spec["capacities"][a], book["reserve"].index(a)))
            online.remove(new)
            book["reserve"].remove(new)
            previous = task["owner"]
            members = book["groups"][task["group"]]
            members[members.index(previous)] = new
            del assignments[previous]
            task.update(owner=new, attempt=task["attempt"]+1, start=now, deadline=now+period, renewed=False)
            assignments[new] = task
            changed = True
        if not changed:
            return False
    else:
        raise ValueError("unknown lease decision")
    book["events"].append(event)
    return True


def renew(book, owner, now):
    """Propose at most one extension per holder. Commit only after authorization."""
    result = deepcopy(book)
    _evolve(result, ["renew", now, *_indices(book, [owner])])
    return result


def reassign(book, now, completed, available):
    """Propose deterministic replacements from eligible online reserves, given completed owners."""
    result = deepcopy(book)
    _evolve(result, ["replace", now, _indices(book, completed), _indices(book, available)])
    return result


def restore(spec, events):
    """Expand a compact signed page, replaying its bounded, ordered lease history."""
    if not isinstance(events, list) or len(events) > 2 * PAGE_SIZE:
        raise ValueError("too many lease decisions")
    if not isinstance(spec, dict):
        raise ValueError("invalid schedule specification")
    try:
        result = schedule(**spec)
    except TypeError as exc:
        raise ValueError("invalid schedule specification") from exc
    for event in events:
        if not isinstance(event, list) or not _evolve(result, event):
            raise ValueError("redundant handover")
    return result


def check(book, active, policy):
    if (book["parent"] != active["model_id"] or book["epoch"] != active["generation"]
            or book["spec"]["cursors"] != _base(active, policy)
            or canonical_json(book) != canonical_json(restore(book["spec"], book["events"]))):
        raise ValueError("stale or conflicting window or educational cursor")
    return book


def claim(book, owner, work_id, attempt, now):
    """Check a live claim at the receiving committee's observation time, never a sender timestamp."""
    task = book["assignments"].get(owner)
    if (task is None or task["id"] != work_id or not _integer(attempt) or attempt != task["attempt"]
            or not _integer(now) or not task["start"] <= now < task["deadline"]):
        raise ValueError("stale or unassigned claim")
    return task


def _lesson(book, active, agent, policy, lease):
    task = book["assignments"].get(agent)
    if not task:
        raise ValueError("participant has no current assignment")
    enrollment.verify(policy, agent, active["generation"], lease)
    return dict(version=2, policy=digest(policy), stage=education.progress(active)["stage"],
                agent=agent, offset=task["offset"], windows=task["windows"], parent=active["model_id"],
                tokenizer=active["tokenizer_id"], lane=task["lane"], reader=list(SPLITS)[task["lane"]//8],
                lease=lease, assignment_id=task["id"], attempt=task["attempt"], group=task["group"])


def lesson(book, active, agent, policy, lease):
    """Return a versioned subdivision of a v2 reader, consumable by education.make_lesson."""
    return _lesson(check(book, active, policy), active, agent, policy, lease)


def verify_assignment(book, active, policy, lease, manifest):
    """Replay a bound lesson after checking the signed tensor bundle separately."""
    agent = manifest["agent_id"]
    plan = lesson(book, active, agent, policy, lease)
    task, config = book["assignments"][agent], manifest["training_config"]
    if (manifest["parent_checkpoint_id"] != active["model_id"] or manifest["tokenizer_id"] != active["tokenizer_id"]
            or not _integer(config["steps"], 1, 100) or not _integer(config["batch_size"], 1, 8)
            or config["steps"] != task["steps"] or config["batch_size"] != task["batch"]):
        raise ValueError("contribution is incompatible with its assigned work")
    education.verify_plan(active, manifest, plan)
    return plan


def summarize(book, active, policy, accepted, *, first_group=0, stop_group=None):
    """Check selected leases locally. Include excluded ranges to prevent a skipped cursor.

    Each lane stores [reserved start, reserved end, contiguous accepted end].
    Tensor and score verification and approval of the selected subset take
    place in the work committee, outside this arithmetic routine.
    """
    check(book, active, policy)
    groups = book["groups"]
    stop = len(groups) if stop_group is None else stop_group
    if not _integer(first_group, 0, len(groups)-1) or not _integer(stop, first_group+1, len(groups)):
        raise ValueError("invalid group range")
    subset = [a for g in groups[first_group:stop] for a in g]
    if not isinstance(accepted, dict) or not accepted.keys() <= set(subset):
        raise ValueError("selected participant outside group range")
    lanes, windows = {}, 0
    for a in subset:
        task = book["assignments"][a]
        offset = task["offset"]
        span = lanes.setdefault(str(task["lane"]), [offset, offset, offset])
        span[1] += task["windows"]
        if a in accepted:
            _lesson(book, active, a, policy, accepted[a])
            windows += task["windows"]
            if span[2] == offset:
                span[2] = span[1]
    shard = book["spec"]["shard"]
    return dict(parent=book["parent"], epoch=book["epoch"], policy=digest(policy),
                schedule=digest([book["window"], book["events"]]),
                first_group=first_group, stop_group=stop, groups=len(groups),
                first_shard=shard, last_shard=shard, count=len(accepted), windows=windows, lanes=lanes)


def _check_summary(row):
    if (not all(_id(row[k]) for k in ("parent", "policy", "schedule"))
            or not _integer(row["epoch"]) or not _integer(row["groups"], 1)
            or not _integer(row["first_group"], 0, row["groups"]-1)
            or not _integer(row["stop_group"], row["first_group"]+1, row["groups"])
            or not _integer(row["count"], 0, 16 * (row["stop_group"] - row["first_group"]))
            or not _integer(row["windows"], row["count"], 800 * row["count"])
            or not isinstance(row["lanes"], dict) or not row["lanes"].keys() <= _KEYS):
        raise ValueError("invalid work summary")
    for key in ("first_shard", "last_shard"):
        if (not isinstance(row[key], str) or len(row[key]) > 64
                or any(c not in "0123456789abcdef" for c in row[key])):
            raise ValueError("invalid summary prefix")
    if row["first_shard"] > row["last_shard"]:
        raise ValueError("inverted summary prefix")
    prefix = reserved = 0
    for span in row["lanes"].values():
        if (not isinstance(span, list) or len(span) != 3 or not all(_integer(v) for v in span)
                or not span[0] <= span[2] <= span[1] or span[0] == span[1]):
            raise ValueError("invalid lane summary")
        prefix += span[2] - span[0]
        reserved += span[1] - span[0]
    if not prefix <= row["windows"] <= reserved:
        raise ValueError("inconsistent educational counts")


def merge_summaries(summaries):
    """Fold up to 16 independently certified ranges. Never trust an unauthenticated row."""
    if not isinstance(summaries, (list, tuple)) or not 1 <= len(summaries) <= 16:
        raise ValueError("invalid summary fanout")
    for row in summaries:
        _check_summary(row)
    result = deepcopy(summaries[0])
    for row in summaries[1:]:
        if any(result[k] != row[k] for k in ("parent", "epoch", "policy")):
            raise ValueError("incompatible parent or policy")
        if result["schedule"] == row["schedule"]:
            if (result["stop_group"] != row["first_group"] or result["groups"] != row["groups"]
                    or result["first_shard"] != row["first_shard"] or result["last_shard"] != row["last_shard"]):
                raise ValueError("noncontiguous group ranges")
            result["stop_group"] = row["stop_group"]
        else:
            # Distinct signed pages must be complete, in prefix order, and disjoint.
            left, right = result["last_shard"], row["first_shard"]
            if (left >= right or right.startswith(left) or any(
                    r["first_group"] or r["stop_group"] != r["groups"] for r in (result, row))):
                raise ValueError("overlapping or incomplete page")
            result.update(last_shard=row["last_shard"], groups=result["groups"] + row["groups"],
                          schedule=digest([VERSION, "pages", result["schedule"], row["schedule"]]))
            result["stop_group"] = result["groups"]
        for lane, (start, end, through) in row["lanes"].items():
            span = result["lanes"].setdefault(lane, [start, start, start])
            if span[1] != start:
                raise ValueError("gap or overlap in reserved ranges")
            if span[2] == start:
                span[2] = through
            span[1] = end
        result["count"] += row["count"]
        result["windows"] += row["windows"]
    _check_summary(result)
    return result


def advance_summary(active, policy, summary, before, after):
    """Consume only a complete authenticated root and independently evaluated scores."""
    _check_summary(summary)
    if (summary["first_group"] or summary["stop_group"] != summary["groups"] or summary["count"] < 2
            or summary["epoch"] != active["generation"] or summary["parent"] != active["model_id"]
            or summary["policy"] != digest(policy)):
        raise ValueError("incomplete or stale educational root")
    cursors = _base(active, policy)
    for lane, (start, _, through) in summary["lanes"].items():
        if start != cursors[lane]:
            raise ValueError("summary skipped signed educational cursor")
        cursors[lane] = through
    state = education.progress(active)
    promoted = education.check_scores(policy, active, before, after)
    return dict(policy=digest(policy), stage=state["stage"] + int(promoted), studied=state["stage"],
                before=before, after=after, cursors=_offsets({}) if promoted else cursors,
                tokens=state["tokens"] + summary["windows"] * active["architecture"]["context_length"],
                schedule=summary["schedule"], count=summary["count"], windows=summary["windows"])


def advance(book, active, policy, accepted, before, after):
    return advance_summary(active, policy, summarize(book, active, policy, accepted), before, after)


def _offer_address(active, policy):
    _base(active, policy)
    return digest([VERSION, "capacity", digest(policy), active["model_id"], active["generation"]])


def publish_offer(client, active, policy, identity, lease, steps, *, control):
    """Offer one conservative step count per parent. Do not copy raw machine information."""
    from . import coordination, discovery
    from .identity import load_identity

    if control.is_set():
        raise InterruptedError("training stopped")
    if not _integer(steps, 1, 100):
        raise ValueError("no eligible capacity")
    address = _offer_address(active, policy)
    agent = coordination.bound(client, identity)
    enrollment.verify(policy, agent, active["generation"], lease)
    body = {"steps": steps, "lease": lease}
    proof = enrollment.sign(load_identity(identity), VERSION, [address, agent, body])
    if control.is_set():
        raise InterruptedError("training stopped")
    return discovery.publish(client, address, agent, {**body, "proof": proof})


def read_offers(client, active, policy, prefix="0"):
    """Read one bounded availability page before reserving work. Missing rows must be retried."""
    from . import coordination, discovery

    address = _offer_address(active, policy)
    page = discovery.page(client, address, prefix)
    if page.pending:
        return page, {}
    valid = {}
    for row in page.rows:
        agent, body = row["key"], row["body"]
        try:
            if set(body) != {"steps", "lease", "proof"} or not _integer(body["steps"], 1, 100):
                continue
            offer = {"steps": body["steps"], "lease": body["lease"]}
            if enrollment.signer(body["proof"], VERSION, [address, agent, offer]) != agent:
                continue
            enrollment.verify(policy, agent, active["generation"], body["lease"])
            valid[agent] = (row["author"], offer)
        except (ValueError, KeyError, TypeError):
            continue
    bindings = coordination.profiles_by_id(client, valid)
    return page, {a: offer for a, (author, offer) in valid.items()
                  if bindings.get(a, {}).get("holochain_agent_pubkey") == author}


def next_waiting(book, incorporated):
    """Update page-local waiting ages only from verified inclusions, never self-reports."""
    if not isinstance(incorporated, (set, frozenset)) or not incorporated <= book["assignments"].keys():
        raise ValueError("unassigned participant in fairness accounting")
    spec = book["spec"]
    return {agent: min(2**63 - 1, spec["waiting"].get(agent, 0) + 1)
            for agent in spec["capacities"] if agent not in incorporated}
