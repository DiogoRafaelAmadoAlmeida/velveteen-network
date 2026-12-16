"""One bounded experimental window. Blank DHT views never count as completed work."""
import time

from . import enrollment as en, scheduling
from .education import progress
from .parallel_network import wait_for


def apply_for_work(channel, parent, steps, control):
    if control.is_set():
        raise InterruptedError("training is disabled")
    request = en.request(channel.network.education, channel.key, parent["generation"])
    channel.send({"application": request, "steps": steps}, "offers", parent["model_id"], cancel=control)


def select(channel, parent, expected, *, reserve=0, lead=15, lease_seconds=300, collection=120):
    """Single-page lab issuer. Only signed authorized participants enter a window."""
    policy = channel.network.education
    if policy["issuers"] != [channel.agent] or not 2 <= expected <= 16 or not 0 <= reserve <= expected-2:
        raise ValueError("use the bounded single-issuer drill policy")
    opened = time.monotonic()
    def offers():
        rows = channel.messages("offers", parent["model_id"])
        if len(rows) > 16:
            raise ValueError("subdivide the admission window")
        if len(rows) >= expected or (len(rows) >= 2+reserve and time.monotonic()-opened >= collection):
            return rows

    rows = wait_for("offers", offers, channel.timeout)
    channel.resolve(rows)
    grants, caps = {}, {}
    for agent, (author, value) in sorted(rows.items()):
        app = value["application"]
        if (channel.bindings[agent] != author or app["body"]["agent"] != agent
                or agent in channel.auth.charter["eligible"]):
            raise ValueError("unauthorized or mismatched offer")
        grants[agent] = en.authorize(policy, channel.key, parent["generation"], app)
        caps[agent] = value["steps"]
    book = scheduling.schedule(parent["model_id"], parent["generation"], caps, start=int(time.time())+lead,
                lease_seconds=lease_seconds, group_size=3, batch=2, reserve=reserve,
                cursors=progress(parent)["cursors"])
    proposal = {"spec": book["spec"], "events": [], "grants": grants}
    channel.send(proposal, "window", parent["model_id"])


def allocation(channel, parent):
    policy = channel.network.education
    issuer, = policy["issuers"]
    channel.resolve([issuer])
    def proposal():
        return channel.messages("window", parent["model_id"]).get(issuer)
    _, value = wait_for("allocation", proposal, channel.timeout)
    book = scheduling.restore(value["spec"], value["events"])
    scheduling.check(book, parent, policy)
    grants = value["grants"]
    spec = book["spec"]
    if (spec["batch"] != 2 or spec["group_size"] != 3 or spec["shard"] or spec["waiting"]
            or any(spec["prior"].values()) or len(grants)-spec["reserve"] < 2):
        raise ValueError("unexpected lab scheduling settings")
    if (set(book["spec"]["capacities"]) != set(grants) or book["events"]
            or set(grants) & set(channel.auth.charter["eligible"]) or len(grants) > 16):
        raise ValueError("invalid or overlapping grants in lab schedule")
    for agent, lease in grants.items():
        en.verify(policy, agent, parent["generation"], lease)
    if channel.agent in channel.auth.panel(parent, "reduce", "allocation"):
        channel.resolve(grants)
        def seen():
            observed = channel.messages("offers", parent["model_id"])
            return observed if observed.keys() >= grants.keys() else None
        offers = wait_for("signed work requests", seen, channel.timeout)
        for a in grants:
            if (offers[a][0] != channel.bindings[a]
                    or offers[a][1]["steps"] != book["spec"]["capacities"][a]):
                raise ValueError("unverified work claim")
        channel.decide(parent, "reduce", "allocation", value)
    approved, cert, _ = channel.await_certificate(parent, "reduce", "allocation")
    if en.digest(approved) != en.digest(value):
        raise ValueError("conflicting allocation")
    return book, grants, cert


def replace_expired(channel, parent, book, grants):
    """Both handover voters must see matching exclusions. Missing quorum halts the revision."""
    deadline = book["spec"]["start"] + book["spec"]["lease_seconds"]
    if channel.agent in channel.auth.panel(parent, "reduce", "replacement"):
        channel.resolve(book["assignments"])
        completed = {}
        time.sleep(max(0, book["spec"]["start"] - time.time()))
        while int(time.time()) < deadline:
            for a in book["assignments"].keys() - completed.keys():
                row = channel.messages("submission", parent["model_id"], a).get(a)
                if row and int(time.time()) < deadline:
                    signed = row[1]["manifest"]
                    task = book["assignments"][a]
                    if signed["agent_id"] != a:
                        raise ValueError("mismatched assignment sender")
                    scheduling.claim(book, a, task["id"], task["attempt"], int(time.time()))
                    scheduling.verify_assignment(book, parent, channel.network.education, grants[a], signed)
                    completed[a] = en.digest(row[1])
            time.sleep(1)
        updated = scheduling.reassign(book, deadline, list(completed), book["reserve"])
        channel.decide(parent, "reduce", "replacement", {"window": book["window"], "events": updated["events"],
                                                          "received": completed})
    decision, cert, _ = channel.await_certificate(parent, "reduce", "replacement")
    if decision["window"] != book["window"] or int(time.time()) < deadline:
        raise ValueError("invalid lease handover")
    updated = scheduling.restore(book["spec"], decision["events"])
    expected = scheduling.reassign(book, deadline, list(decision["received"]), book["reserve"])
    if updated != expected:
        raise ValueError("handover conflicts with the certified receipt window")
    channel.completed = decision["received"]
    return updated, cert
