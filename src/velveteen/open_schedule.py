"""Streaming allocation over authenticated, disjoint identity prefixes.

This module neither discovers peers nor certifies the view. A partial iterator
can yield local plans, but only successful exhaustion can produce a root.
"""
from . import enrollment, scheduling
from .generations import _id
from .prefix_reduction import _prefix


def _ordered(leaves):
    previous = None
    for leaf in leaves:
        if not isinstance(leaf, (tuple, list)) or len(leaf) != 2:
            raise ValueError("expected prefix and payload")
        prefix, payload = leaf
        if not _prefix(prefix) or previous is not None and (prefix <= previous or prefix.startswith(previous)):
            raise ValueError("expected sorted, disjoint nonempty prefixes")
        previous = prefix
        yield prefix, payload
    if previous is None:
        raise ValueError("empty prefix stream")


def _split(prefix, rows, keys, start, stop, limit):
    if stop - start <= limit:
        yield prefix, {keys[i]: rows[keys[i]] for i in range(start, stop)}
        return
    # Distinct fixed-length keys must differ by their last nibble. Skip
    # shared digits without recursively copying a heavily skewed source page.
    digit = 7 + len(prefix)
    while keys[start][digit] == keys[stop-1][digit]:
        digit += 1
    while start < stop:
        end = start + 1
        while end < stop and keys[start][digit] == keys[end][digit]:
            end += 1
        yield from _split(keys[start][7:digit+1], rows, keys, start, end, limit)
        start = end


def split_pages(pages, page_size):
    """Subdivide one source map at a time. Values can be arbitrary local records."""
    if not scheduling._integer(page_size, 1):
        raise ValueError("invalid page size")
    found = False
    for prefix, rows in _ordered(pages):
        if not isinstance(rows, dict) or any(not _id(a) or not a[7:].startswith(prefix) for a in rows):
            raise ValueError("invalid or misplaced participant identity")
        if rows:
            found = True
            yield from _split(prefix, rows, sorted(rows), 0, len(rows), page_size)
    if not found:
        raise ValueError("no participants in the available pages")


def books(parent, policy, pages, *, start, lease_seconds=1800, batch=2, group_size=3, page_size=8):
    """Yield the deterministic schedule and verified grants for each bounded leaf."""
    if not scheduling._integer(page_size, 1, scheduling.PAGE_SIZE):
        raise ValueError("invalid scheduling page size")
    base = scheduling._base(parent, policy)
    prior = scheduling._offsets({})
    for prefix, offers in split_pages(pages, page_size):
        capacities, grants = {}, {}
        for agent, offer in offers.items():
            if (not isinstance(offer, dict) or set(offer) != {"steps", "lease"}
                    or not scheduling._integer(offer["steps"], 1, 100)
                    or agent in policy["validators"] or agent in policy["issuers"]):
                raise ValueError("invalid contribution offer or reserved authority identity")
            enrollment.verify(policy, agent, parent["generation"], offer["lease"])
            capacities[agent], grants[agent] = offer["steps"], offer["lease"]
        book = scheduling.schedule(parent["model_id"], parent["generation"], capacities,
                                   start=start, lease_seconds=lease_seconds, batch=batch, group_size=group_size,
                                   shard=prefix, cursors=base, prior=prior)
        for task in book["assignments"].values():
            lane = str(task["lane"])
            prior[lane] += task["windows"]
            if not scheduling._integer(base[lane] + prior[lane]):
                raise ValueError("educational reservation overflow")
        yield book, grants


def fold(leaves, combine):
    """Reduce sorted leaves in postorder, retaining at most 16 children per open depth.

    combine(prefix, children) receives immediate children keyed by full prefix.
    Keep payloads compact (for example signed commitments). Unary branches are
    required so a sparse subtree cannot bypass an intermediate committee slot.
    """
    stack = [("", {})]

    def close():
        key, children = stack.pop()
        stack[-1][1][key] = combine(key, children)

    for prefix, payload in _ordered(leaves):
        while not prefix.startswith(stack[-1][0]):
            close()
        for depth in range(len(stack), len(prefix)):
            stack.append((prefix[:depth], {}))
        stack[-1][1][prefix] = payload
    while len(stack) > 1:
        close()
    return combine("", stack[0][1])
