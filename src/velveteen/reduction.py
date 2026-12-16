"""Experimental streaming CPU reduction. No branch here grants activation authority."""
from dataclasses import dataclass

import torch

from .dataset import canonical_json, sha256_bytes


def commitment(value):
    return "sha256:" + sha256_bytes(canonical_json(value))


def tensor_digest(values):
    return commitment([(k, list(v.shape), sha256_bytes(v.contiguous().numpy().astype("<f8", copy=False).tobytes()))
                       for k, v in sorted(values.items())])


@dataclass
class Partial:
    sums: dict
    count: int
    root: str


def reduce_updates(items, *, fanout):
    """Fold verified leaves in canonical order, with at most fanout-1 sums per level."""
    if type(fanout) is not int or not 2 <= fanout <= 16:
        raise ValueError("invalid reduction fanout")
    levels, nodes = [], []
    agents, ids = set(), set()
    context = previous = None

    def merge(children):
        if len(children) == 1:
            return children[0]
        total = children[0].sums
        for child in children[1:]:
            if set(child.sums) != set(total):
                raise ValueError("tensor set mismatch")
            for name, value in child.sums.items():
                if value.shape != total[name].shape:
                    raise ValueError("tensor shape mismatch")
                total[name].add_(value)
        count = sum(c.count for c in children)
        node = {"children": [c.root for c in children], "count": count, "sum": tensor_digest(total)}
        nodes.append(node)
        return Partial(total, count, commitment(node))

    for item in items:
        m = item.manifest
        agent, cid = m["agent_id"], m["contribution_id"]
        binding = [m[k] for k in ("parent_checkpoint_id", "tokenizer_id", "model_config_sha256")]
        if agent in agents or cid in ids or previous is not None and agent <= previous:
            raise ValueError("duplicate or unordered reduction leaf")
        if context is not None and context != binding:
            raise ValueError("incompatible reduction parent or architecture")
        context, previous = binding, agent
        agents.add(agent)
        ids.add(cid)
        if not item.updates or any(v.dtype != torch.float32 or not torch.isfinite(v).all()
                                   for v in item.updates.values()):
            raise ValueError("invalid leaf tensors")
        sums = {k: v.detach().to(torch.float64) for k,v in item.updates.items()}
        part = Partial(sums, 1, commitment([binding, agent, cid, tensor_digest(sums)]))
        level = 0
        while True:
            if len(levels) == level:
                levels.append([])
            levels[level].append(part)
            if len(levels[level]) < fanout:
                break
            part = merge(levels[level])
            levels[level].clear()
            level += 1
    if len(agents) < 2:
        raise ValueError("insufficient contributors")
    carry = None
    for level in levels:
        children = level + ([carry] if carry else [])
        if children:
            carry = merge(children)
    evidence = {"version": "velveteen-sum-tree-v1", "fanout": fanout, "root": carry.root,
                "count": carry.count, "nodes": nodes}
    return carry.sums, evidence


def audit(items, evidence):
    sums, actual = reduce_updates(items, fanout=evidence["fanout"])
    if canonical_json(actual) != canonical_json(evidence):
        raise ValueError("reduction evidence differs from independent reconstruction")
    return sums
