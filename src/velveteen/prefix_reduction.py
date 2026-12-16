"""Experimental, transport-independent verification above certified schema 5 pages.

A work quorum commits to each branch's child layout before combining results.
Sibling ranges are disjoint by one hex digit. Only the page committee needs
identities or grants. An upper committee checks at most 16 direct child proofs
and streams one FP64 tensor set at a time. No slot here authorizes activation.
"""
from copy import deepcopy

import torch

from . import scheduling
from .dataset import canonical_json
from .enrollment import digest
from .generations import _id
from .parallel_reduction import OPEN_RULES, PREFIX_DOMAIN, RULES, _add, depth
from .reduction import tensor_digest

DOMAIN = PREFIX_DOMAIN
SUMMARY_FIELDS = {"parent", "epoch", "policy", "schedule", "first_group", "stop_group", "groups",
                  "first_shard", "last_shard", "count", "windows", "lanes"}


def _prefix(value):
    if not isinstance(value, str) or len(value) > 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("invalid identity prefix")
    return value


def plan_slot(prefix):
    return "work", f"{DOMAIN}/allocation/{_prefix(prefix)}"


def result_slot(layout):
    return ("reduce" if layout["children"] else "work"), f"{DOMAIN}/result/{_prefix(layout['prefix'])}"


def _reservation(summary):
    if not isinstance(summary, dict) or set(summary) != SUMMARY_FIELDS:
        raise ValueError("unexpected work summary fields")
    row = scheduling.merge_summaries([summary])
    row.update(count=0, windows=0)
    for span in row["lanes"].values():
        span[2] = span[0]
    return row


class PrefixMetadata:
    """Validate compact layout and result proofs without retaining historical model files."""

    def __init__(self, auth, parent):
        self.auth, self.parent = auth, parent
        self.policy = auth.network.education
        if auth.charter["rules"] not in (RULES, OPEN_RULES):
            raise ValueError("unexpected page reduction rules")
        self.base = scheduling._base(parent, self.policy)

    def layout(self, book):
        """Bind the whole scheduled page, including every exclusion and handover range."""
        reserved = scheduling.summarize(book, self.parent, self.policy, {})
        plan = dict(prefix=book["spec"]["shard"], prior=dict(book["spec"]["prior"]),
                    reserved=reserved, assigned=len(book["assignments"]), children={})
        self._end(plan)
        return plan

    def _end(self, plan):
        """Calculate all prior reservation counts required at the next sibling."""
        if not isinstance(plan, dict) or set(plan) != {"prefix", "prior", "reserved", "assigned", "children"}:
            raise ValueError("unexpected prefix layout fields")
        prefix, children = _prefix(plan["prefix"]), plan["children"]
        row = plan["reserved"]
        if (not isinstance(children, dict) or len(children) > 16
                or any(len(_prefix(k)) != len(prefix)+1 or not k.startswith(prefix) or not _id(v)
                       for k, v in children.items())
                or not prefix and not children
                or canonical_json(_reservation(row)) != canonical_json(row)
                or row["parent"] != self.parent["model_id"] or row["epoch"] != self.parent["generation"]
                or row["policy"] != digest(self.policy)
                or row["first_group"] != 0 or row["stop_group"] != row["groups"]
                or not scheduling._integer(plan["assigned"], row["groups"], 16 * row["groups"])):
            raise ValueError("incomplete or incompatible prefix layout")
        if children:
            if not (row["first_shard"].startswith(min(children)) and row["last_shard"].startswith(max(children))):
                raise ValueError("outside branch prefix range")
        elif (plan["assigned"] > scheduling.PAGE_SIZE or row["first_shard"] != prefix
              or row["last_shard"] != prefix):
            raise ValueError("invalid scheduling page range")
        prior = scheduling._offsets(plan["prior"])
        if prior != plan["prior"] or not prefix and any(prior.values()):
            raise ValueError("initial or missing reservation offsets")
        reserved = 0
        for lane, (start, end, _) in row["lanes"].items():
            if start != self.base[lane] + prior[lane]:
                raise ValueError("incorrect prior educational cursor")
            prior[lane] += end - start
            reserved += end - start
        if not plan["assigned"] <= reserved <= 800 * plan["assigned"]:
            raise ValueError("reservation count outside assigned capacity")
        return prior

    def branch(self, prefix, children):
        """Build the exact quorum proposal from direct child layouts in canonical order."""
        prefix = _prefix(prefix)
        if not isinstance(children, (list, tuple)) or not 1 <= len(children) <= 16:
            raise ValueError("invalid prefix fanout")
        ordered = sorted(children, key=lambda p: _prefix(p["prefix"]))
        commitments, prior = {}, ordered[0]["prior"]
        for child in ordered:
            key = child["prefix"]
            if len(key) != len(prefix)+1 or not key.startswith(prefix) or key in commitments:
                raise ValueError("missing, duplicate or non-immediate prefix child")
            if child["prior"] != prior:
                raise ValueError("gap or overlap in prior reservations")
            prior = self._end(child)
            commitments[key] = digest(child)
        plan = dict(prefix=prefix, children=commitments, prior=dict(ordered[0]["prior"]),
                    assigned=sum(p["assigned"] for p in ordered),
                    reserved=scheduling.merge_summaries([p["reserved"] for p in ordered]))
        self._end(plan)
        return plan

    def verify_metadata(self, plan, row, cert):
        """Check the signed child commitment before requesting any tensor bytes."""
        self._end(plan)
        if (set(row) != {"allocation", "summary", "inputs", "tensors"} or row["allocation"] != digest(plan)
                or not _id(row["inputs"]) or not _id(row["tensors"])
                or canonical_json(_reservation(row["summary"])) != canonical_json(plan["reserved"])
                or row["summary"]["count"] > plan["assigned"]):
            raise ValueError("certified summary differs from the planned range")
        self.auth.verify(self.parent, *result_slot(plan), digest(row), cert)


class PrefixReduction(PrefixMetadata):
    """Use a verified page Reduction and its pinned authority, parent and tensor shapes."""

    def __init__(self, reduction):
        if reduction.auth.network != reduction.network:
            raise ValueError("unexpected page reduction rules")
        super().__init__(reduction.auth, reduction.parent)
        self.red = reduction

    @staticmethod
    def _record(plan, summary, total, inputs):
        return dict(allocation=digest(plan), summary=summary, tensors=tensor_digest(total), inputs=digest(inputs))

    @staticmethod
    def _accumulate(total, row, tensors):
        if (not isinstance(tensors, dict) or not tensors or tensors.keys() != total.keys()
                or any(not isinstance(v, torch.Tensor) or v.device.type != "cpu" or v.requires_grad
                       or v.layout != torch.strided or v.dtype != torch.float64 or v.shape != total[k].shape
                       for k, v in tensors.items())
                or tensor_digest(tensors) != row["tensors"]
                or row["summary"]["count"] == 0 and any(v.count_nonzero() for v in tensors.values())):
            raise ValueError("invalid or changed certified sum")
        _add(total, tensors, torch.float64)

    def page(self, book, admitted, row, cert, tensors):
        """Verify the original full-page slot and every admitted grant before a prefix vote."""
        plan = self.layout(book)
        expected = scheduling.summarize(book, self.parent, self.policy, admitted)
        if canonical_json(row["summary"]) != canonical_json(expected):
            raise ValueError("incomplete page or mismatched count, offset or grant")
        self.red.verify_node(row, cert, depth(expected["groups"]), 0)
        total = self.red.empty()
        self._accumulate(total, row, tensors)
        return total, self._record(plan, expected, total, [digest(row)])

    def verify(self, plan, row, cert, tensors, *, total=None):
        """Authenticate one certified child and its FP64 payload against the committed layout."""
        self.verify_metadata(plan, row, cert)
        self._accumulate(self.red.empty() if total is None else total, row, tensors)

    def combine(self, plan, plan_certificate, fetch):
        """Recompute a proposed branch from the signed layout, never a provider's child list."""
        self._end(plan)
        if not plan["children"]:
            raise ValueError("expected a branch")
        self.auth.verify(self.parent, *plan_slot(plan["prefix"]), digest(plan), plan_certificate)
        total, children, summaries, inputs = self.red.empty(), [], [], []
        for key in sorted(plan["children"]):
            supplied = fetch(key)
            if not isinstance(supplied, (tuple, list)) or len(supplied) != 4:
                raise ValueError("missing certified prefix child")
            child, row, certificate, tensors = supplied
            del supplied
            if child["prefix"] != key or digest(child) != plan["children"][key]:
                raise ValueError("unexpected prefix child")
            self.verify(child, row, certificate, tensors, total=total)
            children.append(deepcopy(child))
            summaries.append(deepcopy(row["summary"]))
            inputs.append(digest(row))
            del tensors
        if canonical_json(self.branch(plan["prefix"], children)) != canonical_json(plan):
            raise ValueError("prefix plan does not match certified children")
        summary = scheduling.merge_summaries(summaries)
        return total, self._record(plan, summary, total, inputs)
