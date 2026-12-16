"""Nonactivating transfer of certified prefix children over the schema 5 Holochain channel."""
from pathlib import Path

from safetensors import SafetensorError
from safetensors.torch import load_file

from .enrollment import digest
from .parallel_network import wait_for
from .parallel_transfer import PAYLOAD
from .prefix_reduction import plan_slot, result_slot

DOMAIN = "velveteen-certified-prefix-child-v1"


class PrefixExchange:
    """Transport completed proofs only. This class cannot vote or install a model."""

    def __init__(self, channel, forest):
        if channel.auth.policy != forest.auth.policy or channel.network != forest.auth.network:
            raise ValueError("different child and channel authority")
        self.channel, self.tree, self.parent = channel, forest, forest.parent

    def _reviewers(self, layout):
        return self.tree.auth.panel(self.parent, *result_slot(layout))

    def _check(self, plan, layout_proof, result, result_proof):
        prefix = plan["prefix"]
        if not prefix:
            raise ValueError("a root has no parent committee")
        self.tree.auth.verify(self.parent, *plan_slot(prefix), digest(plan), layout_proof)
        self.tree.verify_metadata(plan, result, result_proof)

    def publish(self, plan, layout_proof, result, result_proof, path):
        """A child reviewer serves only the fixed parent reviewers, never a public tensor."""
        self._check(plan, layout_proof, result, result_proof)
        ch = self.channel
        if ch.agent not in self._reviewers(plan):
            raise ValueError("only a selected child reviewer can advertise a sum")
        prefix = plan["prefix"]
        # The direct parent always has children and therefore uses a reduction panel.
        parent_slot = {"prefix": prefix[:-1], "children": True}
        recipients = ch.resolve(self._reviewers(parent_slot))
        path = Path(path)
        if path.is_symlink() or not path.is_file() or not 1 <= path.stat().st_size <= ch.transfer.limit:
            raise ValueError("invalid or oversized prefix payload")
        values = load_file(str(path), device="cpu")
        self.tree.verify(plan, result, result_proof, values)
        ref = ch.transfer.offer(path, recipients)
        ch.send(dict(layout=plan, layout_proof=layout_proof, result=result, proof=result_proof, reference=ref),
                DOMAIN, self.parent["model_id"], prefix)

    def combine(self, plan, proof):
        """Only pull children named by a verified parent layout and its quorum."""
        if self.channel.agent not in self._reviewers(plan):
            raise ValueError("only a selected parent reviewer can fetch children")
        commitments = []

        def fetch(key):
            child = self._child(key, plan["children"][key])
            commitments.append(digest(child[1]))
            return child

        total, result = self.tree.combine(plan, proof, fetch)
        if digest(commitments) != result["inputs"]:
            raise ValueError("child commitments differ from the approved ordering")
        self.commitments = commitments
        return total, result

    def _child(self, key, expected):
        ch = self.channel
        # The layout digest binds the child type. Resolve both bounded possible
        # panels first so an unbound mailbox author cannot cause a payload read.
        allowed = {agent for branch in (False, True)
                   for agent in self._reviewers(dict(prefix=key, children=branch))}
        ch.resolve(allowed)
        rejected, attempts = set(), {}
        commitment = None

        def read():
            nonlocal commitment
            rows = ch.messages(DOMAIN, self.parent["model_id"], key, sources=allowed)
            sources = {}
            for agent in sorted(allowed.intersection(rows) - rejected):
                author, value = rows[agent]
                try:
                    layout, record, proof = value["layout"], value["result"], value["proof"]
                    if (author != ch.bindings[agent] or layout["prefix"] != key or digest(layout) != expected
                            or agent not in self._reviewers(layout)):
                        continue
                    self._check(layout, value["layout_proof"], record, proof)
                    ref = value["reference"]
                except (KeyError, ValueError, TypeError, AttributeError, IndexError, RecursionError):
                    rejected.add(agent)
                    continue
                if commitment is not None and commitment != digest(record):
                    raise ValueError("conflicting certified prefix results")
                commitment = digest(record)
                sources[agent] = (layout, record, proof, ref)
            for agent, (layout, record, proof, ref) in sources.items():
                if attempts.get(agent, 0) >= 3:
                    continue
                attempts[agent] = attempts.get(agent, 0) + 1
                try:
                    if agent == ch.agent:
                        path = ch.transfer.served[ref["id"]]["paths"][PAYLOAD]
                    else:
                        path = ch.transfer.fetch(ch.client, ch.bindings[agent], ref)
                    values = load_file(str(path), device="cpu")
                    self.tree.verify(layout, record, proof, values)
                    return layout, record, proof, values
                except (TimeoutError, FileNotFoundError):
                    continue
                except RuntimeError as err:
                    if not any(term in str(err).lower() for term in ("timeout", "timed out", "unresponsive")):
                        rejected.add(agent)
                except (KeyError, TypeError, ValueError, OSError, SafetensorError):
                    rejected.add(agent)
            return None

        return wait_for("certified prefix child", read, min(ch.timeout, 180), interval=3)
