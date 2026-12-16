"""Schema 5 experimental reduction. Each reviewer handles one bounded node at a time."""
from __future__ import annotations

import math
import time
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from . import education, scheduling
from .checkpoint import load_checkpoint, read_checkpoint_metadata, save_checkpoint
from .checkpoint_sync import _verified_run
from .config import ModelConfig
from .dataset import canonical_json, load_prepared_dataset
from .enrollment import digest
from .federation import evaluate_individual, evaluate_local_delta, load_and_verify_contribution
from .generations import _id, model_identity
from .model import VelveteenLM
from .reduction import tensor_digest
from .synchronization import _model_id
from .tokenizer import ByteBPETokenizer

FANOUT = 3
RULES = digest(["velveteen-distributed-counted-v5", FANOUT, scheduling.VERSION,
                "binary64-sum-ordered-children", "one-member-one-update",
                "two-independent-loss-gates", "retention-v1"])
# Original single-page charters remain pinned to RULES. Prefix activation
# requires a new, explicit signature from each original authority.
PREFIX_DOMAIN = "velveteen-prefix-v1"
OPEN_RULES = digest(["velveteen-open-prefix-root-v1", RULES, PREFIX_DOMAIN, 16, scheduling.PAGE_SIZE,
                     "ordered-nibble-children", "reserved-lanes-v1", "layout-and-result-quorums"])


def depth(groups):
    if type(groups) is not int or groups < 1:
        raise ValueError("invalid number of reduction groups")
    height = 0
    while groups > 1:
        groups = (groups + FANOUT-1)//FANOUT
        height += 1
    return height


def slot(level, index, prefix=""):
    if (type(index) is not int or index < 0 or type(level) is not int or level < 0
            or len(prefix) > 64 or any(c not in "0123456789abcdef" for c in prefix)):
        raise ValueError("invalid tree position")
    return ("work" if level == 0 else "reduce", f"{prefix}/{level}/{index}")


def children(groups, level, index):
    if not 1 <= level <= depth(groups) or not 0 <= index * FANOUT**level < groups:
        raise ValueError("outside reduction tree")
    width = FANOUT ** (level-1)
    return range(index * FANOUT, min((index+1)*FANOUT, (groups+width-1)//width))


def validate_losses(network, losses):
    if type(losses) is not list or len(losses) != len(network.evaluation_datasets):
        raise ValueError("missing holdout results")
    for n, (row, dataset) in enumerate(zip(losses, network.evaluation_datasets, strict=True)):
        a, b = row["parent_loss"], row["candidate_loss"]
        if (row["dataset_id"] != dataset
                or not all(type(v) in (float, int) and math.isfinite(v) and v >= 0 for v in (a, b))
                or a-b < (0 if n else network.rounds.min_improvement)):
            raise ValueError("holdout regression or invalid result")


def _add(total, values, dtype):
    if values.keys() != total.keys():
        raise ValueError("invalid reduction tensor names")
    for k, v in values.items():
        if v.dtype != dtype or v.shape != total[k].shape or not torch.isfinite(v).all():
            raise ValueError("invalid reduction tensor")
        total[k].add_(v)
        if not torch.isfinite(total[k]).all():
            raise ValueError("reduction overflow")


class Reduction:
    def __init__(self, auth, active, evaluation):
        self.auth = auth
        self.network = network = auth.network
        if auth.charter["rules"] not in (RULES, OPEN_RULES) or "legacy" not in network.education:
            raise ValueError("explicit enrollment and reduction delegation required")
        self.base = Path(active["run"])
        _verified_run(self.base, active)
        self.parent = active
        self.config = ModelConfig.from_dict(active["architecture"])
        self.tokenizer = ByteBPETokenizer.load(self.base/"tokenizer.json")
        self.model = VelveteenLM(self.config).cpu()
        load_checkpoint(self.base, self.model, expected_tokenizer_id=self.tokenizer.tokenizer_id)
        self.state = self.model.state_dict()
        self.evaluation = evaluation
        self.data = [load_prepared_dataset(p) for p in evaluation]
        if tuple(item.manifest["dataset_id"] for item in self.data) != network.evaluation_datasets:
            raise ValueError("changed independent holdouts")

    def empty(self):
        return {k: torch.zeros_like(v, dtype=torch.float64) for k, v in self.state.items()}

    def leaf(self, folder, agent, book, lease):
        parent = self.parent
        rules = self.network.rounds
        item = load_and_verify_contribution(
            folder, expected_parent_id=parent["model_id"], expected_model_config_hash=digest(parent["architecture"])[7:],
            expected_architecture_version=self.config.architecture_version, expected_tokenizer_id=parent["tokenizer_id"],
            expected_context_length=self.config.context_length, base_state=self.state, max_update_norm=rules.max_update_norm)
        m = item.manifest
        if agent != m["agent_id"] or agent in self.auth.charter["eligible"] or agent in self.network.members:
            raise ValueError("ineligible or mismatched contributor")
        created = datetime.fromisoformat(m["created_utc"])
        if created.tzinfo is None or not -300 <= time.time()-created.timestamp() <= rules.max_age_seconds:
            raise ValueError("stale signed contribution")
        plan = scheduling.verify_assignment(book, parent, self.network.education, lease, m)
        losses = evaluate_individual(self.base, folder, parent["model_id"], self.evaluation, agent,
                                      m["contribution_id"], rules.max_update_norm, rules.min_improvement)
        validate_losses(self.network, losses)
        return item.updates, {"agent": agent, "id": m["contribution_id"], "work": plan["assignment_id"],
                              "dataset": m["dataset_id"], "lease": lease, "losses": losses}

    def work(self, book, index, admitted, fetch):
        group = book["groups"][index]
        if (not 1 <= len(group) <= 16 or not set(admitted) <= set(group)
                or len(set(group)) != len(group)):
            raise ValueError("invalid admission window")
        total, receipts = self.empty(), []
        for agent in sorted(group):
            if agent not in admitted:
                receipts.append({"agent": agent, "excluded": "outside certified collection"})
                continue
            updates, receipt = self.leaf(fetch(agent), agent, book, admitted[agent])
            _add(total, updates, torch.float32)
            receipts.append(receipt)
        summary = scheduling.summarize(book, self.parent, self.network.education, admitted,
                                        first_group=index, stop_group=index+1)
        return total, self._record(total, summary, 0, index, receipts), receipts

    def _record(self, total, summary, level, index, inputs):
        return dict(level=level, index=index, summary=summary, inputs=digest(inputs),
                    tensors=tensor_digest(total), policy=self.auth.policy)

    def verify_node(self, result, cert, level, index):
        s = result["summary"]
        if (result["policy"] != self.auth.policy or result["level"] != level or result["index"] != index
                or s["parent"] != self.parent["model_id"] or s["epoch"] != self.parent["generation"]
                or s["policy"] != digest(self.network.education)
                or not _id(result["tensors"]) or not _id(result["inputs"])
                or s["first_group"] != index * FANOUT**level
                or s["stop_group"] != min(s["groups"], (index+1) * FANOUT**level)
                or level > depth(s["groups"])):
            raise ValueError("mismatched reduction position or parent")
        scheduling.merge_summaries([s])
        self.auth.verify(self.parent, *slot(level, index, s["first_shard"]), digest(result), cert)

    def combine(self, groups, level, index, fetch):
        """Reconstruct from certified children. Never fetch grandchildren."""
        total, parts, inputs = self.empty(), [], []
        for child in children(groups, level, index):
            row, cert, values = fetch(level-1, child)
            self.verify_node(row, cert, level-1, child)
            if row["summary"]["groups"] != groups or tensor_digest(values) != row["tensors"]:
                raise ValueError("changed certified child tensors or group count")
            _add(total, values, torch.float64)
            parts.append(row["summary"])
            inputs.append(digest(row))
        summary = scheduling.merge_summaries(parts)
        return total, self._record(total, summary, level, index, inputs), inputs

    def candidate(self, sums, result, certificate, target):
        if self.auth.charter["rules"] != RULES:
            raise ValueError("this charter cannot activate a single-page result")
        summary = result["summary"]
        self.verify_node(result, certificate, depth(summary["groups"]), 0)
        if summary["count"] < 2 or tensor_digest(sums) != result["tensors"]:
            raise ValueError("invalid root sum or participation")
        checked = self.empty()
        _add(checked, sums, torch.float64)
        return self._finish(checked, result, target)

    def _finish(self, checked, result, target):
        """Apply a verified sum once, using the same loss, retention and checkpoint rules."""
        summary = result["summary"]
        delta = {k: v / summary["count"] for k, v in checked.items()}
        losses = evaluate_local_delta(self.base, delta, self.data, self.network.rounds.min_improvement, None)
        validate_losses(self.network, losses)
        model = VelveteenLM(self.config).cpu()
        model.load_state_dict({k: (v.double()+delta[k]).to(v.dtype) for k, v in self.state.items()}, strict=True)
        stage = education.progress(self.parent)["stage"]
        progression = scheduling.advance_summary(self.parent, self.network.education, summary,
            education.measure(self.model, self.tokenizer, stage), education.measure(model, self.tokenizer, stage))
        _, previous = read_checkpoint_metadata(self.base)
        target = Path(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent) as temp:
            path = Path(temp)/"candidate"
            self.tokenizer.save(path/"tokenizer.json")
            save_checkpoint(path, model, torch.optim.AdamW(model.parameters()), torch.Generator(),
                            previous["step"]+1, self.config, {"protocol": 5}, self.tokenizer.tokenizer_id,
                            digest(result), digest(result)[7:], {}, [previous["checkpoint_id"]])
            identity = model_identity(path, self.parent["model_id"])
            identity.pop("checkpoint_id")
            if target.exists():
                if model_identity(target, self.parent["model_id"])["model_id"] != identity["model_id"]:
                    raise ValueError("different candidate already staged")
            else:
                path.rename(target)
        # Bind the result, not a particular subset or ordering of sufficient signatures.
        return dict(**identity, generation=self.parent["generation"]+1, protocol=5, policy=self.auth.policy,
                    education=progression, losses=losses, root=result)


def verify_manifest(auth, parent, manifest, root_certificate):
    network = auth.network
    root = manifest["root"]
    s = root["summary"]
    if (auth.charter["rules"] != RULES or "allocation" in root or manifest["protocol"] != 5 or manifest["policy"] != auth.policy
            or root["policy"] != auth.policy or root["level"] != depth(s["groups"]) or root["index"] != 0
            or not _id(root["inputs"]) or not _id(root["tensors"])
            or manifest["parent_model_id"] != parent["model_id"] or manifest["generation"] != parent["generation"]+1
            or any(manifest[k] != parent[k] for k in ("architecture", "tokenizer_id", "version"))
            or not _id(manifest["weight_hash"]) or manifest["model_id"] != _model_id(manifest)):
        raise ValueError("incorrect experimental manifest")
    auth.verify(parent, *slot(root["level"], 0, s["first_shard"]), digest(root), root_certificate)
    validate_losses(network, manifest["losses"])
    e = manifest["education"]
    expected = scheduling.advance_summary(parent, network.education, s, e["before"], e["after"])
    if canonical_json(expected) != canonical_json(e):
        raise ValueError("invalid certified educational state")
