"""Local, independently scored retention checks in addition to the original exam."""
from __future__ import annotations

from collections import OrderedDict
import json
import math
import os

import torch
from torch.nn import functional as F

from . import enrollment as en
from .checkpoint_sync import _durable_json
from .generations import _id
from .parallel_layers import Stage
from .parallel_worker import MIB
from .study_material import probes
from .tokenizer import PAD_ID

DOMAIN = "velveteen-local-study-baseline-v1"
TOLERANCE = 1e-5


def _check(cancel):
    if cancel is not None and cancel.is_set():
        raise InterruptedError("study check stopped")


class StudyGuard:
    """Bind the baseline to the identity, tokenizer, original exam and fixed probes.

    Keep the small scores, never a second model. All learning and peer adoption
    checks run under the pipeline lock, before promotion or changing a pointer.
    """

    @classmethod
    def for_measurement(cls, pipe):
        """Build the seven checks without enabling mixed study or writing a baseline."""
        guard = cls()
        guard.cached = None
        guard.checked = None
        guard.baseline_tip = None
        guard.network_limits = {}
        guard.network_ceilings = {}
        guard.recovery_topics = ()
        # A connected peer can advertise the same previously measured
        # revision on every heartbeat. Only cache completed refusals.
        guard.declined = OrderedDict()
        guard.items = {}
        width = min(pipe.config.context_length, 64)
        for topic, examples in probes().items():
            # Score the answer end of each distinct example. Right padding is
            # never scored. Short prompts have no shared context with neighbours.
            pairs = []
            for text in examples:
                seq = pipe.tokenizer.encode(text, add_bos=True, add_eos=True)[-width-1:]
                gap = width + 1 - len(seq)
                pairs.append((seq[:-1] + [PAD_ID] * gap, seq[1:] + [-100] * gap))
            guard.items[topic] = torch.tensor(pairs, dtype=torch.long).unbind(1)
        return guard

    @classmethod
    def open(cls, pipe, evaluation, *, enable=False, cancel=None):
        path = pipe.root / "study-baseline.json"
        if not enable and not os.path.lexists(path):
            return None
        guard = cls.for_measurement(pipe)
        binding = en.digest([DOMAIN, evaluation, pipe.tokenizer.tokenizer_id, pipe.config.context_length, probes()])
        if path.is_symlink() or path.with_suffix(".tmp").is_symlink():
            raise ValueError("unsafe study baseline")
        if path.exists():
            if not path.is_file() or path.stat().st_size > 8192:
                raise ValueError("invalid study baseline file")
            saved = json.loads(path.read_bytes())
            body = saved["body"]
            if (en.signer(saved["signature"], DOMAIN, body) != pipe.owner
                    or body["binding"] != binding or not _id(body["tip"])
                    or not isinstance(body["limits"], dict) or body["limits"].keys() != guard.items.keys()
                    or any(type(x) not in (int, float) or not math.isfinite(x) or x < 0
                           for x in body["limits"].values())):
                raise ValueError("invalid study baseline")
            guard.limits = body["limits"]
        else:
            guard.limits = guard.measure(pipe, pipe.state, cancel)
            _check(cancel)
            body = dict(binding=binding, tip=pipe.tip, limits=guard.limits)
            _durable_json(path, dict(body=body, signature=en.sign(pipe.key, DOMAIN, body)))
        guard.baseline_tip = body["tip"]
        return guard

    @torch.no_grad()
    def measure(self, pipe, state, cancel=None):
        key = tuple(state["digests"])
        if self.cached and self.cached[0] == key:
            return self.cached[1]
        cfg = pipe.config
        width = min(cfg.context_length, 64)
        # One verified read per block for all subjects. Limit activation
        # storage for larger architectures by processing multiple groups.
        batch = max(1, min(8, (4*MIB) // (cfg.vocab_size * width),
                           (4*MIB) // (cfg.n_heads * width * width)))
        limit = max(1, (16*MIB) // (4 * cfg.d_model * width * batch))
        batches = [(topic, ids[j:j+batch], labels[j:j+batch])
                   for topic, (ids, labels) in self.items.items() for j in range(0, len(ids), batch)]
        loss = dict.fromkeys(self.items, 0.)
        head = pipe._local(state)
        for start in range(0, len(batches), limit):
            part = batches[start:start+limit]
            hidden = [head.embed(ids) for _, ids, _ in part]
            for i in range(1, cfg.n_layers + 1):
                _check(cancel)
                raw = (pipe._trial_block(state, i) if "_trial" in state else
                       pipe._read(i, state["digests"][i], state["placements"][i]))
                layer = Stage(cfg, i, raw)
                for j, x in enumerate(hidden):
                    hidden[j] = layer(x)
                del layer, raw
            for x, (topic, _, labels) in zip(hidden, part, strict=True):
                loss[topic] += float(F.cross_entropy(head.project(x).flatten(0, 1),
                                                     labels.flatten(), reduction="sum"))
        scores = {topic: value / int((self.items[topic][1] != -100).sum()) for topic, value in loss.items()}
        if not all(math.isfinite(x) for x in scores.values()):
            raise ValueError("nonfinite study evaluation")
        if state is pipe.state:
            self.cached = key, scores
        return scores

    def accepts(self, pipe, candidate, topic=None, cancel=None):
        proposed = self.measure(pipe, candidate, cancel)
        failures = self.excess(proposed, self.limits)
        if failures:
            if "_trial" not in candidate:
                # Only expose names for the exact rejected candidate. The signed
                # local limits and numeric results never leave this computer.
                candidate["_failed"] = tuple(failures)
            return False
        if topic is not None and proposed[topic] >= self.measure(pipe, pipe.state, cancel)[topic]:
            return False
        # Network objectives only constrain our own training. A peer can never
        # change our pinned checks or decide whether we adopt someone else's work.
        if "_trial" in candidate and self.network_limits:
            current = self.selected_scores(pipe.state) or self.measure(pipe, pipe.state, cancel)
            if not self.helps_recovery(current, proposed):
                return False
        self.checked = tuple(candidate["digests"]), proposed
        return True

    def decline(self, parent, tip, topics=()):
        """Evict the decision and its explanation together. Empty means the exam."""
        self.declined[parent, tip] = topics
        if len(self.declined) > 32:
            self.declined.popitem(last=False)

    @staticmethod
    def excess(scores, limits):
        return {k: scores[k] - (v + TOLERANCE) for k, v in limits.items() if scores[k] > v + TOLERANCE}

    def helps_recovery(self, current, proposed):
        """Close the gap in stages when no single lesson can repair every subject."""
        before = self.recovery_excess(current)
        after = self.recovery_excess(proposed)
        # Never introduce another failure. Already healthy subjects remain
        # protected even after the lagging computer has rejoined.
        return not after or (after.keys() <= before.keys() and math.fsum(after.values()) < math.fsum(before.values()))

    def recovery_excess(self, scores):
        result = self.excess(scores, self.network_limits)
        # A peer's selected model may already use its entire original
        # tolerance. Do not spend a second tolerance on a measured proxy.
        for topic, ceiling in self.network_ceilings.items():
            if scores[topic] > ceiling:
                result[topic] = max(result.get(topic, 0.), scores[topic] - ceiling)
        return result

    def selected_scores(self, state):
        """Only report measurements for the exact weights that became current."""
        for result in (self.checked, self.cached):
            if result and result[0] == tuple(state["digests"]):
                return result[1]
        return None
