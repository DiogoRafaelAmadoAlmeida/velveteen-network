"""Local, independently scored retention checks in addition to the original exam."""
from __future__ import annotations

from collections import deque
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
        # A connected peer can advertise the same previously measured
        # revision on every heartbeat. Only cache completed refusals.
        guard.declined = deque(maxlen=32)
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
        if any(proposed[k] > bound + TOLERANCE for k, bound in self.limits.items()):
            return False
        if topic is not None and proposed[topic] >= self.measure(pipe, pipe.state, cancel)[topic]:
            return False
        self.checked = tuple(candidate["digests"]), proposed
        return True

    def selected_scores(self, state):
        """Only report measurements for the exact weights that became current."""
        for result in (self.checked, self.cached):
            if result and result[0] == tuple(state["digests"]):
                return result[1]
        return None
