"""Private paired learning experiment. Only an unchanged identity block may leave it."""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
import shutil
from time import monotonic
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from . import learning_health as health
from .model_parallel import FAULT
from .parallel_layers import MAX_HEADER_BYTES, Stage, stages, weight_bytes
from .parallel_learning import _check, _holdout, _tokens
from .parallel_worker import MIB, content, updated
from .shared_history import LOSS_TOLERANCE, MIN_IMPROVEMENT
from .shared_model import SharedPipeline
from .study_guard import StudyGuard, TOLERANCE
from .study_material import probes


STEPS = 8
MARGIN = 1.10


def _examples(seed):
    """Original, evaluation-only examples. Vary them with the signed parent."""
    for i in range(8):
        n = 20 + (seed >> (8 * i) & 255)
        yield f"The ferry left at dawn with {n} passengers. At dusk it returned to the same pier."
        yield f"There are {n} pairs of gloves in a box. In total there are {2*n} gloves."
        yield f"The cart travels {3*n} metres in three seconds. Its average speed is {n} metres per second."
        yield f"In Python, len(list(range({n}))) returns {n}."
        yield f"The public archive lists {n} files. Check the publication date before citing a figure."
        yield f"English: We have {n} books. Portuguese: Temos {n} livros."
        yield f"Can I seat {n} guests in {n-1} chairs? No, you need one more chair."


class _Copy:
    """In-memory stages with the ordinary streaming evaluation and no worker or writer."""

    _evaluate = SharedPipeline._evaluate

    def __init__(self, config, raw):
        self.config = config
        self.raw = raw
        self.state = dict(digests=[content(data) for data in raw], placements=[[] for _ in raw])

    def _read(self, i, digest, hosts):
        return self.raw[i]

    def _local(self, state):
        return Stage(self.config, 0, self.raw[0])

    def score(self, tokens, cancel):
        return self._evaluate(self.state, _holdout(tokens, self.config.context_length, cancel, lambda _: None, 1))

    @torch.enable_grad()
    def proposal(self, window, rate, cancel):
        # Stage always decodes private tensors. Neither gradients nor the SGD
        # update can touch the serving cache, another arm or a book cursor.
        layers = [Stage(self.config, i, data) for i, data in enumerate(self.raw)]
        x = layers[0].embed(window[:-1].unsqueeze(0))
        for layer in layers[1:]:
            _check(cancel)
            x = layer(x)
        loss = F.cross_entropy(layers[0].project(x).flatten(0, 1), window[1:])
        if not torch.isfinite(loss):
            raise ValueError("invalid trial loss")
        loss.backward()
        _check(cancel)
        return _Copy(self.config, tuple(updated(layer, rate) for layer in layers))


@dataclass
class _Arm:
    model: _Copy
    loss: float
    scores: dict
    seconds: float = 0.
    accepted: int = 0

    def step(self, window, rate, validation, guard, subject, cancel):
        started = monotonic()
        candidate = self.model.proposal(window, rate, cancel)
        after = candidate.score(validation, cancel)
        if self.loss - after >= MIN_IMPROVEMENT:
            scores = guard.measure(candidate, candidate.state, cancel)
            if (all(scores[k] <= v + TOLERANCE for k, v in guard.limits.items())
                    and (subject is None or scores[subject] < self.scores[subject])):
                self.model, self.loss, self.scores = candidate, after, scores
                self.accepted += 1
        self.seconds += monotonic() - started


def _decision(control, larger, baseline, scores, fresh, control_test, larger_test):
    """Absolute gain, gain per second, transfer and retention must all agree."""
    a, b = baseline - control.loss, baseline - larger.loss
    numbers = [a, b, control.seconds, larger.seconds, fresh, control_test, larger_test,
               *scores.values(), *larger.scores.values()]
    if not all(map(math.isfinite, numbers)) or min(control.seconds, larger.seconds) <= 0:
        raise ValueError("invalid comparison")
    if larger.accepted < 2 or b - a < MIN_IMPROVEMENT or b < a * MARGIN:
        return "gain"
    if b / larger.seconds < MARGIN * a / control.seconds:
        return "speed"
    if min(fresh, control_test) - larger_test < MIN_IMPROVEMENT:
        return "transfer"
    if any(larger.scores[k] > v for k, v in scores.items()):
        return "retention"
    return "passed"


def _compare(pipe, parent, raw, block, windows, rate, subject, excluded, cancel):
    cfg = pipe.config
    guard = StudyGuard.for_measurement(pipe)
    control = _Copy(cfg, raw)
    larger = _Copy(replace(cfg, n_layers=cfg.n_layers + 1), raw + (block,))
    baseline = control.score(pipe.validation, cancel)
    scores = guard.measure(control, control.state, cancel)
    guard.limits = pipe.study_guard.limits if pipe.study_guard else scores
    if (pipe.state["loss"] is not None and abs(baseline - pipe.state["loss"]) > LOSS_TOLERANCE
            or any(scores[k] > v + TOLERANCE for k, v in guard.limits.items())
            or larger.score(pipe.validation, cancel) != baseline
            or guard.measure(larger, larger.state, cancel) != scores):
        return "baseline", {}
    examples = tuple(_examples(int(parent[7:23], 16)))
    reserved = set(examples)
    if (not reserved.isdisjoint(excluded)
            or any(not reserved.isdisjoint(group) for group in probes().values())):
        return "baseline", {}
    test = _tokens(pipe.tokenizer, examples, cancel)
    fresh = control.score(test, cancel)
    if larger.score(test, cancel) != fresh:
        return "baseline", {}
    a, b = _Arm(control, baseline, scores), _Arm(larger, baseline, scores)
    for i, window in enumerate(windows):
        # Same examples, learning rate and number of attempts. Alternate which
        # architecture goes first to reduce bias from warm-up and CPU load.
        for arm in ((a, b) if i % 2 == 0 else (b, a)):
            _check(cancel)
            arm.step(window, rate, pipe.validation, guard, subject, cancel)
    control_test, larger_test = a.model.score(test, cancel), b.model.score(test, cancel)
    verdict = _decision(a, b, baseline, scores, fresh, control_test, larger_test)
    pipe.starting_scores = scores
    return verdict, dict(control_gain=baseline - a.loss, larger_gain=baseline - b.loss,
                         control_accepted=a.accepted, larger_accepted=b.accepted,
                         control_seconds=a.seconds, larger_seconds=b.seconds, attempts=len(windows))


def _plan(pipe):
    """Reserve room for private copies, one added shard and the next normal proposal."""
    cfg = replace(pipe.config, n_layers=pipe.config.n_layers + 1)
    worker = pipe.worker
    if cfg.n_layers > 4096 or not pipe.ready or not worker.training or worker.storage_blocked:
        return None
    sizes = [weight_bytes(cfg, i) + MAX_HEADER_BYTES for i in stages(cfg)]
    # Cap even user-specified large budgets. Training the disposable copies
    # needs gradients, decoded weights and activations in addition to the cache.
    estimate = 8 * sum(sizes) + 4 * cfg.context_length * (
        3 * cfg.vocab_size + cfg.n_layers * (
            16 * cfg.d_model * cfg.ff_multiplier + 4 * cfg.n_heads * cfg.context_length))
    reserve = sum(sizes) + sizes[-1]
    if (estimate > min(256 * MIB, worker.budget - worker.current_bytes)
            or reserve > worker.disk_budget - worker.used or reserve > shutil.disk_usage(worker.root).free):
        return None
    if pipe.wire and (pipe.wire.pending or pipe.wire.warning or pipe.wire.network_error or
                      any(p["tip"] != pipe.tip for p in pipe.wire.members().values())):
        return None
    plan = pipe._plan(cfg)
    if min(map(len, plan)) < min(map(len, pipe.state["placements"])):
        return None
    return plan


def try_layer(pipe, tokens, position, rate, subject, excluded, cancel):
    """Called between steps under the reader lease. Leave the serving lock free during scoring."""
    observer = pipe.health
    with pipe.lock:
        if not observer.due(pipe):
            return
        width = pipe.config.context_length
        if tokens.numel() - position <= STEPS * width:
            return  # Wait for enough consecutive real training targets.
        parent = pipe.tip
        info = dict(generation=pipe.state["generation"], layers=pipe.config.n_layers)
        observer.trial_result(pipe, "testing", 0, **info)
        if observer.unsaved:
            observer.trial_result(pipe, "deferred", health.WINDOW, **info)
            return
    status, delay = "unavailable", health.WINDOW
    try:
        _check(cancel)
        with pipe.lock:
            if pipe.tip != parent or _plan(pipe) is None:
                status = "deferred"
                return
            raw = tuple(pipe._read(i, d, pipe.state["placements"][i])
                        for i, d in enumerate(pipe.state["digests"]))
            cfg = replace(pipe.config, n_layers=pipe.config.n_layers + 1)
            block = pipe._new_block(cfg, cfg.n_layers, int(parent[7:23], 16))
            snapshot = SimpleNamespace(config=pipe.config, validation=pipe.validation, state=pipe.state,
                                       tokenizer=pipe.tokenizer, study_guard=pipe.study_guard)
        windows = tokens[position:position + STEPS * width + 1].unfold(0, width + 1, width)
        verdict, details = _compare(snapshot, parent, raw, block, windows, rate, subject, excluded, cancel)
        _check(cancel)
        info.update(details)
        if verdict != "passed":
            status, delay = verdict, health.WINDOW * health.PATIENCE
            return
        with pipe.lock:
            if pipe.tip != parent:
                return
            plan = _plan(pipe)
            if plan is None:
                status = "deferred"
                return
            pipe.install_tested_layer(parent, plan, block, cancel)
            status, delay = "added", 0
            if pipe.study_guard:
                pipe.study_guard.checked = tuple(pipe.state["digests"]), snapshot.starting_scores
    except InterruptedError:
        status, delay = "interrupted", 0
        raise
    except FAULT:
        # Unavailable shards, capacity changes or failed scoring cannot promote
        # an experiment or consume an attempt in the normal training schedule.
        status = "unavailable"
    finally:
        with pipe.lock:
            if pipe.tip == parent or status == "added":
                observer.trial_result(pipe, status, delay, **info)
            else:
                observer.select(pipe)
