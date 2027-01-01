"""Opt-in next-token training for a signed, weight-sharded decoder session."""
from __future__ import annotations

from array import array
from collections.abc import Callable
from contextlib import ExitStack, closing
from copy import deepcopy
import json
from pathlib import Path
import re
import secrets
from threading import Event
from time import monotonic

import torch

from . import enrollment as en
from .book_progress import ReadingProgress
from .book_queue import BookQueue
from .checkpoint_sync import _durable_json
from .dataset import PreparedDataset, load_prepared_dataset
from .evolution import _checked_reader, _check_reader_evidence, _provenance
from .identity import agent_id_from_public_key, load_identity, public_key_bytes
from .learning_control import exclusive
from .model_parallel import Pipeline
from .study_guard import StudyGuard
from .study_material import probes
from .study_progress import StudyProgress

DOMAIN = "velveteen-pipeline-evaluation-v1"


def _check(cancel):
    if cancel.is_set():
        raise InterruptedError("pipeline learning stopped")


def _prepared(path):
    # Reject conversation manifests before opening their private JSONL files.
    kinds = {None, "language-pretraining", "language-pretraining-stream", "text-shard"}
    if json.loads((Path(path) / "manifest.json").read_bytes()).get("dataset_kind") not in kinds:
        raise ValueError("use a prepared public plain-text dataset")
    data = load_prepared_dataset(path)
    m = data.manifest
    if (m.get("dataset_kind") not in kinds or data.train_conversations is not None
            or data.validation_conversations is not None
            or any(not isinstance(m.get(k), str) or not m[k].strip()
                   or re.search(r"\b(private|confidential|chats?|conversations?)\b", m[k], re.I)
                   for k in ("source", "license"))
            or not data.train_documents or not data.validation_documents
            or not set(data.train_documents).isdisjoint(data.validation_documents)):
        raise ValueError("use a prepared public plain-text dataset with source and license")
    return data


def _tokens(tokenizer, documents, cancel):
    stream = array("q")
    for doc in documents:
        _check(cancel)
        stream.extend(tokenizer.encode(doc, add_bos=True, add_eos=True))
    _check(cancel)
    if len(stream) < 2:
        raise ValueError("empty token stream")
    return torch.frombuffer(stream, dtype=torch.long)


def _pin(pipeline, evaluation, cancel):
    """Check history through rollbacks, even if a local discovery cache has been evicted."""
    history = {}
    tip = pipeline.tip
    while True:
        _check(cancel)
        body = pipeline._event(tip)
        if body["action"] == "train":
            evidence = body["evidence"].get("provenance")
            if not isinstance(evidence, dict) or evidence.get("evaluation") != evaluation:
                raise ValueError("pipeline history has a different or missing evaluation pin")
            if "reader" in evidence or "book" in evidence:
                _check_reader_evidence(evidence, [evaluation])
                # Check every signed step, but keep only one receipt per book
                # in RAM. Prefer the local reader's original signed edition.
                key = evidence["reader"]
                author = body.get("author", pipeline.owner)
                if key not in history or author == pipeline.owner:
                    history[key] = {"body": evidence, "author": author}
        if body["previous"] is None:
            break
        tip = body["previous"]
    # Also remember the evaluation set if the first candidate is rejected.
    path = pipeline.root / "evaluation.json"
    pin = dict(initial=tip, evaluation=evaluation)
    if path.is_symlink():
        raise ValueError("unsafe pipeline evaluation pin")
    if path.exists():
        saved = json.loads(path.read_bytes())
        if saved.get("body") != pin or en.signer(saved["signature"], DOMAIN, pin) != pipeline.owner:
            raise ValueError("pipeline evaluation pin mismatch")
    else:
        _durable_json(path, dict(body=pin, signature=en.sign(pipeline.key, DOMAIN, pin)))
    return list(history.values())


class _BookHead:
    """Expose just the local acquisition workspace and verified reading history."""
    def __init__(self, pipeline, identity, test, history):
        self.root = self.seed_run = pipeline.root
        self.identity = identity
        self.agent = pipeline.owner
        self.seed = {"architecture": pipeline.config.to_dict()}
        self.test, self.history = test, history

    def material(self):
        return None, [self.test]

    def read(self):
        return {"history": self.history}


def _holdout(tokens, context, cancel, report, attempt):
    phase = "before"

    def windows():
        nonlocal phase
        which, phase = phase, "after"
        total = (tokens.numel() - 2) // context + 1
        for index, start in enumerate(range(0, tokens.numel() - 1, context)):
            _check(cancel)
            if index % 100 == 0:
                report(dict(status="evaluating", phase=which, window=index + 1, windows=total,
                            attempt=attempt, completed=attempt - 1))
                _check(cancel)
            window = tokens[start:start + context + 1].unsqueeze(0)
            yield window[:, :-1], window[:, 1:]
        _check(cancel)
    return windows


def train(pipeline: Pipeline, identity: Path, evaluation: Path, *, dataset: Path | None = None,
          discover_books: bool = False, mixed_curriculum: bool = False, steps: int = 1, lr: float = .01,
          cancel: Event, report: Callable[[dict], None], start_offset: int | None = None) -> dict:
    """Take one SGD step per attempt. Zero steps runs until stopped.

    Discovered books advance in order. Explicit public fixtures retain their
    requested learning rate and sampling offsets for reproducible experiments.
    The caller must designate only public, permitted plain text. File format and
    provenance checks cannot establish the privacy or licensing of arbitrary prose.
    """
    if type(discover_books) is not bool or (dataset is not None) == discover_books:
        raise ValueError("choose exactly one prepared dataset or book discovery")
    if type(mixed_curriculum) is not bool or mixed_curriculum and not discover_books:
        raise ValueError("mixed curriculum requires book discovery")
    if discover_books and start_offset is not None:
        raise ValueError("book discovery uses the saved reading position")
    if type(steps) is not int or steps < 0 or type(lr) not in (int, float) or not 0 < lr <= 1:
        raise ValueError("invalid pipeline training budget or learning rate")
    if not pipeline.worker.training or pipeline.state is None:
        raise ValueError("restore a pipeline and opt in to training first")
    if agent_id_from_public_key(public_key_bytes(load_identity(identity))) != pipeline.owner:
        raise ValueError("learning identity differs from pipeline owner")
    _check(cancel)
    with exclusive(pipeline.root / "training.lock"), ExitStack() as resources:
        test = _prepared(evaluation)
        evaluation_id = test.manifest["dataset_id"]
        validation = _tokens(pipeline.tokenizer, test.validation_documents, cancel)
        context = pipeline.config.context_length
        if dataset is not None:
            data = _prepared(dataset)
            raw = data.manifest.get("raw_sha256", data.manifest.get("input_sha256"))
            if (data.manifest["dataset_id"] == evaluation_id
                    or raw and raw == test.manifest.get("raw_sha256", test.manifest.get("input_sha256"))
                    or not set(data.train_documents).isdisjoint(test.validation_documents)):
                raise ValueError("training overlaps evaluation material")
            if str(data.manifest.get("source_id", "")).startswith("pg-book-"):
                raise ValueError("use discovery to verify a discovered book receipt")
            evidence = dict(dataset=data.manifest["dataset_id"], provenance=_provenance(data))
            tokens = _tokens(pipeline.tokenizer, data.train_documents, cancel)
            if tokens.numel() <= context:
                raise ValueError("training split needs more tokens than the context length")
        history = _pin(pipeline, evaluation_id, cancel)
        page = study = None
        with pipeline.lock:
            if pipeline.study_guard is None:
                pipeline.study_guard = StudyGuard.open(pipeline, evaluation_id, enable=mixed_curriculum, cancel=cancel)
        # A book-only reader can receive a network objective mid-session.
        reserved = {text for examples in probes().values() for text in examples}
        if dataset is not None and not reserved.isdisjoint(data.train_documents):
            raise ValueError("training overlaps study evaluation")
        if discover_books:
            head = _BookHead(pipeline, identity, test, history)
            books = resources.enter_context(closing(BookQueue(head)))
            if reserved:
                # Apply the same exclusions to downloads and cached editions
                # before they can be selected. Skip overlaps like any other
                # ineligible book instead of repeatedly reopening one.
                books.holdouts.append(PreparedDataset([], sorted(reserved), {"dataset_id": en.digest(probes())}))
            progress = ReadingProgress(books, pipeline, evaluation_id, lr, cancel)
            if mixed_curriculum:
                study = StudyProgress(books, pipeline, evaluation_id, lr, cancel, _tokens)
        completed = 0
        while not steps or completed < steps:
            _check(cancel)
            if not pipeline.worker.training:
                raise ValueError("training requires opt-in")
            observer = getattr(pipeline, "health", None) if discover_books else None
            practice = None
            if observer and not observer.unsaved:
                plan = observer.reading
                practice = plan.choose(books, pipeline, mixed_curriculum, lr, _tokens, cancel)
            supplement = not practice and study is not None and study.due
            if discover_books and page is None and not supplement and not practice:
                reader, wait = books.acquire(cancel, report)
                _check(cancel)
                if reader is None and study is None:
                    if cancel.wait(wait):
                        raise InterruptedError("book discovery stopped")
                    continue
                if reader is None:
                    supplement = True
                else:
                    data, evidence = _checked_reader(reader, books.holdouts, pipeline.root, pipeline.owner)
                    tokens = _tokens(pipeline.tokenizer, data.train_documents, cancel)
                    page = progress.open(data.manifest, tokens.numel() - 1)
            priorities = study._recovery if study else ()
            if practice:
                material, source, rate = practice.material, practice.source, practice.rate
                start, inputs, labels = practice.window(context)
                details = dict(practice=dict(mode=practice.mode, title=material.manifest["source"],
                                             position=practice.page.position, lr=rate))
            elif supplement:
                lesson, material = study.next()
                if not set(material.train_documents).isdisjoint(test.validation_documents):
                    raise ValueError("study unit overlaps evaluation material")
                start, inputs, labels = lesson.window(context)
                rate = lesson.rate
                source = dict(dataset=material.manifest["dataset_id"], provenance=_provenance(material))
                details = dict(study=lesson.report())
            elif page is not None:
                start, inputs, labels = page.window(tokens, context)
                rate = progress.rate
                material, source = data, evidence
                details = dict(book_id=evidence["reader"], reading=page.report(rate))
            else:
                start = secrets.randbelow(tokens.numel() - context) if start_offset is None else start_offset
                if type(start) is not int or not 0 <= start < tokens.numel() - context:
                    raise ValueError("invalid training window offset")
                window = tokens[start:start + context + 1].unsqueeze(0)
                inputs, labels, rate = window[:, :-1], window[:, 1:], lr
                material, source, details = data, evidence, {}
            provenance = dict(source, evaluation=evaluation_id, start=start)
            report(dict(status="training", attempt=completed + 1, completed=completed,
                        title=material.manifest["source"], dataset=source["dataset"], **details))
            _check(cancel)
            # The continuous reader synchronizes during the training report.
            # Rechoose a fresh window if that changed recovery priorities.
            # No transaction or cursor has been opened for this attempt yet.
            if study and not practice and priorities != study._recovery:
                continue
            # Between completed cursor transactions only. The comparison never
            # consumes a real target, teaches on an exam or times a normal step.
            if observer and not practice and observer.due(pipeline):
                from .layer_trial import try_layer
                try_layer(pipeline, lesson.tokens if supplement else tokens,
                          lesson.page.position if supplement else page.position, rate,
                          lesson.topic if supplement else None, material.train_documents, cancel)
                _check(cancel)
            with pipeline.lock:
                if pipeline.wire is not None:
                    pipeline.rebalance()
                    if any(pipeline.capacities[p]["training"] is not True
                           for row in pipeline.state["placements"] for p in row):
                        raise ValueError("a pipeline participant has not consented to training")
                _check(cancel)
                if practice and (plan is not observer.reading or observer.tip != pipeline.tip):
                    observer.select(pipeline)
                    continue  # Synchronization changed the head after selection.
                topic = practice.topic if practice else lesson.topic if supplement else None
                prefix = reading = None
                if observer:
                    current = practice.page if practice else lesson.page if supplement else page
                    stream = practice.tokens if practice else lesson.tokens if supplement else tokens
                    if not observer.unsaved:
                        prefix = observer.reading.prefix(pipeline, stream, start)
                    reading = dict(page=current, title=material.manifest["source"], topic=topic,
                                   dataset=source["dataset"], width=context, practice=practice,
                                   used=context + (prefix.size(1) if prefix is not None else 0))
                if supplement:
                    study.begin(lesson, source["dataset"], start)
                elif page is not None and not practice:
                    review = None
                    if page.position + context >= page.total:
                        # The book's own reserved paragraphs get a forward pass
                        # only. They never influence gradients or replace the
                        # independent pinned exam that gates every proposal.
                        review_tokens = _tokens(pipeline.tokenizer, data.validation_documents, cancel)
                        review_windows = _holdout(review_tokens, context, cancel,
                                                  lambda item: report(dict(item, phase="during book review")),
                                                  completed + 1)
                        with torch.no_grad():
                            review = (review_tokens.numel() - 1, pipeline._evaluate(pipeline.state, review_windows))
                        _check(cancel)
                    progress.begin(page, pipeline.tip, evidence["dataset"], start, review)
                holdout = _holdout(validation, context, cancel, report, completed + 1)
                parent, started = pipeline.tip, monotonic()
                pipeline.train_step(inputs, labels, lr=rate, holdout=holdout,
                                    provenance=provenance, cancel=cancel,
                                    **({"prefix": prefix} if prefix is not None else {}),
                                    **({"subject": topic} if topic else {}))
                elapsed = monotonic() - started
                completed += 1
                pipeline.last.update(completed=completed, attempt=completed)
                result = dict(status="completed", title=material.manifest["source"],
                              generation=pipeline.state["generation"], **deepcopy(pipeline.last))
                if practice:
                    result.update(details)
                elif supplement:
                    result["study"] = study.finish(lesson, result["accepted"])
                elif page is not None:
                    page = progress.finish(page, result["accepted"])
                    result["reading"] = page.report(progress.rate)
                    if page.position == page.total:
                        page = None
                if getattr(pipeline, "health", None) is not None:
                    pipeline.health.record(pipeline, parent, elapsed, reading=reading)
            report(deepcopy(result))
        return result
