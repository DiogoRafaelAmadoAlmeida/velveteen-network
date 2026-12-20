"""Portable shared history with disposable identities, model fragments and local fetch functions."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
import hashlib
import struct
from threading import Barrier, Event
from unittest.mock import Mock

import pytest
import torch

from test_parallel_learning import lab, run
from velveteen import enrollment as en
from velveteen.config import ModelConfig
from velveteen.dataset import canonical_json, load_prepared_dataset
from velveteen.evolution import DISCOVERY_PROTOCOL
from velveteen.identity import create_identity, load_identity
from velveteen.language_data import DISCOVERY_LICENSE
from velveteen.model_parallel import _model_id
from velveteen.parallel_layers import Stage, initial, shared_identity_block, stages
from velveteen.parallel_worker import content
from velveteen.shared_history import DOMAIN, Journal, MAX_RECORD, rank

CFG = ModelConfig(context_length=8, vocab_size=260, d_model=8, n_heads=2, n_layers=2)
TOKENIZER, EVALUATION, DATA = map(en.digest, ("tokenizer", "holdout", "public"))


@pytest.fixture
def keys(tmp_path):
    paths = [tmp_path / name for name in ("left", "right")]
    for path in paths:
        create_identity(path)
    return [load_identity(path) for path in paths]


def journal(root, *, evaluation=EVALUATION, tokenizer=TOKENIZER, seed=2, **kwargs):
    digests = [content(initial(CFG, i, seed)) for i in stages(CFG)]
    return Journal(root, CFG, tokenizer, digests, evaluation, **kwargs)


def training_evidence(before=5., after=4.9):
    dataset = dict(dataset_id=DATA, dataset_source="Public sample", dataset_license="CC0-1.0",
                   dataset_manifest_hash=en.digest("manifest")[7:], sample_count=3, validation_sample_count=1)
    source = dict(dataset=DATA, provenance=dataset, evaluation=EVALUATION, start=1)
    return dict(accepted=True, before=before, after=after, loss=5.1, lr=.01, tokens=CFG.context_length,
                provenance=source)


def step(history, previous, key, *, before=5., after=4.9):
    parent = history.read(previous)
    new = dict(parent, generation=parent["generation"] + 1,
               digests=[en.digest([previous, i, after]) for i in range(len(parent["digests"]))])
    return history.append(previous, new, "train", key, **training_evidence(before, after))


def grow(history, previous, key, count=1):
    parent = history.read(previous)
    config = replace(ModelConfig.from_dict(parent["config"]), n_layers=parent["config"]["n_layers"] + count)
    seed = int(previous[7:23], 16)
    hashes = list(parent["digests"])
    for stage in range(len(hashes), config.n_layers + 1):
        hashes.append(content(shared_identity_block(config, stage, seed)))
    state = dict(parent, growth_peak=parent["growth_peak"] + count, config=config.to_dict(), digests=hashes)
    return history.append(previous, state, "grow", key, layers_added=count, seed=seed)


def signed(body, key):
    raw = canonical_json(dict(body=body, signature=en.sign(key, DOMAIN, body)))
    return content(raw), raw


def test_shared_growth_has_a_portable_byte_vector_and_starts_as_a_trainable_identity():
    seed = 0x0123456789ABCDEF
    rng = torch.get_rng_state()
    payload = shared_identity_block(CFG, 2, seed)
    assert content(payload) == "sha256:4bfd9979b5f72fb71f612fc2b554d8735ca718709f312c35ed720d4e756ea2c2"
    assert shared_identity_block(replace(CFG, n_layers=4096), 2, seed) == payload
    assert shared_identity_block(CFG, 2, seed + 1) != payload
    assert torch.equal(torch.get_rng_state(), rng)
    block = Stage(CFG, 2, payload)
    for name, value in block.named_parameters():
        if name.endswith(("attention.qkv.weight", "feed_forward.up.weight")):
            key = canonical_json(["velveteen-shared-growth-v1", seed, 2, name])
            raw = hashlib.shake_256(key).digest(value.numel() * 2)
            expected = [(n + 0.5) / 2**20 for (n,) in struct.iter_unpack("<h", raw)]
            assert value.flatten().tolist() == expected
        elif name.endswith("_norm.weight"):
            assert torch.all(value == 1)
        else:
            assert not torch.count_nonzero(value)
    x = torch.arange(24, dtype=torch.float32).reshape(1, 3, 8).requires_grad_()
    result = block(x)
    assert torch.equal(result, x)
    result.sum().backward()
    assert torch.all(x.grad == 1)
    assert torch.count_nonzero(block.blocks["1"].feed_forward.down.weight.grad)
    for stage, invalid in ((0, seed), (1, -1), (2, 2**64), (2, True)):
        with pytest.raises(ValueError):
            shared_identity_block(CFG, stage, invalid)


def test_independent_genesis_and_multi_author_recovery_after_original_is_offline(tmp_path, keys):
    a, b, c = [journal(tmp_path / name) for name in ("a", "b", "c")]
    assert a.genesis == b.genesis == c.genesis
    assert a.read(a.genesis)["author"] is None
    assert a.genesis != journal(tmp_path / "other", seed=3).genesis
    assert a.genesis != journal(tmp_path / "token", tokenizer=en.digest("other")).genesis
    assert a.genesis != journal(tmp_path / "test", evaluation=en.digest("other")).genesis
    t1, first = step(a, a.genesis, keys[0])
    t2, deeper = grow(a, t1, keys[0], 2)
    assert deeper["loss"] == first["loss"] and deeper["generation"] == first["generation"]
    assert deeper["digests"][:3] == first["digests"] and deeper["growth_peak"] == 3
    fetch = Mock(wraps=a.raw)
    assert b.sync(t2, fetch) == deeper
    assert [call.args[0] for call in fetch.call_args_list] == [t2, t1]
    t3, last = step(b, t2, keys[1], before=4.900001, after=4.7)
    assert first["author"] != last["author"]
    assert "placements" not in last and "owner" not in last
    assert c.sync(t3, b.raw) == last
    assert c.raw(t1) == a.raw(t1) and c.raw(t3) == b.raw(t3)
    assert c.sync(t3, lambda _: pytest.fail("unnecessary fetch")) == last
    assert journal(tmp_path / "c").verify(t3) == last


def test_real_accepted_training_receipt_omits_local_assignments_and_owner(lab, tmp_path):
    pipe = lab.pipe
    test = load_prepared_dataset(lab.test)
    h = Journal(tmp_path / "shared", pipe.config, pipe.tokenizer.tokenizer_id, pipe.state["digests"],
                test.manifest["dataset_id"])
    result = run(lab)
    assert result["accepted"]
    tip, body = h.append(h.genesis, pipe.state, "train", pipe.key, **pipe.state["evidence"])
    assert body["model_id"] == pipe.state["model_id"] and body["loss"] == result["after"]
    assert body["evidence"]["provenance"] == result["provenance"]
    assert h.verify(tip) == body and "placements" not in body


def test_generation_then_lower_score_depth_and_digest_give_a_total_order(tmp_path, keys):
    h = journal(tmp_path)
    root = h.genesis
    a, old = step(h, root, keys[0], after=4.8)
    b, better = step(h, root, keys[1], after=4.7)
    c, longer = step(h, a, keys[0], before=4.8, after=4.75)
    d, deeper = grow(h, c, keys[1])
    e, fork = grow(h, c, keys[0])
    assert rank(d, deeper) < rank(c, longer) < rank(b, better) < rank(a, old) < rank(root, h.read(root))
    assert d != e and deeper["model_id"] == fork["model_id"]
    assert min((d, e)) == min((d, deeper), (e, fork), key=lambda x: rank(*x))[0]
    assert h.verify(d) == deeper and h.verify(e) == fork


@pytest.mark.parametrize("damage", ["parent", "tokenizer", "evaluation", "depth", "growth_peak", "generation",
                                    "owner", "placements", "signature", "unchanged", "wrong_before", "backslide",
                                    "false_after", "not_finite", "credit", "rejected", "wrong_window", "overlap",
                                    "shape", "wrong_source", "negative_start", "extra_proof", "empty_license",
                                    "private_data", "conversation"])
def test_well_signed_but_invalid_transitions_do_not_install(tmp_path, keys, damage):
    source, target = journal(tmp_path / "a"), journal(tmp_path / "b")
    first, parent = step(source, source.genesis, keys[0])
    target.sync(first, source.raw)
    _, body = step(source, first, keys[1], before=4.9, after=4.8)
    ev, prov = body["evidence"], body["evidence"]["provenance"]
    if damage == "parent":
        body["previous"] = source.genesis
    elif damage == "tokenizer":
        body["tokenizer_id"] = en.digest("other")
    elif damage == "evaluation":
        body["evaluation"] = en.digest("other")
    elif damage == "depth":
        body["config"]["n_layers"] += 1
        body["growth_peak"] += 1
        body["digests"].append(en.digest("extra"))
    elif damage == "growth_peak":
        body["growth_peak"] = True
    elif damage == "generation":
        body["generation"] += 1
    elif damage in {"owner", "placements"}:
        body[damage] = []
    elif damage == "signature":
        body["author"] = parent["author"]
    elif damage == "unchanged":
        body["digests"] = parent["digests"]
    elif damage == "wrong_before":
        ev["before"] = 4.95
    elif damage == "backslide":
        ev["before"], ev["after"], body["loss"] = 4.900008, 4.900001, 4.900001
    elif damage == "false_after":
        body["loss"] = .001
    elif damage == "not_finite":
        ev["loss"] = float("nan")
    elif damage == "credit":
        ev["lr"] = True
    elif damage == "rejected":
        ev["accepted"] = False
    elif damage == "wrong_window":
        ev["tokens"] = CFG.context_length - 1
    elif damage == "overlap":
        prov["dataset"] = prov["provenance"]["dataset_id"] = EVALUATION
    elif damage == "shape":
        body["config"]["n_heads"] = 4
    elif damage == "wrong_source":
        prov["dataset"] = en.digest("wrong")
    elif damage == "negative_start":
        prov["start"] = -1
    elif damage == "extra_proof":
        prov["email"] = "private"
    elif damage == "empty_license":
        prov["provenance"]["dataset_license"] = " "
    elif damage == "private_data":
        prov["provenance"]["dataset_license"] = "Confidential"
    elif damage == "conversation":
        prov["provenance"]["dataset_source"] = "My conversations"
    cfg = ModelConfig.from_dict(body["config"])
    body["model_id"] = _model_id(cfg, body["tokenizer_id"], body["digests"])
    tip, raw = signed(body, keys[1])
    with pytest.raises(ValueError):
        target.sync(tip, lambda _: raw)
    assert target.verify(first) == parent
    assert not (target.root / (tip[7:] + ".json")).exists()


@pytest.mark.parametrize("damage", ["weights", "block", "seed", "peak", "depth", "cap", "score", "generation"])
def test_growth_is_deterministic_and_cannot_rewrite_prior_progress(tmp_path, keys, damage):
    h = journal(tmp_path)
    first, _ = step(h, h.genesis, keys[0])
    _, body = grow(h, first, keys[0])
    if damage in {"weights", "block"}:
        body["digests"][0 if damage == "weights" else -1] = en.digest("changed")
    elif damage == "seed":
        body["evidence"]["seed"] += 1
    elif damage == "peak":
        body["growth_peak"] -= 1
    elif damage == "depth":
        body["evidence"]["layers_added"] = 2
    elif damage == "cap":
        body["evidence"]["layers_added"] = 33
    elif damage == "score":
        body["loss"] = 3.2
    elif damage == "generation":
        body["generation"] += 1
    body["model_id"] = _model_id(ModelConfig.from_dict(body["config"]), TOKENIZER, body["digests"])
    tip, raw = signed(body, keys[0])
    with pytest.raises(ValueError):
        h.sync(tip, lambda _: raw)


def test_discovery_receipt_binds_edition_and_license(tmp_path, keys):
    h = journal(tmp_path)
    _, body = step(h, h.genesis, keys[0])
    proof = body["evidence"]["provenance"]
    proof.update(reader="pg-book-123", catalog=DISCOVERY_PROTOCOL,
                 book=dict(source_id="pg-book-123", dataset_id=DATA, title="A small test", author="Jane Norton",
                           bytes=2000, sha256=en.digest("source")[7:]))
    proof["provenance"].update(dataset_source="A small test", dataset_license=DISCOVERY_LICENSE)
    tip, raw = signed(body, keys[0])
    assert h.sync(tip, lambda _: raw) == body
    for field, value in (("bytes", -1), ("dataset_id", en.digest("other")), ("source_id", "pg-book-55"),
                         ("title", "Changed")):
        bad = deepcopy(body)
        bad["evidence"]["provenance"]["book"][field] = value
        tip, raw = signed(bad, keys[0])
        with pytest.raises(ValueError):
            h.sync(tip, lambda _: raw)
    proof["provenance"]["dataset_license"] = "unknown"
    tip, raw = signed(body, keys[0])
    with pytest.raises(ValueError):
        h.sync(tip, lambda _: raw)


def test_interrupted_and_oversized_downloads_cannot_damage_a_prior_tip(tmp_path, keys):
    a, b = journal(tmp_path / "a"), journal(tmp_path / "b")
    one, first = step(a, a.genesis, keys[0])
    two, last = grow(a, one, keys[1])
    fetch = Mock(side_effect=[a.raw(two), TimeoutError("offline")])
    with pytest.raises(TimeoutError):
        b.sync(two, fetch)
    assert len(list(b.root.iterdir())) == 1
    for raw in (a.raw(two) + b" ", a.raw(one), bytes(MAX_RECORD + 1), b"\x80\x04N."):
        with pytest.raises(ValueError):
            b.sync(two, lambda _: raw)
    assert b.sync(two, a.raw) == last
    assert b.read(one) == first
    with pytest.raises(ValueError):
        b.raw("../private")
    record = b.root / (one[7:] + ".json")
    record.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="hash"):
        b.verify(two)
    with pytest.raises(ValueError, match="hash"):
        b.sync(one, a.raw)
    assert record.read_bytes() == b"corrupt"


def test_reject_unsafe_paths_bad_bytes_and_storage_exhaustion(tmp_path, keys):
    src = journal(tmp_path / "a")
    t, _ = step(src, src.genesis, keys[0])
    path = tmp_path / "b"
    h = journal(path, max_bytes=len(src.raw(src.genesis)))
    with pytest.raises(ValueError, match="storage"):
        h.sync(t, src.raw)
    target = tmp_path / "outside"
    target.write_bytes(src.raw(t))
    (h.root / (t[7:] + ".json")).symlink_to(target)
    with pytest.raises(ValueError, match="history file"):
        h.sync(t, src.raw)
    alias = tmp_path / "alias"
    alias.symlink_to(path, target_is_directory=True)
    with pytest.raises(ValueError, match="unsafe"):
        journal(alias)
    for raw in (b"{}", b"null", b'{"a":1,"a":1}', b"a" * (MAX_RECORD + 1)):
        with pytest.raises(ValueError):
            h.sync(content(raw), lambda _: raw)


def test_incremental_append_and_sync_visit_only_the_new_suffix(tmp_path, keys, monkeypatch):
    a, b = journal(tmp_path / "a"), journal(tmp_path / "b")
    tip = a.genesis
    for i in range(25):
        tip, _ = step(a, tip, keys[i % 2], before=5 - i / 100, after=5 - (i + 1) / 100)
    b.sync(tip, a.raw)
    parent = a.read(tip)
    watched = Mock(wraps=a.read)
    monkeypatch.setattr(a, "read", watched)
    new, body = a.append(tip, dict(parent, generation=26, digests=list(reversed(parent["digests"]))),
                         "train", keys[0], **training_evidence(4.75, 4.74))
    assert watched.call_count == 1
    fetch = Mock(wraps=a.raw)
    assert b.sync(new, fetch) == body
    fetch.assert_called_once_with(new)
    assert b.verify(new) == body


def test_simultaneous_announcements_reads_and_local_commit_publish_only_complete_records(tmp_path, keys):
    a, b = journal(tmp_path / "a"), journal(tmp_path / "b")
    one, first = step(a, a.genesis, keys[0])
    two, last = step(a, one, keys[1], before=4.9, after=4.8)
    barrier = Barrier(5, timeout=10)

    def fetch(tip):
        if tip == two:
            barrier.wait()
        return a.raw(tip)

    with ThreadPoolExecutor(max_workers=8) as pool:
        jobs = [pool.submit(b.sync, two, fetch) for _ in range(4)]
        barrier.wait()
        local = pool.submit(step, b, b.genesis, keys[0])
        reads = [pool.submit(b.verify, b.genesis) for _ in range(8)]
        assert all(job.result(timeout=10) == last for job in jobs)
        assert local.result(timeout=10) == (one, first)
        assert all(job.result(timeout=10) == a.read(a.genesis) for job in reads)
    assert b.verify(two) == last
    files = list(b.root.iterdir())
    assert len(files) == 3 and b._used == sum(path.stat().st_size for path in files)


def test_inflight_download_reserves_disk_and_does_not_block_reads_or_leak_space(tmp_path, keys):
    a = journal(tmp_path / "a")
    one, first = step(a, a.genesis, keys[0])
    two, _ = step(a, one, keys[1], before=4.9, after=4.8)
    budget = len(a.raw(a.genesis)) + max(len(a.raw(one)), len(a.raw(two)))
    b = journal(tmp_path / "b", max_bytes=budget)
    waiting, resume = Event(), Event()

    def fetch(tip):
        if tip == one:
            waiting.set()
            assert resume.wait(10)
            raise TimeoutError("offline")
        return a.raw(tip)

    with ThreadPoolExecutor(max_workers=2) as pool:
        future = pool.submit(b.sync, two, fetch)
        try:
            assert waiting.wait(10)
            assert b.raw(b.genesis) == a.raw(a.genesis)
            with pytest.raises(ValueError, match="storage"):
                b.sync(one, a.raw)
        finally:
            resume.set()
        with pytest.raises(TimeoutError):
            future.result(timeout=10)
    assert b.sync(one, a.raw) == first


def test_local_commit_refuses_substituted_pins_and_history_directory(tmp_path, keys):
    root = tmp_path / "journal"
    h = journal(root)
    state = h.read(h.genesis)
    for field in ("tokenizer_id", "evaluation"):
        with pytest.raises(ValueError, match="lineage"):
            h.append(h.genesis, dict(state, **{field: en.digest("other")}), "train", keys[0],
                     **training_evidence())
    relocated = root.rename(tmp_path / "alternative")
    root.symlink_to(relocated, target_is_directory=True)
    with pytest.raises(ValueError, match="address"):
        h.read(h.genesis)
