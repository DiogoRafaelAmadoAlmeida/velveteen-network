"""Loop behavior and adversarial receipts. No participant network is emulated here."""
from copy import deepcopy
from types import SimpleNamespace
from threading import Event
from unittest.mock import Mock

import pytest

from test_continuous_education import lab
from test_open_registry import activate, generation, trial
from velveteen import enrollment as en, open_training as ot
from velveteen.open_registry import OpenRegistry


def test_collection_intersection_requires_matching_independent_observations():
    a, b = sorted(map(en.digest, ["a", "b"]))
    grants = {a: "first", b: "second"}
    panel = {"x", "y"}
    records = {"x": ("cell1", [a, b]), "y": ("cell2", [b])}
    assert ot.common_receipts(panel, grants, records) == {b}
    for bad in ([a, a], [b, a], [en.digest("another")], [True], None):
        with pytest.raises(ValueError):
            ot.common_receipts(panel, grants, dict(records, x=("cell1", bad)))

    book = {"assignments": {b: {"id": "task"}}}
    evidence = [{"agent": a, "excluded": "outside certified collection"},
                {"agent": b, "work": "task", "lease": grants[b], "id": en.digest("update")}]
    row = {"inputs": en.digest(evidence)}
    assert ot._admitted(book, grants, row, {"x": {}, "y": {"evidence": evidence}}) == {b: grants[b]}
    for details in (evidence[1:], evidence[::-1], [evidence[0]]*2, [evidence[0], dict(evidence[1], lease="wrong")]):
        with pytest.raises(ValueError):
            ot._admitted(book, grants, {"inputs": en.digest(details)}, {"z": {"evidence": details}})


def test_late_member_verifies_prefix_before_only_latest_pull_and_rejects_bad_signatures(trial, monkeypatch):
    t = trial
    records = []
    for _ in range(2):
        generation_result = generation(t, t.multi)
        records.append(activate(t, generation_result))
    new = OpenRegistry(t.tmp_path/"new.json", t.network, t.charter, t.approvals)
    received, requests = [], []
    def pull(history, providers, local):
        assert len(history) == 2 and providers == ["reachable"] and local is None
        received.append(history[-1]["manifest"]["model_id"])
        return new.install(generation_result.target, history)[1]
    ch = SimpleNamespace(client=object(), network=t.network, registry=new, timeout=1, key="unused", transfer=Mock(),
                         check_consent=lambda: None, certified=lambda p, *_: p["generation"] < len(records),
                         finalized=lambda p: (records[p["generation"]], ["reachable"]), inherit=pull)
    monkeypatch.setattr(ot.admission, "request", lambda _, p, *args: requests.append(p["generation"]) or "proof")
    saved = deepcopy(records[1])
    records[1]["certificate"]["signatures"].pop()
    records[1]["certificate"]["signatures"].pop()
    with pytest.raises(ValueError):
        ot.catch_up(ch)
    assert not received and not requests and not new.path.exists()
    records[1] = saved
    assert ot.catch_up(ch)["generation"] == 2
    assert ot.catch_up(ch)["generation"] == 2
    assert received == [saved["manifest"]["model_id"]] and requests == [2]
    ch.transfer.finish_parent.assert_called_once_with(keep_checkpoints=False)
    ch.transfer._prune.assert_called_once()


def test_continues_across_parents_until_stop_without_count_or_round_argument(monkeypatch):
    control, submitted, installed = Event(), [], []
    status = Mock()
    learner = SimpleNamespace(control=control, cooldown=0, stats={}, _status=status)
    current = {"generation": 0}
    registry = SimpleNamespace(checked_training_state=lambda: {"active": dict(current), "history": []})
    transfer = SimpleNamespace(received=0, finish_parent=Mock())
    ch = SimpleNamespace(control=None, registry=registry, transfer=transfer,
                         certified=lambda *_: False, finalized=lambda _: ({"manifest": {}}, []))
    monkeypatch.setattr(ot, "offer", lambda *args: None)
    monkeypatch.setattr(ot, "contribute", lambda _, parent, __: submitted.append(parent["generation"]))
    monkeypatch.setattr(ot, "prune_approved", lambda *args: None)
    def advance(*_):
        current["generation"] += 1
        return dict(current, education={"count": 100 + current["generation"]})
    monkeypatch.setattr(ot, "inherit", advance)

    def stop_after_observation(row, active, record):
        installed.append(active["generation"])
        if active["generation"] == 257:
            control.set()

    ot.learn(ch, learner, observed=stop_after_observation)
    assert installed == list(range(1, 258)) and submitted == list(range(257))
    assert transfer.finish_parent.call_count == 257
    ot.learn(ch, learner)
    assert len(submitted) == 257 and ch.control.is_set()


def test_stop_prevents_binding_queries_and_publication(monkeypatch):
    ch = object.__new__(ot.OpenChannel)
    ch.control = Event()
    ch.control.set()
    ch.client = Mock()
    with pytest.raises(InterruptedError):
        ch.rows("unchecked")
    with pytest.raises(InterruptedError):
        ot.offer(ch, {}, SimpleNamespace(control=ch.control))
    ch.client.call.assert_not_called()


def test_periodic_binding_refresh_confirms_an_uncertain_write_and_obeys_stop(monkeypatch):
    ch = object.__new__(ot.OpenChannel)
    ch.client, ch.key, ch.agent = object(), object(), en.digest("one")
    ch.control, ch.timeout = Event(), 0
    ch.bindings = {ch.agent: "own-cell"}
    ch._profile_check, ch._renewal_pending = 0, False
    now = [100_000]
    monkeypatch.setattr(ot, "time", SimpleNamespace(time=lambda: now[0]))
    own = dict(holochain_agent_pubkey="own-cell", expires_at_unix_seconds=now[0]+300)
    read = Mock(return_value={ch.agent: own})
    publish = Mock(side_effect=TimeoutError("timeout"))
    monkeypatch.setattr(ot.coordination, "profiles_by_id", read)
    monkeypatch.setattr(ot.discovery, "register", publish)
    for _ in range(2):
        with pytest.raises(TimeoutError, match="renewed profile"):
            ch.refresh_profile()
    publish.assert_called_once_with(ch.client, ch.key)
    own["expires_at_unix_seconds"] = now[0]+ot.PROFILE_LIFETIME_SECONDS
    ch.refresh_profile()
    read.reset_mock()
    now[0] += 10
    ch.refresh_profile()
    read.assert_not_called()
    now[0] += ot.PROFILE_LIFETIME_SECONDS
    ch.control.set()
    with pytest.raises(InterruptedError):
        ch.refresh_profile()
    read.assert_not_called()
    ch.control.clear()
    own["holochain_agent_pubkey"] = "other-cell"
    with pytest.raises(ValueError, match="unexpected keyed"):
        ch.refresh_profile()
    publish.assert_called_once()


def test_capacity_is_private_device_sized_and_frozen_across_page_split(tmp_path, monkeypatch):
    from velveteen import resources
    parent = dict(model_id=en.digest("work"))
    learner = SimpleNamespace(control=Event(), root=tmp_path, thermal_limit=82, steps=12,
                              training_timeout=300, _status=Mock())
    ch = SimpleNamespace(check_consent=Mock(), network=SimpleNamespace(education={}),
                         client=object(), key="private", timeout=0)
    monkeypatch.setattr(ot.admission, "request", lambda *_: "proof")
    monkeypatch.setattr(resources, "temperature", lambda: 90)
    send = Mock(side_effect=[ValueError("discovery cell just split, recheck before publishing"),
                             True, ValueError("conflicting publication for this key")])
    monkeypatch.setattr(ot.scheduling, "publish_offer", send)
    with pytest.raises(ot.admission.Pending, match="cooling"):
        ot.offer(ch, parent, learner)
    send.assert_not_called()
    monkeypatch.setattr(resources, "temperature", lambda: None)
    (tmp_path/"capacity.json").write_text('{"seconds_per_step":40}')
    with pytest.raises(ot.admission.Pending, match="branch changed"):
        ot.offer(ch, parent, learner)
    (tmp_path/"capacity.json").write_text('{"seconds_per_step":1}')
    ot.offer(ch, parent, learner)
    assert [call.args[-1] for call in send.call_args_list] == [5, 5]
    assert ot._capacity(dict(model_id=en.digest("next")), learner) == 12
    with pytest.raises(ValueError, match="conflicting"):
        ot.offer(ch, parent, learner)


def test_full_local_checkpoint_cache_is_not_reported_as_missing_providers():
    from velveteen.checkpoint_sync import CheckpointStorageFull
    ch = SimpleNamespace(agent="learner", transfer=Mock(), resolve=Mock(), client=object(),
                         registry=Mock(), bindings={"signed": "peer"})
    ch.registry.replay.return_value = (None, {"model_id": en.digest("head")})
    ch.transfer._pull.return_value = "{}"
    ch.transfer._receive.side_effect = CheckpointStorageFull("local storage limit")
    with pytest.raises(CheckpointStorageFull, match="local storage"):
        ot.OpenChannel.inherit(ch, [{}], ["signed"])
    ch.registry.install.assert_not_called()


def test_profile_reads_isolate_failed_batch_without_replaying_authentication_failures(monkeypatch):
    ch = object.__new__(ot.OpenChannel)
    a, b = sorted(map(en.digest, ["left", "right"]))
    ch.control, ch.bindings, ch.timeout, ch.client = Event(), {}, 0, object()
    lookup = Mock(side_effect=[RuntimeError("remote read failed"), {a: {"holochain_agent_pubkey": "left"}},
                               RuntimeError("session unavailable"), {b: {"holochain_agent_pubkey": "right"}}])
    monkeypatch.setattr(ot.coordination, "profiles_by_id", lookup)
    monkeypatch.setattr(ot, "time", SimpleNamespace(sleep=Mock()))
    assert ch.resolve([a, b]) == {"left", "right"}
    assert [call.args[1] for call in lookup.call_args_list] == [[a,b], [a], [b], [b]]
    assert ch.resolve([b]) == {"right"} and lookup.call_count == 4
    for err, expected in ((RuntimeError("InvalidTokenError"), 1), (ValueError("ambiguous profile"), 1),
                          (RuntimeError("remote read failed"), 3)):
        ch.bindings.clear()
        lookup.reset_mock()
        lookup.side_effect = err
        with pytest.raises(type(err)):
            ch.resolve([a])
        assert lookup.call_count == expected and not ch.bindings
