"""Network activity is bounded, self-reported and independent of model authority."""
from copy import deepcopy
import json

from test_parallel_pool import online, restart, sessions
from velveteen import enrollment as en, learning_health, reader_totals
from velveteen.parallel_wire import _metadata


def health(pool):
    return pool.status()["learning_health"]


def test_peer_steps_keep_local_period_and_both_totals_through_growth_and_restart(sessions, tmp_path):
    a, b, c = sessions
    online(a, b)
    lesson = tmp_path / "lesson"
    assert a.train_once(lesson, lr=.001)["accepted"]
    assert not a.train_once(lesson, lr=1e-80)["accepted"]
    own = health(a)["active"]
    online(a, b)
    assert b.train_once(lesson, lr=.001)["accepted"]
    online(a, b)
    assert health(a)["active"] == own and own["attempts"] == 2
    assert health(b)["active"]["attempts"] == 1
    for p in (a, b):
        report = health(p)["network"]
        assert report["readers"] == 2 and report["attempts"] == 3 and report["accepted"] == 2
        assert report["seconds"] == own["seconds"] + health(b)["active"]["seconds"]
        assert report["gain"] == own["gain"] + health(b)["active"]["gain"]
        assert report["per_hour"] == report["gain"] * 3600 / report["seconds"]
        assert not report["unsaved"] and not report["legacy"]
    series = health(a)["series"]
    assert len(series) == 3
    a.close()
    again = restart(a)
    try:
        assert health(again)["active"] == own and health(again)["network"] == report
        online(again, b, c)
        for p in (again, b, c):
            assert health(p)["series"] == series
            assert health(p)["network"] == report
            assert health(p)["active"]["attempts"] == 0
    finally:
        again.close()


def test_relay_without_author_deduplicates_and_keeps_private_metrics_local(sessions, tmp_path):
    a, b, c = sessions
    lesson = tmp_path / "lesson"
    a.train_once(lesson, lr=1e-80)
    stale = a._hello()
    a.train_once(lesson, lr=1e-80)
    fresh = a._hello()
    assert a._greeting({})["reader_totals"] == []
    assert a._greeting(b._hello()) == fresh
    row, = fresh["reader_totals"]
    assert row.keys() == {"body", "signature"}
    assert row["body"].keys() == {"genesis", "author", "attempts", "accepted", "gain", "seconds"}
    assert "learning_health" not in fresh
    for packet in (fresh, stale, fresh):
        b._remember(a.pipe.owner, packet)
    c._remember(b.pipe.owner, b._hello())
    assert health(c)["network"] == health(a)["network"]
    assert health(c)["network"]["attempts"] == 2
    assert health(c)["active"]["attempts"] == 0
    assert c.pipe.tip == c.pipe.space and not c.pipe.health.due(c.pipe)
    c.close()
    again = restart(c)
    try:
        assert health(again)["network"] == health(a)["network"]
    finally:
        again.close()


def test_corrupt_forged_and_legacy_reports_cannot_break_membership_or_authorize_training(sessions, tmp_path):
    a, b, c = sessions
    a.train_once(tmp_path / "lesson", lr=1e-80)
    packet = a._hello()
    original, = packet["reader_totals"]
    b._remember(a.pipe.owner, packet)
    expected = health(b)
    for edit in ({"attempts": 2, "seconds": 90., "accepted": 3},
                 {"attempts": 3, "seconds": 0.}, {"attempts": 2, "seconds": 90., "gain": 1.},
                 {"author": c.pipe.owner, "attempts": 3}, {"genesis": c.pipe.owner, "attempts": 3},
                 {"attempts": True}, {"attempts": 5, "reading": {}}, {"attempts": 3, "seconds": -1}):
        body = dict(original["body"], **edit)
        signed = dict(body=body, signature=en.sign(a.pipe.key, reader_totals.DOMAIN, body))
        forged = dict(original, body=dict(original["body"], attempts=1234, seconds=999.))
        b._remember(a.pipe.owner, dict(packet, reader_totals=[None, {}, signed, forged]))
        assert health(b) == expected
    legacy = {key: value for key, value in packet.items() if key != "reader_totals"}
    b._remember(a.pipe.owner, legacy)
    assert health(b)["network"]["legacy"] == 1 and b.status()["peers"] == 2
    assert b.pipe.tip == b.pipe.space and not b.pipe.health.due(b.pipe)
    bad = deepcopy(original)
    bad["body"]["seconds"] = 123456.
    b.close()
    b.totals.path.write_text(json.dumps([bad]))
    again = restart(b)
    try:
        assert health(again)["network"]["attempts"] == 0
        again._remember(a.pipe.owner, packet)
        assert health(again) == expected
    finally:
        again.close()


def test_bounded_reports_reserve_local_space_and_ignore_unsafe_file(sessions, tmp_path, monkeypatch):
    a, b, c = sessions
    monkeypatch.setattr(reader_totals, "MAX_READERS", 2)
    for p in (a, b):
        p.train_once(tmp_path / "lesson", lr=1e-80)
        c._remember(p.pipe.owner, p._hello())
    original = c.identity.read_bytes()
    c.totals.path.unlink()
    c.totals.path.symlink_to(c.identity)
    assert c.train_once(tmp_path / "lesson", lr=.001)["accepted"]
    assert c.identity.read_bytes() == original
    totals = health(c)["network"]
    assert totals["limited"] and totals["unsaved"] and totals["readers"] == 2
    assert totals["accepted"] == 1 and c.pipe.state["generation"] == 1
    assert len(_metadata(c._hello())) < 2048


def test_reopen_after_adoption_interruption_and_reject_unrelated_branch(sessions, tmp_path):
    a, b, c = sessions
    online(a, b)
    assert a.train_once(tmp_path / "lesson", lr=.001)["accepted"]
    prior = a.pipe.health.path.read_bytes()
    online(a, b)
    for _ in range(2):
        assert b.train_once(tmp_path / "lesson", lr=.001)["accepted"]
    online(a, b)
    assert health(a)["active"]["attempts"] == 1
    a.close()
    a.pipe.health.path.write_bytes(prior)
    again = restart(a)
    try:
        assert health(again)["active"]["attempts"] == 1
        assert health(again)["series"] == health(b)["series"]
    finally:
        again.close()
    online(c)
    assert c.train_once(tmp_path / "other", lr=.001)["accepted"]
    a.pipe.journal.sync(c.pipe.tip, c.pipe.journal.raw)
    body = json.loads(prior)["body"]
    body["tip"] = c.pipe.tip
    a.pipe.health.path.write_text(json.dumps(dict(body=body, signature=en.sign(
        a.pipe.key, learning_health.DOMAIN, body))))
    again = restart(a)
    try:
        assert health(again)["active"]["attempts"] == 0
        assert health(again)["network"]["attempts"] == 3
    finally:
        again.close()
