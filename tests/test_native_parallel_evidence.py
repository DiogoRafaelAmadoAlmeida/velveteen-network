"""Offline regression for the recorded Linux trial. Replaying it never launches a conductor."""
from pathlib import Path

import pytest

from scripts.ci.verify_parallel import load, verify


TRIAL = Path(__file__).resolve().parents[1] / "evidence/parallel-v1/trial.json"
# Freeze the original schema 3 policy independently of fields in the input report.
PIN = "sha256:a9113f7e20286c578f55dd539423f74c47b68240874f75482f961cb45efcd483"
FINAL_MODEL = "sha256:262e455c60a6888c717ad9132f0d276a53a725614c0586153eefc15aac6e0009"
FINAL_WEIGHTS = "sha256:a50f8a5dd099c82f6c4d3e9ab4db792990077d114f8ca26151f1a338f44d07ae"


def test_native_trial_history_and_measured_overlap():
    summary = verify(load(TRIAL), pin=PIN)
    assert summary["externally_pinned"] and not summary["partial"]
    assert summary["scope"] == "single_host_report_replay" and summary["environment"] == "linux"
    assert (summary["conductors"], summary["measured_actors"], summary["initial_trainers"]) == (16, 15, 9)
    assert (summary["incorporated"], summary["approved_inputs"]) == (27, 82_944)
    rounds = summary["rounds"]
    assert [(r["generation"], r["installed_actors"], r["incorporated"], r["cumulative_inputs"])
            for r in rounds] == [(1, 14, 9, 27_648), (2, 14, 8, 52_224), (3, 15, 10, 82_944)]
    assert [r["group_tasks"] for r in rounds] == [[3, 3, 3], [3, 3, 2], [3, 3, 2, 2]]
    assert [r["depth"] for r in rounds] == [1, 1, 2]
    assert [r["final_signatures"] for r in rounds] == [4, 3, 3]
    assert rounds[1]["reassignment_seconds"] > 0 and summary["inherited_bytes"] == 99_577
    assert summary["reported_persistent_stops"] == 10
    # These are observed spans between optimizer step samples on one shared clock.
    assert [(o["peak_workers"], o["peak_groups"], o["multiple_groups_ns"])
            for o in (r["overlap"] for r in rounds)] == [
        (8, 3, 1_238_008_558), (6, 3, 2_345_616_117), (9, 4, 2_635_918_167)]
    assert all(loss["improvement"] > 0 for r in rounds for loss in r["holdouts"])
    assert all(r["next_stage"] == 0 and r["retention_after"] == [0, 0] for r in rounds)
    assert (rounds[-1]["model"], rounds[-1]["weight_hash"]) == (FINAL_MODEL, FINAL_WEIGHTS)


def test_native_trial_rejects_another_trust_root():
    with pytest.raises(ValueError, match="different original policy pin"):
        verify(load(TRIAL), pin="sha256:" + "0"*64)


def test_native_trial_rejects_a_changed_handover_receipt():
    report = load(TRIAL)
    audit = next(actor for actor in report["actors"].values() if actor["role"] == "audit")
    receipts = audit["rounds"][1]["receipts"]
    receipts[next(iter(receipts))] = "sha256:" + "0"*64
    with pytest.raises(ValueError, match="invalid authorization signature"):
        verify(report, pin=PIN)


def test_native_trial_requires_the_final_quorum():
    report = load(TRIAL)
    audit = next(actor for actor in report["actors"].values() if actor["role"] == "audit")
    audit["rounds"][-1]["record"]["certificate"]["signatures"].pop()
    with pytest.raises(ValueError, match="committee quorum unavailable"):
        verify(report, pin=PIN)


def test_smaller_cohort_replays_with_its_own_trust_anchor():
    # Independently calculated from the operator's pre-delegation registry.
    original = "sha256:58ea20d5204238888335f01ca2271207450d5246cbb602129e9828f37e0a79ca"
    report = load(TRIAL.with_name("control-four.json"))
    with pytest.raises(ValueError, match="different original policy pin"):
        verify(report, pin=PIN)
    summary = verify(report, pin=original)
    assert not summary["partial"] and summary["externally_pinned"]
    assert (summary["conductors"], summary["measured_actors"], summary["initial_trainers"]) == (11, 10, 4)
    assert (summary["reported_persistent_stops"], summary["approved_inputs"]) == (5, 36_864)
    assert [r["incorporated"] for r in summary["rounds"]] == [4, 3, 5]
    assert [r["overlap"]["peak_workers"] for r in summary["rounds"]] == [2, 1, 4]
    assert [r["overlap"]["peak_groups"] for r in summary["rounds"]] == [1, 1, 2]
    assert summary["rounds"][-1]["weight_hash"] == (
        "sha256:48c22fe43182f8b05abc6a48e4dbbc46da9a635fd84efca15d9303de4e1f30e9")
    assert summary["rounds"][1]["reassignment_seconds"] == pytest.approx(6.19402)
    assert summary["inputs_per_hour_during_rounds"] == pytest.approx(156117.125)
    assert all(loss["improvement"] > 0 for r in summary["rounds"] for loss in r["holdouts"])
