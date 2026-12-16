"""Small deterministic runs guard the offline queue model and its measured inputs."""
from scripts.ci import parallel_benchmark as sim


def test_calibrated_replay_and_population_stress():
    calib = sim.calibration()
    assert len(calib["compact_step_seconds"]) == 4 and len(calib["registration_grant_seconds"]) == 9
    first = sim.scenario(4_000, .3, calib)
    assert first == sim.scenario(4_000, .3, calib)
    legacy, late, early = (first[mode] for mode in sim.MODES)
    assert legacy["incorporated"] <= 8
    assert 8 < early["incorporated"] <= early["pending_limit"]
    assert early["pending_work_peak"] <= early["pending_limit"]
    assert early["reassigned"] > 0 and early["reassignment_s"][0] >= sim.LEASE
    assert early["groups"] == 256 and early["levels"] == 6
    assert early["wasted_cpu_s"] < late["wasted_cpu_s"]
    assert early["payload_bytes"] < late["payload_bytes"]
    assert early["finality_s"] >= sim.LEASE
    assert early["idle_online_without_work"] > 0
    assert early["incorporated"] + early["invalid_or_duplicate"] == early["offered"]
    assert sim.scenario(10_001, .5, calib)[sim.MODES[0]]["blocked"] == "global profile guard"


def test_empty_online_population_waits_and_enrollment_defers():
    calib = sim.calibration()
    run = sim.scenario(10, 1., calib)
    for mode in sim.MODES:
        assert run[mode]["incorporated"] == 0 and run[mode]["finality_s"] is None
        assert run[mode]["contributions_per_hour"] == 0
    burst = sim.enroll(4096, calib, 19)
    assert burst["pools"] == 16 and burst["queue_limit"] == 64
    assert burst["deferred"] == 4096 - 16 * 64 and burst["issuer_outages"] > 0
    assert burst["latency_s"][0] < burst["latency_s"][1] < burst["latency_s"][2]


def test_lease_scheduler_replay_on_same_private_capacity_traces():
    from scripts.ci.lease_benchmark import workload

    baseline = workload(.3, recover=False, rounds=10)
    balanced = workload(.3, recover=True, rounds=10)
    assert baseline["assigned"] == balanced["assigned"]
    assert balanced["completed"] > baseline["completed"]
    assert balanced["completed"] <= balanced["assigned"]
    assert 0 < balanced["completions_after_handover"] <= balanced["handovers"]
    assert balanced["wasted_cpu_s"] <= balanced["busy_s"]
