"""Deterministic local pacing without real waits, sensor changes or training."""
from io import StringIO
from types import SimpleNamespace

import pytest

from velveteen import pacing
from velveteen.pacing import AdaptivePacer, ResourceSample


@pytest.fixture
def device():
    d = SimpleNamespace(now=0.0, sample=ResourceSample(55, 8192, .8))
    d.pacer = AdaptivePacer(sample=lambda: d.sample, clock=lambda: d.now)
    return d


def test_fast_healthy_rounds_and_recovery_from_slow_publication(device):
    p = device.pacer
    assert p.decision().delay == 2.0
    p.observe(4, .25)
    healthy = p.decision()
    assert healthy.delay == 2.5 and not healthy.blocked
    assert p.decision() == healthy  # Additional status checks record no samples.
    p.observe(4, 12.75)
    slow = p.decision()
    assert slow.delay == 11.5 and "Holochain" in slow.reason and not slow.blocked
    p.observe(4, .25)
    assert healthy.delay < p.decision().delay < slow.delay
    for _ in range(10):
        p.observe(4, .25)
    assert p.decision() == healthy


def test_long_training_changes_rest_without_blocking_future_work(device):
    p = device.pacer
    p.observe(training_seconds=48, publication_seconds=.1)
    assert p.decision().delay == 8 and "training" in p.decision().reason
    p.observe(3600, 3600)
    assert p.decision().delay == 120 and not p.decision().blocked


def test_high_load_uses_monotonic_time_not_poll_count_and_decays_after_recovery(device):
    p = device.pacer
    device.sample = ResourceSample(load_per_cpu=1.2)
    baseline = p.decision()
    assert baseline.delay == 2
    device.sample = ResourceSample(load_per_cpu=1.5)
    first = p.decision()
    assert "CPU" in first.reason and first.delay > baseline.delay and not first.blocked
    for _ in range(100):
        assert p.decision() == first
    device.now += 16
    sustained = p.decision()
    assert sustained.delay > first.delay
    device.now += 16
    peak = p.decision()
    assert peak.delay > sustained.delay
    device.now += 1
    assert p.decision() == peak
    device.sample = ResourceSample(load_per_cpu=.2)
    device.now += 15
    assert baseline.delay < p.decision().delay < peak.delay
    device.now += 30
    assert p.decision() == baseline


@pytest.mark.parametrize("warning,critical,used,reason", [
    (ResourceSample(temperature_c=81), ResourceSample(temperature_c=90), 0, "temperature"),
    (ResourceSample(available_mib=512), ResourceSample(available_mib=511), 0, "memory"),
    (ResourceSample(), ResourceSample(), .95, "storage"),
])
def test_measured_hazards_pause_and_unknown_sensors_cannot_extend_hold(device, warning, critical, used, reason):
    p = device.pacer
    device.sample = warning
    caution = p.decision(storage_fraction=used)
    assert not caution.blocked and caution.delay > 2 and reason in caution.reason
    device.sample = critical
    pause = p.decision(storage_fraction=1.05 if used else 0)
    assert pause.blocked and pause.delay == 30 and reason in pause.reason
    device.sample = ResourceSample()
    device.now = 12.5
    assert p.decision().blocked and p.decision().delay == 17.5
    device.now = 29.99
    assert p.decision().delay >= 1
    device.now = 30
    assert not p.decision().blocked
    device.now = 46
    assert p.decision().delay == 2


def test_custom_heat_limit_must_recheck_after_pause(device):
    p = AdaptivePacer(sample=lambda: ResourceSample(temperature_c=76), clock=lambda: device.now,
                      thermal_limit=75)
    assert p.decision().blocked
    device.now += 30
    assert p.decision().blocked and p.decision().delay == 30


@pytest.mark.parametrize("bad", [True, -1.0, float("nan"), float("inf"), None])
def test_invalid_observations_cannot_corrupt_previous_estimate_or_request_a_spin(device, bad):
    p = device.pacer
    p.observe(8, 1)
    previous = p.decision()
    for train, publish in ((bad, 2), (2, bad)):
        with pytest.raises(ValueError):
            p.observe(train, publish)
    with pytest.raises(ValueError):
        p.decision(storage_fraction=bad)
    with pytest.raises(ValueError):
        AdaptivePacer(thermal_limit=bad)
    assert p.decision() == previous
    device.sample = ResourceSample(bad, bad, bad)
    assert p.decision() == previous


def test_cpu_ticks_detect_saturation_and_discount_stale_load(device, monkeypatch):
    monkeypatch.setattr(pacing, "Path", lambda _: SimpleNamespace(open=lambda **_: StringIO(
        "cpu  90 2 4 100 1 1 2 0 42 13\n")))
    assert pacing._cpu_ticks() == (200, 100)
    device.sample = ResourceSample(load_per_cpu=.1, cpu_ticks=(200, 100))
    device.pacer.decision()
    device.sample = ResourceSample(load_per_cpu=2., cpu_ticks=(300, 150))
    assert device.pacer.decision().delay == 2  # 50% idle despite trailing load
    device.sample = ResourceSample(load_per_cpu=.3, cpu_ticks=(400, 153))
    assert device.pacer.decision().reason == "High CPU load"


def test_local_resource_reader_prefers_reclaimable_memory_then_portable_pages(monkeypatch):
    monkeypatch.setattr(pacing.resources, "temperature", lambda: 60)
    monkeypatch.setattr(pacing, "os", SimpleNamespace(cpu_count=lambda: 4, getloadavg=lambda: (3., 2., 1.),
                        sysconf={"SC_AVPHYS_PAGES": 262144, "SC_PAGE_SIZE": 4096}.__getitem__))
    monkeypatch.setattr(pacing, "Path", lambda _: SimpleNamespace(open=lambda **_: StringIO(
        "MemFree: 1 kB\nMemAvailable: 3145728 kB\n")))
    assert pacing.sample_resources() == ResourceSample(60, 3072, .75)

    def unsupported(*_):
        raise OSError("no sensor")

    monkeypatch.setattr(pacing, "Path", unsupported)
    assert pacing.sample_resources().available_mib == 1024
    monkeypatch.setattr(pacing.resources, "temperature", unsupported)
    monkeypatch.setattr(pacing, "os", SimpleNamespace(cpu_count=lambda: 4, getloadavg=unsupported,
                                                     sysconf=unsupported))
    assert pacing.sample_resources() == ResourceSample()
    assert AdaptivePacer().decision() == pacing.Pace(2.0, "Normal training cooldown", False)
