"""Immediate training defaults and interruptible hard resource limits."""
from io import StringIO
from types import SimpleNamespace

import pytest

from velveteen import pacing
from velveteen.pacing import AdaptivePacer, ResourceSample


@pytest.fixture
def device():
    d = SimpleNamespace(now=0.0, sample=ResourceSample(55, 8192))
    d.pacer = AdaptivePacer(sample=lambda: d.sample, clock=lambda: d.now)
    return d


def test_round_time_and_upload_latency_never_add_idle_time(device):
    for elapsed in (0, .25, 4, 39.9, 120, 3600):
        device.now += elapsed
        assert device.pacer.decision() == pacing.Pace(0.0, "", False)


@pytest.mark.parametrize("warning,critical,used,reason", [
    (ResourceSample(temperature_c=81), ResourceSample(temperature_c=90), 0, "temperature"),
    (ResourceSample(available_mib=512), ResourceSample(available_mib=511), 0, "memory"),
    (ResourceSample(), ResourceSample(), .95, "storage"),
])
def test_only_measured_limits_pause_and_unknown_sensors_cannot_extend_hold(device, warning, critical, used, reason):
    p = device.pacer
    device.sample = warning
    assert p.decision(storage_fraction=used) == pacing.Pace(0.0, "", False)
    device.sample = critical
    pause = p.decision(storage_fraction=1.05 if used else 0)
    assert pause.blocked and pause.delay == 30 and reason in pause.reason
    device.sample = ResourceSample()
    device.now = 12.5
    assert p.decision().blocked and p.decision().delay == 17.5
    device.now = 29.99
    assert p.decision().delay >= 1
    device.now = 30
    assert p.decision() == pacing.Pace(0.0, "", False)


def test_custom_heat_limit_must_recheck_after_pause(device):
    p = AdaptivePacer(sample=lambda: ResourceSample(temperature_c=76), clock=lambda: device.now,
                      thermal_limit=75)
    assert p.decision().blocked
    device.now += 30
    assert p.decision().blocked and p.decision().delay == 30


@pytest.mark.parametrize("bad", [True, -1.0, float("nan"), float("inf"), None])
def test_invalid_readings_do_not_trigger_spurious_delays(device, bad):
    with pytest.raises(ValueError):
        device.pacer.decision(storage_fraction=bad)
    with pytest.raises(ValueError):
        AdaptivePacer(thermal_limit=bad)
    device.sample = ResourceSample(bad, bad)
    assert device.pacer.decision() == pacing.Pace(0.0, "", False)


def test_local_resource_reader_prefers_reclaimable_memory_then_portable_pages(monkeypatch):
    monkeypatch.setattr(pacing.resources, "temperature", lambda: 60)
    monkeypatch.setattr(pacing, "os", SimpleNamespace(
        sysconf={"SC_AVPHYS_PAGES": 262144, "SC_PAGE_SIZE": 4096}.__getitem__))
    monkeypatch.setattr(pacing, "Path", lambda _: SimpleNamespace(open=lambda **_: StringIO(
        "MemFree: 1 kB\nMemAvailable: 3145728 kB\n")))
    assert pacing.sample_resources() == ResourceSample(60, 3072)

    def unsupported(*_):
        raise OSError("no sensor")

    monkeypatch.setattr(pacing, "Path", unsupported)
    assert pacing.sample_resources().available_mib == 1024
    monkeypatch.setattr(pacing.resources, "temperature", unsupported)
    monkeypatch.setattr(pacing, "os", SimpleNamespace(sysconf=unsupported))
    assert pacing.sample_resources() == ResourceSample()
    assert AdaptivePacer().decision() == pacing.Pace(0.0, "", False)
