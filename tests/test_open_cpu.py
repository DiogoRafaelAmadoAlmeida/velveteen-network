"""Offline benchmark argument and reservation checks without training or conductor processes."""
from pathlib import Path

import pytest

from velveteen import enrollment, scheduling


@pytest.fixture
def benchmark(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts" / "ci"))
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    import open_cpu
    return open_cpu


def test_defaults_and_process_cap(benchmark):
    paths = ["--alice", "fixture", "--readers", "fixture"]
    args = benchmark.options(paths)
    assert (args.contributors, args.processes) == (24, 2)
    args = benchmark.options(paths + ["--contributors", "65", "--processes", "1"])
    assert benchmark.process_limit(args.contributors, args.processes) == 1
    assert benchmark.process_limit(2, 4) == 2
    for option, value in (("--contributors", "1"), ("--processes", "0"), ("--processes", "-1")):
        with pytest.raises(SystemExit) as exc:
            benchmark.options(paths + [option, value])
        assert exc.value.code == 2


def schedules(count, steps):
    parent = enrollment.digest("offline seed")
    keys, plans, prior = set(), [], {}
    for i in range(count):
        prefix = f"{i:04x}"
        agent = "sha256:" + prefix.ljust(64, "0")
        book = scheduling.schedule(parent, 0, {agent: steps}, start=1, batch=2, shard=prefix, prior=prior)
        task = book["assignments"][agent]
        prior[str(task["lane"])] = task["offset"] + task["windows"]
        keys.add(agent)
        plans.append((book, {agent: "test grant"}))
    return plans, keys


@pytest.mark.parametrize("count", [2, 17, 24, 25, 48, 65, 257])
def test_zero_based_reservations_across_population_sizes(benchmark, count):
    plans, keys = schedules(count, benchmark.STEPS)
    lanes = benchmark.reservations(plans, keys)
    assert len(lanes) == min(count, scheduling.LANES)
    assert sum(end for _, end, _ in lanes.values()) == count * 24
    assert all(start == 0 and end == through for start, end, through in lanes.values())


def test_overlapping_second_pass_and_truncated_stream_are_rejected(benchmark):
    plans, keys = schedules(25, benchmark.STEPS)
    with pytest.raises(ValueError, match="incomplete"):
        benchmark.reservations(plans[:-1], keys)
    task, = plans[-1][0]["assignments"].values()
    assert task["offset"] == 24
    task["offset"] = 0
    with pytest.raises(ValueError, match="reservation"):
        benchmark.reservations(plans, keys)
