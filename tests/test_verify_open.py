"""Real disposable signatures with synthetic observations. No native run or network."""
from copy import deepcopy
import json

import pytest

from scripts.ci.verify_open import load, main, verify
from test_continuous_education import lab
from test_open_registry import activate, generation, trial
from velveteen.enrollment import digest


def test_replay_open_certificates_observed_intervals_and_tamper(trial, tmp_path, capsys):
    report = dict(delegation=trial.registry.export(), rounds=[])
    for height in range(2):
        g = generation(trial, trial.multi)
        record = activate(trial, g)
        manifest = record["manifest"]
        # The first and last observed intervals meet only at a boundary.
        observations = [dict(**claim, step=12, model=manifest["model_id"], weight_hash=manifest["weight_hash"],
                             first_step_ns=100 * height + 1 + i * 5, last_step_ns=100 * height + 11 + i * 5)
                        for i, claim in enumerate(g.claims)]
        report["rounds"].append(dict(record=record, observations=observations))
    pin = digest(trial.lab.policy.export())
    file = tmp_path / "report.json"
    file.write_text(json.dumps(report))
    capsys.readouterr()  # Discard optimizer metrics before parsing the CLI response.
    main([str(file), "--pin", pin])
    summary = json.loads(capsys.readouterr().out)
    assert summary["externally_pinned"] and summary["approved_inputs"] == 6 * 24 * 128
    assert summary["final_model_id"] == trial.registry.read()["active"]["model_id"]
    assert summary["rounds"][0]["observed_overlap"] == dict(occupied_ns=20, peak_workers=2,
        peak_groups=2, multiple_groups_ns=10, multiple_workers_ns=10)
    assert not verify(load(file))["externally_pinned"]
    with pytest.raises(ValueError, match="pin"):
        verify(report, pin=digest("wrong founding policy"))
    for change in (
        lambda r: r["record"]["certificate"]["signatures"].clear(),
        lambda r: r["record"]["root_certificate"]["layout_proof"]["signatures"].pop(),
        lambda r: r["record"]["root_certificate"]["proof"]["signatures"].pop(),
        lambda r: r["record"]["manifest"]["education"].update(tokens=1),
        lambda r: r["observations"].pop(),
        lambda r: r["observations"][1].update(agent=r["observations"][0]["agent"]),
        lambda r: r["observations"][1].update(work=r["observations"][0]["work"]),
        lambda r: r["observations"][0].update(contribution=report["rounds"][0]["observations"][0]["contribution"]),
        lambda r: r["observations"][0].update(prefix=""),
        lambda r: r["observations"][0].update(weight_hash=digest("another model")),
        lambda r: r["observations"][0].update(first_step_ns=1),
        lambda r: r["observations"][1].update(last_step_ns=3),
        lambda r: r["observations"][0].update(step=True),
    ):
        altered = deepcopy(report)
        change(altered["rounds"][1])
        with pytest.raises(ValueError):
            verify(altered, pin=pin)
