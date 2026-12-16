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


def test_native_founder_pin_and_first_complete_prefix():
    from scripts.ci.verify_open import DEFAULT
    pin = "sha256:b320feecc0e8ff98f92bd93f89e51a1289efbd9fa3cf3aa243692ca18af3aef0"
    summary = verify(load(DEFAULT), pin=pin)
    assert summary["final_weight_hash"] == "sha256:c5103466bb7c382b9e404dd426ab515c78fe7a1fb8ed652f4bc6df3feceb6bab"
    assert (summary["incorporated"], summary["approved_inputs"]) == (4, 12_288)
    first, = summary["rounds"]
    assert first["pages"] == 4 and first["observed_overlap"]["peak_groups"] == 2


def test_native_continuous_linux_replay_and_stop_observations():
    from scripts.ci.verify_open import DEFAULT
    pin = "sha256:5e4d3dc081a8eac4ecdb91e41a6dd09060c81d2f555cae2c8008f4ec3de64405"
    summary = verify(load(DEFAULT.with_name("continuous.json")), pin=pin)
    assert summary["reported_stops"] == 4 and summary["reported_conductors"] == 10
    assert summary["approved_inputs"] == 24_576 and summary["incorporated"] == 8
    assert [r["observed_overlap"]["peak_groups"] for r in summary["rounds"]] == [3, 4]
    assert summary["final_weight_hash"] == "sha256:c1c9d73119d598559469f8754e7f62938749c488228e83fb1176c47746ac9d34"


def test_native_growth_replays_both_certificates_and_matches_post_run_audit():
    from scripts.ci.verify_open import DEFAULT
    pin = "sha256:ef4f951d70cc11d56b40b7cca49812f28bc6f5a3d780db38a8e9e2e3251e20b1"
    report = load(DEFAULT.with_name("growth.json"))
    summary = verify(report, pin=pin)
    assert summary["reported_stops"] == 9 and summary["reported_conductors"] == 15
    assert summary["reported_late_joiners"] == 5 and summary["reported_inherited_bytes"] == 497_885
    assert [r["incorporated"] for r in summary["rounds"]] == [4, 9]
    assert summary["final_weight_hash"] == "sha256:c35b81a52a96a7695d3714c712b42492f81479a3e338435b2e0981885ed02682"
    # Check consistency only. A public file cannot reproduce the numerical
    # audit without each retained local receipt, signed update and checkpoint.
    checked = load(DEFAULT.with_name("growth-audit.json"))
    assert checked["original_pin"] == pin and summary["approved_inputs"] == checked["approved_inputs"] == 39_936
    for row, metrics, obs in zip(checked["rounds"], summary["rounds"], report["rounds"], strict=True):
        assert row["weight_hash"] == metrics["weight_hash"] and row["generation"] == metrics["generation"]
        assert row["verified_updates"] == metrics["incorporated"] == row["individual_loss_pairs"]
        assert row["aggregate_loss_pairs"] == 1 and row["flat_byte_equal_tensors"] == 15
        assert metrics["observed_overlap"]["peak_groups"] == metrics["incorporated"]
        assert max(r["first_step_ns"] for r in obs["observations"]) < min(r["last_step_ns"] for r in obs["observations"])


def test_native_hosted_growth_replays_two_late_installations_and_both_cohorts():
    from scripts.ci.verify_open import DEFAULT
    pin = "sha256:94ef8b28f269b9eea4a0a85d122cfb05eeb56d8172b67d679d27072ca9576b55"
    summary = verify(load(DEFAULT.with_name("hosted-growth.json")), pin=pin)
    assert summary["reported_stops"] == 6 and summary["reported_conductors"] == 12
    assert summary["reported_late_joiners"] == 2 and summary["reported_inherited_bytes"] == 199_154
    assert summary["approved_inputs"] == 30_720 and summary["incorporated"] == 10
    assert [(r["incorporated"], r["observed_overlap"]["peak_groups"]) for r in summary["rounds"]] == [(4, 4), (6, 6)]
    assert summary["final_weight_hash"] == "sha256:6b10d15b086da87c20e82203c3d2f6a776ce2667fae0d6915d12e54430094992"


def test_growth_report_checks_v1_inheritance_and_no_retroactive_contributions(trial):
    from scripts.ci.open_report import extract
    actors = {a: dict(agent=a, role="review", rounds=[]) for a in trial.reviewers}
    initial = dict(list(trial.multi.items())[:2])
    for h, pages in enumerate((initial, trial.multi)):
        g = generation(trial, pages)
        record = activate(trial, g)
        manifest = record["manifest"]
        installed = dict(model=manifest["model_id"], weight_hash=manifest["weight_hash"])
        if not h:
            inherited = dict(**installed, generation=1, received=100)
        for a in trial.reviewers:
            actors[a]["rounds"].append(dict(record=record, **installed))
        for i, claim in enumerate(g.claims):
            agent = claim["agent"]
            if agent not in actors:
                actors[agent] = dict(agent=agent, role="train", stopped=True, rounds=[])
                if h:
                    actors[agent].update(join_generation=1, inherited=inherited)
            actors[agent]["rounds"].append(dict(record=record, **installed, **claim, step=12,
                first_step_ns=100*h+1+i, last_step_ns=100*h+10+i))
    pin = digest(trial.lab.policy.export())
    run = dict(actors=actors, training_population=3, open_joiners=1, conductors=9, seconds=100,
               environment="linux", delegation=trial.registry.export())
    report, metrics = extract(run, pin)
    assert [r["incorporated"] for r in metrics["rounds"]] == [2, 3]
    assert metrics["reported_inherited_bytes"] == 100 and metrics["reported_stops"] == 3
    for change in (
        lambda r: r["inherited"].clear(),
        lambda r: r["inherited"][0].update(received=0),
        lambda r: r["inherited"][0].update(weight_hash=digest("wrong weights")),
        lambda r: r["inherited"][0].update(agent=r["rounds"][0]["observations"][0]["agent"]),
        lambda r: r.update(stopped=2),
    ):
        altered = deepcopy(report)
        change(altered)
        with pytest.raises(ValueError):
            verify(altered, pin=pin)
    run["open_joiners"] = 0
    with pytest.raises(ValueError, match="incomplete actor"):
        extract(run, pin)
