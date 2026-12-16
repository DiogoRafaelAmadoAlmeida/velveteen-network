"""Offline numerical checks for completed disposable experiments only.

Read retained test outputs after shutdown. No conductor, participant operation,
consent change, signing key, model publication or registry write is involved.
"""
import argparse
import json
from pathlib import Path

import torch

from velveteen import enrollment as en
from velveteen.checkpoint import load_checkpoint
from velveteen.checkpoint_sync import _verified_run
from velveteen.config import ModelConfig
from velveteen.dataset import load_prepared_dataset
from velveteen.federation import evaluate_individual, evaluate_local_delta, load_and_verify_contribution
from velveteen.generations import _id
from velveteen.model import VelveteenLM
from velveteen.synchronization import SyncPolicy

if __package__:
    from .verify_open import check_receipt, load, require, same, verify
else:
    from verify_open import check_receipt, load, require, same, verify


def flat_reference(parent, active, network, results, *, evaluation=None, losses=None):
    """Check all FP32 weights against a separate, ordered FP64 sum of the signed leaves.

    The legacy batch API keeps its 16-client cap. This post-activation audit
    streams one verified bundle at a time and cannot propose a checkpoint.
    """
    config = ModelConfig.from_dict(parent["architecture"])

    def load(item):
        model = VelveteenLM(config).cpu()
        load_checkpoint(Path(item["run"]), model, expected_tokenizer_id=parent["tokenizer_id"])
        return model.state_dict()

    base, actual = load(parent), load(active)
    require(base.keys() == actual.keys() and len(base) == 15, "unexpected benchmark model tensor set")
    require(len(results) >= 2, "insufficient private updates")
    if evaluation is not None:
        datasets = [load_prepared_dataset(path) for path in evaluation]
        same([d.manifest["dataset_id"] for d in datasets], list(network.evaluation_datasets), "pinned holdouts")
    totals = {k: torch.zeros_like(v, dtype=torch.float64) for k, v in base.items()}
    for agent, record in sorted(results.items()):
        verified = load_and_verify_contribution(
            record["folder"], expected_parent_id=parent["model_id"],
            expected_model_config_hash=en.digest(parent["architecture"])[7:],
            expected_architecture_version=config.architecture_version, expected_tokenizer_id=parent["tokenizer_id"],
            expected_context_length=config.context_length, base_state=base, max_update_norm=network.rounds.max_update_norm)
        require(verified.manifest["agent_id"] == agent
                and verified.manifest["contribution_id"] == record["contribution"]
                and verified.manifest["training_tokens"] == record["positions"], "reference identity or count mismatch")
        if evaluation is not None:
            receipt = record["receipt"]
            en.verify(network.education, agent, parent["generation"], receipt["lease"])
            same(verified.manifest["dataset_id"], receipt["dataset"], "signed lesson")
            measured = evaluate_individual(Path(parent["run"]), record["folder"], parent["model_id"],
                                           evaluation, agent, record["contribution"], network.rounds.max_update_norm,
                                           network.rounds.min_improvement)
            same(measured, receipt["losses"], "individual holdout losses")
        for name, value in verified.updates.items():
            totals[name].add_(value.double())
    for name, value in base.items():
        totals[name].div_(len(results))
        expected = (value.double() + totals[name]).to(value.dtype)
        require(torch.equal(expected.contiguous().view(torch.uint8), actual[name].contiguous().view(torch.uint8)),
                f"flat reference differs for {name}")
    if evaluation is not None:
        measured = evaluate_local_delta(Path(parent["run"]), totals, datasets, network.rounds.min_improvement, None)
        same(measured, losses, "aggregate holdout losses")
    return len(base)


def audit(root, report, pin):
    """Require one authenticated local proof and signed delta per reported observation."""
    require(_id(pin), "supply the independently retained founding pin")
    summary = verify(report, pin=pin)
    network = SyncPolicy.parse(report["delegation"]["network"])
    parent = _verified_run(root / "seed", network.seed)
    evaluation = [root / "evaluation" / name for name in ("reading", "knowledge")]
    folders = {}
    for path in root.glob("trainer-*/measurement.json"):
        actor = load(path)
        require(actor["role"] == "train" and actor["agent"] not in folders, "ambiguous test output")
        folders[actor["agent"]] = path.parent
    checks = []
    for row in report["rounds"]:
        manifest = row["record"]["manifest"]
        key = parent["model_id"][7:]
        candidates = sorted(root.glob(f"review-*/reductions/{key}/candidate"))
        require(candidates, "no retained candidate for the selected generation")
        active = _verified_run(candidates[0], manifest)
        results = {}
        for claim in row["observations"]:
            agent = claim["agent"]
            require(agent in folders, "missing local trainer output")
            folder = folders[agent] / "rounds" / key
            saved = load(folder / "inclusion.json")
            same(check_receipt(report, saved, agent),
                 dict(agent=agent, generation=manifest["generation"], status="included"), "local inclusion")
            receipt, = [r for r in saved["proof"]["receipts"] if r["agent"] == agent]
            results[agent] = dict(folder=folder / "local-update", receipt=receipt, contribution=claim["contribution"],
                                  positions=claim["step"] * 2 * parent["architecture"]["context_length"])
        count = flat_reference(parent, active, network, results, evaluation=evaluation, losses=manifest["losses"])
        checks.append(dict(generation=manifest["generation"], verified_updates=len(results),
                           flat_byte_equal_tensors=count, individual_loss_pairs=len(results),
                           aggregate_loss_pairs=1, weight_hash=active["weight_hash"]))
        parent = active
    return dict(scope="post_run_private_artifacts", original_pin=pin,
                approved_inputs=summary["approved_inputs"], rounds=checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--pin", required=True, help="trusted original policy digest")
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(audit(args.trial, load(args.report), args.pin), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
