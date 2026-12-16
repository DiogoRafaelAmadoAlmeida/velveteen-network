"""Read-only local checkpoint verification for isolated, authorized device rehearsals."""
import argparse
import json
from pathlib import Path

from cryptography.exceptions import InvalidSignature

from velveteen.checkpoint_sync import _verified_run
from velveteen.dataset import canonical_json
from velveteen.education import progress
from velveteen.enrollment import digest
from velveteen.generations import ActiveModelRegistry
from velveteen.parallel_registry import ParallelRegistry
from velveteen.synchronization import SyncPolicy


def verify(policy_file, registry_file, pin, minimum):
    if (policy_file.is_symlink() or registry_file.is_symlink() or not policy_file.is_file()
            or not registry_file.is_file() or policy_file.stat().st_size > 64 * 1024
            or registry_file.stat().st_size > 128 * 1024**2):
        raise ValueError("invalid or oversized local rehearsal files")
    policy = json.loads(policy_file.read_bytes())
    version = policy["schema"]
    network = SyncPolicy.parse(policy["network"] if version == 5 else policy)
    if type(version) is not int or version not in (3, 4, 5) or not network.education:
        raise ValueError("expected an educational policy")
    expected = network.education["previous"] if "legacy" in network.education else digest(network.export())
    if pin != expected:
        raise ValueError("unknown original policy")
    if version == 5:
        if network.export()["schema"] != 4:
            raise ValueError("parallel trials require enrollment authority")
        registry = ParallelRegistry(registry_file, network, policy["charter"], policy["endorsements"])
        if canonical_json(registry.export()) != canonical_json(policy):
            raise ValueError("noncanonical committee policy")
        state = registry.read()
        _, tip = registry.replay(state["history"])
    else:
        state = ActiveModelRegistry(registry_file).read()
        if network != SyncPolicy.from_registry(state) or canonical_json(network.export()) != canonical_json(policy):
            raise ValueError("wrong registry policy")
        tip = network.verify_chain([r for r in state["history"] if r["action"] in ("activate", "synchronize")])
    active = state["active"]
    if (type(minimum) is not int or not 0 <= minimum <= tip["generation"]
            or canonical_json(_verified_run(Path(active["run"]), tip)) != canonical_json(active)):
        raise ValueError("active checkpoint differs from required certified tip")
    return {"scope": "verified_local_history_and_active_weights", "schema": version,
            "policy": digest(policy), "generation": tip["generation"], "model_id": tip["model_id"],
            "parent_model_id": tip["parent_model_id"], "weight_hash": tip["weight_hash"],
            "education": digest(progress(tip)), "approved_inputs": progress(tip)["tokens"]}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--registry", type=Path, required=True)
    cli.add_argument("--policy", type=Path, required=True)
    cli.add_argument("--pin", required=True, help="trusted original schema 3 policy digest")
    cli.add_argument("--minimum", type=int, default=1, help="minimum expected verified generation")
    args = cli.parse_args()
    try:
        result = verify(args.policy, args.registry, args.pin, args.minimum)
    except (ValueError, KeyError, TypeError, OSError, RuntimeError, InvalidSignature, RecursionError, IndexError):
        cli.exit(1, "Local verification failed. Check the trusted pin, policy, selected tip, history and weights.\n")
    print(json.dumps(result, indent=2))
