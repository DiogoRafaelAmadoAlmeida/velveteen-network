"""Operate the experimental enrollment protocol without changing an existing registry."""
import argparse
import json
from pathlib import Path

from velveteen import enrollment as en
from velveteen.checkpoint_sync import _verified_run
from velveteen.dataset import canonical_json
from velveteen.generations import ActiveModelRegistry
from velveteen.synchronization import SyncPolicy


def read(path):
    with path.open("rb") as stream:
        raw = stream.read(32769)
    if len(raw) > 32768:
        raise ValueError("enrollment input exceeds 32 KiB")
    return json.loads(raw)


def checked(registry):
    state = ActiveModelRegistry(registry).read()
    policy = SyncPolicy.from_registry(state)
    chain = [{k: row[k] for k in ("manifest", "approvals")} for row in state["history"]
             if row["action"] in {"activate", "synchronize"}]
    tip = policy.verify_chain(chain)
    if _verified_run(Path(state["active"]["run"]), tip) != state["active"]:
        raise ValueError("select the latest verified model before transitioning")
    return policy, state["active"], chain


def connection(args):
    from velveteen.holochain_bridge import HolochainClient
    if not all(1 <= port <= 65535 for port in (args.admin_port, args.app_port)):
        raise ValueError("invalid loopback conductor ports")
    return HolochainClient(admin_url=f"ws://127.0.0.1:{args.admin_port}",
                           app_url=f"ws://127.0.0.1:{args.app_port}", token_file=args.token)


def run(args):
    from velveteen import coordination as hc
    if args.command in {"pin", "propose", "endorse", "stage"}:
        old, active, chain = checked(args.registry)
        if args.command == "pin":
            return {"trust_pin": en.digest(old.export())}
        if args.command == "propose":
            body = en.proposal(old, active, args.issuer, duration=args.duration, quota=args.quota,
                               rate_seconds=args.rate_seconds, replicas=args.prefix_replicas)
            en.check_proposal(old, body)
            return body
        if args.command == "endorse":
            body = read(args.proposal)
            if args.digest != en.digest(body):
                raise ValueError("review the exact proposal digest before endorsement")
            return {"posted": hc.endorse(connection(args), old, active, body, args.key)}
        policy = SyncPolicy.read(args.policy)
        if (policy.export()["schema"] != 4 or policy.education["previous"] != en.digest(old.export())
                or policy.education["anchor"] != active["model_id"]
                or policy.education["generation"] != active["generation"]):
            raise ValueError("transition does not match the selected original registry")
        dest = ActiveModelRegistry(args.destination)
        dest.path.parent.mkdir(parents=True, exist_ok=True)
        if dest.path.exists() or any(dest.path.parent.glob(dest.path.stem+".*")):
            raise FileExistsError("choose a fresh registry name")
        if chain:
            dest.install_verified(Path(active["run"]), policy, chain, None)
        else:
            dest.initialize(Path(active["run"]), set(old.members), list(old.evaluation_datasets),
                            round_policy=old.rounds, education_policy=policy.education)
        return {"staged": active["model_id"], "generation": active["generation"], "consent": False}
    if args.command == "inspect":
        return {"proposal": read(args.proposal), "digest": en.digest(read(args.proposal))}
    client = connection(args)
    if args.command == "bind-sharded":
        from velveteen.discovery import register
        return {"registered": register(client, args.key)}
    if args.command == "discover":
        policy = hc.discover(client, args.pin)
        if not policy:
            raise ValueError("both valid policy endorsements are not yet visible")
        with args.output.open("xb") as stream:
            stream.write(canonical_json(policy.export()) + b"\n")
        return {"policy": en.digest(policy.export()), "authorized_by": sorted(policy.members)}
    policy = SyncPolicy.read(args.policy)
    if policy.export()["schema"] != 4:
        raise ValueError("this operation requires an authorized schema 4 policy")
    p, g = policy.education, args.generation
    if args.command == "request":
        return hc.apply(client, p, args.key, g)
    if args.command == "pending":
        if "prefix_index_v1" in p:
            if not args.primary or args.shard is not None:
                raise ValueError("specify --primary and optionally --cursor on the sharded DNA")
            page, applications = hc.pending_page(client, p, args.key, g, args.primary, args.cursor)
            return {"requests": sorted(applications), "next_cursor": page.next_prefix,
                    "retry": page.pending, "complete_network_view": False}
        if args.shard is None:
            raise ValueError("legacy pending requires --shard")
        return {"requests": sorted(hc.pending(client, p, args.key, g, args.shard))}
    if args.command == "revoke":
        return {"posted": hc.revoke(client, p, args.key, g, args.agent)}
    if args.command == "grant":
        return {"posted": hc.grant(client, p, args.key, g, args.agent)}
    proof = en.fetch(client, p, args.agent, g)
    denied = hc.nonrenewal(client, p, g, args.agent)
    if not proof:
        raise ValueError("no valid grant visible for this epoch")
    return {"authorized": args.agent, "epoch": en.epoch(p, g), "role": "contributor",
            "nonrenewal_recorded_in_epoch": denied}


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    for name in ("bind-sharded", "pin", "propose", "inspect", "endorse", "discover", "stage",
                 "request", "pending", "grant", "revoke", "verify"):
        sub = commands.add_parser(name)
        if name in {"pin", "propose", "endorse", "stage"}:
            sub.add_argument("--registry", type=Path, required=True)
        if name in {"request", "pending", "grant", "revoke", "verify"}:
            sub.add_argument("--generation", type=int, required=True)
        if name in {"stage", "request", "pending", "grant", "revoke", "verify"}:
            sub.add_argument("--policy", type=Path, required=True)
        if name in {"bind-sharded", "endorse", "request", "pending", "grant", "revoke"}:
            sub.add_argument("--key", type=Path, required=True)
        if name in {"grant", "revoke", "verify"}:
            sub.add_argument("--agent", required=True)
        if name in {"inspect", "endorse"}:
            sub.add_argument("--proposal", type=Path, required=True)
        if name == "endorse":
            sub.add_argument("--digest", required=True)
        if name == "propose":
            sub.add_argument("--issuer", action="append", required=True)
            sub.add_argument("--prefix-replicas", type=int, choices=(1, 3, 4),
                             help="opt into the isolated sharded DNA and registrar quorum")
            sub.add_argument("--duration", type=int, default=32)
            sub.add_argument("--quota", type=int, default=256)
            sub.add_argument("--rate-seconds", type=int, default=3600)
        if name == "discover":
            sub.add_argument("--pin", required=True)
            sub.add_argument("--output", type=Path, required=True)
        if name == "stage":
            sub.add_argument("--destination", type=Path, required=True)
        if name == "pending":
            sub.add_argument("--shard", type=int, choices=range(16))
            sub.add_argument("--primary")
            sub.add_argument("--cursor", default="0")
        if name not in {"pin", "inspect", "propose", "stage"}:
            sub.add_argument("--token", type=Path, required=True)
            sub.add_argument("--admin-port", type=int, default=8906)
            sub.add_argument("--app-port", type=int, default=8907)
    return cli


if __name__ == "__main__":
    cli = parser()
    try:
        print(json.dumps(run(cli.parse_args()), indent=2))
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        cli.error(str(error))
