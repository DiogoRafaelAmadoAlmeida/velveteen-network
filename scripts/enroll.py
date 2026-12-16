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


def run(args):
    if args.command in {"propose", "endorse", "assemble", "stage"}:
        old, active, chain = checked(args.registry)
        if args.command == "propose":
            body = en.proposal(old, active, args.issuer, duration=args.duration, quota=args.quota)
            en.check_proposal(old, body)
            return body
        if args.command == "endorse":
            return en.endorse(old, active, read(args.proposal), args.key)
        if args.command == "assemble":
            policy = en.upgrade(old, read(args.proposal), [read(p) for p in args.signature])
        else:
            policy = SyncPolicy.read(args.policy)
        if (policy.export()["schema"] != 4 or policy.education["previous"] != en.digest(old.export())
                or policy.education["anchor"] != active["model_id"]
                or policy.education["generation"] != active["generation"]):
            raise ValueError("transition does not match the selected original registry")
        if args.command == "assemble":
            return policy.export()
        # Separate registry, fresh consent. Never replace or relabel the old evidence.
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
    policy = SyncPolicy.read(args.policy)
    if policy.export()["schema"] != 4:
        raise ValueError("this operation requires an authorized schema 4 policy")
    p, g = policy.education, args.generation
    if args.command == "request":
        return en.request(p, args.key, g)
    if args.command == "revoke":
        return en.authorize(p, args.key, g, args.agent, revoke=True)
    if args.command == "grant":
        app = read(args.application)
        if app["body"]["agent"] != args.agent:
            raise ValueError("application differs from the independently checked participant")
        proof = en.authorize(p, args.key, g, app)
        return {"epoch": en.epoch(p, g), "lease_v1": proof}
    lease = read(args.lease)
    en.verify(p, args.agent, g, lease["lease_v1"])
    if lease["epoch"] != en.epoch(p, g):
        raise ValueError("wrong membership epoch")
    if args.command == "publish":
        from velveteen.holochain_bridge import HolochainClient
        client = HolochainClient(admin_url=f"ws://127.0.0.1:{args.admin_port}",
                    app_url=f"ws://127.0.0.1:{args.app_port}", token_file=args.token)
        if not en.fetch(client, p, args.agent, g):
            client.call("publish-generation-vote", vote={"parent_model_id": en.mailbox(p, args.agent, g),
                        "envelope_json": canonical_json({"lease_v1": lease["lease_v1"]}).decode()})
    return {"authorized": args.agent, "epoch": lease["epoch"], "role": "contributor"}


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    for name in ("propose", "endorse", "assemble", "stage", "request", "grant", "revoke", "verify", "publish"):
        sub = commands.add_parser(name)
        if name in {"propose", "endorse", "assemble", "stage"}:
            sub.add_argument("--registry", type=Path, required=True)
        else:
            sub.add_argument("--generation", type=int, required=True)
        if name not in {"propose", "endorse", "assemble"}:
            sub.add_argument("--policy", type=Path, required=True)
        if name in {"endorse", "request", "grant", "revoke"}:
            sub.add_argument("--key", type=Path, required=True)
        if name in {"grant", "revoke", "verify", "publish"}:
            sub.add_argument("--agent", required=True)
        if name in {"endorse", "assemble"}:
            sub.add_argument("--proposal", type=Path, required=True)
        if name == "propose":
            sub.add_argument("--issuer", action="append", required=True)
            sub.add_argument("--duration", type=int, default=32)
            sub.add_argument("--quota", type=int, default=256)
        if name == "assemble":
            sub.add_argument("--signature", action="append", type=Path, required=True)
        if name == "stage":
            sub.add_argument("--destination", type=Path, required=True)
        if name == "grant":
            sub.add_argument("--application", type=Path, required=True)
        if name in {"verify", "publish"}:
            sub.add_argument("--lease", type=Path, required=True)
        if name == "publish":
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
