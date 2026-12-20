from __future__ import annotations

import argparse
import json
import unicodedata
from pathlib import Path
from typing import Sequence

import torch

from .checkpoint import load_checkpoint, read_checkpoint_metadata, verify_checkpoint
from .config import ModelConfig, TrainingConfig
from .conversation import read_conversation_jsonl, write_conversation_dataset
from .curriculum import assign_dataset_shard, complete_dataset_shard, curriculum_status, list_curriculum, record_stage_evaluation
from .dataset import canonical_json, load_prepared_dataset, prepare_dataset
from .language_data import APPROVED_SOURCES, download_source, list_sources, prepare_approved_source, prepare_streaming_text_file
from .model import VelveteenLM
from .tokenizer import ByteBPETokenizer
from .training import Trainer


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="velveteen", description="Train and inspect the local Velveteen prototype")
    commands = parser.add_subparsers(dest="command", required=True)

    pilot = commands.add_parser("pilot", help="prepare or enroll the original transfer pilot for approved chat")
    pilot.add_argument("--network-status-file", type=Path, default=Path("artifacts/peer-node/network-status.json"))
    pilot.add_argument("--seed-run", type=Path, default=Path("artifacts/seed-run"))
    pilot_actions = pilot.add_subparsers(dest="pilot_action", required=True)
    pilot_actions.add_parser("prepare", help="pin the current seed without enabling training or trust")
    enroll = pilot_actions.add_parser("enroll", help="authorize this validator under a trusted schema 2 policy")
    enroll.add_argument("--policy", type=Path, required=True)
    enroll.add_argument("--policy-pin", required=True, help="independently authenticated canonical policy SHA-256")
    enroll.add_argument("--identity", type=Path, required=True)
    enroll.add_argument("--training-dataset", type=Path, required=True)
    enroll.add_argument("--evaluation-dataset", type=Path, action="append", required=True)
    enroll.add_argument("--steps", type=int, default=10)
    enroll.add_argument("--threads", type=int, default=2)

    generation = commands.add_parser("generation", help="inspect and manage the local pilot generation registry")
    generation.add_argument("--registry", type=Path, required=True)
    actions = generation.add_subparsers(dest="generation_action", required=True)
    initialize = actions.add_parser("init")
    initialize.add_argument("--seed-run", type=Path, required=True)
    initialize.add_argument("--member", action="append", required=True)
    initialize.add_argument("--evaluation-dataset", type=Path, action="append", required=True)
    initialize.add_argument("--dynamic-contributors", action="store_true", help="accept independently evaluated registered contributors")
    initialize.add_argument("--education-participant", type=str, action="append", default=[],
                            help="pin an education roster ID (repeat for every participant, including validators)")
    initialize.add_argument("--retention-tolerance", type=float, default=0.0)
    initialize.add_argument("--round-seconds", type=int, default=120)
    initialize.add_argument("--round-max-contributors", type=int, default=8)
    initialize.add_argument("--round-min-improvement", type=float, default=1e-6)
    initialize.add_argument("--round-max-update-norm", type=float, default=10.0)
    initialize.add_argument("--round-max-age", type=int, default=86400)
    actions.add_parser("status")
    actions.add_parser("export-sync-policy")
    evaluate = actions.add_parser("evaluate")
    evaluate.add_argument("--run", type=Path, required=True)
    evaluate.add_argument("--contribution", type=Path, action="append", required=True)
    evaluate.add_argument("--identity", type=Path, required=True)
    evaluate.add_argument("--evaluation-dataset", type=Path, action="append", required=True)
    activate = actions.add_parser("activate")
    activate.add_argument("--run", type=Path, required=True)
    activate.add_argument("--approval", type=Path, action="append", required=True)
    rollback = actions.add_parser("rollback")
    rollback.add_argument("--model-id", required=True)

    prepare = commands.add_parser("prepare-dataset", help="clean, split, and hash one text file")
    prepare.add_argument("input", type=Path)
    prepare.add_argument("output", type=Path)
    prepare.add_argument("--source", required=True)
    prepare.add_argument("--license", required=True)
    prepare.add_argument("--validation-fraction", type=float, default=0.2)
    prepare.add_argument("--seed", type=int, default=17)
    prepare.add_argument("--max-documents", type=int)

    streaming_prepare = commands.add_parser("prepare-streaming-text", help="stream a local corpus through disk-backed filtering, deduplication and deterministic splits")
    streaming_prepare.add_argument("input", type=Path)
    streaming_prepare.add_argument("output", type=Path)
    streaming_prepare.add_argument("--source", required=True)
    streaming_prepare.add_argument("--license", required=True)
    streaming_prepare.add_argument("--license-url", default="")
    streaming_prepare.add_argument("--source-url", default="")
    streaming_prepare.add_argument("--language", choices=("en", "pt"), default="en")
    streaming_prepare.add_argument("--validation-fraction", type=float, default=0.1)
    streaming_prepare.add_argument("--seed", type=int, default=17)
    streaming_prepare.add_argument("--max-bytes", type=int, default=1_073_741_824)

    dataset = commands.add_parser("dataset", help="acquire and prepare reviewed language corpora")
    dataset_actions = dataset.add_subparsers(dest="dataset_action", required=True)
    dataset_actions.add_parser("sources", help="list reviewed and checksummed dataset sources")
    download = dataset_actions.add_parser("download", help="resume or verify one approved source download")
    download.add_argument("source_id", choices=sorted(APPROVED_SOURCES))
    download.add_argument("--output", type=Path, required=True)
    prepare_approved = dataset_actions.add_parser("prepare", help="filter and split one reviewed source")
    prepare_approved.add_argument("source_id", choices=sorted(APPROVED_SOURCES))
    prepare_approved.add_argument("--input", type=Path, required=True)
    prepare_approved.add_argument("--output", type=Path, required=True)
    prepare_approved.add_argument("--validation-fraction", type=float, default=0.2)
    prepare_approved.add_argument("--seed", type=int, default=17)

    prepare_conversations = commands.add_parser(
        "prepare-conversations", help="validate, deduplicate, split, and hash structured conversation examples"
    )
    prepare_conversations.add_argument("input", type=Path)
    prepare_conversations.add_argument("output", type=Path)
    prepare_conversations.add_argument("--source", required=True)
    prepare_conversations.add_argument("--license", required=True)
    prepare_conversations.add_argument("--source-url", default="")
    prepare_conversations.add_argument("--validation-fraction", type=float, default=0.2)
    prepare_conversations.add_argument("--seed", type=int, default=17)

    curriculum = commands.add_parser("curriculum", help="inspect measured curriculum stages and prepare deterministic local data shards")
    curriculum_actions = curriculum.add_subparsers(dest="curriculum_action", required=True)
    curriculum_actions.add_parser("list", help="list the seven educational stages and their evaluation gates")
    curriculum_status_parser = curriculum_actions.add_parser("status", help="inspect one participant's private persistent progress ledger")
    curriculum_status_parser.add_argument("--ledger", type=Path, required=True)
    curriculum_status_parser.add_argument("--participant-id", required=True)
    curriculum_shard = curriculum_actions.add_parser("shard", help="write the participant's deterministic shard from a shared roster")
    curriculum_shard.add_argument("--dataset", type=Path, required=True)
    curriculum_shard.add_argument("--output", type=Path, required=True)
    curriculum_shard.add_argument("--ledger", type=Path, required=True)
    curriculum_shard.add_argument("--participant-id", required=True)
    curriculum_shard.add_argument("--participant-roster", type=Path, required=True, help="shared JSON file containing every participant ID, in any order")
    curriculum_shard.add_argument("--stage")
    curriculum_shard.add_argument("--shard-count", type=int, help="optional check that the shard count matches the shared roster size")
    curriculum_complete = curriculum_actions.add_parser("complete", help="persist local completion and token/document counts for an assigned shard")
    curriculum_complete.add_argument("--ledger", type=Path, required=True)
    curriculum_complete.add_argument("--participant-id", required=True)
    curriculum_complete.add_argument("--shard-id", required=True)
    curriculum_complete.add_argument("--training-tokens", type=int, required=True)
    curriculum_complete.add_argument("--documents-processed", type=int, required=True)
    curriculum_complete.add_argument("--document-coverage-complete", action="store_true", help="record that every document in the assigned training shard was sampled")
    curriculum_evaluate = curriculum_actions.add_parser("evaluate", help="record measured scores and apply the stage/retention gate")
    curriculum_evaluate.add_argument("--ledger", type=Path, required=True)
    curriculum_evaluate.add_argument("--participant-id", required=True)
    curriculum_evaluate.add_argument("--stage", required=True)
    curriculum_evaluate.add_argument("--scores", type=Path, required=True, help="JSON object mapping required metric names to values from 0 to 1")

    train = commands.add_parser("train", help="train from random weights or resume a local run")
    train.add_argument("--dataset", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--steps", type=int, default=20, help="total target optimizer steps")
    train.add_argument("--vocab-size", type=int, default=320)
    train.add_argument("--context-length", type=int, default=64)
    train.add_argument("--d-model", type=int, default=160)
    train.add_argument("--layers", type=int, default=4)
    train.add_argument("--heads", type=int, default=4)
    train.add_argument("--chat-tokens", action="store_true", help="reserve versioned conversation tokens in a new tokenizer lineage")
    train.add_argument("--batch-size", type=int, default=4)
    train.add_argument("--gradient-accumulation", type=int, default=1)
    train.add_argument("--learning-rate", type=float, default=3e-4)
    train.add_argument("--warmup-steps", type=int, default=2)
    train.add_argument("--eval-interval", type=int, default=10)
    train.add_argument("--eval-batches", type=int, default=4)
    train.add_argument("--checkpoint-interval", type=int, default=10)
    train.add_argument("--seed", type=int, default=17)
    train.add_argument("--num-threads", type=int, default=2)
    train.add_argument("--resume", action="store_true", help="resume from OUTPUT/latest.json")
    train.add_argument("--curriculum-ledger", type=Path, help="update local curriculum progress after a deterministic shard finishes")
    train.add_argument("--participant-id", help="stable participant identifier used by the local curriculum ledger")

    generate = commands.add_parser("generate", help="sample text from the latest local checkpoint")
    generate.add_argument("--run", type=Path, required=True)
    generate.add_argument("--prompt", required=True)
    generate.add_argument("--max-new-tokens", type=int, default=80)
    generate.add_argument("--temperature", type=float, default=1.0)
    generate.add_argument("--top-k", type=int)
    generate.add_argument("--top-p", type=float, default=1.0)
    generate.add_argument("--seed", type=int, default=17)
    generate.add_argument("--chat", action="store_true", help="format the prompt as one user turn for a chat tokenizer")

    inspect = commands.add_parser("inspect", help="print verified checkpoint metadata")
    inspect.add_argument("--run", type=Path, required=True)

    serve = commands.add_parser("serve", help="run the local dashboard and JSON API")
    serve.add_argument("--run", type=Path, default=Path("artifacts/seed-run"))
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument(
        "--network-status-file",
        type=Path,
        default=Path("artifacts/peer-node/network-status.json"),
        help="peer-node status file written by `velveteen peer run`",
    )
    serve.add_argument("--contribute-dataset", type=Path, help="prepared local dataset used by the dashboard training action")
    serve.add_argument("--identity", type=Path, help="private local Ed25519 contribution identity")
    serve.add_argument("--admin-url", help="local Holochain admin WebSocket URL")
    serve.add_argument("--app-url", help="local Holochain app WebSocket URL")
    serve.add_argument("--app-token-file", type=Path, help="mode-600 local Holochain app token file")
    serve.add_argument("--conductor-passphrase-file", type=Path, help="private passphrase file to enable saved conductor startup from the dashboard")
    serve.add_argument("--app-id", default="velveteen_network", help="installed app ID for managed conductor authentication")
    serve.add_argument("--aggregate-evaluation-dataset", type=Path, help="enable candidate creation using this prepared evaluation dataset")
    serve.add_argument("--aggregate-trusted-agent", action="append", default=[], help="allow a peer's signed updates in automatic candidate rounds")
    serve.add_argument("--aggregate-output", type=Path, default=Path("artifacts/rounds"), help="directory for evaluated candidate checkpoints")
    serve.add_argument("--active-registry", type=Path, help="follow a verified local model generation registry")
    serve.add_argument("--evolution-dir", type=Path, help="private lineage for automatic local learning without votes")
    serve.add_argument("--evolution-storage-gib", type=int, choices=(2, 4, 8),
                       help="local learning storage budget in GiB (default 2, never deletes checkpoints)")
    serve.add_argument("--internet-education", action="store_true",
                       help="on training consent, rotate verified internet readers in local evolution")
    serve.add_argument("--discover-books", action="store_true",
                       help="on training consent, discover new eligible English books in the mirror catalog")
    serve.add_argument("--experts", action="store_true",
                       help="train and route locally verified expert shards with independent evolution")
    serve.add_argument("--evaluation-dataset", type=Path, action="append", default=[],
                       help="separate improvement holdout, repeat for additional retention checks")
    serve.add_argument("--rollback-evolution", action="store_true", help="restore the previous local model before serving")
    serve.add_argument("--language-progress-dir", type=Path, help="local directory of reproducible experiment JSON snapshots shown in the learning dashboard")
    serve.add_argument("--curriculum-ledger", type=Path, help="private local curriculum progress ledger shown in the learning dashboard")
    serve.add_argument("--curriculum-participant-id", help="stable participant ID associated with the local curriculum ledger")
    serve.add_argument("--role", default="velveteen", help="hApp role containing the Velveteen DNA")
    serve.add_argument("--contribution-output", type=Path, default=Path("artifacts/dashboard-contributions"))
    serve.add_argument("--shared-dir", type=Path, default=Path("artifacts/peer-shared"))
    serve.add_argument("--agent-name", default="Velveteen participant")
    serve.add_argument("--training-steps", type=int, default=10)
    serve.add_argument("--training-threads", type=int, default=2)

    identity = commands.add_parser("identity", help="create or inspect a local Ed25519 agent identity")
    identity_commands = identity.add_subparsers(dest="identity_command", required=True)
    identity_create = identity_commands.add_parser("create", help="create a private agent key")
    identity_create.add_argument("--output", type=Path, required=True)
    identity_show = identity_commands.add_parser("show", help="show the public ID for a private agent key")
    identity_show.add_argument("--key", type=Path, required=True)

    contribute = commands.add_parser("contribute", help="train one local signed update from a shared checkpoint")
    contribute.add_argument("--base-run", type=Path, required=True)
    contribute.add_argument("--dataset", type=Path, required=True)
    contribute.add_argument("--identity", type=Path, required=True)
    contribute.add_argument("--output", type=Path, required=True)
    contribute.add_argument("--name", default="", help="optional display name for this agent")
    contribute.add_argument("--steps", type=int, default=10)
    contribute.add_argument("--batch-size", type=int, default=4)
    contribute.add_argument("--gradient-accumulation", type=int, default=1)
    contribute.add_argument("--learning-rate", type=float, default=3e-4)
    contribute.add_argument("--warmup-steps", type=int, default=2)
    contribute.add_argument("--eval-interval", type=int, default=5)
    contribute.add_argument("--eval-batches", type=int, default=4)
    contribute.add_argument("--checkpoint-interval", type=int, default=5)
    contribute.add_argument("--seed", type=int, default=17)
    contribute.add_argument("--num-threads", type=int, default=2)

    aggregate = commands.add_parser("aggregate", help="verify and combine signed agent updates")
    aggregate.add_argument("--base-run", type=Path, required=True)
    aggregate.add_argument("--contribution", dest="contributions", action="append", type=Path, required=True)
    aggregate.add_argument("--trusted-agent", dest="trusted_agents", action="append", required=True,
                           help="allowlisted sha256:<public-key-hash> agent ID; repeat for each contributor")
    aggregate.add_argument("--evaluation-dataset", type=Path, required=True,
                           help="prepared dataset whose validation split gates the aggregated candidate")
    aggregate.add_argument("--output", type=Path, required=True, help="new branch directory; existing runs are never overwritten")
    aggregate.add_argument("--max-update-norm", type=float, default=10.0)
    aggregate.add_argument("--max-regression", type=float, default=0.02,
                           help="maximum allowed relative validation-loss regression (default: 0.02)")
    aggregate.add_argument("--seed", type=int, default=17)

    peer = commands.add_parser("peer", help="discover Holochain peers and transfer signed contribution bundles")
    peer_commands = peer.add_subparsers(dest="peer_command", required=True)
    issue_token = peer_commands.add_parser("issue-token", help="issue a private Holochain app API token")
    issue_token.add_argument("--admin-url", required=True, help="local Holochain admin WebSocket URL")
    issue_token.add_argument("--app-id", default="velveteen_network")
    issue_token.add_argument("--output", type=Path, required=True)
    issue_token.add_argument("--expiry-seconds", type=int, default=31_536_000)
    issue_token.add_argument("--replace", action="store_true", help="atomically renew an existing token file")
    issue_token.add_argument("--app-port", type=int, help="restore the app interface on this port if missing")

    def add_holochain_connection(command: argparse.ArgumentParser) -> None:
        command.add_argument("--admin-url", required=True, help="Holochain admin WebSocket URL")
        command.add_argument("--app-url", required=True, help="Holochain app WebSocket URL")
        command.add_argument("--app-token-file", type=Path, required=True)
        command.add_argument("--role", default="velveteen", help="hApp role containing the Velveteen DNA")

    run_peer = peer_commands.add_parser("run", help="stay online for Holochain peer transfers and poll for contributions")
    add_holochain_connection(run_peer)
    run_peer.add_argument("--identity", type=Path, required=True)
    run_peer.add_argument("--base-run", type=Path)
    run_peer.add_argument("--shared-dir", type=Path, required=True)
    run_peer.add_argument("--incoming-dir", type=Path, required=True)
    run_peer.add_argument(
        "--network-status-file",
        type=Path,
        default=Path("artifacts/peer-node/network-status.json"),
        help="write live connected-node status for the dashboard",
    )
    run_peer.add_argument(
        "--trusted-agent", dest="trusted_agents", action="append", default=[],
        help="allowlist an agent ID for automatic contribution downloads",
    )
    run_peer.add_argument(
        "--open-network", action="store_true",
        help="download contributions from every valid, discovered Holochain peer",
    )
    run_peer.add_argument("--active-registry", type=Path, help="follow a verified local model generation registry")
    run_peer.add_argument("--evolution", action="store_true", help="exchange cumulative models with other open peers")
    run_peer.add_argument("--experts", action="store_true",
                          help="replicate signed expert shards over Holochain with --evolution")
    run_peer.add_argument("--sync-policy", type=Path, help="pinned seed identity and validator policy JSON")
    run_peer.add_argument("--sync-dir", type=Path, default=Path("artifacts/checkpoints"))
    run_peer.add_argument("--consume-only", action="store_true", help="do not serve replicated checkpoints")
    run_peer.add_argument("--sync-max-mib", type=int, default=128)
    run_peer.add_argument("--sync-storage-mib", type=int, default=512)
    run_peer.add_argument("--sync-upload-workers", type=int, choices=range(1, 5), default=1)
    run_peer.add_argument("--sync-retain", type=int, default=3)
    run_peer.add_argument("--sync-rate-kib", type=int, default=2048)
    run_peer.add_argument("--education-app-id", help="allow local token renewal for this enabled educational hApp")
    run_peer.add_argument("--education-cache", type=Path, help="configure opt-in dashboard education with a schema 3 or 4 policy")
    run_peer.add_argument("--learning-batch-size", type=int, default=2, choices=range(1,9))
    run_peer.add_argument("--education-cache-mib", type=int, default=8, help="schema 4 reader cache budget")
    run_peer.add_argument("--education-download-kib", type=int, default=512)
    run_peer.add_argument("--thermal-limit-c", type=int, default=90)
    run_peer.add_argument("--learning-dataset", type=Path, help="opt in to training and sharing updates automatically")
    run_peer.add_argument("--learning-evaluation", type=Path, action="append", default=[])
    run_peer.add_argument("--learning-root", type=Path, default=Path("artifacts/learning"))
    run_peer.add_argument("--learning-memory-mib", type=int, default=1024, help="estimated tensor working-set limit")
    run_peer.add_argument("--learning-storage-mib", type=int, default=512)
    run_peer.add_argument("--learning-steps", type=int, default=5)
    run_peer.add_argument("--learning-threads", type=int, default=2)
    run_peer.add_argument("--learning-rounds", type=int, default=3)
    run_peer.add_argument("--learning-cooldown", type=int, default=30)
    run_peer.add_argument("--learning-training-timeout", type=int, default=300)
    run_peer.add_argument("--poll-interval", type=int, default=60)
    run_peer.add_argument("--max-update-norm", type=float, default=10.0)

    join_peer = peer_commands.add_parser(
        "join",
        help="bind a local signing identity to this Holochain app",
    )
    add_holochain_connection(join_peer)
    join_peer.add_argument("--identity", type=Path, required=True)

    current = peer_commands.add_parser("contribute-current", help="train and publish from a synchronized generation")
    add_holochain_connection(current)
    current.add_argument("--registry", type=Path, required=True)
    current.add_argument("--sync-policy", type=Path, required=True)
    current.add_argument("--identity", type=Path, required=True)
    current.add_argument("--dataset", type=Path, required=True)
    current.add_argument("--output", type=Path, required=True)
    current.add_argument("--shared-dir", type=Path, required=True)
    current.add_argument("--steps", type=int, default=5, choices=range(1, 101), metavar="1..100")

    publish_peer = peer_commands.add_parser("publish", help="share a contribution bundle and publish its Holochain metadata")
    add_holochain_connection(publish_peer)
    publish_peer.add_argument("--bundle", type=Path, required=True)
    publish_peer.add_argument("--base-run", type=Path, required=True)
    publish_peer.add_argument("--identity", type=Path, required=True)
    publish_peer.add_argument("--shared-dir", type=Path, required=True)
    publish_peer.add_argument("--max-update-norm", type=float, default=10.0)

    sync_peer = peer_commands.add_parser("sync", help="download contributions directly from Holochain peers")
    add_holochain_connection(sync_peer)
    sync_peer.add_argument("--base-run", type=Path, required=True)
    sync_peer.add_argument("--identity", type=Path, required=True)
    sync_peer.add_argument("--output", type=Path, required=True)
    sync_peer.add_argument("--trusted-agent", dest="trusted_agents", action="append", default=[])
    sync_peer.add_argument(
        "--open-network", action="store_true",
        help="download contributions from all peers with valid Holochain profiles",
    )
    sync_peer.add_argument("--max-update-norm", type=float, default=10.0)
    from .parallel_cli import add_parser
    add_parser(commands)
    return parser


def _train(args: argparse.Namespace) -> dict[str, object]:
    dataset = load_prepared_dataset(args.dataset)
    if args.curriculum_ledger is not None or args.participant_id is not None:
        if args.curriculum_ledger is None or not args.participant_id:
            raise ValueError("--curriculum-ledger and --participant-id must be supplied together")
        shard_id = dataset.manifest.get("shard_id")
        if not isinstance(shard_id, str):
            raise ValueError("curriculum progress can only be updated when training a dataset shard created by `velveteen curriculum shard`")
        progress = curriculum_status(args.curriculum_ledger, args.participant_id)
        assignment = next((row for row in progress["assignments"] if row.get("shard_id") == shard_id), None)
        if assignment is None or assignment.get("status") != "assigned":
            raise ValueError("the shard is not an unfinished assignment in this participant's curriculum ledger")
    output = args.output
    has_checkpoint = (output / "latest.json").is_file()
    if has_checkpoint and not args.resume:
        raise ValueError(f"{output} already contains a checkpoint; pass --resume or choose a new output directory")
    if args.resume and not has_checkpoint:
        raise FileNotFoundError(f"--resume requested but no latest checkpoint exists in {output}")
    if not args.resume and (output / "tokenizer.json").exists():
        raise FileExistsError("output already has a tokenizer; use a fresh output directory")

    output.mkdir(parents=True, exist_ok=True)
    provenance_file = output / "dataset_manifest.json"
    if provenance_file.exists():
        saved_manifest = json.loads(provenance_file.read_text(encoding="utf-8"))
        if canonical_json(saved_manifest) != canonical_json(dataset.manifest):
            raise ValueError("run directory dataset manifest does not match the requested dataset")
    else:
        provenance_file.write_bytes(canonical_json(dataset.manifest) + b"\n")

    if args.resume:
        _, previous = read_checkpoint_metadata(output)
        model_config = ModelConfig.from_dict(previous["model_config"])
        tokenizer = ByteBPETokenizer.load(output / "tokenizer.json")
        if tokenizer.tokenizer_id != previous["tokenizer_id"]:
            raise ValueError("saved tokenizer does not match checkpoint lineage")
        if dataset.manifest.get("dataset_id") != previous.get("dataset_id"):
            raise ValueError("resume dataset differs from checkpoint dataset")
    else:
        tokenizer_training_text = (
            [message["content"] for row in dataset.train_conversations for message in row]
            if dataset.train_conversations is not None
            else dataset.train_documents
        )
        tokenizer = ByteBPETokenizer.train(
            tokenizer_training_text,
            vocab_size=args.vocab_size,
            chat_format=args.chat_tokens or dataset.train_conversations is not None,
        )
        model_config = ModelConfig(
            vocab_size=tokenizer.vocab_size,
            context_length=args.context_length,
            d_model=args.d_model,
            n_layers=args.layers,
            n_heads=args.heads,
        )
        output.mkdir(parents=True, exist_ok=True)
        tokenizer.save(output / "tokenizer.json")

    training_config = TrainingConfig(
        steps=args.steps,
        batch_size=args.batch_size,
        gradient_accumulation=args.gradient_accumulation,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        eval_interval=args.eval_interval,
        eval_batches=args.eval_batches,
        checkpoint_interval=args.checkpoint_interval,
        seed=args.seed,
        num_threads=args.num_threads,
    )
    torch.set_num_threads(training_config.num_threads)
    torch.manual_seed(training_config.seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    model = VelveteenLM(model_config)
    trainer = Trainer(
        model=model,
        dataset=dataset,
        tokenizer=tokenizer,
        run_dir=output,
        training_config=training_config,
        resume=args.resume,
    )
    result = trainer.run()
    if args.curriculum_ledger is not None or args.participant_id is not None:
        shard_id = dataset.manifest.get("shard_id")
        result["curriculum_progress"] = complete_dataset_shard(
            args.curriculum_ledger,
            str(args.participant_id),
            str(shard_id),
            training_tokens=int(result.get("cumulative_tokens_processed", result.get("tokens_processed", 0))),
            documents_processed=int(result.get("unique_documents_processed", 0)),
            document_coverage_complete=bool(result.get("document_coverage_complete", False)),
        )
    return result


def _generate(args: argparse.Namespace) -> str:
    tokenizer = ByteBPETokenizer.load(args.run / "tokenizer.json")
    _, metadata = read_checkpoint_metadata(args.run)
    config = ModelConfig.from_dict(metadata["model_config"])
    model = VelveteenLM(config)
    load_checkpoint(args.run, model, expected_tokenizer_id=tokenizer.tokenizer_id)
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    if args.chat:
        from .conversation import encode_chat_prompt

        prompt_ids = encode_chat_prompt([{"role": "user", "content": args.prompt}], tokenizer)
        eos_id = (
            tokenizer.special_token_id("<|message_end|>"),
            tokenizer.special_token_id("<|conversation_end|>"),
            tokenizer.special_token_id("<|eos|>"),
        )
    else:
        prompt_ids = tokenizer.encode(args.prompt, add_bos=True)
        eos_id = 258
    generated = model.generate(
        prompt_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        generator=generator,
        eos_id=eos_id,
    )
    text = tokenizer.decode(generated[len(prompt_ids):] if args.chat else generated)
    return "".join(
        char if char in "\n\t" or unicodedata.category(char) not in {"Cc", "Cs"} else "�"
        for char in text
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "parallel":
        from .parallel_cli import execute
        try:
            return execute(args, parser)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, OverflowError) as exc:
            parser.exit(1, f"Could not run distributed model: {exc}\n")
    if args.command == "pilot":
        from .pilot import prepare, enroll
        if args.pilot_action == "prepare":
            result = prepare(args.network_status_file, args.seed_run)
        else:
            result = enroll(args.network_status_file, args.seed_run, args.policy, args.policy_pin,
                            args.identity, args.training_dataset, args.evaluation_dataset, args.steps, args.threads)
        print(json.dumps(result))
        return 0
    if args.command == "generation":
        from .generations import ActiveModelRegistry

        registry = ActiveModelRegistry(args.registry)
        if args.generation_action == "init":
            from .synchronization import RoundPolicy
            policy = RoundPolicy(args.round_max_contributors, args.round_min_improvement, args.round_max_update_norm,
                                 args.round_seconds, args.round_max_age) if args.dynamic_contributors else None
            from .education import policy_for
            education = policy_for(args.education_participant, args.retention_tolerance) if args.education_participant else None
            if education and not policy:
                parser.error("educational lineages require --dynamic-contributors")
            result = registry.initialize(args.seed_run, set(args.member), [
                load_prepared_dataset(path).manifest["dataset_id"] for path in args.evaluation_dataset
            ], round_policy=policy, education_policy=education)
        elif args.generation_action == "status":
            result = registry.read()
        elif args.generation_action == "export-sync-policy":
            from .synchronization import SyncPolicy

            result = SyncPolicy.from_registry(registry.read()).export()
        elif args.generation_action == "evaluate":
            result = registry.evaluate_and_sign(args.run, args.identity, args.evaluation_dataset, args.contribution)
        elif args.generation_action == "activate":
            envelopes = [json.loads(path.read_text(encoding="utf-8")) for path in args.approval]
            manifest = envelopes[0]["manifest"]
            if any(envelope["manifest"] != manifest for envelope in envelopes):
                raise ValueError("validator manifests disagree")
            result = registry.activate(args.run, manifest, [envelope["approval"] for envelope in envelopes])
        else:
            result = registry.rollback(args.model_id)
        print(json.dumps(result, indent=2))
        return 0
    if args.command == "prepare-dataset":
        result = prepare_dataset(
            args.input,
            args.output,
            args.source,
            args.license,
            args.validation_fraction,
            args.seed,
            args.max_documents,
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    if args.command == "prepare-streaming-text":
        result = prepare_streaming_text_file(
            args.input, args.output, source=args.source, license_name=args.license,
            license_url=args.license_url, source_url=args.source_url, language=args.language,
            validation_fraction=args.validation_fraction, split_seed=args.seed, max_bytes=args.max_bytes,
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    if args.command == "dataset":
        if args.dataset_action == "sources":
            print(json.dumps(list_sources(), indent=2, ensure_ascii=False))
            return 0
        if args.dataset_action == "download":
            result = download_source(args.source_id, args.output)
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0
        result = prepare_approved_source(
            args.input,
            args.output,
            args.source_id,
            validation_fraction=args.validation_fraction,
            split_seed=args.seed,
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    if args.command == "prepare-conversations":
        conversations = read_conversation_jsonl(args.input)
        result = write_conversation_dataset(
            ({"messages": row} for row in conversations),
            args.output,
            source=args.source,
            license_name=args.license,
            source_url=args.source_url,
            validation_fraction=args.validation_fraction,
            seed=args.seed,
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    if args.command == "curriculum":
        if args.curriculum_action == "list":
            print(json.dumps(list_curriculum(), indent=2, ensure_ascii=False))
        elif args.curriculum_action == "status":
            print(json.dumps(curriculum_status(args.ledger, args.participant_id), indent=2, ensure_ascii=False))
        elif args.curriculum_action == "shard":
            roster_path = args.participant_roster
            roster_info = roster_path.lstat()
            if not roster_path.is_file() or roster_path.is_symlink() or roster_info.st_size > 1_000_000:
                raise ValueError("participant roster must be a regular JSON file no larger than 1 MB")
            roster = json.loads(roster_path.read_text(encoding="utf-8"))
            if not isinstance(roster, list):
                raise ValueError("participant roster must contain a JSON array of participant IDs")
            print(json.dumps(assign_dataset_shard(
                args.dataset, args.output, ledger_path=args.ledger, participant_id=args.participant_id,
                participant_roster=roster, stage_id=args.stage, shard_count=args.shard_count,
            ), indent=2, ensure_ascii=False))
        elif args.curriculum_action == "complete":
            print(json.dumps(complete_dataset_shard(
                args.ledger, args.participant_id, args.shard_id,
                training_tokens=args.training_tokens, documents_processed=args.documents_processed,
                document_coverage_complete=args.document_coverage_complete,
            ), indent=2, ensure_ascii=False))
        elif args.curriculum_action == "evaluate":
            scores = json.loads(args.scores.read_text(encoding="utf-8"))
            if not isinstance(scores, dict):
                raise ValueError("--scores must contain a JSON object")
            print(json.dumps(record_stage_evaluation(
                args.ledger, args.participant_id, args.stage, scores,
            ), indent=2, ensure_ascii=False))
        return 0
    if args.command == "train":
        print(json.dumps(_train(args), indent=2, ensure_ascii=False))
        return 0
    if args.command == "generate":
        print(_generate(args))
        return 0
    if args.command == "inspect":
        checkpoint_dir, metadata = read_checkpoint_metadata(args.run)
        verify_checkpoint(checkpoint_dir, metadata)
        summary = {
            key: metadata[key]
            for key in (
                "checkpoint_id", "created_utc", "step", "model_config", "tokenizer_id",
                "dataset_id", "dataset_manifest_hash", "metrics", "parent_checkpoint_ids", "files",
            )
        }
        print(json.dumps({"checkpoint_dir": str(checkpoint_dir), **summary}, indent=2, ensure_ascii=False))
        return 0
    if args.command == "serve":
        from .server import serve

        serve(
            args.run,
            args.port,
            args.network_status_file,
            dataset_dir=args.contribute_dataset,
            identity_path=args.identity,
            admin_url=args.admin_url,
            app_url=args.app_url,
            app_token_file=args.app_token_file,
            conductor_passphrase_file=args.conductor_passphrase_file,
            app_id=args.app_id,
            role_name=args.role,
            contribution_output_dir=args.contribution_output,
            shared_dir=args.shared_dir,
            agent_name=args.agent_name,
            training_steps=args.training_steps,
            training_threads=args.training_threads,
            aggregation_dataset=args.aggregate_evaluation_dataset,
            aggregation_agents=frozenset(args.aggregate_trusted_agent),
            aggregation_output=args.aggregate_output,
            active_registry=args.active_registry,
            evolution_dir=args.evolution_dir, evaluation=args.evaluation_dataset,
            evolution_storage_gib=args.evolution_storage_gib,
            internet_education=args.internet_education,
            book_discovery=args.discover_books,
            experts=args.experts,
            rollback_evolution=args.rollback_evolution,
            language_progress_dir=args.language_progress_dir,
            curriculum_ledger=args.curriculum_ledger,
            curriculum_participant_id=args.curriculum_participant_id,
        )
        return 0
    if args.command == "identity":
        from .identity import agent_id_from_public_key, create_identity, load_identity, public_key_bytes

        if args.identity_command == "create":
            summary = create_identity(args.output)
            print(json.dumps({"key_file": str(args.output), **summary}, indent=2))
            return 0
        private_key = load_identity(args.key)
        public_key = public_key_bytes(private_key)
        print(json.dumps({
            "agent_id": agent_id_from_public_key(public_key),
            "public_key": public_key.hex(),
        }, indent=2))
        return 0
    if args.command == "contribute":
        from .federation import create_contribution

        training_config = TrainingConfig(
            steps=args.steps,
            batch_size=args.batch_size,
            gradient_accumulation=args.gradient_accumulation,
            learning_rate=args.learning_rate,
            warmup_steps=args.warmup_steps,
            eval_interval=args.eval_interval,
            eval_batches=args.eval_batches,
            checkpoint_interval=args.checkpoint_interval,
            seed=args.seed,
            num_threads=args.num_threads,
        )
        result = create_contribution(
            base_run=args.base_run,
            dataset_dir=args.dataset,
            identity_path=args.identity,
            output_dir=args.output,
            training_config=training_config,
            agent_name=args.name,
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    if args.command == "aggregate":
        from .federation import aggregate_contributions

        result = aggregate_contributions(
            base_run=args.base_run,
            contribution_dirs=args.contributions,
            trusted_agent_ids=set(args.trusted_agents),
            evaluation_dataset_dir=args.evaluation_dataset,
            output_dir=args.output,
            max_update_norm=args.max_update_norm,
            max_regression=args.max_regression,
            seed=args.seed,
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    if args.command == "peer":
        from .holochain_bridge import HolochainClient, issue_app_token

        if args.peer_command == "issue-token":
            try:
                token_info = issue_app_token(
                    admin_url=args.admin_url,
                    app_id=args.app_id,
                    output_path=args.output,
                    expiry_seconds=args.expiry_seconds,
                    replace=args.replace,
                    app_port=args.app_port,
                )
            except (OSError, ValueError, RuntimeError) as exc:
                parser.exit(1, f"Could not issue Holochain app token: {exc}\n")
            print(json.dumps(token_info, indent=2))
            return 0
        if args.peer_command == "run":
            from .peer_transport import run_peer_node
            from .pilot import pilot_root

            client = HolochainClient(
                admin_url=args.admin_url,
                app_url=args.app_url,
                token_file=args.app_token_file,
                role_name=args.role,
                checkpoint_sync=args.sync_policy is not None,
                contribution_session=(args.active_registry is None and pilot_root(args.network_status_file).is_dir()),
            )
            synchronization = None
            if args.sync_policy:
                from .checkpoint_sync import CheckpointSync
                from .generations import ActiveModelRegistry
                from .synchronization import SyncPolicy

                if args.active_registry is None:
                    parser.error("--sync-policy requires --active-registry")
                synchronization = CheckpointSync(
                    ActiveModelRegistry(args.active_registry), SyncPolicy.read(args.sync_policy), args.sync_dir,
                    provide=not args.consume_only, max_bytes=args.sync_max_mib * 1024**2,
                    storage_bytes=args.sync_storage_mib * 1024**2, retention=args.sync_retain,
                    bytes_per_second=args.sync_rate_kib * 1024, upload_workers=args.sync_upload_workers,
                    learner_root=args.learning_root if args.learning_dataset or args.education_cache else None,
                )
            elif args.base_run is None:
                parser.error("peer run requires --base-run or --sync-policy")
            learning = None
            if args.education_cache and (args.learning_dataset or not synchronization or not synchronization.policy.education):
                parser.error("education requires a dedicated schema 3 or 4 sync policy and approved material cache")
            if args.learning_dataset is not None or args.education_cache:
                if synchronization and synchronization.policy.education and not args.education_cache:
                    parser.error("educational training requires --education-cache")
                from .learning import Learning

                if args.active_registry is None or args.open_network:
                    parser.error("continuous learning requires --active-registry and closed peer membership")
                learning = Learning(args.active_registry, args.identity, args.learning_dataset,
                                    args.learning_evaluation, args.learning_root, args.learning_steps,
                                    args.learning_threads, 0 if args.education_cache else args.learning_rounds, args.learning_cooldown,
                                    args.learning_training_timeout,
                                    sync_policy=synchronization.policy if synchronization else None, storage_mib=args.learning_storage_mib,
                                    memory_mib=args.learning_memory_mib, retention=args.sync_retain,
                                    education_cache=args.education_cache, batch=args.learning_batch_size,
                                    download_limit=args.education_download_kib*1024,
                                    thermal_limit=args.thermal_limit_c, rate=args.sync_rate_kib*1024,
                                    cache_mib=args.education_cache_mib)
                if not learning.dynamic and set(args.trusted_agents) != learning.members - {learning.agent}:
                    parser.error("peer allowlist must match the learning registry membership")
            from .learning_control import LearningControl, exclusive
            from contextlib import nullcontext
            import time

            lease = LearningControl(args.active_registry) if learning else None
            if args.education_app_id and not args.education_cache:
                parser.error("--education-app-id requires an educational peer")
            if args.education_cache:
                client.configure_education(args.education_app_id, synchronization.rate)
            with exclusive(lease.owner) if lease else nullcontext():
                if learning and learning.control:
                    learning.control.bind(learning.agent, learning.policy, legacy_enabled=not learning.education)
                elif lease and lease.registration.exists():
                    parser.error("this registry is already configured for dashboard-controlled learning")
                delay = 15
                while True:
                    try:
                        run_peer_node(
                            identity_path=args.identity,
                            base_run=args.base_run,
                            shared_dir=args.shared_dir,
                            incoming_dir=args.incoming_dir,
                            network_status_file=args.network_status_file,
                            trusted_agent_ids=set(args.trusted_agents),
                            holochain=client,
                            open_network=args.open_network,
                            evolution=args.evolution,
                            experts=args.experts,
                            poll_interval=args.poll_interval,
                            active_registry=args.active_registry,
                            learning=learning,
                            synchronization=synchronization,
                            max_update_norm=args.max_update_norm,
                        )
                        break
                    except (RuntimeError, OSError) as exc:
                        if not args.education_cache or isinstance(exc, (PermissionError, FileNotFoundError)):
                            raise
                        synchronization.status_error(exc)
                        client.close()
                        time.sleep(delay)
                        delay = min(300, delay * 2)
            return 0
        if args.peer_command == "join":
            from .peer_transport import register_peer_identity

            result = register_peer_identity(
                identity_path=args.identity,
                holochain=HolochainClient(
                    admin_url=args.admin_url,
                    app_url=args.app_url,
                    token_file=args.app_token_file,
                    role_name=args.role,
                ),
            )
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0
        if args.peer_command == "contribute-current":
            from .checkpoint_sync import contribute_current
            from .generations import ActiveModelRegistry
            from .synchronization import SyncPolicy

            client = HolochainClient(admin_url=args.admin_url, app_url=args.app_url,
                                     token_file=args.app_token_file, role_name=args.role)
            result = contribute_current(client, ActiveModelRegistry(args.registry), SyncPolicy.read(args.sync_policy),
                                        args.identity, args.dataset, args.output, args.shared_dir, args.steps)
            print(json.dumps(result, indent=2))
            return 0
        if args.peer_command == "publish":
            from .peer_transport import publish_contribution_bundle

            result = publish_contribution_bundle(
                bundle_dir=args.bundle,
                base_run=args.base_run,
                identity_path=args.identity,
                share_dir=args.shared_dir,
                holochain=HolochainClient(
                    admin_url=args.admin_url,
                    app_url=args.app_url,
                    token_file=args.app_token_file,
                    role_name=args.role,
                ),
                max_update_norm=args.max_update_norm,
            )
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0
        if args.peer_command == "sync":
            from .peer_transport import sync_contributions

            result = sync_contributions(
                base_run=args.base_run,
                identity_path=args.identity,
                output_dir=args.output,
                trusted_agent_ids=set(args.trusted_agents),
                holochain=HolochainClient(
                    admin_url=args.admin_url,
                    app_url=args.app_url,
                    token_file=args.app_token_file,
                    role_name=args.role,
                ),
                max_update_norm=args.max_update_norm,
                open_network=args.open_network,
            )
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0
    raise AssertionError(f"unhandled command {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
