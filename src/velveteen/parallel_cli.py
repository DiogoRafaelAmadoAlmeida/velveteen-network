"""Offline and Holochain entry points for the weight-sharded decoder."""
from __future__ import annotations

from contextlib import ExitStack
import json
from pathlib import Path
import signal
import sys
import threading
import time
from urllib.parse import urlsplit

from .checkpoint_sync import _durable_json
from .config import ModelConfig
from .generations import _id
from .holochain_bridge import HolochainClient
from .identity import agent_id_from_public_key, load_identity, public_key_bytes
from .model_parallel import FAULT, Pipeline
from .parallel_learning import train
from .parallel_wire import Wire
from .parallel_worker import GIB, MIB, Worker
from .peer_transport import PROFILE_LIFETIME_SECONDS, peer_registration_status, register_peer_identity
from .tokenizer import ByteBPETokenizer

REFRESH_SECONDS = 10


def add_parser(commands):
    group = commands.add_parser("parallel", help="run a weight-sharded model or lend capacity over Holochain")
    actions = group.add_subparsers(dest="parallel_action", required=True)
    run = actions.add_parser("run", help="create or reopen a pipeline, offline unless explicitly connected")
    worker = actions.add_parser("worker", help="serve layers for specific trusted owners")
    desktop = actions.add_parser("desktop", help="open the distributed workspace on loopback")
    for action in (run, worker, desktop):
        action.allow_abbrev = False
        action.add_argument("--root", required=True, type=Path, help="private pipeline workspace")
        action.add_argument("--identity", required=True, type=Path, help="existing private Ed25519 key")
        action.add_argument("--memory-mib", type=int, default=64, help="resident weight budget in MiB (default 64)")
        action.add_argument("--storage-gib", type=int,
                            help="shard storage in GiB (new stores default to 1, saved desktop limits take precedence)")
        action.add_argument("--allow-training", action="store_true", help="allow this computer to train layers")
        action.add_argument("--admin-url", help="local Holochain admin address")
        action.add_argument("--app-url", help="local synchronization hApp address")
        action.add_argument("--app-token-file", type=Path, help="private local hApp token file")
        action.add_argument("--confirm-network", action="store_true",
                            help="publish a signed profile and exchange weights and activations with trusted peers")
    for action in (run, desktop):
        action.add_argument("--copies", type=int, default=0, help="target replicas per stage (0 for automatic)")
    worker.add_argument("--owner", action="append", required=True,
                        help="trusted pipeline owner ID, repeat to allow multiple owners")
    desktop.add_argument("--port", type=int, required=True)
    desktop.add_argument("--from-run", type=Path, required=True)
    desktop.add_argument("--evaluation", type=Path, required=True)

    source = run.add_mutually_exclusive_group()
    source.add_argument("--from-run", type=Path, help="import a verified dense checkpoint into a new workspace")
    source.add_argument("--tokenizer", type=Path, help="tokenizer JSON for a new randomly initialized model")
    run.add_argument("--layers", type=int, help="initial decoder blocks (default 4)")
    run.add_argument("--width", type=int, help="new decoder width (default 160)")
    run.add_argument("--heads", type=int, help="new attention head count (default 4)")
    run.add_argument("--context", type=int, help="new context length (default 64)")
    change = run.add_mutually_exclusive_group()
    change.add_argument("--grow", type=int, metavar="N", help="append N trainable identity blocks")
    change.add_argument("--progressive", action="store_true", help="grow when additional participants can host layers")
    change.add_argument("--rollback", action="store_true", help="return to the previous model revision")
    run.add_argument("--prompt", help="public prompt for generation, omit to inspect the model")
    run.add_argument("--max-new-tokens", type=int, default=16)
    run.add_argument("--steps", type=int, help="training attempts, omit to disable, 0 to repeat until stopped")
    data = run.add_mutually_exclusive_group()
    data.add_argument("--dataset", type=Path, help="prepared public plain-text training corpus")
    data.add_argument("--discover-books", action="store_true", help="discover and verify Project Gutenberg books")
    run.add_argument("--mixed-curriculum", action="store_true",
                     help="alternate book passages with six subjects from the bundled public curriculum")
    run.add_argument("--evaluation", type=Path, help="independent prepared evaluation corpus")
    run.add_argument("--confirm-public-data", action="store_true",
                     help="confirm permission to use this public data. Activations and gradients may reveal text")


def _validate(args, parser):
    action = args.parallel_action
    endpoints = args.admin_url, args.app_url, args.app_token_file
    if action != "run" or any(item is not None for item in endpoints) or args.confirm_network:
        if not args.confirm_network or not all(endpoints):
            parser.error("connecting requires --confirm-network, --admin-url, --app-url and --app-token-file")
        for value in endpoints[:2]:
            url = urlsplit(value)
            if (not value.isascii() or not value.isprintable() or url.scheme != "ws" or not url.port
                    or url.netloc.lower() not in {f"{host}:{url.port}" for host in ("127.0.0.1", "localhost", "[::1]")}
                    or url.path not in ("", "/") or url.query or url.fragment):
                parser.error("use loopback Holochain addresses with an explicit port")
    if args.storage_gib is not None and not 1 <= args.storage_gib <= 2**20:
        parser.error("use a positive --storage-gib of at most 1 PiB")
    if args.root.is_symlink() or args.memory_mib < 1:
        parser.error("use a private directory and a positive --memory-mib")
    if action == "worker":
        if not all(_id(owner) for owner in args.owner):
            parser.error("--owner must be a canonical SHA-256 identity")
        return
    if not 0 <= args.copies <= 32:
        parser.error("--copies must be in 0..32")
    if action == "desktop":
        if not 1024 <= args.port <= 65535:
            parser.error("invalid desktop port")
        return
    existing = (args.root / "head.json").exists()
    if not existing and not (args.from_run or args.tokenizer):
        parser.error("a new pipeline requires --from-run or --tokenizer")
    if existing and (args.from_run or args.tokenizer):
        parser.error("existing pipeline, omit the creation source to restore")
    if not args.tokenizer and any(n is not None for n in (args.width, args.heads, args.layers, args.context)):
        parser.error("--layers, --width, --heads and --context apply to --tokenizer initialization only")
    if args.rollback and not existing:
        parser.error("--rollback requires an existing pipeline")
    if args.grow is not None and args.grow < 1:
        parser.error("--grow requires a positive layer count")
    if args.prompt is not None and (not args.prompt.strip() or not 1 <= args.max_new_tokens <= 512):
        parser.error("use a non-empty prompt and 1..512 new tokens")
    if args.confirm_network and args.prompt is not None and not args.confirm_public_data:
        parser.error("distributed prompts require --confirm-public-data")
    if args.mixed_curriculum and not args.discover_books:
        parser.error("--mixed-curriculum requires --discover-books")
    if args.steps is not None:
        if args.steps < 0 or not (args.allow_training and args.confirm_public_data):
            parser.error("non-negative --steps requires --allow-training and --confirm-public-data")
        if not args.evaluation or not (args.dataset or args.discover_books):
            parser.error("training requires --evaluation and either --dataset or --discover-books")
        if args.rollback:
            parser.error("perform rollback separately from training")
    elif args.evaluation or args.dataset or args.discover_books:
        parser.error("explicit --steps required to train")


def _register(client, identity, owner, *, renew=False):
    status = peer_registration_status(identity_path=identity, holochain=client)
    if status["agent_id"] != owner:
        raise ValueError("the local signing identity changed")
    if renew or status["status"] != "connected":
        register_peer_identity(identity_path=identity, holochain=client)


def _heartbeat(wire, identity, stop, pool):
    """Refresh authenticated profiles and membership independently of dashboard activity."""
    failed = False
    while not stop.is_set():
        try:
            try:
                profiles = wire.refresh()
            except ValueError:
                # The local registration may have expired while offline.
                _register(wire.client, identity, wire.agent_id)
                profiles = wire.refresh()
            if profiles[wire.agent_id]["expires_at_unix_seconds"] <= time.time() + PROFILE_LIFETIME_SECONDS // 2:
                _register(wire.client, identity, wire.agent_id, renew=True)
                profiles = wire.refresh()
            if pool is not None and not stop.is_set():
                pool.refresh(profiles)
                pool.network_error = ""
            failed = False
        except FAULT:
            message = "Could not refresh Holochain participants. Retrying automatically."
            if pool is not None:
                pool.network_error = message
            elif not failed:
                print(message, file=sys.stderr, flush=True)
            failed = True
        stop.wait(REFRESH_SECONDS)


def _connect(args, owner, worker, stop, stack, pool=None):
    client = HolochainClient(admin_url=args.admin_url, app_url=args.app_url,
                             token_file=args.app_token_file, checkpoint_sync=True)
    stack.callback(client.close)
    _register(client, args.identity, owner)
    wire = Wire(client, args.identity, pool.handle if pool else worker.handle)
    stack.callback(wire.close)
    if pool is not None:
        pool.connect(wire)
    wire.start()
    heartbeat = threading.Thread(target=_heartbeat, args=(wire, args.identity, stop, pool),
                                 name="velveteen-pipeline-profiles", daemon=True)
    heartbeat.start()
    stack.callback(heartbeat.join, timeout=5)
    stack.callback(stop.set)
    return wire


def _print(event):
    print(json.dumps(event, ensure_ascii=False, allow_nan=False), flush=True)


def _run(args, worker, wire, stop):
    pipeline = Pipeline(args.root, args.identity, worker, wire, copies=args.copies, progressive=args.progressive)
    try:
        if pipeline.path.exists():
            pipeline.restore()
        elif args.from_run:
            pipeline.import_run(args.from_run)
        else:
            tokenizer = ByteBPETokenizer.load(args.tokenizer)
            options = dict(n_layers=args.layers, d_model=args.width, n_heads=args.heads, context_length=args.context)
            config = ModelConfig(vocab_size=tokenizer.vocab_size, **{k: v for k, v in options.items() if v is not None})
            pipeline.initialize(config, tokenizer)
        if args.rollback:
            pipeline.rollback()
        elif args.grow is not None:
            pipeline.grow(args.grow)
        else:
            pipeline.rebalance()
        if args.steps is not None:
            train(pipeline, args.identity, args.evaluation, dataset=args.dataset, discover_books=args.discover_books,
                  mixed_curriculum=args.mixed_curriculum, steps=args.steps, cancel=stop, report=_print)
        result = pipeline.describe()
        if args.prompt is not None:
            result["text"] = pipeline.generate(args.prompt, args.max_new_tokens, cancel=stop)
        _print(result)
    finally:
        pipeline.close()


def execute(args, parser):
    _validate(args, parser)
    owner = agent_id_from_public_key(public_key_bytes(load_identity(args.identity)))
    desktop = args.parallel_action == "desktop"
    serving = args.parallel_action == "worker"
    allowed = None if desktop else (args.owner if serving else [owner])
    args.root.mkdir(mode=0o700, parents=True, exist_ok=True)
    store = args.root / "shared-v2" if desktop else args.root
    shards = store / "shards"
    # CLI workspaces predating separate limits may have a nondefault allowance.
    # Pin a fresh store's default so a later RAM edit cannot change disk space.
    disk = args.storage_gib * GIB if args.storage_gib is not None else None
    settings = store / "storage-limit.json"
    if store.is_symlink() or settings.is_symlink() or settings.with_suffix(".tmp").is_symlink():
        parser.error("unsafe storage limit")
    if disk is None:
        if settings.exists():
            limits = json.loads(settings.read_bytes())
            if not isinstance(limits, dict) or set(limits) != {"disk_bytes"}:
                parser.error("invalid shard storage limit")
            disk = limits["disk_bytes"]
        else:
            disk = max(64 * MIB, 16 * args.memory_mib * MIB) if shards.is_dir() else GIB
    if type(disk) is not int or not 0 < disk <= 2**50:
        parser.error("invalid shard storage limit")
    worker = Worker(shards, args.memory_mib * MIB, allow_training=args.allow_training,
                    allowed=allowed, disk_budget=disk)
    if args.storage_gib is not None and disk < worker.used and not (desktop and (store / "resources.json").exists()):
        parser.error("choose a disk limit that fits the existing weights")
    if not settings.exists() or args.storage_gib is not None:
        _durable_json(settings, {"disk_bytes": disk})
    stop = threading.Event()

    def interrupt(*_):
        if desktop or stop.is_set():
            raise KeyboardInterrupt
        stop.set()

    try:
        with ExitStack() as stack:
            if threading.current_thread() is threading.main_thread():
                for sig in (signal.SIGINT, signal.SIGTERM):
                    stack.callback(signal.signal, sig, signal.signal(sig, interrupt))
            if desktop:
                from .parallel_pool import Pool
                from .server import serve_parallel

                pool = Pool(args.root, args.identity, worker, args.from_run, args.evaluation, copies=args.copies)
                try:
                    _connect(args, owner, worker, stop, stack, pool)
                    serve_parallel(pool, args.port)
                finally:
                    stop.set()
                    pool.close()
            else:
                wire = _connect(args, owner, worker, stop, stack) if args.confirm_network else None
                if serving:
                    _print(dict(status="worker_ready", agent_id=owner, training=args.allow_training))
                    stop.wait()
                else:
                    _run(args, worker, wire, stop)
        return 0
    except (KeyboardInterrupt, InterruptedError):
        return 130
