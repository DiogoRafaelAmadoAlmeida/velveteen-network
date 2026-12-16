"""Policy-bound educational assignments and independently reproducible stage gates."""
from __future__ import annotations

import base64
import json
import tempfile
from pathlib import Path

import torch

from . import enrollment
from .catalog import SPLITS, CATALOG_HASH
from .curriculum import CURRICULUM, STAGE_IDS, PASSING_SCORE, MAX_RETENTION_REGRESSION
from .dataset import PreparedDataset, canonical_json, load_prepared_dataset, sha256_bytes
from .language_data import APPROVED_SOURCES, download_source, prepare_approved_source
from .conversation import encode_conversation, encode_chat_prompt
from .tokenizer import ByteBPETokenizer

VERSION = "velveteen-education-v1"
TARGETS = (1_000_000, 10_000_000, 50_000_000, 100_000_000)
ALICE = "sha256:8266d7c1467bfd2aaaf95d59ea9c69abca05a22b5d73c97436cb2362525e9a4c"
BOOK = "pg-alice-11"
CATALOG = json.loads(Path(__file__).with_name("lessons.json").read_text(encoding="utf-8"))
# Public development probes. Never include these in training batches or use the sealed final exam here.
PROBES = [
    (["Opposite of up?", "A baby dog is a", "What follows eight?", "Opposite of long?", "Which day follows Friday?"],
     ["End 'Where is he' with a single mark.", "End 'It is blue' with a single mark.",
      "Which mark separates items in a list?", "Finish 'Are we late' with one symbol.", "Give the mark ending a statement."]),
    (["He ___ a car. Choose has or have.", "Past tense of run?", "Plural of foot?", "Choose is or are. They ___ here.", "Past tense of eat?"],
     ["Correct 'He sing.'", "Make 'You are ready.' a question.", "Correct 'It are red.'", "Negate 'I can read.'", "Correct 'Birds flies.'"]),
    (["A fox ran past Pat. What ran?", "Eve saw the moon. Who saw it?", "Tom wore green socks. What colour?", "Lu ate an egg. What did Lu eat?", "The jar is on a shelf. Where is it?"],
     ["Ice cream sat in the sun. What happened?", "It rained. Is the path likely wet?", "A vase fell and shattered. Is it whole?", "A locked door needs what to open it?", "A cup was emptied. Is it full?"]),
    (["Good evening!", "Many thanks.", "See you soon.", "Nice to meet you.", "Hello there!"],
     [f"My name is {name}. What is my name?" for name in ("Rui", "Ivy", "Zoe", "Finn", "Uma")]),
    (["Repeat just sky.", "Last word of 'we love books'.", "Uppercase dog.", "First letter of town.", "Count these items. Peas, rice."],
     ["Summarize in one word. It poured all day.", "One word for a big fire.", "One word for a long journey.", "One word for frozen water.", "One word for a small hill of sand."]),
    (["Capital of France?", "Name our star.", "Largest planet?", "What animal makes honey?", "How many months in a year?"],
     ["2 + 5 =", "4 + 8 =", "7 - 3 =", "3 times 5 =", "20 divided by 2 ="]),
    (["Traduz cat.", "Traduz dog.", "Traduz school.", "Traduz milk.", "Traduz sun."],
     ["Translate livro.", "Translate céu.", "Translate casa.", "Translate leite.", "Translate peixe."]),
]
KEYS = [
    (["down","puppy","nine","short","Saturday"],["?",".",",","?","."]),
    (["has","ran","feet","are","ate"],["He sings.","Are you ready?","It is red.","I cannot read.","Birds fly."]),
    (["A fox.","Eve.","Green.","An egg.","On a shelf."],["It melted.","Yes.","No.","A key.","No."]),
    (["Good evening!","You are welcome.","See you soon.","Nice to meet you too.","Hello!"],["Rui","Ivy","Zoe","Finn","Uma"]),
    (["sky","books","DOG","t","2"],["Rain","Blaze","Voyage","Ice","Dune"]),
    (["Paris","Sun","Jupiter","Bee","12"],["7","12","4","15","10"]),
    (["gato","cão","escola","leite","sol"],["book","sky","house","milk","fish"]),
]


def digest(value):
    return "sha256:" + sha256_bytes(canonical_json(value))


CATALOG_ID = digest([VERSION, ALICE, CATALOG, CURRICULUM, PROBES, KEYS])


def policy_for(roster, tolerance=0.0):
    return {"version": VERSION, "catalog": CATALOG_ID, "roster": sorted(roster),
            "retention_tolerance": tolerance}


def check_policy(policy, members, datasets):
    from .generations import _id
    if not isinstance(policy, dict):
        raise ValueError("invalid education policy")
    roster = policy.get("roster")
    tolerance = policy.get("retention_tolerance")
    if (not isinstance(roster, list) or not 2 <= len(roster) <= 8 or not all(map(_id, roster))
            or len(set(roster)) != len(roster) or not set(members) <= set(roster)
            or len(datasets) < 2 or ALICE in datasets
            or type(tolerance) not in (int, float) or not 0 <= tolerance <= MAX_RETENTION_REGRESSION
            or policy != policy_for(roster, tolerance)):
        raise ValueError("education requires the approved catalog, enrolled roster and independent holdouts")


def progress(model):
    return model.get("education", {"stage": 0, "cursors": {}, "tokens": 0})


def dashboard_progress(state, *, with_series=False):
    """Summarize installed generations, including when local learning is stopped."""
    from collections import deque
    active = state["active"]
    current = progress(active)
    stage = current["stage"]
    passed, losses = [], []
    series = deque(maxlen=100)
    committee = state.get("version") == 5
    extra = {}
    if committee:
        extra.update(protocol=5, rolled_back=bool(state.get("rolled_back")), verified_height=len(state["history"]),
                     incorporated_total=0, aggregation_level=None, completed_groups=None)
    for event in state["history"]:
        if committee and event["action"] == "committee":
            model = event["manifest"]
            if model["generation"] > active["generation"]:
                continue
            evidence, losses = model["education"], model["losses"]
            extra.update(aggregation_level=model["root"].get("level"),
                         prefix_reduction="allocation" in model["root"],
                         completed_groups=model["root"]["summary"]["groups"],
                         incorporated_total=evidence["count"])
        elif (not committee and event["action"] in {"activate", "synchronize"}
              and event["model"]["generation"] <= active["generation"]):
            model, evidence = event["model"], event["manifest"]["education"]
            losses = event["approvals"][0]["losses"]
        else:
            continue
        if with_series:
            if not series:
                series.append([model["generation"] - 1, [r["parent_loss"] for r in losses]])
            series.append([model["generation"], [r["candidate_loss"] for r in losses]])
        for target in TARGETS[len(passed):]:
            if target > evidence["tokens"]:
                break
            passed.append({"target": target, "generation": model["generation"], "model": model["model_id"],
                           "tokens": evidence["tokens"], "losses": losses, "retention": evidence["after"]})
    if with_series:
        extra["series"] = list(series)
    return {**extra, "stage": stage + 1, "subject": CURRICULUM[stage]["title"], "generation": active["generation"],
            "model": active["model_id"], "approved_tokens": current["tokens"], "milestones": passed,
            "next_evaluation": next((n for n in TARGETS if current["tokens"] < n), None),
            "retention": current.get("after", []), "losses": losses}


def lane(policy, active, agent):
    # Two stable choices per parent. Prioritize less-studied virtual streams.
    state = progress(active)
    seed = digest(["velveteen-assignment-v2", digest(policy), active["model_id"], agent])[7:]
    choices = [int(seed[i:i+8], 16) % (8 * len(SPLITS)) for i in (0, 8)]
    return min(choices, key=lambda n: state["cursors"].get(str(n), 0))


def assignment(policy, active, agent, steps, batch, *, lease=None):
    policy = enrollment.current(policy, active)
    dynamic = policy["version"] == enrollment.VERSION
    state = progress(active)
    if not dynamic and agent not in policy["roster"]:
        raise ValueError("participant not enrolled in the educational roster")
    if type(steps) is not int or type(batch) is not int or not 1 <= steps <= 100 or not 1 <= batch <= 8:
        raise ValueError("invalid education round dimensions")
    if dynamic:
        enrollment.verify(policy, agent, active["generation"], lease)
        stream = lane(policy, active, agent)
        return {"version": 2, "policy": digest(policy), "stage": state["stage"], "agent": agent,
                "offset": state["cursors"].get(str(stream), 0), "windows": steps * batch,
                "parent": active["model_id"], "tokenizer": active["tokenizer_id"],
                "lane": stream, "reader": list(SPLITS)[stream // 8], "lease": lease}
    return {"policy": digest(policy), "stage": state["stage"], "agent": agent,
            "offset": state["cursors"].get(agent, 0), "windows": steps * batch,
            "parent": active["model_id"], "tokenizer": active["tokenizer_id"]}


def proof_from(manifest):
    proof = manifest["dataset_source"].rsplit(" / ", 1)[-1]
    if proof.startswith("b64-"):
        if len(proof) != 388:
            raise ValueError("invalid compact membership proof")
        return base64.b64decode(proof[4:], validate=True).hex()
    return proof


def provenance(plan):
    if plan.get("version") == 2:
        # Preserve every historical source string. Three concatenated signatures
        # exceed the signed dataset source limit in hex, but fit as 384 base64 bytes.
        proof = plan["lease"]
        if len(proof) == 3 * 192:
            proof = "b64-" + base64.b64encode(bytes.fromhex(proof)).decode("ascii")
        info = {"assignment": plan, "catalog": CATALOG_HASH, "lessons": CATALOG_ID,
                "reader": SPLITS[plan["reader"]],
                "source": f"Velveteen lessons v2 / {plan['reader']} / {proof}",
                "license": "MIT lessons and public-domain English literature"}
        return {**info, "dataset_id": digest(info)}
    info = {"assignment": plan, "source": f"Velveteen lessons v1 / {STAGE_IDS[plan['stage']]} / PG 11",
            "license": "MIT lessons and public-domain English literature", "alice": ALICE, "catalog": CATALOG_ID}
    return {**info, "dataset_id": digest(info)}


def verify_assignment(policy, active, manifest):
    config = manifest["training_config"]
    plan = assignment(policy, active, manifest["agent_id"], config["steps"], config["batch_size"],
                      lease=proof_from(manifest))
    return verify_plan(active, manifest, plan)


def verify_plan(active, manifest, plan):
    """Apply identical provenance and training checks under each scheduling policy."""
    config = manifest["training_config"]
    info = provenance(plan)
    if (config["learning_rate"] != 5e-5 or config["grad_clip"] != 0.5
            or config["gradient_accumulation"] != 1 or manifest["local_steps"] != config["steps"]
            or manifest["training_tokens"] != plan["windows"] * active["architecture"]["context_length"]
            or any(manifest["dataset_" + field] != info[field] for field in ("source", "license"))
            or manifest["dataset_id"] != info["dataset_id"] or manifest["dataset_manifest_hash"] != digest(info)[7:]):
        raise ValueError("educational dataset or assignment differs from the approved curriculum")
    return plan["windows"]


def check_scores(policy, active, before, after):
    """Validate the signed baseline and retention gates, then decide stage promotion."""
    state = progress(active)
    stage = state["stage"]
    for result in (before, after):
        if (not isinstance(result, list) or len(result) != 2 * (stage + 1)
                or any(type(n) is not int or not 0 <= n <= 5 for n in result)):
            raise ValueError("invalid curriculum score evidence")
    if active.get("education") and before[:len(state["after"])] != state["after"]:
        raise ValueError("stage baseline differs from previous approved evaluation")
    if any((a-b)/5 > policy["retention_tolerance"] for a,b in zip(before, after)):
        raise ValueError("candidate failed subject retention")
    return (stage < 6 and min(after[-2:])/5 >= PASSING_SCORE and sum(after[-2:]) > sum(before[-2:]))


def advance(policy, active, windows, before, after, *, leases=None):
    policy = enrollment.current(policy, active)
    dynamic = policy["version"] == enrollment.VERSION
    if dynamic:
        if not isinstance(leases, dict) or set(leases) != set(windows) or not 2 <= len(windows) <= 8:
            raise ValueError("missing or excess enrollment evidence")
        for agent, proof in leases.items():
            enrollment.verify(policy, agent, active["generation"], proof)
    state = progress(active)
    stage = state["stage"]
    if ((not dynamic and (not 2 <= len(windows) <= len(policy["roster"]) or not set(windows) <= set(policy["roster"])))
            or any(type(n) is not int or not 1 <= n <= 800 for n in windows.values())):
        raise ValueError("invalid educational assignments")
    promoted = check_scores(policy, active, before, after)
    # A legacy strided book offset is not a v2 stream offset. Keep the final
    # historical map in the transition certificate and start fresh virtual streams.
    cursors = {} if dynamic and active["generation"] == policy["generation"] else dict(state["cursors"])
    for agent, count in windows.items():
        key = str(lane(policy, active, agent)) if dynamic else agent
        # Simultaneous duplicate coverage counts as replay, never skip unseen windows.
        end = state["cursors"].get(key, 0) + count
        cursors[key] = max(cursors.get(key, 0), end)
    return {**({"leases": leases} if dynamic else {}),
            "policy": digest(policy), "stage": stage + int(promoted), "studied": stage,
            "before": before, "after": after, "windows": windows, "cursors": {} if promoted else cursors,
            "tokens": state["tokens"] + sum(windows.values()) * active["architecture"]["context_length"]}


def verify_progress(policy, active, manifest):
    value = manifest.get("education")
    if not isinstance(value, dict) or not isinstance(value.get("windows"), dict):
        raise ValueError("missing educational evidence")
    if (set(value["windows"]) != {r["agent_id"] for r in manifest["contributors"]}
            or canonical_json(value) != canonical_json(advance(policy, active, value["windows"],
                                                              value.get("before"), value.get("after"),
                                                              leases=value.get("leases")))):
        raise ValueError("invalid educational progression")


@torch.inference_mode()
def measure(model, tokenizer, stage):
    """Count complete greedy answers, including the end marker, in one teacher-forced pass."""
    model.eval()
    totals = []
    for prompts, keys in zip(PROBES[:stage+1], KEYS[:stage+1], strict=True):
        for questions, answers in zip(prompts, keys, strict=True):
            rows = []
            for question, answer in zip(questions, answers, strict=True):
                prompt = encode_chat_prompt([{"role":"user","content":question}], tokenizer)
                target = tokenizer.encode(answer) + [tokenizer.special_token_id("<|message_end|>")]
                row = (prompt + target)[:-1]
                if len(row) > model.config.context_length:
                    raise ValueError("educational probe exceeds context")
                rows.append((row, len(prompt)-1, target))
            width = max(len(row) for row,_,_ in rows)
            inputs = torch.tensor([row + [0]*(width-len(row)) for row,_,_ in rows])
            predictions = model(inputs).argmax(-1)
            totals.append(sum(predictions[i,start:start+len(target)].tolist() == target
                              for i,(_,start,target) in enumerate(rows)))
    return totals


def acquire(root, limit, cancel, rate):
    root.mkdir(exist_ok=True, parents=True)
    target = root / "alice"
    if not target.exists():
        if APPROVED_SOURCES[BOOK].expected_bytes > limit:
            raise ValueError("increase the approved dataset download limit")
        raw = root / "gutenberg-11.txt"
        download_source(BOOK, raw, timeout=10, cancel=cancel, rate=rate, max_bytes=limit)
        if cancel.is_set():
            raise InterruptedError
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            prepare_approved_source(raw, Path(tmp)/"alice", BOOK)
            (Path(tmp)/"alice").rename(target)
    result = load_prepared_dataset(target)
    if result.manifest["dataset_id"] != ALICE:
        raise ValueError("literature split is not the approved dataset")
    return result


def _encode_shard(documents, slot, count, tokenizer, stage, cancel, *, expanded=False):
    stories = CATALOG["stories"][slot::count]
    lessons = [rows[slot::count] for rows in CATALOG["lessons"]]
    # One cycle spans all assigned literary documents. Serialize the exact stream on every peer.
    ids, mask, sources = [], [], []
    def add(tokens, flags, source):
        ids.extend(tokens)
        mask.extend(flags)
        sources.extend([source]*len(tokens))
    for index, doc in enumerate(documents):
        if cancel.is_set():
            raise InterruptedError
        for text, key in [(doc, f"book/{index}"), (stories[index%len(stories)], f"story/{index%len(stories)}")]:
            tokens = tokenizer.encode(text, add_bos=True, add_eos=True)
            add(tokens, [True]*len(tokens), key)
        for turn in range(4 if expanded else 1 if stage == 0 else 3):
            subject = stage if turn != 2 or not stage else index % stage
            k = (index + (turn if expanded else int(turn == 1))) % len(lessons[subject])
            q,a = lessons[subject][k]
            tokens, flags = encode_conversation([{"role":"user","content":q},{"role":"assistant","content":a}],tokenizer)
            add(tokens, flags, f"{subject}/{k}")
    return ids, mask, sources


def make_lesson(policy, active, plan, book, tokenizer, cancel, cache=None):
    """Reuse only a single verified participant stream, invalidating it at stage changes."""
    expanded = plan.get("version") == 2
    expected = SPLITS[plan["reader"]] if expanded else ALICE
    if (book.manifest["dataset_id"] != expected or not tokenizer.chat_format
            or tokenizer.tokenizer_id != active["tokenizer_id"]):
        raise ValueError("lesson requires the pinned book and chat tokenizer")
    if cancel.is_set():
        raise InterruptedError
    if expanded:
        slot, count = plan["lane"] % 8, 8
    else:
        slot, count = policy["roster"].index(plan["agent"]), len(policy["roster"])
    stage, context = plan["stage"], active["architecture"]["context_length"]
    documents = book.train_documents[slot::count]
    key = (digest(policy), plan["agent"], stage, tokenizer.tokenizer_id, expected, slot)
    if cache is None:
        cache = {}
    if key not in cache:
        cache.clear()
        cache[key] = _encode_shard(documents, slot, count, tokenizer, stage, cancel, expanded=expanded)
    ids, mask, sources = cache[key]
    size = len(ids)
    start = plan["offset"] * context % size
    length = plan["windows"] * context + 1
    positions = [(start+i)%size for i in range(length)]
    seen = sorted({sources[i] for i in positions[1:] if mask[i]})
    stream = torch.tensor([ids[i] for i in positions])
    flags = torch.tensor([mask[i] for i in positions[1:]], dtype=torch.bool)
    data = PreparedDataset(documents, book.validation_documents, provenance(plan))
    return data, (stream[:-1].reshape(-1, context), stream[1:].reshape(-1, context),
                  flags.reshape(-1, context)), seen, len(set(sources))
