"""One independently operated participant in a prefix-certified learning network.

Only signed Holochain records and authenticated native pulls cross this boundary.
The rotating proposer can delay or omit work, but cannot approve any allocation,
update, reduction or successor alone.
"""
from __future__ import annotations

import json
import math
import shutil
import time
from itertools import chain
from pathlib import Path

from safetensors.torch import save_file

from . import coordination, discovery, enrollment as en, open_admission as admission, open_receipt, scheduling
from .checkpoint_sync import _durable_json
from .dataset import canonical_json
from .generations import _id
from .open_registry import OPEN_RULES, OpenRegistry, candidate, verify_manifest
from .open_observations import Observations
from .open_schedule import books, fold
from .open_transfer import OpenTransfer
from .parallel_network import Channel, wait_for
from .parallel_reduction import Reduction, slot
from .peer_transport import PROFILE_LIFETIME_SECONDS
from .prefix_exchange import PrefixExchange
from .prefix_reduction import PrefixMetadata, PrefixReduction, plan_slot, result_slot

PLAN = "open-plan-v1"
LEASE_SECONDS = 600


class OpenChannel(Channel):
    transfer_type = OpenTransfer
    verify_final = staticmethod(verify_manifest)

    def __init__(self, client, key, registry, **kwargs):
        if not isinstance(registry, OpenRegistry) or registry.charter["rules"] != OPEN_RULES:
            raise ValueError("explicit open training authority required")
        admission._check_policy(registry.education)
        super().__init__(client, key, registry, **kwargs)
        self.transfer.set_ticket(self.agent)
        self.transfer.set_verifier(self._checkpoint_member)
        self.control = None
        self._profile_check = time.time() + PROFILE_LIFETIME_SECONDS // 4
        self._renewal_pending = False

    def refresh_profile(self):
        """A long-running learner may outlive its signed Holochain presence."""
        self.check_consent()
        if time.time() < self._profile_check:
            return

        def current():
            self.check_consent()
            own = coordination.profiles_by_id(self.client, [self.agent]).get(self.agent)
            if own and own["holochain_agent_pubkey"] != self.bindings[self.agent]:
                raise ValueError("unexpected keyed Holochain author")
            return own and own["expires_at_unix_seconds"] > time.time() + PROFILE_LIFETIME_SECONDS // 2

        if not current():
            if not self._renewal_pending:
                try:
                    if discovery.register(self.client, self.key) != self.agent:
                        raise ValueError("identity changed during profile renewal")
                except (TimeoutError, RuntimeError) as err:
                    if not any(w in str(err).lower() for w in ("timeout", "timed out", "unresponsive")):
                        raise
                # The zome may have committed even if the response was lost.
                self._renewal_pending = True
            wait_for("own renewed profile", current, self.timeout, interval=3)
        self._renewal_pending = False
        self._profile_check = time.time() + PROFILE_LIFETIME_SECONDS // 4

    def _checkpoint_member(self, sender, target, ticket):
        # The short inventory ticket is a lookup hint, never a bearer credential.
        if not _id(ticket):
            return False
        active = self.registry.read()["active"]
        if active["model_id"] != target:
            return False
        if coordination.profiles_by_id(self.client, [ticket]).get(ticket, {}).get("holochain_agent_pubkey") != sender:
            return False
        if ticket in self.auth.charter["eligible"]:
            return True
        policy = self.network.education
        proof = en.fetch(self.client, policy, ticket, active["generation"])
        if not proof:
            return False
        en.verify(policy, ticket, active["generation"], proof)
        return True

    def resolve(self, agents):
        """A failed batch must not lose every candidate or replay a write."""
        agents = set(agents)
        if agents <= self.bindings.keys():
            return {self.bindings[a] for a in agents}

        def lookup(batch, retries=2):
            self.check_consent()
            try:
                profiles = coordination.profiles_by_id(self.client, batch)
            except RuntimeError as err:
                reason = str(err).lower()
                if any(term in reason for term in ("token", "credential", "capability", "unauthorized",
                                                     "forbidden", "signature", "exceeded response limit")):
                    raise
                # The read-only bridge discards its session on a failed zome
                # response. Isolate a failing part of the batch on a fresh
                # session. Never split a malformed or conflicting result.
                if len(batch) > 1:
                    middle = len(batch) // 2
                    lookup(batch[:middle])
                    lookup(batch[middle:])
                    return
                if retries == 0:
                    raise
                time.sleep(2 ** (2 - retries))
                return lookup(batch, retries - 1)
            self.bindings.update({a: row["holochain_agent_pubkey"] for a, row in profiles.items()})

        def bound():
            missing = sorted(agents - self.bindings.keys())
            for start in range(0, len(missing), 16):
                lookup(missing[start:start+16])
            if agents <= self.bindings.keys():
                return {self.bindings[a] for a in agents}

        return wait_for("bound open training authors", bound, self.timeout)

    def check_consent(self):
        if self.control is not None and self.control.is_set():
            raise InterruptedError("learning stopped")

    def rows(self, *parts):
        self.refresh_profile()
        return super().rows(*parts)

    def put(self, value, *parts, cancel=None):
        super().put(value, *parts, cancel=cancel)
        # A local publication must have succeeded first. Nothing in this
        # bounded response cache has independent voting authority.
        self.transfer.remember_control(self.address(*parts), value)

    def _records(self, sources, *parts):
        rows = self.rows(*parts)
        if not self.transfer.listener:
            return rows
        seen = {author for author, _ in rows}
        address = self.address(*parts)
        for agent in sorted(set(sources) - {self.agent}):
            self.check_consent()
            peer = self.bindings[agent]
            if peer in seen:
                continue
            value = self.transfer.control_hint(self.client, peer, address)
            if value is not None:
                rows.append((peer, value))
        return rows

    def forget_page(self):
        keep = set(self.auth.charter["eligible"]) | {self.agent}
        self.bindings = {k: v for k, v in self.bindings.items() if k in keep}


def _visible(query):
    try:
        return query()
    except admission.Pending:
        return None


def _check_child(tree, layout, prefix, expected):
    tree._end(layout)
    if layout["prefix"] != prefix or expected is not None and en.digest(layout) != expected:
        raise ValueError("layout outside the certified parent prefix")


def _book(tree, proposal, layout):
    book = scheduling.restore(proposal["spec"], [])
    scheduling.check(book, tree.parent, tree.policy)
    grants, spec = proposal["grants"], book["spec"]
    if (spec["group_size"] != 3 or spec["reserve"] or spec["waiting"] or spec["batch"] != 2
            or len(book["groups"]) != 1 or set(grants) != set(book["assignments"])
            or set(grants).intersection(tree.auth.charter["eligible"])
            or set(grants).intersection(tree.policy["validators"] + tree.policy["issuers"])
            or canonical_json(layout) != canonical_json(tree.layout(book))):
        raise ValueError("invalid bounded allocation or conflicting lease holders")
    for agent, proof in grants.items():
        en.verify(tree.policy, agent, tree.parent["generation"], proof)
    return book, grants


class Allocation:
    """A signed root points to immutable proposals. Only quorum-certified paths can train."""

    def __init__(self, channel, parent):
        self.ch, self.parent = channel, parent
        self.tree = PrefixMetadata(channel.auth, parent)
        self.proposer = channel.auth.panel(parent, *plan_slot(""))[0]
        self._planning_seconds = 30
        self.ch.resolve([self.proposer])

    def _sweep(self):
        return admission.offer_pages(self.ch.client, self.parent, self.tree.policy)

    def propose(self, *, minimum=2, lead=None, page_size=3):
        if self.ch.agent != self.proposer or not 1 <= page_size <= 3 or minimum < 2:
            raise ValueError("invalid proposer or local collection settings")
        folder = self.ch.root / "proposals"
        folder.mkdir(parents=True, exist_ok=True)
        pinned = folder / (self.parent["model_id"][7:] + ".json")

        def collect():
            self.ch.refresh_profile()
            began = time.monotonic()
            # No population list or global disk spool. Complete a read-only
            # sweep before publishing bounded proposals under content keys.
            if sum(len(page) for _, page in self._sweep()) < minimum:
                return None
            # Give a growing tree time to publish, certify and prepare the
            # first observation pass. Finite tests may specify a fixed lead.
            swept = time.monotonic()
            delay = lead if lead is not None else max(self._planning_seconds, math.ceil(3 * (swept - began)))
            start = math.ceil(time.time()) + delay if lead is None else int(time.time()) + lead

            def publish(layout, **page):
                if layout["prefix"]:
                    self.ch.send(dict(layout=layout, **page), PLAN, self.parent["model_id"], en.digest(layout))
                return layout

            def leaves():
                pages = iter(self._sweep())
                first = next(pages, None)
                if first is None:
                    raise admission.Pending("capacity sweep temporarily unavailable")
                stream = books(self.parent, self.tree.policy, chain([first], pages),
                               start=start, page_size=page_size, lease_seconds=LEASE_SECONDS)
                for book, grants in stream:
                    layout = self.tree.layout(book)
                    yield layout["prefix"], publish(layout, spec=book["spec"], grants=grants)

            # A pending sweep can leave unreferenced children. It cannot
            # publish a root or change the issuer's already durable decision.
            root = fold(leaves(), lambda p, children: publish(self.tree.branch(p, list(children.values()))))
            if lead is None and time.time() >= start:
                # Only unreferenced child proposals exist. No root has been
                # signed or pinned. Rebudget from the measured work, then retry.
                self._planning_seconds = max(delay * 2, math.ceil(3 * (time.monotonic() - swept)))
                return None
            return root if root["assigned"] >= minimum else None

        if not pinned.exists():
            layout = wait_for("eligible capacity", lambda: _visible(collect), self.ch.timeout, interval=3)
            _durable_json(pinned, layout)
        layout = json.loads(pinned.read_text())
        _check_child(self.tree, layout, "", None)
        self.ch.send(dict(layout=layout), PLAN, self.parent["model_id"], "")
        return layout

    def proposal(self, prefix, expected=None):
        def read():
            return self.ch.messages(PLAN, self.parent["model_id"], expected if prefix else "",
                                    sources=(self.proposer,)).get(self.proposer)
        _, value = wait_for("proposed prefix " + prefix, read, self.ch.timeout)
        _check_child(self.tree, value["layout"], prefix, expected)
        return value

    def _vote(self, prefix, expected):
        ch, parent = self.ch, self.parent
        value = self.proposal(prefix, expected)
        layout = value["layout"]
        position = plan_slot(prefix)
        assigned = ch.agent in ch.auth.panel(parent, *position)
        if layout["children"]:
            # Issue independent sibling votes first. Only the direct parent
            # panel needs each child certificate before voting.
            children = sorted(layout["children"].items())
            for key, commitment in children:
                self._vote(key, commitment)
            if assigned:
                approved = [self._approved(k, v) for k, v in children]
                if canonical_json(self.tree.branch(prefix, approved)) != canonical_json(layout):
                    raise ValueError("inconsistent certified sibling reservations")
        else:
            book, grants = _book(self.tree, value, layout)
            if assigned:
                for agent, lease in grants.items():
                    offer = dict(lease=lease, steps=book["spec"]["capacities"][agent])
                    wait_for("signed capacity", lambda: _visible(lambda: admission.verify_offer(
                        ch.client, parent, self.tree.policy, agent, offer)), ch.timeout)
            # A checkpoint provider may serve this verified page without a
            # global profile query. Other eligible joiners use a native ticket.
            if assigned and ch.agent in ch.auth.panel(parent, "final", 0):
                ch.transfer.allow_checkpoint(ch.resolve(grants))
            ch.forget_page()
        if assigned:
            ch.decide(parent, *position, layout)
        return en.digest(layout)

    def _approved(self, prefix, expected):
        approved, _, _ = self.ch.await_certificate(self.parent, *plan_slot(prefix))
        _check_child(self.tree, approved, prefix, expected)
        return approved

    def certify(self, prefix="", expected=None):
        return self._approved(prefix, self._vote(prefix, expected))

    def mine(self):
        """A trainer reads one path and one leaf, irrespective of total population."""
        prefix, expected = "", None
        while True:
            layout, _, _ = self.ch.await_certificate(self.parent, *plan_slot(prefix))
            _check_child(self.tree, layout, prefix, expected)
            if not prefix:
                self.summary = dict(assigned=layout["assigned"], groups=layout["reserved"]["groups"])
            if not layout["children"]:
                book, grants = _book(self.tree, self.proposal(prefix, en.digest(layout)), layout)
                return (book, grants[self.ch.agent]) if self.ch.agent in grants else None
            prefix = self.ch.agent[7:8+len(prefix)]
            expected = layout["children"].get(prefix)
            if expected is None:
                return None


def _admitted(book, grants, row, sources):
    """Recover the certified subset, including explicit holes, from a matching receipt."""
    for vote in sources.values():
        receipts = vote.get("evidence")
        if not isinstance(receipts, list) or en.digest(receipts) != row["inputs"]:
            continue
        if [r["agent"] for r in receipts] != sorted(grants):
            raise ValueError("certified contributor list differs from the assignment")
        admitted = {}
        for receipt in receipts:
            a = receipt["agent"]
            if "id" in receipt:
                if (receipt["work"] != book["assignments"][a]["id"] or receipt["lease"] != grants[a]
                        or not _id(receipt["id"]) or "excluded" in receipt):
                    raise ValueError("invalid admitted receipt")
                admitted[a] = grants[a]
            elif receipt != {"agent": a, "excluded": "outside certified collection"}:
                raise ValueError("unexplained omission")
        return admitted
    raise ValueError("no matching page evidence")


def common_receipts(panel, grants, observations):
    subset = set(grants)
    for agent in panel:
        members = observations[agent][1]
        if (not isinstance(members, list) or not all(_id(a) for a in members)
                or members != sorted(set(members)) or not set(members) <= grants.keys()):
            raise ValueError("invalid collection receipt")
        subset.intersection_update(members)
    return subset


class Review:
    """Visit in canonical postorder, holding at most one group of updates per worker."""

    def __init__(self, allocation, evaluation):
        self.allocation, self.ch, self.parent = allocation, allocation.ch, allocation.parent
        self.red = Reduction(self.ch.auth, self.parent, evaluation)
        self.tree = PrefixReduction(self.red)
        self.exchange = PrefixExchange(self.ch, self.tree)
        self.folder = self.ch.root / "reductions" / self.parent["model_id"][7:]
        self.folder.mkdir(parents=True, exist_ok=True)
        self.work = self.branches = self.pages = 0

    def retire(self):
        """Drop only local, recomputable sums for an already certified parent."""
        state = self.ch.registry.checked_training_state()
        if not any(r["manifest"]["parent_model_id"] == self.parent["model_id"] for r in state["history"]):
            raise ValueError("cannot retire unfinished reductions")
        for path in self.folder.glob("*.safetensors"):
            if not path.is_symlink() and path.is_file():
                path.unlink()
        inbox = self.ch.root / "inbox" / self.parent["model_id"][7:]
        for path in inbox.glob("*/update.safetensors"):
            if not path.parent.is_symlink() and not path.is_symlink() and path.is_file():
                path.unlink()
        # Candidates are checkpoints. Protect the current and rollback runs,
        # plus the recent advertised cache, including on an interrupted retry.
        keep = self.ch.transfer.retention
        if len(state["history"]) > keep:
            old = state["history"][-keep-1]["manifest"]
            protected = {Path(v["run"]).resolve() for v in (state["active"], state["previous"]) if v}
            target = self.folder.parent / old["parent_model_id"][7:] / "candidate"
            if (not target.is_symlink() and not target.parent.is_symlink() and target.is_dir()
                    and target.resolve() not in protected):
                self.ch.transfer.served.pop(old["model_id"], None)
                shutil.rmtree(target)

    def _save(self, total, name):
        path = self.folder / (name + ".safetensors")
        stage = path.with_suffix(".tmp")
        save_file(total, str(stage))
        stage.replace(path)
        return path

    def _collect(self, book, grants):
        # Fetch only one verified page. An absent earlier worker cannot
        # consume the observation deadline for unrelated later leaves.
        ch, parent = self.ch, self.parent
        received = self.observations.receive(book, grants)
        # A boundary delivery may be timely on only one independent clock.
        # Agree on the intersection *before* locking irretractable work votes.
        # Never accept a peer's timestamp in lieu of a local observation.
        slot_id = slot(0, 0, book["spec"]["shard"])
        panel = set(ch.auth.panel(parent, *slot_id))
        ch.resolve(panel)
        at = ("open-observed-v1", parent["model_id"], book["window"])
        ch.send(sorted(received), *at)

        def observed():
            records = ch.messages(*at, sources=panel)
            return records if panel <= records.keys() else None

        observations = wait_for("independent collection receipts", observed, ch.timeout)
        subset = common_receipts(panel, grants, observations)
        outcome = self.red.work(book, 0, {a: grants[a] for a in subset}, received.__getitem__)
        # These are verified hard links into our transient download cache.
        # Keep each signed receipt, never retain a generation's raw inputs.
        for folder in received.values():
            (folder / "update.safetensors").unlink(missing_ok=True)
        ch.transfer.discard_downloads()
        return outcome

    def _release_children(self, layout, certified):
        # Both direct consumers have independently signed the aggregate. A
        # child can now leave the local serving frontier. Never evict a sibling
        # on the strength of a single remote observation or a local timeout.
        names = layout["children"] or [layout["prefix"] + "-work"]
        paths = [self.folder / (name + ".safetensors") for name in names]
        paths = [p for p in paths if not p.is_symlink() and p.is_file()]
        if not paths:
            return
        if certified is None:
            certified = self.ch.await_certificate(self.parent, *result_slot(layout))
        approved, proof, _ = certified
        self.tree.verify_metadata(layout, approved, proof)
        for path in paths:
            self.ch.transfer.retire_source(path)
            path.unlink(missing_ok=True)

    def _leaf(self, layout, selected):
        ch, parent, prefix = self.ch, self.parent, layout["prefix"]
        work = slot(0, 0, prefix)
        assigned = ch.agent in ch.auth.panel(parent, *work)
        if not assigned and not selected:
            return
        book, grants = _book(self.tree, self.allocation.proposal(prefix, en.digest(layout)), layout)
        if assigned:
            total, result, evidence = self._collect(book, grants)
            path = self._save(total, prefix+"-work")
            readers = ch.resolve(ch.auth.panel(parent, *result_slot(layout)))
            reference = ch.transfer.offer(path, readers)
            ch.decide(parent, *work, result, reference=reference, evidence=evidence)
            self.work += 1
            ch.forget_page()
            del total
        if selected:
            row, cert, sources = ch.await_certificate(parent, *work)
            self.red.verify_node(row, cert, 0, 0)
            admitted = _admitted(book, grants, row, sources)
            _, _, values = ch._fetch_sum(row, cert, sources)
            self.pages += 1
            return self.tree.page(book, admitted, row, cert, values)

    def _assigned_pages(self, prefix, expected):
        layout, _, _ = self.ch.await_certificate(self.parent, *plan_slot(prefix))
        _check_child(self.tree, layout, prefix, expected)
        if layout["children"]:
            for key, commitment in sorted(layout["children"].items()):
                yield from self._assigned_pages(key, commitment)
        elif self.ch.agent in self.ch.auth.panel(self.parent, *slot(0, 0, prefix)):
            yield _book(self.tree, self.allocation.proposal(prefix, en.digest(layout)), layout)

    def visit(self, prefix="", expected=None):
        with Observations(self.ch, self.parent) as seen:
            self.observations = seen
            seen.collect(self._assigned_pages(prefix, expected))
            return self._visit(prefix, expected)

    def _visit(self, prefix, expected):
        ch, parent = self.ch, self.parent
        layout, proof, _ = ch.await_certificate(parent, *plan_slot(prefix))
        _check_child(self.tree, layout, prefix, expected)
        position = result_slot(layout)
        selected = ch.agent in ch.auth.panel(parent, *position)
        if layout["children"]:
            for key, commitment in sorted(layout["children"].items()):
                self._visit(key, commitment)
            if selected:
                total, result = self.exchange.combine(layout, proof)
                self.branches += 1
        else:
            outcome = self._leaf(layout, selected)
            if selected:
                total, result = outcome
        certified = None
        if selected:
            ch.transfer.discard_downloads()
            path = self._save(total, prefix or "root")
            attachments = {}
            if layout["children"]:
                # Reveal up to sixteen hashes already committed by result.inputs.
                # A learner can then prove its own path without sibling tensors.
                attachments["evidence"] = self.exchange.commitments
            if not prefix:
                attachments["reference"] = ch.transfer.offer(path, ch.resolve(ch.auth.panel(parent, "final", 0)))
            ch.decide(parent, *position, result, **attachments)
            if prefix:
                certified = ch.await_certificate(parent, *position)
                approved, certificate, _ = certified
                if en.digest(result) != en.digest(approved):
                    raise ValueError("local reduction differs from certified sum")
                self.exchange.publish(layout, proof, result, certificate, path)
        self._release_children(layout, certified)
        if not prefix and ch.agent in ch.auth.panel(parent, "final", 0):
            root, certificate, sources = ch.await_certificate(parent, *position)
            self.tree.verify_metadata(layout, root, certificate)
            try:
                fetched = ch._fetch_sum(root, certificate, sources,
                                        superseded=lambda: ch.certified(parent, "final", 0))
                if fetched is None:
                    return None
                _, _, sums = fetched
            except RuntimeError:
                # The quorum may have completed before this reviewer. Follow
                # only a fully verified successor and never sign unseen bytes.
                if ch.certified(parent, "final", 0):
                    return None
                raise
            evidence = dict(layout=layout, layout_proof=proof, proof=certificate)
            target = self.folder / "candidate"
            manifest = candidate(self.red, sums, root, evidence, target)
            verify_manifest(ch.auth, parent, manifest, evidence)
            ch.transfer._advertise(target, manifest)
            ch.decide(parent, "final", 0, manifest, root_certificate=evidence)
            return target


def _capacity(parent, learner):
    """Freeze a private, device-sized offer for this parent, including retries."""
    from .learning import workload_steps
    from .resources import temperature
    measured = temperature()
    if measured is not None and measured >= learner.thermal_limit:
        learner._status("thermal", temperature_c=measured)
        raise admission.Pending("cooling before offering capacity")
    folder = learner.root / parent["model_id"][7:]
    folder.mkdir(parents=True, exist_ok=True)
    # Reserve time for independent evaluation and publication. Only the
    # resulting signed step count leaves this participant.
    return workload_steps(learner.root, folder, learner.steps, .75 * min(learner.training_timeout, LEASE_SECONDS))


def offer(ch, parent, learner):
    ch.control = learner.control
    ch.check_consent()
    policy = ch.network.education
    learner._status("enrollment")

    def get():
        ch.check_consent()
        return _visible(lambda: admission.request(ch.client, parent, policy, ch.key))

    proof = wait_for("membership quorum", get, ch.timeout, interval=3)
    ch.check_consent()
    steps = _capacity(parent, learner)
    try:
        scheduling.publish_offer(ch.client, parent, policy, ch.key, proof, steps, control=learner.control)
    except discovery.MissingTarget as exc:
        raise admission.Pending("capacity target has not propagated") from exc
    except ValueError as exc:
        if str(exc) != "discovery cell just split, recheck before publishing":
            raise
        raise admission.Pending("capacity branch changed before publication") from exc
    learner._status("collecting")


def contribute(ch, parent, learner):
    ch.check_consent()
    plan = Allocation(ch, parent)
    allocation = plan.mine()
    if not allocation:
        return {"waiting": True}
    book, proof = allocation
    task = book["assignments"][ch.agent]
    while time.time() < task["start"]:
        ch.check_consent()
        time.sleep(min(.25, max(0, task["start"] - time.time())))
    ch.check_consent()
    result = {"prefix": book["spec"]["shard"], "work": task["id"]}

    def publish(folder, signed):
        ch.submission(parent, book, proof, folder, signed, learner.control)
        result["contribution"] = signed["contribution_id"]

    summary = dict(plan.summary, prefix=book["spec"]["shard"])
    if time.time() < task["deadline"] and learner.parallel_lesson(book, proof, publish, prefix_summary=summary):
        result.update({k: learner.stats[k] for k in ("first_step_ns", "last_step_ns", "step", "assigned_source")})
    else:
        ch.check_consent()
        result["withheld"] = True
    return result


def inherit(ch, history, providers, local=None):
    def attempt():
        ch.check_consent()
        try:
            return ch.inherit(history, providers, local)
        except RuntimeError as err:
            if "no verified checkpoint provider" not in str(err):
                raise
    return wait_for("certified checkpoint", attempt, ch.timeout, interval=4)


def _receipt(ch, parent, row, manifest, learner):
    """Audit the local submission after installation. Missing evidence cannot block finality."""
    if not row or not row.get("contribution") or learner.control.is_set():
        return
    status = "unavailable"
    try:
        proof = open_receipt.collect(ch, parent, row["prefix"])
        if proof:
            status = open_receipt.verify(manifest, proof, ch.agent, row["work"], row["contribution"])
            path = learner.root / parent["model_id"][7:] / "inclusion.json"
            _durable_json(path, dict(model=manifest["model_id"], proof=proof))
    except (TimeoutError, RuntimeError, ValueError, TypeError, KeyError, OSError, RecursionError):
        # This audit makes no registry changes. Only confirmed paths may
        # display a result. A transport or retention failure leaves it unknown.
        status = "unavailable"
    row["local_receipt"] = status
    learner.stats.update(local_receipt=status, receipt_generation=manifest["generation"])


def learn(ch, learner, *, observed=lambda *args: None):
    """Follow certified parents until local Stop. No participant count or round target."""
    ch.control = learner.control
    while not ch.control.is_set():
        try:
            state = ch.registry.checked_training_state()
            parent, history = state["active"], state["history"]
            if ch.certified(parent, "final", 0):
                learner._status("awaiting_synchronization")
                catch_up(ch, learner)
                continue
            offer(ch, parent, learner)
            row = contribute(ch, parent, learner)
            record, providers = ch.finalized(parent)
            history.append(record)
            active = inherit(ch, history, providers)
            ch.transfer.finish_parent()
            prune_approved(ch, learner)
            _receipt(ch, parent, row, record["manifest"], learner)
            learner.stats.update(committee="Finalized", incorporated_total=active["education"]["count"],
                                 generation=active["generation"], received=ch.transfer.received)
            learner._status("activated")
            observed(row, active, record)
            if ch.control.is_set():
                break
            learner._status("cooldown", next_round_at=time.time() + learner.cooldown)
            until = time.monotonic() + learner.cooldown
            while not ch.control.is_set() and time.monotonic() < until:
                time.sleep(.25)
        except InterruptedError:
            if not ch.control.is_set():
                raise
        except (admission.Pending, TimeoutError):
            if not ch.control.is_set():
                learner._status("reconnecting")
                time.sleep(1)


def catch_up(ch, learner=None):
    """Reconstruct the signed prefix and pull only its most recent reachable checkpoint."""
    state = ch.registry.checked_training_state() if ch.registry.path.exists() else None
    history = list(state["history"]) if state else []
    auth, parent = ch.registry.replay(history)
    providers = []
    while True:
        ch.check_consent()
        if not ch.certified(parent, "final", 0):
            if history:
                break
            # A new device has no bootstrap weights and cannot train on V0.
        record, providers = ch.finalized(parent)
        parent = auth.accept(parent, record["manifest"], record["certificate"],
                             lambda p, m: verify_manifest(auth, p, m, record["root_certificate"]))
        history.append(record)
    if not providers:
        return state["active"]
    # Enrollment precedes the first payload pull. A sender proves its author
    # binding using its authenticated inventory request and the current lease.
    def lease():
        ch.check_consent()
        return _visible(lambda: admission.request(ch.client, parent, ch.network.education, ch.key))

    wait_for("membership before catch-up", lease, ch.timeout, interval=3)
    active = inherit(ch, history, providers)
    ch.transfer.finish_parent(keep_checkpoints=False)
    prune_approved(ch, learner)
    return active


def prune_approved(ch, learner=None):
    """Reuse the local retention rules without changing the historical registry schema."""
    state = ch.registry.checked_training_state()
    entries = [{"action": "synchronize", "model": r["manifest"], "manifest": r["manifest"]}
               for r in state["history"]]
    local = {**state, "history": entries}
    if learner is not None:
        learner._prune_rounds(local, None, None)
    ch.transfer._prune(local, state["active"]["model_id"])


def serve(ch, learner):
    """Keep the loopback dashboard responsive. Only a user action can re-enable Stop."""
    ch.control = learner.control
    while True:
        if ch.control.is_set():
            time.sleep(.5)
            continue
        try:
            if not ch.registry.path.exists():
                learner._status("awaiting_synchronization")
                catch_up(ch, learner)
            learn(ch, learner)
        except InterruptedError:
            if not ch.control.is_set():
                raise
        except (admission.Pending, TimeoutError):
            learner._status("reconnecting")
            time.sleep(2)
