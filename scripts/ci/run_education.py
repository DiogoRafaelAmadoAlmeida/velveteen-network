"""Run a real, isolated four-conductor educational acceptance drill on one host."""
from __future__ import annotations

import argparse
import json
import secrets
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.request import Request, urlopen

import torch

from run_dynamic_contributors import Node, wait, REPO_ROOT
from velveteen.dataset import load_prepared_dataset
from velveteen.education import policy_for, ALICE
from velveteen.identity import create_identity
from velveteen.learning_control import LearningControl, locked
from velveteen.server import ContributionService, LocalHTTPServer
from velveteen.synchronization import RoundPolicy, SyncPolicy

sys.path.insert(0, str(REPO_ROOT/"scripts"/"language"))
from education_material import prepare


def request(node, body=None, stop=False):
    uri = f"http://127.0.0.1:{node.web.server_port}/api/training" + ("/stop" if stop else "")
    req = Request(uri, data=json.dumps(body).encode() if body else None, headers={"Content-Type":"application/json"})
    with urlopen(req, timeout=160) as response:
        return json.load(response)


def start(node, policy, evaluation, source, port):
    root = node.path
    target = root/"policy.json"
    target.write_text(json.dumps(policy.export()))
    # Pre-verified local source keeps test traffic independent of mirror availability.
    material = root/"material"
    material.mkdir(exist_ok=True)
    if source is not None and not (material/"alice").exists():
        (material/"alice").symlink_to(source.resolve(), target_is_directory=True)
    args = [sys.executable, "-m", "velveteen", "peer", "run", *node.args, "--identity", str(node.key),
            "--active-registry", str(node.registry.path), "--sync-policy", str(target),
            "--sync-dir", str(root/"cache"), "--shared-dir", str(root/"shared"),
            "--incoming-dir", str(root/"incoming"), "--network-status-file", str(root/"network.json"),
            "--learning-root", str(root/"rounds"), "--education-cache", str(material),
            "--learning-batch-size", "2", "--learning-steps", "12", "--learning-threads", "1",
            "--learning-cooldown", "15", "--learning-storage-mib", "1536", "--poll-interval", "15"]
    for path in evaluation:
        args += ["--learning-evaluation",str(path)]
    node.service = subprocess.Popen(args, cwd=REPO_ROOT, stdout=node.log, stderr=subprocess.STDOUT,
                                    start_new_session=True)
    node.control = LearningControl(node.registry.path)
    def registered():
        if node.service.poll() is not None:
            raise RuntimeError(f"peer failed during startup: {root.name}")
        return node.control.registration.is_file() and locked(node.control.owner)
    wait("peer registration", registered, 120)
    if not hasattr(node, "web"):
        service = ContributionService(base_run=root/"empty", dataset_dir=None, identity_path=node.key,
                admin_url=node.args[1], app_url=node.args[3], token_file=node.token, role_name="velveteen",
                output_dir=root/"unused", shared_dir=root/"shared", agent_name="education test",
                steps=1,num_threads=1,model_registry=node.registry)
        node.web = LocalHTTPServer(port, None, root/"network.json",service,node.registry)
        threading.Thread(target=node.web.serve_forever,daemon=True).start()
        assert request(node)["job"]["enabled"] is False
        print("Dashboard ready", root.name, node.web.server_port, flush=True)


def stop_training(node):
    job = node.control.job()
    if job["enabled"]:
        request(node, {"job_id":job["id"]}, True)
    wait("stop acknowledgement", lambda: node.control.job()["phase"] == "stopped", 240)


def run(root, seed_run, source, port, browser):
    torch.set_num_threads(1)
    if load_prepared_dataset(source).manifest["dataset_id"] != ALICE:
        raise ValueError("use the pinned Alice split")
    root.mkdir(mode=0o700,parents=True,exist_ok=False)
    started = time.monotonic()
    network = "education-v1-" + secrets.token_hex(16)
    nodes = []
    events = []
    samples = []
    closing = threading.Event()
    def event(label):
        events.append({"at_seconds": round(time.monotonic()-started,2), "event":label})
        print(events[-1],flush=True)
    def add(name, reserved=None):
        n = Node(root/name,port+2*len(nodes),network,reserved=reserved)
        nodes.append(n)
        event(name+" enrolled")
        return n
    def monitor():
        while not closing.wait(15):
            for node in list(nodes):
                if not getattr(node,"service",None) or not hasattr(node,"control"):
                    continue
                try:
                    value = node.control.job()
                    rss = subprocess.check_output(["ps","-o","rss=","-p",str(node.service.pid)],text=True)
                    size = sum(p.stat().st_size for p in node.path.rglob("*") if p.is_file())
                    samples.append({"t":round(time.monotonic()-started), "name":node.path.name,
                                    "phase":value["phase"], "enabled":value["enabled"],
                                    "rss_mib":round(int(rss)/1024,2),"disk_mib":round(size/1048576,2)})
                    (root/"samples.json").write_text(json.dumps(samples))
                except (OSError,ValueError,AttributeError,subprocess.CalledProcessError):
                    continue
    def launch(node):
        start(node,policy,evaluation,source,port+20+nodes.index(node))
    def enable(node):
        assert request(node,{"confirm_share": True})["enabled"]
        event(node.path.name+" enabled")
    def at_generation(generation):
        def converged():
            states = [node.state(generation) for node in nodes]
            if not all(states):
                return False
            manifests = [state["history"][generation-1]["manifest"] for state in states]
            assert all(m==manifests[0] for m in manifests)
            return states[0]
        state = wait(f"all peers approved V{generation}", converged, 2400)
        event(f"all peers verified V{generation}")
        return state
    try:
        evaluation = prepare(root/"development")
        ids = [load_prepared_dataset(p).manifest["dataset_id"] for p in evaluation]
        a, b, c = [add(name) for name in ("validator-a","validator-b","contributor")]
        reserved = root/"future-agent"
        late_id = create_identity(reserved)["agent_id"]
        members = {a.agent,b.agent}
        roster = policy_for([*members,c.agent,late_id])
        for node in nodes:
            state = node.registry.initialize(seed_run,members,ids,
                    round_policy=RoundPolicy(collection_seconds=60,max_contributors=4),education_policy=roster)
        policy = SyncPolicy.from_registry(state)
        (root/"public-policy.json").write_text(json.dumps(policy.export(),indent=2))
        threading.Thread(target=monitor,daemon=True).start()
        for node in nodes:
            launch(node)
        if browser:
            print("Waiting for one browser start on", c.web.server_port,flush=True)
            wait("browser consent",lambda: c.control.job()["enabled"],1200)
            event("browser start")
        else:
            enable(c)
        enable(a)
        enable(b)
        state = at_generation(1)
        assert c.agent in state["history"][0]["manifest"]["education"]["windows"]
        state = at_generation(2)
        assert all(node.control.job()["enabled"] for node in nodes)
        parent = state["history"][1]["model"]["model_id"]
        b.stop()
        event("validator peer stopped")
        d = add("late", reserved)
        assert not d.registry.path.exists()
        launch(d)
        enable(d)
        late = wait("late synchronization",lambda: d.state(2),1500)
        assert late["active"]["model_id"] == parent and "run" not in late["history"][0]["model"]
        assert late["active"]["education"] == state["history"][1]["manifest"]["education"]
        wait("late signed submission",lambda:(d.path/"rounds"/parent[7:]/"published").exists(),1200)
        assert a.control.job()["enabled"] and c.control.job()["enabled"]
        event("late participant installed V2 and published")
        launch(b)
        assert b.control.job()["enabled"]
        event("validator peer recovered preference")
        state = at_generation(3)
        assert late_id in state["history"][2]["manifest"]["education"]["windows"]
        for node in nodes:
            stop_training(node)
        event("all stopped")
        history = [{k:e[k] for k in ("manifest","approvals")} for e in state["history"][:3]]
        policy.verify_chain(history)
        for node in nodes:
            for e in history:
                rows = node.client.list_contributions(e["manifest"]["parent_model_id"])
                for agent in roster["roster"]:
                    assert len({r["contribution"]["contribution_id"] for r in rows
                                if r["contribution"]["agent_id"]==agent}) <= 1
        report = {"policy":policy.export(),"events":events,"certificates":history,
                  "samples":samples,"contributor":c.agent,"late":d.agent,
                  "weights":{node.path.name:node.registry.read()["active"]["weight_hash"] for node in nodes},
                  "duration_seconds":time.monotonic()-started}
        assert len(set(report["weights"].values())) == 1
        (root/"acceptance.json").write_text(json.dumps(report,indent=2)+"\n")
        event("acceptance passed")
    finally:
        closing.set()
        for node in reversed(nodes):
            if hasattr(node,"web"):
                node.web.shutdown()
                node.web.server_close()
            node.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("root","seed_run","source"):
        parser.add_argument("--"+name.replace("_","-"),type=Path,required=True)
    parser.add_argument("--port",type=int,default=28640)
    parser.add_argument("--browser",action="store_true")
    args = parser.parse_args()
    run(args.root.resolve(),args.seed_run.resolve(),args.source.resolve(),args.port,args.browser)
