// Run the shipped script against a small local DOM. No browser or network required.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";

function dashboard(script = "dashboard.js") {
  const elements = new Map();
  const requests = [];
  function element() {
    return {
      value: "", children: [], get options() { return this.children; }, classList: { toggle() {}, add() {}, remove() {} },
      get textContent() { return this.children.map(node => typeof node === "string" ? node : node.textContent).join(""); },
      set textContent(text) { this.children = [String(text ?? "")]; },
      get firstElementChild() { return this.children.find(node => typeof node !== "string") ?? null; },
      get lastChild() {
        const node = this.children.at(-1);
        return typeof node === "string" ? { textContent: node } : node;
      },
      append(...nodes) {
        for (const node of nodes) if (typeof node !== "string") node.parentNode = this;
        this.children.push(...nodes);
      },
      remove() {
        if (this.parentNode) this.parentNode.children = this.parentNode.children.filter(node => node !== this);
      },
      setAttribute() {}, focus() {},
      replaceChildren(...nodes) { this.children = nodes; },
      addEventListener() {},
      querySelector(selector) {
        if (selector === ".message-content") return this.children[1];
        if (selector === ".message-bubble") return this.children[1].children[1];
        return get(selector);
      },
    };
  }
  function get(selector) {
    if (!elements.has(selector)) elements.set(selector, element());
    return elements.get(selector);
  }
  const api = vm.createContext({
    crypto, AbortController, AbortSignal, TextDecoder, setTimeout() {},
    document: { getElementById: id => get("#" + id), querySelector: get, querySelectorAll: () => [], createElement: element },
    window: { clearTimeout() {}, setTimeout() {}, setInterval() {} },
    fetch: path => { requests.push(path); return new Promise(() => {}); },
  });
  vm.runInContext(readFileSync(new URL("../src/velveteen/static/" + script, import.meta.url), "utf8"), api);
  return { api, get, requests, details: () => get("#education-details").children.map(node => node.textContent).join(" | ") };
}

test("the dashboard keeps training and chat without loading experiment snapshots", async () => {
  const html = readFileSync(new URL("../src/velveteen/static/index.html", import.meta.url), "utf8");
  assert.doesNotMatch(html, /Velveteen Learning Progress|learning-progress-title|evolution-results/);
  for (const id of ["training-button", "pilot-model", "message-input", "generation-history", "network-generation"]) {
    assert.ok(html.includes('id="' + id + '"'));
  }
  const { api, requests, get } = dashboard();
  assert.ok(requests.includes("/api/health"));
  assert.ok(!requests.includes("/api/language-progress"));
  requests.length = 0;
  api.fetch = async path => {
    requests.push(path);
    return { ok: true, json: async () => ({
      configured: true, managed: true, education: true, generation: 1, history: [],
    }) };
  };
  await api.refreshLearning();
  assert.deepEqual(requests, ["/api/learning"]);
  assert.match(get("#learning-status").textContent, /Generation 1/);
});

test("active committee assignment, sample and local proof are distinct from global training", () => {
  const { api, get, details } = dashboard();
  const stats = { protocol: 5, proof_status: "verified", generation: 1, authorized: 9, scheduled: 8,
    quorum: 3, panel_size: 4, completed_groups: 3, aggregation_level: 1, incorporated_total: 7,
    accepted: 0, group: "2", work_id: "lesson-hash", attempt: 0, step: 5, steps: 12, assigned_source: "reader" };
  const data = { configured: true, enabled: true, peer: { status: "connected", agent_id: "participant" },
    network: { status: "online", connected_nodes: 3, known_profiles: 31, sampled_peers: 6 },
    job: { id: "session", managed: true, enabled: true, worker_online: true, phase: "training",
      duration: 70, status: "running", stats } };
  api.renderContributionStatus(data);
  assert.match(details(), /2 of 6/);
  assert.match(details(), /3 of 4 approvals required/);
  assert.match(details(), /Incorporated in V1 \| 7/);
  assert.match(details(), /No verified local decisions/);
  assert.match(details(), /lesson-hash/);
  assert.match(details(), /5 \/ 12/);
  assert.match(details(), /peers unknown/);
  assert.doesNotMatch(details(), /Both validators required|Incorporated \| 0/);
  assert.equal(get("#connected-nodes").textContent, "3");
  assert.equal(get("span:first-child").textContent, "Stop training now");
  assert.equal(get("#training-button").disabled, false);
  data.job.phase = "published";
  api.renderContributionStatus(data);
  assert.match(details(), /awaiting committee decision/);
  api.renderContributionStatus({ ...data, job: { ...data.job, enabled: false, phase: "stopped", status: "cancelled" },
    network: { status: "local", connected_nodes: 1 } });
  assert.equal(get("#share-consent").checked, false);
  assert.equal(get("#training-button").disabled, true);
  assert.equal(get("#connected-nodes").textContent, "1");
  assert.match(get("#network-badge").title, /not been sampled/);
  assert.doesNotMatch(details(), /lesson-hash|awaiting committee decision/);
  assert.equal(get("span:first-child").textContent, "Train Velveteen now");
});

test("committee approval view uses verified votes and bounds its history", async () => {
  const { api, get } = dashboard();
  const data = { configured: true, managed: true, protocol: 5, generation: 25, approved_rounds: 25,
    proof_status: "verified", panel_size: 4, quorum: 3, history: [{ action: "committee", generation: 25,
      model_id: "verified", incorporated: 8, included_groups: 3, level: 1, final_votes: 3, root_votes: 2 }],
    synchronization: { status: "synchronized", duration_seconds: 2, transferred_bytes: 1048576 } };
  api.fetch = async () => ({ ok: true, json: async () => data });
  await api.refreshLearning();
  assert.match(get("#learning-status").textContent, /25 committee-approved rounds/);
  assert.match(get("#learning-status").textContent, /0.50 MiB\/s/);
  assert.match(get("#generation-history-text").textContent, /root 2 · final 3 of 4/);
  assert.match(get("#generation-history-text").textContent, /Showing the last 1 approved generations/);
  data.history[0].level = null;
  await api.refreshLearning();
  assert.match(get("#generation-history-text").textContent, /3 groups · certified prefix tree/);
  assert.doesNotMatch(get("#generation-history-text").textContent, /level null/);
  assert.equal(get("#learning-toggle").hidden, true);
  data.rolled_back = true;
  data.verified_height = 30;
  await api.refreshLearning();
  assert.match(get("#learning-status").textContent, /Local rollback · retained verified history through V30/);
  data.rolled_back = false;
  data.proof_status = "invalid";
  data.generation = null;
  data.history = [];
  await api.refreshLearning();
  assert.match(get("#learning-status").textContent, /Invalid committee proof/);
  assert.equal(get("#generation-history").hidden, true);
});

test("legacy dynamic education keeps its original approval rule", () => {
  const { api, details } = dashboard();
  api.renderTrainingDetails({ managed: true, stats: { assigned_source: "reader", incorporated: 1 } });
  assert.match(details(), /Both validators required/);
  assert.doesNotMatch(details(), /Final committee/);
});

test("the certified plan and my prefix are separate from live counts and current workload", () => {
  const { api, get, details } = dashboard();
  const stats = { protocol: 5, proof_status: "verified", generation: 3, prefix_reduction: true,
    prefix_summary: { assigned: 37, groups: 11, prefix: "0af", leaf_size: 4 },
    group: "1", authorized: 4, scheduled: 4, total_groups: 1, step: 3, steps: 8,
    work_id: "current-work", attempt: 0, local_receipt: "included", receipt_generation: 3 };
  const job = { managed: true, enabled: true, phase: "training", status: "running", duration: 12, stats };
  api.renderContributionStatus({ configured: true, enabled: true, job,
    peer: { status: "connected", agent_id: "participant" }, network: { status: "local", connected_nodes: 1 } });
  assert.match(details(), /Certified plan · assigned learners \| 37/);
  assert.match(details(), /Certified plan · groups \| 11/);
  assert.match(details(), /My identity prefix \| 0af/);
  assert.match(details(), /Learners in this leaf \| 4/);
  assert.match(details(), /Local steps \| 3 \/ 8/);
  assert.match(details(), /Training now \| This machine training · peers unknown/);
  assert.equal(get("#connected-nodes").textContent, "1");
  assert.doesNotMatch(details(), /Scheduled in that window|Groups in this window/);
  api.renderTrainingDetails({ ...job, phase: "published" });
  assert.match(details(), /Submitted · awaiting committee decision/);
  assert.match(details(), /My update \| Verified inclusion in V3/);
});

test("verified and missing receipts never turn an earlier assignment into current work", () => {
  const { api, get, details } = dashboard();
  const stats = { protocol: 5, proof_status: "verified", generation: 4, receipt_generation: 4,
    prefix_reduction: true, incorporated_total: 9, completed_groups: 3,
    prefix_summary: { assigned: 12, groups: 3, prefix: "b0", leaf_size: 5 },
    work_id: "stale-work", group: "1", steps: 9, step: 9 };
  for (const [receipt, text] of [
    ["included", "Verified inclusion in V4"],
    ["excluded", "Verified exclusion from V4"],
    ["unavailable", "No verified inclusion or exclusion"],
  ]) {
    for (const phase of ["activated", "cooldown", "stopped"]) {
      api.renderTrainingDetails({ managed: true, enabled: phase !== "stopped", phase, duration: 10,
        stats: { ...stats, local_receipt: receipt } });
      assert.ok(details().includes("My update | " + text));
      assert.match(details(), /Incorporated in V4 \| 9/);
      assert.doesNotMatch(details(), /Work ID|stale-work|Local steps|Not yet submitted|My identity prefix|Certified plan/);
      assert.doesNotMatch(get("#education-overview").textContent, /Group 1|9 \/ 9/);
    }
  }
  for (const mismatch of [{ receipt_generation: 5 }, { proof_status: "unavailable" }, { receipt_generation: 0 }]) {
    api.renderTrainingDetails({ managed: true, phase: "activated", enabled: true,
      stats: { ...stats, local_receipt: "included", ...mismatch } });
    assert.match(details(), /No verified inclusion or exclusion/);
    assert.doesNotMatch(details(), /Verified inclusion in V/);
  }
});

function trainingPanel() {
  const { api, get } = dashboard();
  const data = { configured: true, enabled: true, peer: { status: "connected", agent_id: "this-machine" } };
  const status = get("#contribution-status");
  return { api, get, data, status, show(job) {
    api.renderContributionStatus({ ...data, job: { status: "running", ...job } });
    return status.textContent;
  } };
}

test("publishing flows straight into training while the completed count, storage and Stop stay visible", async () => {
  const { api, data, get, status } = trainingPanel();
  const job = { status: "running", phase: "sharing", message: "Publishing the signed update from round 2.", rounds_shared: 1,
    storage: { used_bytes: 12582912, limit_bytes: 268435456, archived: 2,
      history_bytes: 25165824, history_limit_bytes: 536870912 } };
  const delays = [];
  api.window.setTimeout = (_, delay) => delays.push(delay);
  api.fetch = async () => ({ ok: true, json: async () => ({ ...data, job }) });
  await api.loadContributionStatus();
  assert.match(status.textContent, /^Publishing the signed update from round 2\. 1 signed update published\./);
  assert.equal(status.firstElementChild, null);
  Object.assign(job, { phase: "training", message: "Training round 3 on this machine.", rounds_shared: 2,
    aggregation: { message: "Candidate checkpoint saved for review." } });
  await api.loadContributionStatus();
  assert.match(status.textContent, /^Training round 3 on this machine\./);
  assert.match(status.textContent, /2 signed updates published\. Candidate checkpoint saved for review\./);
  assert.match(status.textContent, /Shared 12 \/ 256 MiB · history 24 \/ 512 MiB · 2 archived/);
  assert.equal(get("span:first-child").textContent, "Stop training now");
  assert.equal(get("#training-button").disabled, false);
  assert.equal(status.firstElementChild, null);
  assert.doesNotMatch(status.textContent, /interval|next training round in/i);
  assert.deepEqual(delays, [1000, 1000]);
});

test("resource pressure counts down to a recheck only, then clears on Stop", () => {
  const { show, get, status } = trainingPanel();
  const job = { phase: "resource_wait", message: "Waiting for resources.", wait_reason: "Low disk space <b>here</b>",
    interval_seconds: 40, remaining_seconds: 13, rounds_shared: 1 };
  assert.match(show(job), /Next resource check in 13s · Low disk space <b>here<\/b>/);
  assert.match(status.textContent, /1 signed update published\./);
  assert.doesNotMatch(status.textContent, /next training|40s interval/i);
  assert.equal(status.children.filter(node => typeof node !== "string").length, 1);
  assert.equal(get("#training-button").disabled, false);
  const timer = status.firstElementChild;
  assert.equal(timer.role, "timer");
  assert.match(show({ ...job, remaining_seconds: 0 }), /Next resource check in 0s/);
  assert.equal(status.firstElementChild, timer);
  assert.equal(show({ ...job, phase: "stopping", message: "Stopping local training…" }),
    "Stopping local training… 1 signed update published.");
  assert.equal(get("#training-button").disabled, true);
  assert.equal(show({ ...job, status: "cancelled", message: "Training stopped." }),
    "Training stopped. 1 signed update published.");
  assert.equal(get("span:first-child").textContent, "Train Velveteen now");
});

test("managed cooldown uses its own clock and falls back when missing or stopped", () => {
  const { show } = trainingPanel();
  const job = { managed: true, enabled: true, worker_online: true, phase: "cooldown", duration: 30,
    message: "Cooling down", remaining_seconds: 5, storage: { used_bytes: 0, limit_bytes: 1048576, retired: 1 } };
  assert.equal(show(job), "Cooldown ends in 5s");
  assert.equal(show({ ...job, remaining_seconds: 0 }), "Cooldown ends in 0s");
  assert.equal(show({ ...job, remaining_seconds: undefined }), "Cooling down");
  assert.equal(show({ ...job, phase: "training", message: "Training locally" }), "Training locally");
  assert.equal(show({ ...job, status: "cancelled", enabled: false }),
    "Training stopped. Select the consent box to start or resume.");
});

test("older or malformed job fields keep the original message and never invent a wait", () => {
  const { show } = trainingPanel();
  const job = { phase: "resource_wait", message: "Low disk space.", rounds_shared: 0 };
  for (const remaining_seconds of [undefined, null, -1, 1.25, "5", Infinity]) {
    assert.equal(show({ ...job, remaining_seconds, storage: { used_bytes: -2, limit_bytes: 0 } }),
      "Low disk space. 0 signed updates published.");
  }
  assert.equal(show({ phase: "between_rounds", message: "Local update passed evaluation.",
    remaining_seconds: 40, interval_seconds: 39.9, rounds_shared: 1 }),
    "Local update passed evaluation. 1 signed update published.");
  assert.equal(show({ ...job, phase: "training", message: "Training round 1.", remaining_seconds: 4,
    storage: { used_bytes: 0, limit_bytes: 1048576, retired: 0 } }),
    "Training round 1. 0 signed updates published. Shared 0 / 1 MiB.");
});

test("Stop wins over a delayed countdown poll from the previous session", async () => {
  const { api, status, show } = trainingPanel();
  const job = { id: "original", status: "running", phase: "resource_wait", remaining_seconds: 18,
    wait_reason: "Low storage for local learning", rounds_shared: 4 };
  assert.match(show(job), /Next resource check in 18s · Low storage/);
  let deliver;
  const late = new Promise(resolve => { deliver = resolve; });
  api.fetch = async (url, options) => {
    if (url === "/api/training") return late;
    assert.equal(url, "/api/training/stop");
    assert.equal(JSON.parse(options.body).job_id, job.id);
    return { ok: true, json: async () => ({ ...job, phase: "stopping", message: "Stopping local training…" }) };
  };
  const poll = api.loadContributionStatus();
  await api.changeTraining();
  deliver({ ok: true, json: async () => ({ job }) });
  await poll;
  assert.equal(status.textContent, "Stopping local training… 4 signed updates published.");
  assert.equal(status.firstElementChild, null);
});

function chatPanel() {
  const { api, get } = dashboard();
  get("#temperature-setting").value = "0.8";
  get("#response-length-setting").value = "64";
  const calls = [];
  api.fetch = async (path, request) => {
    calls.push({ path, accept: request.headers.Accept, body: JSON.parse(request.body) });
    return api.next(request, path);
  };
  return { api, get, calls, status: () => get("#request-status").textContent };
}

const legacyError = { error: { code: "streaming_unavailable", message: "Unavailable" } };
const jsonReply = (body, status = 200) => new Response(JSON.stringify(body), { status });
const streamReply = text => new Response("event: token\ndata: " + JSON.stringify({ text }) +
  "\n\nevent: done\ndata: {\"seed\":2,\"tokens_per_second\":4}\n\n");

test("only legacy streaming rejection retries the same chat as JSON, then streaming still works", async () => {
  const { api, get, calls, status } = chatPanel();
  api.next = request => request.headers.Accept === "text/event-stream"
    ? jsonReply(legacyError, 409) : jsonReply({ reply: "Olá!", seed: 1, context_tokens: 4, context_length: 64 });
  await api.sendMessage("Hello");
  assert.deepEqual(calls.map(c => [c.path, c.accept]), [
    ["/api/chat", "text/event-stream"], ["/api/chat", "application/json"],
  ]);
  assert.deepEqual(calls[0].body, calls[1].body);
  assert.match(status(), /Generated locally · seed 1 · used 4\/64/);
  assert.match(get("#messages").textContent, /Olá!$/);
  api.next = () => streamReply("Café");
  await api.sendMessage("Again");
  assert.equal(calls.length, 3);
  assert.equal(calls[2].accept, "text/event-stream");
  assert.deepEqual(calls[2].body.history, [{ role: "user", content: "Hello" }, { role: "assistant", content: "Olá!" }]);
  assert.match(get("#messages").textContent, /Café$/);
  for (const row of get("#messages").children.filter(node => node.className === "message-row assistant")) {
    const content = row.querySelector(".message-content");
    assert.deepEqual(content.children.map(node => node.className), ["message-meta", "message-bubble"]);
  }
  assert.match(status(), /4\.0 tokens\/s/);
});

test("no retry on other errors, incomplete streams, empty replies or a second legacy rejection", async () => {
  for (const responses of [
    [jsonReply(legacyError, 400)], [jsonReply({ error: { code: "duplicate_request_id" } }, 409)],
    [jsonReply(legacyError, 409), jsonReply(legacyError, 409)],
    [jsonReply(legacyError, 409), jsonReply({ reply: " " })], [streamReply("")], [new Response("")],
  ]) {
    const { api, get, calls } = chatPanel();
    api.next = () => streamReply("First");
    await api.sendMessage("Success");
    const previous = get("#messages").children[1];
    api.next = () => responses[calls.length - 2];
    await api.sendMessage("Try again");
    assert.equal(calls.length, responses.length + 1);
    assert.equal(get("#message-input").value, "Try again");
    assert.equal(get("#char-count").textContent, "9 / 2000");
    assert.equal(get("#messages").children[1], previous);
    assert.equal(get("#messages").children.length, 2);
    api.next = () => streamReply("Working");
    await api.sendMessage("Next");
    assert.deepEqual(calls.at(-1).body.history, [{ role: "user", content: "Success" }, { role: "assistant", content: "First" }]);
  }
});

test("Stop during the streaming request suppresses a late JSON fallback", async () => {
  const { api, get, calls, status } = chatPanel();
  let resolve;
  api.next = (_, path) => path === "/api/chat/stop" ? jsonReply({ status: "stopping" }, 202)
    : new Promise(done => { resolve = done; });
  const pending = api.sendMessage("Wait");
  await api.stopGeneration();
  resolve(jsonReply(legacyError, 409));
  await pending;
  assert.deepEqual(calls.map(c => c.path), ["/api/chat", "/api/chat/stop"]);
  assert.equal(calls[1].body.request_id, calls[0].body.request_id);
  assert.equal(get("#message-input").value, "Wait");
  assert.match(status(), /stopped/i);
});

test("Stop during a legacy JSON request aborts the local wait without claiming remote cancellation", async () => {
  const { api, get, calls, status } = chatPanel();
  let ready;
  const started = new Promise(done => { ready = done; });
  api.next = request => request.headers.Accept === "text/event-stream" ? jsonReply(legacyError, 409)
    : new Promise((_, reject) => {
        request.signal.addEventListener("abort", () => reject(request.signal.reason));
        ready();
      });
  const pending = api.sendMessage("Legacy");
  await started;
  await api.stopGeneration();
  await pending;
  assert.equal(calls.length, 2);
  assert.equal(get("#message-input").value, "Legacy");
  assert.match(status(), /may finish locally/);
  assert.equal(get("#stop-generation").hidden, true);
});

test("late Stop belongs to the old request and a split UTF-8 token survives", async () => {
  const { api, get, status } = chatPanel();
  let deliverStop, deliverNext, nextSignal;
  api.next = (_, path) => path === "/api/chat/stop" ? new Promise(done => { deliverStop = done; })
    : new Response('event: done\ndata: {"cancelled":true}\n\n');
  const first = api.sendMessage("Old");
  const stop = api.stopGeneration();
  await first;
  assert.equal(get("#message-input").value, "Old");
  api.next = request => {
    nextSignal = request.signal;
    return new Promise(done => { deliverNext = done; });
  };
  const second = api.sendMessage("New");
  deliverStop(jsonReply({ error: { code: "generation_not_active" } }, 404));
  await stop;
  assert.equal(nextSignal.aborted, false);
  const bytes = new TextEncoder().encode('event: token\ndata: {"text":"Olá"}\n\nevent: done\ndata: {}\n\n');
  const cut = bytes.indexOf(0xc3) + 1;
  deliverNext(new Response(new ReadableStream({ start(controller) {
    controller.enqueue(bytes.slice(0, cut));
    controller.enqueue(bytes.slice(cut));
    controller.close();
  } })));
  await second;
  assert.match(status(), /Generated locally/);
  assert.match(get("#messages").textContent, /Olá/);
});

test("long local conversations trim oldest pairs without losing displayed messages", async () => {
  const { api, get, calls } = chatPanel();
  api.next = () => streamReply("reply");
  for (let i = 1; i <= 5; i++) await api.sendMessage(String(i).repeat(1900));
  const history = calls.at(-1).body.history;
  assert.deepEqual(history.map(turn => turn.role), ["user", "assistant", "user", "assistant", "user", "assistant"]);
  assert.equal(history[0].content, "2".repeat(1900));
  assert.equal(get("#messages").children.length, 10);
});

function pilotHealth(status, generation) {
  const pilot = { status, generation, model_id: "model-" + generation, checkpoint_id: "checkpoint-" + generation };
  return { pilot, generation, network_model_id: pilot.model_id, checkpoint_id: pilot.checkpoint_id, step: 17,
    network: { status: "local", connected_nodes: 1 }, model: { context_length: 128, parameters: 1000 } };
}

test("sharing shows signed published progress separately from the local checkpoint, even before training", async () => {
  const { api, get } = dashboard();
  api.window.location = { port: "8000" };
  const row = get("#network-generation");
  const poll = async (local, network, status = "evolving") => {
    api.fetch = async () => jsonReply({ ...pilotHealth(status, local),
      network: { status: "online", connected_nodes: 2, ...network } });
    await api.loadHealth();
  };
  await poll(0, { network_generation: 156 });
  assert.equal(row.hidden, false);
  assert.equal(row.textContent, "Network generation 156");
  assert.equal(get("#model-step").textContent, "Local generation 0 · step 17");
  assert.match(get("#pilot-model").textContent, /^Seed model/);
  await poll(3, { network_generation: 157 });
  assert.equal(row.textContent, "Network generation 157");
  assert.equal(get("#pilot-model").textContent, "Generation 3 · Verified on this computer");
  await poll(4, { network_generation: 0, connected_nodes: 1 });
  assert.equal(row.textContent, "Network generation 0");
  assert.equal(get("#model-step").textContent, "Local generation 4 · step 17");
  for (const bad of [{ status: "offline" }, { status: "stale" }, { status: "incompatible" }, { connected_nodes: 0 },
    ...[undefined, null, true, "7", -1, 0.5, 2 ** 53].map(network_generation => ({ network_generation }))]) {
    await poll(4, { network_generation: 157, ...bad });
    assert.equal(row.hidden, true);
    assert.equal(row.textContent, "");
  }
  await poll(4, { network_generation: 157 }, "approved");
  assert.equal(row.hidden, true);
  await poll(4, { network_generation: 157 });
  api.fetch = async () => jsonReply({}, 503);
  await api.loadHealth();
  assert.equal(row.hidden, true);
  await poll(4, { network_generation: 157 });
  api.renderContributionStatus({ evolution: true, sharing: false, peer: { status: "local" } });
  assert.equal(row.hidden, true);
  await poll(4, { network_generation: 157 });
  assert.equal(row.hidden, true);
});

test("online chat tracks signed network history independently of the selected model and individual replies", async () => {
  const html = readFileSync(new URL("../src/velveteen/static/parallel.html", import.meta.url), "utf8");
  assert.match(html, /Network generation<\/dt><dd id="generation"/);
  assert.match(html, /Local generation <span id="chat-generation"/);
  const { api, get, requests } = dashboard("parallel.js");
  assert.deepEqual(requests, ["/api/pool"]);
  const data = { job: { status: "idle" }, agent: "me", peers: 1, readers: 0, connected: true,
    synced: true, model: { generation: 0, assigned_bytes: {}, placements: [] }, network_generation: 0 };
  api.fetch = async () => jsonReply(data);
  await api.refresh();
  assert.equal(get("#generation").textContent, "0");
  assert.equal(get("#chat-generation").textContent, "0");
  assert.match(get("#generation-note").textContent, /Solo.*Looking for peers/);
  Object.assign(data, { peers: 2, synced: false });
  await api.refresh();
  assert.equal(get("#generation").textContent, "0");
  assert.match(get("#generation-note").textContent, /Peers found.*verifies signed training history/);
  data.network_generation = 156;
  await api.refresh();
  assert.equal(get("#generation").textContent, "156");
  assert.equal(get("#chat-generation").textContent, "0");
  assert.match(get("#generation-note").textContent, /latest verified generation/);
  api.message("Velveteen", "sample", { generation: 0, network_generation: 156, peers: 2, revision: "seed" });
  assert.match(get("#chat").textContent, /Fallback while generation 156 is unavailable/);
  data.model.generation = 156;
  data.synced = true;
  await api.refresh();
  assert.equal(get("#chat-generation").textContent, "156");
  assert.match(get("#chat").textContent, /Generation 0 · Revision seed/);
  Object.assign(data, { peers: 1, connected: false });
  await api.refresh();
  assert.equal(get("#generation").textContent, "156");
  assert.match(get("#generation-note").textContent, /Offline/);
  api.fetch = async () => jsonReply({}, 503);
  await api.refresh();
  assert.match(get("#generation-note").textContent, /last known/);
  for (const network_generation of [undefined, null, true, -1, "157", 155, 156.5, 2 ** 53]) {
    api.fetch = async () => jsonReply({ ...data, network_generation });
    await api.refresh();
    assert.equal(get("#generation").textContent, "—");
    assert.equal(get("#chat-generation").textContent, "156");
  }
});

const GiB = 1024 ** 3;
async function sharedLimits(extra = {}) {
  const { api, get } = dashboard("parallel.js");
  const data = { job: { status: "idle" }, agent: "me", peers: 1, readers: 0, connected: true,
    synced: true, model: { generation: 152, assigned_bytes: {}, placements: [] }, network_generation: 152,
    budget: 4 * GiB, resident: 5154560, storage: 3 * GiB, storage_limit: 8 * GiB,
    memory_choices_mib: [2048, 4096, 6144, 8192, 10240, 12288, 14336, 16384], memory_max_mib: 16384,
    storage_choices_gib: [1, 2, 4, 8, 16, 32, 64, 128, 256], storage_max_gib: 256,
    reclaimed_bytes: 0, reclaimed_shards: 0, storage_blocked: false, ...extra };
  const posts = [];
  api.fetch = async (path, request) => {
    if (path === "/api/pool") return jsonReply(data);
    const body = JSON.parse(request.body);
    posts.push([path, body]);
    if (path === "/api/pool/storage") data.storage_limit = body.storage_gib * GiB;
    if (path === "/api/pool/memory") data.budget = body.memory_mib * 1024 ** 2;
    return jsonReply(data);
  };
  await api.refresh();
  function choose(id, value) {
    get(id).value = String(value);
    get(id).onchange();
  }
  const submit = id => get(id).onsubmit({ preventDefault() {} });
  return { api, get, data, choose, submit, posts };
}

test("Catch-up distinguishes delayed verification from a declined update and full agreement", async () => {
  const peer = { generation: 135, selected: false, reader: false, seen: true, catching_up: true };
  const { get, api, data } = await sharedLimits({ peers: 3, synced: false, catching_up: 1,
    reader_activity: { attempts: 8, peer_blocks: 12, peers: [
      { generation: 152, selected: true, reader: true, attempts: 3 }, peer] } });
  assert.equal(get("#connection").textContent, "Online · Catch-up");
  assert.match(get("#route").textContent, /2 computers have the current revision. 1 is on an earlier revision/);
  assert.match(get("#peer-attempts").textContent, /generation 135 · catching up in the background/);
  for (const [status, message] of [["checking", /fetching and checking/], ["retry", /retrying transfer/],
    ["storage", /waiting for disk space/], ["declined", /kept its model after a learning check failed/]]) {
    peer.catchup_status = status;
    await api.refresh();
    assert.match(get("#peer-attempts").textContent, message);
  }
  data.catching_up = 0;
  peer.catching_up = false;
  await api.refresh();
  assert.equal(get("#connection").textContent, "Synchronizing…");
  assert.doesNotMatch(get("#peer-attempts").textContent, /failed/);
  data.synced = peer.selected = true;
  peer.generation = 152;
  await api.refresh();
  assert.equal(get("#connection").textContent, "Online");
  assert.doesNotMatch(get("#route").textContent, /earlier revision/);
});

function sampleHealth() {
  const active = { attempts: 200, accepted: 80, seconds: 900, gain: .0003, per_hour: .0012, per_thousand: .0015 };
  return { revision: "selected", generation: 152, loss: 3.86, series: [3.88, 3.87, 3.86],
    retention: [{ subject: "Science", passed: true, loss: 3.16, baseline: 3.18 }],
    active, completed: [], plateau: { status: "collecting", consecutive: 0, required: 3, threshold: .0005, window: 1000 } };
}

test("Network retention tracks changing peer limits independently of this computer’s scores", async () => {
  const html = readFileSync(new URL("../src/velveteen/static/parallel.html", import.meta.url), "utf8");
  assert.match(html, /Network retention <span id="retention-status"/);
  assert.match(html, /signed model revision.*names of subjects.*Subject scores and limits stay here/);
  const { get, api, data, posts } = await sharedLimits({ peers: 3, synced: false, catching_up: 1 });
  const health = data.learning_health = sampleHealth();
  data.model.revision = health.revision;
  await api.refresh();
  assert.equal(get("#network-retention").hidden, true);
  const limits = data.network_retention = { state: "waiting", revision: 135, peers: 1, estimated: false, subjects: [] };
  await api.refresh();
  assert.equal(get("#network-retention").hidden, false);
  assert.match(get("#retention-detail").textContent, /unavailable for 1 other computer at generation 135/);
  Object.assign(limits, { state: "recovering", estimated: true, pending: 1, subjects: ["Mathematics", "Science"] });
  await api.refresh();
  assert.match(get("#retention-detail").textContent, /lower loss in Mathematics and Science/);
  assert.match(get("#retention-note").textContent, /Estimated limits.*generation 135.*independently/);
  assert.match(get("#retention-note").textContent, /pending for 1 additional computer\./);
  assert.equal(get("#health-retained").textContent, "1 / 1");
  assert.equal(get("#health-checks").textContent, "Science3.1800003.160000Lower");
  Object.assign(limits, { state: "protected", peers: 2, pending: 0, estimated: false, revision: 0, subjects: [] });
  await api.refresh();
  assert.match(get("#retention-detail").textContent, /meets the shared subject limits/);
  assert.match(get("#retention-note").textContent, /Confirmed limits for 2 other computers.*generation 0/);
  assert.doesNotMatch(get("#retention-note").textContent, /pending/);
  assert.doesNotMatch(get("#retention-detail").textContent, /Mathematics/);
  data.network_retention = null;
  await api.refresh();
  assert.equal(get("#network-retention").hidden, true);
  assert.deepEqual(posts, []);
});

test("A reported refusal without measured limits can guide practice only", async () => {
  const { get, api, data, posts } = await sharedLimits({ peers: 4, synced: false, catching_up: 3 });
  const health = data.learning_health = sampleHealth();
  data.model.revision = health.revision;
  data.network_retention = { state: "guidance", peers: 3, revision: 135, subjects: ["Science"] };
  await api.refresh();
  assert.equal(get("#network-retention").hidden, false);
  assert.equal(get("#retention-status").textContent, "Optional practice");
  assert.match(get("#retention-detail").textContent, /mixed study enabled.*Science extra practice/);
  assert.match(get("#retention-note").textContent, /No verified network limits.*3 other computers.*Local checks always apply/);
  data.network_retention = { state: "protected", peers: 1, revision: 138, subjects: [], pending: 2, estimated: false };
  await api.refresh();
  assert.match(get("#retention-note").textContent, /Confirmed limits for 1 other computer.*pending for 2 additional computers/);
  assert.deepEqual(posts, []);
});

test("A locally declined update explains failed checks without attributing them to the selected weights", async () => {
  const { get, api, data, posts } = await sharedLimits({ peers: 2, synced: false, network_generation: 10350 });
  const health = data.learning_health = sampleHealth();
  data.model.revision = health.revision;
  data.network_retention = { state: "declined", revision: 10350, peers: 1, estimated: false, subjects: ["Science"] };
  await api.refresh();
  assert.match(get("#retention-status").textContent, /declined here/);
  assert.match(get("#retention-detail").textContent, /generation 10,350 failed local checks in Science/);
  assert.match(get("#retention-note").textContent, /later updates automatically/);
  assert.match(get("#generation-note").textContent, /Network retention in Learning Health/);
  assert.match(get("#route").textContent, /last verified model/);
  assert.equal(get("#health-retained").textContent, "1 / 1");
  data.network_retention.subjects = [];
  await api.refresh();
  assert.match(get("#retention-detail").textContent, /failed a local learning check/);
  assert.doesNotMatch(get("#retention-detail").textContent, /Science/);
  delete data.network_retention;
  await api.refresh();
  assert.equal(get("#network-retention").hidden, true);
  assert.doesNotMatch(get("#generation-note").textContent, /declined/);
  assert.deepEqual(posts, []);
});

test("Network activity can update without advancing the selected revision or changing local rates", async () => {
  const { get, api, data, posts } = await sharedLimits();
  const health = data.learning_health = sampleHealth();
  data.model.revision = health.revision;
  health.network = { readers: 2, attempts: 1200, accepted: 500, seconds: 7200, per_hour: .025,
    per_thousand: .01, legacy: 1, unsaved: false };
  await api.refresh();
  assert.equal(get("#health-network").hidden, false);
  assert.equal(get("#network-updates").textContent, "152 verified updates");
  assert.match(get("#network-sample").textContent, /2 readers/);
  assert.equal(get("#network-accepted").textContent, "500 / 1,200");
  assert.equal(get("#network-time").textContent, "2.00 h");
  assert.equal(get("#network-rate").textContent, "0.025000");
  assert.match(get("#network-coverage").textContent, /1 connected computer/);
  Object.assign(health.network, { legacy: 0, attempts: 1201, unsaved: true });
  await api.refresh();
  assert.equal(get("#network-accepted").textContent, "500 / 1,201");
  assert.equal(get("#network-coverage").hidden, true);
  assert.equal(get("#health-accepted").textContent, "40.0%");
  assert.equal(get("#health-unsaved").hidden, false);
  assert.deepEqual(posts, []);
});

test("Learning Health renders the selected revision, rates and subject scores without a training action", async () => {
  const { get, api, data, posts } = await sharedLimits();
  assert.equal(get("#health").hidden, true);
  const health = data.learning_health = sampleHealth();
  data.model.revision = health.revision;
  await api.refresh();
  assert.equal(get("#health").hidden, false);
  assert.equal(get("#health-accepted").textContent, "40.0%");
  assert.equal(get("#health-rate").textContent, "0.001200");
  assert.equal(get("#health-efficiency").textContent, "0.001500");
  assert.equal(get("#health-retained").textContent, "1 / 1");
  assert.match(get("#health-checks").textContent, /Science3.1800003.160000Lower/);
  assert.match(get("#health-estimate").textContent, /At or above.*0\.0005.*estimate/);
  assert.match(get("#health-gain").textContent, /0\.000300/);
  assert.doesNotMatch(get("#health-gain").textContent, /Target met/);
  assert.match(get("#health-range").textContent, /150–152/);
  assert.equal(get("#health-chart").hidden, false);
  assert.equal(get("#health-status").textContent, "Gathering data");
  assert.match(get("#health-plateau").textContent, /200 of 1,000/);
  assert.equal(get("#health-progress").value, 200);
  data.model.revision = "other";
  await api.refresh();
  assert.equal(get("#health").hidden, true);
  data.model.revision = health.revision;
  await api.refresh();
  assert.equal(get("#health").hidden, false);
  api.fetch = async () => jsonReply({}, 503);
  await api.refresh();
  assert.equal(get("#health").hidden, true);
  assert.deepEqual(posts, []);
});

test("cold start, partial data, stalled training and recovery give distinct guidance", async () => {
  const { get, data, api, posts } = await sharedLimits();
  const health = data.learning_health = sampleHealth();
  data.model.revision = health.revision;
  const full = { ...health.active, attempts: 1000 };
  Object.assign(health, { series: [], loss: null, retention: null,
    active: { accepted: 0, attempts: 0, seconds: 0, per_hour: null, per_thousand: null } });
  await api.refresh();
  assert.equal(get("#health-chart").hidden, true);
  assert.equal(get("#health-loss").textContent, "—");
  assert.equal(get("#health-hour").textContent, "—");
  assert.equal(get("#health-retained").textContent, "Off");
  assert.equal(get("#health-subjects").hidden, true);
  health.retention = [];
  health.unsaved = true;
  health.completed = [full, full, full];
  Object.assign(health.plateau, { status: "possible_plateau", consecutive: 3 });
  await api.refresh();
  assert.equal(get("#health-unsaved").hidden, false);
  assert.equal(get("#health-retained").textContent, "Pending");
  assert.equal(get("#health-hour").textContent, "0.001200");
  assert.equal(get("#health-history").children.length, 3);
  assert.equal(get("#health-status").textContent, "Possible plateau");
  assert.match(get("#health-reason").textContent, /measurements can be saved/);
  health.unsaved = false;
  health.retention = [{ subject: "Science", passed: true, loss: 3.180005, baseline: 3.18 }];
  await api.refresh();
  assert.match(get("#health-checks").textContent, /Stable/);
  assert.match(get("#health-advice").textContent, /Automatic test due/);
  assert.match(get("#health-reason").textContent, /on copies/);
  health.plateau.status = "recovering";
  await api.refresh();
  assert.match(get("#health-advice").textContent, /current size/);
  health.retention = [{ subject: "Science", baseline: 3.18, loss: 3.19, passed: false }];
  await api.refresh();
  assert.equal(get("#health-retained").textContent, "0 / 1");
  assert.match(get("#health-checks").textContent, /Review/);
  assert.equal(get("#health-status").textContent, "Check retention");
  assert.match(get("#health-advice").textContent, /retention first/);
  assert.deepEqual(posts, []);
});

test("expansion advice uses actual gain, even near a rounded target or early in a period", async () => {
  const { get, api, data, posts } = await sharedLimits();
  const h = data.learning_health = sampleHealth();
  data.model.revision = h.revision;
  Object.assign(h.active, { gain: .0004999, attempts: 999, per_thousand: .0004999 / .999 });
  await api.refresh();
  assert.equal(get("#health-status").textContent, "Gathering data");
  assert.match(get("#health-estimate").textContent, /At or above/);
  assert.match(get("#health-gain").textContent, /< 0\.0005/);
  assert.doesNotMatch(get("#health-gain").textContent, /Target met/);

  Object.assign(h.active, { gain: .0005, attempts: 596, per_thousand: .0005 / .596 });
  await api.refresh();
  assert.equal(get("#health-status").textContent, "Target reached");
  assert.match(get("#health-advice").textContent, /current size/);
  assert.match(get("#health-gain").textContent, /Target met/);
  assert.match(get("#health-plateau").textContent, /596 of 1,000/);

  h.completed.push({ ...h.active, attempts: 1000, per_thousand: .0005 });
  h.active = { attempts: 0, accepted: 0, gain: 0, seconds: 0, per_hour: null, per_thousand: null };
  h.plateau.status = "improving";
  await api.refresh();
  assert.equal(get("#health-status").textContent, "No plateau");
  assert.match(get("#health-gain").textContent, /Last full period.*Target met/);
  assert.match(get("#health-estimate").textContent, /last full period/);
  assert.equal(get("#health-progress").value, 0);
  assert.deepEqual(posts, []);
});

test("low efficiency warns without recommending growth on one slow period or missing checks", async () => {
  const { get, api, data, posts } = await sharedLimits();
  const h = data.learning_health = sampleHealth();
  data.model.revision = h.revision;
  Object.assign(h.active, { gain: 0, accepted: 0, per_hour: 0, per_thousand: 0 });
  Object.assign(h.plateau, { threshold: .001, status: "slow", required: 4, consecutive: 1 });
  h.completed = [{ ...h.active, attempts: 1000 }];
  await api.refresh();
  assert.match(get("#health-rule").textContent, /0\.001.*4 full periods/);
  assert.match(get("#health-estimate").textContent, /Below.*0\.001/);
  assert.match(get("#health-reason").textContent, /learning rate/);
  assert.match(get("#health-advice").textContent, /current size/);
  h.retention = null;
  h.completed = Array(4).fill(h.completed[0]);
  Object.assign(h.plateau, { status: "possible_plateau", consecutive: 4 });
  await api.refresh();
  assert.equal(get("#health-retained").textContent, "Off");
  assert.match(get("#health-reason").textContent, /check retention in all seven subjects/);
  assert.deepEqual(posts, []);
});

test("adaptive reading distinguishes practice from coverage and shows efficiency for each material", async () => {
  const { get, api, data, posts } = await sharedLimits();
  const h = data.learning_health = sampleHealth();
  data.model.revision = h.revision;
  const meter = { attempts: 6, accepted: 2, gain: .00002, per_hour: .00045 };
  h.reading = { interval: 16, fresh: 48, modes: { fresh: meter, retry: meter, review: meter },
    last: { name: "Science", mode: "review", context: 128, width: 64, accepted: false },
    sources: [{ ...meter, name: "Science" }, { ...meter, name: "A verified book" }] };
  Object.assign(data.job, { status: "running", progress: { status: "training" },
    practice: { mode: "retry", title: "Test passage", lr: .0000125 } });
  await api.refresh();
  assert.equal(get("#adaptive-reading").hidden, false);
  assert.match(get("#adaptive-context").textContent, /128 tokens/);
  assert.match(get("#adaptive-last").textContent, /Spaced review.*Science.*Previous weights/);
  assert.match(get("#adaptive-sources").textContent, /Science.*0.000450.*A verified book/);
  assert.match(get("#adaptive-modes").textContent, /First pass.*Retry.*Spaced review/);
  assert.match(get("#reader").textContent, /Retry.*Test passage.*0.0000125/);
  assert.equal(get("#reading").hidden, true);
  assert.deepEqual(posts, []);
});

test("automatic layer checks show progress, outcomes and cooldown without a browser training request", async () => {
  const { get, api, data, posts } = await sharedLimits();
  const h = data.learning_health = sampleHealth();
  data.model.revision = h.revision;
  data.job.status = "running";
  Object.assign(h.plateau, { status: "possible_plateau", consecutive: 3 });
  h.trial = { generation: 152, layers: 4, status: "testing", remaining: 0 };
  await api.refresh();
  assert.match(get("#health-status").textContent, /Testing a layer/);
  assert.match(get("#trial-title").textContent, /4 vs 5 layers/);
  assert.match(get("#progress").textContent, /private copies/);
  assert.equal(get("#trial-scores").hidden, true);
  Object.assign(h.trial, { status: "retention", attempts: 8, control_gain: .0001, larger_gain: .0002,
    control_seconds: 12, larger_seconds: 14, control_accepted: 3, larger_accepted: 4, remaining: 2999 });
  await api.refresh();
  assert.match(get("#trial-result").textContent, /subject score got worse/);
  assert.match(get("#trial-scores").textContent, /0.000100.*12.00.*3 accepted.*0.000200.*14.00.*4 accepted/);
  assert.match(get("#trial-retry").textContent, /2,999/);
  assert.match(get("#health-advice").textContent, /current size/);
  Object.assign(h.trial, { status: "added", remaining: 0 });
  Object.assign(h.plateau, { status: "collecting", consecutive: 0 });
  await api.refresh();
  assert.match(get("#trial-result").textContent, /unchanged starting predictions/);
  assert.equal(get("#trial-retry").hidden, true);
  h.trial = null;
  await api.refresh();
  assert.equal(get("#layer-trial").hidden, true);
  assert.deepEqual(posts, []);
});

test("the optional subject mix requires Train and books alone retain the original consent", async () => {
  const html = readFileSync(new URL("../src/velveteen/static/parallel.html", import.meta.url), "utf8");
  const consent = html.split('<dialog id="consent"')[1].split("</dialog>")[0];
  assert.match(consent, /<input type="checkbox" id="mixed-curriculum"[^>]+ checked> Include six other subjects/);
  for (const phrase of ["Project Gutenberg", "IP address", "Holochain", "No private chats", "bundled lessons",
                         "mathematics", "science", "programming", "languages", "dialogue and reasoning",
                         "contemporary knowledge", "worked examples", "dated facts with sources"]) {
    assert.ok(consent.includes(phrase));
  }
  const { get, posts, api, data } = await sharedLimits();
  const dialog = get("#consent");
  dialog.showModal = () => {};
  get("#mixed-curriculum").checked = true;
  get("#train").onclick();
  dialog.returnValue = "cancel";
  await dialog.onclose();
  assert.deepEqual(posts, []);
  for (const checked of [true, false]) {
    get("#train").onclick();
    assert.equal(dialog.returnValue, "");
    get("#mixed-curriculum").checked = checked;
    dialog.returnValue = "yes";
    await dialog.onclose();
  }
  get("#train").onclick();
  data.job = { status: "running" };
  await api.refresh();
  dialog.returnValue = "yes";
  await dialog.onclose();
  assert.deepEqual(posts, [
    ["/api/training", { confirm_train: true, confirm_internet: true, mixed_curriculum: true }],
    ["/api/training", { confirm_train: true, confirm_internet: true }],
  ]);
});

test("peer computation and verified generation never advance a local unit", async () => {
  const { get, api, data } = await sharedLimits({ job: { status: "running", mixed_curriculum: true,
    study: { title: "Mathematics", unit: 1, position: 0, total: 1024, attempted: 0, accepted: 0, lr: .001 },
    progress: { status: "catchup", behind: 2, remaining: 24 } }, reader_activity: { attempts: 0, peer_blocks: 19,
      peers: [{ selected: false, generation: 151, reader: true, attempts: 3, seen: true }] } });
  assert.match(get("#local-attempts").textContent, /0 completed lessons.*19 backward/);
  assert.match(get("#peer-attempts").textContent, /151.*newer history seen.*3 completed lessons/);
  assert.match(get("#progress").textContent, /2 updates behind.*24 seconds/);
  data.network_generation++;
  data.reader_activity.peer_blocks++;
  data.job.progress = { status: "catchup", behind: 1, remaining: 1 };
  await api.refresh();
  assert.match(get("#progress").textContent, /1 update behind.*1 second\./);
  assert.equal(get("#book-progress").value, 0);
  assert.match(get("#local-attempts").textContent, /20 backward/);
  data.job.progress = { status: "catchup" };
  await api.refresh();
  assert.equal(get("#progress").textContent, "Waiting for a peer to catch up.");
});

test("subject progress survives evaluation without inheriting the last book or confusing totals", async () => {
  const { get, api, data, posts } = await sharedLimits();
  const job = data.job = { status: "running", mixed_curriculum: true, reader: { title: "Previous book" },
    reading: { position: 1024, total: 2048, attempted: 16, accepted: 5, lr: 0.0002, last_accepted: true },
    study: { subject: "mathematics", title: "Mathematics", unit: 7, position: 64, total: 552,
      attempted: 1, accepted: 0, attempts: 1200, total_accepted: 103, lr: 0.0005, last_accepted: false },
    progress: { status: "training", title: "Full lesson should stay out of the status" } };
  await api.refresh();
  assert.equal(get("#mixed-mode").hidden, false);
  assert.equal(get("#progress").textContent, "Training on a bundled lesson…");
  for (const progress of [{ status: "evaluating", phase: "after", window: 4, windows: 25 }, { status: "storage" }]) {
    job.progress = progress;
    await api.refresh();
    assert.equal(get("#reader").textContent, "Mathematics · Unit 7");
    assert.equal(get("#reading").hidden, false);
    assert.equal(get("#book-heading").hidden, true);
    assert.equal(get("#unit-heading").hidden, false);
    assert.equal(get("#book-tokens").textContent, "64 of 552 tokens");
    assert.equal(get("#book-progress").value, 64);
    assert.equal(get("#book-progress").max, 552);
    assert.equal(get("#accepted-heading").textContent, "Accepted in unit");
    assert.equal(get("#book-updates").textContent, "0 of 1 attempt");
    assert.equal(get("#subject-total").hidden, false);
    assert.equal(get("#subject-updates").textContent, "103 of 1,200 attempts");
    assert.equal(get("#book-rate").textContent, "0.0005");
    assert.equal(get("#book-result").textContent, "Rejected");
    assert.equal(get("#stop").disabled, false);
  }
  job.study.total_accepted = 1200; // Cannot have accepted every attempt after a rejection.
  await api.refresh();
  assert.equal(get("#subject-total").hidden, true);
  assert.equal(get("#subject-updates").textContent, "");
  job.study.position = 553;
  await api.refresh();
  assert.equal(get("#reading").hidden, true);
  assert.doesNotMatch(get("#reader").textContent, /Previous book/);
  job.study = null;
  job.progress = { status: "training" };
  await api.refresh();
  assert.equal(get("#reader").textContent, "Verified book · Previous book");
  assert.equal(get("#mixed-mode").hidden, false);
  assert.equal(get("#book-heading").hidden, false);
  assert.equal(get("#unit-heading").hidden, true);
  assert.equal(get("#book-tokens").textContent, "1,024 of 2,048 tokens");
  assert.equal(get("#book-rate").textContent, "0.0002");
  assert.equal(get("#accepted-heading").textContent, "Accepted updates");
  assert.equal(get("#book-updates").textContent, "5 of 16 attempts");
  assert.equal(get("#subject-total").hidden, true);
  assert.equal(get("#book-result").textContent, "Accepted");
  assert.equal(get("#progress").textContent, "Training on the next passage…");
  assert.deepEqual(posts, []);
});

test("the reader can start on a subject and stop before its first accepted update", async () => {
  const { get, api, data } = await sharedLimits({ job: { status: "running", mixed_curriculum: true,
    study: { subject: "languages", title: "Languages", unit: 1, position: 0, total: 1754,
      attempted: 0, accepted: 0, attempts: 0, total_accepted: 0, lr: 0.001 },
    progress: { status: "training" } } });
  assert.equal(get("#reader").textContent, "Languages · Unit 1");
  assert.equal(get("#book-tokens").textContent, "0 of 1,754 tokens");
  assert.equal(get("#last-decision").hidden, true);
  assert.equal(get("#subject-updates").textContent, "0 of 0 attempts");
  data.job.status = "cancelled";
  await api.refresh();
  assert.equal(get("#mixed-mode").hidden, true);
  assert.equal(get("#reader").textContent, "Last subject · Languages · Unit 1");
  assert.equal(get("#train").disabled, false);
});

test("book coverage keeps advancing when the shared model rejects an update", async () => {
  const html = readFileSync(new URL("../src/velveteen/static/parallel.html", import.meta.url), "utf8");
  assert.match(html, /<label for="book-progress">Book progress<\/label>/);
  assert.match(html, /<progress id="book-progress"[^>]+aria-describedby="book-tokens"/);
  const { get, api, data, posts } = await sharedLimits();
  assert.equal(get("#reading").hidden, true);
  const job = data.job = { status: "running", reader: { key: "pg-book-42", title: "Test book" },
    reading: { position: 0, total: 1027, attempted: 0, accepted: 0, lr: 0.001 },
    progress: { status: "training", title: "Test book" } };
  await api.refresh();
  assert.equal(get("#reading").hidden, false);
  assert.equal(get("#reader").textContent, "Verified book · Test book");
  assert.equal(get("#book-tokens").textContent, "0 of 1,027 tokens");
  assert.equal(get("#last-decision").hidden, true);
  assert.equal(get("#book-progress").value, 0);
  assert.equal(get("#book-progress").max, 1027);
  assert.equal(get("#book-rate").textContent, "0.001");
  Object.assign(job.reading, { position: 64, attempted: 1, last_accepted: false, lr: 0.00005 });
  // The next poll can land after the "completed" status has already disappeared.
  job.progress = { status: "evaluating", phase: "before", window: 10, windows: 474 };
  await api.refresh();
  assert.equal(get("#book-updates").textContent, "0 of 1 attempt");
  assert.equal(get("#book-result").textContent, "Rejected");
  assert.equal(get("#last-decision").hidden, false);
  assert.equal(get("#book-progress").value, 64);
  assert.equal(get("#book-rate").textContent, "0.00005");
  assert.equal(get("#chat-generation").textContent, "152");
  assert.match(get("#progress").textContent, /held-out text before.*10 of 474/);
  job.progress = { status: "evaluating", phase: "during book review", window: 1, windows: 25 };
  await api.refresh();
  assert.equal(get("#progress").textContent, "Reviewing the book’s held-out passages · 1 of 25");
  assert.equal(get("#book-progress").value, 64);
  job.progress = { status: "storage" };
  await api.refresh();
  assert.equal(get("#book-result").textContent, "Rejected");
  assert.match(get("#progress").textContent, /Waiting for space/);
  assert.equal(get("#stop").disabled, false);
  Object.assign(job.reading, { position: 1027, attempted: 17, accepted: 2, last_accepted: true });
  job.progress = { status: "discovering", title: "Looking for the next book" };
  await api.refresh();
  assert.equal(get("#reader").textContent, "Last book · Test book");
  assert.equal(get("#book-tokens").textContent, "1,027 of 1,027 tokens");
  assert.equal(get("#book-progress").value, 1027);
  assert.equal(get("#book-updates").textContent, "2 of 17 attempts");
  assert.equal(get("#book-result").textContent, "Accepted");
  Object.assign(job, { reader: { key: "pg-book-47", title: "Another book" },
    reading: { position: 0, total: 900, attempted: 0, accepted: 0, lr: 0.002 },
    progress: { status: "training", title: "Another book" } });
  await api.refresh();
  assert.equal(get("#reader").textContent, "Verified book · Another book");
  assert.equal(get("#last-decision").hidden, true);
  assert.equal(get("#book-result").textContent, "");
  job.status = "cancelled";
  await api.refresh();
  assert.equal(get("#reading").hidden, false);
  assert.equal(get("#reader").textContent, "Last book · Another book");
  assert.equal(get("#stop").hidden, true);
  assert.equal(get("#train").disabled, false);
  assert.deepEqual(posts, []);
});

test("legacy and incomplete reader reports never invent book progress", async () => {
  const { get, api, data } = await sharedLimits({ job: { status: "running",
    reader: { key: "pg-book-42", title: "Test book" }, progress: { status: "training", title: "Test book" } } });
  assert.equal(get("#reading").hidden, true);
  assert.equal(get("#progress").textContent, "Learning from Test book");
  for (const invalid of [{ position: 11 }, { total: 0 }, { accepted: 4 }, { attempted: -2 }, { lr: null }]) {
    data.job.reading = { position: 8, total: 10, attempted: 2, accepted: 1, lr: 0.001, ...invalid };
    await api.refresh();
    assert.equal(get("#reading").hidden, true);
    assert.equal(get("#stop").disabled, false);
  }
});

test("Enter sends one prompt through the form and Shift+Enter leaves line breaks to the textarea", async () => {
  const { get, posts, submit } = await sharedLimits();
  const input = get("#prompt");
  let pending;
  get("#composer").requestSubmit = button => {
    assert.equal(button, get("#send"));
    pending = submit("#composer");
  };
  function key(overrides = {}) {
    let prevented = false;
    input.onkeydown({ key: "Enter", preventDefault() { prevented = true; }, ...overrides });
    return prevented;
  }
  assert.ok(key());
  assert.equal(pending, undefined);
  input.value = "First line";
  input.oninput();
  for (const props of [{ shiftKey: true }, { isComposing: true }, { keyCode: 229 },
                       { key: "a" }, { defaultPrevented: true }]) assert.equal(key(props), false);
  assert.ok(key({ repeat: true }));
  assert.equal(pending, undefined);
  input.value += "\nSecond line";
  input.oninput();
  assert.ok(key());
  assert.ok(key());
  await pending;
  assert.deepEqual(posts, [["/api/chat", { prompt: "First line\nSecond line", max_new_tokens: 16 }]]);
  assert.equal(input.value, "");
  assert.ok(get("#send").disabled);
});

test("weight RAM and disk settings remain independent during polling and after applying one limit", async () => {
  const { api, get, data, choose, submit, posts } = await sharedLimits();
  assert.equal(get("#resident").textContent, "4.9 MiB of 4 GiB");
  assert.equal(get("#storage").textContent, "3 GiB of 8 GiB");
  assert.equal(get("#ram-meter").value, data.resident / data.budget);
  assert.equal(get("#disk-meter").value, 3 / 8);
  assert.equal(get("#memory").value, "4096");
  assert.deepEqual(get("#memory").options.map(o => o.textContent),
    ["2 GiB", "4 GiB", "6 GiB", "8 GiB", "10 GiB", "12 GiB", "14 GiB", "16 GiB"]);
  assert.equal(get("#disk").value, "8");
  assert.deepEqual(get("#disk").options.map(o => Number(o.value)), [1, 2, 4, 8, 16, 32, 64, 128, 256]);
  assert.deepEqual(get("#disk").options.filter(o => o.disabled).map(o => o.value), ["1", "2"]);
  choose("#memory", 6144);
  choose("#disk", 4);
  await api.refresh();
  assert.equal(get("#apply").disabled, false);
  assert.equal(get("#apply-disk").disabled, false);
  await submit("#allowance");
  assert.equal(get("#resident").textContent, "4.9 MiB of 6 GiB");
  assert.equal(get("#disk").value, "4");
  assert.equal(get("#storage").textContent, "3 GiB of 8 GiB");
  await submit("#disk-allowance");
  assert.equal(get("#storage").textContent, "3 GiB of 4 GiB");
  assert.equal(get("#memory").value, "6144");
  assert.equal(get("#apply-disk").disabled, true);
  assert.equal(get("#apply").disabled, true);
  assert.deepEqual(posts, [["/api/pool/memory", { memory_mib: 6144 }], ["/api/pool/storage", { storage_gib: 4 }]]);
});

test("each computer offers its full detected maxima without rounding or fixed desktop caps", async () => {
  const { get, choose, submit, posts } = await sharedLimits({
    memory_choices_mib: [64, 4096, 8192, 16384, 31719], memory_max_mib: 31719,
    storage_choices_gib: [1, 8, 256, 512, 719], storage_max_gib: 719,
    storage: 256 * GiB, storage_limit: 256 * GiB, storage_blocked: true,
  });
  assert.equal(get("#review-disk").hidden, false);
  assert.equal(get("#memory").options.at(-1).textContent, "31719 MiB");
  assert.equal(get("#disk").options.at(-1).textContent, "719 GiB");
  assert.match(get("#memory-maximum").textContent, /31719 MiB/);
  assert.match(get("#disk-maximum").textContent, /719 GiB/);
  choose("#memory", 31719);
  choose("#disk", 719);
  await submit("#allowance");
  await submit("#disk-allowance");
  assert.deepEqual(posts, [["/api/pool/memory", { memory_mib: 31719 }], ["/api/pool/storage", { storage_gib: 719 }]]);
  assert.equal(get("#resident").textContent, "4.9 MiB of 31719 MiB");
  assert.equal(get("#storage").textContent, "256 GiB of 719 GiB");
  assert.equal(get("#review-disk").hidden, true);
});

test("a smaller or undetected maximum keeps saved settings visible without applying replacements", async () => {
  const { api, get, data, choose, submit, posts } = await sharedLimits({
    memory_choices_mib: [64, 512, 1024], memory_max_mib: 1535, storage_choices_gib: [1, 2, 4], storage_max_gib: 5,
    storage_blocked: true,
  });
  assert.deepEqual(get("#memory").options.map(o => Number(o.value)), [64, 512, 1024, 1535, 4096]);
  assert.deepEqual(get("#disk").options.map(o => Number(o.value)), [1, 2, 4, 5, 8]);
  for (const [id, saved] of [["memory", "4096"], ["disk", "8"]]) {
    assert.equal(get("#" + id).value, saved);
    assert.equal(get("#" + id).options.at(-1).disabled, true);
    assert.match(get("#" + id + "-maximum").textContent, /saved limit is higher/);
  }
  assert.equal(get("#review-disk").hidden, true);
  choose("#memory", 1535);
  choose("#disk", 5);
  Object.assign(data, { memory_choices_mib: [], memory_max_mib: 0, storage_choices_gib: [], storage_max_gib: 0 });
  await api.refresh();
  assert.equal(get("#disk").value, "8");
  assert.equal(get("#memory").value, "4096");
  assert.match(get("#disk-maximum").textContent, /unavailable/);
  assert.match(get("#memory-maximum").textContent, /unavailable/);
  await submit("#allowance");
  await submit("#disk-allowance");
  assert.deepEqual(posts, []);
});

test("a poll leaves the native menu intact but never submits a choice above the latest maximum", async () => {
  const { api, get, data, choose, submit, posts } = await sharedLimits({ storage_max_gib: 617 });
  const disk = get("#disk");
  const original = disk.options;
  await api.refresh();
  assert.equal(disk.options, original);
  api.document.activeElement = disk;
  choose("#disk", 617);
  data.storage_max_gib = 621;
  await api.refresh();
  assert.equal(disk.options, original);
  assert.equal(disk.value, "617");
  assert.equal(get("#apply-disk").disabled, false);
  api.document.activeElement = null;
  disk.onblur();
  assert.equal(disk.options.at(-1).value, "621");
  assert.ok(disk.options.some(o => o.value === "617"));
  assert.equal(disk.value, "617");
  api.document.activeElement = disk;
  data.storage_max_gib = 287;
  await api.refresh();
  assert.equal(disk.value, "617");
  assert.equal(get("#apply-disk").disabled, true);
  await submit("#disk-allowance");
  assert.deepEqual(posts, []);
  api.document.activeElement = null;
  disk.onblur();
  assert.equal(disk.value, "8");
  assert.equal(disk.options.at(-1).value, "287");
});

test("solo cleanup is automatic, disclosed before training and counted separately", async () => {
  const html = readFileSync(new URL("../src/velveteen/static/parallel.html", import.meta.url), "utf8");
  const consent = html.split('<dialog id="consent"')[1].split("</dialog>")[0];
  assert.match(consent, /automatically removes superseded shared and solo weights after verifying the new model/);
  assert.match(consent, /can’t restore those versions/);
  assert.doesNotMatch(html, /change-retention|retention-consent|retention-state/);
  const { get, api, data, posts } = await sharedLimits({
    reclaimed_history_bytes: 0, reclaimed_history_shards: 0, reclaimed_bytes: GiB, reclaimed_shards: 4 });
  assert.equal(get("#history-usage").hidden, false);
  assert.equal(get("#history-reclaimed").textContent, "0 B · 0 shards");
  Object.assign(data, { reclaimed_history_bytes: 2 * GiB, reclaimed_history_shards: 1 });
  await api.refresh();
  assert.equal(get("#reclaimed").textContent, "1 GiB · 4 shards");
  assert.equal(get("#history-reclaimed").textContent, "2 GiB · 1 shard");
  assert.deepEqual(posts, []);
});

test("older readers without solo cleanup counters hide the savings row", async () => {
  const { get } = await sharedLimits();
  assert.equal(get("#history-usage").hidden, true);
  assert.equal(get("#cleanup-usage").hidden, true);
  assert.equal(get("#cleanup-warning").hidden, true);
});

test("current-only cleanup reports freed storage, progress and deferrals", async () => {
  const { get, api, data, posts } = await sharedLimits({
    cleanup_bytes: GiB, cleanup_shards: 25, cleanup_deferred: true });
  assert.equal(get("#cleanup-usage").hidden, false);
  assert.equal(get("#cleanup-saved").textContent, "1 GiB · 25 shards");
  assert.equal(get("#cleanup-warning").hidden, false);
  data.cleanup_deferred = false;
  data.cleanup_running = true;
  await api.refresh();
  assert.equal(get("#cleanup-warning").hidden, true);
  assert.equal(get("#cleanup-running").hidden, false);
  assert.deepEqual(posts, []);
});

test("a full shard store lets a running reader increase its limit and Stop stays available", async () => {
  const { api, get, data, choose, submit, posts } = await sharedLimits({
    job: { status: "running", progress: { status: "storage" } }, storage: 8 * GiB - 59392,
    storage_blocked: true, warning: "Waiting for a peer.", reclaimed_bytes: 2 * GiB, reclaimed_shards: 17,
  });
  assert.equal(get("#disk-warning").hidden, false);
  assert.match(get("#disk-message").textContent, /Raise the disk limit/);
  assert.match(get("#progress").textContent, /Waiting for space/);
  assert.equal(get("#warning").textContent, data.warning);
  assert.equal(get("#reclaimed").textContent, "2 GiB · 17 shards");
  assert.equal(get("#memory").disabled, true);
  assert.equal(get("#disk").disabled, false);
  assert.equal(get("#stop").disabled, false);
  choose("#disk", 16);
  const applying = submit("#disk-allowance");
  assert.equal(get("#stop").disabled, false);
  assert.equal(get("#apply-disk").disabled, true);
  await applying;
  assert.deepEqual(posts, [["/api/pool/storage", { storage_gib: 16 }]]);
  assert.equal(get("#storage").textContent, "8 GiB of 16 GiB");
  assert.equal(get("#memory").value, "4096");
  data.storage_blocked = false;
  data.job.progress = { status: "training", title: "Test" };
  await api.refresh();
  assert.equal(get("#disk-warning").hidden, true);
  assert.equal(get("#train").hidden, true);
  assert.equal(get("#stop").disabled, false);
});

test("new usage or active training cancels an unsafe pending decrease without sending it", async () => {
  const { api, get, data, choose, submit, posts } = await sharedLimits();
  for (const change of [{ storage: 4 * GiB + 1 }, { storage: 3 * GiB, job: { status: "running" } }]) {
    choose("#disk", 4);
    Object.assign(data, change);
    await api.refresh();
    assert.equal(get("#disk").value, "8");
    assert.equal(get("#apply-disk").disabled, true);
    assert.equal(get("#disk").options.find(o => o.value === "4").disabled, true);
    await submit("#disk-allowance");
    assert.deepEqual(posts, []);
  }
  Object.assign(data, { storage_limit: 256 * GiB, storage_blocked: true });
  await api.refresh();
  assert.equal(get("#review-disk").hidden, true);
  assert.match(get("#disk-message").textContent, /maximum disk limit/);
});

test("a rejected disk setting retains the old totals and leaves the proposed limit available for retry", async () => {
  const { api, get, choose, submit } = await sharedLimits();
  const fetch = api.fetch;
  api.fetch = async (path, request) => path === "/api/pool/storage" ?
    jsonReply({ error: { message: "Disk setting could not be saved." } }, 409) : fetch(path, request);
  choose("#disk", 32);
  await submit("#disk-allowance");
  assert.equal(get("#warning").textContent, "Disk setting could not be saved.");
  assert.equal(get("#disk").value, "32");
  assert.equal(get("#storage").textContent, "3 GiB of 8 GiB");
  assert.equal(get("#apply-disk").disabled, false);
  api.fetch = async () => jsonReply({}, 503);
  await api.refresh();
  assert.equal(get("#disk").disabled, true);
  assert.equal(get("#apply-disk").disabled, true);
});

test("local learning stays opt-in when alone or disconnected and shows the latest local selection", async () => {
  for (const sharing of [false, true]) {
    const { api, get } = dashboard();
    const data = { evolution: true, configured: true, sharing, enabled: true,
      peer: { status: sharing ? "unavailable" : "local" }, job: { status: "idle" } };
    api.renderContributionStatus(data);
    assert.equal(get(".join-action-row").hidden, !sharing);
    assert.equal(get("#training-button").disabled, true);
    assert.match(get(".share-consent span").textContent, sharing ? /Holochain/ : /Nothing is shared/);
    get("#share-consent").checked = true;
    api.updateTrainingButton();
    assert.equal(get("#training-button").disabled, false);
    const sent = [];
    api.fetch = async (path, opts) => {
      sent.push([path, JSON.parse(opts.body)]);
      return jsonReply({ id: "local", status: sent.length === 1 ? "running" : "cancelled" });
    };
    await api.changeTraining();
    await api.changeTraining();
    assert.deepEqual(sent, [["/api/training", sharing ? { confirm_share: true } : { confirm_train: true }],
                            ["/api/training/stop", { job_id: "local" }]]);
    assert.equal(get("#share-consent").checked, false);
    api.fetch = async () => jsonReply({ ...data, managed: true, generation: 2,
      history: [{ generation: 2, action: "merge", before: [4.5], after: [4.4], model_id: "combined" }] });
    await api.refreshLearning();
    assert.match(get("#generation-history-text").textContent, /Peer model combined locally/);
    assert.match(get("#learning-status").textContent, /4.5000 → 4.4000/);
  }
});

const readerMode = {
  evolution: true, internet_education: true, configured: true, enabled: true, sharing: false,
  peer: { status: "local" }, job: { status: "idle" },
};

test("the next round keeps the last evaluation and publication result visible without a routine wait", () => {
  const { api, get } = dashboard();
  const status = get("#contribution-status");
  const result = "Local update passed evaluation. Could not publish this update. Local learning continues.";
  const show = job => api.renderContributionStatus({ ...readerMode, sharing: true,
    peer: { status: "connected", agent_id: "me" },
    job: { status: "running", rounds_shared: 2, last_round: result, ...job } });
  show({ phase: "reading", message: "Verifying each book before use." });
  assert.equal(status.textContent, "Verifying each book before use. 2 updates shared. Last round · " + result);
  assert.equal(status.firstElementChild, null);
  show({ phase: "reader_wait", message: "Mirror unavailable.", remaining_seconds: 7 });
  assert.equal(status.textContent, "Retrying in 7s · Mirror unavailable. · 2 updates shared. Last round · " + result);
  show({ phase: "training", message: "Learning from the current local model." });
  assert.equal(status.textContent, "Learning from the current local model. 2 updates shared. Last round · " + result);
  assert.equal(status.firstElementChild, null);
  assert.equal(get("#training-button").disabled, false);
  show({ phase: "stopping", message: "Stopping local training…" });
  assert.equal(status.textContent, "Stopping local training… 2 updates shared.");
  assert.equal(get("#training-button").disabled, true);
});

test("book downloads require an informed start, with distinct local and Holochain consent", async () => {
  for (const sharing of [false, true]) {
    const { api, get } = dashboard();
    const sent = [];
    api.fetch = async (path, opts) => {
      sent.push([path, JSON.parse(opts.body)]);
      return jsonReply(sent.length === 1
        ? { id: "session", status: "running", phase: "reading", reader: { status: "downloading" } }
        : { id: "session", status: "cancelled", message: "Training stopped." });
    };
    api.renderContributionStatus({ ...readerMode, sharing, peer: { status: sharing ? "unavailable" : "local" } });
    const description = get(".contribution-heading h2 + p").textContent;
    assert.match(description, /CPU.*verified.*Alice.*McGuffey.*Aesop/);
    assert.match(description, /gutenberg\.pglaf\.org.*IP address.*which books.*when/);
    assert.match(description, /chats stay private/);
    assert.match(get(".share-consent span").textContent, /Check the mirror each session.*Download approved books/);
    assert.match(get(".share-consent span").textContent, sharing ? /Holochain.*reveal training data/ : /Peer sharing stays off/);
    if (!sharing) assert.equal(get("#peer-state").textContent, "Peer sharing off");
    assert.equal(get("#reader-progress").hidden, true);
    assert.equal(get("#training-button").disabled, true);
    await api.changeTraining();
    get("#share-consent").checked = true;
    api.updateTrainingButton();
    assert.deepEqual(sent, []);
    await api.changeTraining();
    assert.equal(get("span:first-child").textContent, "Stop training now");
    assert.equal(get("#training-button").disabled, false);
    assert.equal(get("#reader-progress").hidden, false);
    await api.changeTraining();
    assert.deepEqual(sent, [
      ["/api/training", sharing ? { confirm_share: true, confirm_internet: true }
        : { confirm_train: true, confirm_internet: true }],
      ["/api/training/stop", { job_id: "session" }],
    ]);
    assert.equal(get("#share-consent").checked, false);
    assert.equal(get("#reader-progress").hidden, true);
  }
});

const discoveryMode = { ...readerMode, book_discovery: true };

test("the storage selector keeps an idle choice across polls and locks it while training", async () => {
  const { api, get } = dashboard();
  const mode = { ...discoveryMode, storage_gib: 2 };
  api.renderContributionStatus(mode);
  assert.equal(get("#storage-control").hidden, false);
  assert.equal(get("#storage-gib").value, "2");
  get("#storage-gib").value = "4";
  api.renderContributionStatus(mode);
  let sent;
  api.fetch = async (path, opts) => {
    sent = JSON.parse(opts.body);
    return jsonReply({ id: "discovery", status: "running" });
  };
  get("#share-consent").checked = true;
  api.updateTrainingButton();
  await api.changeTraining();
  assert.equal(sent.storage_gib, 4);
  api.renderContributionStatus({ ...mode, storage_gib: 4, job: { status: "running" } });
  assert.equal(get("#storage-gib").disabled, true);
  api.renderContributionStatus(readerMode);
  assert.equal(get("#storage-control").hidden, true);
});

test("discovering new books requires explicit consent in both local and sharing mode", async () => {
  for (const sharing of [false, true]) {
    const { api, get } = dashboard();
    const sent = [];
    api.fetch = async (path, opts) => {
      sent.push([path, JSON.parse(opts.body)]);
      return jsonReply({ id: "discovery", status: sent.length === 1 ? "running" : "cancelled" });
    };
    api.renderContributionStatus({ ...discoveryMode, sharing });
    const description = get(".contribution-heading h2 + p").textContent;
    assert.match(description, /metadata locally.*U\.S\. public domain.*local rights/);
    assert.match(description, /PGLAF.*Project Gutenberg.*gutenberg\.pglaf\.org.*IP address.*which books.*when/);
    assert.match(description, /chats stay private.*never used for training/);
    const consent = get(".share-consent span").textContent;
    assert.match(consent, /new English books over HTTPS.*CPU until I stop.*verified cached books during outages/);
    assert.match(consent, sharing ? /Holochain.*reveal training data/ : /Peer sharing stays off/);
    await api.changeTraining();
    assert.deepEqual(sent, []);
    get("#share-consent").checked = true;
    api.updateTrainingButton();
    await api.changeTraining();
    await api.changeTraining();
    assert.deepEqual(sent, [
      ["/api/training", { [sharing ? "confirm_share" : "confirm_train"]: true,
        confirm_internet: true, confirm_discovery: true }],
      ["/api/training/stop", { job_id: "discovery" }],
    ]);
    assert.equal(get("#share-consent").checked, false);
  }
});

test("the local dashboard has no separate expert panel, navigation or counters", () => {
  for (const file of ["index.html", "dashboard.css", "dashboard.js"]) {
    const source = readFileSync(new URL("../src/velveteen/static/" + file, import.meta.url), "utf8");
    assert.doesNotMatch(source, /Mixture of Experts|expert-(status|slots|count|label|detail|summary)|renderExperts/i);
  }
});

test("training and storing model components still require fresh consent", async () => {
  for (const sharing of [false, true]) {
    const { api, get } = dashboard();
    const sent = [];
    api.fetch = async (path, opts) => {
      sent.push([path, JSON.parse(opts.body)]);
      return jsonReply({ id: "expert", status: sent.length === 1 ? "running" : "cancelled" });
    };
    const previous = { ...discoveryMode, sharing };
    const experts = { active: 3, local: 2, peers: 1, capacity: 8, top_k: 2, damaged: false };
    api.renderContributionStatus(previous);
    get("#share-consent").checked = true;
    api.renderContributionStatus({ ...previous, experts });
    assert.equal(get("#share-consent").checked, false);
    const consent = get(".share-consent span").textContent;
    assert.doesNotMatch(consent, /expert/i);
    assert.match(consent, /Train and save specialized model components on this computer/);
    assert.match(consent, sharing
      ? /signed updates and model components through Holochain.*keep and serve copies.*reveal training data/
      : /Peer sharing stays off/);
    await api.changeTraining();
    assert.deepEqual(sent, []);
    get("#share-consent").checked = true;
    api.updateTrainingButton();
    await api.changeTraining();
    await api.changeTraining();
    assert.deepEqual(sent, [
      ["/api/training", { [sharing ? "confirm_share" : "confirm_train"]: true,
        confirm_internet: true, confirm_discovery: true, confirm_experts: true }],
      ["/api/training/stop", { job_id: "expert" }],
    ]);
    get("#share-consent").checked = true;
    api.renderContributionStatus(previous);
    assert.equal(get("#share-consent").checked, false);
    assert.doesNotMatch(get(".share-consent span").textContent, /model components/);
  }
});

test("only explicit internet discovery enables the new choice, and switching resets consent", () => {
  const { api, get } = dashboard();
  for (const other of [readerMode, { ...readerMode, book_discovery: "true" },
    { ...discoveryMode, internet_education: false }]) {
    api.renderContributionStatus(other);
    assert.doesNotMatch(get(".share-consent span").textContent, /new English books/);
    for (const mode of [discoveryMode, other]) {
      get("#share-consent").checked = true;
      api.updateTrainingButton();
      assert.equal(get("#training-button").disabled, false);
      api.renderContributionStatus(mode);
      assert.equal(get("#share-consent").checked, false);
      assert.equal(get("#training-button").disabled, true);
    }
  }
});

test("a previous tick never authorizes newly enabled downloads or peer exchange", () => {
  const { api, get } = dashboard();
  for (const internet_education of [false, "true", undefined]) {
    api.renderContributionStatus({ ...readerMode, internet_education });
    assert.doesNotMatch(get(".share-consent span").textContent, /Download/);
    get("#share-consent").checked = true;
    api.updateTrainingButton();
    assert.equal(get("#training-button").disabled, false);
    api.renderContributionStatus(readerMode);
    assert.equal(get("#share-consent").checked, false);
    assert.equal(get("#training-button").disabled, true);
  }
  get("#share-consent").checked = true;
  api.renderContributionStatus({ ...readerMode, sharing: true });
  assert.equal(get("#share-consent").checked, false);
  assert.equal(get("#training-button").disabled, true);
});

test("reading progress follows the current book, verified cache, retries and invalid sources", () => {
  const { api, get } = dashboard();
  const show = (reader, job = {}) => api.renderContributionStatus({ ...readerMode,
    job: { status: "running", phase: "reading", reader, ...job } });
  const alice = { title: "Alice", round: 7, completed: 6, available: 0, total: 3 };
  const progress = get("#reader-progress");
  const title = get("#reader-title");
  const detail = get("#reader-detail");
  const warning = get("#reader-warning");
  for (const [status, text] of [["checking", "Verifying book"], ["downloading", "Downloading"],
    ["downloaded", "Verified download"]]) {
    show({ ...alice, status });
    assert.equal(progress.hidden, false);
    assert.equal(title.textContent, "Round 7 · Alice");
    assert.ok(detail.textContent.startsWith(text));
    assert.match(detail.textContent, /0 of 3 books verified this session · 6 rounds completed/);
  }
  const next = { title: "McGuffey", round: 8, completed: 7, available: 2, total: 3, status: "cached" };
  show({ ...next, warning: "Skipped Aesop <offline>." }, { phase: "training" });
  assert.equal(title.textContent, "Round 8 · Training on CPU · McGuffey");
  assert.match(detail.textContent, /Verified cache · 2 of 3 books/);
  assert.equal(warning.textContent, "Skipped Aesop <offline>.");
  assert.equal(warning.firstElementChild, null);
  show(next, { phase: "sharing", message: "Local update passed evaluation." });
  assert.equal(get("#contribution-status").textContent, "Local update passed evaluation.");
  assert.doesNotMatch(title.textContent, /Training on CPU/);
  assert.equal(warning.hidden, true);
  show({ ...next, status: "retrying" }, { phase: "reader_wait", message: "Mirror unavailable.", remaining_seconds: 8 });
  assert.match(get("#contribution-status").textContent, /Retrying in 8s · Mirror unavailable/);
  assert.equal(get("#training-button").disabled, false);
  show({ ...next, status: "invalid" }, { status: "failed", phase: "failed", message: "Book rejected." });
  assert.match(detail.textContent, /Verification failed/);
  assert.equal(get("#contribution-status").textContent, "Book rejected.");
  assert.equal(get("#training-button").disabled, true);
  show({ ...next, status: "downloading" }, { status: "failed", message: "Download interrupted." });
  assert.equal(progress.hidden, true);
  assert.equal(get("#contribution-status").textContent, "Download interrupted.");
  show(next, { phase: "stopping" });
  assert.equal(progress.hidden, true);
  api.renderContributionStatus(readerMode);
  assert.equal(progress.hidden, true);
});

test("discovery counts distinct new books separately from completed rounds and selected generations", async () => {
  const { api, get } = dashboard();
  const show = reader => api.renderContributionStatus({ ...discoveryMode,
    job: { status: "running", phase: "reading", reader: { round: 7, completed: 6, available: 3, total: 3, ...reader } } });
  show({ status: "discovering", title: "Looking for a new book", discovered: 0 });
  assert.equal(get("#reader-title").textContent, "Round 7 · Looking for a new book");
  assert.equal(get("#reader-detail").textContent, "Checking book metadata · 0 new books tried · 6 rounds completed");
  assert.equal(get("#training-button").disabled, false);
  const title = "The <em>Other</em> Book & Co.";
  show({ status: "downloaded", title, discovered: 1 });
  assert.equal(get("#reader-title").textContent, "Round 7 · " + title);
  assert.equal(get("#reader-detail").textContent, "Verified download · 1 new book tried · 6 rounds completed");
  show({ status: "cached", title, discovered: 2, warning: "Mirror unavailable." });
  assert.equal(get("#reader-detail").textContent, "Verified cache · 2 new books tried · 6 rounds completed");
  assert.equal(get("#reader-warning").textContent, "Mirror unavailable.");
  show({ status: "retrying", discovered: -1 });
  assert.equal(get("#reader-detail").textContent, "Waiting to retry · 6 rounds completed");
  api.fetch = async () => jsonReply({ ...discoveryMode, managed: true, generation: 1,
    history: [{ generation: 1, action: "train", model_id: "selected", reader: title, before: [4.5], after: [4.4] }] });
  await api.refreshLearning();
  assert.equal(get("#generation-history-text").textContent, "Generation 1 · Local training · " + title + "\nselected");
  assert.ok(get("#learning-status").textContent.includes(title));
});

test("only accepted local training rows credit their book in model history", async () => {
  const { api, get } = dashboard();
  const history = [
    { generation: 1, action: "train", model_id: "legacy" },
    { generation: 2, action: "merge", model_id: "combined", reader: "Ignored peer claim" },
    { generation: 3, action: "train", model_id: "selected", reader: "Aesop’s fables", before: [4.5], after: [4.4] },
  ];
  api.fetch = async () => jsonReply({ ...readerMode, managed: true, generation: 3, history });
  await api.refreshLearning();
  assert.match(get("#learning-status").textContent, /Local generation 3 · Aesop’s fables · Holdout loss 4.5000 → 4.4000/);
  assert.equal(get("#generation-history-text").textContent,
    "Generation 1 · Local training\nlegacy\nGeneration 2 · Peer model combined locally\ncombined\n" +
    "Generation 3 · Local training · Aesop’s fables\nselected");
});

test("chat model follows the current pilot checkpoint independently of publication and connectivity", async () => {
  const { api, get } = dashboard();
  api.window.location = { port: "8000" };
  const delays = [];
  api.window.setTimeout = (callback, delay) => delays.push([callback, delay]);
  const row = get("#pilot-model");
  for (const [status, generation, expected] of [
    ["evolving", 0, "Seed model · Ready for local learning"],
    ["evolving", 1, "Generation 1 · Verified on this computer"],
    ["waiting_for_policy", 0, "Seed model · Waiting for two trusted validators and an evaluation policy"],
    ["seed", 0, "Seed model · Waiting for the first approved generation"],
    ["approved", 2, "Generation 2 · Approved by both validators"],
    ["rolled_back", 1, "Generation 1 · Rolled back to the last verified model"],
    ["blocked", 1, "Generation 1 · Update blocked. Using the last verified model."],
    ["blocked", 0, "Seed model · Update blocked. Using the last verified model."],
  ]) {
    api.fetch = async url => {
      assert.equal(url, "/api/health");
      return jsonReply(pilotHealth(status, generation));
    };
    await api.loadHealth();
    assert.equal(row.hidden, false);
    assert.equal(row.textContent, expected);
    assert.ok(row.title.includes("checkpoint-" + generation));
    assert.deepEqual(delays.pop(), [api.loadHealth, 10_000]);
    api.renderContributionStatus({ configured: true, enabled: true, peer: { status: "connected", agent_id: "me" },
      job: { status: "running", phase: "sharing", rounds_shared: 99, message: "Publishing an update." } });
    assert.equal(row.textContent, expected);
    assert.equal(get("#connected-nodes").textContent, "1");
  }
});

test("inconsistent, absent or failed pilot health cannot leave a stale approval on screen", async () => {
  const { api, get } = dashboard();
  api.window.location = { port: "8000" };
  const row = get("#pilot-model");
  const delays = [];
  api.window.setTimeout = (_, delay) => delays.push(delay);
  const poll = async health => {
    api.fetch = async () => jsonReply(health, health ? 200 : 503);
    await api.loadHealth();
  };
  const valid = pilotHealth("approved", 2);
  await poll(valid);
  assert.match(row.textContent, /Approved by both/);
  const content = row.firstElementChild;
  await poll(valid);
  assert.equal(row.firstElementChild, content);
  for (const bad of [{ checkpoint_id: "other" }, { generation: 1 }, { network_model_id: "other" },
    { pilot: { ...valid.pilot, status: "unknown" } }, pilotHealth("approved", 0)]) {
    await poll({ ...valid, ...bad });
    assert.doesNotMatch(row.textContent, /Approved by both/);
  }
  await poll(valid);
  await poll(null);
  assert.equal(row.hidden, true);
  assert.equal(row.title, "");
  const other = pilotHealth("approved", 4);
  delete other.pilot;
  await poll(other);
  assert.equal(row.hidden, true);
  assert.equal(get("#model-step").textContent, "Generation 4 · step 17");
  assert.equal(delays.at(-1), 30_000);
});

test("pilot health refresh never clears an in-flight reply or replaces its status", async () => {
  const { api, get, status } = chatPanel();
  api.window.location = { port: "8000" };
  let reply;
  api.next = () => new Promise(done => { reply = done; });
  const conversation = api.sendMessage("A local question");
  const pending = get("#messages").lastChild;
  const before = status();
  for (const health of [pilotHealth("approved", 3), null]) {
    api.fetch = async () => jsonReply(health, health ? 200 : 503);
    await api.loadHealth();
    assert.equal(get("#messages").lastChild, pending);
    assert.equal(get("#stop-generation").hidden, false);
    assert.equal(status(), before);
  }
  reply(streamReply("Still here"));
  await conversation;
  assert.match(get("#messages").textContent, /Still here/);
});

test("Historical weights, transfer errors and old reports stay separate from a current refusal", async () => {
  const { get, api, data } = await sharedLimits({ peers: 2, synced: false, catching_up: 1 });
  const health = data.learning_health = sampleHealth();
  data.model.revision = health.revision;
  data.reader_activity = { attempts: 2, peer_blocks: 0, peers: [{
    generation: 9946, selected: false, seen: true, catching_up: true, reader: false,
    anchor_reported: true, study_anchor: 9944, retention: "estimated", catchup_status: "checking",
    rejected_generation: 10467, study_failed: ["Mathematics", "Science"]
  }] };
  data.network_retention = { state: "missing", peers: 1, practice: ["Science"], subjects: [] };
  await api.refresh();
  assert.match(get("#retention-status").textContent, /Missing baseline weights/);
  assert.match(get("#retention-note").textContent, /practice.*Science/);
  assert.match(get("#peer-attempts").textContent, /checking.*baseline at generation 9,944, using an estimate/);
  assert.match(get("#peer-attempts").textContent, /generation 10,467 in Mathematics and Science/);
  data.network_retention = { state: "retry", reason: "candidate", peers: 1 };
  await api.refresh();
  assert.match(get("#retention-status").textContent, /Transfer or verification failed/);
  assert.doesNotMatch(get("#generation-note").textContent, /declined/);
  data.network_retention = { state: "declined", peers: 1, revision: 10489, subjects: [], reason: "exam" };
  await api.refresh();
  assert.match(get("#retention-detail").textContent, /10,489 failed the local exam/);
  data.network_retention = { state: "recovering", peers: 1, revision: 9946, estimated: true, missing: 1,
    subjects: ["Science"], offline: 1 };
  await api.refresh();
  assert.match(get("#retention-note").textContent, /Estimated limits.*weights are missing.*ten minutes/);
});
