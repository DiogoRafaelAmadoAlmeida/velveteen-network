// Run the shipped script against a small local DOM. No browser or network required.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";

function dashboard() {
  const elements = new Map();
  function element() {
    return {
      value: "", children: [], classList: { toggle() {}, add() {}, remove() {} },
      append(...nodes) { this.children.push(...nodes); },
      replaceChildren(...nodes) { this.children = nodes; },
      addEventListener() {},
      querySelector(selector) { return get(selector); },
    };
  }
  function get(selector) {
    if (!elements.has(selector)) elements.set(selector, element());
    return elements.get(selector);
  }
  const api = vm.createContext({
    document: { querySelector: get, querySelectorAll: () => [], createElement: element },
    window: { clearTimeout() {}, setTimeout() {}, setInterval() {} },
    fetch: () => new Promise(() => {}),
  });
  vm.runInContext(readFileSync(new URL("../src/velveteen/static/dashboard.js", import.meta.url), "utf8"), api);
  return { api, get, details: () => get("#education-details").children.map(node => node.textContent).join(" | ") };
}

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
