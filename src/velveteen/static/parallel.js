"use strict";
const $ = id => document.getElementById(id);
const show = (id, yes) => { $(id).hidden = !yes; };
function write(id, value) {
  const item = $(id);
  if (item.textContent !== String(value)) item.textContent = value;
}
function make(name, value) {
  const item = document.createElement(name);
  if (value !== undefined) item.textContent = value;
  return item;
}
const MiB = 1024 * 1024;
function size(bytes) {
  if (!bytes) return "0 B";
  if (bytes < MiB) return (bytes / 1024).toFixed(1) + " KiB";
  if (bytes < 1024 * MiB) return +(bytes / MiB).toFixed(1) + " MiB";
  return +(bytes / MiB / 1024).toFixed(2) + " GiB";
}
const post = body => ({ method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
async function json(response) {
  const value = await response.json();
  if (!response.ok) throw new Error(value.error?.message || "The action could not finish.");
  return value;
}

let current, busy = "", error = "", mapKey = "", selected = false, stopping = false;
let latest = 0, unavailable = false;
async function refresh() {
  // A poll started before a change must not overwrite the new state.
  const ticket = ++latest;
  try {
    const state = await json(await fetch("/api/pool", { signal: AbortSignal.timeout(15000) }));
    if (ticket !== latest) return;
    current = state;
    unavailable = false;
    render();
  } catch {
    if (ticket !== latest) return;
    unavailable = true;
    write("connection", "Reconnecting…");
    write("generation-note", current ? "Showing the last known generations while reconnecting." : "Waiting for model history.");
    $("connection").classList.remove("ready");
    controls();
  }
}
async function run(label, action) {
  if (!current || unavailable || busy) return;
  busy = label;
  error = "";
  controls();
  try { await action(); }
  catch (e) { error = e.message; }
  finally {
    await refresh();
    busy = "";
    controls();
  }
}

function topology(model, agent) {
  const key = JSON.stringify([model.placements, model.assigned_bytes, agent]);
  if (mapKey === key) return;
  mapKey = key;
  const nodes = new Map(Object.entries(model.assigned_bytes).map(([id, bytes]) =>
    [id, { bytes, layers: [], copies: [] }]));
  model.placements.forEach((holders, i) => {
    holders.forEach((id, rank) => {
      const node = nodes.get(id);
      if (node) (rank ? node.copies : node.layers).push(i ? "L" + i : "Input + output");
    });
  });
  const map = $("map");
  map.replaceChildren();
  if (!nodes.size) map.append(make("p", "Waiting for layer assignments…"));
  for (const [peer, node] of nodes) {
    const machine = make("div");
    machine.className = "machine";
    const name = make("strong", peer === agent ? "This computer" : peer.slice(7, 17) + "…" + peer.slice(-4));
    name.title = peer;
    const blocks = make("div");
    if (node.layers.length) blocks.append(make("span", node.layers.join(", ")));
    if (node.copies.length) {
      const copies = make("span", "Replicas · " + node.copies.join(", "));
      copies.className = "replicas";
      blocks.append(copies);
    }
    machine.append(name, blocks, make("b", size(node.bytes)));
    map.append(machine);
  }
}
function progress(job) {
  if (job.error) return "Training paused. " + job.error;
  if (job.status === "failed") return "This computer’s reader stopped unexpectedly. Choose Train to try again.";
  if (job.status === "stopping" || stopping) return "Stopping after the current operation…";
  if (job.status !== "running") return "";
  const p = job.progress || {};
  if (p.status === "evaluating") return "Checking held-out text " + p.phase + " the update · " + p.window + " of " + p.windows;
  if (p.status === "training") return "Learning from " + p.title;
  if (p.status === "completed") return p.accepted ? "Saved the improvement." : "Kept the previous model.";
  if (p.status === "downloaded") return "Downloaded " + p.title;
  return p.warning || p.title || "Finding the next eligible book…";
}
function controls() {
  const problem = unavailable ? "Waiting for the desktop service to reconnect…" : error || current?.warning;
  write("warning", problem || "");
  show("warning", problem);
  const training = ["running", "stopping"].includes(current?.job.status);
  const inactive = !current || unavailable;
  const locked = inactive || Boolean(busy);
  show("train", !training);
  show("stop", training);
  $("train").disabled = locked;
  $("stop").disabled = inactive || stopping || current?.job.status === "stopping";
  $("refresh").disabled = locked;
  $("send").disabled = locked || !$("prompt").value.trim();
  $("memory").disabled = locked || training;
  $("apply").disabled = locked || training || Number($("memory").value) * MiB === current?.budget;
  write("allowance-detail", training ? "Stop training on this computer to change the memory limit." :
    "This limit covers cached weights. Computation needs additional RAM.");
  write("activity", busy || current?.activity || "");
  write("chat-status", busy === "Generating a reply…" ? busy : "");
}
function render() {
  const { model, agent, job, synced, connected, readers } = current;
  const online = connected && current.peers > 1;
  const placed = model.placements.every(row => row.length);
  const route = online ? "Online" : "Online · One computer";
  write("connection", !connected ? "Offline" : !synced ? "Synchronizing…" : route);
  $("connection").classList.toggle("ready", online && synced && placed);
  if (!placed) write("route", "Waiting for enough memory and a valid copy of every layer.");
  else write("route", online ?
    "Other computers are online. Each prompt runs independently on one shared revision." :
    "No other computers are visible yet. Chat can use the shared model saved here while discovery continues.");
  write("identity", agent);
  write("computers", current.peers);
  write("readers", readers + (readers === 1 ? " reader" : " readers"));
  const known = current.network_generation;
  const network = Number.isSafeInteger(known) && known >= model.generation ? known : null;
  write("generation", network ?? "—");
  write("chat-generation", model.generation);
  const scope = !connected ? "Offline · Showing saved network history." :
    !online ? "Solo · Showing network history saved here." : "Network generation is the highest seen in signed model records.";
  write("generation-note", network === null ? "Network history unavailable." :
    scope + (network > model.generation ? " Newer weights are unavailable or still being verified. Chat uses the latest verified generation." : ""));
  write("layers", model.layers);
  write("weights", size(model.weight_bytes));
  write("replicas", placed ? size(model.replica_bytes) : "—");
  write("capacity", size(model.capacity_bytes));
  write("model-id", model.model_id);
  write("revision", model.revision);
  write("peak", "Growth peak " + model.growth_peak);
  topology(model, agent);
  if (!selected) $("memory").value = String(current.budget / MiB);
  write("resident", size(current.resident) + " of " + size(current.budget));
  write("storage", size(current.storage) + " of " + size(current.storage_limit));
  write("backup", current.backed_up ? "Redundant copies" : "Limited redundancy");
  write("reader", ["running", "stopping"].includes(job.status) ?
    (job.reader?.title ? "Verified book · " + job.reader.title : "This computer’s book reader is active.") :
    "Select Train to download public books on this computer.");
  write("progress", progress(job));
  controls();
}

$("memory").onchange = () => {
  selected = Number($("memory").value) * MiB !== current.budget;
  controls();
};
$("allowance").onsubmit = event => {
  event.preventDefault();
  if ($("apply").disabled) return;
  const memory_mib = Number($("memory").value);
  run("Updating weight memory…", async () => {
    await json(await fetch("/api/pool/memory", post({ memory_mib })));
    selected = false;
  });
};
$("refresh").onclick = () => run("Checking layer placement…", async () => json(await fetch("/api/pool/refresh", post({}))));
$("train").onclick = () => {
  const dialog = $("consent");
  dialog.returnValue = "";
  dialog.showModal();
};
$("consent").onclose = () => {
  if ($("consent").returnValue === "yes" && !$("train").hidden && !$("train").disabled)
    run("Starting the book reader…", async () => json(await fetch("/api/training", post({ confirm_train: true, confirm_internet: true }))));
};
// Stopping a local reader must remain possible while another action is pending.
$("stop").onclick = async () => {
  if (stopping) return;
  stopping = true;
  error = "";
  render();
  try { await json(await fetch("/api/training/stop", post({ job_id: current.job.id }))); }
  catch (e) { error = e.message; }
  finally { stopping = false; await refresh(); controls(); }
};
function message(author, text, reply) {
  const article = make("div");
  article.className = reply ? "message answer" : "message";
  article.append(make("strong", author), make("p", text));
  if (reply) {
    const source = reply.peers > 1 ? "Online · " + reply.peers + " computers" : "Shared model · One computer";
    const revision = String(reply.revision);
    const fallback = Number.isSafeInteger(reply.network_generation) && reply.network_generation > reply.generation
      ? " · Fallback while generation " + reply.network_generation + " is unavailable" : "";
    const detail = make("p", source + " · Generation " + reply.generation + " · Revision " +
      revision.replace(/^sha256:/, "").slice(0, 10) + fallback);
    detail.className = "revision";
    detail.title = revision;
    article.append(detail);
  }
  $("chat").append(article);
}
$("prompt").oninput = controls;
$("composer").onsubmit = event => {
  event.preventDefault();
  const input = $("prompt");
  const prompt = input.value.trim();
  if (!prompt || $("send").disabled) return;
  run("Generating a reply…", async () => {
    const reply = await json(await fetch("/api/chat", post({ prompt, max_new_tokens: 16 })));
    show("empty", false);
    message("You", prompt);
    message("Velveteen", reply.text || "The model ended the reply immediately.", reply);
    $("chat").scrollTop = $("chat").scrollHeight;
    if (input.value.trim() === prompt) input.value = "";
  });
};

async function poll() { await refresh(); setTimeout(poll, 2500); }
poll();
