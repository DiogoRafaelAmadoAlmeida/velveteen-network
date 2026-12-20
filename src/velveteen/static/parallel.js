"use strict";
const $ = id => document.getElementById(id);
const show = (id, yes) => { $(id).hidden = !yes; };
const write = (id, value) => { $(id).textContent = value; };
const short = id => id.slice(7, 17) + "…" + id.slice(-4);
const size = n => n < 1048576 ? (n / 1024).toFixed(1) + " KiB" : (n / 1048576).toFixed(1) + " MiB";
const post = body => ({ method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
const make = (name, value) => {
  const item = document.createElement(name);
  if (value !== undefined) item.textContent = value;
  return item;
};
let current, busy = "", error = "", offersKey = "", mapKey = "";
async function json(response) {
  const value = await response.json();
  if (!response.ok) throw new Error(value.error?.message || "The action could not finish.");
  return value;
}
function confirmAction(title, text, label) {
  const dialog = $("consent");
  write("question", title);
  write("detail", text);
  write("confirm", label);
  dialog.returnValue = "";
  return new Promise(resolve => {
    dialog.onclose = () => resolve(dialog.returnValue === "yes");
    dialog.showModal();
  });
}
function notice() {
  const problem = error || current?.warning;
  write("warning", problem || "");
  show("warning", problem);
  const action = busy || current?.activity;
  write("busy", action ? action + "…" : "");
  show("busy", action);
}
async function refresh() {
  try {
    current = await json(await fetch("/api/pool"));
    render(current);
  } catch {
    write("warning", "Waiting for the desktop service to reconnect…");
    show("warning", true);
  }
}
async function run(label, action) {
  if (busy) return;
  busy = label;
  error = "";
  render(current);
  try { await action(); }
  catch (e) { error = e.message; }
  finally { busy = ""; await refresh(); }
}
function offers(ids) {
  if (offersKey === ids.join()) return;
  offersKey = ids.join();
  $("offers").replaceChildren();
  for (const host of ids) {
    const row = make("div");
    const id = make("p", host);
    id.className = "hash";
    const button = make("button", "Join session");
    button.onclick = async () => {
      if (await confirmAction("Join this computer?", host + " will be able to send model weights and run computations here, including training. Other participants may infer your prompts. Leaving stops computation but keeps saved shards.", "Join session")) {
        run("Joining session", async () => json(await fetch("/api/pool/join", post({ host, consent: true, memory_mib: Number($("memory").value) }))));
      }
    };
    row.append(id, button);
    $("offers").append(row);
  }
}
function topology(model, agent) {
  const key = JSON.stringify(model);
  if (key === mapKey) return;
  mapKey = key;
  write("generation", "Generation " + model.generation);
  write("computers", Object.keys(model.assigned_bytes).length);
  write("layers", model.layers);
  write("weights", size(model.weight_bytes));
  write("replicas", size(model.replica_bytes));
  write("capacity", size(model.capacity_bytes));
  write("model-id", "Model " + model.model_id);
  $("map").replaceChildren();
  for (const [peer, bytes] of Object.entries(model.assigned_bytes)) {
    const machine = make("div");
    machine.className = "machine";
    const name = make("strong", (agent === peer ? "This computer" : short(peer)) + (peer === model.owner ? " · Starter" : ""));
    name.title = peer;
    const blocks = make("div");
    model.placements.forEach((holders, i) => {
      const index = holders.indexOf(peer);
      if (index < 0) return;
      const chip = make("span", (i ? "L" + i : "Embedding + output") + (index ? " · copy" : ""));
      if (index) chip.className = "backup";
      blocks.append(chip);
    });
    machine.append(name, blocks, make("b", size(bytes)));
    $("map").append(machine);
  }
}
function progress(job) {
  const p = job.progress || {};
  if (job.error) return "Training paused. " + job.error;
  if (job.status === "cancelled") return "Training stopped. Your last saved model is ready.";
  if (job.status !== "running") return "";
  const n = (p.completed || 0) + " attempts completed. ";
  if (p.status === "evaluating") return n + "Checking held-out text " + p.phase + " the update · " + p.window + " of " + p.windows;
  if (p.status === "training") return n + "Learning from " + p.title;
  if (p.status === "completed") return n + (p.accepted ? "Saved the improvement." : "Kept the previous model.");
  return "Finding the next eligible book…" + (p.title ? " " + p.title : "");
}
function render(s) {
  const host = s.role === "host", active = Boolean(s.model);
  const training = ["running", "stopping"].includes(s.job.status);
  write("identity", s.agent);
  write("subtitle", !active ? "Start on this computer or contribute to a session." : host ?
    "You started this session. Other computers can join through Holochain." :
    "Joined " + short(s.host) + " · Your computer can run training and inference.");
  write("resources", "This computer · " + size(s.resident) + " of " + size(s.budget) + " cached weights · " +
    size(s.storage) + " of " + size(s.storage_limit) + " shard storage");
  show("lobby", !active);
  show("allowance", !active);
  show("leave", active);
  $("leave").disabled = training || Boolean(busy);
  if (!active && s.saved) {
    write("start", "Resume my model");
    write("start-title", "Resume your model");
    write("start-detail", "Continue your saved session with its existing weights and growth history. Previously assigned computers may need to rejoin. Anyone on this network can join a hosted session.");
  }
  if (!active && !$("memory").dataset.ready) {
    $("memory").dataset.ready = "true";
    $("memory").value = String(s.budget / 1048576);
    if (!$("memory").value) $("memory").value = "64";
    allowance();
  }
  show("session", active);
  if (active) {
    topology(s.model, s.agent);
    show("changes", host);
    show("train", host && !training);
    show("stop", host && training);
    write("learn-title", host ? training ? "Training in progress" : "Train Velveteen" : "Contributing capacity");
    write("learn-detail", host ? "Discover books online and train across the assigned layers. Each update must improve the score on held-out text. Closing this workspace stops training." :
      "The starter controls book discovery and training. Your assigned layers participate automatically. Returning to local mode disconnects this computer.");
    write("progress", host ? progress(s.job) : s.model.assigned_bytes[s.agent] ? "" : "Waiting for a layer assignment…");
    for (const b of $("changes").querySelectorAll("button")) b.disabled = training || Boolean(busy);
  } else offers(s.offers);
  for (const id of ["start", "send", "train"]) $(id).disabled = Boolean(busy);
  notice();
}
function allowance() {
  const space = Math.max(1, Number($("memory").value) / 512);
  write("allowance-detail", "Up to " + space + " GiB on disk for saved shards. Computation needs additional RAM.");
}
$("memory").onchange = allowance;
$("start").onclick = () => run("Opening the model", async () => json(await fetch("/api/pool/start", post({ memory_mib: Number($("memory").value) }))));
$("leave").onclick = async () => {
  if (await confirmAction("Change session?", "This computer will stop serving the current model. Other computers may need your layers to continue. Shards and history stay on disk.", "Change session")) {
    $("chat").replaceChildren();
    $("prompt").value = "";
    run("Leaving the session", async () => json(await fetch("/api/pool/leave", post({ confirm: true }))));
  }
};
$("refresh").onclick = () => run("Checking assignments", async () => json(await fetch("/api/pool/refresh", post({}))));
$("grow").onclick = async () => {
  if (await confirmAction("Add a layer?", "Existing weights and initial predictions are preserved. More layers need more memory, storage and time for each response.", "Add layer"))
    run("Adding a layer", async () => json(await fetch("/api/pool/grow", post({ confirm: true }))));
};
$("rollback").onclick = async () => {
  if (await confirmAction("Restore the prior model?", "Return to the previous distinct weights and depth. This creates a signed revision and keeps the existing history.", "Restore"))
    run("Restoring a revision", async () => json(await fetch("/api/pool/rollback", post({ confirm: true }))));
};
$("train").onclick = async () => {
  if (await confirmAction("Learn from online books?", "Velveteen will repeatedly download eligible public books and run distributed training. Weights, training activations and gradients will be shared through Holochain. Chat is excluded. Stop at any time.", "Start training"))
    run("Starting training", async () => json(await fetch("/api/training", post({ confirm_train: true, confirm_internet: true }))));
};
$("stop").onclick = async () => {
  try {
    await json(await fetch("/api/training/stop", post({ job_id: current.job.id })));
    write("progress", "Stopping after the current operation…");
  } catch (e) { error = e.message; notice(); }
};
$("composer").onsubmit = event => {
  event.preventDefault();
  const prompt = $("prompt").value.trim();
  if (!prompt || busy) return;
  run("Generating a reply", async () => {
    const reply = await json(await fetch("/api/chat", post({ prompt, max_new_tokens: 16 })));
    $("chat").append(make("p", "You · " + prompt), make("p", "Velveteen · " + (reply.text || "The model ended the reply immediately.")));
    $("chat").scrollTop = $("chat").scrollHeight;
    $("prompt").value = "";
  });
};
async function poll() { await refresh(); setTimeout(poll, 2500); }
poll();
