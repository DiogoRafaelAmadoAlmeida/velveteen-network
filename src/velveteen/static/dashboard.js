const state = {
  messages: [],
  busy: false,
  contextLength: null,
  connectionConfigured: false,
  contributionEnabled: false,
  peerConnected: false,
  trainingBusy: false,
  trainingRequest: false,
  contribution: null,
};

const elements = {
  messages: document.querySelector("#messages"),
  welcome: document.querySelector("#welcome-state"),
  form: document.querySelector("#composer-form"),
  input: document.querySelector("#message-input"),
  send: document.querySelector("#send-button"),
  status: document.querySelector("#request-status"),
  count: document.querySelector("#char-count"),
  newChat: document.querySelector("#new-chat"),
  modelDot: document.querySelector("#model-dot"),
  modelStatus: document.querySelector("#model-status"),
  modelStep: document.querySelector("#model-step"),
  modelDetail: document.querySelector("#model-detail"),
  footerModel: document.querySelector("#footer-model"),
  apiBase: document.querySelector("#api-base-url"),
  connectedNodes: document.querySelector("#connected-nodes"),
  networkBadge: document.querySelector("#network-badge"),
  networkDot: document.querySelector("#network-dot"),
  peerState: document.querySelector("#peer-state"),
  joinButton: document.querySelector("#join-button"),
  shareConsent: document.querySelector("#share-consent"),
  trainingButton: document.querySelector("#training-button"),
  contributionStatus: document.querySelector("#contribution-status"),
};

function showStatus(message, isError = false) {
  elements.status.textContent = message;
  elements.status.classList.toggle("error", isError);
}

function setBusy(isBusy) {
  state.busy = isBusy;
  elements.send.disabled = isBusy;
  elements.input.disabled = isBusy;
  elements.send.querySelector("span:first-child").textContent = isBusy ? "Generating" : "Generate";
}

function formatTime() {
  return new Intl.DateTimeFormat(undefined, { hour: "numeric", minute: "2-digit" }).format(new Date());
}

function createMessage(role, content, options = {}) {
  const row = document.createElement("article");
  row.className = `message-row ${role === "user" ? "user" : "assistant"}${options.pending ? " pending" : ""}`;

  const avatar = document.createElement("div");
  avatar.className = "message-avatar";
  avatar.setAttribute("aria-hidden", "true");
  avatar.textContent = role === "user" ? "YOU" : "v";

  const group = document.createElement("div");
  group.className = "message-content";

  const meta = document.createElement("div");
  meta.className = "message-meta";
  const name = document.createElement("strong");
  name.textContent = role === "user" ? "You" : "Velveteen";
  const time = document.createElement("small");
  time.textContent = formatTime();
  meta.append(name, time);

  const bubble = document.createElement("p");
  bubble.className = "message-bubble";
  if (options.pending) {
    const indicator = document.createElement("span");
    indicator.className = "typing-indicator";
    indicator.setAttribute("aria-label", "Velveteen is generating");
    for (let index = 0; index < 3; index += 1) indicator.append(document.createElement("i"));
    bubble.append(indicator);
  } else {
    bubble.textContent = content;
  }

  group.append(meta, bubble);
  row.append(avatar, group);
  elements.messages.append(row);
  elements.messages.scrollTop = elements.messages.scrollHeight;
  return row;
}

function renderHistory() {
  elements.messages.replaceChildren();
  if (state.messages.length === 0) {
    elements.messages.append(elements.welcome);
    elements.welcome.hidden = false;
    return;
  }
  elements.welcome.hidden = true;
  for (const message of state.messages) createMessage(message.role, message.content);
}

async function loadHealth() {
  try {
    const response = await fetch("/api/health", { headers: { Accept: "application/json" } });
    if (!response.ok) throw new Error("The local model did not respond.");
    const health = await response.json();
    updateNetworkStatus(health.network);
    state.contextLength = health.model.context_length;
    elements.modelDot.classList.add("ready");
    elements.modelStatus.textContent = "Ready on this machine";
    elements.modelStep.textContent = health.generation == null
      ? `Checkpoint · step ${health.step}`
      : `Generation ${health.generation} · step ${health.step}`;
    elements.modelStep.title = health.network_model_id || health.checkpoint_id || "";
    elements.modelDetail.textContent = `${health.model.parameters.toLocaleString()} parameters · ${health.model.context_length} token context`;
    elements.footerModel.textContent = `Checkpoint step ${health.step} · context ${health.model.context_length}`;
    const { port } = window.location;
    elements.apiBase.textContent = `http://127.0.0.1${port ? `:${port}` : ""}`;
  } catch (error) {
    elements.modelDot.classList.add("error");
    elements.modelStatus.textContent = "Model unavailable";
    elements.modelStep.textContent = "Start the local server";
    elements.modelDetail.textContent = "Run velveteen serve with a trained checkpoint.";
    elements.footerModel.textContent = "Waiting for local model status";
    updateNetworkStatus({ status: "offline", connected_nodes: 0 });
    showStatus(error.message || "Could not connect to the local model.", true);
  } finally {
    window.setTimeout(loadHealth, 30_000);
  }
}

let contributionTimer;
let contributionPoll = 0;

function canStopTraining(job) {
  return (job?.status === "queued" || job?.status === "running") && job.phase !== "stopping";
}

function updateTrainingButton() {
  const job = state.contribution?.job;
  const canStop = canStopTraining(job);
  elements.trainingButton.querySelector("span:first-child").textContent = state.trainingBusy
    ? (canStop ? "Stop training now" : "Stopping training…")
    : "Train Velveteen now";
  elements.trainingButton.disabled = state.trainingRequest || (!canStop && (
    state.trainingBusy || !state.contributionEnabled || !state.peerConnected || !elements.shareConsent.checked
  ));
}

function scheduleContributionStatus(delay) {
  window.clearTimeout(contributionTimer);
  contributionTimer = window.setTimeout(loadContributionStatus, delay);
}

function renderContributionStatus(data) {
  state.contribution = data;
  const peer = data.peer || { status: "not_configured" };
  const join = data.join || { status: "idle" };
  const job = data.job || { status: "idle" };
  const active = job.status === "queued" || job.status === "running";
  const joining = join.status === "queued" || join.status === "running";
  state.connectionConfigured = data.configured === true;
  state.contributionEnabled = data.enabled === true;
  state.peerConnected = peer.status === "connected";
  state.trainingBusy = active;

  elements.peerState.classList.toggle("connected", state.peerConnected);
  elements.peerState.classList.toggle("error", peer.status === "unavailable");
  if (state.peerConnected) {
    elements.peerState.textContent = `Holochain connected · ${peer.agent_id.slice(0, 15)}…`;
  } else if (peer.status === "not_joined") {
    elements.peerState.textContent = "Holochain identity not joined";
  } else if (peer.status === "identity_missing") {
    elements.peerState.textContent = "Create local identity";
  } else if (peer.status === "disconnected") {
    elements.peerState.textContent = "Holochain disconnected";
  } else if (peer.status === "unavailable") {
    elements.peerState.textContent = "Holochain unavailable";
  } else {
    elements.peerState.textContent = "Local setup needed";
  }

  if (!state.connectionConfigured) {
    elements.contributionStatus.textContent = "Start the dashboard with your local Holochain app settings to connect this machine.";
  } else if (joining) {
    elements.contributionStatus.textContent = join.message || "Connecting to Holochain…";
  } else if (peer.status === "disconnected") {
    elements.contributionStatus.textContent = "Click Connect Holochain to start the conductor again.";
  } else if (join.status === "failed") {
    elements.contributionStatus.textContent = join.message || "Could not connect to Holochain.";
  } else if (peer.status === "identity_missing") {
    elements.contributionStatus.textContent = "Click Create identity & connect. Velveteen will store a new private signing key on this machine.";
  } else if (peer.status === "not_joined") {
    elements.contributionStatus.textContent = "Your local Holochain app is reachable. Click Connect Holochain to publish this identity's peer profile.";
  } else if (peer.status === "unavailable") {
    elements.contributionStatus.textContent = peer.message || "Could not reach the local Holochain conductor. Check that the hApp and conductor are running.";
  } else if (!state.contributionEnabled) {
    elements.contributionStatus.textContent = "Holochain is connected. Start the dashboard with --contribute-dataset to enable training.";
  } else if (active || job.status === "cancelled" || job.status === "failed") {
    const shared = job.rounds_shared === 1 ? "1 signed update published."
      : `${job.rounds_shared || 0} signed updates published.`;
    const candidate = job.aggregation?.message;
    elements.contributionStatus.textContent = `${job.message} ${shared}${candidate ? ` ${candidate}` : ""}`;
  } else {
    elements.contributionStatus.textContent = "Connected. Select the consent box to enable local training and sharing.";
  }

  elements.contributionStatus.classList.toggle("error", job.status === "failed" || peer.status === "unavailable");
  elements.joinButton.classList.toggle("disconnect-button", state.peerConnected);
  elements.joinButton.textContent = joining
    ? (join.action === "disconnect" ? "Disconnecting…" : "Connecting…")
    : state.peerConnected ? "Disconnect Holochain"
    : peer.status === "identity_missing" ? "Create identity & connect" : "Connect Holochain";
  elements.joinButton.disabled = !state.connectionConfigured || joining || (state.peerConnected && active);
  elements.shareConsent.disabled = !state.contributionEnabled || active;
  updateTrainingButton();
}

async function loadContributionStatus() {
  const poll = ++contributionPoll;
  try {
    const response = await fetch("/api/training", { headers: { Accept: "application/json" } });
    if (!response.ok) throw new Error("Could not load local training status.");
    const data = await response.json();
    if (poll === contributionPoll && !state.trainingRequest) renderContributionStatus(data);
  } catch (error) {
    if (poll !== contributionPoll || state.trainingRequest) return;
    state.connectionConfigured = false;
    state.contributionEnabled = false;
    state.peerConnected = false;
    elements.peerState.classList.remove("connected");
    elements.peerState.classList.add("error");
    elements.peerState.textContent = "Local API unavailable";
    elements.contributionStatus.textContent = error.message || "Could not reach the local API.";
    elements.contributionStatus.classList.add("error");
    elements.joinButton.disabled = true;
    updateTrainingButton();
  } finally {
    if (poll === contributionPoll && !state.trainingRequest) {
      scheduleContributionStatus(state.trainingBusy ? 500 : 15_000);
    }
  }
}

async function changeTraining() {
  if (elements.trainingButton.disabled) return;
  const job = state.contribution?.job;
  const stopping = canStopTraining(job);
  state.trainingRequest = true;
  ++contributionPoll;
  window.clearTimeout(contributionTimer);
  updateTrainingButton();
  elements.contributionStatus.classList.remove("error");
  elements.contributionStatus.textContent = stopping ? "Stopping local training…" : "Starting local training…";
  try {
    const response = await fetch(stopping ? "/api/training/stop" : "/api/training", {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify(stopping ? { job_id: job.id } : { confirm_share: true }),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error?.message || "Could not change local training.");
    renderContributionStatus({ ...state.contribution, job: result });
  } catch (error) {
    elements.contributionStatus.textContent = error.message || "Could not change local training.";
    elements.contributionStatus.classList.add("error");
  } finally {
    state.trainingRequest = false;
    updateTrainingButton();
    scheduleContributionStatus(500);
  }
}

async function connectHolochain() {
  if (elements.joinButton.disabled) return;
  elements.joinButton.disabled = true;
  elements.contributionStatus.classList.remove("error");
  const disconnecting = state.peerConnected;
  elements.contributionStatus.textContent = disconnecting ? "Disconnecting from Holochain…" : "Connecting to your local Holochain app…";
  try {
    const response = await fetch(disconnecting ? "/api/peer/disconnect" : "/api/peer/join", {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify({ confirm_join: true }),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error?.message || "Could not change the Holochain connection.");
    if (disconnecting) {
      renderContributionStatus(result);
      return;
    }
    renderContributionStatus({
      configured: true,
      enabled: state.contributionEnabled,
      peer: { status: "not_joined" },
      join: result,
      job: { status: "idle" },
    });
    scheduleContributionStatus(800);
  } catch (error) {
    elements.contributionStatus.textContent = error.message || "Could not connect to Holochain.";
    elements.contributionStatus.classList.add("error");
    elements.joinButton.disabled = !state.connectionConfigured || (state.peerConnected && state.trainingBusy);
  }
}

function updateNetworkStatus(network) {
  const connected = Number.isSafeInteger(network?.connected_nodes) && network.connected_nodes >= 0
    ? network.connected_nodes
    : 0;
  const online = network?.status === "online";
  elements.connectedNodes.textContent = connected.toLocaleString();
  elements.networkDot.classList.toggle("online", online);
  elements.networkDot.classList.toggle("offline", !online);
  elements.networkBadge.title = online
    ? "This counts this peer service and Holochain conductors that answered a direct presence call. It does not count every profile or show active training."
    : "Holochain peer service is offline or its status expired. Start `velveteen peer run` to receive and serve signed updates.";
}

async function sendMessage(message) {
  if (state.busy || !message.trim()) return;
  elements.welcome.hidden = true;
  if (state.messages.length === 0) elements.messages.replaceChildren();
  state.messages.push({ role: "user", content: message });
  createMessage("user", message);
  elements.input.value = "";
  elements.count.textContent = "0 / 2000";
  showStatus("The model runs locally. This may take a little while on CPU.");
  const pending = createMessage("assistant", "", { pending: true });
  setBusy(true);

  const history = state.messages.slice(0, -1).slice(-10);
  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify({
        message,
        history,
        max_new_tokens: 64,
        temperature: 0.8,
        top_k: 40,
        top_p: 0.95,
      }),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error?.message || "Generation failed.");
    pending.remove();
    const reply = result.reply.trim() || "(The model ended without producing visible text.)";
    state.messages.push({ role: "assistant", content: reply });
    createMessage("assistant", reply);
    showStatus(`Generated locally · seed ${result.seed} · used ${result.context_tokens}/${result.context_length} context tokens`);
  } catch (error) {
    pending.remove();
    state.messages.pop();
    renderHistory();
    state.messages.push({ role: "user", content: message });
    createMessage("user", message);
    showStatus(error.message || "Could not reach the local API.", true);
  } finally {
    setBusy(false);
    elements.input.focus();
  }
}

elements.form.addEventListener("submit", (event) => {
  event.preventDefault();
  sendMessage(elements.input.value.trim());
});

elements.input.addEventListener("input", () => {
  elements.count.textContent = `${elements.input.value.length} / 2000`;
});

elements.input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    elements.form.requestSubmit();
  }
});

elements.newChat.addEventListener("click", () => {
  if (state.busy) return;
  state.messages = [];
  renderHistory();
  showStatus("A fresh local conversation is ready.");
  elements.input.focus();
});

elements.shareConsent.addEventListener("change", updateTrainingButton);

elements.joinButton.addEventListener("click", connectHolochain);
elements.trainingButton.addEventListener("click", changeTraining);

document.querySelectorAll(".suggestion").forEach((button) => {
  button.addEventListener("click", () => {
    elements.input.value = button.textContent.trim();
    elements.count.textContent = `${elements.input.value.length} / 2000`;
    elements.input.focus();
  });
});

renderHistory();
loadHealth();
loadContributionStatus();

const learningRow = document.querySelector("#learning-row");
const learningStatus = document.querySelector("#learning-status");
const learningToggle = document.querySelector("#learning-toggle");
const syncNow = document.querySelector("#sync-now");
let learningPaused = false;

async function refreshLearning() {
  const response = await fetch("/api/learning");
  if (response.status === 404) {
    learningRow.hidden = true;
    return;
  }
  if (!response.ok) throw new Error("Could not read the learning state.");
  const data = await response.json();
  learningRow.hidden = data.configured !== true;
  if (learningRow.hidden) return;
  learningToggle.disabled = false;
  learningPaused = data.paused;
  learningToggle.textContent = learningPaused ? "Resume learning" : "Pause learning";
  const accepted = data.history.filter(event => ["activate", "synchronize"].includes(event.action));
  const active = accepted.find(event => event.generation === data.generation);
  const loss = active?.losses?.[0]?.[0];
  const worker = data.worker;
  const phase = worker?.status?.replaceAll("_", " ") || "worker not started";
  const parts = [data.generation == null ? "Awaiting a checkpoint" : `Generation ${data.generation}`,
    `${accepted.length} accepted rounds`];
  if (data.network && data.generation == null) updateNetworkStatus(data.network);
  const sync = data.synchronization;
  syncNow.hidden = !sync;
  if (sync) {
    syncNow.textContent = ["error", "provider_unavailable"].includes(sync.status) ? "Retry synchronization"
      : data.generation == null ? "Recover model state" : "Synchronize now";
    parts.push(sync.participant_role, sync.status.replaceAll("_", " "));
    if (sync.latest_generation != null) parts.push(`verified network generation ${sync.latest_generation}`);
    if (sync.total_bytes > 0) parts.push(`download ${Math.floor(100 * sync.received_bytes / sync.total_bytes)}%`);
    if (sync.available_providers?.length) parts.push(`${sync.available_providers.length} checkpoint providers contacted`);
    if (sync.storage_bytes != null) parts.push(`cache ${(sync.storage_bytes / 1048576).toFixed(1)} MiB`);
    if (sync.last_successful_sync) parts.push(`last sync ${new Date(1000 * sync.last_successful_sync).toLocaleString()}`);
    if (sync.message) parts.push(sync.message);
  }
  if (data.parent_model_id) parts.push(`parent ${data.parent_model_id.slice(0, 19)}…`);
  if (loss) parts.push(`loss ${loss.parent_loss.toFixed(4)} → ${loss.candidate_loss.toFixed(4)}`);
  if (worker?.participant_role) parts.push(worker.participant_role);
  if (Number.isInteger(data.network?.connected_validators)) parts.push(`${data.network.connected_validators} validators online`);
  if (Number.isInteger(data.network?.connected_contributors)) parts.push(`${data.network.connected_contributors} current-round contributors online`);
  if (worker?.contribution_id) {
    parts.push(`${worker.status === "published" ? "Published" : "Recorded update"} ${worker.contribution_id}`);
  }
  const entries = Object.entries(worker?.entries || {});
  if (entries.length) {
    parts.push(`${entries.length} discovered`);
    for (const status of ["awaiting_evaluation", "accepted", "rejected", "excluded"]) {
      parts.push(`${entries.filter(([, entry]) => entry.status === status).length} ${status.replaceAll("_", " ")}`);
    }
  }
  if (Number.isInteger(worker?.approvals)) parts.push(`${worker.approvals}/2 approvals`);
  if (data.history.at(-1)?.action === "rollback") parts.push("rolled back");
  parts.push(learningPaused ? "paused" : phase);
  if (!learningPaused && worker?.next_round_at) {
    parts.push(`next round after ${new Date(worker.next_round_at * 1000).toLocaleTimeString()}`);
  }
  if (!learningPaused && worker?.message) parts.push(worker.message);
  learningStatus.textContent = parts.join(" · ");
  const history = document.querySelector("#generation-history");
  const historyText = document.querySelector("#generation-history-text");
  history.hidden = accepted.length === 0 && entries.length === 0;
  historyText.textContent = [
    `Local model ${data.model_id || "pending"}`,
    `Local checkpoint ${data.checkpoint_id || "pending"}`,
    `Verified network model ${sync?.model_id || "pending"}`,
    ...entries.map(([id, entry]) => `${entry.contribution_id || id} · ${entry.agent} · ${entry.status.replaceAll("_", " ")} · ${entry.reason || (entry.losses || []).map(loss => loss.candidate_loss.toFixed(6)).join(", ")}`),
    ...accepted.map(event => {
      const value = event.losses?.[0]?.[0]?.candidate_loss;
      const details = [`Generation ${event.generation} · ${event.model_id}${value == null ? "" : ` · loss ${value.toFixed(6)}`}`];
      if (event.parent_model_id) details.push(`Parent ${event.parent_model_id}`);
      if (event.weight_hash) details.push(`Canonical weights ${event.weight_hash}`);
      for (const update of event.contributors || []) {
        details.push(`Incorporated ${update.contribution_id} from ${update.agent_id}`);
      }
      for (const decision of worker?.recent_decisions?.[event.parent_model_id] || []) {
        details.push(`Local validator ${decision.status} ${decision.contribution_id} from ${decision.agent} · ${decision.reason}`);
      }
      for (const vote of event.evaluations || []) {
        details.push(`Validator ${vote.validator} · aggregate losses ${vote.aggregate.map(x => x.candidate_loss.toFixed(6)).join(", ")}`);
        for (const [id, results] of Object.entries(vote.individual)) {
          details.push(`${id} · ${results.map(x => x.parent_loss.toFixed(6) + " → " + x.candidate_loss.toFixed(6)).join(", ")}`);
        }
      }
      return details.join("\n");
    }),
  ].join("\n");
}

learningToggle.addEventListener("click", async () => {
  learningToggle.disabled = true;
  try {
    const response = await fetch("/api/learning", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({paused: !learningPaused}),
    });
    if (!response.ok) {
      const result = await response.json().catch(() => null);
      throw new Error(result?.error?.message || "Could not change the learning state.");
    }
    await refreshLearning();
  } catch (error) {
    learningStatus.textContent = error.message;
  } finally {
    learningToggle.disabled = false;
  }
});
syncNow.addEventListener("click", async () => {
  syncNow.disabled = true;
  try {
    const response = await fetch("/api/synchronization", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: "{}",
    });
    if (!response.ok) throw new Error("Could not request synchronization.");
    learningStatus.textContent = "Synchronization requested.";
  } catch (error) {
    learningStatus.textContent = error.message;
  } finally {
    syncNow.disabled = false;
  }
});
refreshLearning().catch(() => {});
window.setInterval(() => refreshLearning().catch(() => {}), 15000);
