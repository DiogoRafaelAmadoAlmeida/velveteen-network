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
  generation: null,
  feedback: [],
};

const elements = {
  messages: document.querySelector("#messages"),
  welcome: document.querySelector("#welcome-state"),
  form: document.querySelector("#composer-form"),
  input: document.querySelector("#message-input"),
  send: document.querySelector("#send-button"),
  stop: document.querySelector("#stop-generation"),
  status: document.querySelector("#request-status"),
  count: document.querySelector("#char-count"),
  newChat: document.querySelector("#new-chat"),
  modelDot: document.querySelector("#model-dot"),
  modelStatus: document.querySelector("#model-status"),
  modelStep: document.querySelector("#model-step"),
  modelDetail: document.querySelector("#model-detail"),
  pilotModel: document.querySelector("#pilot-model"),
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
  temperature: document.querySelector("#temperature-setting"),
  temperatureValue: document.querySelector("#temperature-value"),
  responseLength: document.querySelector("#response-length-setting"),
  responseLengthValue: document.querySelector("#response-length-value"),
};

function showStatus(message, isError = false) {
  elements.status.textContent = message;
  elements.status.classList.toggle("error", isError);
}

function setBusy(isBusy) {
  state.busy = isBusy;
  elements.send.disabled = isBusy;
  elements.input.disabled = isBusy;
  elements.stop.hidden = !isBusy;
  elements.send.querySelector("span:first-child").textContent = isBusy ? "Streaming" : "Generate";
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

function addFeedback(row) {
  const feedback = document.createElement("div");
  feedback.className = "message-feedback";
  const label = document.createElement("span");
  label.textContent = "Private feedback";
  const helpful = document.createElement("button");
  helpful.type = "button";
  helpful.textContent = "Helpful";
  const incorrect = document.createElement("button");
  incorrect.type = "button";
  incorrect.textContent = "Incorrect";
  const correction = document.createElement("textarea");
  correction.maxLength = 1000;
  correction.placeholder = "Suggested correction (optional)";
  const privacy = document.createElement("small");
  privacy.textContent = "Kept in this tab only. It is not uploaded or used for training.";
  let rating = null;
  function record() {
    state.feedback.push({ message: row.querySelector(".message-bubble")?.textContent || "", rating, correction: correction.value });
  }
  helpful.addEventListener("click", () => {
    rating = rating === "helpful" ? null : "helpful";
    helpful.setAttribute("aria-pressed", String(rating === "helpful"));
    incorrect.setAttribute("aria-pressed", String(rating === "incorrect"));
    record();
  });
  incorrect.addEventListener("click", () => {
    rating = rating === "incorrect" ? null : "incorrect";
    helpful.setAttribute("aria-pressed", String(rating === "helpful"));
    incorrect.setAttribute("aria-pressed", String(rating === "incorrect"));
    record();
  });
  correction.addEventListener("input", record);
  feedback.append(label, helpful, incorrect, correction, privacy);
  row.querySelector(".message-content").append(feedback);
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

function renderPilotModel(health) {
  const row = elements.pilotModel;
  if (!row) return;
  const pilot = health?.pilot;
  if (!pilot) {
    row.hidden = true;
    row.title = "";
    row.replaceChildren();
    return;
  }
  // Publication counts and peer samples cannot establish model approval.
  const { generation, model_id, checkpoint_id, status } = pilot;
  const matches = Number.isSafeInteger(generation) && generation >= 0 && generation === health.generation &&
    typeof model_id === "string" && model_id && model_id === health.network_model_id &&
    typeof checkpoint_id === "string" && checkpoint_id && checkpoint_id === health.checkpoint_id;
  const label = !matches ? "Chat model" : generation === 0 ? "Seed model" : "Generation " + generation;
  let detail = "Verification status unavailable";
  if (matches) {
    if (status === "waiting_for_policy" && generation === 0) detail = "Waiting for two trusted validators and an evaluation policy";
    if (status === "seed" && generation === 0) detail = "Waiting for the first approved generation";
    if (status === "approved" && generation > 0) detail = "Approved by both validators";
    if (status === "rolled_back") detail = "Rolled back to the last verified model";
    if (status === "blocked") detail = "Update blocked. Using the last verified model.";
  }
  row.classList.toggle("approved", matches && status === "approved" && generation > 0);
  row.classList.toggle("caution", !matches || status === "blocked" || status === "rolled_back");
  row.title = matches ? "Model " + model_id + "\nCheckpoint " + checkpoint_id : "";
  if (row.textContent !== label + " · " + detail) {
    const name = document.createElement("strong");
    name.textContent = label;
    row.replaceChildren(name, " · " + detail);
  }
  row.hidden = false;
}

async function loadHealth() {
  let delay = 30_000;
  try {
    const response = await fetch("/api/health", { headers: { Accept: "application/json" } });
    if (!response.ok) throw new Error("The local model did not respond.");
    const health = await response.json();
    if (health.pilot) delay = 10_000;
    renderPilotModel(health);
    updateNetworkStatus(health.network);
    state.contextLength = health.model.context_length;
    elements.modelDot.classList.remove("error");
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
    renderPilotModel(null);
    elements.modelDot.classList.remove("ready");
    elements.modelDot.classList.add("error");
    elements.modelStatus.textContent = "Model unavailable";
    elements.modelStep.textContent = "Start the local server";
    elements.modelStep.title = "";
    elements.modelDetail.textContent = "Run velveteen serve with a trained checkpoint.";
    elements.footerModel.textContent = "Waiting for local model status";
    updateNetworkStatus({ status: "offline", connected_nodes: 0 });
    if (!state.busy) showStatus(error.message || "Could not connect to the local model.", true);
  } finally {
    window.setTimeout(loadHealth, delay);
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

function currentCommitteeWork(job) {
  return job.enabled && job.stats?.work_id &&
    ["acquiring", "preparing", "training", "checking", "publishing", "published", "thermal"].includes(job.phase);
}

function localReceipt(stats) {
  const generation = stats.receipt_generation;
  if (stats.proof_status === "verified" && Number.isSafeInteger(generation) && generation > 0 &&
      generation === stats.generation) {
    if (stats.local_receipt === "included") return "Verified inclusion in V" + generation;
    if (stats.local_receipt === "excluded") return "Verified exclusion from V" + generation;
  }
  return "No verified inclusion or exclusion";
}

function committeeDetails(job, network, number) {
  const stats = job.stats;
  const sampled = Number.isSafeInteger(network?.sampled_peers) && network.status === "online";
  const reached = sampled ? number(network.connected_nodes - 1) + " of " + number(network.sampled_peers) : "Not sampled";
  const proof = {verified: "Root and final certificates verified", seed: "Authorized seed", unavailable: "No verified result"};
  const current = currentCommitteeWork(job);
  const plan = stats.prefix_summary;
  const prefix = plan || stats.prefix_reduction || stats.local_receipt != null;
  const approved = stats.proof_status === "verified";
  const rows = [
    ["Model proof", proof[stats.proof_status]],
    ...(stats.rolled_back ? [["Local rollback", "Using V" + stats.generation + " · verified history through V" + stats.verified_height]] : []),
    ["Final committee", stats.quorum ? number(stats.quorum) + " of " + number(stats.panel_size) + " approvals required" : null],
    ["Registered profiles observed here", number(network?.known_profiles)],
    ["Recently reachable peers · sample", reached],
    ...(!prefix ? [
      ["Authorized in last observed window", number(stats.authorized)],
      ["Scheduled in that window", number(stats.scheduled)],
      ["Reassignments in that window", number(stats.reassigned)],
    ] : []),
    ["Training now", (job.phase === "training" ? "This machine training" : "Local training idle") + " · peers unknown"],
    ["Participants submitting", stats.submissions != null ? number(stats.submissions)
      : job.phase === "published" ? "This worker submitted · peers unknown" : "No verified count"],
    prefix ? ["My update", localReceipt(stats)] : ["Local work acceptance", stats.local_decided > 0
      ? number(stats.local_accepted) + " of " + number(stats.local_decided) + " decisions · " +
        number(100 * stats.local_accepted / stats.local_decided) + "%" : "No verified local decisions"],
  ];
  if (current) {
    if (plan) {
      rows.push(
        ["Certified plan · assigned learners", number(plan.assigned)],
        ["Certified plan · groups", number(plan.groups)],
        ["My identity prefix", plan.prefix],
        ["Learners in this leaf", number(plan.leaf_size)],
      );
    }
    rows.push(
      ["Work ID", stats.work_id],
      ["Assignment attempt", number(stats.attempt + 1)],
      ["Lease deadline", stats.deadline ? new Date(stats.deadline * 1000).toLocaleString() : null],
      ["Local steps", number(stats.step || 0) + " / " + number(stats.steps)],
      ...(!plan ? [["Groups in this window", number(stats.total_groups)]] : []),
      ["Approval", job.phase === "published" ? "Submitted · awaiting committee decision" : "Not yet submitted"],
    );
  }
  if (approved) {
    rows.push(
      ["Last approved reduction", number(stats.completed_groups) + " groups · " +
        (stats.prefix_reduction ? "certified prefix tree" : "level " + number(stats.aggregation_level))],
      ["Incorporated in V" + stats.generation, number(stats.incorporated_total)],
    );
  }
  if (stats.received != null) rows.push(["Reduction transfers received · MiB", number(stats.received / 1048576)]);
  return rows;
}

function renderTrainingDetails(job) {
  const panel = document.querySelector("#education-live");
  const stats = job.stats || {};
  document.querySelector("#continuous-note").hidden = !job.managed;
  panel.hidden = !job.managed;
  if (panel.hidden) return;
  const number = value => Number.isFinite(value) ? value.toLocaleString(undefined, {maximumFractionDigits: 1}) : "—";
  const active = job.phase === "training";
  const committee = stats.protocol === 5;
  const current = committee && currentCommitteeWork(job);
  const overview = document.querySelector("#education-overview");
  overview.textContent = [
    job.enabled ? "Training enabled" : "Training disabled",
    stats.stage ? "Stage " + stats.stage + " · " + stats.subject : null,
    stats.generation != null ? "V" + stats.generation : null,
    current && stats.prefix_summary ? "Prefix " + stats.prefix_summary.prefix : current && stats.group ? "Group " + stats.group : null,
    current && stats.steps ? number(stats.step || 0) + " / " + stats.steps + " steps" : null,
    job.enabled ? Math.floor(job.duration / 60) + "m " + job.duration % 60 + "s" : null,
  ].filter(Boolean).join("  /  ");
  const details = document.querySelector("#education-details");
  details.replaceChildren();
  const values = [
    ["Model", stats.model], ["Enrollment", stats.authorization || (committee ? "No current grant reported" : null)],
    ...(committee ? committeeDetails(job, state.contribution?.network, number) : []),
    [committee ? "Latest verified generation discovered" : "Latest verified generation", stats.latest_verified == null ? null : "V" + stats.latest_verified],
    ["Synchronization", stats.sync], ["Checkpoint providers observed", stats.providers?.toString()],
    ["Last synchronization", stats.last_sync ? new Date(stats.last_sync * 1000).toLocaleString() : null],
    ["Checkpoint cache · MiB", stats.disk_bytes == null ? null : number(stats.disk_bytes / 1048576)],
    ["Last checkpoint transfer · MiB", stats.sync_bytes == null ? null : number(stats.sync_bytes / 1048576)],
    ...(!committee || current ? [
      ...(!stats.prefix_summary ? [["Study group", stats.group]] : []),
      ["Stream", stats.stream?.toString()], ["Assigned windows", stats.windows?.toString()],
    ] : []),
    ["Material", stats.dataset], ["Assignment", stats.assignment], ["Verified split", stats.verified_reader],
    ...(stats.assigned_source ? [
      ["Source receipt", stats.acquisition ? stats.acquisition + " · " + number(stats.acquired_bytes) + " bytes" : "No local receipt"],
      ["Readers in completed local lessons", stats.studied_readers?.join(" · ") || "None recorded"],
      ...(!committee ? [["Approval rule", "Both validators required · experimental committees cannot approve"]] : [])
    ] : []),
    ["Local reader cache · KiB", stats.cache_bytes == null ? null : number(stats.cache_bytes / 1024)],
    ["Local shard · sources sampled", stats.coverage?.[1] ? stats.coverage.join(" / ") : null],
    ["Local input tokens", number(stats.processed)], ["Approved network input tokens", number(stats.approved_tokens)],
    ["Evaluation milestones", stats.milestones?.map(m => number(m.target) + " at V" + m.generation).join(" · ")],
    ["Next evaluation", number(stats.next_evaluation)], ["Input tokens/s", active ? number(stats.rate) : "Idle"],
    ["Worker CPU · one core", active && Number.isFinite(stats.cpu) ? number(stats.cpu) + "%" : "—"],
    ["Worker memory · MiB", number(stats.rss)], ["CPU temperature · °C", number(stats.temperature)],
    ["Local rounds completed", number(stats.rounds)], ["Published", number(stats.published)],
    ...(stats.withheld ? [["Current local update", "Withheld after evaluation"]] : []),
    ...(!committee ? [["Accepted · locally observed", number(stats.accepted)], ["Incorporated", number(stats.incorporated)]] : []),
    ["Validation loss by holdout", stats.losses?.map(row => row.parent_loss.toFixed(5) + " → " + row.candidate_loss.toFixed(5)).join(" · ")],
    ["Retention · correct per five probes", stats.retention?.join(" · ")]
  ];
  for (const [label, value] of values) {
    const term = document.createElement("dt");
    const detail = document.createElement("dd");
    term.textContent = label;
    detail.textContent = value || "—";
    details.append(term, detail);
  }
}

function pilotStorage(storage) {
  if (!storage || !Number.isSafeInteger(storage.used_bytes) || storage.used_bytes < 0 ||
      !Number.isSafeInteger(storage.limit_bytes) || storage.limit_bytes <= 0) return "";
  const mib = bytes => (bytes / 1048576).toLocaleString(undefined, {maximumFractionDigits: 1});
  const parts = ["Shared " + mib(storage.used_bytes) + " / " + mib(storage.limit_bytes) + " MiB"];
  if (Number.isSafeInteger(storage.history_bytes) && storage.history_bytes >= 0 &&
      Number.isSafeInteger(storage.history_limit_bytes) && storage.history_limit_bytes > 0) {
    parts.push("history " + mib(storage.history_bytes) + " / " + mib(storage.history_limit_bytes) + " MiB");
  }
  if (Number.isSafeInteger(storage.archived) && storage.archived > 0) {
    parts.push(storage.archived.toLocaleString() + " archived");
  }
  return parts.join(" · ") + ".";
}

function renderJobStatus(job, extra = "") {
  const status = elements.contributionStatus;
  const seconds = job.remaining_seconds;
  const label = job.phase === "between_rounds" ? "Next training round in"
    : job.phase === "resource_wait" ? "Next resource check in"
    : job.managed && job.phase === "cooldown" ? "Cooldown ends in" : null;
  if (!label || job.status !== "running" || job.enabled === false ||
      !Number.isSafeInteger(seconds) || seconds < 0) {
    status.textContent = [job.message, extra].filter(Boolean).join(" ");
    return;
  }
  const notes = [];
  if (job.phase === "between_rounds" && Number.isFinite(job.interval_seconds) && job.interval_seconds > 0) {
    notes.push(job.interval_seconds.toLocaleString(undefined, {maximumFractionDigits: 1}) + "s interval");
  }
  if (typeof job.wait_reason === "string" && job.wait_reason.trim()) notes.push(job.wait_reason.trim());
  else if (job.phase === "resource_wait" && job.message) notes.push(job.message);
  if (extra) notes.push(extra);
  const tail = notes.length ? " · " + notes.join(" · ") : "";
  // Use only the server's monotonic estimate. Keep the polite status text
  // stable so a screen reader needn't repeat the whole message every second.
  let timer = status.firstElementChild;
  if (!timer || status.lastChild.textContent !== tail) {
    timer = document.createElement("strong");
    timer.role = "timer";
    timer.ariaLive = "off";
    status.replaceChildren(timer, tail);
  }
  timer.textContent = label + " " + seconds + "s";
}

function renderContributionStatus(data) {
  if (data.job?.stats?.protocol === 5 && state.contribution?.job?.enabled && !data.job.enabled) {
    elements.shareConsent.checked = false;
  }
  state.contribution = data;
  if (data.network) updateNetworkStatus(data.network);
  const peer = data.peer || { status: "not_configured" };
  const join = data.join || { status: "idle" };
  const job = data.job || { status: "idle" };
  const active = job.status === "queued" || job.status === "running";
  const joining = join.status === "queued" || join.status === "running";
  state.connectionConfigured = data.configured === true;
  state.contributionEnabled = data.enabled === true;
  state.peerConnected = peer.status === "connected";
  state.trainingBusy = active;
  renderTrainingDetails(job);

  elements.peerState.classList.toggle("connected", state.peerConnected);
  elements.peerState.classList.toggle("error", peer.status === "unavailable");
  if (state.peerConnected) {
    elements.peerState.textContent = `Holochain connected · ${peer.agent_id.slice(0, 15)}…`;
  } else if (peer.status === "checking") {
    elements.peerState.textContent = "Checking Holochain connection…";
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

  if (job.managed && (active || !job.worker_online || state.peerConnected)) {
    if (active) renderJobStatus(job);
    else elements.contributionStatus.textContent = !job.worker_online
      ? "The peer service is offline. Training is stopped."
      : "Training stopped. Select the consent box to start or resume.";
  } else if (!state.connectionConfigured) {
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
    renderJobStatus(job, [shared, job.aggregation?.message, pilotStorage(job.storage)].filter(Boolean).join(" "));
  } else {
    elements.contributionStatus.textContent = "Connected. Select the consent box to enable local training and sharing.";
  }

  elements.contributionStatus.classList.toggle("error", job.status === "failed" || peer.status === "unavailable");
  elements.joinButton.classList.toggle("disconnect-button", state.peerConnected);
  elements.joinButton.textContent = joining
    ? (join.action === "disconnect" ? "Disconnecting…" : "Connecting…")
    : state.peerConnected ? "Disconnect Holochain"
    : peer.status === "identity_missing" ? "Create identity & connect" : "Connect Holochain";
  elements.joinButton.disabled = !state.connectionConfigured || joining || peer.status === "checking" || (state.peerConnected && active);
  if (job.managed && active) elements.shareConsent.checked = job.enabled;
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
      scheduleContributionStatus(state.trainingBusy || state.contribution?.peer?.status === "checking" ? 1000 : 15_000);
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
    if (stopping && job.managed) elements.shareConsent.checked = false;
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
  const online = network?.status === "online" || network?.status === "local";
  elements.connectedNodes.textContent = connected.toLocaleString();
  elements.networkDot.classList.toggle("online", online);
  elements.networkDot.classList.toggle("offline", !online);
  const sampled = Number.isSafeInteger(network?.sampled_peers);
  elements.networkBadge.title = network?.status === "local"
    ? "This machine has a running peer service and a registered Holochain profile. Remote reachability has not been sampled."
    : online && sampled
    ? `This computer and ${connected - 1} reachable peers in a sample of ${network.sampled_peers}. ${network.known_profiles} profiles observed locally, including this computer. Global population is unknown.`
    : online
    ? "This counts this peer service and Holochain conductors that answered a direct presence call. It does not count every profile or show active training."
    : "Holochain peer service is offline or its status expired. Start `velveteen peer run` to receive and serve signed updates.";
}

async function readChatStream(response, onToken) {
  if (!response.body) throw new Error("This browser cannot read the local token stream.");
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let streamError = null;
  let complete = false;
  let metadata = {};
  function handleEvent(block) {
    let eventName = "message";
    const dataLines = [];
    for (const line of block.split("\n")) {
      if (line.startsWith("event: ")) eventName = line.slice(7).trim();
      if (line.startsWith("data: ")) dataLines.push(line.slice(6));
    }
    if (!dataLines.length) return;
    const data = JSON.parse(dataLines.join("\n"));
    if (eventName === "start") metadata = data;
    if (eventName === "token") onToken(data.text || "");
    if (eventName === "done") {
      metadata = { ...metadata, ...data };
      complete = true;
    }
    if (eventName === "error") streamError = new Error(data.message || "Generation failed.");
  }
  while (true) {
    const { value, done } = await reader.read();
    buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
    const blocks = buffer.split("\n\n");
    buffer = blocks.pop() || "";
    blocks.forEach(handleEvent);
    if (done) break;
  }
  if (buffer.trim()) handleEvent(buffer);
  if (streamError) throw streamError;
  if (!complete) throw new Error("The token stream ended before completion.");
  return metadata;
}

async function sendMessage(message) {
  if (state.busy || !message.trim()) return;
  elements.welcome.hidden = true;
  if (state.messages.length === 0) elements.messages.replaceChildren();
  const userRow = createMessage("user", message);
  elements.input.value = "";
  elements.count.textContent = "0 / 2000";
  showStatus("The model runs locally. This may take a little while on CPU.");
  const pending = createMessage("assistant", "", { pending: true });
  setBusy(true);

  // Only completed pairs enter the next request. Drop whole pairs to stay
  // within the local API's transcript limit without changing turn order.
  const history = state.messages.slice(-10);
  while (history.some(turn => turn.content.length > 2000) ||
         history.reduce((size, turn) => size + turn.content.length, message.length) > 8000) {
    if (!history.length) break;
    history.splice(0, 2);
  }
  const generation = { id: crypto.randomUUID().replaceAll("-", ""), controller: new AbortController() };
  state.generation = generation;
  const body = JSON.stringify({
    message, history, request_id: generation.id,
    max_new_tokens: Number(elements.responseLength.value),
    temperature: Number(elements.temperature.value),
    top_k: 40, top_p: 0.95,
  });
  const request = accept => fetch("/api/chat", {
    method: "POST", headers: { "Content-Type": "application/json", Accept: accept },
    signal: generation.controller.signal, body,
  });
  let text = "";
  let metadata = {};
  let failure;
  try {
    const response = await request("text/event-stream");
    if (response.ok) {
      metadata = await readChatStream(response, delta => {
        text += delta;
        pending.classList.remove("pending");
        pending.querySelector(".message-bubble").textContent = text;
        elements.messages.scrollTop = elements.messages.scrollHeight;
      });
    } else {
      const result = await response.json().catch(() => null);
      // Older servers explicitly reject streaming before running the model.
      // No other failure is safe to retry as a second generation.
      if (generation.stopping || response.status !== 409 || result?.error?.code !== "streaming_unavailable") {
        throw new Error(result?.error?.message || "Generation failed.");
      }
      generation.legacy = true;
      elements.send.querySelector("span:first-child").textContent = "Generating";
      const fallback = await request("application/json");
      metadata = await fallback.json();
      if (!fallback.ok || typeof metadata?.reply !== "string") {
        throw new Error(metadata?.error?.message || "Generation failed.");
      }
      if (!generation.stopping) text = metadata.reply;
    }
  } catch (error) {
    failure = error;
  } finally {
    pending.remove();
    state.generation = null;
    elements.stop.disabled = false;
    setBusy(false);
    elements.input.focus();
  }

  const stopped = generation.stopping || metadata?.cancelled === true;
  const reply = text.trim();
  if (!reply) {
    userRow.remove();
    if (!state.messages.length) renderHistory();
    elements.input.value = message;
    elements.count.textContent = message.length + " / 2000";
    if (stopped) showStatus(generation.legacy ? "Stopped waiting. The model may finish locally." : "Generation stopped.");
    else showStatus(failure?.message || "The model ended without producing visible text.", true);
    return;
  }
  state.messages.push({ role: "user", content: message }, { role: "assistant", content: reply });
  addFeedback(createMessage("assistant", reply));
  if (failure && !stopped) {
    showStatus(`Partial response kept · ${failure.message || "stream ended"}`, true);
    return;
  }
  const speed = Number.isFinite(metadata.tokens_per_second) ? ` · ${metadata.tokens_per_second.toFixed(1)} tokens/s` : "";
  showStatus(`${stopped ? "Generation stopped" : "Generated locally"} · seed ${metadata.seed ?? "—"} · used ${metadata.context_tokens ?? "—"}/${metadata.context_length ?? "—"} context tokens${speed}`);
}

async function stopGeneration() {
  const generation = state.generation;
  if (!generation || generation.stopping) return;
  generation.stopping = true;
  elements.stop.disabled = true;
  showStatus("Stopping generation…");
  if (generation.legacy) {
    generation.controller.abort();
    return;
  }
  try {
    const response = await fetch("/api/chat/stop", {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify({ request_id: generation.id }),
    });
    if (!response.ok) generation.controller.abort();
  } catch {
    generation.controller.abort();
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
elements.stop.addEventListener("click", stopGeneration);
elements.temperature.addEventListener("input", () => {
  elements.temperatureValue.value = Number(elements.temperature.value).toFixed(1);
  elements.temperatureValue.textContent = Number(elements.temperature.value).toFixed(1);
});
elements.responseLength.addEventListener("input", () => {
  const label = `${elements.responseLength.value} tokens`;
  elements.responseLengthValue.value = label;
  elements.responseLengthValue.textContent = label;
});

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
let languageSnapshots = [];
let plottedGeneration = null;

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
  if (data.education && data.generation !== plottedGeneration) loadLanguageProgress();
  learningToggle.hidden = data.managed === true;
  learningToggle.disabled = learningToggle.hidden;
  learningPaused = data.paused;
  learningToggle.textContent = learningPaused ? "Resume learning" : "Pause learning";
  const committee = data.protocol === 5;
  const accepted = data.history.filter(event => ["activate", "synchronize", "committee"].includes(event.action));
  const active = accepted.find(event => event.generation === data.generation);
  const loss = active?.losses?.[0]?.[0];
  const worker = data.worker;
  const phase = worker?.status?.replaceAll("_", " ") || "worker not started";
  const parts = [data.generation == null ? "Awaiting a checkpoint" : `Generation ${data.generation}`,
    `${accepted.length} accepted rounds`];
  if (committee) {
    parts[1] = data.approved_rounds == null ? "Awaiting committee history" : data.approved_rounds + " committee-approved rounds";
    if (data.rolled_back) parts.push("Local rollback · retained verified history through V" + data.verified_height);
    if (data.proof_status === "invalid") parts[1] = "Invalid committee proof · approval history hidden";
    if (data.proof_status === "seed") parts.push(data.rolled_back ? "Authorized seed" : "Authorized seed · awaiting first committee result");
    if (data.proof_status === "verified" && active) {
      parts.push(active.final_votes + " of " + data.panel_size + " final signatures verified",
        active.incorporated + " contributions incorporated from " + active.included_groups + " groups");
    }
  }
  if (data.network && data.generation == null) updateNetworkStatus(data.network);
  const sync = data.synchronization;
  syncNow.hidden = !sync || committee;
  if (sync) {
    syncNow.textContent = ["error", "provider_unavailable"].includes(sync.status) ? "Retry synchronization"
      : data.generation == null ? "Recover model state" : "Synchronize now";
    if (sync.participant_role) parts.push(sync.participant_role);
    if (committee && sync.serves_checkpoints === true) parts.push("Checkpoint serving enabled");
    if (sync.status) parts.push(sync.status.replaceAll("_", " "));
    if (sync.latest_generation != null) parts.push(`verified network generation ${sync.latest_generation}`);
    if (sync.duration_seconds > 0 && sync.transferred_bytes > 0) {
      parts.push("Last checkpoint transfer " + (sync.transferred_bytes / 1048576 / sync.duration_seconds).toFixed(2) + " MiB/s");
    }
    if (sync.total_bytes > 0) parts.push(`download ${Math.floor(100 * sync.received_bytes / sync.total_bytes)}%`);
    if (committee && sync.available_providers?.length) parts.push(sync.available_providers.length + " checkpoint providers observed");
    else if (sync.available_providers?.length) parts.push(`${sync.available_providers.length} checkpoint providers contacted`);
    if (sync.storage_bytes != null) parts.push(`cache ${(sync.storage_bytes / 1048576).toFixed(1)} MiB`);
    if (sync.last_successful_sync) parts.push(`last sync ${new Date(1000 * sync.last_successful_sync).toLocaleString()}`);
    if (sync.message) parts.push(sync.message);
  }
  if (data.parent_model_id) parts.push(`parent ${data.parent_model_id.slice(0, 19)}…`);
  if (loss) parts.push(`loss ${loss.parent_loss.toFixed(4)} → ${loss.candidate_loss.toFixed(4)}`);
  if (worker?.participant_role) parts.push(worker.participant_role);
  if (Number.isSafeInteger(data.network?.sampled_peers)) {
    parts.push(`${data.network.known_profiles} profiles observed here including this node`,
      `${data.network.connected_nodes - 1} of ${data.network.sampled_peers} sampled peers reachable`);
  }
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
  const rejection = entries.find(([, row]) => row.status === "rejected" && row.reason);
  if (rejection) parts.push("Rejection: " + rejection[1].reason.slice(0, 180));
  if (Number.isInteger(worker?.approvals)) parts.push(`${worker.approvals}/2 approvals`);
  if (data.history.at(-1)?.action === "rollback") parts.push("rolled back");
  if (!data.managed) parts.push(learningPaused ? "paused" : phase);
  if (!learningPaused && worker?.next_round_at) {
    parts.push(`next round after ${new Date(worker.next_round_at * 1000).toLocaleTimeString()}`);
  }
  if (!data.managed && !learningPaused && worker?.message) parts.push(worker.message);
  learningStatus.textContent = parts.join(" · ");
  const history = document.querySelector("#generation-history");
  const historyText = document.querySelector("#generation-history-text");
  history.hidden = accepted.length === 0 && entries.length === 0;
  historyText.textContent = [
    `Local model ${data.model_id || "pending"}`,
    `Local checkpoint ${data.checkpoint_id || "pending"}`,
    `Verified network model ${sync?.model_id || sync?.last_sync_model_id || "pending"}`,
    ...entries.map(([id, entry]) => `${entry.contribution_id || id} · ${entry.agent} · ${entry.status.replaceAll("_", " ")} · ${entry.reason || (entry.losses || []).map(loss => loss.candidate_loss.toFixed(6)).join(", ")}`),
    ...(committee && data.approved_rounds > accepted.length ? ["Showing the last " + accepted.length + " approved generations"] : []),
    ...accepted.map(event => {
      const value = event.losses?.[0]?.[0]?.candidate_loss;
      const details = [`Generation ${event.generation} · ${event.model_id}${value == null ? "" : ` · loss ${value.toFixed(6)}`}`];
      if (event.parent_model_id) details.push(`Parent ${event.parent_model_id}`);
      if (event.action === "committee") {
        const method = event.level == null ? "certified prefix tree" : "reduction level " + event.level;
        details.push(event.included_groups + " groups · " + method + " · " +
          event.incorporated + " incorporated contributions",
          "Verified signatures · root " + event.root_votes + " · final " + event.final_votes +
          " of " + data.panel_size + " (" + data.quorum + " required)");
      }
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

const progressStatus = document.querySelector("#progress-status");
const progressCards = document.querySelector("#progress-cards");
const progressChart = document.querySelector("#progress-chart");
const progressMetricSelector = document.querySelector("#progress-metric");
const evolutionCase = document.querySelector("#evolution-case");
const evolutionResults = document.querySelector("#evolution-results");
const svgNamespace = "http://www.w3.org/2000/svg";

function svgElement(name, attributes = {}) {
  const element = document.createElementNS(svgNamespace, name);
  for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, String(value));
  return element;
}

function progressMetric(label, value) {
  const card = document.createElement("div");
  card.className = "progress-metric";
  const title = document.createElement("span");
  title.textContent = label;
  const content = document.createElement("strong");
  content.textContent = value;
  card.append(title, content);
  progressCards.append(card);
}

function renderProgressChart(snapshots, metricKey = progressMetricSelector.value) {
  progressChart.replaceChildren();
  const definitions = {
    validation_bits_per_byte: { label: "Independent holdout bits per byte · lower is better across tokenizer lineages", field: "validation_bits_per_byte" },
    validation_perplexity: { label: "Independent holdout perplexity · compare within the same tokenizer lineage", field: "validation_perplexity", group: "tokenizer_id" },
    validation_loss: { label: "Independent holdout token loss · compare within the same tokenizer lineage", field: "validation_loss", group: "tokenizer_id" },
    training_loss: { label: "Training loss · lines are separated by training objective", field: "training_loss", group: "training_objective" },
  };
  if (metricKey.startsWith("approved-")) {
    definitions[metricKey] = { label: "Approved token loss · lower is better", field: metricKey };
  }
  const accuracyCategory = metricKey.startsWith("accuracy:") ? metricKey.slice("accuracy:".length) : null;
  const definition = accuracyCategory
    ? { label: `${accuracyCategory.replaceAll("_", " ")} exact-match accuracy`, accuracyCategory }
    : definitions[metricKey] || definitions.validation_bits_per_byte;
  const values = snapshots.map((item, index) => {
    const raw = accuracyCategory ? item.category_metrics?.[accuracyCategory]?.accuracy : item[definition.field];
    return { item, index, value: raw };
  }).filter(point => Number.isFinite(point.value));
  const width = 720;
  const height = 240;
  const left = 55;
  const right = 18;
  const top = 20;
  const bottom = 45;
  const plotWidth = width - left - right;
  const plotHeight = height - top - bottom;
  for (let index = 0; index <= 4; index += 1) {
    const y = top + plotHeight * index / 4;
    progressChart.append(svgElement("line", { x1: left, y1: y, x2: width - right, y2: y, class: "chart-grid" }));
  }
  const title = svgElement("text", { x: left, y: 13, class: "chart-label" });
  title.textContent = definition.label;
  progressChart.append(title);
  if (!values.length) {
    const empty = svgElement("text", { x: width / 2, y: height / 2, "text-anchor": "middle", class: "chart-label" });
    empty.textContent = "No values for this metric in configured snapshots";
    progressChart.append(empty);
    return;
  }
  const groups = new Map();
  for (const point of values) {
    const group = definition.group ? String(point.item[definition.group] || "unknown lineage") : "all snapshots";
    if (!groups.has(group)) groups.set(group, []);
    groups.get(group).push(point);
  }
  const minimum = Math.min(...values.map(point => point.value));
  const maximum = Math.max(...values.map(point => point.value));
  const range = maximum === minimum ? Math.max(Math.abs(minimum) * 0.1, 0.1) : maximum - minimum;
  const chartMinimum = maximum === minimum ? minimum - range / 2 : minimum;
  const chartMaximum = maximum === minimum ? maximum + range / 2 : maximum;
  const colorClasses = ["", "-secondary", "-tertiary"];
  for (const [groupIndex, [group, groupValues]] of [...groups.entries()].entries()) {
    const points = groupValues.map(point => {
      const x = snapshots.length === 1 ? left + plotWidth / 2 : left + plotWidth * point.index / (snapshots.length - 1);
      const y = top + plotHeight * (chartMaximum - point.value) / (chartMaximum - chartMinimum);
      return { ...point, x, y };
    });
    const colorClass = colorClasses[groupIndex % colorClasses.length];
    if (points.length > 1) {
      progressChart.append(svgElement("polyline", {
        points: points.map(point => `${point.x},${point.y}`).join(" "), class: `chart-line${colorClass}`,
      }));
    }
    for (const point of points) {
      const circle = svgElement("circle", { cx: point.x, cy: point.y, r: 5, class: `chart-point${colorClass}` });
      const tooltip = svgElement("title");
      tooltip.textContent = `${point.item.stage_label} · ${group}: ${point.value.toFixed(3)}`;
      circle.append(tooltip);
      progressChart.append(circle);
      if (point.index % Math.ceil(snapshots.length / 8) && point.index !== snapshots.length - 1) continue;
      const label = svgElement("text", { x: point.x, y: height - 19, "text-anchor": "middle", class: "chart-label" });
      label.textContent = point.item.stage_label.replace("After ", "").replace(" training", "");
      progressChart.append(label);
    }
  }
  for (let index = 0; index <= 4; index += 1) {
    const value = chartMaximum - (chartMaximum - chartMinimum) * index / 4;
    const label = svgElement("text", { x: left - 7, y: top + plotHeight * index / 4 + 3, "text-anchor": "end", class: "chart-label" });
    label.textContent = value.toFixed(range < 0.5 ? 3 : 1);
    progressChart.append(label);
  }
}

function renderEvolution() {
  evolutionResults.replaceChildren();
  const selected = evolutionCase.value;
  if (!selected) return;
  for (const snapshot of languageSnapshots) {
    const output = (snapshot.outputs || []).find(item => String(item.case_id) === selected);
    if (!output) continue;
    const card = document.createElement("article");
    card.className = "evolution-card";
    const heading = document.createElement("strong");
    const generation = snapshot.generation == null ? "isolated experiment" : `generation ${snapshot.generation}`;
    heading.textContent = `${snapshot.stage_label} · ${generation}`;
    const prompt = (output.messages || []).filter(message => message.role === "user").at(-1)?.content || "";
    const question = document.createElement("p");
    question.textContent = `Prompt: ${prompt}`;
    const response = document.createElement("p");
    response.textContent = `Velveteen: ${output.response || "(empty response)"}`;
    card.append(heading, question, response);
    evolutionResults.append(card);
  }
}

function showApprovedProgress(record) {
  plottedGeneration = record.generation;
  progressCards.replaceChildren();
  progressStatus.textContent = record.series.length
    ? (record.protocol === 5 ? "Approved model history · verified committee certificates"
      : "Approved model history · two validator signatures per generation")
    : "The first approved generation will add a baseline and its new validation scores.";
  if (record.rolled_back) progressStatus.textContent = "Local rollback · showing the selected model through V" +
    record.generation + " · verified certificates retained through V" + record.verified_height;
  progressMetric("Approved generation", "V" + record.generation);
  progressMetric("Educational stage", record.stage + " · " + record.subject);
  progressMetric("Incorporated input tokens", record.approved_tokens.toLocaleString());
  progressMetric("Next evaluation", record.next_evaluation?.toLocaleString() || "All targets reached");
  const previous = progressMetricSelector.value;
  progressMetricSelector.replaceChildren();
  record.losses.forEach((row, i) => {
    const label = "Holdout " + (i + 1) + " · " + row.dataset_id.slice(7, 17);
    progressMetricSelector.add(new Option(label, "approved-" + i));
    progressMetric(label, row.parent_loss.toFixed(4) + " → " + row.candidate_loss.toFixed(4));
  });
  if (previous.startsWith("approved-") && record.losses.length) progressMetricSelector.value = previous;
  languageSnapshots = record.series.map(([generation, losses]) => ({
    stage_label: "V" + generation, ...Object.fromEntries(losses.map((loss, i) => ["approved-" + i, loss])),
  }));
  document.querySelector(".evolution").hidden = true;
  document.querySelector(".progress-footnote").textContent =
    "Up to 100 checkpoint measurements from local approval certificates. Lower loss means better next-token prediction on that holdout.";
  document.querySelector(".progress-chart-wrap").hidden = !languageSnapshots.length;
  document.querySelector(".progress-chart-control").hidden = !languageSnapshots.length;
  if (languageSnapshots.length) renderProgressChart(languageSnapshots, progressMetricSelector.value);
}

async function loadLanguageProgress() {
  try {
    const response = await fetch("/api/language-progress", { headers: { Accept: "application/json" } });
    if (!response.ok) throw new Error("Could not load local language snapshots.");
    const data = await response.json();
    if (data.education) return showApprovedProgress(data.education);
    const stageOrder = { random_initialization: 0, after_general_language_pretraining: 1, after_supervised_conversation_training: 2 };
    languageSnapshots = (data.snapshots || []).sort((a, b) => {
      const byDate = String(a.created_utc || "").localeCompare(String(b.created_utc || ""));
      return byDate || (stageOrder[a.stage] ?? 9) - (stageOrder[b.stage] ?? 9);
    });
    progressCards.replaceChildren();
    if (!languageSnapshots.length) {
      progressStatus.textContent = data.configured
        ? "No valid experiment snapshots found. Add report JSON files to the configured local directory."
        : "No genuine language-training snapshots are configured. Start the dashboard with --language-progress-dir to show local reports.";
      renderProgressChart([], progressMetricSelector.value);
      evolutionCase.replaceChildren(new Option("No evaluation snapshots", ""));
      evolutionCase.disabled = true;
      evolutionResults.replaceChildren();
      return;
    }
    const latest = languageSnapshots.at(-1);
    progressStatus.textContent = `${languageSnapshots.length} reproducible stage snapshots · ${data.network?.connected_contributors ?? 0} reachable contributors · reports remain local to this machine`;
    const activeGeneration = data.active_generation?.generation;
    progressMetric("Active network model", Number.isInteger(activeGeneration) ? `Generation ${activeGeneration}` : "No active registered model");
    progressMetric("Experiment checkpoint", latest.generation == null ? "Isolated experiment" : `Generation ${latest.generation}`);
    const curriculum = data.curriculum || {};
    const curriculumStage = curriculum.current_stage;
    progressMetric("Current educational stage", curriculumStage?.title || "Not recorded");
    progressMetric("Experiment phase", latest.stage_label);
    if (Array.isArray(curriculumStage?.subjects) && curriculumStage.subjects.length) {
      progressMetric("Active subjects", curriculumStage.subjects.join(", "));
    }
    progressMetric("Trainable parameters", Number.isFinite(latest.parameters) ? latest.parameters.toLocaleString() : "—");
    progressMetric("Tokenizer vocabulary", Number.isFinite(latest.vocabulary_size) ? latest.vocabulary_size.toLocaleString() : "—");
    const trainingTokens = Number.isFinite(curriculum.total_training_tokens) ? curriculum.total_training_tokens : latest.tokens_processed;
    const trainingDocuments = Number.isFinite(curriculum.training_documents_processed) ? curriculum.training_documents_processed : latest.training_documents_seen;
    progressMetric("Training tokens", Number.isFinite(trainingTokens) ? trainingTokens.toLocaleString() : "—");
    progressMetric("Training documents reached", Number.isFinite(trainingDocuments)
      ? `${trainingDocuments.toLocaleString()}${Number.isFinite(latest.training_documents_available) ? ` / ${latest.training_documents_available.toLocaleString()}` : ""}`
      : "Not recorded");
    if (typeof latest.training_document_coverage_complete === "boolean") {
      progressMetric("Document coverage", latest.training_document_coverage_complete
        ? "Every training document was sampled"
        : "Training ended before every document was sampled");
    }
    if (Array.isArray(curriculum.assignments) && curriculum.assignments.length) {
      progressMetric("Curriculum document coverage", curriculum.document_coverage_complete === false
        ? "Partial across recorded training shards"
        : "Complete across recorded training shards");
    }
    progressMetric("Training time", Number.isFinite(latest.training_hours) ? `${latest.training_hours.toFixed(2)} h` : "Not recorded");
    progressMetric("Last interval rate", Number.isFinite(latest.training_tokens_per_second) ? `${latest.training_tokens_per_second.toFixed(1)} tok/s` : "Not recorded");
    progressMetric("Independent holdout", Number.isFinite(latest.validation_perplexity)
      ? `${latest.validation_perplexity.toFixed(2)} ppl · ${Number.isFinite(latest.validation_loss) ? `${latest.validation_loss.toFixed(3)} nll · ` : ""}${Number.isFinite(latest.validation_bits_per_byte) ? `${latest.validation_bits_per_byte.toFixed(2)} bits/byte` : "bits/byte not recorded"}`
      : "Not recorded");
    for (const [category, metric] of Object.entries(latest.category_metrics || {})) {
      progressMetric(`${category} exact match`, `${(100 * metric.accuracy).toFixed(0)}% · ${metric.matches}/${metric.cases}`);
    }
    const rejectedRegressions = Object.values(curriculum.stage_evaluations || {})
      .reduce((count, result) => count + (Array.isArray(result.regressions) ? result.regressions.length : 0), 0);
    if (curriculum.current_stage) progressMetric("Recorded retention regressions", String(rejectedRegressions));
    renderProgressChart(languageSnapshots, progressMetricSelector.value);
    const cases = new Map();
    for (const snapshot of languageSnapshots) {
      for (const output of snapshot.outputs || []) {
        if (!cases.has(String(output.case_id))) {
          const prompt = (output.messages || []).filter(message => message.role === "user").at(-1)?.content || String(output.case_id);
          cases.set(String(output.case_id), prompt);
        }
      }
    }
    evolutionCase.replaceChildren();
    for (const [id, prompt] of cases) evolutionCase.add(new Option(prompt.slice(0, 110), id));
    evolutionCase.disabled = cases.size === 0;
    renderEvolution();
  } catch (error) {
    progressStatus.textContent = error.message || "Could not load local language snapshots.";
  }
}

document.querySelector("#refresh-progress").addEventListener("click", loadLanguageProgress);
progressMetricSelector.addEventListener("change", () => renderProgressChart(languageSnapshots, progressMetricSelector.value));
evolutionCase.addEventListener("change", renderEvolution);
loadLanguageProgress();
