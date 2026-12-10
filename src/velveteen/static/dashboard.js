const state = {
  messages: [],
  busy: false,
  contextLength: null,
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
    elements.modelStep.textContent = `Checkpoint · step ${health.step}`;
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

function updateNetworkStatus(network) {
  const connected = Number.isSafeInteger(network?.connected_nodes) && network.connected_nodes >= 0
    ? network.connected_nodes
    : 0;
  const online = network?.status === "online";
  elements.connectedNodes.textContent = connected.toLocaleString();
  elements.networkDot.classList.toggle("online", online);
  elements.networkDot.classList.toggle("offline", !online);
  elements.networkBadge.title = online
    ? "This node and trusted peers responding on the same training checkpoint."
    : "Peer node is offline or its status has expired. Start `velveteen peer run` to publish live node status.";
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

document.querySelectorAll(".suggestion").forEach((button) => {
  button.addEventListener("click", () => {
    elements.input.value = button.textContent.trim();
    elements.count.textContent = `${elements.input.value.length} / 2000`;
    elements.input.focus();
  });
});

renderHistory();
loadHealth();
