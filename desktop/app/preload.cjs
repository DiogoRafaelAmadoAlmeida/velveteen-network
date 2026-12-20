"use strict";
// This isolated world owns the few native buttons. Page code gets no Node or IPC API.
const { ipcRenderer } = require("electron");
const byId = id => document.getElementById(id);
function click(element, action) {
  element.addEventListener("click", event => {
    if (event.isTrusted) ipcRenderer.send("desktop:action", action);
  });
}

let installed = false;
function installDashboard(mode, image, version) {
  if (installed) return;
  installed = true;
  if (mode === "parallel") {
    byId("desktop-back").hidden = false;
    click(byId("desktop-back"), "switch");
    return;
  }
  const sharing = mode === "share";
  const logo = document.createElement("img");
  logo.src = image;
  logo.className = "desktop-icon";
  logo.alt = "";
  document.querySelector(".brand-mark").replaceWith(logo);
  document.querySelector(".brand-copy small").textContent = "NETWORK · DESKTOP";
  const control = document.createElement("button");
  control.id = "desktop-mode";
  control.type = "button";
  control.className = "nav-item";
  control.textContent = sharing ? "Disconnect Holochain" : "Connect to Holochain";
  click(control, "switch");
  const distributed = document.createElement("button");
  distributed.id = "desktop-parallel";
  distributed.type = "button";
  distributed.className = "nav-item";
  distributed.textContent = "Distributed model";
  click(distributed, "parallel");
  const hint = document.createElement("p");
  hint.className = "desktop-hint";
  hint.textContent = sharing
    ? "Holochain can replicate expert shards while connected. Disconnecting stops training and exchange."
    : "Peer sharing is off. Training can still download approved books with your consent.";
  document.querySelector(".nav-item.active").after(control, distributed, hint);
  document.querySelector(".privacy-card p").textContent =
    "Closing this window stops training and keeps your saved model. Chat transcripts aren’t saved.";
  document.querySelector(".sidebar-footer").lastElementChild.textContent = "v" + version;
  document.querySelector(".brand").addEventListener("click", event => {
    event.preventDefault();
    window.scrollTo({ top: 0 });
  });
  document.querySelector(".nav-item.active").addEventListener("click", () => byId("message-input").focus());
  document.title = "Velveteen Network";
}

ipcRenderer.on("desktop:state", (_event, view, image) => {
  if (location.protocol === "file:") {
    const failed = view.state === "error";
    document.querySelector(".version").textContent = "DESKTOP · " + view.version;
    document.querySelector("footer").textContent = view.mode === "parallel"
      ? "Distributed model participants may learn what you type. Keep prompts public."
      : "Chat stays on this computer. Training starts only when you choose it.";
    byId("status").textContent = view.message;
    document.querySelector(".progress").hidden = failed;
    byId("actions").hidden = !failed && view.mode === "local";
    byId("retry").hidden = !failed;
    byId("offline").hidden = view.mode === "local";
    byId("quit").hidden = !failed;
  } else if (view.state === "ready") installDashboard(view.mode, image, view.version);
});

window.addEventListener("DOMContentLoaded", () => {
  if (location.protocol === "file:") {
    click(byId("retry"), "retry");
    click(byId("offline"), "local");
    click(byId("quit"), "quit");
  }
  ipcRenderer.send("desktop:loaded");
});
