"use strict";
// This isolated world owns the few native buttons. Page code gets no Node or IPC API.
const { ipcRenderer } = require("electron");
const byId = id => document.getElementById(id);
function click(element, action) {
  element.addEventListener("click", event => {
    if (event.isTrusted) ipcRenderer.send("desktop:action", action);
  });
}

function installDashboard(mode, image) {
  if (byId("desktop-mode")) return;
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
  const hint = document.createElement("p");
  hint.className = "desktop-hint";
  hint.textContent = sharing
    ? "Holochain can replicate expert shards while connected. Disconnecting stops training and exchange."
    : "Peer sharing is off. Training can still download approved books with your consent.";
  document.querySelector(".nav-item.active").after(control, hint);
  document.querySelector(".privacy-card p").textContent =
    "Closing this window stops training and keeps your saved model. Chat transcripts aren’t saved.";
  document.querySelector(".sidebar-footer").lastElementChild.textContent = "v0.1.3-alpha";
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
    byId("status").textContent = view.message;
    document.querySelector(".progress").hidden = failed;
    byId("actions").hidden = !failed && view.mode !== "share";
    byId("retry").hidden = !failed;
    byId("offline").hidden = view.mode !== "share";
    byId("quit").hidden = !failed;
  } else if (view.state === "ready") installDashboard(view.mode, image);
});

window.addEventListener("DOMContentLoaded", () => {
  if (location.protocol === "file:") {
    click(byId("retry"), "retry");
    click(byId("offline"), "local");
    click(byId("quit"), "quit");
  }
  ipcRenderer.send("desktop:loaded");
});
