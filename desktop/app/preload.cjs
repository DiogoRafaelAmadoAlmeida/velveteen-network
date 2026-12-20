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
  const logo = document.createElement("img");
  logo.src = image;
  logo.className = "desktop-icon";
  logo.alt = "";
  document.querySelector(".brand-mark").replaceWith(logo);
  if (mode === "parallel") {
    byId("version").textContent = "v" + version;
    byId("desktop-back").hidden = false;
    click(byId("desktop-back"), "switch");
    return;
  }
  const sharing = mode === "share";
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
  distributed.setAttribute("aria-label", "Online chat · Distributed model");
  const label = document.createElement("span");
  label.textContent = "Online chat";
  const subtitle = document.createElement("small");
  subtitle.textContent = "Distributed model";
  label.append(subtitle);
  distributed.append(label);
  click(distributed, "parallel");
  const hint = document.createElement("p");
  hint.className = "desktop-hint";
  hint.textContent = sharing
    ? "Holochain can copy model components while connected. Disconnecting stops training and exchange."
    : "Peer sharing is off. Training can still download approved books with your consent.";
  const local = document.querySelector(".nav-item.active");
  local.querySelector(".nav-icon + span").textContent = "Private local chat";
  local.before(distributed);
  local.after(control, hint);
  document.querySelector(".intro-copy").textContent =
    "Choose Online chat to use the latest shared model available from other computers. Private local chat uses the checkpoint on this computer.";
  document.querySelector(".privacy-card p").textContent =
    "Closing this window stops training and keeps your saved model. Chat transcripts aren’t saved.";
  document.querySelector(".sidebar-footer").lastElementChild.textContent = "v" + version;
  document.querySelector(".brand").addEventListener("click", event => {
    event.preventDefault();
    window.scrollTo({ top: 0 });
  });
  local.addEventListener("click", () => byId("message-input").focus());
  document.title = "Velveteen Network";
}

ipcRenderer.on("desktop:state", (_event, view, image) => {
  if (location.protocol === "file:") {
    const failed = view.state === "error";
    document.querySelector(".version").textContent = "DESKTOP · " + view.version;
    document.querySelector("footer").textContent = view.mode === "parallel"
      ? "Your computer helps run the shared model. Only send public text."
      : "Choose Online chat for the shared model or keep your prompts in private local chat.";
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
