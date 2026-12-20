"use strict";
// This isolated world owns the few native buttons. Page code gets no Node or IPC API.
const { ipcRenderer } = require("electron");
const byId = id => document.getElementById(id);
function click(element, action) {
  element.addEventListener("click", event => {
    if (event.isTrusted) ipcRenderer.send("desktop:action", action);
  });
}

function element(tag, className, text) {
  const item = document.createElement(tag);
  item.className = className;
  if (text) item.textContent = text;
  return item;
}

// Keep the original live elements, status regions and form handlers from
// the web dashboard. The renderer never receives access to Electron APIs.
let installed = false;
function installDashboard(image, version) {
  if (installed) return;
  installed = true;
  document.body.classList.add("desktop-shared");

  const rail = document.querySelector("header .wrap");
  rail.className = "rail";
  const logo = element("img", "desktop-icon");
  logo.src = image;
  logo.alt = "";
  const wordmark = element("span", "brand-copy");
  wordmark.append(element("strong", "", "velveteen"), element("small", "", "NETWORK · DESKTOP"));
  const brand = rail.querySelector(".brand");
  brand.replaceChildren(logo, wordmark);

  const chat = element("button", "nav-item");
  chat.id = "desktop-parallel";
  chat.type = "button";
  chat.setAttribute("aria-current", "page");
  chat.setAttribute("aria-label", "Online chat · Distributed model");
  const label = element("span", "", "Online chat");
  label.append(element("small", "", "Distributed model"));
  chat.append(label);
  chat.addEventListener("click", () => byId("prompt").focus());

  const status = element("section", "model-card");
  const depth = element("dl", "depth");
  depth.append(byId("generation").parentElement);
  status.append(byId("connection"), depth, document.querySelector(".generation-context"));

  const privacy = element("section", "privacy-card");
  privacy.append(element("strong", "", "Use public text only"),
    element("p", "", "Intermediate values sent to other computers can reveal your prompt."));
  const disconnect = element("button", "nav-item", "Disconnect and quit");
  disconnect.id = "desktop-disconnect";
  disconnect.type = "button";
  click(disconnect, "quit");
  const footer = element("div", "sidebar-footer");
  byId("version").textContent = "v" + version;
  footer.append(element("span", "preview-tag", "DESKTOP ALPHA"), byId("version"));
  rail.replaceChildren(brand, element("div", "sidebar-label", "WORKSPACE"), chat,
    element("div", "sidebar-label section-gap", "MODEL STATUS"), status,
    element("div", "sidebar-spacer"), privacy, disconnect, footer);

  const title = document.querySelector("h1");
  title.before(element("p", "eyebrow", "SHARED MODEL · HOLOCHAIN"));
  title.replaceChildren("Online ", element("em", "", "chat"));
}

ipcRenderer.on("desktop:state", (_event, view, image) => {
  if (location.protocol === "file:") {
    const consent = view.state === "consent";
    document.body.dataset.state = view.state;
    document.querySelector(".version").textContent = "DESKTOP · v" + view.version;
    byId("permissions").hidden = !consent;
    byId("join").hidden = !consent;
    byId("retry").hidden = view.state !== "error";
    byId("status").textContent = view.message;
    document.querySelector(".progress").hidden = view.state !== "starting";
  } else if (view.state === "ready" && view.mode === "parallel") {
    installDashboard(image, view.version);
  }
});

window.addEventListener("DOMContentLoaded", () => {
  if (location.protocol === "file:") {
    click(byId("join"), "join");
    click(byId("retry"), "retry");
    click(byId("quit"), "quit");
  }
  ipcRenderer.send("desktop:loaded");
});
