"use strict";
// Used only by --desktop-smoke-test in a fresh temporary profile. The prompt
// and generated reply stay on this machine and are never written to CI logs.
module.exports = async function run(window) {
  const result = await window.webContents.executeJavaScript("(" + verifyPage.toString() + ")()");
  if (result !== "ok") throw new Error("Onboarding test did not complete");
};

async function verifyPage() {
  const get = id => document.getElementById(id);
  const api = async path => (await fetch("/api/" + path)).json();
  async function waitFor(predicate, message, attempts = 320) {
    for (let count = 0; count < attempts; count++) {
      if (await predicate()) return;
      await new Promise(resolve => setTimeout(resolve, 250));
    }
    throw new Error(message);
  }
  const health = await api("health");
  const training = await api("training");
  if (health.status !== "ready" || health.step !== 20 || health.generation !== 0 ||
      !training.evolution || !training.internet_education || !training.book_discovery ||
      training.experts?.active !== 0 || training.experts.damaged ||
      training.sharing || training.job.status !== "idle" ||
      health.checkpoint_id !== "sha256:4fa8211f7c4985468af30552d0fccaca1acaa5bde3e9871035fe82beac3d8da1") {
    throw new Error("Unexpected initial profile or seed");
  }
  // Verify the opt-in entry point without publishing a profile or joining a network.
  await waitFor(() => get("desktop-mode") && get("peer-state").textContent === "Peer sharing off" &&
    get("desktop-parallel")?.getAttribute("aria-label") === "Online chat · Distributed model" && !get("desktop-parallel").disabled &&
    get("desktop-parallel").getClientRects().length &&
    get("desktop-parallel").nextElementSibling?.textContent.includes("Private local chat"), "Missing desktop controls");
  if (window.require || window.process || window.ipcRenderer || get("share-consent").checked ||
      !get("training-button").disabled || getComputedStyle(document.querySelector(".join-action-row")).display !== "none") {
    throw new Error("Check sandbox, consent or desktop interface");
  }
  get("response-length-setting").value = "16";
  get("message-input").value = "Once upon a time";
  get("message-input").dispatchEvent(new Event("input", { bubbles: true }));
  get("composer-form").requestSubmit();
  await waitFor(() => document.querySelector(".message-row.assistant:not(.pending) .message-bubble")?.textContent.trim(),
    "No visible answer from packaged model");
  if ((await api("training")).job.status !== "idle") throw new Error("Unexpected learning during chat");
  if (document.querySelector(".message-feedback") ||
      document.querySelector("#expert-status:not([hidden])") ||
      !get("training-description").textContent.includes("gutenberg.pglaf.org") ||
      !document.querySelector(".share-consent span").textContent.includes("new English books")) {
    throw new Error("Unexpected feedback controls or missing download disclosure");
  }
  // Exercise the shipped checkbox, button, API, HTTPS adapter and Stop together.
  get("share-consent").click();
  get("training-button").click();
  await waitFor(async () => {
    const job = (await api("training")).job;
    if (job.status === "failed") throw new Error(job.message);
    return job.reader?.status === "downloaded" && /^pg-book-\d+$/.test(job.reader.key) &&
      get("reader-title").textContent.includes(job.reader.title) && !get("reader-progress").hidden &&
      get("reader-detail").textContent.includes("Verified download") &&
      get("training-button").textContent.includes("Stop training now") && !get("training-button").disabled;
  }, "Train did not discover, fetch and verify a book", 960);
  get("training-button").click();
  await waitFor(async () => (await api("training")).job.status === "cancelled",
    "Stop did not end internet learning");
  return "ok";
}
