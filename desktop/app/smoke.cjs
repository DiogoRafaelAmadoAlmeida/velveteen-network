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
  const pool = await api("pool");
  if (health.status !== "ready" || !health.parallel || !pool.connected || pool.peers !== 1 ||
      pool.model.generation !== 0 || pool.network_generation !== 0 || pool.job.status !== "idle" ||
      pool.readers !== 0 || !pool.model.placements.every(row => row.length === 1 && row[0] === pool.agent)) {
    throw new Error("Unexpected initial shared model or reader");
  }
  await waitFor(() => get("desktop-disconnect")?.getClientRects().length &&
    get("desktop-parallel")?.getAttribute("aria-current") === "page" &&
    get("generation").innerText === "0" && get("chat-generation").innerText === "0" &&
    get("generation").getClientRects().length && get("chat-generation").getClientRects().length &&
    getComputedStyle(document.querySelector(".rail")).display === "flex", "Missing shared dashboard");
  if (window.require || window.process || window.ipcRenderer || get("desktop-mode") || get("desktop-back") ||
      get("consent").open || !get("stop").hidden || get("train").disabled ||
      document.documentElement.scrollWidth > document.documentElement.clientWidth + 1 ||
      !get("detail").textContent.includes("gutenberg.pglaf.org")) {
    throw new Error("Check sandbox, layout or network and reader consent");
  }
  get("prompt").value = "Once upon a time";
  get("prompt").dispatchEvent(new Event("input", { bubbles: true }));
  get("composer").requestSubmit();
  await waitFor(() => document.querySelector(".message.answer .revision")?.title === pool.model.revision &&
    document.querySelector(".message.answer p")?.textContent.trim(), "No answer from the shared model");
  if ((await api("training")).job.status !== "idle") throw new Error("Unexpected learning during chat");
  // Exercise explicit reader consent, a verified live book download and Stop.
  await waitFor(() => !get("train").disabled, "Reader did not become available");
  get("train").click();
  if (!get("consent").open || (await api("training")).job.status !== "idle") {
    throw new Error("Reader started without permission");
  }
  document.querySelector('#consent button[value="yes"]').click();
  await waitFor(async () => {
    const job = (await api("training")).job;
    if (job.status === "failed") throw new Error("Book discovery failed");
    return /^pg-book-\d+$/.test(job.reader?.key) && job.reader.title &&
      get("reader").textContent.includes(job.reader.title) && !get("stop").hidden && !get("stop").disabled;
  }, "Train did not discover and verify a book", 1200);
  get("stop").click();
  await waitFor(async () => (await api("training")).job.status === "cancelled",
    "Stop did not end internet learning");
  return "ok";
}
