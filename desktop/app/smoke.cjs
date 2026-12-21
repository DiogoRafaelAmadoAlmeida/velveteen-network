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
  const enter = shiftKey => get("prompt").dispatchEvent(new KeyboardEvent("keydown", {
    key: "Enter", shiftKey, bubbles: true, cancelable: true,
  }));
  if (!enter(true) || get("send").disabled || enter(false)) throw new Error("Chat keyboard shortcuts failed");
  await waitFor(() => document.querySelector(".message.answer .revision")?.title === pool.model.revision &&
    document.querySelector(".message.answer p")?.textContent.trim(), "No answer from the shared model");
  if ((await api("training")).job.status !== "idle") throw new Error("Unexpected learning during chat");
  // Change each cap through the installed UI and verify the other cap and
  // the saved weights stay untouched. This profile is disposable.
  const mib = 1024 ** 2;
  const disk = pool.storage_choices_gib.find(n => n > 1);
  if (!disk) throw new Error("Need at least 2 GiB of disk for the isolated limits test");
  const amounts = [...get("memory").options].map(o => Number(o.value));
  const expected = [];
  for (let n = 2048; n < pool.memory_max_mib; n += 2048) expected.push(n);
  expected.push(pool.memory_max_mib);
  if (!expected.every(n => amounts.includes(n)) ||
      ![...get("disk").options].some(o => Number(o.value) === disk)) {
    throw new Error("Missing hardware choices in the installed dashboard");
  }
  for (const [select, form, value, ram] of [["disk", "disk-allowance", String(disk), 64],
                                            ["memory", "allowance", String(expected[0]), expected[0]]]) {
    await waitFor(() => !get(select).disabled, "Resource control unavailable");
    get(select).value = value;
    get(select).dispatchEvent(new Event("change", { bubbles: true }));
    get(form).requestSubmit();
    await waitFor(async () => {
      const state = await api("pool");
      return state.budget === ram * mib && state.storage_limit === disk * 1024 * mib &&
        state.storage === pool.storage && state.model.revision === pool.model.revision &&
        state.job.status === "idle" && !state.storage_blocked && !get(select).disabled;
    }, "Independent disk or RAM setting failed");
  }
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
