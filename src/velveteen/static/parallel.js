"use strict";
const $ = id => document.getElementById(id);
const show = (id, yes) => { $(id).hidden = !yes; };
function write(id, value) {
  const item = $(id);
  if (item.textContent !== String(value)) item.textContent = value;
}
function make(name, value) {
  const item = document.createElement(name);
  if (value !== undefined) item.textContent = value;
  return item;
}
const MiB = 1024 * 1024;
const GiB = 1024 * MiB;
function size(bytes) {
  if (!bytes) return "0 B";
  if (bytes < MiB) return (bytes / 1024).toFixed(1) + " KiB";
  if (bytes < 1024 * MiB) return +(bytes / MiB).toFixed(1) + " MiB";
  return +(bytes / MiB / 1024).toFixed(2) + " GiB";
}
const post = body => ({ method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
async function json(response) {
  const value = await response.json();
  if (!response.ok) throw new Error(value.error?.message || "The action could not finish.");
  return value;
}

let current, busy = "", error = "", mapKey = "", stopping = false;
let selectedMemory = null, selectedDisk = null;
let latest = 0, unavailable = false;
async function refresh() {
  // A poll started before a change must not overwrite the new state.
  const ticket = ++latest;
  try {
    const state = await json(await fetch("/api/pool", { signal: AbortSignal.timeout(15000) }));
    if (ticket !== latest) return;
    current = state;
    unavailable = false;
    render();
  } catch {
    if (ticket !== latest) return;
    unavailable = true;
    show("health", false);
    write("connection", "Reconnecting…");
    write("generation-note", current ? "Showing the last known generations while reconnecting." : "Waiting for model history.");
    $("connection").classList.remove("ready");
    controls();
  }
}
async function run(label, action) {
  if (!current || unavailable || busy) return;
  busy = label;
  error = "";
  controls();
  try { await action(); }
  catch (e) { error = e.message; }
  finally {
    await refresh();
    busy = "";
    controls();
  }
}

function topology(model, agent) {
  const key = JSON.stringify([model.placements, model.assigned_bytes, agent]);
  if (mapKey === key) return;
  mapKey = key;
  const nodes = new Map(Object.entries(model.assigned_bytes).map(([id, bytes]) =>
    [id, { bytes, layers: [], copies: [] }]));
  model.placements.forEach((holders, i) => {
    holders.forEach((id, rank) => {
      const node = nodes.get(id);
      if (node) (rank ? node.copies : node.layers).push(i ? "L" + i : "Input + output");
    });
  });
  const map = $("map");
  map.replaceChildren();
  if (!nodes.size) map.append(make("p", "Waiting for layer assignments…"));
  for (const [peer, node] of nodes) {
    const machine = make("div");
    machine.className = "machine";
    const name = make("strong", peer === agent ? "This computer" : peer.slice(7, 17) + "…" + peer.slice(-4));
    name.title = peer;
    const blocks = make("div");
    if (node.layers.length) blocks.append(make("span", node.layers.join(", ")));
    if (node.copies.length) {
      const copies = make("span", "Replicas · " + node.copies.join(", "));
      copies.className = "replicas";
      blocks.append(copies);
    }
    machine.append(name, blocks, make("b", size(node.bytes)));
    map.append(machine);
  }
}
function progress(job) {
  if (job.error) return "Training paused. " + job.error;
  if (job.status === "failed") return "This computer’s reader stopped unexpectedly. Choose Train to try again.";
  if (job.status === "stopping" || stopping) return "Stopping after the current operation…";
  if (job.status !== "running") return "";
  const p = job.progress || {};
  if (p.status === "storage") return "Waiting for space to save the next update.";
  if (p.status === "catchup") {
    if (!Number.isInteger(p.behind) || !Number.isInteger(p.remaining)) return "Waiting for a peer to catch up.";
    return "A peer is " + p.behind + (p.behind === 1 ? " update" : " updates") +
      " behind. Next training check in " + p.remaining + (p.remaining === 1 ? " second." : " seconds.");
  }
  if (p.status === "synchronizing") return "Checking the shared model before the next lesson. Reading position saved.";
  if (p.status === "turn") return "Another reader has the next lesson. This computer can still run shared layers.";
  if (job.practice && p.status === "training") return "Practicing a previous passage. Reading positions stay saved.";
  if (p.status === "evaluating") {
    const action = p.phase === "during book review" ? "Reviewing the book’s held-out passages" :
      "Checking held-out text " + p.phase + " the update";
    return action + " · " + p.window + " of " + p.windows;
  }
  if (p.status === "training") {
    if (job.study) return "Training on a bundled lesson…";
    return job.reading ? "Training on the next passage…" : "Learning from " + p.title;
  }
  if (p.status === "completed") return p.accepted ? "Saved the improvement." : "Kept the previous model.";
  if (p.status === "downloaded") return "Downloaded " + p.title;
  return p.warning || p.title || "Finding the next eligible book…";
}
function acceptedCount(accepted, attempted) {
  return accepted.toLocaleString("en") + " of " + attempted.toLocaleString("en") +
    (attempted === 1 ? " attempt" : " attempts");
}
function readerActivity(activity) {
  show("local-attempts", Boolean(activity));
  show("peer-attempts", Boolean(activity?.peers?.length));
  if (!activity) return;
  write("local-attempts", "Since launch on this computer · " + healthCount(activity.attempts) +
    " completed lessons · " + healthCount(activity.peer_blocks) + " backward passes for other readers.");
  const summaries = activity.peers.map((peer, i) => {
    const generation = peer.generation === null ? "verifying history" : "generation " + healthCount(peer.generation);
    let state = peer.selected ? "same revision" : peer.seen ? "newer history seen" : "different revision";
    if (peer.catching_up) {
      state = "catching up in the background";
      if (peer.catchup_status === "checking") state = "fetching and checking the new model";
      if (peer.catchup_status === "retry") state = "retrying transfer or verification";
      if (peer.catchup_status === "missing") state = "waiting for missing model weights";
      if (peer.catchup_status === "storage") state = "waiting for disk space";
      if (peer.catchup_status === "declined") state = "kept its model after a learning check failed";
    }
    const work = !peer.reader ? "reader off" : peer.attempts === null ? "reader on" :
      healthCount(peer.attempts) + " completed lessons";
    if (peer.anchor_reported) {
      const anchor = Number.isSafeInteger(peer.study_anchor) ?
        "baseline at generation " + healthCount(peer.study_anchor) : "baseline reported";
      const outcome = { measured: "measured here", estimated: "using an estimate",
        missing: "missing weights", retry: "verification pending" }[peer.retention];
      state += " · " + anchor + ", " + (outcome || "awaiting verification");
      if (Number.isSafeInteger(peer.rejected_generation) && peer.study_failed?.length) {
        state += " · reported failed checks at generation " + healthCount(peer.rejected_generation) +
          " in " + new Intl.ListFormat("en").format(peer.study_failed);
      }
    }
    return "Peer " + (i + 1) + " · " + generation + " · " + state + " · " + work;
  });
  write("peer-attempts", summaries.join(". ") + (summaries.length ? ". Counts are per launch." : ""));
}
function readingProgress(job) {
  const active = ["running", "stopping"].includes(job.status);
  show("mixed-mode", active && job.mixed_curriculum === true);
  if (active && job.practice) {
    const practice = job.practice;
    write("reader", (practice.mode === "retry" ? "Retry" : "Spaced review") + " · " +
      practice.title + " · Learning rate " + practice.lr.toLocaleString("en", { maximumSignificantDigits: 4 }));
    show("reading", false);
    return;
  }
  // The last book stays in job.reading while a subject is being scored.
  // Pick exactly one cursor and keep it through evaluation and storage waits.
  const study = job.study;
  const { position, total, attempted, accepted, lr, last_accepted } = study || job.reading || {};
  const title = study ? study.title : job.reader?.title;
  const unitKnown = !study || (Number.isSafeInteger(study.unit) && study.unit > 0);
  const known = job.status !== "idle" && Boolean(title) && unitKnown &&
    [position, total, attempted, accepted].every(n => Number.isSafeInteger(n) && n >= 0) &&
    total > 0 && position <= total && accepted <= attempted && Number.isFinite(lr) && lr > 0 && lr <= 1;
  const currentMaterial = active && !["discovering", "retrying", "downloaded"].includes(job.progress?.status);
  if (study) {
    write("reader", title && unitKnown ? (currentMaterial ? "" : "Last subject · ") +
      title + " · Unit " + study.unit : "Checking subject progress…");
  } else {
    write("reader", (active || known) && title ?
      (currentMaterial ? "Verified book · " : "Last book · ") + title :
      active ? "This computer’s book reader is active." : "Select Train to download public books on this computer.");
  }
  show("reading", known);
  if (!known) return;
  show("book-heading", !study);
  show("unit-heading", study);
  write("book-tokens", position.toLocaleString("en") + " of " + total.toLocaleString("en") + " tokens");
  $("book-progress").max = total;
  $("book-progress").value = position;
  write("accepted-heading", study ? "Accepted in unit" : "Accepted updates");
  write("book-updates", acceptedCount(accepted, attempted));
  const cumulative = study && Number.isSafeInteger(study.attempts) && Number.isSafeInteger(study.total_accepted) &&
    study.total_accepted >= accepted && study.attempts - study.total_accepted >= attempted - accepted;
  show("subject-total", cumulative);
  write("subject-updates", cumulative ? acceptedCount(study.total_accepted, study.attempts) : "");
  show("last-decision", attempted > 0 && typeof last_accepted === "boolean");
  write("book-result", last_accepted === true ? "Accepted" : last_accepted === false ? "Rejected" : "");
  write("book-rate", lr.toLocaleString("en", { maximumSignificantDigits: 4 }));
}
function controls() {
  const problem = unavailable ? "Waiting for the desktop service to reconnect…" : error || current?.warning;
  write("warning", problem || "");
  show("warning", problem);
  const training = ["running", "stopping"].includes(current?.job.status);
  const inactive = !current || unavailable;
  const locked = inactive || Boolean(busy);
  show("train", !training);
  show("stop", training);
  $("train").disabled = locked;
  $("stop").disabled = inactive || stopping || current?.job.status === "stopping";
  $("refresh").disabled = locked;
  $("send").disabled = locked || !$("prompt").value.trim();
  $("memory").disabled = locked || training;
  $("apply").disabled = locked || training || selectedMemory === null;
  write("allowance-detail", training ? "Stop training on this computer to change the RAM limit." :
    "This limit covers cached weights. Computation needs additional RAM.");
  $("disk").disabled = locked;
  $("review-disk").disabled = locked;
  $("apply-disk").disabled = locked || selectedDisk === null;
  write("activity", busy || current?.activity || "");
  write("chat-status", busy === "Generating a reply…" ? busy : "");
  show("prompt-help", busy !== "Generating a reply…");
}
function limitSize(bytes) {
  // Keep the exact selectable amount for machines with a non-integral number of GiB.
  return bytes % GiB ? bytes / MiB + " MiB" : bytes / GiB + " GiB";
}
function usage(id, meter, used, limit) {
  const known = Number.isSafeInteger(used) && used >= 0 && Number.isSafeInteger(limit) && limit > 0;
  const text = known ? size(used) + " of " + limitSize(limit) : "—";
  write(id, text);
  $(meter).value = known ? used / limit : 0;
  $(meter).setAttribute("aria-valuetext", text);
}
function limitChoices(id, choices, maximum, unit, saved, proposed, minimum = 0) {
  const select = $(id);
  const detected = Number.isSafeInteger(maximum) && maximum > 0;
  const allowed = value => Number.isSafeInteger(value) && value > 0 && detected && value <= maximum;
  const values = new Set([...(choices || []), maximum].filter(allowed));
  // A workspace moved to a smaller computer keeps its saved limit until explicitly changed.
  const active = saved / unit;
  if (active > 0) values.add(active);
  // An exact maximum chosen before more space became available is still a valid amount.
  const pending = proposed !== active && allowed(proposed) && proposed * unit >= minimum ? proposed : null;
  if (pending !== null) values.add(pending);
  const note = detected ? "Detected maximum " + limitSize(maximum * unit) + "." +
    (active > maximum ? " Your saved limit is higher." : "") : "Maximum unavailable.";
  write(id + "-maximum", note);

  // Polling may detect different free space while the native menu is open.
  // Validate Apply immediately, but wait for blur to touch the menu itself.
  if (document.activeElement === select && select.options.length) return pending;
  const sorted = [...values].sort((a, b) => a - b);
  if (select.options.length !== sorted.length || sorted.some((n, i) => Number(select.options[i].value) !== n)) {
    select.replaceChildren(...sorted.map(n => {
      const option = make("option", limitSize(n * unit));
      option.value = String(n);
      return option;
    }));
  }
  for (const option of select.options) {
    const n = Number(option.value);
    option.disabled = !allowed(n) || n * unit < minimum;
  }
  const value = active > 0 ? String(pending ?? active) : "";
  if (select.value !== value) select.value = value;
  return pending;
}
function freed(bytes, shards) {
  return Number.isSafeInteger(bytes) && bytes >= 0 && Number.isSafeInteger(shards) && shards >= 0 ?
    size(bytes) + " · " + shards + (shards === 1 ? " shard" : " shards") : "—";
}
function limits() {
  const { budget, resident, storage, storage_limit, storage_blocked, reclaimed_bytes, reclaimed_shards } = current;
  usage("resident", "ram-meter", resident, budget);
  usage("storage", "disk-meter", storage, storage_limit);
  selectedMemory = limitChoices("memory", current.memory_choices_mib, current.memory_max_mib,
    MiB, budget, selectedMemory);
  const training = ["running", "stopping"].includes(current.job.status);
  const minimum = Math.max(storage, training ? storage_limit : 0);
  selectedDisk = limitChoices("disk", current.storage_choices_gib, current.storage_max_gib,
    GiB, storage_limit, selectedDisk, minimum);
  const blocked = Boolean(storage_blocked);
  show("disk-warning", blocked);
  $("disk-meter").classList.toggle("blocked", blocked);
  $("progress").classList.toggle("blocked", current.job.progress?.status === "storage");
  if (blocked) {
    const canRaise = current.storage_max_gib * GiB >= Math.max(storage_limit + 1, storage);
    write("disk-message", canRaise ? "Raise the disk limit to save new model weights. Current weights are safe." :
      current.storage_max_gib ? "The next update exceeds the current maximum disk limit. Free space on this drive. Current weights are safe." :
      "The disk maximum is unavailable. Check free space on this drive. Current weights are safe.");
    show("review-disk", canRaise);
  }
  write("reclaimed", freed(reclaimed_bytes, reclaimed_shards));
  show("history-usage", Number.isFinite(current.reclaimed_history_bytes));
  write("history-reclaimed", freed(current.reclaimed_history_bytes, current.reclaimed_history_shards));
  show("cleanup-usage", Number.isFinite(current.cleanup_bytes));
  write("cleanup-saved", freed(current.cleanup_bytes, current.cleanup_shards));
  show("cleanup-running", current.cleanup_running === true && !current.cleanup_deferred);
  show("cleanup-warning", current.cleanup_deferred === true);
}
const healthNumber = value => Number.isFinite(value) ? value.toFixed(6) : "—";
const healthCount = count => count.toLocaleString("en-US");
function healthRow(values, review = false) {
  const row = make("tr");
  if (review) row.classList.add("review");
  const heading = make("th", values[0]);
  heading.setAttribute("scope", "row");
  row.append(heading, ...values.slice(1).map(text => make("td", text)));
  return row;
}
function lossTrend({ series, generation, loss }) {
  write("health-loss", healthNumber(loss));
  show("health-chart", series.length >= 2);
  if (series.length < 2) {
    write("health-delta", "");
    write("health-range", "A trend appears after an accepted update.");
    return;
  }
  const span = series.length - 1;
  const max = Math.max(...series), range = max - Math.min(...series);
  const points = series.map((value, i) =>
    (400 * i / span).toFixed(2) + "," + (range ? 5 + 68 * (max - value) / range : 39).toFixed(2)).join(" ");
  $("health-line").setAttribute("points", points);
  $("health-area").setAttribute("points", "0,78 " + points + " 400,78");
  write("health-delta", healthNumber(series[0] - loss) + " lower over " + span + (span === 1 ? " update" : " updates"));
  write("health-range", "Generations " + healthCount(generation - span) + "–" + healthCount(generation) +
    " · " + healthNumber(series[0]) + " → " + healthNumber(loss) + ".");
}
function retentionChecks(checks) {
  show("health-subjects", Boolean(checks?.length));
  const passed = checks?.filter(row => row.passed).length;
  write("health-retained", checks?.length ? passed + " / " + checks.length : checks ? "Pending" : "Off");
  write("health-baseline", !checks ? "Subject checks begin when you train with the six other subjects included." :
    !checks.length ? "Waiting for measurements on the current weights." :
    passed + " of " + checks.length + " checks passed. Review any loss more than 0.00001 above baseline.");
  $("health-checks").replaceChildren(...(checks || []).map(c => {
    const baseline = healthNumber(c.baseline), loss = healthNumber(c.loss);
    const result = !c.passed ? "Review" : c.loss < c.baseline && baseline !== loss ? "Lower" : "Stable";
    return healthRow([c.subject, baseline, loss, result], !c.passed);
  }));
}
function networkRetention(data) {
  const { state, subjects, peers, estimated, revision, pending } = data || {};
  const labels = {
    declined: "Update declined here", waiting: "Waiting for verified subject limits",
    storage: "Waiting for storage", retry: "Transfer or verification failed",
    missing: data?.reason === "candidate" ? "Missing model weights" : "Missing baseline weights",
    guidance: "Optional practice", recovering: "Restoring subject scores", protected: "Shared limits in use",
  };
  const known = Object.hasOwn(labels, state);
  show("network-retention", known);
  if (!known) return;
  const generation = Number.isSafeInteger(revision) ? "generation " + healthCount(revision) : "";
  const names = subjects?.length ? new Intl.ListFormat("en").format(subjects) : "";
  const computers = healthCount(peers) + (peers === 1 ? " other computer" : " other computers");
  let detail, note;
  if (state === "declined") {
    detail = "This computer kept its model because " + (generation || "a newer model") +
      " failed " + (names ? "local checks in " + names :
        data.reason === "exam" ? "the local exam" : "a local learning check") + ".";
    note = "Stay connected to check later updates automatically. Local checks stay in place even with training off.";
  } else if (state === "storage") {
    detail = "More disk space is needed to finish synchronization.";
    note = "Velveteen will retry when space is available. The selected model stays in place.";
  } else if (state === "retry") {
    detail = data.reason === "candidate" ? "Could not retrieve or verify a shared update." :
      "Could not verify the weights needed to compare subject scores.";
    note = "Velveteen will retry automatically. The selected model stays in place during verification.";
  } else if (state === "missing" && data.reason === "candidate") {
    detail = "The available computers lack a required layer of the newer model.";
    note = "Velveteen will retry automatically. Signed history alone cannot replace the selected weights.";
  } else if (state === "missing") {
    detail = "Some historical model weights are unavailable. Velveteen will check other computers for a copy.";
    note = "Local checks remain active. Only independently measured scores can set training limits.";
  } else if (state === "waiting") {
    detail = "Subject limits are unavailable for " + computers + (generation ? " at " + generation : "") + ".";
    note = "Each computer keeps its own checks. Leave Velveteen connected to retry automatically.";
  } else if (state === "guidance") {
    detail = "A peer declined an update. With mixed study enabled, lessons can give " +
      (names || "the affected subjects") + " extra practice.";
    note = "No verified network limits are available for " + computers + ". Local checks always apply.";
  } else {
    detail = state === "recovering" ?
      "Training targets lower loss in " + (names || "subjects above the shared limits") +
        ". New lessons must reduce the total gap and keep other subjects within their limits." :
      estimated ? "The current model meets the estimated targets. Only the other computer can confirm its original limits." :
      "The current model meets the shared subject limits. New lessons must keep those scores within bounds.";
    note = (estimated ? "Estimated limits" : "Confirmed limits") + " for " + computers +
      (generation ? " · " + (estimated ? "Based on " : "Oldest baseline at ") + generation : "") +
      ". Each computer checks the model independently before switching.";
    if (pending > 0) note += " Limits are still pending for " + healthCount(pending) +
      (pending === 1 ? " additional computer." : " additional computers.");
  }
  if (data.missing && state !== "missing") note += " Some baseline weights are missing.";
  if (data.practice?.length && state !== "guidance") {
    note += " Reported for extra practice in mixed study · " + new Intl.ListFormat("en").format(data.practice) + ".";
  }
  if (data.offline) note += " Recently disconnected computers are included for up to ten minutes.";
  write("retention-status", labels[state]);
  write("retention-detail", detail);
  write("retention-note", note);
}
// Keep a near miss visibly below the target, even when six decimals would round up.
function periodGain(gain, threshold) {
  return gain < threshold && Number(healthNumber(gain)) >= threshold ?
    "< " + threshold : healthNumber(gain);
}
function showLayerTrial(trial) {
  show("layer-trial", !!trial);
  if (!trial) return;
  const reasons = {
    testing: "Comparing two private copies on the same passages. The current model stays available.",
    added: "Added one layer with unchanged starting predictions. All previous weights were preserved.",
    gain: "Kept the current size. The larger copy needed a clearer improvement across at least two accepted updates.",
    speed: "Kept the current size. The extra layer did not improve learning per second enough.",
    transfer: "Kept the current size. The larger copy did not beat both alternatives on separate examples.",
    retention: "Kept the current size. A subject score got worse in the larger copy.",
    baseline: "Kept the current size. The starting scores or the separate test could not be verified.",
    deferred: "Test deferred. Both copies need enough resources and the participants need to be in sync.",
    interrupted: "The test stopped before it finished. The reader can try again if progress is still slow.",
    unavailable: "The comparison could not be verified. No experimental weights were selected."
  };
  write("trial-title", (trial.status === "testing" ? "Testing" : "Last layer test") + " · " +
    trial.layers + " vs " + (trial.layers + 1) + " layers · Generation " + healthCount(trial.generation));
  write("trial-result", reasons[trial.status] || "No verified result available.");
  show("trial-scores", !!trial.attempts);
  if (trial.attempts) {
    const result = (gain, seconds, accepted) => healthNumber(gain) + " in " + seconds.toFixed(2) +
      " s (" + accepted + " accepted)";
    write("trial-scores", "Loss drop over " + trial.attempts + " attempts each · Original " +
      result(trial.control_gain, trial.control_seconds, trial.control_accepted) + " · Extra layer " +
      result(trial.larger_gain, trial.larger_seconds, trial.larger_accepted));
  }
  show("trial-retry", trial.remaining > 0);
  if (trial.remaining > 0) write("trial-retry", "Next test possible after " + healthCount(trial.remaining) +
    " more training attempts if progress is still slow.");
}
function expansionAdvice({ plateau: rule, active, retention, completed, trial, unsaved }) {
  const targetMet = active.gain >= rule.threshold;
  const states = {
    collecting: ["Gathering data", "Keep training at this size", "Complete the first period to see how much Velveteen improves before considering more parameters."],
    improving: ["No plateau", "Keep the current size", "The last full period met the improvement target."],
    slow: ["Slow improvement", "Keep the current size", "Check the learning rate and variety of material while the next period runs."],
    recovering: ["Gains recovering", "Keep the current size", "Learning has picked up. This period has already met the improvement target."],
    possible_plateau: ["Possible plateau", "Automatic test due",
      "During training, Velveteen will compare one extra layer on copies once enough material and resources are available."],
    reached: ["Target reached", "Keep the current size", "Velveteen has already met the improvement target for this period. Let training continue."]
  };
  const status = targetMet && rule.status !== "recovering" ? "reached" : rule.status;
  let [label, advice, reason] = states[status];
  const review = retention?.some(check => !check.passed);
  if (review) {
    label = "Check retention";
    advice = "Review retention first";
    reason = "Recheck the subjects marked Review on fresh examples before adding parameters.";
  } else if (trial?.status === "testing") {
    label = "Testing a layer";
    advice = "Testing one extra layer";
    reason = "Normal learning will resume after the comparison.";
  } else if (status === "possible_plateau" && (trial?.remaining || unsaved)) {
    advice = "Keep the current size";
    reason = unsaved ? "Automatic tests wait until measurements can be saved." :
      "Velveteen will gather more evidence before another comparison.";
  } else if (status === "possible_plateau" && !retention?.length) {
    reason = "The automatic test will check retention in all seven subjects before any layer can be added.";
  }
  showLayerTrial(trial);
  write("health-status", label);
  $("health-status").classList.toggle("watch", review || ["possible_plateau", "slow"].includes(status));
  $("health-status").classList.toggle("ready", ["improving", "recovering", "reached"].includes(status) && !review);
  write("health-advice", advice);
  write("health-reason", reason);
  write("health-rule", "A possible plateau means loss fell by less than " + rule.threshold + " in each of " +
    rule.required + " full periods in a row. This triggers an automatic layer test during training.");
  write("health-plateau", "Slow periods in a row · " + rule.consecutive + " of " + rule.required + " · " +
    healthCount(active.attempts) + " of " + healthCount(rule.window) + " attempts this period");
  const gain = active.attempts ? active.gain : completed.at(-1)?.gain;
  write("health-gain", gain == null ? "The first completed attempt starts the count." :
    (active.attempts ? "Actual loss drop so far" : "Last full period’s loss drop") + " · " +
    periodGain(gain, rule.threshold) + " · Goal " + rule.threshold + (gain >= rule.threshold ? " · Target met" : ""));
  $("health-gain").classList.toggle("met", gain >= rule.threshold);
  $("health-progress").max = rule.window;
  $("health-progress").value = active.attempts;
}
function adaptiveReading(data) {
  show("adaptive-reading", !!data);
  if (!data) return;
  const { last, modes, interval, sources } = data;
  const labels = { fresh: "First pass", retry: "Retry", review: "Spaced review" };
  write("adaptive-context", "· " + last.context + " tokens of context");
  write("adaptive-last", "Last step · " + labels[last.mode] + " · " + last.name + " · " +
    (last.accepted ? "Update accepted" : "Previous weights kept"));
  write("adaptive-rule", "Each step predicts up to " + last.width + " new tokens. Earlier text can give the reader more context when the model fits locally. After warm-up, up to one extra step per " +
    interval + " new passages retries a rejected passage at a different rate or revisits an earlier success. Efficient sources get priority with regular turns for others.");
  const row = (name, value) => healthRow([name, healthCount(value.accepted) + " / " +
    healthCount(value.attempts), healthNumber(value.gain), healthNumber(value.per_hour)]);
  $("adaptive-modes").replaceChildren(...Object.keys(labels).filter(k => modes[k]).map(k => row(labels[k], modes[k])));
  $("adaptive-sources").replaceChildren(...sources.map(source => row(source.name, source)));
}
function networkHealth(network, generation) {
  write("health-updates", healthCount(generation));
  show("health-network", Boolean(network));
  if (!network) return;
  const { attempts, accepted, readers, seconds, legacy, limited } = network;
  write("network-updates", healthCount(generation) + (generation === 1 ? " verified update" : " verified updates"));
  write("network-sample", attempts ? "Saved reports from " + healthCount(readers) +
    (readers === 1 ? " reader" : " readers") + ", including any now offline." :
    "Waiting for the first report from an upgraded reader.");
  show("network-rates", attempts > 0);
  write("network-accepted", healthCount(accepted) + " / " + healthCount(attempts));
  write("network-time", seconds < 60 ? seconds.toFixed(1) + " s" :
    seconds < 3600 ? (seconds / 60).toFixed(1) + " min" : (seconds / 3600).toFixed(2) + " h");
  write("network-efficiency", healthNumber(network.per_thousand));
  write("network-rate", healthNumber(network.per_hour));
  const notes = [];
  if (legacy) notes.push(healthCount(legacy) + (legacy === 1 ? " connected computer does" :
    " connected computers do") + " not report activity. Verified updates still count.");
  if (limited) notes.push("Only a subset of reader reports fits on this computer.");
  show("network-coverage", notes.length > 0);
  write("network-coverage", notes.join(" "));
}
let lastHealth = "";
function learningHealth(data, model) {
  const available = data && data.revision === model.revision && data.generation === model.generation;
  show("health", available);
  if (!available) return;
  const key = JSON.stringify(data);
  if (key === lastHealth) return;
  const { active, completed, retention } = data;
  const sample = active.attempts ? active : completed.at(-1) || active;
  const { accepted, attempts, seconds, per_hour, per_thousand } = sample;
  show("health-unsaved", data.unsaved || Boolean(data.network?.unsaved));
  networkHealth(data.network, data.generation);
  write("health-accepted", attempts ? (100 * accepted / attempts).toFixed(1) + "%" : "—");
  write("health-hour", healthNumber(per_hour));
  write("health-rate", healthNumber(per_hour));
  write("health-efficiency", periodGain(per_thousand, data.plateau.threshold));
  write("health-sample", !attempts ? "Waiting for the first completed training attempt on this computer." :
    (active.attempts ? "This period" : "Last full period") + " · " + healthCount(accepted) + " of " +
    healthCount(attempts) + " accepted in " + (seconds < 60 ? Math.max(.1, seconds).toFixed(1) + " s" :
      (seconds / 60).toFixed(1) + " min") + " of active training.");
  const target = data.plateau.threshold;
  const pace = per_thousand >= target ? "At or above" : "Below";
  write("health-estimate", !attempts ? "Higher is better. Aim for at least " + target + " per full period." :
    pace + " the " + target + " target. " + (active.attempts ?
      "Higher is better. This estimate can change quickly early on." : "Actual gain for the last full period. Higher is better."));
  const periods = completed.map((p, i) => [i === completed.length - 1 ? "Last full" :
    (completed.length - i) + " periods ago", p]);
  if (active.attempts) periods.push(["Current", active]);
  show("health-periods", periods.length > 0);
  $("health-history").replaceChildren(...periods.reverse().map(([name, p]) => healthRow([
    name, p.accepted + " / " + healthCount(p.attempts), periodGain(p.gain, target), healthNumber(p.per_hour)
  ])));
  lossTrend(data);
  retentionChecks(retention);
  adaptiveReading(data.reading);
  expansionAdvice(data);
  lastHealth = key;
}
function render() {
  const { model, agent, job, synced, connected, readers } = current;
  const online = connected && current.peers > 1;
  const declined = current.network_retention?.state === "declined";
  const placed = model.placements.every(row => row.length);
  const route = online ? "Online" : "Online · One computer";
  const behind = online && !synced && current.catching_up > 0 ? current.catching_up : 0;
  write("connection", !connected ? "Offline" : behind ? "Online · Catch-up" : !synced ? "Synchronizing…" : route);
  $("connection").classList.toggle("ready", online && synced && placed);
  if (!placed) write("route", "Waiting for enough memory and a valid copy of every layer.");
  else if (declined) write("route", "Chat uses this computer’s last verified model.");
  else if (behind) {
    const ready = current.peers - behind;
    write("route", ready + (ready === 1 ? " computer has" : " computers have") +
      " the current revision. " + behind + (behind === 1 ? " is" : " are") +
      " on an earlier revision. Training can continue while they catch up.");
  }
  else write("route", online ?
    "Other computers are online. Each prompt runs independently on one shared revision." :
    "No other computers are visible yet. Chat can use the shared model saved here while discovery continues.");
  write("identity", agent);
  write("computers", current.peers);
  write("readers", readers + (readers === 1 ? " reader" : " readers"));
  const known = current.network_generation;
  const network = Number.isSafeInteger(known) && known >= model.generation ? known : null;
  write("generation", network ?? "—");
  write("chat-generation", model.generation);
  const scope = !connected ? "Offline · Showing saved network history." :
    network === 0 && !online ? "Solo · No training history verified here yet. Looking for peers." :
    network === 0 ? "Peers found · The counter updates after this computer verifies signed training history." :
    !online ? "Solo · Showing network history saved here." : "Network generation is the highest seen in signed model records.";
  write("generation-note", network === null ? "Network history unavailable." :
    declined ? "This computer declined an update. See Network retention in Learning Health." :
    scope + (network > model.generation ? " Newer weights are unavailable or still being verified. Chat uses the latest verified generation." : ""));
  write("layers", model.layers);
  write("weights", size(model.weight_bytes));
  write("replicas", placed ? size(model.replica_bytes) : "—");
  write("capacity", size(model.capacity_bytes));
  write("model-id", model.model_id);
  write("revision", model.revision);
  write("peak", "Growth peak " + model.growth_peak);
  topology(model, agent);
  limits();
  write("backup", current.backed_up ? "Redundant copies" : "Limited redundancy");
  readingProgress(job);
  readerActivity(current.reader_activity);
  learningHealth(current.learning_health, model);
  networkRetention(current.network_retention);
  write("progress", current.learning_health?.trial?.status === "testing" && job.status === "running" ?
    "Testing one extra layer on private copies. Reading will resume at the same passage." : progress(job));
  controls();
}

function refreshLimits() {
  if (!current) return;
  limits();
  controls();
}
$("memory").onblur = $("disk").onblur = refreshLimits;
$("memory").onchange = () => {
  selectedMemory = Number($("memory").value);
  refreshLimits();
};
$("allowance").onsubmit = event => {
  event.preventDefault();
  if ($("apply").disabled) return;
  const memory_mib = selectedMemory;
  return run("Updating weight memory…", async () => {
    await json(await fetch("/api/pool/memory", post({ memory_mib })));
    selectedMemory = null;
  });
};
$("review-disk").onclick = () => $("disk").focus();
$("disk").onchange = () => {
  selectedDisk = Number($("disk").value);
  refreshLimits();
};
$("disk-allowance").onsubmit = event => {
  event.preventDefault();
  if ($("apply-disk").disabled) return;
  const storage_gib = selectedDisk;
  return run("Updating disk limit…", async () => {
    await json(await fetch("/api/pool/storage", post({ storage_gib })));
    selectedDisk = null;
  });
};
$("refresh").onclick = () => run("Checking layer placement…", async () => json(await fetch("/api/pool/refresh", post({}))));
$("train").onclick = () => {
  const dialog = $("consent");
  dialog.returnValue = "";
  dialog.showModal();
};
$("consent").onclose = () => {
  if ($("consent").returnValue !== "yes" || $("train").hidden || $("train").disabled) return;
  const body = { confirm_train: true, confirm_internet: true };
  if ($("mixed-curriculum").checked) body.mixed_curriculum = true;
  return run("Starting the book reader…", async () => json(await fetch("/api/training", post(body))));
};
// Stopping a local reader must remain possible while another action is pending.
$("stop").onclick = async () => {
  if (stopping) return;
  stopping = true;
  error = "";
  render();
  try { await json(await fetch("/api/training/stop", post({ job_id: current.job.id }))); }
  catch (e) { error = e.message; }
  finally { stopping = false; await refresh(); controls(); }
};
function message(author, text, reply) {
  const article = make("div");
  article.className = reply ? "message answer" : "message";
  article.append(make("strong", author), make("p", text));
  if (reply) {
    const source = reply.peers > 1 ? "Online · " + reply.peers + " computers" : "Shared model · One computer";
    const revision = String(reply.revision);
    const fallback = Number.isSafeInteger(reply.network_generation) && reply.network_generation > reply.generation
      ? " · Fallback while generation " + reply.network_generation + " is unavailable" : "";
    const detail = make("p", source + " · Generation " + reply.generation + " · Revision " +
      revision.replace(/^sha256:/, "").slice(0, 10) + fallback);
    detail.className = "revision";
    detail.title = revision;
    article.append(detail);
  }
  $("chat").append(article);
}
$("prompt").oninput = controls;
$("prompt").onkeydown = event => {
  // Enter can confirm an IME candidate. Let the input method finish first.
  if (event.key !== "Enter" || event.shiftKey || event.isComposing || event.keyCode === 229 ||
      event.defaultPrevented) return;
  event.preventDefault();
  if (!event.repeat && !$("send").disabled) $("composer").requestSubmit($("send"));
};
$("composer").onsubmit = event => {
  event.preventDefault();
  const input = $("prompt");
  const prompt = input.value.trim();
  if (!prompt || $("send").disabled) return;
  return run("Generating a reply…", async () => {
    const reply = await json(await fetch("/api/chat", post({ prompt, max_new_tokens: 16 })));
    show("empty", false);
    message("You", prompt);
    message("Velveteen", reply.text || "The model ended the reply immediately.", reply);
    $("chat").scrollTop = $("chat").scrollHeight;
    if (input.value.trim() === prompt) input.value = "";
  });
};

async function poll() { await refresh(); setTimeout(poll, 2500); }
poll();
