import { closeSync, constants, fsyncSync, lstatSync, openSync, readFileSync, readSync, writeFileSync } from "node:fs";
import {
  AdminWebsocket,
  AppWebsocket,
  decodeHashFromBase64,
  encodeHashToBase64,
  generateSigningKeyPair,
  randomCapSecret,
  setSigningCredentials,
} from "@holochain/client";
import { toRustByteVector } from "./serialization.mjs";
import { conductorUrl } from "./endpoint.mjs";
import { createInterface } from "node:readline";

const lines = process.argv[2] === "--session"
  ? createInterface({ input: process.stdin, crlfDelay: Infinity })[Symbol.asyncIterator]() : null;
const input = JSON.parse(lines ? (await lines.next()).value : readFileSync(0, "utf8"));
let appClient;
let adminClient;

const TRANSFER_CHUNK_BYTES = 256 * 1024;
const MAX_TRANSFER_BYTES = 128 * 1024 * 1024;
const MAX_TRANSFER_MANIFEST_BYTES = 1024 * 1024;

function hashToBase64(value) {
  return encodeHashToBase64(Uint8Array.from(value));
}

function normalizeProfileRecord(record) {
  return {
    holochain_agent_pubkey: hashToBase64(record.agent_pub_key),
    action_hash: hashToBase64(record.action_hash),
    profile: record.profile,
  };
}

function normalizeContributionRecord(record) {
  const contribution = record.contribution;
  return {
    holochain_agent_pubkey: hashToBase64(record.agent_pub_key),
    action_hash: hashToBase64(record.action_hash),
    contribution,
  };
}

function asBytes(value, label) {
  if (value instanceof Uint8Array || Buffer.isBuffer(value)) return Buffer.from(value);
  if (Array.isArray(value)) return Buffer.from(value);
  throw new Error(`${label} did not return byte data.`);
}

async function connectApp() {
  appClient = await AppWebsocket.connect({
    url: conductorUrl(input.app_url),
    token: Uint8Array.from(Buffer.from(input.app_token, "base64")),
    wsClientOptions: { origin: "http://localhost" },
  });
  const appInfo = await appClient.appInfo();
  const roleName = input.role_name ?? "velveteen";
  const roleCells = appInfo?.cell_info?.[roleName] ?? [];
  const provisioned = roleCells.find((cell) => cell.type === "provisioned");
  if (!provisioned?.value?.cell_id) {
    throw new Error(`The installed hApp has no provisioned cell for role '${roleName}'.`);
  }
  return provisioned.value.cell_id;
}

async function callZome(cellId, fnName, payload) {
  return appClient.callZome({
    cell_id: cellId,
    zome_name: "velveteen_coordinator",
    fn_name: fnName,
    payload,
  });
}

function readSigningCredentials(cellId) {
  const path = input.signing_credentials_file;
  let info;
  try {
    info = lstatSync(path);
  } catch (error) {
    if (error?.code === "ENOENT") return null;
    throw error;
  }
  if (!info.isFile() || (info.mode & 0o077) !== 0) {
    throw new Error("Holochain zome signing credentials must be a regular mode-600 file.");
  }
  const saved = JSON.parse(readFileSync(path, "utf8"));
  const credentials = {
    capSecret: Uint8Array.from(Buffer.from(saved.cap_secret, "base64")),
    keyPair: {
      publicKey: Uint8Array.from(Buffer.from(saved.public_key, "base64")),
      privateKey: Uint8Array.from(Buffer.from(saved.private_key, "base64")),
    },
    signingKey: decodeHashFromBase64(saved.signing_key),
  };
  setSigningCredentials(cellId, credentials);
  return credentials;
}

async function ensureSigningCredentials(cellId) {
  if (readSigningCredentials(cellId)) return;
  if (!adminClient) {
    adminClient = await AdminWebsocket.connect({
      url: conductorUrl(input.admin_url),
      wsClientOptions: { origin: "http://localhost" },
    });
  }
  const profileRead = input.operation === "profiles-by-id";
  const discovery = ["discovery-page-v1", "discovery-publish-v1", "keyed-profile-v1"].includes(input.operation);
  const [keyPair, signingKey] = await generateSigningKeyPair(cellId[1]);
  const capSecret = await randomCapSecret();
  await adminClient.client.request({
    type: "grant_zome_call_capability",
    value: {
      cell_id: cellId,
      cap_grant: {
        tag: discovery ? "velveteen-sharded-v1" : profileRead ? "velveteen-profile-read-v1" : "velveteen-peer-service",
        constraint: {
          type: "assigned",
          value: { secret: capSecret, assignees: [signingKey] },
        },
        grant: {
          functions: {
            type: "listed",
            value: discovery ? [
              ["velveteen_coordinator", "discovery_page_v1"],
              ["velveteen_coordinator", "discovery_publish_v1"],
              ["velveteen_coordinator", "publish_keyed_profile_v1"],
            ] : profileRead ? [["velveteen_coordinator", "get_peer_profiles"]] : [
              ["velveteen_coordinator", "get_all_peer_profiles"],
              ["velveteen_coordinator", "get_dataset_provenance_records"],
              ["velveteen_coordinator", "get_model_contributions_for_parent"],
              ["velveteen_coordinator", "publish_agent_peer_profile"],
              ["velveteen_coordinator", "publish_dataset_provenance"],
              ["velveteen_coordinator", "publish_model_contribution"],
              ["velveteen_coordinator", "send_contribution_transfer_signal"],
              ["velveteen_coordinator", "request_contribution_transfer"],
              ["velveteen_coordinator", "send_contribution_transfer_ack"],
              ["velveteen_coordinator", "probe_peer"],
              ["velveteen_coordinator", "publish_generation_vote"],
              ["velveteen_coordinator", "get_generation_votes"],
              ["velveteen_coordinator", "send_checkpoint_message"],
              ["velveteen_coordinator", "get_peer_presence"],
            ],
          },
        },
      },
    },
  });
  const saved = {
    cap_secret: Buffer.from(capSecret).toString("base64"),
    public_key: Buffer.from(keyPair.publicKey).toString("base64"),
    private_key: Buffer.from(keyPair.privateKey).toString("base64"),
    signing_key: encodeHashToBase64(signingKey),
  };
  const descriptor = openSync(input.signing_credentials_file, "wx", 0o600);
  try {
    writeFileSync(descriptor, JSON.stringify(saved));
    fsyncSync(descriptor);
  } catch (error) {
    throw error;
  } finally {
    closeSync(descriptor);
  }
  setSigningCredentials(cellId, { capSecret, keyPair, signingKey });
}

async function main() {
  if (input.operation === "issue-token") {
    adminClient = await AdminWebsocket.connect({
      url: conductorUrl(input.admin_url),
      wsClientOptions: { origin: "http://localhost" },
    });
    if (input.app_port != null) {
      const apps = await adminClient.listApps({});
      if (!apps.some((app) => app.installed_app_id === input.app_id && app.status?.type === "enabled")) {
        throw new Error("The requested Holochain app must be installed and enabled.");
      }
      const interfaces = await adminClient.listAppInterfaces();
      const existing = interfaces.find((entry) => entry.port === input.app_port);
      if (!existing) {
        await adminClient.attachAppInterface({
          port: input.app_port,
          allowed_origins: "http://localhost",
          installed_app_id: input.app_id,
        });
      } else if (existing.installed_app_id && existing.installed_app_id !== input.app_id) {
        throw new Error("The requested app port is already attached to another Holochain app.");
      }
    }
    const issued = await adminClient.issueAppAuthenticationToken({
      installed_app_id: input.app_id,
      expiry_seconds: input.expiry_seconds ?? 86_400,
      single_use: false,
    });
    return {
      token_base64: Buffer.from(issued.token).toString("base64"),
    };
  }

  const cellId = await connectApp();
  if (input.operation === "local-agent") {
    return { agent_pub_key: hashToBase64(appClient.myPubKey) };
  }
  await ensureSigningCredentials(cellId);
  if (lines) {
    // A synchronized peer polls frequently and transports one checkpoint chunk
    // per call. Reuse its authenticated socket, never its credentials across cells.
    let allowed;
    if (input.operation === "profiles-by-id") {
      allowed = new Set(["profiles-by-id"]);
    } else if (input.operation === "contribution-session-v1") {
      // Reuse the local app connection and existing pilot credentials only for
      // this contribution loop. Each read, author check and write still runs.
      allowed = new Set(["local-agent", "list-peer-profiles", "list-datasets",
        "publish-dataset", "list-contributions", "publish-contribution"]);
    } else if (input.operation === "discovery-page-v1") {
      allowed = new Set(["discovery-page-v1", "discovery-publish-v1", "keyed-profile-v1"]);
    } else {
      allowed = new Set(["generation-page", "list-generation-votes", "list-peer-profiles",
        "list-contributions", "checkpoint-message", "publish-generation-vote"]);
    }
    for await (const line of lines) {
      try {
        const request = JSON.parse(line);
        if (!allowed.has(request.operation)) throw new Error("Unsupported session operation");
        const result = await dispatch(cellId, request);
        process.stdout.write(JSON.stringify({ result: result ?? null }) + "\n");
      } catch (error) {
        process.stdout.write(JSON.stringify({ error: String(error).slice(0, 400) }) + "\n");
        break;
      }
    }
    return;
  }
  return dispatch(cellId, input);
}

async function dispatch(cellId, input) {
  if (input.operation === "local-agent") {
    return { agent_pub_key: hashToBase64(appClient.myPubKey) };
  }
  if (input.operation === "discovery-page-v1") {
    const { address, prefix, known = [] } = input;
    if (!Array.isArray(known) || known.length > 16) throw new Error("Too many prior link hashes");
    const page = await callZome(cellId, "discovery_page_v1", {
      address, prefix, known: known.map(id => decodeHashFromBase64(id)),
    });
    if (page.address !== address || page.prefix !== prefix || page.rows.length > 16) {
      throw new Error("Malformed discovery page");
    }
    return { ...page, actions: page.actions.map(hashToBase64), rows: page.rows.map(([author, entry]) => {
      if (entry.address !== address || entry.prefix !== prefix.split(":")[0]) {
        throw new Error("Misrouted discovery item");
      }
      return { author: hashToBase64(author), key: entry.key, body: JSON.parse(entry.body_json) };
    }) };
  }
  if (input.operation === "discovery-publish-v1") {
    return await callZome(cellId, "discovery_publish_v1", input.item);
  }
  if (input.operation === "keyed-profile-v1") {
    return { action_hash: hashToBase64(await callZome(cellId, "publish_keyed_profile_v1", input.profile)) };
  }
  if (input.operation === "publish-generation-vote") {
    return await callZome(cellId, "publish_generation_vote", input.vote);
  }
  if (input.operation === "generation-page") {
    const parents = input.parents;
    if (!Array.isArray(parents) || !parents.length || parents.length > 12 ||
        !parents.every(id => /^sha256:[0-9a-f]{64}$/.test(id))) {
      throw new Error("Invalid generation page");
    }
    const page = {};
    let parent = parents[0];
    for (let i = 0; i < 12 && parent && !Object.hasOwn(page, parent); i++) {
      const votes = await callZome(cellId, "get_generation_votes", parent);
      page[parent] = votes.map(([author, vote]) => ({ author: hashToBase64(author), ...vote }));
      if (parents.length > 1 || !input.follow) {
        parent = parents[i + 1];
      } else {
        // Only a retrieval hint. The Python verifier checks every edge and both signatures.
        const children = new Set();
        for (const [, vote] of votes) {
          try {
            const id = JSON.parse(vote.envelope_json)?.manifest?.model_id;
            if (/^sha256:[0-9a-f]{64}$/.test(id)) children.add(id);
          } catch {}
        }
        parent = children.size === 1 ? [...children][0] : undefined;
      }
    }
    return page;
  }
  if (input.operation === "list-generation-votes") {
    const votes = await callZome(cellId, "get_generation_votes", input.parent_model_id);
    return votes.map(([author, vote]) => ({ author: hashToBase64(author), ...vote }));
  }
  if (input.operation === "publish-peer-profile") {
    const actionHash = await callZome(cellId, "publish_agent_peer_profile", input.profile);
    return {
      action_hash: hashToBase64(actionHash),
      agent_pub_key: hashToBase64(appClient.myPubKey),
    };
  }
  if (input.operation === "profiles-by-id") {
    const ids = input.agent_ids;
    if (!Array.isArray(ids) || !ids.length || ids.length > 16 || new Set(ids).size !== ids.length ||
        !ids.every(id => typeof id === "string" && /^sha256:[0-9a-f]{64}$/.test(id))) {
      throw new Error("Invalid profile lookup batch");
    }
    const result = [];
    for (const id of ids) {
      const records = await callZome(cellId, "get_peer_profiles", id);
      if (result.length + records.length > 1024) throw new Error("Profile lookup batch saturated");
      for (const row of records) {
        if (row.profile?.agent_id !== id) throw new Error("Profile index mismatch");
        result.push(normalizeProfileRecord(row));
      }
    }
    return result;
  }
  if (input.operation === "list-peer-profiles") {
    const records = await callZome(cellId, "get_all_peer_profiles", null);
    return records.map(normalizeProfileRecord);
  }
  if (input.operation === "publish-dataset") {
    const actionHash = await callZome(cellId, "publish_dataset_provenance", input.dataset);
    return { action_hash: hashToBase64(actionHash) };
  }
  if (input.operation === "list-datasets") {
    const records = await callZome(cellId, "get_dataset_provenance_records", input.dataset_id);
    return records.map((record) => ({
      action_hash: hashToBase64(record.action_hash),
      dataset: record.dataset,
    }));
  }
  if (input.operation === "publish-contribution") {
    const contribution = {
      ...input.contribution,
      dataset_action_hash: decodeHashFromBase64(input.dataset_action_hash),
    };
    const actionHash = await callZome(cellId, "publish_model_contribution", contribution);
    return { action_hash: hashToBase64(actionHash) };
  }
  if (input.operation === "list-contributions") {
    const records = await callZome(
      cellId,
      "get_model_contributions_for_parent",
      input.parent_checkpoint_id,
    );
    return records.map(normalizeContributionRecord);
  }
  if (input.operation === "pilot-vote-v1") {
    // SHA-256 of the UTF-8 protocol name. The original hApp authenticates
    // the remote caller of this single, reserved transfer signal.
    const target = "sha256:e95ad61724083bd9a89dae0f9b01b694ede08248f47229b46bb244451a82258c";
    if (input.contribution_id !== target || typeof input.frame_json !== "string"
        || Buffer.byteLength(input.frame_json) > 32768) {
      throw new Error("Invalid pilot approval frame.");
    }
    const frame = JSON.parse(input.frame_json);
    if (frame?.domain !== "velveteen-pilot-votes-v1" ||
        !["request", "response"].includes(frame.kind) || !/^[0-9a-f]{32}$/.test(frame.request)) {
      throw new Error("Invalid pilot approval request.");
    }
    return await callZome(cellId, "send_contribution_transfer_signal", {
      remote_agent: decodeHashFromBase64(input.remote_agent_pubkey),
      signal: {
        type: "chunk", contribution_id: target, chunk_index: 0, total_chunks: 1,
        bytes: toRustByteVector(Buffer.from(input.frame_json, "utf8")),
      },
    });
  }
  if (input.operation === "evolution-generation-v1") {
    // A small, reserved signal on the original transfer hApp. No DHT writes.
    const target = "sha256:5ee3fc75f02d78f686dc9f725e52c4439bb34abb16f93d4969275b9f4aa788a2";
    if (input.contribution_id !== target || !Array.isArray(input.peers) ||
        !input.peers.length || input.peers.length > 16 || typeof input.frame_json !== "string" ||
        Buffer.byteLength(input.frame_json) > 2048 ||
        JSON.parse(input.frame_json)?.domain !== "velveteen-evolution-generation-v1") {
      throw new Error("Invalid evolution generation announcement.");
    }
    const signal = {
      type: "chunk", contribution_id: target, chunk_index: 0, total_chunks: 1,
      bytes: toRustByteVector(Buffer.from(input.frame_json, "utf8")),
    };
    return Promise.all(input.peers.map(async peer => {
      try {
        await callZome(cellId, "send_contribution_transfer_signal", {
          remote_agent: decodeHashFromBase64(peer), signal,
        });
        return true;
      } catch {
        return false;
      }
    }));
  }
  if (input.operation === "push-contribution-transfer") {
    const manifestInfo = lstatSync(input.manifest_path);
    if (!manifestInfo.isFile() || manifestInfo.isSymbolicLink()
        || manifestInfo.size < 1 || manifestInfo.size > MAX_TRANSFER_MANIFEST_BYTES) {
      throw new Error("Contribution manifest file is outside the Holochain transfer limit.");
    }
    const manifestFd = openSync(input.manifest_path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0));
    let manifestBytes;
    try {
      manifestBytes = readFileSync(manifestFd);
    } finally {
      closeSync(manifestFd);
    }
    const manifest = JSON.parse(manifestBytes.toString("utf8"));
    const updatePath = input.update_path;
    const updateInfo = lstatSync(updatePath);
    if (!updateInfo.isFile() || updateInfo.isSymbolicLink()
        || !Number.isSafeInteger(updateInfo.size) || updateInfo.size < 1 || updateInfo.size > MAX_TRANSFER_BYTES) {
      throw new Error("Contribution update file is outside the Holochain transfer limit.");
    }
    const updateFd = openSync(updatePath, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0));
    try {
      const { size } = updateInfo;
      if (!Number.isSafeInteger(size) || size < 1 || size > MAX_TRANSFER_BYTES) {
        throw new Error("Contribution update size is outside the Holochain transfer limit.");
      }
      if (manifestBytes.length < 1 || manifestBytes.length > MAX_TRANSFER_MANIFEST_BYTES) {
        throw new Error("Contribution manifest size is outside the Holochain transfer limit.");
      }
      if (manifest.delta_bytes !== size || manifest.contribution_id !== input.contribution_id) {
        throw new Error("Contribution transfer inputs do not match the signed manifest.");
      }
      const totalChunks = Math.ceil(size / TRANSFER_CHUNK_BYTES);
      if (totalChunks < 1 || totalChunks > 512) {
        throw new Error("Contribution has too many Holochain transfer chunks.");
      }
      const remoteAgent = decodeHashFromBase64(input.remote_agent_pubkey);
      await callZome(cellId, "send_contribution_transfer_signal", {
        remote_agent: remoteAgent,
        signal: {
          type: "manifest",
          contribution_id: input.contribution_id,
          total_chunks: totalChunks,
          manifest_json: toRustByteVector(manifestBytes),
        },
      });
      const start = performance.now();
      for (let chunkIndex = 0; chunkIndex < totalChunks; chunkIndex += 1) {
        const remaining = size - chunkIndex * TRANSFER_CHUNK_BYTES;
        const chunk = Buffer.alloc(Math.min(TRANSFER_CHUNK_BYTES, remaining));
        if (input.bytes_per_second > 0) {
          const sent = chunkIndex * TRANSFER_CHUNK_BYTES + chunk.length;
          const delay = 1000 * sent / input.bytes_per_second - (performance.now() - start);
          if (delay > 0) await new Promise(resolve => setTimeout(resolve, delay));
        }
        let offset = 0;
        while (offset < chunk.length) {
          const count = readSync(updateFd, chunk, offset, chunk.length - offset, null);
          if (count === 0) throw new Error("Contribution update ended before all transfer chunks were read.");
          offset += count;
        }
        await callZome(cellId, "send_contribution_transfer_signal", {
          remote_agent: remoteAgent,
          signal: {
            type: "chunk",
            contribution_id: input.contribution_id,
            chunk_index: chunkIndex,
            total_chunks: totalChunks,
            bytes: toRustByteVector(chunk),
          },
        });
      }
      return { contribution_id: input.contribution_id, total_chunks: totalChunks, update_bytes: size };
    } finally {
      closeSync(updateFd);
    }
  }
  if (input.operation === "retry-contribution-transfer-ack") {
    const manifestInfo = lstatSync(input.manifest_path);
    if (!manifestInfo.isFile() || manifestInfo.isSymbolicLink()
        || !Number.isSafeInteger(manifestInfo.size)
        || manifestInfo.size < 1 || manifestInfo.size > MAX_TRANSFER_MANIFEST_BYTES) {
      throw new Error("Contribution manifest file is outside the Holochain transfer limit.");
    }
    const manifestFd = openSync(input.manifest_path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0));
    let manifestBytes;
    try {
      manifestBytes = readFileSync(manifestFd);
    } finally {
      closeSync(manifestFd);
    }
    const manifest = JSON.parse(manifestBytes.toString("utf8"));
    if (manifest.contribution_id !== input.contribution_id
        || !Number.isSafeInteger(manifest.delta_bytes)
        || manifest.delta_bytes < 1 || manifest.delta_bytes > MAX_TRANSFER_BYTES) {
      throw new Error("Contribution transfer retry does not match the signed manifest.");
    }
    const totalChunks = Math.ceil(manifest.delta_bytes / TRANSFER_CHUNK_BYTES);
    if (totalChunks < 1 || totalChunks > 512) {
      throw new Error("Contribution has too many Holochain transfer chunks.");
    }
    await callZome(cellId, "send_contribution_transfer_signal", {
      remote_agent: decodeHashFromBase64(input.remote_agent_pubkey),
      signal: {
        type: "manifest",
        contribution_id: input.contribution_id,
        total_chunks: totalChunks,
        manifest_json: toRustByteVector(manifestBytes),
      },
    });
    return { contribution_id: input.contribution_id, total_chunks: totalChunks };
  }
  if (input.operation === "request-contribution-transfer") {
    return await callZome(cellId, "request_contribution_transfer", {
      remote_agent: decodeHashFromBase64(input.remote_agent_pubkey),
      contribution_id: input.contribution_id,
    });
  }
  if (input.operation === "ack-contribution-transfer") {
    return await callZome(cellId, "send_contribution_transfer_ack", {
      remote_agent: decodeHashFromBase64(input.remote_agent_pubkey),
      contribution_id: input.contribution_id,
    });
  }
  if (input.operation === "listen-transfer-signals") {
    await callZome(cellId, "get_peer_presence", null);
    const unsubscribe = appClient.on("signal", (signal) => {
      if (signal?.type !== "app" || signal?.value?.zome_name !== "velveteen_coordinator") return;
      const event = signal.value.payload;
      if (!event || typeof event !== "object") return;
      const fromAgent = event.value?.from_agent;
      if (event.type === "transfer") {
        const transfer = event.value?.signal;
        if (!transfer || typeof transfer !== "object") return;
        const normalized = { ...transfer };
        if (transfer.type === "manifest") {
          normalized.manifest_json = Buffer.from(asBytes(transfer.manifest_json, "Transfer manifest")).toString("base64");
        } else if (transfer.type === "chunk") {
          normalized.bytes = Buffer.from(asBytes(transfer.bytes, "Transfer chunk")).toString("base64");
        } else return;
        process.stdout.write(`${JSON.stringify({ event: "transfer", from_agent: hashToBase64(fromAgent), signal: normalized })}\n`);
      } else if (event.type === "checkpoint" && fromAgent) {
        process.stdout.write(`${JSON.stringify({ event: "checkpoint", from_agent: hashToBase64(fromAgent), message: event.value.message })}\n`);
      } else if (event.type === "request" || event.type === "ack") {
        process.stdout.write(`${JSON.stringify({ event: event.type, from_agent: hashToBase64(fromAgent), contribution_id: event.value?.contribution_id })}\n`);
      }
    });
    process.stdout.write(`${JSON.stringify({ status: "listening" })}\n`);
    await new Promise((resolve) => {
      process.once("SIGTERM", resolve);
      process.once("SIGINT", resolve);
    });
    unsubscribe();
    return { status: "stopped" };
  }
  if (input.operation === "checkpoint-message") {
    return await callZome(cellId, "send_checkpoint_message", {
      remote_agent: decodeHashFromBase64(input.remote_agent_pubkey),
      message: input.message,
    });
  }
  if (input.operation === "probe-peer") {
    return await callZome(cellId, "probe_peer", decodeHashFromBase64(input.remote_agent_pubkey));
  }
  if (input.operation === "probe-peers") {
    if (!Array.isArray(input.peers) || input.peers.length > 16) throw new Error("Invalid probe batch");
    return Promise.all(input.peers.map(async peer => {
      try {
        return (await callZome(cellId, "probe_peer", decodeHashFromBase64(peer))) === true;
      } catch {
        return false;
      }
    }));
  }
  throw new Error(`Unsupported bridge operation: ${input.operation}`);
}

try {
  const result = await main();
  if (!lines) process.stdout.write(JSON.stringify(result));
} catch (error) {
  process.stderr.write(`${error?.stack ?? error}\n`);
  process.exitCode = 1;
} finally {
  if (appClient) await appClient.client.close();
  if (adminClient) await adminClient.client.close();
}
