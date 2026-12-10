import { closeSync, fsyncSync, lstatSync, openSync, readFileSync, writeFileSync } from "node:fs";
import {
  AdminWebsocket,
  AppWebsocket,
  decodeHashFromBase64,
  encodeHashToBase64,
  generateSigningKeyPair,
  randomCapSecret,
  setSigningCredentials,
} from "@holochain/client";

const input = JSON.parse(readFileSync(0, "utf8"));
let appClient;
let adminClient;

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
  return {
    holochain_agent_pubkey: hashToBase64(record.agent_pub_key),
    action_hash: hashToBase64(record.action_hash),
    contribution: record.contribution,
  };
}

async function connectApp() {
  appClient = await AppWebsocket.connect({
    url: new URL(input.app_url),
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
      url: new URL(input.admin_url),
      wsClientOptions: { origin: "http://localhost" },
    });
  }
  const [keyPair, signingKey] = await generateSigningKeyPair(cellId[1]);
  const capSecret = await randomCapSecret();
  await adminClient.client.request({
    type: "grant_zome_call_capability",
    value: {
      cell_id: cellId,
      cap_grant: {
        tag: "velveteen-peer-service",
        constraint: {
          type: "assigned",
          value: { secret: capSecret, assignees: [signingKey] },
        },
        grant: {
          functions: {
            type: "listed",
            value: [
              ["velveteen_coordinator", "get_all_peer_profiles"],
              ["velveteen_coordinator", "get_dataset_provenance_records"],
              ["velveteen_coordinator", "get_model_contributions_for_parent"],
              ["velveteen_coordinator", "publish_agent_peer_profile"],
              ["velveteen_coordinator", "publish_dataset_provenance"],
              ["velveteen_coordinator", "publish_model_contribution"],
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
      url: new URL(input.admin_url),
      wsClientOptions: { origin: "http://localhost" },
    });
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
  if (input.operation === "publish-peer-profile") {
    const actionHash = await callZome(cellId, "publish_agent_peer_profile", input.profile);
    return {
      action_hash: hashToBase64(actionHash),
      agent_pub_key: hashToBase64(appClient.myPubKey),
    };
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
  throw new Error(`Unsupported bridge operation: ${input.operation}`);
}

try {
  const result = await main();
  process.stdout.write(JSON.stringify(result));
} catch (error) {
  process.stderr.write(`${error?.stack ?? error}\n`);
  process.exitCode = 1;
} finally {
  if (appClient) await appClient.client.close();
  if (adminClient) await adminClient.client.close();
}
