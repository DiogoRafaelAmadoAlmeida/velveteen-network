// Read-only onboarding check. Do not print keys, tokens or cell records.
import { AdminWebsocket } from "@holochain/client";

const port = Number(process.argv[2] ?? "8888");
if (!Number.isInteger(port) || port < 1 || port > 65535) throw new Error("Expected a local admin port");
const admin = await AdminWebsocket.connect({
  url: new URL(`ws://127.0.0.1:${port}`),
  wsClientOptions: { origin: "http://localhost" },
});
try {
  const apps = await admin.listApps({});
  for (const app of apps) console.log(app.installed_app_id, app.status.type);
  if (!apps.some(app => app.status.type === "enabled")) {
    console.error("No enabled app on this conductor. Check the sandbox and admin port.");
    process.exitCode = 1;
  }
} finally {
  await admin.client.close();
}
