import assert from "node:assert/strict";
import test from "node:test";
import { conductorUrl } from "./endpoint.mjs";

test("local Holochain app and admin URLs stay on loopback", () => {
  for (const port of [1, 80, 8888, 8889, 8906, 8907, 35500, 35505, 65535]) {
    const expected = new URL(`ws://127.0.0.1:${port}/`);
    for (const host of ["127.0.0.1", "localhost", "LOCALHOST"]) {
      assert.equal(conductorUrl(`ws://${host}:${port}`).href, expected.href);
    }
    assert.equal(conductorUrl(`ws://[::1]:${port}/`).hostname, "[::1]");
  }
});

test("reject nonlocal hosts, credentials and ambiguous conductor URLs before connecting", () => {
  for (const value of [
    null, undefined, {}, ["ws://localhost:9000"], "https://127.0.0.1:8000", "ws://localhost",
    "ws://203.0.113.1:9000", "ws://[2001:db8::1]:9000", "ws://192.168.1.1:9000",
    "ws://localhost.example:8889", "ws://user:pass@127.0.0.1:9000", "ws://localhost@peer.example:1",
    "ws://127.0.0.1:0", "ws://[::1]:65536", "ws://127.0.0.1:1/path",
    "ws://localhost:9000?token=test", "ws://localhost:9000#fragment", "ws://localhost:9000\n",
    "ws://localhost:1/../", "ws://127.1:8889", "ws://0.0.0.0:9000", "ws://[::]:9000"
  ]) {
    assert.throws(() => conductorUrl(value), /loopback Holochain/);
  }
});
