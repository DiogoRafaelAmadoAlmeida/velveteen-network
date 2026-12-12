import assert from "node:assert/strict";
import test from "node:test";
import { toRustByteVector } from "./serialization.mjs";

test("encodes Rust Vec<u8> input as an integer array", () => {
  const bytes = Uint8Array.from([0, 1, 127, 128, 255]);
  const result = toRustByteVector(bytes);

  assert.deepEqual(result, [0, 1, 127, 128, 255]);
  assert.ok(Array.isArray(result));
});

test("rejects values that are not byte arrays", () => {
  assert.throws(() => toRustByteVector("abc"), TypeError);
});
