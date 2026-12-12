// Rust Vec<u8> uses a MessagePack array. @msgpack/msgpack encodes Uint8Array
// and Buffer values as binary, which Holochain's Rust deserializer rejects.
export function toRustByteVector(value) {
  if (!(value instanceof Uint8Array)) {
    throw new TypeError("Holochain byte-vector input must be a Uint8Array.");
  }
  return Array.from(value);
}
