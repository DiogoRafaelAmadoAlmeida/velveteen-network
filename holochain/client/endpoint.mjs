// Only the local conductor owns a WebSocket interface. A peer can never supply
// an endpoint, path or credentials to a Velveteen bridge connection.
export function conductorUrl(raw) {
  const match = typeof raw === "string" && raw.length <= 64 &&
    /^ws:\/\/(127\.0\.0\.1|localhost|\[::1\]):([0-9]{1,5})\/?$/i.exec(raw);
  if (!match || match[0] !== raw || Number(match[2]) < 1 || Number(match[2]) > 65535) {
    throw new TypeError("Expected a loopback Holochain ws URL with an explicit port.");
  }
  // Resolve the localhost alias without consulting DNS.
  const host = match[1].toLowerCase() === "localhost" ? "127.0.0.1" : match[1];
  return new URL(`ws://${host}:${Number(match[2])}/`);
}
