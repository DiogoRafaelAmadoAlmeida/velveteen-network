"""Optional lossless transfer encoding for two versions of the same Safetensors file."""
import zlib

from .dataset import sha256_bytes


CODEC = "xor4-zlib-v1"
MAX_BASE = 4 * 1024**2


def _xor(a, b):
    return (int.from_bytes(a, "little") ^ int.from_bytes(b, "little")).to_bytes(len(a), "little")


def pack(base, raw):
    if not 0 < len(base) == len(raw) <= MAX_BASE:
        return None
    # Group corresponding bytes of float32 words. High bytes often stay constant.
    # The header is included verbatim in the reversible transform.
    diff = _xor(base, raw)
    encoded = zlib.compress(b"".join(diff[i::4] for i in range(4)), 1)
    return encoded if len(encoded) + 128 < len(raw) else None


def restore(base, encoded, digest):
    size = len(base)
    if not 0 < len(encoded) < size <= MAX_BASE:
        raise ValueError("invalid layer delta size")
    stream = zlib.decompressobj()
    try:
        lanes = stream.decompress(encoded, size + 1)
    except zlib.error as exc:
        raise ValueError("malformed layer delta") from exc
    if len(lanes) != size or not stream.eof or stream.unused_data or stream.unconsumed_tail:
        raise ValueError("incomplete or oversized layer delta")
    diff = bytearray(size)
    start = 0
    for i in range(4):
        end = start + (size + 3 - i) // 4
        diff[i::4] = lanes[start:end]
        start = end
    raw = _xor(base, diff)
    if "sha256:" + sha256_bytes(raw) != digest:
        raise ValueError("incorrect reconstructed layer")
    return raw
