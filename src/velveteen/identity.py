from __future__ import annotations

import hashlib
import os
import stat
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey


def public_key_bytes(private_key: Ed25519PrivateKey) -> bytes:
    return private_key.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )


def agent_id_from_public_key(public_key: bytes) -> str:
    if len(public_key) != 32:
        raise ValueError("Ed25519 public keys must be 32 bytes")
    return "sha256:" + hashlib.sha256(public_key).hexdigest()


def create_identity(path: str | Path) -> dict[str, str]:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    private_key = Ed25519PrivateKey.generate()
    private_bytes = private_key.private_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PrivateFormat.Raw,
        encryption_algorithm=serialization.NoEncryption(),
    )
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(target, flags, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(private_bytes)
            stream.flush()
            os.fsync(stream.fileno())
    except Exception:
        target.unlink(missing_ok=True)
        raise
    public_key = public_key_bytes(private_key)
    return {
        "agent_id": agent_id_from_public_key(public_key),
        "public_key": public_key.hex(),
    }


def load_identity(path: str | Path) -> Ed25519PrivateKey:
    target = Path(path)
    info = target.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("identity key path must be a regular file, not a symlink")
    if stat.S_IMODE(info.st_mode) & 0o077:
        raise ValueError("identity key permissions must be private (mode 600); run chmod 600 on the key file")
    raw = target.read_bytes()
    if len(raw) != 32:
        raise ValueError("identity key must contain exactly 32 raw Ed25519 private-key bytes")
    return Ed25519PrivateKey.from_private_bytes(raw)


def verify_signature(public_key: bytes, signature: bytes, message: bytes) -> None:
    if len(public_key) != 32 or len(signature) != 64:
        raise ValueError("invalid Ed25519 public key or signature length")
    Ed25519PublicKey.from_public_bytes(public_key).verify(signature, message)
