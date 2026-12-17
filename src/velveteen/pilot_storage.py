"""Lossless local storage management for standalone dashboard publications."""
from __future__ import annotations

import os
import re
import shutil
import stat
import tempfile
from dataclasses import dataclass
from pathlib import Path

from . import peer_transport as peer
from .federation import MAX_MANIFEST_BYTES

# The working set is also used for incoming replicas. Keep room for peers.
HIGH_WATER = .75
HISTORY_BYTES = 2 * 1024**3
DISK_RESERVE = 512 * 1024**2
BUNDLE = re.compile("[0-9a-f]{64}")
LOCAL = re.compile("[0-9]{1,24}-[1-9][0-9]{0,23}")


@dataclass(frozen=True)
class Capacity:
    storage: dict[str, int]
    fraction: float
    blocked: str = ""


def _directory(path: Path) -> Path:
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.is_symlink() or not path.is_dir():
        raise ValueError("pilot storage requires a real directory")
    return path


def _inventory(root, pattern):
    """Count matching directories, including unmarked and unpublished ones."""
    sizes = {}
    for path in root.iterdir():
        if not pattern.fullmatch(path.name):
            continue
        if len(sizes) >= peer.MAX_SHARED_BUNDLES:
            raise ValueError("pilot storage inventory exceeds its local bundle limit")
        if path.is_symlink() or not path.is_dir():
            raise ValueError("invalid pilot storage directory")
        size = 0
        for filename in ("manifest.json", "update.safetensors"):
            info = (path / filename).lstat()
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("invalid pilot storage file")
            size += info.st_size
        sizes[path.name] = size
    return sizes


class PilotStorage:
    def __init__(self, output: Path, shared: Path, agent: str, *, standalone: bool):
        self.output, self.shared = _directory(output), _directory(shared)
        self.agent, self.standalone = agent, standalone
        self.history = shared / ".pilot-history"
        self.receipts = shared / ".pilot-published"
        self.retired = 0
        if standalone:
            _directory(self.history)
            _directory(self.receipts)

    def confirmed(self, original: Path, contribution_id: str) -> None:
        """Only for a newly created, successfully published dashboard bundle.

        Replace the disposable second tensor allocation atomically. Both file
        names remain valid, including for readers already holding an open file.
        Leave cross-device or unsupported filesystems as independent copies.
        """
        if not self.standalone or original.parent != self.output or not LOCAL.fullmatch(original.name):
            return
        name = peer.PeerBundleStore._folder_name(contribution_id)
        shared = self.shared / name
        manifest = peer._bundle_manifest(original, verify_delta=True)
        if (manifest["agent_id"] != self.agent or manifest["contribution_id"] != contribution_id
                or peer._bundle_manifest(shared, verify_delta=True) != manifest):
            raise ValueError("pilot publication does not match the signed original")
        try:
            with tempfile.TemporaryDirectory(dir=self.output, prefix=".dedup-") as tmp:
                link = Path(tmp) / "update.safetensors"
                os.link(shared / link.name, link, follow_symlinks=False)
                os.replace(link, original / link.name)
        except OSError:
            return
        # A crash before this exclusive create leaves an unmarked, protected
        # bundle. A receipt never gives permission to delete the last copy.
        marker = _directory(self.receipts) / name
        with marker.open("x", encoding="ascii") as stream:
            stream.write(original.name)

    def _archive(self, name):
        marker = self.receipts / name
        try:
            info = marker.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_size > 49:
                return False
            local = marker.read_text(encoding="ascii")
            if not LOCAL.fullmatch(local):
                return False
            source, original = self.shared / name, self.output / local
            target = self.history / name
            if target.exists() or target.is_symlink():
                return False
            manifest = peer._bundle_manifest(source, verify_delta=True)
            if (manifest["agent_id"] != self.agent or manifest["contribution_id"] != "sha256:" + name
                    or peer._bundle_manifest(original, verify_delta=True) != manifest
                    or not (source / "update.safetensors").samefile(original / "update.safetensors")):
                return False
            # Same filesystem, atomic move. The peer can resolve either path
            # by content ID, even if the dashboard exits before receipt cleanup.
            source.rename(target)
        except (OSError, ValueError):
            return False
        self.retired += 1
        try:
            marker.unlink()
        except OSError:
            pass
        return True

    def prepare(self, model_bytes: int) -> Capacity:
        # The delta is FP32, like the local model. Allow for its Safetensors
        # header, a full manifest, a second copy, and temporary optimizer state.
        needed = model_bytes + 4096 + MAX_MANIFEST_BYTES
        hot = _inventory(_directory(self.shared), BUNDLE)
        used = sum(hot.values())
        count_limit, limit = peer.MAX_SHARED_BUNDLES, peer.MAX_SHARED_BYTES
        local = _inventory(_directory(self.output), LOCAL)
        local_bytes = sum(local.values())
        cold = {}
        if self.standalone:
            cold = _inventory(_directory(self.history), BUNDLE)
            _directory(self.receipts)
        cold_bytes = sum(cold.values())

        def pressure():
            return max((used + needed) / limit, (len(hot) + 1) / count_limit)

        can_move = self.standalone and pressure() > HIGH_WATER and peer.history_reader_online(self.history)
        if can_move:
            # Never delay a Holochain transfer, including its acknowledgement
            # retries. Recheck under the reader/writer lease on the next pass.
            try:
                with peer.shared_lease(self.shared, exclusive=True):
                    candidates = [n for n in hot if (self.receipts / n).is_file()]
                    for name in sorted(candidates, key=lambda n: (self.receipts / n).lstat().st_mtime_ns):
                        if pressure() <= HIGH_WATER or len(cold) >= count_limit:
                            break
                        if cold_bytes + hot[name] <= HISTORY_BYTES and self._archive(name):
                            cold[name] = hot.pop(name)
                            cold_bytes += cold[name]
                            used -= cold[name]
            except BlockingIOError:
                pass

        reason = ""
        if used + needed > limit or len(hot) >= count_limit:
            reason = "Shared storage needs space or a peer transfer is still active"
            if self.standalone and not can_move:
                reason = "Start the updated peer service to archive signed updates safely"
        elif local_bytes + needed > HISTORY_BYTES or len(local) >= count_limit:
            reason = "Signed update history needs space. Preserve it before freeing storage"
        else:
            reservations = {}
            for path, required in ((self.output, needed), (self.shared, needed),
                                   (Path(tempfile.gettempdir()), 6 * needed)):
                device = path.stat().st_dev
                reservations[device] = reservations.get(device, 0) + required
                if shutil.disk_usage(path).free < DISK_RESERVE + reservations[device]:
                    reason = "Low free disk space for training and publication"
                    break
        storage = dict(used_bytes=used, limit_bytes=limit, retired=self.retired,
                       history_bytes=local_bytes, history_limit_bytes=HISTORY_BYTES,
                       archived=len(cold))
        fraction = max(used / limit, len(hot) / count_limit,
                       local_bytes / HISTORY_BYTES, len(local) / count_limit)
        return Capacity(storage, fraction, reason)
