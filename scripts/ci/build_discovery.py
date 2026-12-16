"""Pack only a fresh experimental hApp. No installed or packaged DNA is overwritten."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[2]


def build(dest):
    dest = dest.resolve()
    if not dest.is_relative_to((ROOT / "work").resolve()):
        raise ValueError("use a new directory under ignored work/")
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    target = ROOT / "work" / "discovery-cargo-v1"
    subprocess.run(["cargo", "build", "--release", "--workspace", "--locked", "--jobs", "2",
                    "--target-dir", str(target),
                    "--target", "wasm32-unknown-unknown", "--features", "sharded-v1"],
                   cwd=ROOT, check=True, env={**os.environ, "RUSTFLAGS": '--cfg getrandom_backend="custom"'})
    for name in ("integrity", "coordinator"):
        wasm = f"velveteen_{name}.wasm"
        shutil.copyfile(target / "wasm32-unknown-unknown/release" / wasm, dest / wasm)
    dna = (ROOT / "holochain/dna/dna.yaml").read_text()
    dna = dna.replace("name: velveteen\n", "name: velveteen_sharded_v1\n", 1)
    dna = dna.replace("velveteen-network-v1", "velveteen-isolated-sharded-v1")
    (dest / "dna.yaml").write_text(dna.replace("../../target/wasm32-unknown-unknown/release/", ""))
    app = (ROOT / "holochain/happ/happ.yaml").read_text()
    app = app.replace("velveteen_network", "velveteen_sharded_v1")
    (dest / "happ.yaml").write_text(app.replace("../dna/velveteen.dna", "velveteen_sharded_v1.dna"))
    for kind in ("dna", "app"):
        subprocess.run(["hc", kind, "pack", str(dest)], cwd=dest, check=True)
    bundle = dest / "velveteen_sharded_v1.happ"
    print("Experimental hApp SHA-256", hashlib.sha256(bundle.read_bytes()).hexdigest())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("destination", type=Path)
    build(cli.parse_args().destination)
