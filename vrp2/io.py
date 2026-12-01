"""实验文件原子写入与版本标识。"""

import gzip
import hashlib
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT.parent / "vrp-1"
MODEL = "Qwen/Qwen3.5-0.8B-Base"
REVISION = "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"
MODEL_SHA256 = "c2b1e5a17d9c1e27685d92ed9b382911ebb99955ecd89052d1721241adfbab6c"
ENGINE_REVISION = "08dd04c6fad391b19ee1c13c87706a926a556b30"
DEPENDENCY_ENGINE_REVISION = "43d52e7bd58cbc7266bf8ee2b47816f27dcacff1"
SCHEMA = 1


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def read(path):
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return json.load(stream)
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    payload = encoded(value) + b"\n"
    temporary.write_bytes(gzip.compress(payload, compresslevel=3, mtime=0) if path.suffix == ".gz" else payload)
    temporary.replace(path)


def files_digest(root, files):
    entries = [(p.relative_to(root).as_posix(), hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest())
               for p in sorted(files)]
    return digest(entries)


def git(root, *args):
    result = subprocess.run(["git", "-C", str(root), *args], capture_output=True, encoding="utf-8", errors="replace")
    return result.stdout.strip() if result.returncode == 0 else None


def provenance(required_engine=ENGINE_REVISION):
    marker = ENGINE / ".vrp1-revision"
    revision = git(ENGINE, "rev-parse", "HEAD") or (marker.read_text().strip() if marker.exists() else None)
    if revision != required_engine:
        raise ValueError(f"需要 vrp-1 修订 {required_engine}，实际为 {revision}")
    core = ENGINE / "crates/vrp-core"
    engine_hash = files_digest(ENGINE, [ENGINE / "Cargo.toml", core / "Cargo.toml", *core.glob("src/**/*.rs")])
    code = [*ROOT.glob("vrp2/*.py"), *ROOT.glob("bridge/src/**/*.rs"), *ROOT.glob("bridge/Cargo.*"),
            *ROOT.glob("configs/*.json"), ROOT / "requirements.txt"]
    source = ROOT / "runs/deployed-source.json"
    revision_record = read(source) if source.exists() else {
        "git_head": git(ROOT, "rev-parse", "HEAD"), "working_tree": git(ROOT, "status", "--porcelain"),
    }
    return {"schema": SCHEMA, "engine_revision": revision, "engine_hash": engine_hash,
            "engine_patch": git(ENGINE, "diff", "HEAD", "--", "Cargo.toml", "crates/vrp-core") or None,
            "code_hash": files_digest(ROOT, [p for p in code if p.exists()]), **revision_record}
