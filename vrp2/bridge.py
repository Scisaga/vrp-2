"""与单个常驻 Rust worker 通信。"""

import collections
import json
import os
import subprocess
from time import monotonic_ns

from .io import ROOT


class BridgeError(RuntimeError):
    pass


class Bridge:
    def __init__(self):
        exe = ROOT / "bridge/target/release" / ("vrp2-bridge.exe" if os.name == "nt" else "vrp2-bridge")
        self.process = subprocess.Popen([str(exe)], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.id = 0
        self.cpu_ns = None
        self.reset_timing()

    def reset_timing(self):
        self.timing = collections.defaultdict(lambda: {"rpc_ns": 0, "worker_ns": 0, "calls": 0})

    def call(self, command, **fields):
        started = monotonic_ns()
        self.id += 1
        request = json.dumps({"id": self.id, "cmd": command, **fields}, separators=(",", ":"), allow_nan=False)
        self.process.stdin.write(request.encode() + b"\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise BridgeError(f"worker exited during {command}: {self.process.poll()}")
        reply = json.loads(line)
        counts = self.timing[command]
        counts["rpc_ns"] += monotonic_ns() - started
        counts["worker_ns"] += reply["worker_us"] * 1000
        counts["calls"] += 1
        self.cpu_ns = reply["cpu_ns"]
        if reply["id"] != self.id or "error" in reply:
            raise BridgeError(f"{command}: {reply.get('error', 'request ID mismatch')}")
        return reply["result"]

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.process.stdin.close()
        self.process.stdout.close()
        self.process.wait(timeout=20)
