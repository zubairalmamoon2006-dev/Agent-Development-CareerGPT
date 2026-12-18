"""GPU and host memory sampling.

Static vs dynamic memory, the way this benchmark measures it:

* static  = what loading costs before any request: GPU memory used after the
  server reports healthy, minus the baseline taken before it started. llama.cpp
  allocates the weights, the KV cache for the WHOLE context (-c) and its compute
  buffers at load time, so this is also where the server log's breakdown comes
  from (server.parse_server_log).
* dynamic = what changes while the agent runs:
  - GPU: the sampled peak during a question minus the static level (small with
    llama.cpp, because the KV cache is preallocated; CUDA may still grow its pools),
  - KV cache actually filled per call = context tokens (prompt + cached + generated,
    from the response timings) x bytes per token (KV buffer / n_ctx from the log).
    This is the "context window memory" an agent step really uses,
  - host RAM: RSS of the llama-server process and of this Python process
    (Chroma + the BGE embedder + LangGraph state) sampled over time.

The sampler runs in a thread every `interval` seconds and tags each sample with
the current phase / question id so the timeline can be cut per question.
"""
from __future__ import annotations

import csv
import os
import subprocess
import threading
import time
from pathlib import Path

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None

MiB = 2**20


class GPU:
    """NVML if available (nvidia-ml-py), else nvidia-smi, else 'no GPU'."""

    def __init__(self, index: int = 0):
        self.index, self.kind, self.handle = index, "none", None
        try:
            import pynvml
            pynvml.nvmlInit()
            self.nv = pynvml
            self.handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            self.kind = "nvml"
        except Exception:
            if shutil_which("nvidia-smi"):
                self.kind = "smi"

    @property
    def available(self) -> bool:
        return self.kind != "none"

    def info(self) -> dict:
        if self.kind == "nvml":
            name = self.nv.nvmlDeviceGetName(self.handle)
            mem = self.nv.nvmlDeviceGetMemoryInfo(self.handle)
            return {"name": name.decode() if isinstance(name, bytes) else name,
                    "total_mib": round(mem.total / MiB), "driver":
                    _dec(self.nv.nvmlSystemGetDriverVersion())}
        if self.kind == "smi":
            out = _smi("name,memory.total,driver_version")
            if out:
                name, total, drv = out[0]
                return {"name": name, "total_mib": int(float(total)), "driver": drv}
        return {"name": "none", "total_mib": 0, "driver": ""}

    def used_mib(self) -> float:
        if self.kind == "nvml":
            return self.nv.nvmlDeviceGetMemoryInfo(self.handle).used / MiB
        if self.kind == "smi":
            out = _smi("memory.used")
            return float(out[0][0]) if out else 0.0
        return 0.0

    def util(self) -> float:
        if self.kind == "nvml":
            return float(self.nv.nvmlDeviceGetUtilizationRates(self.handle).gpu)
        if self.kind == "smi":
            out = _smi("utilization.gpu")
            return float(out[0][0]) if out else 0.0
        return 0.0

    def per_process_mib(self) -> dict[int, float]:
        """GPU memory per process id (separates llama-server from this Python process)."""
        if self.kind == "nvml":
            try:
                procs = self.nv.nvmlDeviceGetComputeRunningProcesses(self.handle)
                return {p.pid: (p.usedGpuMemory or 0) / MiB for p in procs}
            except Exception:
                return {}
        if self.kind == "smi":
            try:
                r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                    "--format=csv,noheader,nounits"], capture_output=True,
                                   text=True, timeout=10)
                return {int(a): float(b) for a, b in (l.split(",") for l in r.stdout.strip().splitlines() if l)}
            except Exception:
                return {}
        return {}


def _dec(x):
    return x.decode() if isinstance(x, bytes) else x


def shutil_which(cmd):
    import shutil
    return shutil.which(cmd)


def _smi(fields: str) -> list[list[str]]:
    try:
        r = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10)
        return [[c.strip() for c in l.split(",")] for l in r.stdout.strip().splitlines() if l]
    except Exception:
        return []


def rss_mib(pid: int | None) -> float:
    if not pid or psutil is None:
        return 0.0
    try:
        return psutil.Process(pid).memory_info().rss / MiB
    except Exception:
        return 0.0


def host_used_mib() -> float:
    if psutil is None:
        return 0.0
    vm = psutil.virtual_memory()
    return (vm.total - vm.available) / MiB


class MemorySampler:
    """Background sampler writing memory.csv: t, tag, gpu_used, gpu_util, server and
    python GPU memory (per process), server and python RSS, host used."""

    FIELDS = ["t", "tag", "gpu_used_mib", "gpu_util", "server_gpu_mib", "python_gpu_mib",
              "server_rss_mib", "python_rss_mib", "host_used_mib"]

    def __init__(self, out_csv: str | Path, gpu: GPU | None = None, interval: float = 0.2,
                 server_pid: int | None = None):
        self.out_csv, self.gpu, self.interval = Path(out_csv), gpu or GPU(), interval
        self.server_pid, self.py_pid = server_pid, os.getpid()
        self.tag = "idle"
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._window: list[dict] = []   # samples since the last window_start()

    def sample(self) -> dict:
        per = self.gpu.per_process_mib() if self.gpu.available else {}
        return {"t": round(time.time(), 3), "tag": self.tag,
                "gpu_used_mib": round(self.gpu.used_mib(), 1), "gpu_util": self.gpu.util(),
                "server_gpu_mib": round(per.get(self.server_pid, 0.0), 1) if self.server_pid else 0.0,
                "python_gpu_mib": round(per.get(self.py_pid, 0.0), 1),
                "server_rss_mib": round(rss_mib(self.server_pid), 1),
                "python_rss_mib": round(rss_mib(self.py_pid), 1),
                "host_used_mib": round(host_used_mib(), 1)}

    def _run(self):
        new = not self.out_csv.exists()
        self.out_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(self.out_csv, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=self.FIELDS)
            if new:
                w.writeheader()
            while not self._stop.is_set():
                s = self.sample()
                w.writerow(s)
                with self._lock:
                    self._window.append(s)
                    if len(self._window) > 200_000:
                        del self._window[:100_000]
                f.flush()
                self._stop.wait(self.interval)

    def start(self):
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(5)
        self._thread = None

    def set_tag(self, tag: str):
        self.tag = tag

    def window_start(self):
        with self._lock:
            self._window = []

    def window_peak(self) -> dict:
        """Peak values over the samples since window_start() (at least one fresh sample)."""
        with self._lock:
            rows = list(self._window)
        rows.append(self.sample())
        keys = ["gpu_used_mib", "server_gpu_mib", "python_gpu_mib", "server_rss_mib",
                "python_rss_mib", "host_used_mib", "gpu_util"]
        return {f"peak_{k}": max(r[k] for r in rows) for k in keys} | {"samples": len(rows)}


def snapshot(gpu: GPU, server_pid: int | None = None) -> dict:
    per = gpu.per_process_mib() if gpu.available else {}
    return {"t": time.time(), "gpu_used_mib": round(gpu.used_mib(), 1),
            "server_gpu_mib": round(per.get(server_pid, 0.0), 1) if server_pid else 0.0,
            "python_gpu_mib": round(per.get(os.getpid(), 0.0), 1),
            "server_rss_mib": round(rss_mib(server_pid), 1),
            "python_rss_mib": round(rss_mib(os.getpid()), 1),
            "host_used_mib": round(host_used_mib(), 1)}
