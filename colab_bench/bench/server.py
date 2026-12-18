"""llama.cpp server: install, download the GGUF, start/stop, and read what it reports.

Everything here runs INSIDE the Colab notebook: the server listens on 127.0.0.1
only and is used by the agent in the same notebook. Colab's free tier does not
allow driving a runtime mainly through a separate web UI, so do not tunnel it out.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tarfile
import time
import urllib.request
from pathlib import Path

DEFAULT_TAG = os.getenv("LLAMA_CPP_TAG", "b13435")  # 2026-12-17 release; MiniCPM5 needs >= b12847
GITHUB = "https://github.com/ggml-org/llama.cpp"


# --------------------------------------------------------------------------- #
# install
# --------------------------------------------------------------------------- #
def find_server_binary(root: Path) -> Path | None:
    for p in Path(root).rglob("llama-server"):
        if p.is_file():
            return p
    return None


def install_llama_cpp(dest: str | Path, tag: str = DEFAULT_TAG, cuda: str = "12.8",
                      allow_build: bool = True) -> Path:
    """Return the path of llama-server, installing it under dest if needed.

    1. Already there (e.g. dest is on Google Drive from an earlier session): reuse.
    2. Prebuilt Ubuntu CUDA release tarball from GitHub (about a minute).
    3. Fallback: build from source for the T4 (compute capability 7.5), ~10-15 min.
    """
    dest = Path(dest)
    found = find_server_binary(dest)
    if found:
        return found
    dest.mkdir(parents=True, exist_ok=True)
    try:
        for name in (f"llama-{tag}-bin-ubuntu-cuda-{cuda}-x64.tar.gz",
                     f"cudart-llama-{tag}-bin-ubuntu-cuda-{cuda}-x64.tar.gz"):
            url = f"{GITHUB}/releases/download/{tag}/{name}"
            tgz = dest / name
            print(f"downloading {url}")
            urllib.request.urlretrieve(url, tgz)
            with tarfile.open(tgz) as tf:
                tf.extractall(dest, filter="data")
            tgz.unlink()
        found = find_server_binary(dest)
        if found:
            (dest / "LLAMA_CPP_TAG").write_text(tag)  # newer binaries no longer print the build number
            found.chmod(0o755)
            if _binary_runs(found):
                return found
            print("prebuilt llama-server does not run here; building from source")
    except Exception as e:  # network, missing asset, ...
        print(f"prebuilt download failed ({type(e).__name__}: {e})")
    if not allow_build:
        raise RuntimeError("llama-server not installed")
    return build_llama_cpp(dest / "src", tag)


def build_llama_cpp(src: Path, tag: str = DEFAULT_TAG) -> Path:
    if not (src / "CMakeLists.txt").exists():
        subprocess.run(["git", "clone", "--depth", "1", "--branch", tag, f"{GITHUB}.git", str(src)],
                       check=True)
    subprocess.run(["cmake", "-B", "build", "-DGGML_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=75",
                    "-DLLAMA_CURL=OFF", "-DCMAKE_BUILD_TYPE=Release"], cwd=src, check=True)
    subprocess.run(["cmake", "--build", "build", "--target", "llama-server", "-j",
                    str(os.cpu_count() or 2)], cwd=src, check=True)
    found = find_server_binary(src / "build")
    if not found:
        raise RuntimeError("build finished but llama-server was not found")
    (src.parent / "LLAMA_CPP_TAG").write_text(tag)
    return found


def _lib_env(binary: Path) -> dict:
    env = dict(os.environ)
    libdirs = {str(p.parent) for p in binary.parent.parent.rglob("*.so*")} | {str(binary.parent)}
    env["LD_LIBRARY_PATH"] = ":".join(sorted(libdirs) + [env.get("LD_LIBRARY_PATH", "")])
    return env


def _binary_runs(binary: Path) -> bool:
    try:
        r = subprocess.run([str(binary), "--version"], capture_output=True, text=True,
                           timeout=60, env=_lib_env(binary))
        print((r.stdout + r.stderr).strip()[-400:])
        return r.returncode == 0
    except Exception as e:
        print(f"{binary} --version failed: {e}")
        return False


def parse_build(text: str) -> int | None:
    """llama.cpp build number from `llama-server --version` output or a path.

    Older builds print "version: 6123 (abc1234)"; newer releases print a semantic
    version ("version: 1.2.0 (b13435)" or similar), where the build number is the
    "b13435" tag, and the release tarball folder is named llama-b13435. A bare small
    number (the "1" of "1.2.0") is NOT a build number."""
    m = re.search(r"\bb(\d{4,})\b", text)
    if m:
        return int(m.group(1))
    m = re.search(r"version:\s*(\d{4,})\b", text)
    return int(m.group(1)) if m else None


def build_number(binary: Path) -> int | None:
    """Build number of the installed llama-server, or None if it cannot be told."""
    try:
        r = subprocess.run([str(binary), "--version"], capture_output=True, text=True,
                           timeout=60, env=_lib_env(binary))
        b = parse_build(r.stdout + r.stderr)
    except Exception:
        b = None
    if b:
        return b
    for parent in Path(binary).resolve().parents:   # tag written by install_llama_cpp
        tagfile = parent / "LLAMA_CPP_TAG"
        if tagfile.exists():
            return parse_build(tagfile.read_text())
    return parse_build(str(Path(binary).resolve()))


# --------------------------------------------------------------------------- #
# model download
# --------------------------------------------------------------------------- #
def download_model(model: dict, cache_dir: str | Path) -> Path:
    """Download the GGUF (resumable). cache_dir on local disk (/content) is fastest;
    on Google Drive it survives the session but reading 10 GB from Drive is slow."""
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(repo_id=model["repo"], filename=model["file"], local_dir=str(cache_dir))
    return Path(path)


# --------------------------------------------------------------------------- #
# start / stop
# --------------------------------------------------------------------------- #
class LlamaServer:
    def __init__(self, binary: Path, model_path: Path, model: dict, port: int = 8080,
                 ctx_per_slot: int | None = None, parallel: int = 1, log_path: Path | None = None,
                 extra_args: list[str] | None = None):
        self.binary, self.model_path, self.model = Path(binary), Path(model_path), model
        self.port, self.parallel = port, parallel
        self.ctx_per_slot = ctx_per_slot or model["ctx"]
        # The log is written to local disk and copied to log_dest (e.g. Google Drive) on
        # stop/crash: llama-server writing straight into the Drive FUSE mount can lose lines
        # or hit write errors on a long run.
        self.log_dest = Path(log_path or f"llama-server-{port}.log")
        self.log_path = local_log_path(self.log_dest)
        self.extra_args = list(model.get("extra_args", [])) + list(extra_args or [])
        self.proc: subprocess.Popen | None = None
        self.load_seconds: float | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def command(self) -> list[str]:
        return [str(self.binary), "-m", str(self.model_path),
                "--host", "127.0.0.1", "--port", str(self.port),
                "-c", str(self.ctx_per_slot * self.parallel), "-np", str(self.parallel),
                "-ngl", "all",       # every layer on the GPU: we measure GPU memory
                "--fit", "off",      # never let the server silently shrink ctx / offload layers
                "--jinja",           # model's own chat template => native tool calling
                "--metrics", "--no-webui",
                "--alias", self.model["key"],
                # Host RAM: llama-server keeps old prompts in RAM (8 GB by default) and, for
                # sliding-window / hybrid models, up to 32 context checkpoints per slot. Colab
                # has 12.7 GB in total: the defaults got the server killed mid-run.
                "--cache-ram", os.getenv("LLAMA_CACHE_RAM_MIB", "2048"),
                "--ctx-checkpoints", str(self.model.get("ctx_checkpoints", 8)),
                "-lv", "4",          # prints the model/KV/compute buffer sizes (hidden at 3)
                *self.extra_args]    # last, so extra args override the ones above

    def start(self, timeout: float = 900) -> float:
        """Start and wait until /health says ok. Returns load time in seconds."""
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        log = open(self.log_path, "w", encoding="utf-8")
        t0 = time.time()
        self.proc = subprocess.Popen(self.command(), stdout=log, stderr=subprocess.STDOUT,
                                     env=_lib_env(self.binary))
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None:
                time.sleep(0.5)  # let the log flush
                self.sync_log()
                if "couldn't bind" in tail(self.log_path, 200):
                    raise PortInUse(f"port {self.port} is already in use (log: {self.log_path})")
                raise RuntimeError(f"llama-server exited with code {self.proc.returncode}; "
                                   f"last log lines:\n{tail(self.log_path)}")
            if self.health() == "ok":
                self.load_seconds = round(time.time() - t0, 2)
                return self.load_seconds
            time.sleep(1)
        self.stop()  # also copies the log
        raise TimeoutError(f"llama-server not ready after {timeout}s:\n{tail(self.log_path)}")

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None
        self.sync_log()

    def sync_log(self) -> None:
        """Copy the local log to its destination (Drive). Safe to call any time."""
        if self.log_path != self.log_dest and self.log_path.exists():
            try:
                self.log_dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(self.log_path, self.log_dest)
            except OSError as e:
                print(f"could not copy server log to {self.log_dest}: {e}")

    def exit_status(self) -> dict:
        """How the process ended: exit code, or the signal that killed it."""
        code = self.proc.poll() if self.proc else None
        return describe_exit(code)

    @property
    def pid(self) -> int | None:
        return self.proc.pid if self.proc else None

    # ---- endpoints ---- #
    def _get(self, path: str, timeout: float = 5):
        with urllib.request.urlopen(self.base_url + path, timeout=timeout) as r:
            body = r.read().decode("utf-8", "replace")
        return body

    def healthy(self, tries: int = 4) -> bool:
        """False only if the process is gone or /health keeps failing: one slow answer
        from a busy server must not trigger a restart."""
        for i in range(tries):
            if self.health() == "ok":
                return True
            if self.proc is None or self.proc.poll() is not None:
                return False
            if i < tries - 1:
                time.sleep(5)
        return False

    def health(self) -> str:
        try:
            return json.loads(self._get("/health")).get("status", "?")
        except Exception:
            return "down"

    def props(self) -> dict:
        try:
            return json.loads(self._get("/props"))
        except Exception:
            return {}

    def slots(self) -> list:
        try:
            return json.loads(self._get("/slots"))
        except Exception:
            return []

    def metrics(self) -> dict:
        try:
            return parse_prometheus(self._get("/metrics"))
        except Exception:
            return {}

    def log_info(self) -> dict:
        return parse_server_log(self.log_path.read_text(encoding="utf-8", errors="replace"))

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()


def local_log_path(dest: Path) -> Path:
    """Where to actually write a server log: local disk when dest is on a FUSE mount
    (Google Drive in Colab), else dest itself."""
    dest = Path(dest)
    if str(dest).startswith("/content/drive") or os.getenv("BENCH_LOCAL_LOGS"):
        local_dir = Path(os.getenv("BENCH_LOCAL_LOGS") or "/content/bench_logs")
        local_dir.mkdir(parents=True, exist_ok=True)
        return local_dir / dest.name
    return dest


def describe_exit(code: int | None) -> dict:
    """Popen returncode -> readable status. Negative = killed by that signal; 137 or -9 =
    SIGKILL, usually the kernel out-of-memory killer or the runtime itself."""
    if code is None:
        return {"exit_code": None, "status": "running or unknown"}
    out = {"exit_code": code}
    sig = -code if code < 0 else (code - 128 if code > 128 else None)
    if sig:
        linux = {1: "SIGHUP", 2: "SIGINT", 6: "SIGABRT", 7: "SIGBUS", 9: "SIGKILL", 11: "SIGSEGV",
                 13: "SIGPIPE", 15: "SIGTERM"}   # fixed numbers on Linux (Colab)
        out["signal"] = linux.get(sig, f"signal {sig}")
    out["status"] = {"SIGKILL": "killed (SIGKILL: likely out of host memory or killed by the runtime)",
                     "SIGSEGV": "crashed (segmentation fault)", "SIGABRT": "aborted (assert / GGML_ABORT)",
                     "SIGTERM": "terminated", "SIGPIPE": "broken pipe (log/output write failed)",
                     "SIGBUS": "bus error (file read failed, e.g. model on a flaky mount)"
                     }.get(out.get("signal"), "exited" if code >= 0 else "killed by signal")
    return out


def free_port(preferred: int = 8181) -> int:
    """A free local TCP port. Colab's own runtime already listens on 8080."""
    import socket
    for port in (preferred, 0):
        with socket.socket() as sk:
            try:
                sk.bind(("127.0.0.1", port))
                return sk.getsockname()[1]
            except OSError:
                continue
    raise RuntimeError("no free port")


class PortInUse(RuntimeError):
    pass


def tail(path: Path, n: int = 40) -> str:
    try:
        return "\n".join(Path(path).read_text(encoding="utf-8", errors="replace").splitlines()[-n:])
    except Exception:
        return ""


def parse_prometheus(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = re.match(r"([a-zA-Z_:][\w:]*)(\{[^}]*\})?\s+([-+\d.eE]+|NaN)", line)
        if m:
            try:
                out[m.group(1) + (m.group(2) or "")] = float(m.group(3))
            except ValueError:
                pass
    return out


_BUF = re.compile(r"([A-Za-z_]+\d*)\s+(model|KV|RS|compute|output)\s+buffer\s+size\s*[=:]\s*([\d.]+)\s*MiB", re.I)


def parse_server_log(text: str) -> dict:
    """Pull the memory breakdown and model facts llama.cpp prints while loading.

    Buffers are summed per kind and split into GPU (CUDA*) vs host (CPU*):
      model   = weights, KV = attention KV cache reserved for the whole context,
      RS      = recurrent state (hybrid linear-attention models), compute = scratch
      buffers for one forward pass. All are allocated at load time."""
    info: dict = {"buffers_mib": {}, "gpu_mib": {}, "host_mib": {}}
    for dev, kind, mib in _BUF.findall(text):
        kind = kind.lower()
        mib = float(mib)
        if kind == "compute":  # printed again when it grows: keep the largest, do not add up
            mib = max(0.0, mib - info["buffers_mib"].get(f"{dev} {kind}", 0))
        info["buffers_mib"][f"{dev} {kind}"] = info["buffers_mib"].get(f"{dev} {kind}", 0) + mib
        # CUDA0, CUDA1 = GPU memory; CUDA_Host / CPU / CPU_Mapped = host memory
        side = "gpu_mib" if re.fullmatch(r"(CUDA|GPU|ROCm|Vulkan)\d+", dev) else "host_mib"
        info[side][kind] = round(info[side].get(kind, 0) + mib, 2)
    m = re.search(r"model params\s*=\s*([\d.]+)\s*([KMBT])", text)
    if m:
        info["params_reported"] = float(m.group(1)) * {"K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}[m.group(2)]
    m = re.search(r"file type\s*=\s*(.+)", text)
    if m:
        info["file_type"] = m.group(1).strip()
    m = re.search(r"offloaded (\d+)/(\d+) layers to GPU", text)
    if m:
        info["layers_on_gpu"] = f"{m.group(1)}/{m.group(2)}"
    ctx = re.findall(r"\bn_ctx\s*[=:]\s*(\d+)", text)
    if ctx:
        info["n_ctx"] = int(ctx[-1])
    m = re.search(r"flash_attn\s*=\s*(\S+)", text)
    if m:
        info["flash_attn"] = m.group(1)
    m = re.search(r"chat (?:template|format)[^:\n]*:\s*(.+)", text, re.I)
    if m:
        info["chat_format"] = m.group(1).strip()[:120]
    kv = info["gpu_mib"].get("kv", 0) + info["host_mib"].get("kv", 0)
    if kv and info.get("n_ctx"):
        info["kv_bytes_per_token"] = round(kv * 2**20 / info["n_ctx"], 1)
    return info
