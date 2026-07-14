"""On-demand lifecycle manager for the local GLM-OCR llama-server.

Design constraints (see repo README for the full writeup):
  - Spawn is guarded by an flock lockfile so two concurrent callers can't
    race to bind the same port.
  - The server is spawned detached (start_new_session=True) so it survives
    the calling process exiting.
  - Readiness is polled via /health, not /v1/chat/completions, with extra
    grace on the first cold start (model + mmproj load can take seconds).
  - A watchdog thread self-shuts-down the server after an idle period so it
    doesn't permanently squat VRAM on a 4GB GPU shared with other CUDA work.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import requests

STATE_DIR = Path(
    os.environ.get("EAGLE_EYES_STATE_DIR", Path.home() / ".local" / "share" / "eagle-eyes")
)
BIN_DIR = STATE_DIR / "bin"
LOCK_FILE = STATE_DIR / "server.lock"
PID_FILE = STATE_DIR / "server.pid"
LOG_FILE = STATE_DIR / "server.log"
LAST_USED_FILE = STATE_DIR / "server.last_used"

HOST = "127.0.0.1"
PORT = int(os.environ.get("EAGLE_EYES_PORT", "8090"))
BASE_URL = f"http://{HOST}:{PORT}"

HF_REPO = os.environ.get("EAGLE_EYES_HF_REPO", "ggml-org/GLM-OCR-GGUF")
IDLE_TIMEOUT_SECONDS = int(os.environ.get("EAGLE_EYES_IDLE_TIMEOUT", "900"))  # 15 min
COLD_START_GRACE_SECONDS = int(os.environ.get("EAGLE_EYES_COLD_START_GRACE", "60"))
WARM_TIMEOUT_SECONDS = int(os.environ.get("EAGLE_EYES_WARM_TIMEOUT", "5"))
READY_POLL_INTERVAL = 0.5

GITHUB_API_LATEST_RELEASE = "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest"


class ServerError(RuntimeError):
    pass


def _has_nvidia_gpu() -> bool:
    return shutil.which("nvidia-smi") is not None


def _gpu_offload_requested() -> bool:
    """GPU offload is now the default when an NVIDIA GPU is present.

    History: this originally crashed on this machine (NVIDIA T600, 4GB VRAM,
    driver 535.309.01) with ErrorOutOfDeviceMemory allocating the ~500MB
    vision-encoder compute buffer, even with VRAM nominally free. That
    looked like a Vulkan driver bug but turned out NOT to be one — it's a
    known llama.cpp bug (ggml-org/llama.cpp#18181): --fit auto-budgeting
    reserves VRAM for LLM weights + KV cache at load time but not for the
    vision encoder's buffer, which only allocates lazily on the first real
    image request. Uncapped, GLM-OCR's default KV cache consumed most of
    the 4GB before that buffer ever got a chance. GPU_CTX_SIZE (see
    _spawn_server) fixes this by capping context size to leave headroom —
    verified working (zero crashes, ~1.0-1.3s warm vs CPU's ~1.8s) across
    repeated real requests, including large images (2700+ vision tokens).

    Flipped to default-on 2026-07-14 now that the fix is verified. This is
    still only verified on one machine/driver/GPU combination, not proven
    universal — if you hit a crash on different hardware,
    describe.py._try_local's one-shot CPU-restart-and-retry is the safety
    net, and EAGLE_EYES_FORCE_GPU=0 disables GPU offload outright (e.g. to
    avoid VRAM contention with other CUDA work, or if your Vulkan
    driver/GPU combination doesn't handle this reliably).
    """
    if not _has_nvidia_gpu():
        return False
    return os.environ.get("EAGLE_EYES_FORCE_GPU") != "0"


def _pick_release_asset(assets: list[dict]) -> dict:
    """Pick a prebuilt llama.cpp release asset for this platform.

    llama.cpp's Linux CI does not currently publish a CUDA build (CUDA is
    Windows-only in their release matrix) — a Vulkan build is used for GPU
    acceleration on Linux instead (works fine against the NVIDIA proprietary
    driver's Vulkan ICD; no CUDA toolkit/runtime version matching needed).
    Falls back to CPU-only if no GPU is detected. Set
    EAGLE_EYES_LLAMA_ASSET_PATTERN to force a specific asset regex.
    """
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "AMD64"):
        raise ServerError(
            f"No auto-download support for {platform.system()}/{platform.machine()}. "
            "Set EAGLE_EYES_LLAMA_SERVER_BIN to a llama-server binary you built/installed yourself."
        )
    candidates = [a for a in assets if a["name"].endswith((".zip", ".tar.gz"))]

    override = os.environ.get("EAGLE_EYES_LLAMA_ASSET_PATTERN")
    if override:
        patterns = [override]
    elif _has_nvidia_gpu():
        patterns = [r"^llama-b\d+-bin-ubuntu-vulkan-x64\.(zip|tar\.gz)$"]
    else:
        patterns = [r"^llama-b\d+-bin-ubuntu-x64\.(zip|tar\.gz)$"]

    for pattern in patterns:
        matches = [a for a in candidates if re.match(pattern, a["name"])]
        if matches:
            return matches[0]

    raise ServerError(
        f"Could not find a matching llama.cpp release asset (tried {patterns}). "
        f"Available: {[a['name'] for a in candidates]}"
    )


def _download_llama_server() -> Path:
    """Download a prebuilt llama-server binary from the latest llama.cpp release."""
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    resp = requests.get(GITHUB_API_LATEST_RELEASE, timeout=30)
    resp.raise_for_status()
    release = resp.json()
    asset = _pick_release_asset(release.get("assets", []))

    with tempfile.TemporaryDirectory() as tmp:
        zip_path = Path(tmp) / asset["name"]
        with requests.get(asset["browser_download_url"], stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(zip_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)

        shutil.unpack_archive(str(zip_path), tmp)

        found = None
        for root, _dirs, files in os.walk(tmp):
            for name in files:
                if name == "llama-server":
                    found = Path(root) / name
                    break
            if found:
                break
        if not found:
            raise ServerError(f"Downloaded asset {asset['name']!r} did not contain llama-server")

        dest = BIN_DIR / "llama-server"
        shutil.copy2(found, dest)
        # Release archives often ship shared libs (libggml*.so, libllama.so) alongside the
        # binary in the same directory — copy those too so llama-server can dlopen them.
        for root, _dirs, files in os.walk(tmp):
            for name in files:
                if name.endswith(".so") or ".so." in name:
                    shutil.copy2(Path(root) / name, BIN_DIR / name)
        dest.chmod(dest.stat().st_mode | stat.S_IEXEC)
        return dest


def resolve_llama_server_binary() -> Path:
    env_bin = os.environ.get("EAGLE_EYES_LLAMA_SERVER_BIN")
    if env_bin:
        return Path(env_bin)
    on_path = shutil.which("llama-server")
    if on_path:
        return Path(on_path)
    cached = BIN_DIR / "llama-server"
    if cached.exists():
        return cached
    return _download_llama_server()


def _is_healthy() -> bool:
    try:
        r = requests.get(f"{BASE_URL}/health", timeout=2)
        return r.status_code == 200
    except requests.RequestException:
        return False


def _read_pid() -> int | None:
    if not PID_FILE.exists():
        return None
    try:
        return int(PID_FILE.read_text().strip())
    except (ValueError, OSError):
        return None


def _process_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def touch_last_used() -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    LAST_USED_FILE.write_text(str(time.time()))


def _select_vulkan_device(binary: Path) -> str | None:
    """Pick a discrete GPU device for llama.cpp's Vulkan backend.

    On machines with both an integrated and a discrete GPU (e.g. Intel UHD +
    NVIDIA T600), llama-server's default layer-split behavior spreads
    offload across *all* listed Vulkan devices, including the iGPU, which is
    worth avoiding regardless. See _gpu_offload_requested() for why GPU
    offload is opt-in rather than default on this codebase.
    """
    try:
        out = subprocess.run(
            [str(binary), "--list-devices"], capture_output=True, text=True, timeout=15
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    # e.g. "  Vulkan1: NVIDIA T600 Laptop GPU (4342 MiB, 4140 MiB free)"
    discrete_markers = ("NVIDIA", "AMD", "Radeon")
    for line in out.splitlines():
        line = line.strip()
        if not line.startswith(("Vulkan", "CUDA", "ROCm")):
            continue
        if any(marker in line for marker in discrete_markers):
            return line.split(":", 1)[0].strip()
    return None


# GPU context-size cap. Root cause (confirmed via testing, not the driver
# theory this originally assumed — see server module docstring below):
# llama.cpp's --fit auto-budgeting reserves VRAM for LLM weights + KV cache
# at load time but NOT for the vision-encoder's compute-graph buffer, which
# is only allocated lazily on the first real image request (llama.cpp
# issue #18181). With no explicit --ctx-size, GLM-OCR defaulted to a large
# KV cache (n_ctx_slot in the tens of thousands) that consumed most of the
# T600's 4GB by the time the ~500MB vision buffer tried to allocate, causing
# ErrorOutOfDeviceMemory. Capping --ctx-size leaves headroom for it.
# Verified: 4096 and 8192 both work reliably (tested against images up to
# 2726 vision tokens); GPU warm latency (~1.0-1.3s) beats CPU (~1.8s) on
# small images with zero crashes across repeated real requests.
GPU_CTX_SIZE = os.environ.get("EAGLE_EYES_GPU_CTX_SIZE", "8192")


def _spawn_server(force_cpu: bool = False) -> None:
    binary = resolve_llama_server_binary()
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    use_gpu = _gpu_offload_requested() and not force_cpu
    ngl = "99" if use_gpu else "0"
    cmd = [
        str(binary),
        "-hf",
        HF_REPO,
        "--host",
        HOST,
        "--port",
        str(PORT),
        "-ngl",
        ngl,
    ]
    if use_gpu:
        device = _select_vulkan_device(binary)
        if device:
            cmd += ["--device", device]
        cmd += ["--ctx-size", GPU_CTX_SIZE]
    env = dict(os.environ)
    # so the release's bundled shared libs (libggml*.so etc.) resolve at runtime
    env["LD_LIBRARY_PATH"] = f"{BIN_DIR}:{env.get('LD_LIBRARY_PATH', '')}"

    log_fh = open(LOG_FILE, "ab")
    proc = subprocess.Popen(
        cmd,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        env=env,
        start_new_session=True,  # detach so it survives the caller exiting
        cwd=str(STATE_DIR),
    )
    PID_FILE.write_text(str(proc.pid))
    touch_last_used()
    _start_idle_watchdog_once()


_watchdog_started = False
_watchdog_lock = threading.Lock()


def _start_idle_watchdog_once() -> None:
    """Best-effort in-process watchdog for THIS caller's session.

    This only covers the case where the same long-lived process that started
    the server also stays alive. For callers that are short-lived CLI
    invocations, idle shutdown is instead enforced lazily: every call to
    ensure_running() checks LAST_USED_FILE age and kills a stale server
    before deciding whether to spawn a fresh one.
    """
    global _watchdog_started
    with _watchdog_lock:
        if _watchdog_started:
            return
        _watchdog_started = True

    def _loop():
        while True:
            time.sleep(30)
            if not LAST_USED_FILE.exists():
                continue
            try:
                idle_for = time.time() - float(LAST_USED_FILE.read_text().strip())
            except (ValueError, OSError):
                continue
            if idle_for > IDLE_TIMEOUT_SECONDS:
                stop_server()
                return

    threading.Thread(target=_loop, daemon=True).start()


def stop_server() -> None:
    pid = _read_pid()
    if pid and _process_alive(pid):
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    if PID_FILE.exists():
        PID_FILE.unlink()


def _reap_stale_idle_server() -> None:
    if not LAST_USED_FILE.exists():
        return
    try:
        idle_for = time.time() - float(LAST_USED_FILE.read_text().strip())
    except (ValueError, OSError):
        return
    if idle_for > IDLE_TIMEOUT_SECONDS:
        stop_server()


def ensure_running(wait_ready: bool = True) -> str:
    """Ensure the local llama-server is running and (optionally) ready.

    Returns the base URL. Guarded by an flock so concurrent callers don't
    race to spawn duplicate servers on the same port.
    """
    _reap_stale_idle_server()

    if _is_healthy():
        touch_last_used()
        return BASE_URL

    STATE_DIR.mkdir(parents=True, exist_ok=True)
    import fcntl  # POSIX-only; this project targets Linux/macOS dev machines

    with open(LOCK_FILE, "w") as lock_fh:
        fcntl.flock(lock_fh, fcntl.LOCK_EX)
        try:
            # re-check after acquiring the lock: another caller may have
            # already spawned the server while we were waiting.
            if not _is_healthy():
                pid = _read_pid()
                if pid and not _process_alive(pid):
                    PID_FILE.unlink(missing_ok=True)
                if not (pid and _process_alive(pid)):
                    _spawn_server()

            if wait_ready:
                _wait_until_ready()
        finally:
            fcntl.flock(lock_fh, fcntl.LOCK_UN)

    touch_last_used()
    return BASE_URL


def _wait_until_ready() -> None:
    deadline = time.time() + COLD_START_GRACE_SECONDS
    while time.time() < deadline:
        if _is_healthy():
            return
        time.sleep(READY_POLL_INTERVAL)
    raise ServerError(
        f"llama-server did not become healthy within {COLD_START_GRACE_SECONDS}s "
        f"(check {LOG_FILE})"
    )


def force_cpu_restart() -> str:
    """Kill the current server (if any) and respawn it CPU-only.

    Used by describe.py as a one-shot recovery when a GPU-offloaded server
    crashes mid-request (health check passed, but the vision-encoder graph
    allocation died on the first real image) — see _gpu_offload_requested().
    """
    stop_server()
    import fcntl

    STATE_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOCK_FILE, "w") as lock_fh:
        fcntl.flock(lock_fh, fcntl.LOCK_EX)
        try:
            _spawn_server(force_cpu=True)
            _wait_until_ready()
        finally:
            fcntl.flock(lock_fh, fcntl.LOCK_UN)
    touch_last_used()
    return BASE_URL


def status() -> dict:
    pid = _read_pid()
    return {
        "healthy": _is_healthy(),
        "pid": pid,
        "alive": bool(pid and _process_alive(pid)),
        "base_url": BASE_URL,
        "log_file": str(LOG_FILE),
    }


if __name__ == "__main__":
    action = sys.argv[1] if len(sys.argv) > 1 else "start"
    if action == "start":
        print(json.dumps({"base_url": ensure_running()}))
    elif action == "stop":
        stop_server()
        print("stopped")
    elif action == "status":
        print(json.dumps(status(), indent=2))
    else:
        print(f"unknown action: {action}", file=sys.stderr)
        sys.exit(1)
