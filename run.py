"""
Unified one-command launcher for Stance Detection Studio.

Starts local Ollama (if not already running), verifies available local models,
and launches the Streamlit application in a single command.

Usage:
    python run.py
    .venv\\Scripts\\python.exe run.py
"""

import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional

import requests

OLLAMA_URL = os.environ.get("OLLAMA_HOST_URL", "http://127.0.0.1:11434").rstrip("/")
DEFAULT_MODEL = os.environ.get("STANCE_DEFAULT_MODEL", "qwen3.5:9b")
PROJECT_DIR = Path(__file__).resolve().parent


def find_ollama_executable() -> Optional[str]:
    """Locate the ollama CLI binary across PATH and standard Windows install paths."""
    found = shutil.which("ollama")
    if found:
        return found
    if os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA", "")
        candidates = [
            Path(local_app) / "Programs" / "Ollama" / "ollama.exe",
            Path(r"C:\Program Files\Ollama\ollama.exe"),
        ]
        for cand in candidates:
            if cand.is_file():
                return str(cand)
    return None


def get_ollama_models(timeout: float = 2.0) -> Optional[List[str]]:
    """Return list of locally available Ollama model tags, or None if server is offline."""
    try:
        resp = requests.get(
            f"{OLLAMA_URL}/api/tags",
            timeout=timeout,
            proxies={"http": None, "https": None},
        )
        resp.raise_for_status()
        return [m["name"] for m in resp.json().get("models", [])]
    except Exception:
        return None


def ensure_ollama_running() -> tuple[Optional[subprocess.Popen], List[str]]:
    """Ensure local Ollama server is reachable; start `ollama serve` if needed."""
    models = get_ollama_models()
    if models is not None:
        print(f"[OK] Ollama server is already running at {OLLAMA_URL}")
        return None, models

    ollama_bin = find_ollama_executable()
    if not ollama_bin:
        print("[ERROR] Ollama executable not found on this machine.")
        print("        Please install Ollama from https://ollama.com/download and retry.")
        sys.exit(1)

    print(f"[INFO] Starting local Ollama server ({ollama_bin} serve)...")
    popen_kwargs = {
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP

    proc = subprocess.Popen([ollama_bin, "serve"], **popen_kwargs)

    # Wait up to 25 seconds for Ollama HTTP API to come online
    deadline = time.time() + 25.0
    while time.time() < deadline:
        if proc.poll() is not None:
            print(f"[ERROR] Ollama server exited unexpectedly (exit code {proc.returncode}).")
            sys.exit(1)
        models = get_ollama_models(timeout=1.5)
        if models is not None:
            print(f"[OK] Ollama server started and ready at {OLLAMA_URL}")
            return proc, models
        time.sleep(0.5)

    print(f"[ERROR] Timed out waiting for Ollama server at {OLLAMA_URL}.")
    proc.terminate()
    sys.exit(1)


def ensure_at_least_one_model(models: List[str]) -> None:
    """If no Ollama models exist locally, pull the recommended default model automatically."""
    if models:
        print(f"[OK] Local models available: {', '.join(models)}")
        return

    ollama_bin = find_ollama_executable()
    if not ollama_bin:
        return
    print(f"[INFO] No local Ollama models found. Pulling default model '{DEFAULT_MODEL}'...")
    subprocess.run([ollama_bin, "pull", DEFAULT_MODEL], check=True)


def stop_process_cleanly(proc: Optional[subprocess.Popen]) -> None:
    if proc is None or proc.poll() is not None:
        return
    print("\n[INFO] Stopping Ollama server started by this launcher...")
    try:
        if os.name == "nt":
            proc.terminate()
        else:
            proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=5)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def main() -> int:
    os.chdir(PROJECT_DIR)
    print("=" * 64)
    print("  Stance Detection Studio - One-Command Launcher")
    print("=" * 64)

    ollama_proc, models = ensure_ollama_running()
    ensure_at_least_one_model(models)

    streamlit_cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(PROJECT_DIR / "app.py"),
        "--server.maxUploadSize=4096",
        "--server.maxMessageSize=4096",
        *sys.argv[1:],
    ]

    print("[INFO] Launching Streamlit app (press Ctrl+C to stop)...")
    try:
        result = subprocess.run(streamlit_cmd)
        return result.returncode
    except KeyboardInterrupt:
        print("\n[INFO] Shutting down Stance Detection Studio...")
        return 0
    finally:
        stop_process_cleanly(ollama_proc)


if __name__ == "__main__":
    raise SystemExit(main())
