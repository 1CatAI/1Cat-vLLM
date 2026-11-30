# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Discover and launch companion 1Cat Studio attached to a running vLLM server.

When a user runs ``vllm serve <model> ...`` directly (i.e. NOT already managed
by 1Cat Studio via ``ONECAT_STUDIO_MANAGED=1`` and NOT opted out via
``--disable-studio``), this launcher detects an installed ``1Cat Studio``
instance, starts it on a companion port, and passes ``ONECAT_STUDIO_ATTACH_*``
environment variables so Studio immediately binds to the running engine with
zero manual configuration and zero duplicate weight loading.
"""

from __future__ import annotations

import atexit
import fcntl
import importlib.util
import os
import shutil
import socket
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from vllm.logger import init_logger

logger = init_logger(__name__)


@dataclass
class StudioInstall:
    mode: str  # "path_checkout" | "python_pkg" | "binary"
    command: list[str]
    env_overrides: dict[str, str]
    root: str


def _studio_checkout_install(root: Path) -> StudioInstall | None:
    """Resolve a 1Cat Studio source checkout or release directory."""
    candidates = [
        root / "studio" / "backend",
        root / "backend",
    ]
    for backend_dir in candidates:
        if not (backend_dir / "onecat" / "__main__.py").is_file():
            continue
        studio_dir = backend_dir.parent
        # Prefer the Studio venv if present beside the checkout, else current Python.
        py_candidates = [
            studio_dir / ".venv" / "bin" / "python",
            root / ".venv" / "bin" / "python",
            Path(sys.executable),
        ]
        python_bin = next(
            (str(p) for p in py_candidates if p.is_file()), sys.executable
        )
        existing_pp = os.environ.get("PYTHONPATH", "")
        pp = (
            f"{backend_dir}{os.pathsep}{existing_pp}"
            if existing_pp
            else str(backend_dir)
        )
        return StudioInstall(
            mode="path_checkout",
            command=[python_bin, "-m", "onecat"],
            env_overrides={"PYTHONPATH": pp},
            root=str(root),
        )
    return None


def discover_onecat_studio() -> StudioInstall | None:
    """Locate an installed 1Cat Studio (env path -> Python package -> CLI -> home)."""
    for env_key in ("ONECAT_STUDIO_PATH", "ONECAT_STUDIO_ROOT"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            found = _studio_checkout_install(Path(raw).expanduser())
            if found is not None:
                return found

    if importlib.util.find_spec("onecat") is not None:
        return StudioInstall(
            mode="python_pkg",
            command=[sys.executable, "-m", "onecat"],
            env_overrides={},
            root="python:onecat",
        )

    binary = shutil.which("onecat-studio")
    if binary:
        return StudioInstall(
            mode="binary",
            command=[binary],
            env_overrides={},
            root=binary,
        )

    for candidate in (
        Path.home() / ".local" / "share" / "onecat-studio" / "current",
        Path.home() / ".local" / "share" / "onecat-studio",
        Path("/opt/onecat-studio"),
    ):
        found = _studio_checkout_install(candidate)
        if found is not None:
            return found

    return None


def _is_port_free(host: str, port: int) -> bool:
    bind_host = "0.0.0.0" if host in ("", "0.0.0.0", "::") else host
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((bind_host, port))
            return True
        except OSError:
            return False


def pick_studio_port(host: str, vllm_port: int, requested: int | None = None) -> int:
    if requested is not None and requested > 0:
        return int(requested)
    for cand in range(8088, 8130):
        if cand != vllm_port and _is_port_free(host, cand):
            return cand
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _select_state_dir(vllm_port: int) -> Path:
    base = Path(
        os.environ.get("ONECAT_STUDIO_HOME")
        or (Path.home() / ".local" / "share" / "onecat-studio")
    ).expanduser()
    base.mkdir(parents=True, exist_ok=True)
    lock_path = base / "manager.lock"
    # If another Studio instance already owns the primary state directory, use
    # an isolated companion state dir so launching never collides on manager.lock.
    try:
        with lock_path.open("a") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        return base
    except OSError:
        isolated = base / f"attached-{vllm_port}"
        isolated.mkdir(parents=True, exist_ok=True)
        return isolated


class CompanionStudioManager:
    """Manages a companion 1Cat Studio process bound to the current vLLM server."""

    def __init__(self) -> None:
        self._proc: subprocess.Popen | None = None
        self.url: str | None = None
        self.port: int | None = None
        self.install_root: str | None = None
        self.status: str = "not_started"
        self.reason: str | None = None

    def start(
        self,
        *,
        vllm_host: str | None,
        vllm_port: int,
        model_path: str,
        served_model_name: str,
        api_key: str | None = None,
        requested_studio_port: int | None = None,
        disabled: bool = False,
    ) -> str | None:
        from vllm import envs

        if os.environ.get("ONECAT_STUDIO_MANAGED", "").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        ):
            self.status = "managed_by_studio"
            self.reason = "ONECAT_STUDIO_MANAGED=1"
            return None

        if disabled or envs.VLLM_1CAT_DISABLE_STUDIO:
            self.status = "disabled"
            self.reason = "disabled_by_user"
            return None

        install = discover_onecat_studio()
        if install is None:
            self.status = "not_installed"
            self.reason = "onecat-studio not found in environment or PATH"
            return None

        bind_host = vllm_host or "0.0.0.0"
        studio_port = pick_studio_port(bind_host, vllm_port, requested_studio_port)
        state_dir = _select_state_dir(vllm_port)

        env = os.environ.copy()
        env.update(install.env_overrides)
        env["ONECAT_STUDIO_ATTACH_PORT"] = str(vllm_port)
        env["ONECAT_STUDIO_ATTACH_PID"] = str(os.getpid())
        env["ONECAT_STUDIO_ATTACH_MODEL"] = served_model_name
        env["ONECAT_STUDIO_ATTACH_MODEL_PATH"] = model_path
        if api_key:
            env["ONECAT_STUDIO_ATTACH_API_KEY"] = api_key

        cmd = [
            *install.command,
            "--host",
            bind_host,
            "--port",
            str(studio_port),
            "--state-dir",
            str(state_dir),
        ]
        log_path = state_dir / "companion-studio.log"
        try:
            log_file = log_path.open("ab")
            self._proc = subprocess.Popen(
                cmd,
                env=env,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            log_file.close()
        except OSError as exc:
            self.status = "failed"
            self.reason = str(exc)
            logger.warning("Failed to launch companion 1Cat Studio: %s", exc)
            return None

        display_host = "127.0.0.1" if bind_host in ("", "0.0.0.0", "::") else bind_host
        self.port = studio_port
        self.url = f"http://{display_host}:{studio_port}"
        self.install_root = install.root
        self.status = "running"
        atexit.register(self.stop)
        logger.info(
            "Companion 1Cat Studio launched (%s) at %s, auto-attaching to vLLM :%d",
            install.mode,
            self.url,
            vllm_port,
        )
        return self.url

    def stop(self) -> None:
        proc = self._proc
        if proc is None or proc.poll() is not None:
            return
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        finally:
            self._proc = None
            self.status = "stopped"
