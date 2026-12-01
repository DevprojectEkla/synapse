"""Run the MCP server as a user daemon (systemd), shared by every client on the machine.

Over stdio each MCP client (such as Kiro) starts its own server process and pays the embedding-model load
every time. As a daemon, one process serves them all over local HTTP (`streamable-http`).
"""

from __future__ import annotations

import ipaddress
import os
import shutil
import subprocess
import sys
from pathlib import Path

UNIT = "synapse-mcp.service"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765


def is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def unit_path() -> Path:
    base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / "systemd" / "user" / UNIT


def synapse_executable() -> str:
    sibling = Path(sys.executable).parent / "synapse"
    return str(sibling if sibling.exists() else shutil.which("synapse") or sibling)


def unit_text(executable: str, directory: Path, host: str, port: int) -> str:
    """The unit. WorkingDirectory matters: settings are read from `.env` in the working directory."""
    return (
        "[Unit]\n"
        "Description=Synapse MCP server (shared project memory)\n"
        "After=network.target\n\n"
        "[Service]\n"
        f"WorkingDirectory={directory}\n"
        f"ExecStart={executable} serve-mcp --transport http --host {host} --port {port}\n"
        "Restart=on-failure\n"
        "RestartSec=3\n\n"
        "[Install]\n"
        "WantedBy=default.target\n"
    )


def install(directory: Path, host: str, port: int, start: bool = True) -> Path:
    """Write the user unit; enable and start it unless `start` is false."""
    path = unit_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(unit_text(synapse_executable(), directory, host, port), encoding="utf-8")
    if shutil.which("systemctl"):
        subprocess.run(["systemctl", "--user", "daemon-reload"], check=False, timeout=30)
        if start:
            subprocess.run(["systemctl", "--user", "enable", "--now", UNIT], check=False, timeout=60)
    return path
