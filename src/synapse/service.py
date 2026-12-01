"""Run the MCP server as a user daemon, shared by every client on the machine.

Over stdio each MCP client (such as Kiro) starts its own server process and pays the embedding-model load
every time. As a daemon, one process serves them all over local HTTP (`streamable-http`).

One service definition per platform, all user-level (no admin rights):
- Linux:   a systemd user unit;
- macOS:   a launchd LaunchAgent;
- Windows: a Task Scheduler task started at logon (run with `pythonw`, so no console window stays open).
"""

from __future__ import annotations

import ipaddress
import os
import plistlib
import shutil
import subprocess
import sys
from pathlib import Path
from xml.sax.saxutils import escape

UNIT = "synapse-mcp.service"  # systemd
LABEL = "com.devprojectekla.synapse-mcp"  # launchd
TASK = "Synapse MCP"  # Windows Task Scheduler
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765


def platform_kind(platform: str | None = None) -> str:
    """linux | macos | windows."""
    p = platform or sys.platform
    return "macos" if p == "darwin" else "windows" if p.startswith(("win", "cygwin")) else "linux"


def is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


# ----------------------------------------------------------------------------- where things live
def _windows_data_dir() -> Path:
    return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "synapse"


def unit_path(kind: str | None = None) -> Path:
    """The service definition file of the platform."""
    kind = kind or platform_kind()
    if kind == "macos":
        return Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"
    if kind == "windows":
        return _windows_data_dir() / "synapse-mcp-task.xml"
    base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / "systemd" / "user" / UNIT


def log_path(kind: str | None = None) -> Path | None:
    """Where the daemon writes its log (Linux: the journal, so None)."""
    kind = kind or platform_kind()
    if kind == "macos":
        return Path.home() / "Library" / "Logs" / "synapse-mcp.log"
    if kind == "windows":
        return _windows_data_dir() / "synapse-mcp.log"
    return None


def synapse_executable(kind: str | None = None) -> str:
    """What the service runs. Windows: `pythonw.exe` (no console window), used with `-m synapse`."""
    kind = kind or platform_kind()
    here = Path(sys.executable).parent
    if kind == "windows":
        pythonw = here / "pythonw.exe"
        return str(pythonw if pythonw.exists() else sys.executable)
    sibling = here / "synapse"
    return str(sibling if sibling.exists() else shutil.which("synapse") or sibling)


def serve_args(host: str, port: int, directory: Path, log_file: Path | None = None) -> list[str]:
    """Arguments of `synapse serve-mcp` for the daemon. `--directory` is where `.env` is read from."""
    args = ["serve-mcp", "--transport", "http", "--host", host, "--port", str(port), "--directory", str(directory)]
    return args + (["--log-file", str(log_file)] if log_file else [])


# ----------------------------------------------------------------------------- definitions
def unit_text(executable: str, directory: Path, host: str, port: int) -> str:
    """systemd unit. WorkingDirectory matters: settings are read from `.env` in the working directory."""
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


def launchd_plist(executable: str, directory: Path, host: str, port: int, log: Path) -> bytes:
    """macOS LaunchAgent: started at login, restarted when it exits with an error."""
    return plistlib.dumps(
        {
            "Label": LABEL,
            "ProgramArguments": [executable, *serve_args(host, port, directory)],
            "WorkingDirectory": str(directory),
            "RunAtLoad": True,
            "KeepAlive": {"SuccessfulExit": False},
            "ThrottleInterval": 5,
            "StandardOutPath": str(log),
            "StandardErrorPath": str(log),
        }
    )


def windows_task_xml(executable: str, directory: Path, host: str, port: int, log: Path) -> str:
    """Task Scheduler definition: at logon of the current user, restarted on failure, no time limit, runs on
    battery. `executable` is pythonw.exe, so the arguments start with `-m synapse`."""
    arguments = " ".join(_quote_windows(a) for a in ["-m", "synapse", *serve_args(host, port, directory, log)])
    return f"""<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <RegistrationInfo><Description>Synapse MCP server (shared project memory)</Description></RegistrationInfo>
  <Triggers><LogonTrigger><Enabled>true</Enabled></LogonTrigger></Triggers>
  <Principals><Principal id="Author"><LogonType>InteractiveToken</LogonType><RunLevel>LeastPrivilege</RunLevel></Principal></Principals>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <StartWhenAvailable>true</StartWhenAvailable>
    <ExecutionTimeLimit>PT0S</ExecutionTimeLimit>
    <RestartOnFailure><Interval>PT1M</Interval><Count>999</Count></RestartOnFailure>
  </Settings>
  <Actions Context="Author">
    <Exec>
      <Command>{escape(executable)}</Command>
      <Arguments>{escape(arguments)}</Arguments>
      <WorkingDirectory>{escape(str(directory))}</WorkingDirectory>
    </Exec>
  </Actions>
</Task>
"""


def _quote_windows(arg: str) -> str:
    return f'"{arg}"' if (" " in arg or not arg) else arg


# ----------------------------------------------------------------------------- install / uninstall
def manual_start_hint(kind: str, path: Path) -> str:
    """How to register and start the service by hand (after `install-service --no-start`)."""
    if kind == "macos":
        return f"launchctl bootstrap gui/$(id -u) {path}"
    if kind == "windows":
        return f'schtasks /Create /TN "{TASK}" /XML "{path}" /F && schtasks /Run /TN "{TASK}"'
    return f"systemctl --user enable --now {UNIT.removesuffix('.service')}"


def _run(*argv: str) -> None:
    subprocess.run(list(argv), check=False, timeout=60, capture_output=True)


def _uid() -> int:
    return os.getuid()


def install(directory: Path, host: str, port: int, start: bool = True, kind: str | None = None) -> Path:
    """Write the service definition of the platform, then register and start it unless `start` is false."""
    kind = kind or platform_kind()
    path = unit_path(kind)
    path.parent.mkdir(parents=True, exist_ok=True)
    exe = synapse_executable(kind)
    log = log_path(kind)
    if log is not None:
        log.parent.mkdir(parents=True, exist_ok=True)
    if kind == "macos":
        path.write_bytes(launchd_plist(exe, directory, host, port, log))
        if start:
            domain = f"gui/{_uid()}"
            _run("launchctl", "bootout", f"{domain}/{LABEL}")  # replace a previous version, if any
            _run("launchctl", "bootstrap", domain, str(path))
            _run("launchctl", "kickstart", "-k", f"{domain}/{LABEL}")
    elif kind == "windows":
        path.write_text(windows_task_xml(exe, directory, host, port, log), encoding="utf-16")
        if start:
            _run("schtasks", "/Create", "/TN", TASK, "/XML", str(path), "/F")
            _run("schtasks", "/Run", "/TN", TASK)
    else:
        path.write_text(unit_text(exe, directory, host, port), encoding="utf-8")
        if shutil.which("systemctl"):
            _run("systemctl", "--user", "daemon-reload")
            if start:
                _run("systemctl", "--user", "enable", "--now", UNIT)
    return path


def uninstall(kind: str | None = None) -> Path:
    """Stop and unregister the service, and delete its definition file. Returns that file's path."""
    kind = kind or platform_kind()
    path = unit_path(kind)
    if kind == "macos":
        _run("launchctl", "bootout", f"gui/{_uid()}/{LABEL}")
    elif kind == "windows":
        _run("schtasks", "/End", "/TN", TASK)
        _run("schtasks", "/Delete", "/TN", TASK, "/F")
    elif shutil.which("systemctl"):
        _run("systemctl", "--user", "disable", "--now", UNIT)
    path.unlink(missing_ok=True)
    if kind == "linux" and shutil.which("systemctl"):
        _run("systemctl", "--user", "daemon-reload")
    return path
