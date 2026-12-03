"""The MCP server as a shared daemon: transport selection, loopback-only binding, systemd unit."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from synapse import mcp_server, service
from synapse.cli import app

runner = CliRunner()


@pytest.mark.parametrize("host", ["127.0.0.1", "::1", "localhost", "127.0.0.2"])
def test_loopback_hosts(host):
    assert service.is_loopback(host)


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.20", "example.com", "::"])
def test_other_hosts_are_not_loopback(host):
    assert not service.is_loopback(host)


def test_stdio_stays_the_default(monkeypatch):
    calls = []
    monkeypatch.setattr(mcp_server, "run", lambda *a: calls.append(a))
    assert runner.invoke(app, ["serve-mcp"]).exit_code == 0
    assert calls == [("stdio", "127.0.0.1", 8765)]


def test_http_transport_passes_host_and_port(monkeypatch):
    calls = []
    monkeypatch.setattr(mcp_server, "run", lambda *a: calls.append(a))
    assert runner.invoke(app, ["serve-mcp", "--transport", "http", "--port", "9000"]).exit_code == 0
    assert calls == [("http", "127.0.0.1", 9000)]


def test_the_http_server_is_started_with_the_streamable_transport(monkeypatch):
    seen = []
    monkeypatch.setattr(mcp_server.mcp, "run", lambda **kw: seen.append(kw))
    mcp_server.run("http", "127.0.0.1", 9000)
    assert seen == [{"transport": "streamable-http", "host": "127.0.0.1", "port": 9000}]
    seen.clear()
    mcp_server.run()
    assert seen == [{"transport": "stdio"}]


def test_a_non_loopback_address_is_refused_unless_explicitly_allowed(monkeypatch):
    calls = []
    monkeypatch.setattr(mcp_server, "run", lambda *a: calls.append(a))
    refused = runner.invoke(app, ["serve-mcp", "--transport", "http", "--host", "0.0.0.0"])
    assert refused.exit_code == 2 and "no authentication" in refused.output and not calls
    allowed = runner.invoke(app, ["serve-mcp", "--transport", "http", "--host", "0.0.0.0", "--allow-remote"])
    assert allowed.exit_code == 0 and calls == [("http", "0.0.0.0", 8765)]


def test_an_unknown_transport_is_an_error(monkeypatch):
    monkeypatch.setattr(mcp_server, "run", lambda *a: pytest.fail("started"))
    assert runner.invoke(app, ["serve-mcp", "--transport", "carrier-pigeon"]).exit_code == 2


def test_the_unit_runs_the_http_server_from_the_settings_folder():
    text = service.unit_text("/opt/synapse/bin/synapse", Path("/srv/synapse"), "127.0.0.1", 8765)
    assert "WorkingDirectory=/srv/synapse" in text  # `.env` is read from the working directory
    assert "ExecStart=/opt/synapse/bin/synapse serve-mcp --transport http --host 127.0.0.1 --port 8765" in text
    assert "Restart=on-failure" in text and "WantedBy=default.target" in text


def test_install_service_writes_the_unit_and_starts_it(monkeypatch, tmp_path):
    monkeypatch.setattr(service.sys, "platform", "linux")  # systemd: elsewhere it wrote to the real LaunchAgents
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    commands = []
    monkeypatch.setattr(service.subprocess, "run", lambda argv, **kw: commands.append(argv))
    monkeypatch.setattr(service.shutil, "which", lambda name: "/usr/bin/systemctl" if name == "systemctl" else None)
    result = runner.invoke(app, ["install-service", "--directory", str(tmp_path), "--port", "9100"])
    assert result.exit_code == 0 and "http://127.0.0.1:9100/mcp" in result.output
    unit = tmp_path / "cfg" / "systemd" / "user" / "synapse-mcp.service"
    assert "--port 9100" in unit.read_text() and f"WorkingDirectory={tmp_path}" in unit.read_text()
    assert ["systemctl", "--user", "daemon-reload"] in commands
    assert ["systemctl", "--user", "enable", "--now", "synapse-mcp.service"] in commands


def test_install_service_can_only_write_the_unit(monkeypatch, tmp_path):
    monkeypatch.setattr(service.sys, "platform", "linux")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    commands = []
    monkeypatch.setattr(service.subprocess, "run", lambda argv, **kw: commands.append(argv))
    monkeypatch.setattr(service.shutil, "which", lambda name: "/usr/bin/systemctl" if name == "systemctl" else None)
    result = runner.invoke(app, ["install-service", "--directory", str(tmp_path), "--no-start"])
    assert result.exit_code == 0 and "enable --now" in result.output
    assert not [c for c in commands if "enable" in c]


def test_install_service_refuses_a_public_address(tmp_path):
    result = runner.invoke(app, ["install-service", "--directory", str(tmp_path), "--host", "0.0.0.0"])
    assert result.exit_code == 2


# ----------------------------------------------------------------------------- macOS and Windows
import plistlib  # noqa: E402
import xml.etree.ElementTree as ET  # noqa: E402

from synapse import config  # noqa: E402


@pytest.mark.parametrize(
    "platform, kind",
    [("linux", "linux"), ("darwin", "macos"), ("win32", "windows"), ("cygwin", "windows"), ("freebsd14", "linux")],
)
def test_platform_kind(platform, kind):
    assert service.platform_kind(platform) == kind


def test_each_platform_has_its_own_service_file(monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    assert service.unit_path("linux") == tmp_path / "cfg" / "systemd" / "user" / "synapse-mcp.service"
    assert service.unit_path("macos") == tmp_path / "Library" / "LaunchAgents" / "com.devprojectekla.synapse-mcp.plist"
    assert service.unit_path("windows") == tmp_path / "local" / "synapse" / "synapse-mcp-task.xml"
    assert service.log_path("linux") is None  # journald
    assert service.log_path("macos") == tmp_path / "Library" / "Logs" / "synapse-mcp.log"
    assert service.log_path("windows") == tmp_path / "local" / "synapse" / "synapse-mcp.log"


def test_the_launchd_plist_is_valid_and_restarts_on_failure_only(tmp_path):
    data = plistlib.loads(service.launchd_plist("/u/bin/synapse", tmp_path, "127.0.0.1", 8765, tmp_path / "s.log"))
    assert data["Label"] == "com.devprojectekla.synapse-mcp" and data["RunAtLoad"] is True
    assert data["KeepAlive"] == {"SuccessfulExit": False}  # a clean `uninstall` is not undone
    assert data["ProgramArguments"][:2] == ["/u/bin/synapse", "serve-mcp"]
    assert "--directory" in data["ProgramArguments"] and str(tmp_path) in data["ProgramArguments"]
    assert data["StandardOutPath"] == data["StandardErrorPath"] == str(tmp_path / "s.log")


def test_the_windows_task_is_well_formed_and_quotes_paths_with_spaces():
    directory = Path("C:/Users/Jean Dupont/synapse")
    log = Path("C:/Users/Jean Dupont/AppData/Local/synapse/synapse-mcp.log")
    text = service.windows_task_xml("C:\\tools\\pythonw.exe", directory, "127.0.0.1", 8765, log)
    root = ET.fromstring(text.replace('encoding="UTF-16"', ""))  # must parse as XML
    ns = {"t": "http://schemas.microsoft.com/windows/2004/02/mit/task"}
    assert root.find("t:Triggers/t:LogonTrigger", ns) is not None
    assert root.find("t:Settings/t:ExecutionTimeLimit", ns).text == "PT0S"  # a daemon: no time limit
    assert root.find("t:Settings/t:DisallowStartIfOnBatteries", ns).text == "false"
    assert root.find("t:Settings/t:RestartOnFailure", ns) is not None
    assert root.find("t:Principals/t:Principal/t:RunLevel", ns).text == "LeastPrivilege"  # no admin rights
    args = root.find("t:Actions/t:Exec/t:Arguments", ns).text
    assert args.startswith("-m synapse serve-mcp") and '"C:/Users/Jean Dupont/synapse"' in args
    assert "--log-file" in args and "127.0.0.1" in args


def test_windows_xml_special_characters_are_escaped():
    text = service.windows_task_xml("C:\\a&b\\pythonw.exe", Path("C:/x<y"), "127.0.0.1", 1, Path("C:/l.log"))
    ET.fromstring(text.replace('encoding="UTF-16"', ""))  # & and < would break an unescaped document


def test_the_daemon_runs_without_a_console_on_windows(monkeypatch, tmp_path):
    scripts = tmp_path / "Scripts"
    scripts.mkdir()
    (scripts / "pythonw.exe").write_text("")
    monkeypatch.setattr(service.sys, "executable", str(scripts / "python.exe"))
    assert service.synapse_executable("windows").endswith("pythonw.exe")


def recorded(monkeypatch):
    commands = []
    monkeypatch.setattr(service.subprocess, "run", lambda argv, **kw: commands.append(argv))
    monkeypatch.setattr(service.shutil, "which", lambda name: f"/bin/{name}")
    return commands


def test_macos_install_registers_with_launchctl(monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr(service.os, "getuid", lambda: 501, raising=False)
    commands = recorded(monkeypatch)
    path = service.install(tmp_path / "syn", "127.0.0.1", 8765, kind="macos")
    assert path.suffix == ".plist" and plistlib.loads(path.read_bytes())["Label"] == service.LABEL
    domain = "gui/501"
    assert commands == [
        ["launchctl", "bootout", f"{domain}/{service.LABEL}"],  # replaces an older version first
        ["launchctl", "bootstrap", domain, str(path)],
        ["launchctl", "kickstart", "-k", f"{domain}/{service.LABEL}"],
    ]
    assert (tmp_path / "Library" / "Logs").is_dir()


def test_windows_install_creates_and_runs_the_task(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    commands = recorded(monkeypatch)
    path = service.install(tmp_path / "syn", "127.0.0.1", 8765, kind="windows")
    assert path.read_bytes()[:2] in (b"\xff\xfe", b"\xfe\xff")  # UTF-16 with a BOM, as schtasks expects
    assert commands == [
        ["schtasks", "/Create", "/TN", "Synapse MCP", "/XML", str(path), "/F"],
        ["schtasks", "/Run", "/TN", "Synapse MCP"],
    ]


@pytest.mark.parametrize("kind", ["linux", "macos", "windows"])
def test_no_start_only_writes_the_file(monkeypatch, tmp_path, kind):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    commands = recorded(monkeypatch)
    path = service.install(tmp_path, "127.0.0.1", 8765, start=False, kind=kind)
    assert path.exists()
    assert not [c for c in commands if c[0] in ("launchctl", "schtasks") or "enable" in c]


@pytest.mark.parametrize(
    "kind, expected",
    [
        ("linux", [["systemctl", "--user", "disable", "--now", "synapse-mcp.service"]]),
        ("macos", [["launchctl", "bootout", "gui/501/com.devprojectekla.synapse-mcp"]]),
        ("windows", [["schtasks", "/End", "/TN", "Synapse MCP"], ["schtasks", "/Delete", "/TN", "Synapse MCP", "/F"]]),
    ],
)
def test_uninstall_stops_unregisters_and_deletes_the_file(monkeypatch, tmp_path, kind, expected):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr(service.os, "getuid", lambda: 501, raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    commands = recorded(monkeypatch)
    path = service.install(tmp_path, "127.0.0.1", 8765, start=False, kind=kind)
    commands.clear()
    assert service.uninstall(kind) == path and not path.exists()
    assert [c for c in commands if c[0] != "systemctl" or "daemon-reload" not in c] == expected
    service.uninstall(kind)  # nothing left to remove: no error


def test_manual_start_hints_are_per_platform(tmp_path):
    assert service.manual_start_hint("linux", tmp_path) == "systemctl --user enable --now synapse-mcp"
    assert service.manual_start_hint("macos", tmp_path).startswith("launchctl bootstrap gui/$(id -u) ")
    assert 'schtasks /Create /TN "Synapse MCP" /XML' in service.manual_start_hint("windows", tmp_path)


# ----------------------------------------------------------------------------- --directory and --log-file
def test_directory_makes_the_server_read_its_settings_from_that_folder(monkeypatch, tmp_path):
    folder = tmp_path / "conf"
    folder.mkdir()
    (folder / ".env").write_text("SYNAPSE_DB_PORT=4321\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SYNAPSE_DB_PORT", raising=False)
    seen = []
    monkeypatch.setattr(mcp_server, "run", lambda *a: seen.append(config.get_settings().db_port))
    config.get_settings.cache_clear()
    try:
        result = runner.invoke(app, ["serve-mcp", "--directory", str(folder)])
        assert result.exit_code == 0 and seen == [4321]
    finally:
        config.get_settings.cache_clear()


def test_a_missing_directory_is_an_error(monkeypatch, tmp_path):
    monkeypatch.setattr(mcp_server, "run", lambda *a: pytest.fail("started"))
    result = runner.invoke(app, ["serve-mcp", "--directory", str(tmp_path / "nope")])
    assert result.exit_code == 2


def test_the_log_file_receives_the_output_of_a_console_less_service(tmp_path):
    """Run in a separate process: the redirection replaces sys.stdout/sys.stderr for good."""
    import subprocess as sp
    import sys

    log = tmp_path / "logs" / "synapse.log"
    code = (
        "from synapse import cli, mcp_server;"
        "mcp_server.run = lambda *a: (print('hello from the daemon'), __import__('sys').stderr.write('and its errors\\n'));"
        f"cli.app(['serve-mcp', '--log-file', {str(log)!r}], standalone_mode=False)"
    )
    out = sp.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0 and out.stdout == "" and out.stderr == ""  # nothing went to a console
    assert "hello from the daemon" in log.read_text() and "and its errors" in log.read_text()


def test_python_m_synapse_works_for_services_without_console_scripts():
    import subprocess as sp
    import sys

    out = sp.run([sys.executable, "-m", "synapse", "serve-mcp", "--help"], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0 and "--transport" in out.stdout and "--directory" in out.stdout
