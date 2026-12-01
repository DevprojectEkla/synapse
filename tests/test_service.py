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
