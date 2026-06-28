"""Sprint 003 Phase A — remote-spawn enforcement, bypass guard, F7 reap, wizard.

All LOCAL: no real SSH, no hammer, no network. Remote-command *construction* and
the bypass guard are pure-function tests; F7 is exercised via a local mock that
forks a grandchild into the session's process group.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.acp_client import build_remote_command  # noqa: E402
from agent.acp_runtime import (  # noqa: E402
    _build_adapter_argv,
    _build_spawn_command,
    _looks_like_ssh,
)
from agent.acp_session import ACPClaudeSession  # noqa: E402

MOCK_ADAPTER = str(Path(__file__).resolve().parent / "fixtures" / "mock_acp_adapter.py")


def _agent(**kw) -> SimpleNamespace:
    # _build_spawn_command reads everything via getattr(..., default), so a
    # SimpleNamespace with only the relevant fields is sufficient.
    return SimpleNamespace(**kw)


# ---------------------------------------------------------------------------
# Item 1 — remote-spawn enforcement + bypass guard
# ---------------------------------------------------------------------------
def test_local_spawn_uses_command_directly():
    agent = _agent(acp_host=None, acp_command=sys.executable, acp_args=["x.py"])
    assert _build_spawn_command(agent) == [sys.executable, "x.py"]


def test_remote_host_routes_through_build_remote_command():
    agent = _agent(
        acp_host="hammer",
        acp_command=None,  # → default npx adapter
        acp_adapter_version="0.52.0",
        acp_claude_code_executable="/usr/local/bin/claude",
        acp_remote_prefix='export PATH="$HOME/.nvm/bin:$PATH";',
        acp_allow_api_key=False,
    )
    cmd = _build_spawn_command(agent)
    assert cmd[0] == "ssh"
    assert cmd[:4] == ["ssh", "-T", "-o", "LogLevel=ERROR"]
    remote = cmd[-1]
    # billing scrub runs on the far side
    assert "-u ANTHROPIC_API_KEY" in remote
    assert "-u CLAUDE_CODE_USE_BEDROCK" in remote
    assert "-u ANTHROPIC_BASE_URL" in remote
    # clean exec (adapter becomes the ssh foreground process; no setsid detach)
    assert "exec env" in remote
    assert "setsid" not in remote
    # CLAUDE_CODE_EXECUTABLE is SET, not unset
    assert "CLAUDE_CODE_EXECUTABLE=/usr/local/bin/claude" in remote
    # PATH prefix + the pinned adapter
    assert "export PATH=" in remote
    assert "claude-agent-acp@0.52.0" in remote


def test_remote_allow_api_key_keeps_key_but_strips_gateway():
    agent = _agent(
        acp_host="hammer", acp_command=None, acp_adapter_version="0.52.0",
        acp_allow_api_key=True,
    )
    remote = _build_spawn_command(agent)[-1]
    assert "-u ANTHROPIC_API_KEY" not in remote
    assert "-u CLAUDE_CODE_USE_BEDROCK" in remote  # gateway flag always stripped


def test_ssh_like_command_without_host_is_refused():
    # The security guard: a hand-set raw ssh command must NOT reach Popen without
    # the remote env-scrub. Require acp_host instead.
    for cmd in ("ssh", "/usr/bin/ssh", "ssh hammer npx adapter"):
        agent = _agent(acp_host=None, acp_command=cmd, acp_args=[])
        with pytest.raises(RuntimeError, match="ssh"):
            _build_spawn_command(agent)


def test_missing_command_and_host_is_an_error():
    with pytest.raises(RuntimeError):
        _build_spawn_command(_agent(acp_host=None, acp_command=None))


def test_looks_like_ssh_helper():
    assert _looks_like_ssh("ssh")
    assert _looks_like_ssh("/usr/bin/ssh")
    assert _looks_like_ssh("ssh -T host cmd")
    assert not _looks_like_ssh(sys.executable)
    assert not _looks_like_ssh("npx")
    assert not _looks_like_ssh("")


def test_default_adapter_argv_uses_pinned_version():
    argv = _build_adapter_argv(_agent(acp_command=None, acp_adapter_version="9.9.9"))
    assert argv == ["npx", "-y", "@agentclientprotocol/claude-agent-acp@9.9.9"]


# ---------------------------------------------------------------------------
# build_remote_command unit coverage (set_env / remote_prefix / reap)
# ---------------------------------------------------------------------------
def test_build_remote_command_set_env_and_prefix():
    cmd = build_remote_command(
        "hammer",
        ["npx", "-y", "adapter@1"],
        set_env={"CLAUDE_CODE_EXECUTABLE": "/x/claude"},
        remote_prefix="export PATH=/opt/bin:$PATH;",
    )
    remote = cmd[-1]
    assert remote.startswith("export PATH=/opt/bin:$PATH; exec env")
    assert "CLAUDE_CODE_EXECUTABLE=/x/claude" in remote
    assert remote.endswith("npx -y adapter@1")


def test_build_remote_command_uses_plain_exec_no_setsid():
    remote = build_remote_command("h", ["adapter"])[-1]
    assert "setsid" not in remote
    assert remote.startswith("exec env")


# ---------------------------------------------------------------------------
# Item 2 — wizard config builder round-trip (pure helper)
# ---------------------------------------------------------------------------
def test_wizard_config_builder_roundtrip():
    from hermes_cli.model_setup_flows import build_anthropic_acp_model_config

    cfg = build_anthropic_acp_model_config(
        model="claude-sonnet",
        host="hammer",
        adapter_version="0.52.0",
        claude_code_executable="/usr/local/bin/claude",
        remote_prefix="export PATH=/x:$PATH;",
        permission_policy="prompt",
        allow_api_key=False,
    )
    assert cfg["provider"] == "anthropic-acp"
    assert cfg["api_mode"] == "acp_claude"
    assert cfg["acp_runtime"] == "acp_claude"  # resolver opt-in
    assert cfg["acp_host"] == "hammer"
    assert cfg["acp_adapter_version"] == "0.52.0"
    assert cfg["acp_claude_code_executable"] == "/usr/local/bin/claude"
    assert cfg["acp_remote_prefix"] == "export PATH=/x:$PATH;"
    assert cfg["acp_allow_api_key"] is False
    assert cfg["default"] == "claude-sonnet"


def test_anthropic_acp_provider_registered():
    from hermes_cli.auth import PROVIDER_REGISTRY

    pc = PROVIDER_REGISTRY["anthropic-acp"]
    assert pc.auth_type == "external_process"
    assert pc.inference_base_url == "acp://claude"


# ---------------------------------------------------------------------------
# Item 4 — F7 local process-group reap
# ---------------------------------------------------------------------------
def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@pytest.mark.skipif(os.name != "posix", reason="process-group reap is POSIX-only")
def test_f7_close_group_reaps_child_subtree(tmp_path):
    pidfile = tmp_path / "child.pid"
    sess = ACPClaudeSession(
        command=[
            sys.executable, MOCK_ADAPTER, "--mode", "permission",
            "--pidfile", str(pidfile),
        ],
        cwd="/tmp/work",
    )
    sess.ensure_started()  # spawns the mock, which forks a sleep grandchild
    deadline = time.time() + 5
    while not pidfile.exists() and time.time() < deadline:
        time.sleep(0.05)
    assert pidfile.exists(), "mock did not write child pidfile"
    child_pid = int(pidfile.read_text().strip())
    assert _pid_alive(child_pid)

    sess.close()  # session/cancel then group-kill

    deadline = time.time() + 5
    while _pid_alive(child_pid) and time.time() < deadline:
        time.sleep(0.05)
    assert not _pid_alive(child_pid), "grandchild orphaned — group reap failed"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
