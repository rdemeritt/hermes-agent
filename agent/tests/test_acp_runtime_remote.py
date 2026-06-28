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


def test_option_shaped_host_is_refused():
    # F1: an ssh-option-shaped host (e.g. -oProxyCommand=…) is an
    # argument-injection / local-exec vector — refuse it.
    agent = _agent(
        acp_host="-oProxyCommand=touch /tmp/pwned",
        acp_command=None,
        acp_adapter_version="0.52.0",
    )
    with pytest.raises(RuntimeError, match="must not start with '-'"):
        _build_spawn_command(agent)


def test_remote_command_has_double_dash_before_host():
    # F1 backstop: build_remote_command terminates ssh options with "--" so a
    # "-"-leading host can never be parsed by ssh as an option.
    cmd = build_remote_command("hammer", ["npx", "adapter"])
    assert "--" in cmd
    assert cmd.index("--") < cmd.index("hammer")
    assert cmd[cmd.index("--") + 1] == "hammer"


def test_wrapped_ssh_local_command_is_refused():
    # F3: a wrapped ssh (env ssh …) in the local adapter argv would bypass the
    # remote scrub — refuse it too, not just a bare acp_command="ssh".
    agent = _agent(
        acp_host=None, acp_command="env", acp_args=["ssh", "hammer", "npx", "x"]
    )
    with pytest.raises(RuntimeError, match="ssh"):
        _build_spawn_command(agent)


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


# ---------------------------------------------------------------------------
# Regression: POSIX `env` argument ordering (Phase B billing-critical bug)
# ---------------------------------------------------------------------------
def _env_tokens(remote_cmd: str) -> list[str]:
    import shlex

    toks = shlex.split(remote_cmd)
    return toks[toks.index("env") + 1:] if "env" in toks else []


def _bsd_env_would_fail(env_tokens: list[str]) -> bool:
    """Emulate BSD/macOS ``env`` parsing: ``-…`` OPTIONS, then ``NAME=VALUE``
    OPERANDS, then the utility (after which everything is the utility's args).
    An option appearing AFTER a ``NAME=VALUE`` operand is treated by env as the
    utility — so the intended ``-u`` unset is SILENTLY SKIPPED (the Phase B bug).
    Returns True if that mis-ordering is present (utility args, which may legally
    start with ``-``, are NOT flagged because we stop at the utility boundary).
    """
    seen_assignment = False
    i = 0
    while i < len(env_tokens):
        t = env_tokens[i]
        if t == "-u":
            if seen_assignment:
                return True
            i += 2  # consume -u NAME
            continue
        if t.startswith("-") and t != "-":
            if seen_assignment:
                return True
            i += 1
            continue
        if "=" in t:
            seen_assignment = True
            i += 1
            continue
        return False  # first bare token = the utility; args follow, stop here
    return False


def test_remote_env_ordering_is_bsd_safe():
    cmd = build_remote_command(
        "h", ["npx", "-y", "adapter@1"],
        set_env={"CLAUDE_CODE_EXECUTABLE": "/x/claude"},
    )
    toks = _env_tokens(cmd[-1])
    # BSD/macOS env has no "--" separator
    assert "--" not in toks
    # all -u options precede any KEY=VALUE operand
    last_u = max((i for i, t in enumerate(toks) if t == "-u"), default=-1)
    first_assign = next(
        (i for i, t in enumerate(toks) if "=" in t and not t.startswith("-")),
        len(toks),
    )
    assert last_u < first_assign
    # the emulator agrees this would launch cleanly on BSD/macOS
    assert _bsd_env_would_fail(toks) is False
    # and the scrub is actually present
    joined = " ".join(toks)
    assert "-u ANTHROPIC_API_KEY" in joined
    assert "CLAUDE_CODE_EXECUTABLE=/x/claude" in joined


def test_bsd_env_emulator_catches_the_old_ordering():
    # PROOF the regression fails on the pre-fix layout:
    #   env CLAUDE_CODE_EXECUTABLE=/x -u ANTHROPIC_API_KEY -- npx   (GNU-only)
    old = ["CLAUDE_CODE_EXECUTABLE=/x", "-u", "ANTHROPIC_API_KEY", "--", "npx"]
    assert _bsd_env_would_fail(old) is True
    # the shipped fix passes
    new = ["-u", "ANTHROPIC_API_KEY", "CLAUDE_CODE_EXECUTABLE=/x", "npx"]
    assert _bsd_env_would_fail(new) is False


# ---------------------------------------------------------------------------
# Item 3 — CLI config chain (config.yaml → runtime dict → init_agent)
# ---------------------------------------------------------------------------
def test_init_agent_accepts_acp_remote_params():
    # The cli mixins pass acp_host=/acp_remote_prefix=/… kwargs to init_agent;
    # assert those param names exist (guards against a wiring typo).
    import inspect

    from agent.agent_init import init_agent

    params = set(inspect.signature(init_agent).parameters)
    for name in (
        "acp_host",
        "acp_remote_prefix",
        "acp_claude_code_executable",
        "acp_adapter_version",
        "acp_allow_api_key",
    ):
        assert name in params, f"init_agent missing param {name}"


def test_runtime_provider_emits_acp_fields_for_anthropic_acp(monkeypatch):
    import hermes_cli.runtime_provider as rp

    model_cfg = {
        "provider": "anthropic-acp",
        "acp_host": "hammer",
        "acp_remote_prefix": "export PATH=/x:$PATH;",
        "acp_claude_code_executable": "/usr/local/bin/claude",
        "acp_adapter_version": "0.52.0",
        "acp_allow_api_key": False,
        "default": "claude",
    }
    monkeypatch.setattr(rp, "_get_model_config", lambda *a, **k: model_cfg)
    monkeypatch.setattr(rp, "resolve_provider", lambda *a, **k: "anthropic-acp")
    monkeypatch.setattr(
        rp, "resolve_requested_provider", lambda *a, **k: "anthropic-acp"
    )

    result = rp.resolve_runtime_provider(requested="anthropic-acp")
    assert result["provider"] == "anthropic-acp"
    assert result["api_mode"] == "acp_claude"
    assert result["base_url"] == "acp://claude"
    assert result["acp_host"] == "hammer"
    assert result["acp_remote_prefix"] == "export PATH=/x:$PATH;"
    assert result["acp_claude_code_executable"] == "/usr/local/bin/claude"
    assert result["acp_adapter_version"] == "0.52.0"
    assert result["acp_allow_api_key"] is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
