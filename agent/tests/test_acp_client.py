"""Unit tests for ``agent/acp_client.py`` driven by a stdlib mock ACP agent.

No real ``claude``, no network, no subscription/API usage: the client spawns the
local mock agent (``fixtures/mock_acp_adapter.py``) via ``[sys.executable, path]``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

# Make the repo root importable so ``import agent.acp_client`` works regardless
# of pytest's rootdir/invocation (agent/tests/ is outside the configured
# testpaths and therefore outside tests/conftest.py's sys.path bootstrap).
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.acp_client import (  # noqa: E402
    API_KEY_ENV_VARS,
    GATEWAY_BILLING_ENV_VARS,
    ACPClient,
    approve_all,
    build_child_env,
    deny_all,
)

MOCK_ADAPTER = str(Path(__file__).resolve().parent / "fixtures" / "mock_acp_adapter.py")


def _spawn_cmd(mode: str = "permission", corrupt: bool = False) -> list[str]:
    cmd = [sys.executable, MOCK_ADAPTER, "--mode", mode]
    if corrupt:
        cmd.append("--corrupt")
    return cmd


def _make_client(mode="permission", corrupt=False, **kwargs) -> ACPClient:
    return ACPClient(_spawn_cmd(mode, corrupt), **kwargs)


# ---- handshake + structured updates ----------------------------------------
def test_handshake_and_session():
    client = _make_client()
    try:
        init = client.initialize()
        assert init.get("protocolVersion") == 1
        session_id = client.new_session(cwd="/tmp/work", mcp_servers=[])
        assert session_id == "mock-session-1"
        assert client.session_id == session_id
    finally:
        client.close()


def test_session_update_parsed_and_delivered():
    updates: list[dict] = []
    client = _make_client(on_update=updates.append, permission_handler=approve_all)
    try:
        client.initialize()
        client.new_session(cwd="/tmp/work")
        result = client.prompt("write a file")
        assert result.get("stopReason") == "end_turn"
    finally:
        client.close()

    kinds = [u.get("sessionUpdate") for u in updates]
    assert "agent_message_chunk" in kinds
    assert "tool_call" in kinds
    # the message chunk content was structured and preserved
    chunk = next(u for u in updates if u.get("sessionUpdate") == "agent_message_chunk")
    assert chunk["content"]["text"] == "Working on it..."
    assert client.updates_seen == len(updates)
    assert client.tool_calls_seen == 1


# ---- permission: approve -----------------------------------------------------
def test_permission_approve_resolves_selected_allow():
    updates: list[dict] = []
    client = _make_client(on_update=updates.append, permission_handler=approve_all)
    try:
        client.initialize()
        client.new_session(cwd="/tmp/work")
        result = client.prompt("write a file")
    finally:
        client.close()

    assert client.permission_requests_seen == 1
    outcome = result["permissionOutcome"]
    assert outcome["outcome"] == "selected"
    assert outcome["optionId"] == "allow-once"
    assert result["toolExecuted"] is True
    # approval => the tool actually ran => a tool_call_update was streamed
    assert any(u.get("sessionUpdate") == "tool_call_update" for u in updates)


# ---- permission: deny (reject option) ---------------------------------------
def test_permission_deny_resolves_reject_and_skips_tool():
    updates: list[dict] = []
    client = _make_client(on_update=updates.append, permission_handler=deny_all)
    try:
        client.initialize()
        client.new_session(cwd="/tmp/work")
        result = client.prompt("write a file")
    finally:
        client.close()

    outcome = result["permissionOutcome"]
    assert outcome["outcome"] == "selected"
    assert outcome["optionId"] == "reject-once"
    assert result["toolExecuted"] is False
    assert not any(u.get("sessionUpdate") == "tool_call_update" for u in updates)


# ---- permission: handler returns None -> cancelled --------------------------
def test_permission_none_resolves_cancelled():
    client = _make_client(permission_handler=lambda tool, opts: None)
    try:
        client.initialize()
        client.new_session(cwd="/tmp/work")
        result = client.prompt("write a file")
    finally:
        client.close()

    assert result["permissionOutcome"]["outcome"] == "cancelled"
    assert result["toolExecuted"] is False


# ---- cancel ------------------------------------------------------------------
def test_cancel_sends_session_cancel():
    # In cancel mode the mock never requests permission; it emits a tool_call and
    # waits. We cancel from on_update the moment the tool_call arrives.
    client = _make_client(mode="cancel")

    def on_update(update: dict) -> None:
        if update.get("sessionUpdate") == "tool_call":
            client.cancel()

    client._on_update = on_update  # set before the turn starts
    try:
        client.initialize()
        client.new_session(cwd="/tmp/work")
        result = client.prompt("write three files")
    finally:
        client.close()

    assert client.cancelled is True
    assert result.get("stopReason") == "cancelled"


# ---- wire corruption tolerance ----------------------------------------------
def test_wire_corruption_is_tolerated():
    client = _make_client(corrupt=True, permission_handler=approve_all)
    try:
        client.initialize()
        client.new_session(cwd="/tmp/work")
        result = client.prompt("write a file")
    finally:
        client.close()

    # the garbage line was counted but did not break the turn
    assert client.wire_corruption_count >= 1
    assert result.get("stopReason") == "end_turn"


# ---- env scrub: unit test of the env builder --------------------------------
def test_build_child_env_strips_api_key_by_default():
    base = {
        "PATH": "/usr/bin",
        "ANTHROPIC_API_KEY": "sk-secret",
        "ANTHROPIC_AUTH_TOKEN": "tok",
        "CLAUDE_CODE_USE_BEDROCK": "1",
        "AWS_BEARER_TOKEN_BEDROCK": "aws",
        "CLAUDE_CODE_USE_VERTEX": "1",
        "HOME": "/home/me",
    }
    env = build_child_env(base)
    for var in API_KEY_ENV_VARS | GATEWAY_BILLING_ENV_VARS:
        assert var not in env, f"{var} should be scrubbed by default"
    assert env["PATH"] == "/usr/bin"
    assert env["HOME"] == "/home/me"
    # input dict is not mutated
    assert "ANTHROPIC_API_KEY" in base


def test_build_child_env_keeps_api_key_when_allowed():
    base = {
        "ANTHROPIC_API_KEY": "sk-secret",
        "ANTHROPIC_AUTH_TOKEN": "tok",
        "CLAUDE_CODE_USE_BEDROCK": "1",
    }
    env = build_child_env(base, allow_api_key=True)
    assert env["ANTHROPIC_API_KEY"] == "sk-secret"
    assert env["ANTHROPIC_AUTH_TOKEN"] == "tok"
    # gateway/routing flags are stripped even with allow_api_key
    assert "CLAUDE_CODE_USE_BEDROCK" not in env


# ---- env scrub: end-to-end via the spawned child ----------------------------
def _child_env_echo(allow_api_key: bool) -> dict:
    base = dict(os.environ)
    base["ANTHROPIC_API_KEY"] = "sk-e2e-secret"
    base["CLAUDE_CODE_USE_BEDROCK"] = "1"
    client = ACPClient(
        _spawn_cmd("env"),
        env_base=base,
        allow_api_key=allow_api_key,
    )
    try:
        init = client.initialize()
    finally:
        client.close()
    return init["_envEcho"]


def test_env_scrub_e2e_default_removes_key():
    echo = _child_env_echo(allow_api_key=False)
    assert echo["ANTHROPIC_API_KEY"] is None
    assert echo["CLAUDE_CODE_USE_BEDROCK"] is None


def test_env_scrub_e2e_allow_api_key_keeps_key():
    echo = _child_env_echo(allow_api_key=True)
    assert echo["ANTHROPIC_API_KEY"] == "sk-e2e-secret"
    # gateway flag still stripped
    assert echo["CLAUDE_CODE_USE_BEDROCK"] is None


# ---- fs/* declined with -32601 ----------------------------------------------
def test_fs_request_declined_method_not_found():
    # Directly exercise the server-request handler: the client must answer
    # fs/* with JSON-RPC -32601 (the Claude adapter never calls these).
    client = _make_client()
    sent: list[dict] = []
    client._send = lambda obj: sent.append(obj)  # type: ignore[assignment]
    client._handle_server_request(
        {"jsonrpc": "2.0", "id": 99, "method": "fs/read_text_file", "params": {}}
    )
    assert sent[-1]["error"]["code"] == -32601
    assert sent[-1]["id"] == 99


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
