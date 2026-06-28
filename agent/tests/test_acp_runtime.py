"""Integration tests for the native ACP-Claude runtime (ADR-002).

Drives the projector (`agent/acp_session.py`) and turn driver
(`agent/acp_runtime.py`) end-to-end against the local stdlib mock adapter — no
real claude, no network, no subscription/API usage.
"""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.acp_runtime import run_acp_claude_turn  # noqa: E402
from agent.acp_session import (  # noqa: E402
    ACPClaudeSession,
    TurnResult,
    _content_text,
)

_FIX = Path(__file__).resolve().parent / "fixtures"
MOCK_ADAPTER = str(_FIX / "mock_acp_adapter.py")


def _spawn(mode: str = "permission") -> list[str]:
    return [sys.executable, MOCK_ADAPTER, "--mode", mode]


# ---------------------------------------------------------------------------
# Projector (ACPClaudeSession) — session/update → OpenAI-shape messages
# ---------------------------------------------------------------------------
def test_projector_approve_maps_tool_call_and_result():
    sess = ACPClaudeSession(
        command=_spawn("permission"),
        cwd="/tmp/work",
        approval_callback=lambda command, description, allow_permanent: "once",
    )
    try:
        result = sess.run_turn(user_input="write a file")
    finally:
        sess.close()

    assert isinstance(result, TurnResult)
    assert result.interrupted is False
    assert result.error is None
    assert result.tool_iterations == 1
    assert result.final_text == "Working on it..."
    assert result.session_id == "mock-session-1"

    roles = [m["role"] for m in result.projected_messages]
    assert roles == ["assistant", "tool", "assistant"]

    asst = result.projected_messages[0]
    assert asst["tool_calls"][0]["id"] == "tool-1"
    assert asst["tool_calls"][0]["function"]["name"] == "edit"
    assert "PWNED.txt" in asst["tool_calls"][0]["function"]["arguments"]

    tool_msg = result.projected_messages[1]
    assert tool_msg["tool_call_id"] == "tool-1"
    assert tool_msg["content"] == "wrote 1 file"

    # usage streamed on the approve path is normalized to canonical fields
    assert result.token_usage_last is not None
    assert result.token_usage_last["inputTokens"] == 1200
    assert result.token_usage_last["totalTokens"] == 1280


def test_projector_deny_skips_tool_and_closes_dangling_call():
    sess = ACPClaudeSession(
        command=_spawn("permission"),
        cwd="/tmp/work",
        approval_callback=lambda command, description, allow_permanent: "deny",
    )
    try:
        result = sess.run_turn(user_input="write a file")
    finally:
        sess.close()

    assert result.tool_iterations == 0
    # the dangling tool_call (denied → no tool_call_update) is closed so the
    # transcript stays a valid assistant→tool pairing
    roles = [m["role"] for m in result.projected_messages]
    assert roles == ["assistant", "tool", "assistant"]
    assert result.projected_messages[1]["content"] == "[tool not executed]"
    assert result.token_usage_last is None  # no usage emitted on deny


def test_projector_cancel_sets_interrupted():
    sess = ACPClaudeSession(command=_spawn("cancel"), cwd="/tmp/work")
    # Cancel the moment the tool_call streams (mock cancel mode then completes
    # the prompt with stopReason=cancelled).
    sess._on_event = lambda kind, update: (
        sess.request_interrupt() if kind == "tool_call" else None
    )
    try:
        result = sess.run_turn(user_input="edit three files")
    finally:
        sess.close()

    assert result.interrupted is True


def test_permission_handler_choice_mapping():
    # The bridge maps approval choices to ACP option kinds.
    sess = ACPClaudeSession(command=_spawn("permission"), cwd="/tmp/work")
    options = [
        {"optionId": "allow-once", "kind": "allow_once"},
        {"optionId": "allow-always", "kind": "allow_always"},
        {"optionId": "reject-once", "kind": "reject_once"},
    ]
    assert sess._map_choice_to_option("always", options) == "allow-always"
    assert sess._map_choice_to_option("session", options) == "allow-always"
    assert sess._map_choice_to_option("once", options) == "allow-once"
    assert sess._map_choice_to_option("deny", options) == "reject-once"
    assert sess._map_choice_to_option(None, options) == "reject-once"


def test_once_does_not_escalate_to_allow_always():
    # R4: a one-time approval must NOT widen to allow_always when allow_once is
    # not offered — fail closed to reject instead of silently escalating.
    sess = ACPClaudeSession(command=_spawn("permission"), cwd="/tmp/work")
    no_once = [
        {"optionId": "allow-always", "kind": "allow_always"},
        {"optionId": "reject-once", "kind": "reject_once"},
    ]
    assert sess._map_choice_to_option("once", no_once) == "reject-once"
    # neither allow_once nor reject offered → cancel (None)
    only_always = [{"optionId": "x", "kind": "allow_always"}]
    assert sess._map_choice_to_option("once", only_always) is None


# ---------------------------------------------------------------------------
# Turn driver (run_acp_claude_turn) — return-dict contract + accounting
# ---------------------------------------------------------------------------
class FakeAgent:
    """Minimal surface the ACP driver + usage recorder touch (mirrors the
    AIAgent attributes used by run_codex_app_server_turn)."""

    def __init__(self, spawn: list[str]):
        self.acp_command = spawn[0]
        self.acp_args = spawn[1:]
        self.api_mode = "acp_claude"
        self.session_cwd = "/tmp/work"
        self.acp_allow_api_key = False
        self.tool_progress_callback = None
        self._acp_session = None
        # usage / accounting
        self.session_api_calls = 0
        self.session_prompt_tokens = 0
        self.session_completion_tokens = 0
        self.session_total_tokens = 0
        self.session_input_tokens = 0
        self.session_output_tokens = 0
        self.session_cache_read_tokens = 0
        self.session_cache_write_tokens = 0
        self.session_reasoning_tokens = 0
        self.session_estimated_cost_usd = 0.0
        self.session_cost_status = None
        self.session_cost_source = None
        self._session_db = None
        self._session_db_created = False
        self.session_id = None
        self.model = "claude-test"
        self.provider = "anthropic-acp"
        self.base_url = ""
        self.api_key = ""
        self.context_compressor = None
        self._iters_since_skill = 0
        self._skill_nudge_interval = 0
        self.valid_tool_names = set()
        self.memory_syncs: list = []
        self.background_reviews: list = []

    def _sync_external_memory_for_turn(self, **kwargs):
        self.memory_syncs.append(kwargs)

    def _spawn_background_review(self, **kwargs):
        self.background_reviews.append(kwargs)


# Pinned to codex's success return shape (codex_runtime.py:390-400), with the
# codex thread/turn ids renamed to acp_*. THIS IS THE #1 RISK (ADR-002 §5).
_CODEX_BASE_KEYS = {
    "final_response",
    "messages",
    "api_calls",
    "completed",
    "partial",
    "error",
    "codex_thread_id",
    "codex_turn_id",
}
_ACP_EXPECTED_BASE_KEYS = (
    _CODEX_BASE_KEYS - {"codex_thread_id", "codex_turn_id"}
) | {"acp_session_id", "acp_turn_id"}


def _run_driver(agent: FakeAgent, choice: str, messages: list) -> dict:
    from tools import terminal_tool

    terminal_tool.set_approval_callback(
        lambda command, description, allow_permanent: choice
    )
    try:
        return run_acp_claude_turn(
            agent,
            user_message="hi",
            original_user_message="hi",
            messages=messages,
            effective_task_id="task-1",
        )
    finally:
        terminal_tool.set_approval_callback(None)
        if agent._acp_session is not None:
            agent._acp_session.close()


def test_driver_return_dict_key_parity_with_codex():
    # deny path emits no usage → return dict carries EXACTLY the base key set.
    agent = FakeAgent(_spawn("permission"))
    messages: list = []
    result = _run_driver(agent, "deny", messages)

    assert set(result.keys()) == _ACP_EXPECTED_BASE_KEYS
    assert result["completed"] is True  # deny still ends the turn (end_turn)
    assert result["partial"] is False
    assert result["error"] is None
    assert result["acp_session_id"] == "mock-session-1"
    assert result["api_calls"] == 1
    assert result["messages"] is messages and len(messages) == 3


def test_driver_approve_records_usage_and_iterations():
    agent = FakeAgent(_spawn("permission"))
    result = _run_driver(agent, "once", [])

    # usage keys spliced onto the base shape via _record_acp_claude_usage
    assert "prompt_tokens" in result
    assert result["input_tokens"] == 1200
    assert result["output_tokens"] == 80
    assert result["total_tokens"] == 1280
    assert result["cache_read_tokens"] == 200
    assert result["completed"] is True
    assert agent.session_api_calls == 1
    assert agent._iters_since_skill == 1
    assert agent.session_input_tokens == 1200
    assert len(agent.memory_syncs) == 1  # synced on a clean turn


def test_driver_dispatch_wiring_present():
    # Guard the 4 minimal touch-points stay wired (ADR-002 §2).
    cl = (PROJECT_ROOT / "agent" / "conversation_loop.py").read_text()
    assert 'agent.api_mode == "acp_claude"' in cl
    assert "_run_acp_claude_turn" in cl

    ai = (PROJECT_ROOT / "agent" / "agent_init.py").read_text()
    assert '"acp_claude"' in ai

    rp = (PROJECT_ROOT / "hermes_cli" / "runtime_provider.py").read_text()
    assert "_maybe_apply_acp_claude_runtime" in rp
    assert '"acp_claude"' in rp

    ra = (PROJECT_ROOT / "run_agent.py").read_text()
    assert "def _run_acp_claude_turn" in ra


def test_api_mode_registered_and_resolver_gated():
    from hermes_cli.runtime_provider import (
        _VALID_API_MODES,
        _maybe_apply_acp_claude_runtime,
        _parse_api_mode,
    )

    assert "acp_claude" in _VALID_API_MODES
    assert _parse_api_mode("acp_claude") == "acp_claude"
    # opt-in only for anthropic-acp + model.acp_runtime
    assert (
        _maybe_apply_acp_claude_runtime(
            provider="anthropic-acp",
            api_mode="chat_completions",
            model_cfg={"acp_runtime": "acp_claude"},
        )
        == "acp_claude"
    )
    # inert for other providers
    assert (
        _maybe_apply_acp_claude_runtime(
            provider="openai",
            api_mode="chat_completions",
            model_cfg={"acp_runtime": "acp_claude"},
        )
        == "chat_completions"
    )


# ---------------------------------------------------------------------------
# Env-scrub on the runtime (session) path
# ---------------------------------------------------------------------------
def _session_env_echo(allow_api_key: bool) -> dict:
    base = dict(os.environ)
    base["ANTHROPIC_API_KEY"] = "sk-runtime-secret"
    base["CLAUDE_CODE_USE_BEDROCK"] = "1"
    sess = ACPClaudeSession(
        command=_spawn("env"),
        cwd="/tmp/work",
        env_base=base,
        allow_api_key=allow_api_key,
    )
    try:
        sess.ensure_started()
        return dict(sess.init_result.get("_envEcho", {}))
    finally:
        sess.close()


def test_runtime_env_scrub_default_removes_key():
    echo = _session_env_echo(allow_api_key=False)
    assert echo["ANTHROPIC_API_KEY"] is None
    assert echo["CLAUDE_CODE_USE_BEDROCK"] is None


def test_runtime_env_scrub_allow_api_key_keeps_key():
    echo = _session_env_echo(allow_api_key=True)
    assert echo["ANTHROPIC_API_KEY"] == "sk-runtime-secret"
    assert echo["CLAUDE_CODE_USE_BEDROCK"] is None  # gateway flag still stripped


# ---------------------------------------------------------------------------
# Security hardening (re-review): R1 DoS cap, R2 duplicate id, R3 recursion
# ---------------------------------------------------------------------------
def _all_tool_call_ids(messages: list) -> list[str]:
    ids: list[str] = []
    for m in messages:
        for tc in m.get("tool_calls", []) or []:
            ids.append(tc["id"])
    return ids


def _all_tool_result_ids(messages: list) -> list[str]:
    return [m["tool_call_id"] for m in messages if m.get("role") == "tool"]


def test_duplicate_tool_call_id_stays_splice_valid():
    # R2: the adapter emits two tool_calls with the SAME id; the transcript must
    # stay splice-valid — every assistant tool_calls.id has a matching tool msg.
    sess = ACPClaudeSession(command=_spawn("dup"), cwd="/tmp/work")
    try:
        result = sess.run_turn(user_input="edit a")
    finally:
        sess.close()

    call_ids = _all_tool_call_ids(result.projected_messages)
    result_ids = _all_tool_result_ids(result.projected_messages)
    assert len(call_ids) == 2  # two tool_calls were emitted
    assert len(set(call_ids)) == 2  # …but the duplicate id was made unique
    # every emitted tool_calls id has exactly one matching tool result
    assert sorted(call_ids) == sorted(result_ids)
    for cid in call_ids:
        assert result_ids.count(cid) == 1


def test_runaway_adapter_flood_is_bounded_and_retires():
    # R1: an adapter that streams unbounded tool_calls is capped + retired.
    cmd = [sys.executable, MOCK_ADAPTER, "--mode", "flood", "--flood", "500"]
    sess = ACPClaudeSession(command=cmd, cwd="/tmp/work", max_turn_messages=10)
    try:
        result = sess.run_turn(user_input="go wild")
    finally:
        sess.close()

    # Accumulation stopped near the cap (≈ cap assistant tool_calls + their
    # finalize-paired tool results + final text), bounded by the cap — NOT the
    # 500 the adapter tried to stream.
    assert len(result.projected_messages) <= 2 * 10 + 5
    # every assistant tool_calls id still has a matching tool result (parity)
    assert sorted(_all_tool_call_ids(result.projected_messages)) == sorted(
        _all_tool_result_ids(result.projected_messages)
    )
    assert result.should_retire is True
    assert result.error == "acp turn exceeded accumulation caps"


def test_content_text_depth_bounded_no_recursionerror():
    # R3: deeply nested content must not blow the stack.
    nested: dict = {"text": "deep"}
    for _ in range(5000):
        nested = {"content": nested}
    # returns "" (depth-bounded) instead of raising RecursionError
    assert _content_text(nested) == ""
    # a shallow nesting within the bound still resolves
    assert _content_text({"content": {"content": {"text": "ok"}}}) == "ok"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
