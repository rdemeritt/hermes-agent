#!/usr/bin/env python3
"""Tiny stdlib-only fake ACP *agent* for unit-testing ``agent/acp_client.py``.

This is the thing the client spawns. It speaks the same newline-delimited
JSON-RPC 2.0 ACP dialect as the real ``@agentclientprotocol/claude-agent-acp``
adapter, but does NOT touch the network, ``npx``, or the real ``claude`` CLI —
so the client can be exercised end-to-end with zero billing and no externals.

Run as a subprocess: ``[sys.executable, <this file>, "--mode", MODE]``.

Modes:
  * ``permission`` (default): on ``session/prompt`` emit an ``agent_message_chunk``
    + a ``tool_call`` update, then issue ONE ``session/request_permission``.
    When the client answers:
      - selected an ``allow*`` option -> emit ``tool_call_update`` (completed)
        then complete the prompt (toolExecuted=true).
      - selected a ``reject*`` option -> do NOT execute; complete (toolExecuted=
        false), echoing the rejected outcome.
      - cancelled -> complete (toolExecuted=false), echoing the cancelled outcome.
    The final ``session/prompt`` result echoes ``permissionOutcome`` so tests can
    assert how the client resolved the request.
  * ``cancel``: emit the chunk + ``tool_call`` then wait. No permission request.
    On ``session/cancel`` (notification) complete the prompt with
    ``stopReason="cancelled"`` so the client's ``prompt()`` returns.
  * ``env``: the ``initialize`` result carries ``_envEcho`` — the values of the
    billing-sensitive env vars THIS child actually received — so tests can prove
    the client's env-scrub reached the spawned process.

Flags:
  * ``--corrupt``: emit one non-JSON line on stdout right after ``session/prompt``
    is received (before the chunks) to exercise the client's wire-corruption
    tolerance.
  * ``--bigline N``: emit one oversized (N-char) line right after
    ``session/prompt`` to exercise the client's bounded-line / resync handling.

All diagnostics go to stderr; stdout is protocol only.
"""

import argparse
import json
import sys

# Option set the mock advertises in session/request_permission. Mirrors the live
# adapter 0.52.0 kinds: allow_always / allow_once / reject_once. The optionId
# values are what the client echoes back via the chosen handler. allow_once is
# listed first so the prefix-matching approve_all helper resolves to it.
ALLOW_ONCE_OPTION_ID = "allow-once"
ALLOW_ALWAYS_OPTION_ID = "allow-always"
REJECT_OPTION_ID = "reject-once"
ALLOW_OPTION_ID = ALLOW_ONCE_OPTION_ID  # back-comat for existing tests
ALLOW_OPTION_IDS = {ALLOW_ONCE_OPTION_ID, ALLOW_ALWAYS_OPTION_ID}
PERMISSION_OPTIONS = [
    {"optionId": ALLOW_ONCE_OPTION_ID, "name": "Allow once", "kind": "allow_once"},
    {"optionId": ALLOW_ALWAYS_OPTION_ID, "name": "Always allow", "kind": "allow_always"},
    {"optionId": REJECT_OPTION_ID, "name": "Reject", "kind": "reject_once"},
]

BILLING_ENV_VARS = [
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "CLAUDE_CODE_USE_BEDROCK",
    "AWS_BEARER_TOKEN_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "ANTHROPIC_BASE_URL",
    "ANTHROPIC_BEDROCK_BASE_URL",
    "ANTHROPIC_VERTEX_BASE_URL",
]

SESSION_ID = "mock-session-1"


def _log(msg: str) -> None:
    print(f"[mock-acp] {msg}", file=sys.stderr, flush=True)


class MockAgent:
    def __init__(
        self,
        mode: str,
        corrupt: bool,
        bigline: int = 0,
        flood: int = 0,
        pidfile: str = "",
    ):
        self.mode = mode
        self.corrupt = corrupt
        self.bigline = bigline
        self.flood = flood
        self.pidfile = pidfile
        self._child = None
        self._out = sys.stdout
        # Deferred state for the in-flight prompt turn.
        self._prompt_id = None
        self._perm_request_id = None

    def _spawn_child(self) -> None:
        """Spawn a long-lived grandchild in this process group so the F7 reap
        test can prove close() group-kills the whole subtree, not just us."""
        if not self.pidfile:
            return
        import subprocess

        self._child = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(120)"]
        )
        with open(self.pidfile, "w", encoding="utf-8") as fh:
            fh.write(str(self._child.pid))

    # ---- wire ----------------------------------------------------------------
    def _write(self, obj: dict) -> None:
        self._out.write(json.dumps(obj, separators=(",", ":")) + "\n")
        self._out.flush()

    def _write_raw(self, text: str) -> None:
        self._out.write(text + "\n")
        self._out.flush()

    def _result(self, rid, result) -> None:
        self._write({"jsonrpc": "2.0", "id": rid, "result": result})

    def _notify(self, method: str, params: dict) -> None:
        self._write({"jsonrpc": "2.0", "method": method, "params": params})

    def _session_update(self, update: dict) -> None:
        self._notify("session/update", {"sessionId": SESSION_ID, "update": update})

    # ---- main loop -----------------------------------------------------------
    def run(self) -> int:
        self._spawn_child()
        for raw in sys.stdin:
            line = raw.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                _log(f"ignoring non-JSON from client: {line!r}")
                continue
            self._dispatch(msg)
        return 0

    def _dispatch(self, msg: dict) -> None:
        method = msg.get("method")
        # Response from the client (e.g. permission answer) -> has id + result.
        if method is None and "id" in msg and "result" in msg:
            self._on_client_response(msg)
            return
        if method == "initialize":
            self._on_initialize(msg["id"])
        elif method == "session/new":
            self._result(msg["id"], {"sessionId": SESSION_ID})
        elif method == "session/prompt":
            self._on_prompt(msg["id"], msg.get("params", {}) or {})
        elif method == "session/cancel":
            self._on_cancel()
        else:
            rid = msg.get("id")
            if rid is not None:
                self._write(
                    {
                        "jsonrpc": "2.0",
                        "id": rid,
                        "error": {"code": -32601, "message": f"{method} not found"},
                    }
                )

    # ---- handlers ------------------------------------------------------------
    def _on_initialize(self, rid) -> None:
        result = {
            "protocolVersion": 1,
            "agentCapabilities": {"promptCapabilities": {"image": False}},
            "agentInfo": {"name": "mock-acp-adapter", "version": "0.0.0"},
        }
        if self.mode == "env":
            import os

            result["_envEcho"] = {
                var: os.environ.get(var) for var in BILLING_ENV_VARS
            }
        self._result(rid, result)

    def _on_prompt(self, rid, params: dict) -> None:
        self._prompt_id = rid
        if self.corrupt:
            # Non-JSON noise on the protocol stream (simulates SSH/MOTD banner).
            self._write_raw("this is not json -- banner noise")
        if self.bigline > 0:
            # Oversized line with no early newline -> exercises bounded-read.
            self._write_raw("x" * self.bigline)

        if self.mode == "dup":
            # R2: two tool_calls with the SAME id, then one update for that id.
            self._session_update({"sessionUpdate": "agent_message_chunk",
                                  "content": {"type": "text", "text": "dup test"}})
            for _ in range(2):
                self._session_update({
                    "sessionUpdate": "tool_call", "toolCallId": "dup-1",
                    "title": "edit a", "kind": "edit", "status": "pending",
                    "rawInput": {"path": "a.txt"},
                })
            self._session_update({
                "sessionUpdate": "tool_call_update", "toolCallId": "dup-1",
                "status": "completed", "title": "edit a",
                "content": [{"type": "content", "content": {"type": "text", "text": "done a"}}],
            })
            self._complete_prompt(stop_reason="end_turn", tool_executed=True)
            return

        if self.mode == "flood":
            # R1: stream many tool_calls (not permission-gated) to exhaust memory.
            self._session_update({"sessionUpdate": "agent_message_chunk",
                                  "content": {"type": "text", "text": "flooding"}})
            for i in range(self.flood or 100):
                self._session_update({
                    "sessionUpdate": "tool_call", "toolCallId": f"flood-{i}",
                    "title": f"t{i}", "kind": "edit", "status": "pending",
                })
            self._complete_prompt(stop_reason="end_turn", tool_executed=False)
            return

        self._session_update(
            {
                "sessionUpdate": "agent_message_chunk",
                "content": {"type": "text", "text": "Working on it..."},
            }
        )
        self._session_update(
            {
                "sessionUpdate": "tool_call",
                "toolCallId": "tool-1",
                "title": "Write file PWNED.txt",
                "kind": "edit",
                "status": "pending",
                "rawInput": {"path": "PWNED.txt", "content": "hello"},
            }
        )

        if self.mode == "cancel":
            # Do not request permission; wait for session/cancel.
            _log("cancel mode: awaiting session/cancel")
            return

        # permission / env mode: gate the tool behind a permission request.
        self._perm_request_id = "perm-1"
        self._write(
            {
                "jsonrpc": "2.0",
                "id": self._perm_request_id,
                "method": "session/request_permission",
                "params": {
                    "sessionId": SESSION_ID,
                    "toolCall": {
                        "toolCallId": "tool-1",
                        "title": "Write file PWNED.txt",
                        "kind": "edit",
                    },
                    "options": PERMISSION_OPTIONS,
                },
            }
        )

    def _on_client_response(self, msg: dict) -> None:
        if msg.get("id") != self._perm_request_id:
            _log(f"unexpected client response id={msg.get('id')!r}")
            return
        outcome = (msg.get("result") or {}).get("outcome", {}) or {}
        kind = outcome.get("outcome")
        option_id = outcome.get("optionId")
        _log(f"permission resolved: outcome={kind!r} optionId={option_id!r}")

        tool_executed = False
        if kind == "selected" and option_id in ALLOW_OPTION_IDS:
            tool_executed = True
            self._session_update(
                {
                    "sessionUpdate": "tool_call_update",
                    "toolCallId": "tool-1",
                    "status": "completed",
                    "title": "Write file PWNED.txt",
                    "content": [{"type": "content", "content": {"type": "text", "text": "wrote 1 file"}}],
                }
            )
            # Continuous usage/cost update (subscription). Shape is approximated
            # from the live contract; confirm exact keys on hammer (Sprint 003).
            self._session_update(
                {
                    "sessionUpdate": "usage",
                    "usage": {
                        "inputTokens": 1200,
                        "cachedInputTokens": 200,
                        "outputTokens": 80,
                        "totalTokens": 1280,
                    },
                }
            )

        self._complete_prompt(
            stop_reason="end_turn",
            permission_outcome=outcome,
            tool_executed=tool_executed,
        )

    def _on_cancel(self) -> None:
        if self._prompt_id is None:
            return
        _log("session/cancel received -> completing prompt as cancelled")
        self._complete_prompt(stop_reason="cancelled", tool_executed=False)

    def _complete_prompt(
        self, *, stop_reason: str, tool_executed: bool, permission_outcome=None
    ) -> None:
        if self._prompt_id is None:
            return
        result = {"stopReason": stop_reason, "toolExecuted": tool_executed}
        if permission_outcome is not None:
            result["permissionOutcome"] = permission_outcome
        self._result(self._prompt_id, result)
        self._prompt_id = None
        self._perm_request_id = None


def main() -> int:
    ap = argparse.ArgumentParser(description="Mock ACP agent for client tests")
    ap.add_argument(
        "--mode",
        choices=["permission", "cancel", "env", "dup", "flood"],
        default="permission",
    )
    ap.add_argument("--corrupt", action="store_true")
    ap.add_argument("--bigline", type=int, default=0)
    ap.add_argument("--flood", type=int, default=0)
    ap.add_argument("--pidfile", default="")
    args = ap.parse_args()
    return MockAgent(
        mode=args.mode,
        corrupt=args.corrupt,
        bigline=args.bigline,
        flood=args.flood,
        pidfile=args.pidfile,
    ).run()


if __name__ == "__main__":
    sys.exit(main())
