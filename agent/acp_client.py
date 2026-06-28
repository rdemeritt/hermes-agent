"""Reusable, transport-agnostic ACP (Agent Client Protocol) client.

Hermes acts as the ACP *client* and drives an ACP *agent* (e.g. the official
``@agentclientprotocol/claude-agent-acp`` adapter, which in turn spawns the
native ``claude`` CLI). ACP is newline-delimited JSON-RPC 2.0 spoken over the
agent subprocess's stdio.

This module is the standalone, fully-testable client extracted and hardened from
the Sprint 001 spike (``spike/acp_ssh_spike.py``). It is deliberately
transport-agnostic: the caller supplies the spawn command as a list, so the same
class drives a LOCAL adapter::

    ACPClient(["npx", "-y", "@agentclientprotocol/claude-agent-acp@0.52.0"])

or a REMOTE one over SSH (caller's choice — SSH is never hardcoded here)::

    ACPClient(["ssh", "-T", "-o", "LogLevel=ERROR", host, remote_cmd])

Control surface (verified contract):
  * client -> agent requests: ``initialize`` (protocolVersion 1), ``session/new``
    ({cwd, mcpServers}), ``session/prompt`` ({sessionId, prompt:[{type,text}]}).
  * agent -> client notifications: ``session/update`` (discriminator
    ``sessionUpdate``: agent_message_chunk, agent_thought_chunk, tool_call,
    tool_call_update, plan, diff).
  * agent -> client requests: ``session/request_permission`` ({sessionId,
    toolCall, options:[{optionId,name,kind}]}) -> the client answers
    {outcome:{outcome:"selected",optionId}} or {outcome:{outcome:"cancelled"}}.
  * client -> agent notification: ``session/cancel`` ({sessionId}).
  * The Claude adapter does not call ``fs/*`` or ``terminal/*``; if it ever does,
    the client replies JSON-RPC error -32601 (method not found) so we see it
    rather than hang.

Billing safety: the spawned adapter inherits the parent environment. A stray
``ANTHROPIC_API_KEY`` (or gateway routing vars) overrides the subscription OAuth
session and silently flips to API/Bedrock billing. :func:`build_child_env`
scrubs these by default; ``allow_api_key=True`` opts back in to an API key while
still stripping the Bedrock/Vertex routing flags.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import threading
import time
from typing import Any, Callable, Optional

__all__ = [
    "ACPClient",
    "build_child_env",
    "approve_all",
    "deny_all",
    "API_KEY_ENV_VARS",
    "GATEWAY_BILLING_ENV_VARS",
    "ACPError",
    "ACPProtocolError",
]

logger = logging.getLogger("agent.acp_client")

# Pinned by Sprint 001. The caller passes the full spawn command, so this is only
# a convenience default for documentation/wiring elsewhere.
DEFAULT_ADAPTER_VERSION = "0.52.0"

# ---- billing-safety env scrub ----------------------------------------------
# Actual credentials. Stripped by default; kept only when allow_api_key=True.
API_KEY_ENV_VARS: frozenset[str] = frozenset(
    {
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
    }
)

# Gateway/routing flags that silently redirect billing away from the
# subscription OAuth session. ALWAYS stripped — keeping an API key never implies
# wanting Bedrock/Vertex routing.
GATEWAY_BILLING_ENV_VARS: frozenset[str] = frozenset(
    {
        "CLAUDE_CODE_USE_BEDROCK",
        "AWS_BEARER_TOKEN_BEDROCK",
        "CLAUDE_CODE_USE_VERTEX",
    }
)


def build_child_env(
    base_env: Optional[dict[str, str]] = None,
    *,
    allow_api_key: bool = False,
    extra_scrub: Optional[set[str]] = None,
) -> dict[str, str]:
    """Build the child process environment with billing-sensitive vars stripped.

    By default both :data:`API_KEY_ENV_VARS` and :data:`GATEWAY_BILLING_ENV_VARS`
    are removed so the adapter falls back to the subscription OAuth session.

    Args:
        base_env: source environment (defaults to ``os.environ``).
        allow_api_key: if True, keep :data:`API_KEY_ENV_VARS` (explicit opt-in to
            API-key billing). Gateway/routing flags are stripped regardless.
        extra_scrub: additional variable names to strip.

    Returns:
        A new ``dict`` suitable to pass as ``subprocess.Popen(env=...)``.
    """
    env = dict(os.environ if base_env is None else base_env)

    to_scrub: set[str] = set(GATEWAY_BILLING_ENV_VARS)
    if not allow_api_key:
        to_scrub |= set(API_KEY_ENV_VARS)
    if extra_scrub:
        to_scrub |= set(extra_scrub)

    for name in to_scrub:
        env.pop(name, None)
    return env


# ---- built-in permission handlers (for tests / simple policies) -------------
# A permission handler receives (tool_call: dict, options: list[dict]) and
# returns the chosen optionId (str) to select it, or None to cancel/decline.
PermissionHandler = Callable[[dict, list], Optional[str]]
UpdateHandler = Callable[[dict], None]


def _option_id_by_kind_prefix(options: list, prefix: str) -> Optional[str]:
    for opt in options:
        if isinstance(opt, dict) and str(opt.get("kind", "")).startswith(prefix):
            oid = opt.get("optionId")
            if isinstance(oid, str):
                return oid
    return None


def approve_all(tool_call: dict, options: list) -> Optional[str]:
    """Select the first ``allow*`` option; fall back to the first option."""
    oid = _option_id_by_kind_prefix(options, "allow")
    if oid is not None:
        return oid
    for opt in options:
        if isinstance(opt, dict) and isinstance(opt.get("optionId"), str):
            return opt["optionId"]
    return None


def deny_all(tool_call: dict, options: list) -> Optional[str]:
    """Select the first ``reject*`` option; otherwise cancel (return None)."""
    return _option_id_by_kind_prefix(options, "reject")


class ACPError(RuntimeError):
    """Base error for ACP client failures."""


class ACPProtocolError(ACPError):
    """The agent returned a JSON-RPC error or violated the expected contract."""

    def __init__(self, method: str, error: dict):
        self.method = method
        self.error = error
        code = error.get("code")
        message = error.get("message")
        super().__init__(f"{method} failed: [{code}] {message}")


class ACPClient:
    """Transport-agnostic ACP client driving an agent subprocess over stdio.

    The client owns a background reader thread that demultiplexes the agent's
    stdout into: responses (correlated to outstanding requests by id),
    notifications (``session/update`` -> ``on_update``), and server->client
    requests (``session/request_permission`` -> ``permission_handler``;
    ``fs/*``/``terminal/*`` -> -32601).
    """

    def __init__(
        self,
        command: list[str],
        *,
        on_update: Optional[UpdateHandler] = None,
        permission_handler: Optional[PermissionHandler] = None,
        cwd: Optional[str] = None,
        env_base: Optional[dict[str, str]] = None,
        allow_api_key: bool = False,
        default_timeout: float = 120.0,
        prompt_timeout: float = 600.0,
        client_name: str = "hermes-agent",
        client_version: str = "0.0.0",
    ) -> None:
        if not command:
            raise ValueError("command must be a non-empty list[str]")
        self.command = list(command)
        self._on_update = on_update
        self._permission_handler = permission_handler
        self._spawn_cwd = cwd
        self._env_base = env_base
        self._allow_api_key = allow_api_key
        self._default_timeout = default_timeout
        self._prompt_timeout = prompt_timeout
        self._client_name = client_name
        self._client_version = client_version

        self.proc: Optional[subprocess.Popen] = None
        self.session_id: Optional[str] = None

        self._id = 0
        self._pending: dict[int, dict] = {}
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._write_lock = threading.Lock()
        self._stopped = False
        self._reader: Optional[threading.Thread] = None
        self._stderr_thread: Optional[threading.Thread] = None

        # Observability counters (useful for tests + the spike scorecard).
        self.updates_seen = 0
        self.tool_calls_seen = 0
        self.permission_requests_seen = 0
        self.wire_corruption_count = 0
        self.cancelled = False

    # ---- lifecycle ---------------------------------------------------------
    def start(self) -> "ACPClient":
        """Spawn the agent subprocess and begin reading. Lazy by design."""
        if self.proc is not None:
            return self
        env = build_child_env(self._env_base, allow_api_key=self._allow_api_key)
        try:
            self.proc = subprocess.Popen(
                self.command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                encoding="utf-8",
                errors="replace",
                cwd=self._spawn_cwd,
                env=env,
            )
        except FileNotFoundError as exc:
            raise ACPError(
                f"Could not start ACP agent command {self.command[0]!r}: {exc}"
            ) from exc

        if self.proc.stdin is None or self.proc.stdout is None:
            self.close()
            raise ACPError("ACP agent process did not expose stdin/stdout pipes.")

        self._reader = threading.Thread(
            target=self._read_loop, name="acp-reader", daemon=True
        )
        self._reader.start()
        if self.proc.stderr is not None:
            self._stderr_thread = threading.Thread(
                target=self._drain_stderr, name="acp-stderr", daemon=True
            )
            self._stderr_thread.start()
        return self

    def close(self) -> None:
        """Terminate the subprocess and stop the reader. Idempotent."""
        proc = self.proc
        with self._cv:
            self._stopped = True
            self._cv.notify_all()
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except Exception:
                    pass
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        pass
        finally:
            self.proc = None

    def __enter__(self) -> "ACPClient":
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # ---- wire I/O ----------------------------------------------------------
    def _send(self, obj: dict) -> None:
        if self.proc is None or self.proc.stdin is None:
            raise ACPError("ACP agent process is not running.")
        line = json.dumps(obj, separators=(",", ":")) + "\n"
        with self._write_lock:
            self.proc.stdin.write(line)
            self.proc.stdin.flush()

    def _next_id(self) -> int:
        self._id += 1
        return self._id

    def request(
        self, method: str, params: dict, timeout: Optional[float] = None
    ) -> dict:
        """Send a JSON-RPC request and block until its response (or timeout).

        Returns the ``result`` payload. Raises :class:`ACPProtocolError` on a
        JSON-RPC error, :class:`TimeoutError` on timeout, :class:`ACPError` if
        the process dies first.
        """
        if timeout is None:
            timeout = self._default_timeout
        rid = self._next_id()
        self._send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
        deadline = time.monotonic() + timeout
        with self._cv:
            while rid not in self._pending:
                if self._stopped:
                    raise ACPError(
                        f"ACP reader stopped before response to {method} (id={rid})."
                    )
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"no response to {method} (id={rid}) in {timeout}s"
                    )
                self._cv.wait(timeout=remaining)
            msg = self._pending.pop(rid)
        if "error" in msg:
            raise ACPProtocolError(method, msg["error"] or {})
        return msg.get("result", {})

    def notify(self, method: str, params: dict) -> None:
        self._send({"jsonrpc": "2.0", "method": method, "params": params})

    def _respond(self, rid: Any, result: dict) -> None:
        self._send({"jsonrpc": "2.0", "id": rid, "result": result})

    def _respond_error(self, rid: Any, code: int, message: str) -> None:
        self._send(
            {"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": message}}
        )

    # ---- reader thread -----------------------------------------------------
    def _read_loop(self) -> None:
        assert self.proc is not None and self.proc.stdout is not None
        try:
            for raw in self.proc.stdout:
                if self._stopped:
                    break
                line = raw.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    # Non-JSON on stdout = wire corruption (SSH banner/MOTD,
                    # adapter chatter). Log + skip; never crash the reader.
                    self.wire_corruption_count += 1
                    logger.warning(
                        "acp wire-corruption: non-JSON line on stdout: %r", line
                    )
                    continue
                if not isinstance(msg, dict):
                    self.wire_corruption_count += 1
                    logger.warning("acp wire-corruption: non-object JSON: %r", line)
                    continue
                self._dispatch(msg)
        except Exception:  # pragma: no cover - defensive
            logger.exception("acp reader loop crashed")
        finally:
            with self._cv:
                self._stopped = True
                self._cv.notify_all()
            logger.debug("acp reader: stdout closed")

    def _dispatch(self, msg: dict) -> None:
        if "id" in msg and ("result" in msg or "error" in msg):
            with self._cv:
                self._pending[msg["id"]] = msg
                self._cv.notify_all()
            return
        if "method" in msg and "id" in msg:
            self._handle_server_request(msg)
            return
        if "method" in msg:
            self._handle_notification(msg)
            return
        logger.warning("acp: unrecognized message: %r", msg)

    # ---- server -> client requests ----------------------------------------
    def _handle_server_request(self, msg: dict) -> None:
        method = msg.get("method")
        rid = msg["id"]
        params = msg.get("params", {}) or {}
        if method == "session/request_permission":
            self._handle_permission(rid, params)
            return
        if isinstance(method, str) and (
            method.startswith("fs/") or method.startswith("terminal/")
        ):
            # The Claude adapter is not expected to call these. Decline cleanly
            # so it surfaces rather than hangs.
            logger.warning("acp: unexpected %s -> -32601", method)
            self._respond_error(rid, -32601, f"{method} not implemented by client")
            return
        logger.warning("acp: unhandled server request %s -> -32601", method)
        self._respond_error(rid, -32601, f"{method} not implemented")

    def _handle_permission(self, rid: Any, params: dict) -> None:
        self.permission_requests_seen += 1
        tool_call = params.get("toolCall", {}) or {}
        options = params.get("options", []) or []
        handler = self._permission_handler
        try:
            option_id = handler(tool_call, options) if handler is not None else None
        except Exception:
            logger.exception("acp: permission_handler raised; cancelling")
            option_id = None

        if option_id is not None:
            self._respond(
                rid, {"outcome": {"outcome": "selected", "optionId": option_id}}
            )
        else:
            self._respond(rid, {"outcome": {"outcome": "cancelled"}})

    # ---- server -> client notifications -----------------------------------
    def _handle_notification(self, msg: dict) -> None:
        method = msg.get("method")
        params = msg.get("params", {}) or {}
        if method != "session/update":
            logger.debug("acp notify %s: %s", method, json.dumps(params)[:200])
            return
        self.updates_seen += 1
        update = params.get("update", {}) or {}
        kind = update.get("sessionUpdate") or update.get("type")
        if kind == "tool_call":
            self.tool_calls_seen += 1
        if self._on_update is not None:
            try:
                self._on_update(update)
            except Exception:
                logger.exception("acp: on_update handler raised")

    # ---- ACP high-level methods -------------------------------------------
    def initialize(self) -> dict:
        """Perform the ACP ``initialize`` handshake (protocolVersion 1)."""
        if self.proc is None:
            self.start()
        return self.request(
            "initialize",
            {
                "protocolVersion": 1,
                "clientCapabilities": {
                    "fs": {"readTextFile": False, "writeTextFile": False}
                },
                "clientInfo": {
                    "name": self._client_name,
                    "version": self._client_version,
                },
            },
        )

    def new_session(
        self, cwd: str, mcp_servers: Optional[list] = None
    ) -> str:
        """Create a session (``session/new``) and return its sessionId."""
        result = self.request(
            "session/new", {"cwd": cwd, "mcpServers": mcp_servers or []}
        )
        session_id = result.get("sessionId")
        if not isinstance(session_id, str) or not session_id:
            raise ACPProtocolError(
                "session/new", {"code": -32603, "message": "no sessionId returned"}
            )
        self.session_id = session_id
        return session_id

    def prompt(self, text: str, timeout: Optional[float] = None) -> dict:
        """Send a single text prompt (``session/prompt``); return the result."""
        if not self.session_id:
            raise ACPError("no active session; call new_session() first")
        return self.request(
            "session/prompt",
            {
                "sessionId": self.session_id,
                "prompt": [{"type": "text", "text": text}],
            },
            timeout=timeout if timeout is not None else self._prompt_timeout,
        )

    def cancel(self) -> None:
        """Send ``session/cancel`` for the active session (notification)."""
        if not self.session_id:
            return
        self.notify("session/cancel", {"sessionId": self.session_id})
        self.cancelled = True

    # ---- internals ---------------------------------------------------------
    def _drain_stderr(self) -> None:
        proc = self.proc
        if proc is None or proc.stderr is None:
            return
        try:
            for raw in proc.stderr:
                logger.debug("acp agent stderr: %s", raw.rstrip())
        except Exception:  # pragma: no cover - defensive
            pass
