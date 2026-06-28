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

    ACPClient(build_remote_command(host, ["npx", "-y", adapter]))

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
``ANTHROPIC_API_KEY`` (or gateway routing/base-url vars) overrides the
subscription OAuth session and silently flips to API/Bedrock/Vertex billing.

  * LOCAL spawns: :func:`build_child_env` scrubs the billing-sensitive vars from
    the child env by default; ``allow_api_key=True`` opts back in to an API key
    while still stripping the Bedrock/Vertex routing + base-url flags.
  * REMOTE spawns (``ssh -T host <adapter>``): ``build_child_env`` is a NO-OP for
    the adapter, because SSH does not forward ``ANTHROPIC_*`` — the adapter
    inherits the REMOTE host's shell env. Use :func:`build_remote_command`, which
    injects a remote ``env -u ...`` prefix so the scrub happens on the far side.

Caveat (necessary-but-not-sufficient): env-scrub cannot stop a key stored in the
remote ``claude`` CLI's own ``settings.json`` (e.g. ``apiKey`` / ``apiKeyHelper``)
from flipping billing. That is out of scope for the client and must be verified
operationally on the host.
"""

from __future__ import annotations

import json
import logging
import os
import shlex
import signal
import subprocess
import threading
import time
from typing import Any, Callable, Optional

__all__ = [
    "ACPClient",
    "build_child_env",
    "build_remote_command",
    "approve_all",
    "deny_all",
    "API_KEY_ENV_VARS",
    "GATEWAY_BILLING_ENV_VARS",
    "BILLING_SENSITIVE_ENV_VARS",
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

# Gateway/routing + base-url flags that silently redirect billing away from the
# subscription OAuth session. ALWAYS stripped — keeping an API key never implies
# wanting Bedrock/Vertex routing or a custom (gateway) base URL.
GATEWAY_BILLING_ENV_VARS: frozenset[str] = frozenset(
    {
        "CLAUDE_CODE_USE_BEDROCK",
        "AWS_BEARER_TOKEN_BEDROCK",
        "CLAUDE_CODE_USE_VERTEX",
        "ANTHROPIC_BASE_URL",
        "ANTHROPIC_BEDROCK_BASE_URL",
        "ANTHROPIC_VERTEX_BASE_URL",
    }
)

# Full set, stable ordering — used to build the remote ``env -u`` prefix.
BILLING_SENSITIVE_ENV_VARS: tuple[str, ...] = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "CLAUDE_CODE_USE_BEDROCK",
    "AWS_BEARER_TOKEN_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "ANTHROPIC_BASE_URL",
    "ANTHROPIC_BEDROCK_BASE_URL",
    "ANTHROPIC_VERTEX_BASE_URL",
)


def build_child_env(
    base_env: Optional[dict[str, str]] = None,
    *,
    allow_api_key: bool = False,
    extra_scrub: Optional[set[str]] = None,
) -> dict[str, str]:
    """Build a LOCAL child process environment with billing-sensitive vars stripped.

    By default both :data:`API_KEY_ENV_VARS` and :data:`GATEWAY_BILLING_ENV_VARS`
    are removed so the adapter falls back to the subscription OAuth session.

    NOTE: this only governs a LOCALLY spawned process. For an SSH-spawned remote
    adapter, SSH does not forward ``ANTHROPIC_*`` and the adapter inherits the
    remote host's shell env — use :func:`build_remote_command` to scrub on the
    far side.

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


def build_remote_command(
    host: str,
    adapter_argv: list[str],
    *,
    allow_api_key: bool = False,
    ssh_opts: Optional[list[str]] = None,
    remote_prefix: str = "",
    set_env: Optional[dict[str, str]] = None,
) -> list[str]:
    """Build an ``ssh`` spawn command that scrubs billing env vars REMOTELY.

    The locked topology spawns the adapter on a remote host over SSH. Because SSH
    does not forward ``ANTHROPIC_*``, :func:`build_child_env` cannot help there;
    the scrub must run on the far side. This emits::

        ssh -T -o LogLevel=ERROR <host> \\
            <remote_prefix> exec env -u ANTHROPIC_API_KEY -u ... \\
                [NAME=val ...] <shlex-quoted adapter argv>

    The API-key ``-u`` entries are omitted only when ``allow_api_key=True``; the
    gateway/routing + base-url vars are always stripped. ``-T`` (no TTY) and
    ``LogLevel=ERROR`` keep SSH chatter/MOTD off the protocol stdout.

    POSIX ``env`` ordering (billing-critical): all ``-u NAME`` *options* MUST
    precede any ``NAME=VALUE`` *operands*, and BSD/macOS ``env`` does NOT accept
    a ``--`` separator. We therefore emit ``env -u … NAME=VALUE … adapter`` with
    no ``--``. The earlier ``env NAME=VALUE -u NAME -- adapter`` form launched
    fine on GNU but FAILED on BSD/macOS (``-u`` after an operand is treated as
    the utility), which would have silently skipped the scrub — see
    ``test_acp_runtime_remote.py`` regression coverage.

    F7 (remote reap): we use ``exec`` so the adapter BECOMES the ssh foreground
    process (fds 0/1/2 = the ssh channel). When the local ssh client is
    group-killed (``ACPClient.close`` → ``killpg``), the channel closes, the
    remote adapter hits stdin-EOF / SIGPIPE and exits. We deliberately do NOT
    wrap in ``setsid`` — that would detach the adapter into its own session and
    make it MORE likely to survive a channel close. Whether ``npx``/``node``/
    ``claude`` grandchildren also exit (vs. orphan) must be confirmed live; an
    explicit remote ``pkill`` fallback is the Phase-B residual.

    Args:
        host: SSH destination (e.g. ``"hammer"`` or ``"user@host"``).
        adapter_argv: the adapter command + args to run remotely.
        allow_api_key: keep the API-key vars on the remote side.
        ssh_opts: extra ssh options inserted before the host.
        remote_prefix: raw, UNQUOTED shell run on the remote BEFORE the adapter
            (e.g. ``'export PATH="$HOME/.nvm/.../bin:$PATH";'`` for PATH setup).
            Caller-controlled — do not pass untrusted input.
        set_env: env vars to SET on the remote adapter (e.g.
            ``{"CLAUDE_CODE_EXECUTABLE": "/usr/local/bin/claude"}``). Set vars are
            applied alongside the ``-u`` unsets.

    Returns:
        A ``list[str]`` ready to hand to :class:`ACPClient`.
    """
    if not adapter_argv:
        raise ValueError("adapter_argv must be non-empty")

    to_unset: list[str] = []
    for name in BILLING_SENSITIVE_ENV_VARS:
        if allow_api_key and name in API_KEY_ENV_VARS:
            continue
        to_unset.append(name)

    # POSIX env ordering (billing-critical): -u OPTIONS first, then NAME=VALUE
    # OPERANDS, then the utility. No "--" (unsupported by BSD/macOS env). See the
    # docstring + the dedicated regression test.
    env_parts: list[str] = ["env"]
    for name in to_unset:
        env_parts += ["-u", name]
    for key, value in (set_env or {}).items():
        env_parts.append(f"{key}={value}")
    env_parts += adapter_argv

    # ``exec`` replaces the remote shell so the adapter is the ssh foreground
    # process (no lingering wrapper) — see the F7 note above.
    quoted = " ".join(shlex.quote(part) for part in (["exec"] + env_parts))
    remote_cmd = f"{remote_prefix} {quoted}".strip() if remote_prefix else quoted

    cmd: list[str] = ["ssh", "-T", "-o", "LogLevel=ERROR"]
    if ssh_opts:
        cmd += list(ssh_opts)
    # F1: terminate ssh option parsing with "--" before the destination so a
    # config-set host beginning with "-" (e.g. "-oProxyCommand=…") can NOT be
    # parsed by ssh as an option → local command execution. (_build_spawn_command
    # also rejects a "-"-leading acp_host; this is defense in depth.)
    cmd += ["--", host, remote_cmd]
    return cmd


# ---- built-in permission handlers (for tests / simple policies) -------------
# A permission handler receives (tool_call: dict, options: list[dict]) and
# returns the chosen optionId (str) to select it, or None to cancel/decline.
PermissionHandler = Callable[[dict, list], Optional[str]]
UpdateHandler = Callable[[dict], None]


def _truncate(text: str, limit: int = 200) -> str:
    """Clamp a string for safe logging (F8)."""
    return text if len(text) <= limit else text[:limit] + f"...(+{len(text) - limit})"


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
        permission_timeout: float = 120.0,
        max_line_bytes: int = 8 * 1024 * 1024,
        client_name: str = "hermes-agent",
        client_version: str = "0.0.0",
    ) -> None:
        if not command:
            raise ValueError("command must be a non-empty list[str]")
        self.command = list(command)
        self._on_update = on_update
        self._permission_handler = permission_handler
        self._pgid: Optional[int] = None  # F7: child process-group for reaping
        self._spawn_cwd = cwd
        self._env_base = env_base
        self._allow_api_key = allow_api_key
        self._default_timeout = default_timeout
        self._prompt_timeout = prompt_timeout
        self._permission_timeout = permission_timeout
        self._max_line_bytes = max_line_bytes
        self._client_name = client_name
        self._client_version = client_version

        self.proc: Optional[subprocess.Popen] = None
        self.session_id: Optional[str] = None

        self._id = 0
        self._pending: dict[int, dict] = {}
        self._outstanding: set[int] = set()  # F6: request ids awaiting a response
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._write_lock = threading.Lock()
        self._stopped = False
        self._reader: Optional[threading.Thread] = None
        self._stderr_thread: Optional[threading.Thread] = None
        self._permission_workers: list[threading.Thread] = []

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
                # F7: own session/process-group so close() can group-reap the
                # whole subtree (ssh/npx/node/claude or python/grandchildren)
                # instead of orphaning children. POSIX only.
                start_new_session=(os.name == "posix"),
            )
        except FileNotFoundError as exc:
            raise ACPError(
                f"Could not start ACP agent command {self.command[0]!r}: {exc}"
            ) from exc

        if self.proc.stdin is None or self.proc.stdout is None:
            self.close()
            raise ACPError("ACP agent process did not expose stdin/stdout pipes.")

        if os.name == "posix":
            try:
                self._pgid = os.getpgid(self.proc.pid)
            except Exception:
                self._pgid = None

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
        """Terminate the subprocess (and its process group) and stop the reader.

        F7: we kill the whole process GROUP, not just the direct child, so an
        ``ssh``/``npx``/``node``/``claude`` (or ``python`` test) subtree does not
        orphan. For the REMOTE topology the killed group is the local ``ssh``
        client; the adapter is wrapped in remote ``setsid`` (see
        :func:`build_remote_command`) but signal propagation across ``ssh -T`` is
        unreliable — the REMOTE reap must be confirmed live (Phase B).
        Idempotent.
        """
        proc = self.proc
        pgid = self._pgid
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
                self._signal_group(pgid, signal.SIGTERM)
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self._signal_group(pgid, signal.SIGKILL)
                    proc.kill()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        pass
            else:
                # Child already exited; still sweep the group for stragglers.
                self._signal_group(pgid, signal.SIGTERM)
        finally:
            self.proc = None
            self._pgid = None

    @staticmethod
    def _signal_group(pgid: Optional[int], sig: int) -> None:
        """Best-effort signal an entire process group (F7, POSIX only)."""
        if pgid is None or os.name != "posix":
            return
        try:
            os.killpg(pgid, sig)
        except (ProcessLookupError, PermissionError):
            pass
        except Exception:
            logger.debug("killpg(%s, %s) failed", pgid, sig, exc_info=True)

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
        # F6: register the id as outstanding BEFORE sending so a fast response
        # can never race ahead of registration.
        with self._cv:
            self._outstanding.add(rid)
        try:
            self._send(
                {"jsonrpc": "2.0", "id": rid, "method": method, "params": params}
            )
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
        finally:
            with self._cv:
                self._outstanding.discard(rid)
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
        stream = self.proc.stdout
        limit = self._max_line_bytes
        try:
            while not self._stopped:
                # F5: bound per-line memory. readline(limit+1) returns at most
                # limit+1 chars, breaking early on a newline. A return without a
                # trailing newline that is over the limit is an oversized line:
                # count it as corruption and drain to the next newline (resync)
                # rather than buffering unbounded.
                chunk = stream.readline(limit + 1)
                if chunk == "":
                    break
                if not chunk.endswith("\n") and len(chunk) > limit:
                    self.wire_corruption_count += 1
                    logger.warning(
                        "acp wire-corruption: oversized line (> %d bytes) discarded",
                        limit,
                    )
                    self._drain_to_newline(stream, limit)
                    continue
                line = chunk.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    # Non-JSON on stdout = wire corruption (SSH banner/MOTD,
                    # adapter chatter). Log + skip; never crash the reader.
                    self.wire_corruption_count += 1
                    # F8: truncate the raw line in the log.
                    logger.warning(
                        "acp wire-corruption: non-JSON line on stdout: %r",
                        _truncate(line),
                    )
                    continue
                if not isinstance(msg, dict):
                    self.wire_corruption_count += 1
                    logger.warning(
                        "acp wire-corruption: non-object JSON: %r", _truncate(line)
                    )
                    continue
                self._dispatch(msg)
        except Exception:  # pragma: no cover - defensive
            logger.exception("acp reader loop crashed")
        finally:
            with self._cv:
                self._stopped = True
                self._cv.notify_all()
            logger.debug("acp reader: stdout closed")

    @staticmethod
    def _drain_to_newline(stream: Any, limit: int) -> None:
        """Discard input up to and including the next newline (overflow resync)."""
        while True:
            tail = stream.readline(limit + 1)
            if tail == "" or tail.endswith("\n"):
                return

    def _dispatch(self, msg: dict) -> None:
        if "id" in msg and ("result" in msg or "error" in msg):
            with self._cv:
                # F6: drop responses for ids nobody is awaiting (late/duplicate
                # after a TimeoutError, or an id the agent invented).
                if msg["id"] not in self._outstanding:
                    logger.warning(
                        "acp: dropping unawaited response id=%r", msg.get("id")
                    )
                    return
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
        # F3: resolve the permission OFF the reader thread so a slow handler can
        # never stall update streaming or cancel delivery. The worker enforces a
        # bounded, fail-closed timeout and validates the chosen optionId (F4).
        self.permission_requests_seen += 1
        worker = threading.Thread(
            target=self._resolve_permission,
            args=(rid, params),
            name="acp-permission",
            daemon=True,
        )
        self._permission_workers.append(worker)
        worker.start()

    def _resolve_permission(self, rid: Any, params: dict) -> None:
        tool_call = params.get("toolCall", {}) or {}
        options = params.get("options", []) or []
        valid_ids = {
            opt.get("optionId")
            for opt in options
            if isinstance(opt, dict) and isinstance(opt.get("optionId"), str)
        }
        handler = self._permission_handler

        result_box: dict[str, Any] = {}

        def _run() -> None:
            try:
                result_box["id"] = handler(tool_call, options) if handler else None
            except Exception:
                logger.exception("acp: permission_handler raised; cancelling")
                result_box["id"] = None

        inner = threading.Thread(target=_run, name="acp-permission-handler", daemon=True)
        inner.start()
        inner.join(self._permission_timeout)

        # TODO(sprint-003 residual, F3): true cancellation. The handler runs in a
        # daemon thread joined with a bounded timeout; on expiry we fail closed
        # (cancelled) and ABANDON the thread — Python cannot kill it, so a wedged
        # human-approver bridge leaks one daemon thread until process exit. The
        # clean fix is a cancellable async handoff (the approver returns an
        # awaitable we can cancel), which needs the approval bridge to go async —
        # deferred to avoid a deep loop refactor (ADR-002 §5 guardrail). The
        # security property (fail-closed, never hangs the turn) holds today.
        if inner.is_alive():
            # F3: fail-closed on timeout. The handler thread is abandoned
            # (daemon) and we cancel the request so the agent is not left waiting.
            logger.warning(
                "acp: permission handler exceeded %ss -> cancelled (fail-closed)",
                self._permission_timeout,
            )
            self._safe_respond_cancelled(rid)
            return

        option_id = result_box.get("id")
        # F4: only select when the id is a str AND was actually offered.
        if isinstance(option_id, str) and option_id in valid_ids:
            self._safe_respond(
                rid, {"outcome": {"outcome": "selected", "optionId": option_id}}
            )
        else:
            if option_id is not None:
                logger.warning(
                    "acp: handler returned invalid optionId %r (offered=%r) -> cancelled",
                    option_id,
                    sorted(v for v in valid_ids if isinstance(v, str)),
                )
            self._safe_respond_cancelled(rid)

    def _safe_respond(self, rid: Any, result: dict) -> None:
        try:
            self._respond(rid, result)
        except ACPError:
            logger.warning("acp: could not send permission response (process gone)")

    def _safe_respond_cancelled(self, rid: Any) -> None:
        self._safe_respond(rid, {"outcome": {"outcome": "cancelled"}})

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
        """Send a single text prompt (``session/prompt``); return the result.

        TODO(sprint-004): concurrency guard — this client assumes one in-flight
        turn at a time. Add a guard (or per-turn lock) to reject/queue overlapping
        prompt() calls on the same session once multi-turn use lands.
        """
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
