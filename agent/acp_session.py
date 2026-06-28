"""ACP-Claude session + event projector (ADR-002).

Owns one ACP session per ``AIAgent`` and projects the agent's streamed
``session/update`` events into Hermes' message/event model. This is the
Claude-over-ACP equivalent of ``agent/transports/codex_app_server_session.py``,
but materially smaller: ACP's control surface is cleaner and **Claude does its
own I/O on the host** — Hermes only observes and gates. So the codex
file-change cache, dual exec/apply_patch approval deciders, permission-profile
negotiation, and wedge/abort markers are all dropped (see ADR-002 §1).

Built on the security-cleared transport ``agent/acp_client.py`` (``ACPClient``):
  * ``ACPClient`` runs the reader thread, demuxes responses, fires
    ``on_update(update)`` per ``session/update``, and dispatches
    ``session/request_permission`` to a fail-closed permission worker.
  * This module registers an ``on_update`` accumulator + a thin
    ``permission_handler`` that bridges to Hermes' approval callback, then
    blocks in ``ACPClient.prompt()`` until the turn response (carrying
    ``stopReason``) returns.

Thread-safety: ``on_update`` fires on ``ACPClient``'s reader thread while the
driver thread waits in ``prompt()``. The in-flight ``_TurnAccumulator`` is
guarded by a lock; user callbacks (``on_event``) are invoked outside the lock.
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from agent.acp_client import ACPClient

logger = logging.getLogger("agent.acp_session")

# Hermes approval callback contract (tools/terminal_tool.set_approval_callback):
#   callback(command: str, description: str, allow_permanent: bool) -> choice
#   choice ∈ {"once", "session", "always", "deny"} (or None).
ApprovalCallback = Callable[..., Optional[str]]
# on_event(event_kind: str, update: dict) — observational bridge for gateway
# tool-progress (plan / diff / tool_call). Not spliced into the transcript.
EventCallback = Callable[[str, dict], None]


@dataclass
class TurnResult:
    """Result of one user→assistant→tool turn through the ACP-Claude runtime.

    This IS the return contract the driver projects into
    ``run_conversation()``'s messages list (ADR-002 §1). Ported from codex's
    ``TurnResult`` with codex-isms renamed (``thread_id`` → ``session_id``).
    """

    final_text: str = ""
    projected_messages: list[dict] = field(default_factory=list)
    tool_iterations: int = 0
    interrupted: bool = False
    error: Optional[str] = None
    turn_id: Optional[str] = None
    session_id: Optional[str] = None
    token_usage_last: Optional[dict[str, Any]] = None
    token_usage_total: Optional[dict[str, Any]] = None
    model_context_window: Optional[int] = None
    # Hint the underlying transport is wedged/dead so the driver retires the
    # session and the next turn respawns the adapter from scratch.
    should_retire: bool = False


@dataclass
class _TurnAccumulator:
    """Mutable per-turn state, written by the reader thread under a lock."""

    final_text_parts: list[str] = field(default_factory=list)
    thought_parts: list[str] = field(default_factory=list)
    messages: list[dict] = field(default_factory=list)
    pending_tools: dict[str, str] = field(default_factory=dict)  # toolCallId -> title
    used_tool_ids: set = field(default_factory=set)  # R2: every emitted id, for dedup
    tool_iterations: int = 0
    total_text_bytes: int = 0  # R1: projected text accumulated this turn
    overflowed: bool = False  # R1: accumulation cap breached -> retire
    usage_last: Optional[dict[str, Any]] = None
    model_context_window: Optional[int] = None


# Bounds for content extraction (R3): a hostile/buggy adapter must not be able
# to drive _content_text into a RecursionError or unbounded string growth.
_MAX_CONTENT_DEPTH = 16
_MAX_CONTENT_CHARS = 1_000_000  # per content block


# ---- helpers ----------------------------------------------------------------
def _content_text(content: Any, _depth: int = 0) -> str:
    """Extract text from an ACP content block (dict / list / str).

    Depth- and size-bounded (R3) so deeply nested or huge content cannot
    overflow the stack or balloon memory.
    """
    if _depth > _MAX_CONTENT_DEPTH or content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        if isinstance(content.get("text"), str):
            return content["text"]
        inner = content.get("content")
        if isinstance(inner, (dict, list, str)):
            return _content_text(inner, _depth + 1)
        return ""
    if isinstance(content, list):
        parts: list[str] = []
        total = 0
        for item in content:
            piece = _content_text(item, _depth + 1)
            if not piece:
                continue
            parts.append(piece)
            total += len(piece)
            if total >= _MAX_CONTENT_CHARS:
                break
        return "".join(parts)
    return ""


def _option_id_by_kind(options: list, prefix: str) -> Optional[str]:
    """First offered optionId whose ``kind`` starts with ``prefix``."""
    for opt in options:
        if isinstance(opt, dict) and str(opt.get("kind", "")).startswith(prefix):
            oid = opt.get("optionId")
            if isinstance(oid, str):
                return oid
    return None


def _normalize_usage(raw: Any) -> Optional[dict[str, Any]]:
    """Normalize an ACP usage block into the codex-canonical token fields that
    ``acp_runtime._record_acp_claude_usage`` consumes.

    The live ACP usage shape is not yet pinned (Sprint 003 confirms it on
    hammer); accept the most likely aliases defensively.
    """
    if not isinstance(raw, dict):
        return None

    def pick(*names: str) -> Any:
        for name in names:
            if raw.get(name) is not None:
                return raw[name]
        return None

    out = {
        "inputTokens": pick("inputTokens", "input_tokens", "prompt_tokens"),
        "cachedInputTokens": pick(
            "cachedInputTokens", "cached_input_tokens", "cache_read_tokens"
        ),
        "outputTokens": pick("outputTokens", "output_tokens", "completion_tokens"),
        "reasoningOutputTokens": pick(
            "reasoningOutputTokens", "reasoning_output_tokens", "reasoning_tokens"
        ),
        "totalTokens": pick("totalTokens", "total_tokens"),
    }
    cleaned = {k: v for k, v in out.items() if v is not None}
    return cleaned or None


def _coerce_turn_input_text(user_input: Any) -> str:
    """Collapse Hermes/OpenAI rich content into plain text for the ACP prompt."""
    if isinstance(user_input, str):
        return user_input
    if isinstance(user_input, list):
        parts: list[str] = []
        for item in user_input:
            if isinstance(item, str):
                if item.strip():
                    parts.append(item)
            elif isinstance(item, dict):
                if item.get("type") in {"text", "input_text"}:
                    text = item.get("text") or item.get("content") or ""
                    if text:
                        parts.append(str(text))
                elif item.get("type") in {"image", "image_url", "input_image"}:
                    parts.append("[image attached]")
            elif item is not None:
                parts.append(str(item))
        return "\n\n".join(p for p in parts if p).strip()
    return "" if user_input is None else str(user_input)


class ACPClaudeSession:
    """One ACP session per ``AIAgent``; spawned lazily, reused across turns.

    Public surface mirrors ``CodexAppServerSession`` (``ensure_started`` /
    ``run_turn`` / ``request_interrupt`` / ``close``) so ``acp_runtime.py`` is a
    near drop-in of ``codex_runtime.py``.
    """

    def __init__(
        self,
        *,
        command: list[str],
        cwd: str,
        approval_callback: Optional[ApprovalCallback] = None,
        on_event: Optional[EventCallback] = None,
        allow_api_key: bool = False,
        env_base: Optional[dict[str, str]] = None,
        turn_timeout: float = 600.0,
        permission_timeout: float = 120.0,
        max_turn_messages: int = 2000,
        max_turn_text_bytes: int = 8 * 1024 * 1024,
    ) -> None:
        self._command = list(command)
        self._cwd = cwd
        self._approval_callback = approval_callback
        self._on_event = on_event
        self._allow_api_key = allow_api_key
        self._env_base = env_base
        self._turn_timeout = turn_timeout
        self._permission_timeout = permission_timeout
        # R1: per-turn accumulation caps. The ACP turn branch bypasses the
        # conversation loop's max_iterations/iteration_budget, so a runaway or
        # hostile adapter could stream unbounded (non-permission-gated)
        # notifications. On breach we stop accumulating, cancel, and retire.
        self._max_turn_messages = max_turn_messages
        self._max_turn_text_bytes = max_turn_text_bytes

        self._client: Optional[ACPClient] = None
        self.session_id: Optional[str] = None
        self.init_result: dict[str, Any] = {}

        self._lock = threading.Lock()
        self._cur: Optional[_TurnAccumulator] = None

    # ---- lifecycle ---------------------------------------------------------
    def ensure_started(self) -> str:
        if self._client is not None and self.session_id:
            return self.session_id
        # NOTE: self._cwd is the ACP *session* working dir (passed to
        # session/new), NOT the subprocess spawn cwd. Spawning the adapter in a
        # specific local dir is not required (and the session dir may be remote),
        # so we do not pass cwd= to the transport's Popen.
        self._client = ACPClient(
            self._command,
            on_update=self._on_update,
            permission_handler=self._permission_handler,
            env_base=self._env_base,
            allow_api_key=self._allow_api_key,
            prompt_timeout=self._turn_timeout,
            permission_timeout=self._permission_timeout,
        )
        self._client.start()
        self.init_result = self._client.initialize() or {}
        self.session_id = self._client.new_session(self._cwd)
        return self.session_id

    def request_interrupt(self) -> None:
        if self._client is not None:
            self._client.cancel()

    def close(self) -> None:
        client = self._client
        # F7: send session/cancel FIRST so the agent stops its turn cleanly,
        # then close the transport (which group-reaps the local subtree).
        if client is not None:
            try:
                client.cancel()
            except Exception:
                logger.debug("acp session/cancel on close raised", exc_info=True)
        self._client = None
        self.session_id = None
        if client is not None:
            try:
                client.close()
            except Exception:
                logger.debug("acp session close raised", exc_info=True)

    def __enter__(self) -> "ACPClaudeSession":
        self.ensure_started()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # ---- turn --------------------------------------------------------------
    def run_turn(self, *, user_input: Any) -> TurnResult:
        text = _coerce_turn_input_text(user_input)
        self.ensure_started()
        with self._lock:
            self._cur = _TurnAccumulator()

        try:
            payload = self._client.prompt(text, timeout=self._turn_timeout)
        except Exception as exc:
            logger.exception("acp-claude prompt failed")
            result = self._finalize()
            result.error = str(exc)
            result.should_retire = True
            return result

        result = self._finalize()
        payload = payload if isinstance(payload, dict) else {}
        stop_reason = str(payload.get("stopReason") or "")
        if stop_reason == "cancelled":
            result.interrupted = True
        result.turn_id = payload.get("turnId") or payload.get("turn_id")
        # Usage may ride the turn result rather than a streamed update.
        if result.token_usage_last is None:
            result.token_usage_last = _normalize_usage(payload.get("usage"))
        return result

    def _finalize(self) -> TurnResult:
        with self._lock:
            acc = self._cur or _TurnAccumulator()
            self._cur = None
            # Close any tool_call that never received a tool_call_update (denied
            # / cancelled) so the assistant tool_calls message is not dangling —
            # an OpenAI-shape transcript requires a matching tool result.
            for tcid in list(acc.pending_tools):
                acc.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tcid,
                        "content": "[tool not executed]",
                    }
                )
                acc.pending_tools.pop(tcid, None)
            final_text = "".join(acc.final_text_parts).strip()
            if final_text:
                acc.messages.append({"role": "assistant", "content": final_text})
            result = TurnResult(
                final_text=final_text,
                projected_messages=acc.messages,
                tool_iterations=acc.tool_iterations,
                token_usage_last=acc.usage_last,
                model_context_window=acc.model_context_window,
                session_id=self.session_id,
            )
            if acc.overflowed:
                # R1: retire the session and surface the breach as a turn error.
                result.should_retire = True
                result.error = "acp turn exceeded accumulation caps"
            return result

    # ---- projector (reader thread) ----------------------------------------
    def _on_update(self, update: dict) -> None:
        kind = update.get("sessionUpdate") or update.get("type")
        event_to_emit: Optional[str] = None
        cancel_for_overflow = False
        with self._lock:
            acc = self._cur
            # R1: once the cap is breached we drop further updates so memory
            # stays bounded even while the adapter keeps streaming.
            if acc is None or acc.overflowed:
                return
            if kind == "agent_message_chunk":
                text = _content_text(update.get("content"))
                if text:
                    acc.final_text_parts.append(text)
                    acc.total_text_bytes += len(text)
            elif kind == "agent_thought_chunk":
                text = _content_text(update.get("content"))
                if text:
                    acc.thought_parts.append(text)
                    acc.total_text_bytes += len(text)
            elif kind == "tool_call":
                self._begin_tool_call(acc, update)
                event_to_emit = "tool_call"
            elif kind == "tool_call_update":
                acc.total_text_bytes += self._close_tool_call(acc, update)
            elif kind in ("plan", "diff"):
                event_to_emit = kind
            elif kind == "usage" or "usage" in update:
                acc.usage_last = _normalize_usage(update.get("usage") or update)
            # R1: check caps after mutating; on breach, stop and retire.
            if (
                len(acc.messages) > self._max_turn_messages
                or acc.total_text_bytes > self._max_turn_text_bytes
            ):
                acc.overflowed = True
                cancel_for_overflow = True
        # Fire callbacks / cancel OUTSIDE the lock.
        if cancel_for_overflow:
            logger.warning(
                "acp-claude turn exceeded accumulation caps "
                "(messages=%d, text_bytes>%d) -> cancelling + retiring session",
                self._max_turn_messages,
                self._max_turn_text_bytes,
            )
            try:
                self.request_interrupt()
            except Exception:
                logger.debug("overflow cancel raised", exc_info=True)
            return
        if event_to_emit is not None and self._on_event is not None:
            try:
                self._on_event(event_to_emit, update)
            except Exception:
                logger.debug("acp on_event raised", exc_info=True)

    @staticmethod
    def _begin_tool_call(acc: _TurnAccumulator, update: dict) -> None:
        raw_id = str(update.get("toolCallId") or "")
        # R2: every emitted tool_calls.id MUST get a matching tool result. A
        # missing id, or a duplicate/already-seen id, would orphan an assistant
        # tool_calls entry (no matching tool message) and corrupt the splice /
        # 400 the next upstream call. Mint a unique synthetic id in that case.
        tcid = raw_id
        if not tcid or tcid in acc.used_tool_ids:
            base = raw_id or "acp_tool"
            tcid = f"{base}#{len(acc.used_tool_ids) + 1}"
            while tcid in acc.used_tool_ids:
                tcid += "_"
        acc.used_tool_ids.add(tcid)

        name = str(update.get("kind") or "tool")
        title = str(update.get("title") or name)
        raw = update.get("rawInput")
        args = raw if isinstance(raw, dict) else {"title": title}
        acc.messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": tcid,
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": json.dumps(args, ensure_ascii=False),
                        },
                    }
                ],
            }
        )
        acc.pending_tools[tcid] = title

    @staticmethod
    def _close_tool_call(acc: _TurnAccumulator, update: dict) -> int:
        """Close a pending tool_call; returns the result-content byte count."""
        tcid = str(update.get("toolCallId") or "")
        status = str(update.get("status") or "")
        if status not in ("completed", "failed"):
            return 0
        # Match the most recent still-pending entry for this id (duplicate-id
        # begins were remapped to synthetic ids, so the real id matches the
        # first/original pending entry).
        if tcid not in acc.pending_tools:
            return 0
        content = _content_text(update.get("content")) or status or "ok"
        acc.messages.append(
            {"role": "tool", "tool_call_id": tcid, "content": content}
        )
        acc.pending_tools.pop(tcid, None)
        acc.tool_iterations += 1
        return len(content)

    # ---- permission bridge -------------------------------------------------
    def _permission_handler(self, tool_call: dict, options: list) -> Optional[str]:
        """Bridge ACP ``session/request_permission`` to Hermes' approval flow.

        Returns the chosen ``optionId`` (the transport validates it against the
        offered options and fail-closes to ``cancelled`` on timeout / None /
        invalid). Maps the approval choice to an option by ``kind``:
          once → allow_once, session/always → allow_always, deny/None → reject.
        """
        title = str(tool_call.get("title") or tool_call.get("kind") or "tool call")
        raw = tool_call.get("rawInput")
        command = ""
        if isinstance(raw, dict):
            command = str(raw.get("command") or raw.get("path") or "")
        command = command or title
        description = f"Claude (ACP) requests: {title}"

        callback = self._approval_callback
        if callback is None:
            # No approver wired (gateway/cron) → fail-closed deny.
            return _option_id_by_kind(options, "reject")
        try:
            choice = callback(command, description, allow_permanent=True)
        except Exception:
            logger.exception("approval_callback raised on ACP permission")
            return None  # transport → cancelled (fail-closed)
        return self._map_choice_to_option(choice, options)

    @staticmethod
    def _map_choice_to_option(choice: Any, options: list) -> Optional[str]:
        normalized = choice.strip().lower() if isinstance(choice, str) else ""
        if normalized == "once":
            # R4: a one-time approval must NEVER widen to allow_always. If the
            # adapter doesn't offer allow_once, fail closed to reject rather than
            # silently escalating to a broader/persistent grant.
            return _option_id_by_kind(options, "allow_once") or _option_id_by_kind(
                options, "reject"
            )
        if normalized in ("session", "always"):
            # Prefer allow_always; may narrow to allow_once (less permissive —
            # safe); otherwise fail closed to reject.
            return (
                _option_id_by_kind(options, "allow_always")
                or _option_id_by_kind(options, "allow_once")
                or _option_id_by_kind(options, "reject")
            )
        # deny / unknown / None → reject (or cancel if no reject offered)
        return _option_id_by_kind(options, "reject")
