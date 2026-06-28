"""ACP-Claude runtime turn driver (ADR-002).

Hands an entire turn to a Claude-over-ACP session and projects its events back
into Hermes' ``messages`` list, so memory / skill review keep working — the
Claude-over-ACP analogue of ``agent/codex_runtime.py::run_codex_app_server_turn``.

Called from ``run_conversation()`` (via the ``run_agent.py`` forwarder
``_run_acp_claude_turn``) when ``agent.api_mode == "acp_claude"``. Returns the
same key set as ``run_codex_app_server_turn`` (``codex_runtime.py:390-400``),
substituting ``acp_session_id`` / ``acp_turn_id`` for the codex thread/turn ids.

Behavior lives here + ``agent/acp_session.py``; transport is the
security-cleared ``agent/acp_client.py``. The core only gets thin dispatch
wiring (ADR-002 §2).
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List

from agent.acp_client import DEFAULT_ADAPTER_VERSION, build_remote_command

logger = logging.getLogger("agent.acp_runtime")

__all__ = ["run_acp_claude_turn"]


def _coerce_usage_int(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return max(value, 0)
    if isinstance(value, float):
        return max(int(value), 0)
    if isinstance(value, str):
        try:
            return max(int(value.strip()), 0)
        except ValueError:
            return 0
    return 0


def _acp_event_to_tool_progress(event_kind: str, update: dict) -> tuple | None:
    """Map an ACP observational event to a Hermes tool-progress tuple
    ``(tool_name, preview, args)`` (mirrors ``_codex_note_to_tool_progress``).
    Returns None for events that are not tool-shaped."""
    if not isinstance(update, dict):
        return None
    if event_kind == "tool_call":
        name = str(update.get("kind") or "tool")
        title = str(update.get("title") or name)
        raw = update.get("rawInput")
        args = raw if isinstance(raw, dict) else {"title": title}
        return name, title, args
    if event_kind == "plan":
        return "plan", "planning", {"entries": update.get("entries") or []}
    if event_kind == "diff":
        path = str(update.get("path") or "")
        return "apply_patch", path or "diff", {"path": path}
    return None


def _record_acp_claude_usage(agent, turn) -> Dict[str, Any]:
    """Translate ACP token usage into Hermes accounting.

    Ports ``_record_codex_app_server_usage`` (``codex_runtime.py:98``); the
    projector normalizes ACP's usage block into the same canonical field names
    (``inputTokens / cachedInputTokens / outputTokens / reasoningOutputTokens /
    totalTokens``) so this stays a near-verbatim copy.

    Even when usage is absent, the turn still counts as one API call.
    """
    agent.session_api_calls += 1

    usage = getattr(turn, "token_usage_last", None)
    if not isinstance(usage, dict) or not usage:
        if getattr(agent, "_session_db", None) and getattr(agent, "session_id", None):
            try:
                if not agent._session_db_created:
                    agent._ensure_db_session()
                agent._session_db.update_token_counts(
                    agent.session_id, model=agent.model, api_call_count=1
                )
            except Exception as exc:
                logger.debug(
                    "ACP-claude api-call persistence failed (session=%s): %s",
                    getattr(agent, "session_id", None),
                    exc,
                )
        return {}

    from agent.usage_pricing import CanonicalUsage, estimate_usage_cost

    input_tokens = _coerce_usage_int(usage.get("inputTokens"))
    cache_read_tokens = _coerce_usage_int(usage.get("cachedInputTokens"))
    output_tokens = _coerce_usage_int(usage.get("outputTokens"))
    reasoning_tokens = _coerce_usage_int(usage.get("reasoningOutputTokens"))
    reported_total = _coerce_usage_int(usage.get("totalTokens"))

    canonical_usage = CanonicalUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read_tokens,
        cache_write_tokens=0,
        reasoning_tokens=reasoning_tokens,
        raw_usage=usage,
    )
    prompt_tokens = canonical_usage.prompt_tokens
    completion_tokens = canonical_usage.output_tokens
    total_tokens = reported_total or canonical_usage.total_tokens
    usage_dict = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "input_tokens": canonical_usage.input_tokens,
        "output_tokens": canonical_usage.output_tokens,
        "cache_read_tokens": canonical_usage.cache_read_tokens,
        "cache_write_tokens": canonical_usage.cache_write_tokens,
        "reasoning_tokens": canonical_usage.reasoning_tokens,
    }

    compressor = getattr(agent, "context_compressor", None)
    if compressor is not None:
        try:
            compressor.update_from_response(usage_dict)
            context_window = getattr(turn, "model_context_window", None)
            if isinstance(context_window, int) and context_window > 0:
                compressor.context_length = context_window
        except Exception:
            logger.debug("ACP-claude usage update failed", exc_info=True)

    agent.session_prompt_tokens += prompt_tokens
    agent.session_completion_tokens += completion_tokens
    agent.session_total_tokens += total_tokens
    agent.session_input_tokens += canonical_usage.input_tokens
    agent.session_output_tokens += canonical_usage.output_tokens
    agent.session_cache_read_tokens += canonical_usage.cache_read_tokens
    agent.session_cache_write_tokens += canonical_usage.cache_write_tokens
    agent.session_reasoning_tokens += canonical_usage.reasoning_tokens

    cost_result = estimate_usage_cost(
        agent.model,
        canonical_usage,
        provider=agent.provider,
        base_url=agent.base_url,
        api_key=getattr(agent, "api_key", ""),
    )
    if cost_result.amount_usd is not None:
        agent.session_estimated_cost_usd += float(cost_result.amount_usd)
    agent.session_cost_status = cost_result.status
    agent.session_cost_source = cost_result.source

    if getattr(agent, "_session_db", None) and getattr(agent, "session_id", None):
        try:
            if not agent._session_db_created:
                agent._ensure_db_session()
            agent._session_db.update_token_counts(
                agent.session_id,
                input_tokens=canonical_usage.input_tokens,
                output_tokens=canonical_usage.output_tokens,
                cache_read_tokens=canonical_usage.cache_read_tokens,
                cache_write_tokens=canonical_usage.cache_write_tokens,
                reasoning_tokens=canonical_usage.reasoning_tokens,
                estimated_cost_usd=float(cost_result.amount_usd)
                if cost_result.amount_usd is not None
                else None,
                cost_status=cost_result.status,
                cost_source=cost_result.source,
                billing_provider=agent.provider,
                billing_base_url=agent.base_url,
                billing_mode="subscription_included"
                if cost_result.status == "included"
                else None,
                model=agent.model,
                api_call_count=1,
            )
        except Exception as exc:
            logger.debug(
                "ACP-claude token persistence failed (session=%s): %s",
                getattr(agent, "session_id", None),
                exc,
            )

    return {
        **usage_dict,
        "last_prompt_tokens": prompt_tokens,
        "estimated_cost_usd": float(cost_result.amount_usd)
        if cost_result.amount_usd is not None
        else None,
        "cost_status": cost_result.status,
        "cost_source": cost_result.source,
    }


def _looks_like_ssh(command: str) -> bool:
    """True if ``command`` is (or starts with) a raw ``ssh`` invocation."""
    text = (command or "").strip()
    if not text:
        return False
    first = text.split()[0]
    base = os.path.basename(first).lower()
    return base in {"ssh", "ssh.exe"}


def _build_adapter_argv(agent) -> list[str]:
    """The argv that launches the ACP adapter ON THE TARGET (local or remote).

    Either an explicit ``acp_command`` (+ ``acp_args``), or the pinned default
    ``npx -y @agentclientprotocol/claude-agent-acp@<version>``.
    """
    command = getattr(agent, "acp_command", None)
    if command:
        return [command] + list(getattr(agent, "acp_args", None) or [])
    version = getattr(agent, "acp_adapter_version", None) or DEFAULT_ADAPTER_VERSION
    return ["npx", "-y", f"@agentclientprotocol/claude-agent-acp@{version}"]


def _build_spawn_command(agent) -> list[str]:
    """Resolve the adapter spawn command from the agent's ACP config.

    Security (Sprint 003): the billing env-scrub differs by topology —
    :func:`build_child_env` covers the LOCAL child, but SSH does not forward
    ``ANTHROPIC_*`` so a REMOTE adapter must be scrubbed on the far side via
    :func:`build_remote_command` (``env -u …``). To make the scrub
    **un-bypassable by config**:

    * If ``acp_host`` is set → ALWAYS route through ``build_remote_command``.
    * ``acp_host`` must NOT start with ``-`` (F1): an option-shaped host like
      ``-oProxyCommand=…`` is an ssh argument-injection / local-exec vector.
    * If ``acp_host`` is NOT set but the local adapter argv contains an ``ssh``
      token (F3 — incl. wrapped forms like ``env ssh …``) → REFUSE (it would
      reach Popen without the remote ``env -u`` scrub). Use ``acp_host`` instead.
    """
    host = (getattr(agent, "acp_host", None) or "").strip() or None
    allow_api_key = bool(getattr(agent, "acp_allow_api_key", False))
    adapter_argv = _build_adapter_argv(agent)

    set_env: dict[str, str] = {}
    claude_exe = getattr(agent, "acp_claude_code_executable", None)
    if claude_exe:
        set_env["CLAUDE_CODE_EXECUTABLE"] = str(claude_exe)

    if host:
        if host.startswith("-"):
            # F1: an option-shaped host would be parsed by ssh as an option
            # (e.g. -oProxyCommand=<cmd> → local exec). Refuse outright;
            # build_remote_command also emits "--" before the host as backstop.
            raise RuntimeError(
                f"acp_host must not start with '-' (got {host!r}); an "
                "option-shaped host is an ssh argument-injection vector."
            )
        # REMOTE: scrub runs on the far side; config cannot bypass it.
        return build_remote_command(
            host,
            adapter_argv,
            allow_api_key=allow_api_key,
            remote_prefix=getattr(agent, "acp_remote_prefix", "") or "",
            set_env=set_env or None,
        )

    # LOCAL path. Guard: an ssh token anywhere in the adapter argv must NOT reach
    # Popen directly — that would skip the remote env -u scrub and silently flip
    # billing. Covers `acp_command="ssh …"` AND wrapped forms (`env ssh …`).
    command = getattr(agent, "acp_command", None)
    if any(_looks_like_ssh(tok) for tok in adapter_argv):
        raise RuntimeError(
            "the local adapter command contains an 'ssh' invocation. Set acp_host "
            "instead so the billing env-scrub (build_remote_command / remote "
            "`env -u`) is applied — refusing to spawn a remote adapter that "
            "bypasses the scrub."
        )
    if not command:
        raise RuntimeError(
            "acp_claude runtime requires acp_host (remote) or acp_command (local)."
        )
    return adapter_argv


def run_acp_claude_turn(
    agent,
    *,
    user_message: str,
    original_user_message: Any,
    messages: List[Dict[str, Any]],
    effective_task_id: str,
    should_review_memory: bool = False,
) -> Dict[str, Any]:
    """ACP-Claude runtime path. Hands the turn to a Claude-over-ACP session and
    projects its events back into ``messages``. Returns the same dict shape as
    ``run_codex_app_server_turn`` (``codex_runtime.py:390-400``)."""
    from agent.acp_session import ACPClaudeSession

    # Lazy session: one ACPClaudeSession per AIAgent, reused across turns.
    if not hasattr(agent, "_acp_session") or agent._acp_session is None:
        from agent.runtime_cwd import resolve_agent_cwd

        cwd = getattr(agent, "session_cwd", None) or str(resolve_agent_cwd())
        try:
            from tools.terminal_tool import _get_approval_callback

            approval_callback = _get_approval_callback()
        except Exception:
            approval_callback = None

        def _on_acp_event(event_kind: str, update: dict) -> None:
            progress_callback = getattr(agent, "tool_progress_callback", None)
            if progress_callback is None:
                return
            mapped = _acp_event_to_tool_progress(event_kind, update)
            if mapped is None:
                return
            tool_name, preview, args = mapped
            try:
                progress_callback("tool.started", tool_name, preview, args)
            except Exception:
                logger.debug("acp tool-progress callback raised", exc_info=True)

        try:
            spawn = _build_spawn_command(agent)
        except Exception as exc:
            return {
                "final_response": f"ACP-Claude runtime not configured: {exc}",
                "messages": messages,
                "api_calls": 0,
                "completed": False,
                "partial": True,
                "error": str(exc),
            }

        agent._acp_session = ACPClaudeSession(
            command=spawn,
            cwd=cwd,
            approval_callback=approval_callback,
            on_event=_on_acp_event,
            allow_api_key=getattr(agent, "acp_allow_api_key", False),
        )

    # NOTE: the user message is ALREADY appended to messages by run_conversation()
    # before this early-return path; do NOT append again.
    try:
        turn = agent._acp_session.run_turn(user_input=user_message)
    except Exception as exc:
        logger.exception("acp-claude turn failed")
        try:
            agent._acp_session.close()
        except Exception:
            pass
        agent._acp_session = None
        return {
            "final_response": (
                f"ACP-Claude turn failed: {exc}. "
                f"Fall back to the default runtime."
            ),
            "messages": messages,
            "api_calls": 0,
            "completed": False,
            "partial": True,
            "error": str(exc),
        }

    # Retire a wedged/dead session so the next turn respawns the adapter.
    if getattr(turn, "should_retire", False):
        logger.warning("acp-claude session retired (turn error: %s)", turn.error)
        try:
            agent._acp_session.close()
        except Exception:
            pass
        agent._acp_session = None

    if turn.projected_messages:
        messages.extend(turn.projected_messages)

    agent._iters_since_skill = (
        getattr(agent, "_iters_since_skill", 0) + turn.tool_iterations
    )
    usage_result = _record_acp_claude_usage(agent, turn)
    api_calls = 1

    should_review_skills = False
    if (
        agent._skill_nudge_interval > 0
        and agent._iters_since_skill >= agent._skill_nudge_interval
        and "skill_manage" in agent.valid_tool_names
    ):
        should_review_skills = True
        agent._iters_since_skill = 0

    if not turn.interrupted and turn.error is None:
        try:
            agent._sync_external_memory_for_turn(
                original_user_message=original_user_message,
                final_response=turn.final_text,
                interrupted=False,
                messages=messages,
            )
        except Exception:
            logger.debug("external memory sync raised", exc_info=True)

    if (
        turn.final_text
        and not turn.interrupted
        and (should_review_memory or should_review_skills)
    ):
        try:
            agent._spawn_background_review(
                messages_snapshot=list(messages),
                review_memory=should_review_memory,
                review_skills=should_review_skills,
            )
        except Exception:
            logger.debug("background review spawn raised", exc_info=True)

    return {
        "final_response": turn.final_text,
        "messages": messages,
        "api_calls": api_calls,
        "completed": not turn.interrupted and turn.error is None,
        "partial": turn.interrupted or turn.error is not None,
        "error": turn.error,
        "acp_session_id": turn.session_id,
        "acp_turn_id": turn.turn_id,
        **usage_result,
    }
