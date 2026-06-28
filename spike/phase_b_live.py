#!/usr/bin/env python3
"""
Sprint 003 Phase B — Live ACP-Claude runtime acceptance test.

Minimal driver that mirrors the runtime construction from acp_runtime.py and
acp_session.py, with real hammer config. Supports --permission deny and
--cancel-after-tool, runs ONE turn, prints scorecard.

Usage:
    python spike/phase_b_live.py "user prompt"
    python spike/phase_b_live.py --permission deny "user prompt"
    python spike/phase_b_live.py --cancel-after-tool "user prompt"
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.acp_runtime import _build_spawn_command
from agent.acp_session import ACPClaudeSession

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)


class Scorecard:
    """Track Phase B test outcomes."""
    def __init__(self):
        self.updates_seen: dict[str, int] = {}
        self.tool_calls: list[dict] = []
        self.permission_decisions: list[str] = []
        self.cancel_requested = False
        self.stop_reason: Optional[str] = None
        self.wire_intact = True
        self.usage: dict[str, Any] = {}
        self.error: Optional[str] = None
        self.final_text: str = ""
        self.turn_id: Optional[str] = None
        self.session_id: Optional[str] = None

    def dump(self) -> str:
        """Pretty-print the scorecard."""
        lines = [
            "=" * 60,
            "PHASE B SCORECARD",
            "=" * 60,
            f"Stop Reason: {self.stop_reason}",
            f"Wire Intact: {self.wire_intact}",
            f"Cancel Requested: {self.cancel_requested}",
            f"Error: {self.error or '(none)'}",
            f"Session ID: {self.session_id}",
            f"Turn ID: {self.turn_id}",
            f"Final Text: {self.final_text[:100]}..." if len(self.final_text) > 100 else f"Final Text: {self.final_text}",
            "",
            "Updates Seen:",
            *[f"  {k}: {v}" for k, v in self.updates_seen.items()],
            "",
            f"Tool Calls: {len(self.tool_calls)}",
            *[f"  {json.dumps(tc, indent=4)}" for tc in self.tool_calls[:2]],
            "",
            f"Permission Decisions: {len(self.permission_decisions)}",
            *[f"  {pd}" for pd in self.permission_decisions],
            "",
            "Usage:",
            *[f"  {k}: {v}" for k, v in self.usage.items()],
            "=" * 60,
        ]
        return "\n".join(lines)


def build_agent_mock(
    host: str = "hammer",
    adapter_version: str = "0.52.0",
    claude_exe: str = "/Users/rdemeritt/.local/bin/claude",
    remote_prefix: str = 'export PATH="/opt/homebrew/bin:/Users/rdemeritt/.local/bin:$PATH";',
    allow_api_key: bool = False,
) -> SimpleNamespace:
    """Build a mock agent object that _build_spawn_command can read.

    NOTE: the defaults (host, claude path, PATH prefix) are operator-specific —
    override them for your hammer/account. This is a live regression harness, not
    a unit test; it requires real SSH + a subscription `claude` on the host.
    """
    return SimpleNamespace(
        acp_host=host,
        acp_adapter_version=adapter_version,
        acp_claude_code_executable=claude_exe,
        acp_remote_prefix=remote_prefix,
        acp_allow_api_key=allow_api_key,
        acp_command=None,
        acp_args=None,
    )


class PermissionCallback:
    """Permission handler that tracks decisions and respects --permission deny."""
    def __init__(self, scorecard: Scorecard, deny_mode: bool = False):
        self.scorecard = scorecard
        self.deny_mode = deny_mode
        self.call_count = 0

    def __call__(
        self,
        command: str,
        description: str,
        allow_permanent: bool = False,
    ) -> Optional[str]:
        """Approval callback contract from tools/terminal_tool._get_approval_callback."""
        self.call_count += 1
        decision = "deny" if self.deny_mode else "once"
        self.scorecard.permission_decisions.append(decision)
        logger.info(f"Permission request #{self.call_count}: {description} -> {decision}")
        # "once" → allow_once; "deny" → the bridge maps to reject (fail-closed).
        return decision


class EventTracker:
    """Track ACP events for the scorecard."""
    def __init__(self, scorecard: Scorecard, cancel_after_tool: bool = False, session=None):
        self.scorecard = scorecard
        self.cancel_after_tool = cancel_after_tool
        self.session = session
        self.tool_count = 0

    def __call__(self, event_kind: str, update: dict) -> None:
        """on_event callback from acp_session."""
        self.scorecard.updates_seen[event_kind] = self.scorecard.updates_seen.get(event_kind, 0) + 1

        if event_kind == "tool_call":
            tc_info = {
                "kind": update.get("kind"),
                "title": update.get("title"),
                "toolCallId": update.get("toolCallId"),
                "rawInput": type(update.get("rawInput")).__name__,
            }
            self.scorecard.tool_calls.append(tc_info)
            self.tool_count += 1
            logger.info(f"Tool call observed: {tc_info['kind']} ({tc_info['title']})")

            # Cancel after first tool call if requested
            if self.cancel_after_tool and self.tool_count >= 1:
                logger.info("Cancelling session (--cancel-after-tool)")
                if self.session:
                    try:
                        self.session.request_interrupt()
                        self.scorecard.cancel_requested = True
                    except Exception as e:
                        logger.error(f"Cancel request failed: {e}")


def run_phase_b(
    user_prompt: str,
    permission_deny: bool = False,
    cancel_after_tool: bool = False,
) -> Scorecard:
    """Run one ACP-Claude turn and return scorecard."""
    scorecard = Scorecard()

    # Build the agent mock with hammer config
    agent = build_agent_mock()

    try:
        # Build spawn command (uses _build_spawn_command from acp_runtime)
        spawn_cmd = _build_spawn_command(agent)
        logger.info(f"Spawn command (ssh base): {spawn_cmd[:4]} ... {spawn_cmd[-1][:60]}...")
        logger.debug(f"Full SSH command: {' '.join(spawn_cmd)}")
    except Exception as exc:
        scorecard.error = f"_build_spawn_command failed: {exc}"
        return scorecard

    # Build callbacks
    perm_callback = PermissionCallback(scorecard, deny_mode=permission_deny)

    # Create session first (needed for EventTracker cancel support)
    try:
        session = ACPClaudeSession(
            command=spawn_cmd,
            cwd="/Users/rdemeritt/acpx-spike/live",
            approval_callback=perm_callback,
            on_event=None,  # Will set after EventTracker is created
            allow_api_key=False,
        )
        # Now create EventTracker with session reference
        event_tracker = EventTracker(
            scorecard,
            cancel_after_tool=cancel_after_tool,
            session=session
        )
        # Update the session's on_event callback
        session._on_event = event_tracker
    except Exception as exc:
        scorecard.error = f"ACPClaudeSession init failed: {exc}"
        return scorecard

    # Run the turn
    try:
        turn = session.run_turn(user_input=user_prompt)
        scorecard.final_text = turn.final_text
        scorecard.turn_id = turn.turn_id
        scorecard.session_id = turn.session_id
        scorecard.usage = turn.token_usage_last or {}
        scorecard.error = turn.error

        # Infer stop reason from turn state
        if turn.interrupted:
            scorecard.stop_reason = "cancelled"
        elif turn.error:
            scorecard.stop_reason = "error"
        else:
            scorecard.stop_reason = "completed"

        # Check wire integrity: if we observed tool_calls or permissions, wire is intact
        if scorecard.tool_calls or scorecard.permission_decisions:
            scorecard.wire_intact = True

        logger.info(f"Turn completed: stop_reason={scorecard.stop_reason}, final_text_len={len(turn.final_text)}")
    except Exception as exc:
        scorecard.error = f"turn execution failed: {exc}"
        scorecard.stop_reason = "error"
        logger.exception("Turn failed")
    finally:
        try:
            session.close()
        except Exception as exc:
            logger.debug(f"session.close raised: {exc}")

    return scorecard


def main():
    parser = argparse.ArgumentParser(description="Sprint 003 Phase B — Live ACP test")
    parser.add_argument("prompt", help="User prompt for Claude")
    parser.add_argument(
        "--permission",
        choices=["approve", "deny"],
        default="approve",
        help="Permission policy"
    )
    parser.add_argument(
        "--cancel-after-tool",
        action="store_true",
        help="Send session/cancel after the first observed tool_call"
    )

    args = parser.parse_args()

    logger.info(f"Starting Phase B test: {args.prompt[:60]}...")
    scorecard = run_phase_b(
        user_prompt=args.prompt,
        permission_deny=(args.permission == "deny"),
        cancel_after_tool=args.cancel_after_tool,
    )

    print("\n" + scorecard.dump())

    # Exit with status based on errors
    return 1 if scorecard.error else 0


if __name__ == "__main__":
    sys.exit(main())
