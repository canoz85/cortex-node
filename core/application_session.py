"""Bounded, trusted conversation state owned by the application session."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import sys
from typing import Literal
from uuid import uuid4

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, messages_from_dict, messages_to_dict

from core.graph_messages import (
    ACCEPTED_FINALIZER_PROVENANCE,
    CONVERSATION_PROVENANCE_KEY,
)
from core.logging.live_status import LiveStatus
from core.memory import ConversationMemory


@dataclass(frozen=True)
class RecentConversationLimits:
    max_turns: int = 16
    max_messages: int = 32
    max_message_chars: int = 8_000
    max_total_chars: int = 64_000

    def __post_init__(self) -> None:
        if min(self.max_turns, self.max_messages, self.max_message_chars, self.max_total_chars) < 1:
            raise ValueError("recent conversation limits must be positive")


@dataclass(frozen=True)
class ApplicationSession:
    conversation_memory: ConversationMemory = field(default_factory=ConversationMemory)
    recent_conversation: tuple[BaseMessage, ...] = ()
    # Compatibility input for the old graph state; never interpreted as typed memory.
    legacy_rolling_summary: str = ""
    completed_turn_count: int = 0
    maintenance_start_turn: int | None = None
    maintenance_end_turn: int | None = None
    last_enrichment_status: Literal[
        "not_run", "disabled", "accepted", "no_op", "failed_safe",
    ] = "not_run"
    session_id: str = field(default_factory=lambda: uuid4().hex, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.conversation_memory, ConversationMemory):
            raise TypeError("conversation_memory must be typed ConversationMemory")
        if not isinstance(self.legacy_rolling_summary, str):
            raise TypeError("legacy_rolling_summary must be a string")
        if not isinstance(self.completed_turn_count, int) or self.completed_turn_count < 0:
            raise ValueError("completed_turn_count must be a nonnegative integer")
        if (self.maintenance_start_turn is None) != (self.maintenance_end_turn is None):
            raise ValueError("maintenance streak must have both endpoints")
        if self.maintenance_start_turn is not None and not (
            1 <= self.maintenance_start_turn <= self.maintenance_end_turn <= self.completed_turn_count
        ):
            raise ValueError("maintenance streak must belong to completed turns")
        if self.last_enrichment_status not in {
            "not_run", "disabled", "accepted", "no_op", "failed_safe",
        }:
            raise ValueError("invalid memory enrichment status")
        if not re.fullmatch(r"[0-9a-f]{32}", self.session_id):
            raise ValueError("invalid session identity")
        recent = bounded_recent_conversation(self.recent_conversation)
        # Assign once at ingestion, before graph message reducers can assign IDs.
        seen = set()
        for message in recent:
            if message.id is None:
                message.id = f"msg_{self.session_id}_{uuid4().hex}"
            if not message.id.startswith(f"msg_{self.session_id}_") or message.id in seen:
                raise ValueError("foreign or duplicate conversation identity")
            seen.add(message.id)
        object.__setattr__(self, "recent_conversation", recent)


def bounded_recent_conversation(
    messages: list[BaseMessage] | tuple[BaseMessage, ...],
    limits: RecentConversationLimits = RecentConversationLimits(),
) -> tuple[BaseMessage, ...]:
    """Keep whole recent turns, stripping untrusted message metadata and chatter.

    An oversized message discards its whole turn. No retained message is clipped.
    """
    turns: list[list[BaseMessage]] = []
    for message in messages:
        identifier = getattr(message, "id", None)
        if not re.fullmatch(r"msg_[0-9a-f]{32}_[0-9a-f]{32}", identifier or ""):
            identifier = None
        if isinstance(message, HumanMessage) and isinstance(message.content, str):
            turns.append([HumanMessage(content=message.content, id=identifier)])
        elif (
            isinstance(message, AIMessage)
            and isinstance(message.content, str)
            and message.additional_kwargs.get(CONVERSATION_PROVENANCE_KEY)
            == ACCEPTED_FINALIZER_PROVENANCE
            and not message.tool_calls
            and not message.invalid_tool_calls
            and turns
            and len(turns[-1]) == 1
        ):
            turns[-1].append(AIMessage(
                id=identifier,
                content=message.content,
                additional_kwargs={
                    CONVERSATION_PROVENANCE_KEY: ACCEPTED_FINALIZER_PROVENANCE,
                },
            ))

    eligible = [
        turn for turn in turns
        if all(len(message.content) <= limits.max_message_chars for message in turn)
    ]
    retained: list[list[BaseMessage]] = []
    message_count = 0
    total_chars = 0
    for turn in reversed(eligible):
        turn_chars = sum(len(message.content) for message in turn)
        if (
            len(retained) >= limits.max_turns
            or message_count + len(turn) > limits.max_messages
            or total_chars + turn_chars > limits.max_total_chars
        ):
            break
        retained.append(turn)
        message_count += len(turn)
        total_chars += turn_chars
    return tuple(message for turn in reversed(retained) for message in turn)


def load_session(session_path: str) -> ApplicationSession:
    """Load application context; reject invalid memory independently of history."""
    session_path = Path(session_path)
    if session_path.exists():
        try:
            with open(session_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                raise ValueError("session root must be an object")
            version = data.get("session_schema_version", 1)
            if version not in (1, 2):
                raise ValueError(f"unsupported session schema version: {version}")
            try:
                if version == 2 and "conversation_memory" not in data:
                    raise ValueError("conversation_memory is missing")
                memory = ConversationMemory.model_validate_json(
                    json.dumps(data.get("conversation_memory", {}))
                )
            except Exception as exc:
                print(f"[Warning] Invalid conversation memory; using empty memory: {exc}", file=sys.stderr)
                memory = ConversationMemory()
            try:
                serialized = data.get("recent_conversation", data.get("history", []))
                if not isinstance(serialized, list):
                    raise ValueError("recent conversation must be a list")
                recent = bounded_recent_conversation(messages_from_dict(serialized))
            except Exception as exc:
                print(f"[Warning] Invalid recent conversation; using empty history: {exc}", file=sys.stderr)
                recent = ()
            legacy_summary = data.get("rolling_summary", "")
            if not isinstance(legacy_summary, str):
                legacy_summary = ""
            known_turns = [len([m for m in recent if m.type == "human"])]
            known_turns.extend(fact.source.turn_index for fact in memory.facts)
            known_turns.extend(question.source_turn_index for question in memory.questions)
            if memory.continuity.source_turn_index is not None:
                known_turns.append(memory.continuity.source_turn_index)
            count = data.get("completed_turn_count", max(known_turns))
            if not isinstance(count, int) or count < max(known_turns):
                print("[Warning] Invalid completed turn count; using known turns", file=sys.stderr)
                count = max(known_turns)
            start = data.get("maintenance_start_turn")
            end = data.get("maintenance_end_turn")
            if not (
                (start is None and end is None)
                or (isinstance(start, int) and isinstance(end, int)
                    and 1 <= start <= end <= count)
            ):
                print("[Warning] Invalid memory maintenance window; ignoring it", file=sys.stderr)
                start = end = None
            enrichment_status = data.get("last_enrichment_status", "not_run")
            if enrichment_status not in {
                "not_run", "disabled", "accepted", "no_op", "failed_safe",
            }:
                enrichment_status = "not_run"
            print(f"[Info] Resumed previous session from {session_path}")
            return ApplicationSession(
                memory, recent, legacy_summary, count, start, end, enrichment_status,
                **({"session_id": data["session_id"]} if "session_id" in data else {}),
            )
        except Exception as e:
            print(f"[Warning] Failed to load session file: {e}", file=sys.stderr)
    return ApplicationSession()


def save_session(
    session_path: str,
    session: ApplicationSession,
    debug: dict | None = None,
    live_status: LiveStatus | None = None,
):
    """Save conversation state and optional runtime debug information."""

    session_path = Path(session_path)

    try:
        session_path.parent.mkdir(parents=True, exist_ok=True)

        session_data = {
            "session_schema_version": 2,
            "conversation_memory": session.conversation_memory.model_dump(mode="json"),
            "session_id": session.session_id,
            "recent_conversation": messages_to_dict(
                list(bounded_recent_conversation(session.recent_conversation))
            ),
            # Temporary old-graph compatibility; not the memory representation.
            "rolling_summary": session.legacy_rolling_summary,
            "completed_turn_count": session.completed_turn_count,
            "maintenance_start_turn": session.maintenance_start_turn,
            "maintenance_end_turn": session.maintenance_end_turn,
            "last_enrichment_status": session.last_enrichment_status,
        }

        if debug is not None:
            session_data["debug"] = debug

        with open(session_path, "w", encoding="utf-8") as f:
            json.dump(
                session_data,
                f,
                indent=4,
                ensure_ascii=False,
                default=str,
            )

        if live_status is not None:
            live_status.stop()

    except Exception as e:
        if live_status is not None:
            live_status.stop()
        print(
            f"\n[Warning] Failed to save session state: {e}",
            file=sys.stderr,
        )
