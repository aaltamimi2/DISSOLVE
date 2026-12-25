"""A session on disk: its state file and transcript, and what is dropped when one is resumed."""

from __future__ import annotations

import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dissolve import RELEASE
from dissolve.contracts import indented_json, normalize_json
from dissolve.session import SessionRecord, new_session

_SESSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{2,63}$")


def _is_v12_session(payload: Any) -> bool:
    if not isinstance(payload, dict):
        return False
    session, messages = payload.get("session"), payload.get("messages")
    if not isinstance(session, dict) or not isinstance(messages, list):
        return False
    if "state" in payload or "context" in payload:
        return False
    version = payload.get("schema_version")
    release = str(payload.get("release") or "")
    if version == 2:
        return True
    return version == 1 and release.startswith("dissolve-v12")


def _scrub_session(loaded: dict[str, Any] | None) -> SessionRecord:
    """Resume the world. Never restore an in-flight `_turn`."""
    rec = SessionRecord(loaded) if isinstance(loaded, dict) else new_session()
    rec.pop("_turn", None)
    # A person's session screens the curated solvents unless they choose /solvents all: the full grid
    # includes gases and explosives whose predictions clip at 100 wt%.
    rec.setdefault("solvent_scope", {"scope": "common"})
    return rec


def _following_tools(messages: list, asst_at: int) -> list:
    out = []
    for msg in messages[asst_at + 1:]:
        if msg.get("role") != "tool":
            break
        out.append(msg)
    return out


def _calls_match(calls: list, tools: list) -> bool:
    if len(calls) != len(tools):
        return False
    for call, tool in zip(calls, tools):
        cid, tid = call.get("id") or "", tool.get("tool_call_id") or ""
        if cid or tid:
            if cid != tid:
                return False
        elif (call.get("name") or "") != (tool.get("name") or ""):
            return False
    return True


def _drop_incomplete_tool_round(messages: list) -> list:
    """Drop an unmatched user/assistant/tool group. Keep complete empty-id rounds."""
    msgs = list(messages)
    while True:
        incomplete = next(
            (i for i, msg in enumerate(msgs)
             if msg.get("role") == "assistant" and msg.get("tool_calls")
             and not _calls_match(msg.get("tool_calls") or [], _following_tools(msgs, i))),
            None,
        )
        if incomplete is None:
            return msgs
        start = next(
            (j for j in range(incomplete - 1, -1, -1) if msgs[j].get("role") == "user"),
            incomplete,
        )
        end = incomplete + 1 + len(_following_tools(msgs, incomplete))
        msgs = msgs[:start] + msgs[end:]


def _home_dir(home: str | Path | None) -> Path:
    return Path(home or os.getenv("DISSOLVE_HOME") or Path.home() / ".dissolve").expanduser().resolve()


class _Store:
    """One session's files: session.json, rewritten after each turn, and transcript.jsonl, appended to."""

    def __init__(self, session_id: str | None = None, root: str | Path | None = None):
        self.session_id = session_id or uuid.uuid4().hex[:12]
        if not _SESSION_RE.fullmatch(self.session_id):
            raise ValueError("Session ID must be 3-64 letters, digits, underscores, or hyphens.")
        self.directory = _home_dir(root) / "sessions" / self.session_id
        self.state_path = self.directory / "session.json"
        self.transcript_path = self.directory / "transcript.jsonl"

    def load(self) -> dict[str, Any] | None:
        if not self.state_path.exists():
            return None
        payload = json.loads(self.state_path.read_text(encoding="utf-8"))
        if not _is_v12_session(payload):
            raise ValueError("incompatible DISSOLVE session file; not overwritten")
        return payload

    def save(self, payload: dict[str, Any]) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        body = {
            **payload,
            "schema_version": 2,
            "session_id": self.session_id,
            "release": RELEASE,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        temporary = self.state_path.with_suffix(".json.tmp")
        temporary.write_text(indented_json(body) + "\n", encoding="utf-8")
        os.replace(temporary, self.state_path)

    def append(self, role: str, content: str, **metadata: Any) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        event = normalize_json({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "role": role, "content": content, **metadata,
        })
        with self.transcript_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")
