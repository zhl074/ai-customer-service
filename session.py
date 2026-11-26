"""会话管理：多轮对话记忆 + 转人工工单"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import config


@dataclass
class Message:
    role: str          # user / assistant
    content: str
    ts: float = field(default_factory=time.time)


@dataclass
class Session:
    session_id: str
    messages: List[Message] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    handoff: bool = False
    handoff_reason: str = ""

    def add(self, role: str, content: str) -> None:
        self.messages.append(Message(role=role, content=content))

    def history(self, max_turns: int) -> List[dict]:
        """
        返回最近 N 轮的对话，转成 OpenAI messages 格式。
        一轮 = user + assistant，所以取最后 max_turns*2 条。
        """
        if max_turns <= 0:
            return []
        recent = self.messages[-max_turns * 2:]
        return [{"role": m.role, "content": m.content} for m in recent]

    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "message_count": len(self.messages),
            "handoff": self.handoff,
            "handoff_reason": self.handoff_reason,
            "created_at": self.created_at,
        }


class SessionStore:
    """线程安全的内存会话存储（生产环境应换成 Redis）"""

    def __init__(self) -> None:
        self._sessions: Dict[str, Session] = {}
        self._lock = threading.Lock()
        self._handoff_tickets: List[dict] = []

    def create(self) -> Session:
        sid = uuid.uuid4().hex[:12]
        with self._lock:
            s = Session(session_id=sid)
            self._sessions[sid] = s
        return s

    def get_or_create(self, session_id: Optional[str]) -> Session:
        if not session_id:
            return self.create()
        with self._lock:
            s = self._sessions.get(session_id)
            if s is None:
                s = Session(session_id=session_id)
                self._sessions[session_id] = s
        return s

    def reset(self, session_id: str) -> bool:
        with self._lock:
            if session_id in self._sessions:
                del self._sessions[session_id]
                return True
        return False

    def mark_handoff(self, session: Session, reason: str) -> dict:
        session.handoff = True
        session.handoff_reason = reason
        ticket = {
            "ticket_id": "T" + uuid.uuid4().hex[:8].upper(),
            "session_id": session.session_id,
            "reason": reason,
            "created_at": time.time(),
            "history": session.history(config.MAX_HISTORY_TURNS),
        }
        with self._lock:
            self._handoff_tickets.append(ticket)
        return ticket

    def tickets(self) -> List[dict]:
        with self._lock:
            return list(self._handoff_tickets)

    def stats(self) -> dict:
        with self._lock:
            return {
                "sessions": len(self._sessions),
                "handoff_tickets": len(self._handoff_tickets),
            }


store = SessionStore()


def needs_handoff(text: str) -> Optional[str]:
    """命中关键词就返回转人工原因，否则返回 None"""
    for kw in config.HANDOFF_KEYWORDS:
        if kw in text:
            return f"用户主动要求转人工（关键词：{kw}）"
    return None