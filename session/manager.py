"""
session/manager.py — Session Manager for MedLex.

Manages per-user symptom accumulation and conversation history
using Flask's server-side session.
"""

from __future__ import annotations

import time
import logging
from dataclasses import dataclass, field, asdict
from typing import Optional

from flask import session

from config import SESSION_TTL

logger = logging.getLogger(__name__)


@dataclass
class Message:
    role: str          # "user" | "ai"
    content: str
    timestamp: float = field(default_factory=time.time)


class SessionManager:
    """Wraps Flask session to manage symptom accumulation and chat history."""

    # ── Keys ──────────────────────────────────────────────────────────────────
    _KEY_SYMPTOMS     = "accumulated_symptoms"
    _KEY_MESSAGES     = "messages"
    _KEY_CREATED      = "created_at"
    _KEY_ACTIVE       = "last_active"
    _KEY_TURN         = "turn_count"
    _KEY_PREV_SYM_CNT = "prev_symptom_count"
    _KEY_FOLLOWUP_CNT = "followup_turn_count"

    # ── Initialise session if needed ──────────────────────────────────────────

    def _init(self) -> None:
        now = time.time()
        if self._KEY_CREATED not in session:
            session[self._KEY_CREATED] = now
        if self._KEY_ACTIVE not in session:
            session[self._KEY_ACTIVE] = now
        if self._KEY_SYMPTOMS not in session:
            session[self._KEY_SYMPTOMS] = []
        if self._KEY_MESSAGES not in session:
            session[self._KEY_MESSAGES] = []
        if self._KEY_TURN not in session:
            session[self._KEY_TURN] = 0
        if self._KEY_PREV_SYM_CNT not in session:
            session[self._KEY_PREV_SYM_CNT] = 0
        if self._KEY_FOLLOWUP_CNT not in session:
            session[self._KEY_FOLLOWUP_CNT] = 0

    # ── Public API ────────────────────────────────────────────────────────────

    def accumulate(self, new_symptoms: list) -> list:
        """
        Union new_symptoms into the session's accumulated symptom list.
        Tracks previous symptom count before update for response_mode logic.
        Returns the updated accumulated list.
        """
        self._init()
        if self.is_expired():
            self.reset()
            self._init()

        # Save count before adding new symptoms
        session[self._KEY_PREV_SYM_CNT] = len(session[self._KEY_SYMPTOMS])

        existing_names = {s["symptom"] for s in session[self._KEY_SYMPTOMS]}
        for sym in new_symptoms:
            name = sym.symptom if hasattr(sym, "symptom") else str(sym)
            if name not in existing_names:
                session[self._KEY_SYMPTOMS].append({
                    "symptom": name,
                    "weight": getattr(sym, "weight", 3),
                    "match_type": getattr(sym, "match_type", "exact"),
                    "negated": getattr(sym, "negated", False),
                })
                existing_names.add(name)

        # Increment turn counter
        session[self._KEY_TURN] = session.get(self._KEY_TURN, 0) + 1
        session[self._KEY_ACTIVE] = time.time()
        session.modified = True
        return session[self._KEY_SYMPTOMS]

    def get_accumulated_symptoms(self) -> list[dict]:
        self._init()
        return session.get(self._KEY_SYMPTOMS, [])

    def add_message(self, role: str, content: str) -> None:
        self._init()
        session[self._KEY_MESSAGES].append({
            "role": role,
            "content": content,
            "timestamp": time.time(),
        })
        session[self._KEY_ACTIVE] = time.time()
        session.modified = True

    def get_history(self) -> list[dict]:
        self._init()
        return session.get(self._KEY_MESSAGES, [])

    def reset(self) -> None:
        session.pop(self._KEY_SYMPTOMS, None)
        session.pop(self._KEY_MESSAGES, None)
        session.pop(self._KEY_CREATED, None)
        session.pop(self._KEY_ACTIVE, None)
        session.modified = True

    def is_expired(self) -> bool:
        last_active = session.get(self._KEY_ACTIVE)
        if last_active is None:
            return False
        return (time.time() - last_active) > SESSION_TTL

    def symptom_count(self) -> int:
        return len(session.get(self._KEY_SYMPTOMS, []))

    def turn_count(self) -> int:
        self._init()
        return session.get(self._KEY_TURN, 0)

    def get_prev_symptom_count(self) -> int:
        self._init()
        return session.get(self._KEY_PREV_SYM_CNT, 0)

    def get_followup_turn_count(self) -> int:
        self._init()
        return session.get(self._KEY_FOLLOWUP_CNT, 0)

    def increment_followup_turns(self) -> None:
        self._init()
        session[self._KEY_FOLLOWUP_CNT] = session.get(self._KEY_FOLLOWUP_CNT, 0) + 1
        session.modified = True
