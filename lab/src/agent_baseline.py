from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import answer_from_facts, estimate_tokens, history_facts
from model_provider import build_chat_model, message_text


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Keep conversation history in memory for each user and thread."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self.thread_sessions: dict[str, set[str]] = {}
        self.langchain_agent = None
        if self.config.live_mode and not force_offline:
            self.langchain_agent = self._maybe_build_langchain_agent()

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        key = json.dumps([user_id, thread_id])
        if self.langchain_agent is None:
            result = self._reply_offline(key, message)
        else:
            session = self.sessions.setdefault(key, SessionState())
            messages = [(item["role"], item["content"]) for item in session.messages]
            messages.append(("user", message))
            answer = message_text(self.langchain_agent.invoke(messages))
            self._record_turn(session, message, answer)
            result = {"response": answer}
        self.thread_sessions.setdefault(thread_id, set()).add(key)
        return result

    def token_usage(self, thread_id: str) -> int:
        return sum(self.sessions[key].token_usage for key in self.thread_sessions.get(thread_id, ()))

    def prompt_token_usage(self, thread_id: str) -> int:
        return sum(
            self.sessions[key].prompt_tokens_processed for key in self.thread_sessions.get(thread_id, ())
        )

    def compaction_count(self, thread_id: str) -> int:
        return 0

    def memory_file_size(self, user_id: str) -> int:
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())
        context = [*session.messages, {"role": "user", "content": message}]
        answer = answer_from_facts(message, history_facts(context))
        self._record_turn(session, message, answer)
        return {"response": answer}

    def _record_turn(self, session: SessionState, message: str, answer: str) -> None:
        session.messages.append({"role": "user", "content": message})
        prompt_tokens = sum(estimate_tokens(item["content"]) for item in session.messages)
        session.messages.append({"role": "assistant", "content": answer})
        session.token_usage += estimate_tokens(message) + estimate_tokens(answer)
        session.prompt_tokens_processed += prompt_tokens

    def _maybe_build_langchain_agent(self):
        return build_chat_model(self.config.model)
