from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from typing import Any

import requests

logger = logging.getLogger(__name__)


class EverMindMemory:
    """Client for the EverMemOS memory API.

    Wraps the EverMemOS REST API to provide long-term memory for agents.
    Run the EverMemOS server first (default: http://localhost:1995).

    Example::

        memory = EverMindMemory(user_id="alice")
        agent = Agent(llm=..., tools=[...], memory=memory)
        agent.run("Fix the bug in auth.py")
    """

    def __init__(
        self,
        user_id: str,
        base_url: str = "http://localhost:1995/api/v1",
        api_key: str | None = None,
        retrieve_method: str = "hybrid",
        top_k: int = 5,
    ):
        self.user_id = user_id
        self.base_url = base_url.rstrip("/")
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.retrieve_method = retrieve_method
        self.top_k = top_k

    def store(self, content: str, role: str = "user") -> None:
        """Store a single message into EverMind memory.

        Args:
            content: The message text to store.
            role: Either "user" or "assistant".
        """
        payload = {
            "message_id": str(uuid.uuid4()),
            "create_time": datetime.now(timezone.utc).isoformat(),
            "sender": self.user_id,
            "content": content,
            "role": role,
        }
        try:
            resp = requests.post(
                f"{self.base_url}/memories", json=payload, headers=self._headers, timeout=10
            )
            resp.raise_for_status()
            logger.debug("Stored memory (role=%s, chars=%d)", role, len(content))
        except requests.RequestException as exc:
            logger.warning("EverMind store failed: %s", exc)

    def search(self, query: str) -> list[dict[str, Any]]:
        """Search EverMind memory for entries relevant to *query*.

        Args:
            query: Natural-language search query.

        Returns:
            List of memory objects returned by the API. Each dict contains at
            least a ``content`` or ``text`` field with the memory text.
        """
        payload = {
            "query": query,
            "user_id": self.user_id,
            "retrieve_method": self.retrieve_method,
            "top_k": self.top_k,
            "memory_types": ["episodic_memory"],
        }
        try:
            resp = requests.get(
                f"{self.base_url}/memories/search", json=payload, headers=self._headers, timeout=10
            )
            resp.raise_for_status()
            result = resp.json().get("result", {})
            memories: list[dict[str, Any]] = result.get("memories", [])
            logger.debug("Retrieved %d memories for: %s", len(memories), query)
            return memories
        except requests.RequestException as exc:
            logger.warning("EverMind search failed: %s", exc)
            return []

    def format_context(self, memories: list[dict[str, Any]]) -> str:
        """Format a list of memory objects into a readable context block.

        Args:
            memories: List returned by :meth:`search`.

        Returns:
            A multi-line string suitable for injecting into a system prompt,
            or an empty string if *memories* is empty.
        """
        if not memories:
            return ""
        lines = ["[Relevant memories from past interactions:]"]
        for m in memories:
            content = m.get("content") or m.get("text") or str(m)
            lines.append(f"- {content}")
        return "\n".join(lines)
