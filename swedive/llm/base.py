from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod

from swedive.data.message import AnyMessage, AssistantMessage
from swedive.tools.base import Tool

logger = logging.getLogger(__name__)


class LLMClient(ABC):
    def __init__(self, max_retries: int = 3, retry_delay: float = 3.0):
        self.max_retries = max_retries
        self.retry_delay = retry_delay

    def chat(self, messages: list[AnyMessage], tools: list[Tool]) -> AssistantMessage:
        """Call the LLM with retry and exponential backoff."""
        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                return self._do_chat(messages, tools)
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt < self.max_retries - 1:
                    delay = self.retry_delay * (2**attempt)
                    logger.warning(
                        "LLM call failed (attempt %d/%d): %s. Retrying in %.1fs...",
                        attempt + 1,
                        self.max_retries,
                        exc,
                        delay,
                    )
                    time.sleep(delay)
        raise RuntimeError(f"LLM call failed after {self.max_retries} attempts") from last_exc

    @abstractmethod
    def _convert_messages(self, messages: list[AnyMessage]) -> tuple[list[dict], str | None]:
        """Convert internal messages to provider wire format.

        Returns:
            A tuple of ``(api_messages, system_prompt)``.  ``system_prompt`` is
            ``None`` when the provider embeds the system turn inside the message
            list (OpenAI) rather than as a separate parameter (Anthropic).
        """
        ...

    @abstractmethod
    def _do_chat(self, messages: list[AnyMessage], tools: list[Tool]) -> AssistantMessage:
        """Perform a single LLM API call. Subclasses implement this."""
        ...
