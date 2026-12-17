from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from swedive.data.content import Content


class Tool(ABC):
    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema

    @abstractmethod
    def execute(self, **kwargs: Any) -> Content:
        """Execute the tool and return a Content object."""
        ...

    def to_schema(self) -> dict[str, Any]:
        """Return the tool definition in OpenAI-compatible function schema format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }
