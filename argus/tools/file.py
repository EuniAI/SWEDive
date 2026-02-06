from __future__ import annotations

import os

from argus.tools.base import Tool


class FileReadTool(Tool):
    name = "file_read"
    description = "Read the contents of a file."
    parameters = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "The path to the file to read.",
            },
        },
        "required": ["path"],
    }

    def execute(self, *, path: str) -> str:
        try:
            with open(path) as f:
                return f.read()
        except FileNotFoundError:
            return f"[error: file not found: {path}]"
        except PermissionError:
            return f"[error: permission denied: {path}]"


class FileWriteTool(Tool):
    name = "file_write"
    description = "Write content to a file. Creates parent directories if needed."
    parameters = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "The path to the file to write.",
            },
            "content": {
                "type": "string",
                "description": "The content to write to the file.",
            },
        },
        "required": ["path", "content"],
    }

    def execute(self, *, path: str, content: str) -> str:
        try:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            with open(path, "w") as f:
                f.write(content)
            return f"[wrote {len(content)} bytes to {path}]"
        except PermissionError:
            return f"[error: permission denied: {path}]"
