from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Content:
    """Unified content carrier with optional images.

    ``text``   — the plain-text payload (may be empty string).
    ``images`` — base64-encoded PNG strings (no data-URI prefix).
    """

    text: str = ""
    images: list[str] = field(default_factory=list)
