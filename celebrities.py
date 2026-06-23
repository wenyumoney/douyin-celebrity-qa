"""Celebrity registry — auto-discovers persona directories, provides topic slug utility.

Imports from this module:
    CELEBRITIES: list[str] — discovered celebrity slugs (default: trump, obama, musk, freeman, biden)
    MODERATOR: str — the celebrity who moderates (default: freeman)
    topic_slug(topic: str) -> str — sanitize a topic string into a filesystem-safe slug
"""

import hashlib
import os
import re

# Default celebrity set shipped with the repo.
_DEFAULT = ["trump", "obama", "musk", "freeman", "biden"]
MODERATOR = os.environ.get("DOUYIN_MODERATOR", "freeman")

_CELEBRITIES_DIR = os.path.join(os.path.dirname(__file__), "celebrities")


def _discover_celebrities() -> list[str]:
    """Scan celebrities/ for directories containing persona.md. Fall back to default list."""
    if not os.path.isdir(_CELEBRITIES_DIR):
        return list(_DEFAULT)
    discovered = sorted(
        name
        for name in os.listdir(_CELEBRITIES_DIR)
        if os.path.isdir(os.path.join(_CELEBRITIES_DIR, name))
        and os.path.isfile(os.path.join(_CELEBRITIES_DIR, name, "persona.md"))
    )
    return discovered if discovered else list(_DEFAULT)


CELEBRITIES: list[str] = _discover_celebrities()


def topic_slug(topic: str) -> str:
    """Sanitize a topic string into a lowercase, hyphen-separated slug (max 64 chars).

    Falls back to an MD5-based hex string when the topic contains no ASCII
    alphanumeric characters (e.g. pure Chinese / emoji).
    """
    cleaned = re.sub(r"[^a-z0-9]+", "-", topic.lower().strip()).strip("-")[:64]
    if not cleaned:
        cleaned = f"topic-{hashlib.md5(topic.encode()).hexdigest()[:12]}"
    return cleaned
