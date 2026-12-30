"""Turn a question into the text that is embedded."""
from __future__ import annotations

import re

_COMMAND = re.compile(
    r"^\s*(?:please\s+)?(?:find|show|locate|get|retrieve|identify)(?:\s+(?:me|us))?\s+", re.I)
# "following" is left out: "a man following a cyclist" is an action, not an order.
_ORDER = r"(?:(?:just|right|soon|shortly|immediately)\s+)?(after|before|once|until|prior to)"
_LEADING_CLAUSE = re.compile(rf"^{_ORDER}\s([^,]+),\s*(?:then\s+)?(.+)$", re.I | re.S)
_TRAILING_CLAUSE = re.compile(rf"^(.+?)[\s,]+{_ORDER}\s(.+)$", re.I | re.S)
_NO_CONTENT = re.compile(r"^(?:the\s+|a\s+)?(?:moment|time|scene|frame|point|part|what happens)s?$", re.I)


def drop_command(text: str) -> str:
    """Remove a leading "Find ..." or "Show me ...", which image captions never contain."""
    return _COMMAND.sub("", text).strip() or text.strip()


def split_order(text: str) -> tuple[str, str, str] | None:
    """(requested event, "after" or "before", other event), or None if the text orders nothing.

    "a pedestrian after the bus is gone" -> ("a pedestrian", "after", "the bus is gone")
    """
    if match := _LEADING_CLAUSE.match(text.strip()):
        order, other, event = match.groups()
    elif match := _TRAILING_CLAUSE.match(text.strip()):
        event, order, other = match.groups()
    else:
        return None
    event = event.strip(" ,")
    if _NO_CONTENT.match(drop_command(event)):
        return None  # "the moment before the door opens" asks for nothing but the door
    return event, "after" if order.lower() in ("after", "once") else "before", other.strip(" .,?!")


def main_event(text: str) -> str:
    """The requested event alone. An image embedding has no notion of "gone", so naming the bus
    in "a pedestrian after the bus is gone" would pull the search towards frames that show it.
    """
    parts = split_order(text)
    return parts[0] if parts else text.strip()
