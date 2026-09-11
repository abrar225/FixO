"""
FixO Ambient Proactivity (Phase 3.5).

JARVIS doesn't wait to be spoken to. Background events (builds finishing,
plans failing, meetings approaching) queue as single dry-butler lines,
rate-limited so FixO never becomes a nag:

  - max 1 proactive message per MIN_GAP_S (default 15 min)
  - never while sleeping, playing speech, or with no client connected
  - deduped by key (a re-firing event replaces its pending predecessor)

This module is pure state + policy; the server owns delivery (it has the
WebSocket and the TTS engine).
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Optional

MIN_GAP_S = float(os.getenv("FIXO_PROACTIVE_GAP_S", "900"))
MAX_PENDING = int(os.getenv("FIXO_PROACTIVE_MAX", "5"))


@dataclass
class ProactiveItem:
    key: str
    text: str
    card: Optional[dict] = None
    queued_at: float = field(default_factory=time.time)
    priority: int = 0  # higher first
    expires_at: Optional[float] = None  # Phase 4.2: stale briefings never deliver


@dataclass
class Watch:
    """A user-requested watch on a project/build (Phase 4.2)."""
    key: str
    label: str
    created_at: float = field(default_factory=time.time)


class ProactiveQueue:
    def __init__(self, min_gap_s: float = MIN_GAP_S, max_pending: int = MAX_PENDING):
        self.min_gap_s = min_gap_s
        self.max_pending = max_pending
        self._items: list[ProactiveItem] = []
        self._last_delivered = 0.0

    def push(self, key: str, text: str, card: Optional[dict] = None, priority: int = 0,
             ttl_s: Optional[float] = None) -> bool:
        """Queue an event. Replaces any pending item with the same key."""
        if not text:
            return False
        self._items = [i for i in self._items if i.key != key]
        if len(self._items) >= self.max_pending:
            # drop lowest priority, oldest first
            self._items.sort(key=lambda i: (-i.priority, i.queued_at))
            self._items.pop()
        self._items.append(ProactiveItem(
            key=key, text=text, card=card, priority=priority,
            expires_at=(time.time() + ttl_s) if ttl_s else None))
        return True

    def _prune_expired(self, now: float) -> None:
        self._items = [i for i in self._items
                       if i.expires_at is None or i.expires_at > now]

    def due(self, now: float) -> Optional[ProactiveItem]:
        """Next deliverable item, or None if rate-limited/empty/expired."""
        self._prune_expired(now)
        if not self._items:
            return None
        if now - self._last_delivered < self.min_gap_s:
            return None
        self._items.sort(key=lambda i: (-i.priority, i.queued_at))
        return self._items[0]

    def pop_due(self, now: float) -> Optional[ProactiveItem]:
        item = self.due(now)
        if item:
            self._items.remove(item)
            self._last_delivered = now
        return item

    def pending(self) -> list[str]:
        return [i.key for i in self._items]

    def note_delivered(self, now: float) -> None:
        self._last_delivered = now

    def clear(self) -> None:
        self._items.clear()


queue = ProactiveQueue()

# Delivery gate — updated by the voice handler / connection lifecycle.
gate = {"sleeping": False, "playing": False, "connected": False}

# Watch registry — user-asked "watch X" monitors (Phase 4.2). In-memory by
# design (watches die with the server, like the voice session itself).
_watches: dict[str, Watch] = {}


def watch(key: str, label: str) -> None:
    _watches[key.lower()] = Watch(key=key.lower(), label=label)


def unwatch(key: str) -> bool:
    return _watches.pop(key.lower(), None) is not None


def watched() -> list[str]:
    return [w.label for w in _watches.values()]


def match_watch(project_name: str) -> Optional[Watch]:
    """Find a watch whose key appears in (or contains) the project name."""
    pname = (project_name or "").lower()
    for key, w in _watches.items():
        if key and (key in pname or pname in key):
            return w
    return None


def blocked() -> bool:
    return gate["sleeping"] or gate["playing"] or not gate["connected"]


def stats() -> dict:
    return {"pending": len(queue._items),
            "since_last_delivery_s": round(time.time() - queue._last_delivered, 1)
            if queue._last_delivered else None}
