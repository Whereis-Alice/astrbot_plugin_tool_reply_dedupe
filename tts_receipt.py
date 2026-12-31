"""Verify the text-only transformations made by Genie TTS before sending."""

from __future__ import annotations

import re
from inspect import iscoroutinefunction
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from astrbot.api.event import AstrMessageEvent
    from astrbot.api.star import Context

GENIE = "astrbot_plugin_genie_tts_llm"
_EMOTION = re.compile(r"\[emotion=[^\[\]\r\n]{1,64}\]")
_PAUSE = re.compile(r"\[pause\s*=\s*\d+\s*(?:ms)?\]", re.IGNORECASE)
_MAX_PACKET = 4096


def _translation_enabled(instance: object) -> bool:
    # The mode depends on Genie's current workflow and legacy settings. Only
    # query its synchronous local config predicate, never a translation API.
    enabled = getattr(instance, "_should_inject_llm_translation_tags", None)
    if not callable(enabled) or iscoroutinefunction(enabled):
        return False
    try:
        return enabled() is True
    except Exception:  # noqa: BLE001 - an optional plugin must not break delivery
        return False


def genie_packet(context: Context, event: AstrMessageEvent, packet: str) -> str | None:
    """Predict one packet only. Never strip tags from an already sent head."""
    if (
        not packet
        or len(packet) > _MAX_PACKET
        or ("[" not in packet and not packet.endswith(("$", "＄")))
        or "\x60" in packet
        or "~~~" in packet
    ):
        return None
    allowed = getattr(event, "plugins_name", None)
    if allowed is not None and allowed != ["*"] and GENIE not in allowed:
        return None
    lookup = getattr(context, "get_registered_star", None)
    plugin = lookup(GENIE) if lookup else None
    if not getattr(plugin, "activated", False):
        return None

    # Mirror Genie's order, accepting only unambiguous internal markers.
    parts = _EMOTION.split(packet)
    changed = len(parts) > 1
    body = " ".join(part.strip() for part in parts) if changed else packet
    body = body.strip()
    if body.endswith(("$", "＄")) and _translation_enabled(
        getattr(plugin, "star_cls", None)
    ):
        marker = body[-1]
        if body.count("$") + body.count("＄") != 2 or body.count(marker) != 2:
            return None
        prefix, translation = body[:-1].split(marker)
        # Do not interpret prices, single variables or formulas as speech.
        if not re.search(r"[^\W\d_]{2}", translation) or any(
            mark in translation for mark in ("=", "+", "^", "\\", "*")
        ):
            return None
        body = prefix.rstrip()
        changed = True
    body, pauses = _PAUSE.subn(" ", body)
    if not changed and not pauses:
        return None
    body = re.sub(r"[ \t]+", " ", body)
    return re.sub(r"\n{3,}", "\n\n", body).strip() or None
