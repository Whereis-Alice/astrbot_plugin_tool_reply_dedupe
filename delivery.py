"""Per-event delivery state and safe operations on AstrBot message chains."""

import asyncio
from dataclasses import dataclass, field
from typing import Literal
from weakref import ReferenceType

from astrbot.api.event import MessageEventResult
from astrbot.api.message_components import At, BaseMessageComponent, Image, Plain, Reply

if __package__:
    from .reply_match import SplitProof
else:
    from reply_match import SplitProof


ToolOutcome = Literal["success", "error"]


@dataclass
class ReplyCandidate:
    result: MessageEventResult
    text: str
    completed_tools: int
    task: ReferenceType[asyncio.Task]
    split_chain: list[BaseMessageComponent] | None = None
    split_source: str = ""
    attached_image: bool = False
    interrupted_by: ToolOutcome | None = None
    expected_packet: str = ""
    unconfirmed_tail: str = ""
    split: SplitProof | None = None


@dataclass(frozen=True)
class SentReply:
    # The tool history retains the original narration, even when a later
    # decorator removes directives from the packet delivered to the user.
    text: str
    visible_text: str
    completed_tools: int
    split: SplitProof | None


@dataclass
class TurnState:
    run_context_id: int
    message_offset: int = 0
    receipt_offset: int = 0
    direct_texts: set[str] = field(default_factory=set)
    completed_tools: int = 0
    last_tool: str = ""
    last_outcome: ToolOutcome | None = None
    pending: ReplyCandidate | None = None
    sent: SentReply | None = None
    presented: int = 0
    narrations: tuple[str, ...] = ()
    final_text: str = ""


def plain_body(
    chain: list[BaseMessageComponent],
    sender_id: str,
    *,
    split_packet: bool = False,
    allow_image: bool = False,
) -> str:
    """Only the splitter's remaining packet may contain multiple Plain tokens."""
    parts = []
    for part in chain:
        if isinstance(part, Plain):
            if not split_packet and not part.text.strip():
                continue
            if parts and not split_packet:
                return ""
            parts.append(part.text)
        elif allow_image and isinstance(part, Image):
            # A skin may attach a picture to the original text. Never ignore
            # media when deciding whether to suppress or rewrite the final.
            continue
        elif not (
            isinstance(part, Reply)
            or isinstance(part, At)
            and str(part.qq) == sender_id
        ):
            return ""
    return "".join(parts).strip()


def is_split_tail(source: str, tail: str) -> bool:
    # Only for checking a remaining packet, never for comparing two replies.
    # Splitters trim boundary whitespace and sentence punctuation.
    def key(text: str) -> str:
        return "".join(text.split()).rstrip(".,，。;；:：、")

    whole, suffix = key(source), key(tail)
    return bool(suffix and len(suffix) < len(whole) and whole.endswith(suffix))


def same_sentence(source: str, packet: str) -> bool:
    """Permit only a splitter removing final sentence punctuation."""
    return bool(packet) and (
        packet == source or packet == source.rstrip(".,，。;；:：、")
    )


def replace_body(result: MessageEventResult, text: str) -> None:
    """Retain quotes/mentions without changing a list or Plain held by the runner."""
    result.chain = [
        Plain(text) if isinstance(part, Plain) and part.text.strip() else part
        for part in result.chain
    ]
