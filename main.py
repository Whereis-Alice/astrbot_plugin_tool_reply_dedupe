import asyncio
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from hashlib import sha256
from typing import TYPE_CHECKING
from weakref import ReferenceType, ref

from astrbot.api import FunctionTool, logger
from astrbot.api.event import (
    AstrMessageEvent,
    MessageEventResult,
    ResultContentType,
    filter,
)
from astrbot.api.message_components import At, BaseMessageComponent, Plain, Reply
from astrbot.api.provider import LLMResponse
from astrbot.api.star import Context, Star

if TYPE_CHECKING:
    from mcp.types import CallToolResult


STATE_KEY = "astrbot_plugin_tool_reply_dedupe.state"
LOG_PREFIX = "[工具回复去重]"
SPLITTER = "astrbot_plugin_outputpro_split"
# AstrBot 4.30 records a receipt here only after a successful current-session
# send. Read the same evidence as RespondStage before any splitter emits text.
DIRECT_RECEIPTS = "_send_message_to_user_current_session_plain_texts"
DIRECT_TOOL = "send_message_to_user"


@dataclass
class ReplyCandidate:
    result: MessageEventResult
    text: str
    completed_tools: int
    task: ReferenceType[asyncio.Task]
    split_chain: list[BaseMessageComponent] | None = None
    split_source: str = ""
    cleared_by_tool: bool = False
    restored_tail: str = ""


@dataclass
class TurnState:
    run_context_id: int
    receipt_offset: int = 0
    direct_texts: set[str] = field(default_factory=set)
    completed_tools: int = 0
    last_tool: str = ""
    pending: ReplyCandidate | None = None
    sent: ReplyCandidate | None = None
    final_text: str = ""


def plain_body(
    chain: list[BaseMessageComponent], sender_id: str, *, split_packet: bool = False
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


DEFAULT_SIMILARITY_THRESHOLD = 0.85
MIN_SIMILARITY_THRESHOLD = 0.5
MIN_FUZZY_LENGTH = 8
PUNCTUATION_TO_STRIP = " \t\r\n.,，。!！?？;；:：、~～…·\"'“”‘’()（）[]【】"


def normalize_for_compare(text: str) -> str:
    """Normalize whitespace and common punctuation for same-turn duplicate checks."""
    return "".join(ch for ch in text if ch not in PUNCTUATION_TO_STRIP).lower()


def text_similarity(first: str, second: str) -> float:
    """Return exact 1.0 for identical normalized text, or SequenceMatcher ratio."""
    if first == second:
        return 1.0
    left = normalize_for_compare(first)
    right = normalize_for_compare(second)
    if not left or not right:
        return 0.0
    if left == right:
        return 1.0
    return SequenceMatcher(None, left, right).ratio()


def is_duplicate_text(first: str, second: str, threshold: float) -> tuple[bool, float]:
    """Check whether two replies in the same turn are exact or near-duplicate."""
    if first == second:
        return True, 1.0
    ratio = text_similarity(first, second)
    if threshold >= 1.0:
        return False, ratio
    left_len = len(normalize_for_compare(first))
    right_len = len(normalize_for_compare(second))
    if min(left_len, right_len) < MIN_FUZZY_LENGTH:
        return ratio >= 1.0, ratio
    return ratio >= threshold, ratio


def _parse_similarity_threshold(raw: object) -> float:
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return DEFAULT_SIMILARITY_THRESHOLD
    if value < MIN_SIMILARITY_THRESHOLD:
        return MIN_SIMILARITY_THRESHOLD
    if value > 1.0:
        return 1.0
    return value


class ToolReplyDedupe(Star):
    def __init__(self, context: Context, config: dict | None = None) -> None:
        super().__init__(context)
        settings = config if config is not None else {}
        self.enabled = settings.get("enabled", True)
        self.similarity_threshold = _parse_similarity_threshold(
            settings.get("similarity_threshold", DEFAULT_SIMILARITY_THRESHOLD)
        )
        self.debug_logging = settings.get("debug_logging", False)

    def _state(self, event: AstrMessageEvent) -> TurnState | None:
        state = event.get_extra(STATE_KEY)
        return state if self.enabled and isinstance(state, TurnState) else None

    def _diagnostic(self, event: AstrMessageEvent, detail: str) -> None:
        if self.debug_logging:
            logger.info(f"{LOG_PREFIX} 消息 {event.message_obj.message_id} · {detail}")

    def _match_direct_texts(
        self, direct_texts: set[str], text: str
    ) -> tuple[bool, float]:
        if text in direct_texts:
            return True, 1.0
        best_ratio = 0.0
        for sent in direct_texts:
            matched, ratio = is_duplicate_text(sent, text, self.similarity_threshold)
            if ratio > best_ratio:
                best_ratio = ratio
            if matched:
                return True, ratio
        return False, best_ratio

    @staticmethod
    def _receipts(event: AstrMessageEvent) -> list:
        receipts = event.get_extra(DIRECT_RECEIPTS)
        return receipts if isinstance(receipts, list) else []

    @staticmethod
    def _cancelled(event: AstrMessageEvent) -> bool:
        return bool(
            event.is_stopped()
            or event.get_extra("agent_user_aborted")
            or event.get_extra("agent_stop_requested")
        )

    def _keep_unsent_tail(
        self,
        event: AstrMessageEvent,
        candidate: ReplyCandidate,
        result: MessageEventResult,
    ) -> bool:
        """Use the normal final delivery for the missing tail, never initiate a retry."""
        tail = candidate.restored_tail
        if (
            not tail
            or candidate.task() is not asyncio.current_task()
            or self._cancelled(event)
            or candidate.result.is_stopped()
            or candidate.result.type is not None
            or candidate.result.result_content_type != ResultContentType.LLM_RESULT
            or plain_body(
                candidate.result.chain, event.get_sender_id(), split_packet=True
            )
            != tail
            or not is_split_tail(candidate.text, tail)
        ):
            return False
        # Preserve the new reply's quote and mention. Do not mutate any Plain
        # shared with agent history, or replay attachments from earlier hooks.
        for index, component in enumerate(result.chain):
            if isinstance(component, Plain) and component.text.strip():
                result.chain[index] = Plain(tail)
                logger.info(
                    f"{LOG_PREFIX} 消息 {event.message_obj.message_id} · 末段未确认"
                    f" · 最终回复仅补末段（{len(tail)} 字符）"
                    f" · 摘要 {sha256(candidate.text.encode('utf-8')).hexdigest()[:12]}"
                )
                return True
        return False

    @filter.on_agent_begin()
    async def on_agent_begin(
        self, event: AstrMessageEvent, run_context: object
    ) -> None:
        if self.enabled:
            event.set_extra(
                STATE_KEY,
                TurnState(id(run_context), receipt_offset=len(self._receipts(event))),
            )

    # Observe Core's clear_result before other tool hooks can await or replace it.
    @filter.on_llm_tool_respond(priority=1000)
    async def on_tool_respond(
        self,
        event: AstrMessageEvent,
        tool: FunctionTool,
        tool_args: dict | None,
        tool_result: "CallToolResult | None",
    ) -> None:
        state = self._state(event)
        if state is None:
            return
        if tool_result is None or getattr(tool_result, "isError", False):
            self._diagnostic(event, f"工具 {tool.name} 未返回成功结果")
            return
        state.completed_tools += 1
        state.last_tool = tool.name
        if tool.name == DIRECT_TOOL:
            receipts = self._receipts(event)
            for body in receipts[state.receipt_offset :]:
                if isinstance(body, str) and body.strip():
                    state.direct_texts.add(body.strip())
            state.receipt_offset = max(state.receipt_offset, len(receipts))
        pending = state.pending
        if (
            pending is not None
            and pending.split_chain is not None
            and event.get_result() is None
            and pending.task() is not None
            and pending.task() is not asyncio.current_task()
        ):
            # MainAgentHooks cleared the shared result while another task was
            # sending segments. Do not expose the full reply to parallel tools.
            pending.cleared_by_tool = True
            self._diagnostic(event, "分段期间工具回调清空了共享结果 · 等待核验末段")
        self._diagnostic(
            event, f"工具 {tool.name} 已完成 · 本轮已完成 {state.completed_tools} 次"
        )

    @filter.on_agent_done()
    async def on_agent_done(
        self, event: AstrMessageEvent, run_context: object, response: LLMResponse | None
    ) -> None:
        state = self._state(event)
        if (
            state is None
            or state.run_context_id != id(run_context)
            or not state.completed_tools
        ):
            return
        if (
            getattr(run_context, "run_end_reason", None) != "completed"
            or response is None
            or response.role != "assistant"
            or response.tools_call_name
        ):
            self._diagnostic(event, "Agent 没有正常完成的最终助手回复")
            return
        if response.result_chain:
            state.final_text = plain_body(
                response.result_chain.chain, event.get_sender_id()
            )
        else:
            state.final_text = (response.completion_text or "").strip()
        if not state.final_text:
            self._diagnostic(event, "最终回复包含非文字内容或正文为空 · 保留")

    @filter.on_decorating_result(priority=1000)
    async def before_send(self, event: AstrMessageEvent) -> None:
        state = self._state(event)
        result = event.get_result()
        if (
            state is None
            or result is None
            or result.result_content_type != ResultContentType.LLM_RESULT
            or result.type is not None
        ):
            return

        text = plain_body(result.chain, event.get_sender_id())
        previous = state.sent
        unconfirmed = state.pending
        state.sent = None
        state.pending = None
        if state.final_text:
            # Evaluate the final reply once, using the completion count from before
            # the earlier reply entered decoration (delivery may finish later).
            final, state.final_text = state.final_text, ""
            if text != final:
                self._diagnostic(event, "最终消息含其他组件或已改写 · 保留")
                return
            direct_match, direct_ratio = self._match_direct_texts(
                state.direct_texts, text
            )
            if direct_match:
                reason = (
                    "工具已直发当前会话"
                    if direct_ratio >= 1.0
                    else f"工具已直发当前会话（相似度 {direct_ratio:.2f}）"
                )
                tool_name = DIRECT_TOOL
            elif previous is None:
                if unconfirmed is not None:
                    unconfirmed_match, _ = is_duplicate_text(
                        unconfirmed.text, text, self.similarity_threshold
                    )
                    if unconfirmed_match and self._keep_unsent_tail(
                        event, unconfirmed, result
                    ):
                        return
                    self._diagnostic(event, "前一条候选未收到发送确认 · 放行最终回复")
                else:
                    self._diagnostic(event, "本轮无先前候选 · 正常发送最终回复")
                return
            elif previous.completed_tools == state.completed_tools:
                self._diagnostic(event, "两条正文之间没有新的工具完成记录 · 保留")
                return
            else:
                matched, ratio = is_duplicate_text(
                    previous.text, text, self.similarity_threshold
                )
                if not matched:
                    self._diagnostic(
                        event,
                        f"最终正文有变化（相似度 {ratio:.2f} < 阈值 {self.similarity_threshold:.2f}） · 保留",
                    )
                    return
                reason = (
                    "候选发送已确认"
                    if ratio >= 1.0
                    else f"候选发送已确认（近似重复，相似度 {ratio:.2f}）"
                )
                tool_name = state.last_tool
            result.chain.clear()
            fingerprint = sha256(text.encode("utf-8")).hexdigest()[:12]
            logger.info(
                f"{LOG_PREFIX} 消息 {event.message_obj.message_id} · 工具 {tool_name}"
                f" · {reason} · 已跳过重复的最终回复（{len(text)} 字符） · 摘要 {fingerprint}"
            )
            return
        if text and (task := asyncio.current_task()) is not None:
            state.pending = ReplyCandidate(
                result, text, state.completed_tools, ref(task)
            )
            if state.completed_tools:
                fingerprint = sha256(text.encode("utf-8")).hexdigest()[:12]
                self._diagnostic(
                    event,
                    f"待发送候选 · {len(text)} 字符 · 摘要 {fingerprint}"
                    f" · 已完成工具 {state.completed_tools} 次",
                )

    # OutputProSplit runs at priority 15. It sends all but the last segment
    # directly and mutates the original chain in place. Bracket just that step.
    @filter.on_decorating_result(priority=16)
    async def before_split(self, event: AstrMessageEvent) -> None:
        state = self._state(event)
        candidate = state.pending if state else None
        if (
            candidate is None
            or candidate.task() is not asyncio.current_task()
            or event.get_result() is not candidate.result
        ):
            return
        source = plain_body(
            candidate.result.chain, event.get_sender_id(), split_packet=True
        )
        if source:
            candidate.split_chain = candidate.result.chain
            candidate.split_source = source

    @filter.on_decorating_result(priority=14)
    async def after_split(self, event: AstrMessageEvent) -> None:
        state = self._state(event)
        candidate = state.pending if state else None
        if candidate is None or candidate.task() is not asyncio.current_task():
            return
        chain, candidate.split_chain = candidate.split_chain, None
        source, candidate.split_source = candidate.split_source, ""
        if not candidate.cleared_by_tool or chain is None:
            return
        candidate.cleared_by_tool = False
        result = candidate.result
        if event.get_result() is not None or self._cancelled(event):
            self._diagnostic(event, "结果已替换或事件已停止 · 不恢复末段")
            return
        lookup = getattr(self.context, "get_registered_star", None)
        splitter = lookup(SPLITTER) if lookup else None
        allowed = getattr(event, "plugins_name", None)
        if (
            not splitter
            or not getattr(splitter, "activated", False)
            or (allowed is not None and allowed != ["*"] and SPLITTER not in allowed)
            or result.chain is not chain
            or result.result_content_type != ResultContentType.LLM_RESULT
            or result.type is not None
            or result.is_stopped()
        ):
            self._diagnostic(event, "分段插件未启用或候选已改变 · 不恢复末段")
            return
        tail = plain_body(chain, event.get_sender_id(), split_packet=True)
        if not is_split_tail(source, tail):
            self._diagnostic(event, "无法确认剩余内容是原回复末段 · 保留最终回复")
            return
        # Rejoin the normal send pipeline. Only a successful after_send can
        # confirm this candidate. Never send here or manufacture an acknowledgement.
        candidate.restored_tail = tail
        event.set_result(result)
        logger.info(
            f"{LOG_PREFIX} 消息 {event.message_obj.message_id} · 工具 {state.last_tool}"
            f" · 已恢复待发末段（{len(tail)} 字符） · 等待发送确认"
            f" · 摘要 {sha256(candidate.text.encode('utf-8')).hexdigest()[:12]}"
        )

    @filter.after_message_sent(priority=1000)
    async def after_send(self, event: AstrMessageEvent) -> None:
        state = self._state(event)
        if state is None or state.pending is None:
            return
        candidate = state.pending
        if candidate.task() is not asyncio.current_task():
            self._diagnostic(event, "发送完成回调来自其他任务 · 保留待确认候选")
            return
        result = event.get_result()
        if result is not None and result is not candidate.result:
            self._diagnostic(event, "发送完成回调对应其他结果 · 保留待确认候选")
            return
        # Tools execute alongside output delivery. MainAgentHooks.on_tool_end
        # clears the shared result while RespondStage still holds its local copy.
        # The successful send callback on this pipeline task confirms that copy.
        state.pending = None
        state.sent = candidate
        if state.completed_tools:
            fingerprint = sha256(candidate.text.encode("utf-8")).hexdigest()[:12]
            self._diagnostic(
                event,
                f"AstrBot 已确认候选回复发送（原始正文 {len(candidate.text)} 字符）"
                f" · 摘要 {fingerprint}"
                + (" · 工具回调已清空共享结果" if result is None else ""),
            )
