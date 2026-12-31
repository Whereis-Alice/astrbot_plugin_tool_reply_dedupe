import asyncio
import math
from hashlib import sha256
from typing import TYPE_CHECKING
from weakref import ref

from astrbot.api import FunctionTool, logger
from astrbot.api.event import (
    AstrMessageEvent,
    MessageEventResult,
    ResultContentType,
    filter,
)
from astrbot.api.message_components import Image
from astrbot.api.provider import LLMResponse
from astrbot.api.star import Context, Star

if __package__:
    from .delivery import (
        ReplyCandidate,
        SentReply,
        TurnState,
        is_split_tail,
        plain_body,
        replace_body,
        same_sentence,
    )
    from .reply_match import Match, SplitProof, compare
    from .tts_receipt import genie_packet
    from .turn_evidence import message_count, tool_evidence
else:  # Standalone entry point used by the offline pipeline tests.
    from delivery import (
        ReplyCandidate,
        SentReply,
        TurnState,
        is_split_tail,
        plain_body,
        replace_body,
        same_sentence,
    )
    from reply_match import Match, SplitProof, compare
    from tts_receipt import genie_packet
    from turn_evidence import message_count, tool_evidence

if TYPE_CHECKING:
    from mcp.types import CallToolResult


STATE_KEY = "astrbot_plugin_tool_reply_dedupe.state"
LOG_PREFIX = "[工具回复去重]"
SPLITTER = "astrbot_plugin_outputpro_split"
# AstrBot 4.30 records a receipt here only after a successful current-session
# send. Read the same evidence as RespondStage before any splitter emits text.
DIRECT_RECEIPTS = "_send_message_to_user_current_session_plain_texts"
DIRECT_TOOL = "send_message_to_user"


DEFAULT_SIMILARITY_THRESHOLD = 0.85
MIN_SIMILARITY_THRESHOLD = 0.5


def _fingerprint(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()[:12]


def _parse_similarity_threshold(raw: object) -> float:
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError):
        return DEFAULT_SIMILARITY_THRESHOLD
    if not math.isfinite(value) or isinstance(raw, bool):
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
        self.trim_repeated_segments = settings.get("trim_repeated_segments", True)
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

    def _match_direct_texts(self, direct_texts: set[str], text: str) -> Match | None:
        if text in direct_texts:
            return Match(True, "正文一致", 1.0)
        best = None
        for sent in sorted(direct_texts):
            match = compare(sent, text, self.similarity_threshold)
            if match.duplicate:
                return match
            if best is None or (match.ratio or 0) > (best.ratio or 0):
                best = match
        return best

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

    def _same_genie_text(
        self, event: AstrMessageEvent, original: str, visible: str, final: str
    ) -> bool:
        # Genie's LLM hook can leave pause directives for its later send
        # hook. Only recognize a verbatim part of the same tagged narration.
        return final == visible or (
            original.startswith(final)
            and genie_packet(self.context, event, final) == visible
        )

    def _keep_unsent_tail(
        self,
        event: AstrMessageEvent,
        candidate: ReplyCandidate,
        result: MessageEventResult,
        final: str,
    ) -> bool:
        """Use the normal final delivery for the missing tail, never initiate a retry."""
        tail = candidate.unconfirmed_tail
        if (
            not tail
            or candidate.task() is not asyncio.current_task()
            or self._cancelled(event)
            or candidate.result.is_stopped()
            or candidate.result.type is not None
            or candidate.result.result_content_type != ResultContentType.LLM_RESULT
            or not is_split_tail(candidate.text, tail)
        ):
            return False
        retained = plain_body(
            candidate.result.chain, event.get_sender_id(), split_packet=True
        )
        if (
            retained != tail
            or not compare(
                candidate.text, final, self.similarity_threshold, allow_fuzzy=False
            ).duplicate
        ):
            # No receipt: only complete the original head with the exact
            # visible tail from the verified final. Never retry hidden tags.
            split = candidate.split or SplitProof.capture(candidate.text, tail)
            if not split or split.tail != tail or not final.startswith(split.head):
                return False
            cleaned = genie_packet(self.context, event, tail)
            if (
                not cleaned
                or retained not in (tail, cleaned)
                or not self._same_genie_text(
                    event, tail, cleaned, final[len(split.head) :]
                )
            ):
                return False
            tail = cleaned
        replace_body(result, tail)
        logger.info(
            f"{LOG_PREFIX} 消息 {event.message_obj.message_id} · 末段未确认"
            f" · 最终回复仅补末段（{len(tail)} 字符）"
            f" · 摘要 {_fingerprint(candidate.text)}"
        )
        return True

    @filter.on_agent_begin()
    async def on_agent_begin(
        self, event: AstrMessageEvent, run_context: object
    ) -> None:
        if self.enabled:
            event.set_extra(
                STATE_KEY,
                TurnState(
                    id(run_context),
                    message_offset=message_count(run_context),
                    receipt_offset=len(self._receipts(event)),
                ),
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
        state.last_tool = tool.name
        first_callback = state.last_outcome is None
        if tool_result is None:
            state.last_outcome = None
        elif getattr(tool_result, "isError", False):
            state.last_outcome = "error"
        else:
            state.last_outcome = "success"
            state.completed_tools += 1
        if tool.name == DIRECT_TOOL:
            receipts = self._receipts(event)
            if state.last_outcome == "success":
                for body in receipts[state.receipt_offset :]:
                    if isinstance(body, str) and body.strip():
                        state.direct_texts.add(body.strip())
            state.receipt_offset = max(state.receipt_offset, len(receipts))
        if state.last_outcome is None:
            self._diagnostic(event, f"工具 {tool.name} 未返回结果 · 保留")
            return
        if first_callback and state.sent is not None:
            # Defer this diagnostic so ordinary replies remain silent.
            self._log_confirmation(event, state.sent)
        pending = state.pending
        if (
            pending is not None
            and pending.split_chain is not None
            and pending.interrupted_by is None
            and event.get_result() is None
            and pending.task() is not None
            and pending.task() is not asyncio.current_task()
        ):
            # MainAgentHooks cleared the shared result while another task was
            # sending segments. Do not expose the full reply to parallel tools.
            pending.interrupted_by = state.last_outcome
            self._diagnostic(event, "分段期间工具回调清空了共享结果 · 等待核验末段")
        if state.last_outcome == "error":
            self._diagnostic(event, f"工具 {tool.name} 报错 · 限定为已发原文或同义承诺")
        else:
            self._diagnostic(
                event,
                f"工具 {tool.name} 已完成 · 本轮已完成 {state.completed_tools} 次",
            )

    @filter.on_agent_done()
    async def on_agent_done(
        self, event: AstrMessageEvent, run_context: object, response: LLMResponse | None
    ) -> None:
        state = self._state(event)
        if state is None or state.run_context_id != id(run_context):
            return
        if state.last_outcome is None:
            event.set_extra(STATE_KEY, None)
            return
        if (
            getattr(run_context, "run_end_reason", None) != "completed"
            or response is None
            or response.role != "assistant"
            or response.tools_call_name
        ):
            self._diagnostic(event, "Agent 没有正常完成的最终助手回复")
            return
        failed = state.last_outcome == "error"
        evidence = tool_evidence(
            run_context, state.message_offset, state.last_tool, require_latest=failed
        )
        if evidence.followed_up:
            self._diagnostic(event, "本轮出现新的用户输入 · 保留")
            return
        if failed and not evidence.narrations:
            self._diagnostic(event, "无法核对报错工具对应的助手正文 · 保留")
            return
        state.narrations = evidence.narrations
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
        # Presentation runs independently of the Agent. Several tool messages
        # may be queued when on_agent_done runs, including identical ones.
        queued = (
            state.final_text
            and text
            and state.presented < len(state.narrations)
            and text == state.narrations[state.presented]
        )
        if state.final_text and not queued:
            event.set_extra(STATE_KEY, None)
            self._handle_final(event, state, result, text)
            return
        if queued:
            self._diagnostic(event, "核对到排队中的工具前正文 · 等待发送确认")
        state.presented += 1
        state.pending = None
        state.sent = None
        if text and (task := asyncio.current_task()) is not None:
            state.pending = ReplyCandidate(
                result, text, state.completed_tools, ref(task)
            )
            if self.debug_logging and state.last_outcome is not None:
                fingerprint = _fingerprint(text)
                self._diagnostic(
                    event,
                    f"待发送候选 · {len(text)} 字符 · 摘要 {fingerprint}"
                    f" · 已完成工具 {state.completed_tools} 次",
                )

    def _handle_final(
        self,
        event: AstrMessageEvent,
        state: TurnState,
        result: MessageEventResult,
        text: str,
    ) -> None:
        previous, pending = state.sent, state.pending
        if text != state.final_text:
            self._diagnostic(event, "最终消息含其他组件或已改写 · 保留")
            return
        if result.is_stopped() or self._cancelled(event):
            self._diagnostic(event, "事件已停止 · 不处理最终回复")
            return

        failed = state.last_outcome == "error"
        direct = (
            self._match_direct_texts(state.direct_texts, text)
            if state.direct_texts and not failed
            else None
        )
        if direct and direct.duplicate:
            match, reason, tool_name = direct, "工具已直发当前会话", DIRECT_TOOL
        elif previous is None:
            if pending:
                verified = (
                    bool(state.narrations) and pending.text == state.narrations[-1]
                )
                if (
                    pending.unconfirmed_tail
                    and (verified or (not failed and pending.text == text))
                    and self._keep_unsent_tail(event, pending, result, text)
                ):
                    return
                self._diagnostic(event, "前一条候选未收到发送确认 · 放行最终回复")
            elif direct:
                self._diagnostic(
                    event,
                    f"直发回执 · {direct.describe(self.similarity_threshold)} · 保留",
                )
            else:
                self._diagnostic(event, "本轮无先前候选 · 正常发送最终回复")
            return
        else:
            reason, tool_name = "候选发送已确认", state.last_tool
            if previous.visible_text != previous.text:
                reason += " · 已核对 Genie TTS 标签清理"
            if failed or previous.completed_tools == state.completed_tools:
                if not state.narrations or previous.text != state.narrations[-1]:
                    self._diagnostic(
                        event, "候选与本轮工具调用正文不符或无新工具记录 · 保留"
                    )
                    return
                reason += " · 本轮工具调用记录已核对"
            if previous.visible_text != previous.text and self._same_genie_text(
                event, previous.text, previous.visible_text, text
            ):
                match = Match(True, "可见正文一致", 1.0)
            else:
                match = compare(
                    previous.visible_text,
                    text,
                    self.similarity_threshold,
                    allow_fuzzy=not failed,
                )
            if not match.duplicate:
                if failed:
                    self._diagnostic(event, f"{match.reason} · 保留完整回复")
                else:
                    self._keep_update(event, result, previous, text, match, tool_name)
                return
            if failed:
                reason += " · 工具报错，仅核对已发文字"

        # Detach from any list shared with the runner. The empty chain passes
        # through Core without a platform send or another confirmation hook.
        result.chain = []
        fingerprint = _fingerprint(text)
        logger.info(
            f"{LOG_PREFIX} 消息 {event.message_obj.message_id} · 工具 {tool_name}"
            f" · {reason} · {match.describe(self.similarity_threshold)}"
            f" · 已跳过重复的最终回复（{len(text)} 字符） · 摘要 {fingerprint}"
        )

    def _keep_update(
        self,
        event: AstrMessageEvent,
        result: MessageEventResult,
        previous: SentReply,
        text: str,
        match: Match,
        tool_name: str,
    ) -> None:
        detail = match.describe(self.similarity_threshold)
        if (
            self.trim_repeated_segments
            and self.similarity_threshold < 1.0
            and previous.split
            and (update := previous.split.remainder(text))
        ):
            replace_body(result, update)
            logger.info(
                f"{LOG_PREFIX} 消息 {event.message_obj.message_id} · 工具 {tool_name}"
                f" · {detail} · 移除已确认的重复分段"
                f" · 保留更新（{len(text)} → {len(update)} 字符）"
                f" · 摘要 {_fingerprint(text)}"
            )
            return
        self._diagnostic(event, f"候选发送已确认 · {detail} · 保留")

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
        chain = candidate.result.chain
        source = plain_body(
            chain, event.get_sender_id(), split_packet=True, allow_image=True
        )
        if same_sentence(candidate.text, source):
            candidate.attached_image = any(isinstance(part, Image) for part in chain)
            candidate.split_chain = chain
            candidate.split_source = source
            candidate.expected_packet = source

    @filter.on_decorating_result(priority=14)
    async def after_split(self, event: AstrMessageEvent) -> None:
        state = self._state(event)
        candidate = state.pending if state else None
        if candidate is None or candidate.task() is not asyncio.current_task():
            return
        chain, candidate.split_chain = candidate.split_chain, None
        source, candidate.split_source = candidate.split_source, ""
        if chain is None:
            return
        interrupted, candidate.interrupted_by = candidate.interrupted_by, None
        recover = interrupted is not None
        result = candidate.result
        expected = None if recover else result
        if event.get_result() is not expected or self._cancelled(event):
            if recover:
                self._diagnostic(event, "结果已替换或事件已停止 · 不恢复末段")
            return
        tail = plain_body(
            chain, event.get_sender_id(), split_packet=True, allow_image=not recover
        )
        if not is_split_tail(source, tail) and (
            recover or tail == source or not same_sentence(source, tail)
        ):
            if recover:
                self._diagnostic(event, "无法确认剩余内容是原回复末段 · 保留最终回复")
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
            if recover:
                self._diagnostic(event, "分段插件未启用或候选已改变 · 不恢复末段")
            return
        candidate.expected_packet = tail
        if (
            (self.trim_repeated_segments or interrupted == "error")
            and source == candidate.text
            and not candidate.attached_image
            and not any(isinstance(part, Image) for part in chain)
        ):
            candidate.split = SplitProof.capture(source, tail)
        if not recover:
            return
        if interrupted == "error":
            # The splitter retained the last packet after delivering the head.
            # Never restore an old promise here. Only the verified final reply
            # may complete the missing tail after we know what it actually says.
            if candidate.split:
                candidate.unconfirmed_tail = tail
                self._diagnostic(event, "工具报错打断分段 · 保留末段待最终回复核对")
            return
        # Rejoin the normal send pipeline. Only a successful after_send can
        # confirm this candidate. Never send here or manufacture an acknowledgement.
        candidate.unconfirmed_tail = tail
        event.set_result(result)
        logger.info(
            f"{LOG_PREFIX} 消息 {event.message_obj.message_id} · 工具 {state.last_tool}"
            f" · 已恢复待发末段（{len(tail)} 字符） · 等待发送确认"
            f" · 摘要 {_fingerprint(candidate.text)}"
        )

    def _confirm_packet(
        self, event: AstrMessageEvent, candidate: ReplyCandidate, delivered: str
    ) -> SentReply | None:
        expected = candidate.expected_packet or candidate.text
        visible, split = candidate.text, candidate.split
        if delivered != expected:
            if (
                not delivered
                or genie_packet(self.context, event, expected) != delivered
            ):
                return None
            visible = delivered
            if expected != candidate.text:
                # OutputProSplit already sent the head outside Genie's hook.
                # Require an exact boundary even with update trimming off.
                proof = split or SplitProof.capture(candidate.text, expected)
                if not proof or proof.tail != expected:
                    return None
                visible = proof.head + delivered
                if split:
                    split = SplitProof(proof.head, delivered)
        return SentReply(candidate.text, visible, candidate.completed_tools, split)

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
        delivered = plain_body(
            candidate.result.chain,
            event.get_sender_id(),
            split_packet=True,
            allow_image=True,
        )
        if (
            not candidate.result.is_stopped()
            and candidate.result.type is None
            and candidate.result.result_content_type == ResultContentType.LLM_RESULT
        ):
            state.sent = self._confirm_packet(event, candidate, delivered)
        if state.sent is None:
            if state.last_outcome is not None:
                self._diagnostic(event, "实际发送内容与候选或分段不符 · 不确认原文")
            return
        if state.last_outcome is not None:
            self._log_confirmation(event, state.sent, cleared=result is None)

    def _log_confirmation(
        self,
        event: AstrMessageEvent,
        candidate: SentReply,
        *,
        cleared: bool = False,
    ) -> None:
        if self.debug_logging:
            fingerprint = _fingerprint(candidate.text)
            self._diagnostic(
                event,
                f"AstrBot 已确认候选回复发送（原始正文 {len(candidate.text)} 字符）"
                f" · 摘要 {fingerprint}"
                + (
                    f" · 已核对 Genie TTS 标签清理（可见正文 {len(candidate.visible_text)} 字符）"
                    if candidate.visible_text != candidate.text
                    else ""
                )
                + (" · 已核对分段边界" if candidate.split else "")
                + (" · 工具回调已清空共享结果" if cleared else ""),
            )
