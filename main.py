import asyncio
from dataclasses import dataclass
from hashlib import sha256
from typing import TYPE_CHECKING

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


@dataclass
class ReplyCandidate:
    result: MessageEventResult
    text: str
    completed_tools: int
    task_id: int


@dataclass
class TurnState:
    run_context_id: int
    completed_tools: int = 0
    last_tool: str = ""
    pending: ReplyCandidate | None = None
    sent: ReplyCandidate | None = None
    final_text: str = ""


def plain_body(chain: list[BaseMessageComponent], sender_id: str) -> str:
    """Accept one plain text component, with optional reply formatting."""
    text = ""
    for part in chain:
        if isinstance(part, Plain):
            body = part.text.strip()
            if body and text:
                return ""
            text = text or body
        elif not (
            isinstance(part, Reply)
            or isinstance(part, At)
            and str(part.qq) == sender_id
        ):
            return ""
    return text


class ToolReplyDedupe(Star):
    def __init__(self, context: Context, config: dict | None = None) -> None:
        super().__init__(context)
        settings = config if config is not None else {}
        self.enabled = settings.get("enabled", True)
        self.debug_logging = settings.get("debug_logging", False)

    def _state(self, event: AstrMessageEvent) -> TurnState | None:
        state = event.get_extra(STATE_KEY)
        return state if self.enabled and isinstance(state, TurnState) else None

    def _diagnostic(self, event: AstrMessageEvent, detail: str) -> None:
        if self.debug_logging:
            logger.info(f"{LOG_PREFIX} 消息 {event.message_obj.message_id} · {detail}")

    @filter.on_agent_begin()
    async def on_agent_begin(
        self, event: AstrMessageEvent, run_context: object
    ) -> None:
        if self.enabled:
            event.set_extra(STATE_KEY, TurnState(id(run_context)))

    @filter.on_llm_tool_respond()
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
        state.sent = None
        state.pending = None
        if text and text == state.final_text:
            # Evaluate the final reply once, using the completion count from before
            # the earlier reply entered decoration (delivery may finish later).
            state.final_text = ""
            if previous is None:
                self._diagnostic(event, "本轮此前没有已确认的候选回复 · 放行最终回复")
            elif previous.text != text:
                self._diagnostic(event, "最终正文有变化 · 保留")
            elif previous.completed_tools == state.completed_tools:
                self._diagnostic(event, "两条正文之间没有新的工具完成记录 · 保留")
            else:
                result.chain.clear()
                fingerprint = sha256(text.encode("utf-8")).hexdigest()[:12]
                logger.info(
                    f"{LOG_PREFIX} 消息 {event.message_obj.message_id} · 工具 {state.last_tool}"
                    f" · 已跳过重复的最终回复（{len(text)} 字符） · 摘要 {fingerprint}"
                )
                return
        if text:
            state.pending = ReplyCandidate(
                result, text, state.completed_tools, id(asyncio.current_task())
            )
            if state.completed_tools:
                fingerprint = sha256(text.encode("utf-8")).hexdigest()[:12]
                self._diagnostic(
                    event,
                    f"待发送候选 · {len(text)} 字符 · 摘要 {fingerprint}"
                    f" · 已完成工具 {state.completed_tools} 次",
                )

    @filter.after_message_sent(priority=1000)
    async def after_send(self, event: AstrMessageEvent) -> None:
        state = self._state(event)
        if state is None or state.pending is None:
            return
        candidate = state.pending
        if candidate.task_id != id(asyncio.current_task()):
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
