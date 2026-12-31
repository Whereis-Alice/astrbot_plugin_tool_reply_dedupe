"""Exercise the tool-end race through AstrBot's actual response stage."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from astrbot.api.event import MessageChain, MessageEventResult, ResultContentType
from astrbot.api.message_components import At, Image, Plain, Reply
from astrbot.api.provider import LLMResponse
from astrbot.core.astr_agent_runtime import hooks as runtime_hooks
from astrbot.core.astr_agent_runtime.hooks import MainAgentHooks
from astrbot.core.astr_agent_runtime.tools.message_tools import SendMessageToUserTool
from astrbot.core.pipeline.respond import stage as respond_stage
from astrbot.core.pipeline.respond.stage import RespondStage
from astrbot.core.pipeline.result_decorate import stage as decorate_stage
from astrbot.core.star.star_handler import EventType
from mcp.types import CallToolResult

from main import ToolReplyDedupe

HEAD = "准备好了"
TAIL = "请看刚刚发送的图片"
BODY = f"{HEAD}\n{TAIL}"
TOOL = SimpleNamespace(name="send_meme")


class PlatformEvent:
    """Record platform sends while retaining Core's mutable event result."""

    unified_msg_origin = "default:GroupMessage:12345"

    def __init__(self):
        self.plugins_name = ["*"]
        self.message_obj = SimpleNamespace(message_id="race-42")
        self.extras = {}
        self.result = None
        self.sent = []
        self.send_started = asyncio.Event()
        self.release_send = asyncio.Event()
        self.block_next_send = False
        self.fail_next_send = False

    def get_extra(self, key=None, default=None):
        return self.extras.get(key, default)

    def set_extra(self, key, value):
        self.extras[key] = value

    def get_result(self):
        return self.result

    def set_result(self, result):
        self.result = result

    def clear_result(self):
        self.result = None

    def get_sender_id(self):
        return "21"

    def get_platform_name(self):
        return "aiocqhttp"

    def get_sender_name(self):
        return "test user"

    def is_stopped(self):
        return False

    @staticmethod
    def _outline_chain(chain):
        return "".join(part.text for part in chain if isinstance(part, Plain))

    async def send(self, chain):
        if self.block_next_send:
            self.block_next_send = False
            self.send_started.set()
            await self.release_send.wait()
        if self.fail_next_send:
            self.fail_next_send = False
            raise OSError("simulated platform delivery failure")
        self.sent.append(self._outline_chain(chain.chain))


def llm_result(text=BODY):
    return MessageEventResult(
        chain=[Plain(text)], result_content_type=ResultContentType.LLM_RESULT
    )


async def harness(monkeypatch):
    event = PlatformEvent()
    plugin = ToolReplyDedupe(SimpleNamespace())
    run = SimpleNamespace(
        context=SimpleNamespace(event=event), run_end_reason="completed"
    )
    callbacks = []

    async def dispatch(event, event_type, *args, **kwargs):
        callbacks.append(event_type)
        if event_type == EventType.OnAfterMessageSentEvent:
            await plugin.after_send(event)
        elif event_type == EventType.OnLLMToolRespondEvent:
            await plugin.on_tool_respond(event, *args)
        elif event_type == EventType.OnAgentBeginEvent:
            await plugin.on_agent_begin(event, *args)
        elif event_type == EventType.OnAgentDoneEvent:
            await plugin.on_agent_done(event, *args)
        return False

    monkeypatch.setattr(respond_stage, "call_event_hook", dispatch)
    monkeypatch.setattr(runtime_hooks, "call_event_hook", dispatch)
    stage = RespondStage()
    await stage.initialize(
        SimpleNamespace(
            astrbot_config={
                "platform_settings": {
                    "reply_with_mention": False,
                    "reply_with_quote": False,
                    "segmented_reply": {
                        "enable": False,
                        "only_llm_result": True,
                        "interval_method": "random",
                        "log_base": 2.6,
                    },
                }
            }
        )
    )
    hooks = MainAgentHooks()
    await hooks.on_agent_begin(run)
    return event, plugin, run, hooks, stage, callbacks


async def split_before_respond(event, plugin, stage):
    """Mirror OutputProSplit's early head send and in-place tail mutation."""
    await plugin.before_send(event)
    result = event.get_result()
    if result.chain:
        await event.send(MessageChain(chain=[Plain(HEAD)]))
        result.chain[:] = [Plain(TAIL)]
    await stage.process(event)


async def finish_tool_while_tail_is_sending(event, plugin, run, hooks, stage):
    event.block_next_send = True
    plugin.context.get_registered_star = lambda name: SimpleNamespace(activated=True)

    async def sending_pipeline():
        await plugin.before_send(event)
        await plugin.before_split(event)
        event.get_result().chain[:] = [Plain(TAIL)]
        await plugin.after_split(event)
        await stage.process(event)

    sending = asyncio.create_task(sending_pipeline())
    await asyncio.wait_for(event.send_started.wait(), timeout=2)
    try:
        await hooks.on_tool_end(run, TOOL, {}, CallToolResult(content=[]))
        assert event.get_result() is None
    finally:
        event.release_send.set()
        await asyncio.wait_for(sending, timeout=2)


def test_tool_end_clearing_result_does_not_repeat_split_reply(monkeypatch):
    async def scenario():
        event, plugin, run, hooks, stage, callbacks = await harness(monkeypatch)
        event.set_result(llm_result())
        await event.send(MessageChain(chain=[Plain(HEAD)]))
        await finish_tool_while_tail_is_sending(event, plugin, run, hooks, stage)
        assert callbacks.count(EventType.OnAfterMessageSentEvent) == 1

        await hooks.on_agent_done(
            run, LLMResponse(role="assistant", completion_text=BODY)
        )
        event.set_result(llm_result())
        await split_before_respond(event, plugin, stage)

        assert event.sent == [HEAD, TAIL]
        assert callbacks.count(EventType.OnAfterMessageSentEvent) == 1

    asyncio.run(scenario())


def test_failed_tail_delivery_does_not_confirm_the_whole_reply(monkeypatch):
    async def scenario():
        event, plugin, run, hooks, stage, callbacks = await harness(monkeypatch)
        event.set_result(llm_result())
        await event.send(MessageChain(chain=[Plain(HEAD)]))
        event.fail_next_send = True
        await finish_tool_while_tail_is_sending(event, plugin, run, hooks, stage)
        assert EventType.OnAfterMessageSentEvent not in callbacks

        await hooks.on_agent_done(
            run, LLMResponse(role="assistant", completion_text=BODY)
        )
        event.set_result(llm_result())
        await split_before_respond(event, plugin, stage)

        assert event.sent == [HEAD, HEAD, TAIL]
        assert callbacks.count(EventType.OnAfterMessageSentEvent) == 1

    asyncio.run(scenario())


def test_normal_repeated_reply_without_tools_remains_visible(monkeypatch):
    async def scenario():
        event, plugin, run, hooks, stage, callbacks = await harness(monkeypatch)
        event.set_result(llm_result())
        await split_before_respond(event, plugin, stage)
        await hooks.on_agent_done(
            run, LLMResponse(role="assistant", completion_text=BODY)
        )
        event.set_result(llm_result())
        await split_before_respond(event, plugin, stage)

        assert event.sent == [HEAD, TAIL, HEAD, TAIL]
        assert callbacks.count(EventType.OnAfterMessageSentEvent) == 2

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "case",
    ["confirmed", "unconfirmed", "other-at", "media", "tail-replaced", "mixed-text"],
)
def test_trim_preserves_routing_and_does_not_edit_shared_chains(monkeypatch, case):
    async def scenario():
        event, plugin, run, hooks, stage, _ = await harness(monkeypatch)
        plugin.context.get_registered_star = lambda name: SimpleNamespace(
            activated=True
        )
        head = "这部分的设置我已经核对过了。\n"
        tail = "原来的开关暂时保持关闭。"
        update = "已经打开了开关。"
        event.set_result(llm_result(head + tail))
        await plugin.before_send(event)
        await plugin.before_split(event)
        await event.send(MessageChain(chain=[Plain(head)]))
        event.get_result().chain[:] = [Plain(tail)]
        await plugin.after_split(event)
        if case == "tail-replaced":
            event.get_result().chain[:] = [Plain("别的说明。")]
        event.fail_next_send = case == "unconfirmed"
        await stage.process(event)
        await hooks.on_tool_end(run, TOOL, {}, CallToolResult(content=[]))
        await hooks.on_agent_done(
            run, LLMResponse(role="assistant", completion_text=head + update)
        )
        result = llm_result(head + update)
        header = [Reply(id="42"), At(qq=22 if case == "other-at" else 21)]
        result.chain[:0] = header
        if case == "media":
            result.chain.append(Image.fromURL("https://example.org/test.png"))
        elif case == "mixed-text":
            result.chain.append(Plain("额外文字"))
        original = result.chain
        event.set_result(result)
        await plugin.before_send(event)
        assert original[2].text == head + update
        if case == "confirmed":
            assert result.chain == [*header, Plain(update)]
            assert result.chain is not original
        else:
            assert result.chain is original

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "case",
    [
        "confirmed",
        "attached-before-split",
        "ordinary",
        "error",
        "unconfirmed",
        "strict",
        "media",
        "new-info",
    ],
)
def test_shortened_final_is_decided_before_the_splitter_sends(monkeypatch, case):
    async def scenario():
        event, plugin, run, hooks, respond, callbacks = await harness(monkeypatch)
        plugin.debug_logging = True
        log = Mock()
        monkeypatch.setattr("main.logger", log)
        if case == "strict":
            plugin.similarity_threshold = 1.0
        head = "这张图已经排好了，下一步再看细节"
        tail = "来，先给你看看预览图，看完记得收好原图，先放进收藏夹里吧"
        shorter = "看完记得收好原图，就放进收藏夹里吧"
        if case == "new-info":
            shorter += "。原图另发"
        first, final = f"{head}。\n{tail}。", f"{head}。\n{shorter}。"
        image = Image.fromURL("https://example.org/preview.png")
        processed = []

        async def split(ev):
            result = ev.get_result()
            if not result.chain:
                return
            body = ev._outline_chain(result.chain)
            processed.append(body)
            await ev.send(MessageChain(chain=[Plain(head)]))
            if body.rstrip("。") == first.rstrip("。"):
                result.chain[:] = [Plain(tail), image]
                ev.fail_next_send = case == "unconfirmed"
            else:
                result.chain[0] = Plain(shorter)

        async def attach(ev):
            result = ev.get_result()
            if case == "attached-before-split" and not processed:
                result.chain[0].text = result.chain[0].text.rstrip("。")
                result.chain.append(image)

        decorate = await decorate_pipeline(monkeypatch, plugin, split, attach)
        event.set_result(llm_result(first))
        async for _ in decorate.process(event):
            pass
        await respond.process(event)
        expected = [head] if case == "unconfirmed" else [head, tail]
        assert event.sent == expected
        if case != "ordinary":
            await hooks.on_tool_end(
                run, TOOL, {}, CallToolResult(content=[], isError=case == "error")
            )
        await hooks.on_agent_done(
            run, LLMResponse(role="assistant", completion_text=final)
        )
        result = llm_result(final)
        if case == "media":
            result.chain.append(image)
        original_chain = result.chain
        event.set_result(result)
        async for _ in decorate.process(event):
            pass
        await respond.process(event)

        logs = "\n".join(call.args[0] for call in log.info.call_args_list)
        assert head not in logs and shorter not in logs and tail not in logs
        if case in {"confirmed", "attached-before-split"}:
            assert processed == [first if case == "confirmed" else first.rstrip("。")]
            assert original_chain == [Plain(final)]
            assert callbacks.count(EventType.OnAfterMessageSentEvent) == 1
            assert "已确认候选回复发送" in logs and "已跳过" in logs
            assert "0.845070" in logs and "0.967742" in logs
            assert "0.85 <" not in logs
        else:
            assert processed == [first, final]
            expected += [head, shorter]
            assert "已跳过" not in logs
        if case == "ordinary":
            log.info.assert_not_called()
        assert event.sent == expected

    asyncio.run(scenario())


async def decorate_pipeline(monkeypatch, plugin, split, attach=None, *, sanitize=None):
    """Run the actual decorator loop (including its post-hook result lookup)."""
    stage = decorate_stage.ResultDecorateStage()
    config = {
        "platform_settings": {
            "reply_with_mention": False,
            "reply_with_quote": False,
            "reply_prefix": "",
            "forward_threshold": 10000,
            "segmented_reply": {
                "enable": False,
                "only_llm_result": True,
                "words_count_threshold": 0,
                "regex": "",
                "content_cleanup_rule": "",
            },
        },
        "t2i": False,
        "t2i_strategy": "local",
        "t2i_word_threshold": 150,
        "t2i_active_template": "",
        "provider_tts_settings": {"enable": False},
        "content_safety": {"also_use_in_response": False},
    }
    core = SimpleNamespace(
        get_using_tts_provider_async=AsyncMock(return_value=None),
        get_config=lambda **kwargs: config,
    )
    await stage.initialize(
        SimpleNamespace(
            astrbot_config=config, plugin_manager=SimpleNamespace(context=core)
        )
    )
    splitter = SimpleNamespace(name="astrbot_plugin_outputpro_split", activated=True)
    plugin.context.get_registered_star = lambda name: (
        splitter if name == splitter.name else None
    )
    handlers = [
        SimpleNamespace(
            handler_module_path="test", handler_name=fn.__name__, handler=fn
        )
        for fn in (
            plugin.before_send,
            attach,
            plugin.before_split,
            split,
            plugin.after_split,
            sanitize,
        )
        if fn is not None
    ]
    monkeypatch.setattr(
        decorate_stage,
        "star_map",
        {"test": SimpleNamespace(name="test", plugin_id="test")},
    )
    monkeypatch.setattr(
        decorate_stage,
        "star_handlers_registry",
        SimpleNamespace(get_handlers_by_event_type=lambda *args, **kwargs: handlers),
    )
    return stage


SEGMENTS = [
    "对照图已标好",
    "有三个要点",
    "一、先确定位置",
    "二、再检查比例",
    "三、最后检查透视",
]
LONG = "。\n\n".join(SEGMENTS) + "。"


@pytest.mark.parametrize("interrupt_at", [1, 2, 3, 4])
@pytest.mark.parametrize("fail_tail", [False, True])
def test_tool_clears_result_during_direct_segments(
    monkeypatch, interrupt_at, fail_tail
):
    async def scenario():
        event, plugin, run, hooks, respond, callbacks = await harness(monkeypatch)
        for _ in range(4):
            await hooks.on_tool_end(run, TOOL, {}, CallToolResult(content=[]))

        async def split(event):
            result = event.get_result()
            if not result.chain:
                return
            if event._outline_chain(result.chain) == SEGMENTS[-1]:
                return
            for idx, part in enumerate(SEGMENTS[:-1], 1):
                await event.send(MessageChain(chain=[Plain(part)]))
                if len(event.sent) == interrupt_at:
                    await asyncio.create_task(
                        hooks.on_tool_end(
                            run,
                            SimpleNamespace(name="send_message_to_user"),
                            {},
                            CallToolResult(content=[]),
                        )
                    )
                    assert event.get_result() is None
            # The splitter owns a reference to the original chain throughout.
            result.chain[:] = [Plain(SEGMENTS[-1][:2]), Plain(SEGMENTS[-1][2:])]

        decorate = await decorate_pipeline(monkeypatch, plugin, split)
        event.set_result(llm_result(LONG))
        async for _ in decorate.process(event):
            pass
        assert event.get_result() is not None
        assert event._outline_chain(event.get_result().chain) == SEGMENTS[-1]
        event.fail_next_send = fail_tail
        await respond.process(event)
        assert event.sent == (SEGMENTS[:-1] if fail_tail else SEGMENTS)
        await hooks.on_agent_done(
            run, LLMResponse(role="assistant", completion_text=LONG)
        )
        final = llm_result(LONG)
        final.chain.insert(0, At(qq=21))
        original = final.chain
        event.set_result(final)
        async for _ in decorate.process(event):
            pass
        if fail_tail:
            assert isinstance(final.chain[0], At)
            assert event._outline_chain(final.chain) == SEGMENTS[-1]
            assert event._outline_chain(original) == LONG
        await respond.process(event)
        assert event.sent == SEGMENTS
        assert callbacks.count(EventType.OnAfterMessageSentEvent) == 1

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "case", ["changed-final", "changed-tail", "media", "cancelled"]
)
def test_unconfirmed_recovery_keeps_new_or_unverifiable_content(monkeypatch, case):
    async def scenario():
        event, plugin, run, hooks, _, _ = await harness(monkeypatch)
        plugin.context.get_registered_star = lambda name: SimpleNamespace(
            activated=True
        )
        candidate = llm_result(BODY)
        event.set_result(candidate)
        await plugin.before_send(event)
        await plugin.before_split(event)
        await asyncio.create_task(
            hooks.on_tool_end(run, TOOL, {}, CallToolResult(content=[]))
        )
        candidate.chain[:] = [Plain(TAIL)]
        await plugin.after_split(event)
        assert event.get_result() is candidate
        if case == "changed-tail":
            candidate.chain[:] = [Plain("replaced")]
        if case == "cancelled":
            event.set_extra("agent_user_aborted", True)
        event.clear_result()
        text = BODY + "new" if case == "changed-final" else BODY
        await hooks.on_agent_done(
            run, LLMResponse(role="assistant", completion_text=text)
        )
        final = llm_result(text)
        if case == "media":
            final.chain.append(Image.fromURL("https://example.org/test.png"))
        event.set_result(final)
        await plugin.before_send(event)
        assert event._outline_chain(final.chain) == text
        assert len(final.chain) == (2 if case == "media" else 1)

    asyncio.run(scenario())


@pytest.mark.parametrize("success", [False, True])
@pytest.mark.parametrize("changed", [False, True])
def test_current_session_direct_receipt_checked_before_splitting(
    monkeypatch, success, changed
):
    async def scenario():
        event, plugin, run, hooks, _, _ = await harness(monkeypatch)
        tool = SendMessageToUserTool()
        run.context.context = SimpleNamespace(
            send_message=AsyncMock(return_value=success)
        )
        run.context.send_to_user = True
        run.context._output_turn = None
        messages = [{"type": "plain", "text": LONG}]
        await tool.call(run, messages=messages)
        run.context.context.send_message.assert_awaited_once()
        await hooks.on_tool_end(
            run, tool, {"messages": messages}, CallToolResult(content=[])
        )
        text = LONG + "新增一段" if changed else LONG
        await hooks.on_agent_done(
            run, LLMResponse(role="assistant", completion_text=text)
        )
        event.set_result(llm_result(text))
        await plugin.before_send(event)
        assert bool(event.get_result().chain) == (changed or not success)

        # A second agent run on the same event cannot reuse a prior receipt.
        await hooks.on_agent_begin(run)
        await hooks.on_tool_end(run, tool, {}, CallToolResult(content=[]))
        await hooks.on_agent_done(
            run, LLMResponse(role="assistant", completion_text=LONG)
        )
        event.set_result(llm_result(LONG))
        await plugin.before_send(event)
        assert event.get_result().chain == [Plain(LONG)]

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "case",
    [
        "no-tool",
        "tool-error",
        "stopped",
        "cancelled",
        "other-task",
        "no-splitter",
        "disabled",
        "filtered",
        "empty",
        "full",
        "unrelated",
        "media",
        "other-at",
        "replaced",
        "different-chain",
        "no-clear",
    ],
)
def test_split_recovery_never_overrides_an_unrelated_result(monkeypatch, case):
    async def scenario():
        event, plugin, run, hooks, _, _ = await harness(monkeypatch)
        plugin.context.get_registered_star = lambda name: (
            None
            if case == "no-splitter"
            else SimpleNamespace(activated=case != "disabled")
        )
        result = llm_result(BODY)
        event.set_result(result)
        await plugin.before_send(event)
        await plugin.before_split(event)
        if case == "no-tool":
            event.clear_result()
        elif case == "no-clear":
            await asyncio.create_task(
                plugin.on_tool_respond(event, TOOL, {}, CallToolResult(content=[]))
            )
            event.clear_result()
        else:
            await asyncio.create_task(
                hooks.on_tool_end(
                    run,
                    TOOL,
                    {},
                    CallToolResult(content=[], isError=case == "tool-error"),
                )
            )
        result.chain[:] = [Plain(TAIL)]
        if case == "empty":
            result.chain.clear()
        elif case == "full":
            result.chain[:] = [Plain(BODY)]
        elif case == "unrelated":
            result.chain[:] = [Plain("另一条消息")]
        elif case == "media":
            result.chain.append(Image.fromURL("https://example.org/example.png"))
        elif case == "other-at":
            result.chain.insert(0, At(qq=22))
        elif case == "different-chain":
            result.chain = [Plain(TAIL)]
        elif case == "replaced":
            event.set_result(llm_result("其他插件的结果"))
        elif case == "stopped":
            event.is_stopped = lambda: True
        elif case == "cancelled":
            event.set_extra("agent_stop_requested", True)
        elif case == "filtered":
            event.plugins_name = ["astrbot_plugin_tool_reply_dedupe"]
        expected = event.get_result()
        if case == "other-task":
            await asyncio.create_task(plugin.after_split(event))
        else:
            await plugin.after_split(event)
        assert event.get_result() is expected
        assert not event.sent

    asyncio.run(scenario())
