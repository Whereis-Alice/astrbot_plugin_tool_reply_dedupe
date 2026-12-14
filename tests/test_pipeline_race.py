"""Exercise the tool-end race through AstrBot's actual response stage."""

import asyncio
from types import SimpleNamespace

from astrbot.api.event import MessageChain, MessageEventResult, ResultContentType
from astrbot.api.message_components import Plain
from astrbot.api.provider import LLMResponse
from astrbot.core.astr_agent_runtime import hooks as runtime_hooks
from astrbot.core.astr_agent_runtime.hooks import MainAgentHooks
from astrbot.core.pipeline.respond import stage as respond_stage
from astrbot.core.pipeline.respond.stage import RespondStage
from astrbot.core.star.star_handler import EventType
from mcp.types import CallToolResult

from main import ToolReplyDedupe

HEAD = "准备好了"
TAIL = "请看刚刚发送的图片"
BODY = f"{HEAD}\n{TAIL}"
TOOL = SimpleNamespace(name="send_meme")


class PlatformEvent:
    """Record platform sends while retaining Core's mutable event result."""

    def __init__(self):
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

    async def sending_pipeline():
        await plugin.before_send(event)
        event.get_result().chain[:] = [Plain(TAIL)]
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
