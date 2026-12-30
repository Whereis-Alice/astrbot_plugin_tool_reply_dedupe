"""Run the actual non-streaming Agent loop and consume its output independently."""

import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from astrbot.api.event import MessageChain
from astrbot.api.message_components import At, Plain
from astrbot.core.agent.run_context import ContextWrapper
from astrbot.core.agent.runners.tool_loop_agent_runner import ToolLoopAgentRunner
from astrbot.core.agent.tool import FunctionTool, ToolSet
from astrbot.core.agent_output import present_turn
from astrbot.core.provider.entities import LLMResponse, ProviderRequest
from astrbot.core.provider.provider import Provider
from astrbot.core.star.star_handler import EventType
from mcp.types import CallToolResult, TextContent
from test_pipeline_race import decorate_pipeline, harness, llm_result

HEAD = "远处的山看起来更清晰了，中间那片云雾环绕着山峰，山脚还有条小河"
TAIL = "光从云层里面透出来照在河面上，你准备把这张照片挂到客厅的哪一面墙上？"
FIRST = HEAD + "。\n" + TAIL
REWORD = FIRST.replace("云雾", "轻烟")


class ScriptedProvider(Provider):
    def __init__(self, final, introductions):
        super().__init__({}, {})
        calls = [
            LLMResponse(
                role="assistant",
                completion_text=text,
                tools_call_name=["update_label"],
                tools_call_args=[{}],
                tools_call_ids=[f"c{i}"],
            )
            for i, text in enumerate(introductions)
        ]
        self.answers = iter(
            [*calls, LLMResponse(role="assistant", completion_text=final)]
        )

    def get_current_key(self):
        return ""

    def set_key(self, key):
        pass

    async def get_models(self):
        return ["offline"]

    async def text_chat(self, **kwargs):
        return next(self.answers)

    async def text_chat_stream(self, **kwargs):
        raise AssertionError("unexpected streaming request")


async def run_turn(
    monkeypatch,
    timing,
    final,
    *,
    introductions=(FIRST,),
    strict=False,
    trim=True,
    error=False,
    steer=False,
):
    event, plugin, _, hooks, respond, callbacks = await harness(monkeypatch)
    event.trace = Mock()
    plugin.debug_logging = True
    plugin.trim_repeated_segments = trim
    if strict:
        plugin.similarity_threshold = 1.0
    ready, done = asyncio.Event(), asyncio.Event()
    queue = asyncio.Queue()
    context = ContextWrapper(context=SimpleNamespace(event=event))
    runner = ToolLoopAgentRunner()
    tool = FunctionTool(
        name="update_label",
        description="Update the display label.",
        parameters={"type": "object", "properties": {}},
    )

    async def execute(**kwargs):
        if timing != "queued":
            await ready.wait()
        if steer:
            assert runner.follow_up(message_text="请把刚才的回答再发一次") is not None
        yield CallToolResult(
            content=[TextContent(type="text", text="tool-private-payload")],
            isError=error,
        )

    await runner.reset(
        provider=ScriptedProvider(final, introductions),
        request=ProviderRequest(
            prompt="Review this photo", func_tool=ToolSet(tools=[tool])
        ),
        run_context=context,
        tool_executor=SimpleNamespace(execute=execute),
        agent_hooks=hooks,
    )

    async def produce():
        try:
            async for payload in runner.step_until_done(4):
                queue.put_nowait(payload)
        finally:
            queue.put_nowait(None)
            done.set()

    async def events():
        if timing == "queued":
            await done.wait()
        while (payload := await queue.get()) is not None:
            yield SimpleNamespace(
                payload=payload, created_at=datetime.now(timezone.utc)
            )

    async def split(ev):
        result = ev.get_result()
        if not result.chain:
            return
        body = ev._outline_chain(result.chain)
        if "。\n" not in body:
            return
        head, tail = body.split("。\n", 1)
        await ev.send(MessageChain(chain=[At(qq=21), Plain(head)]))
        if timing == "during" and len(ev.sent) == 1:
            ready.set()
            await done.wait()
            assert ev.get_result() is None
        result.chain[:] = [Plain(tail)]

    turn = SimpleNamespace(input=SimpleNamespace(event=event), events=events)
    decorate = await decorate_pipeline(monkeypatch, plugin, split)
    async with asyncio.TaskGroup() as tasks:
        tasks.create_task(produce())
        async for packet in present_turn(turn, streaming=False, show_tool_use=False):
            result = llm_result(packet.get_plain_text())
            event.set_result(result)
            async for _ in decorate.process(event):
                pass
            await respond.process(event)
            event.clear_result()
            if timing == "after":
                ready.set()
    assert context.run_end_reason == "completed"
    assert runner.final_llm_resp.completion_text == final
    return event.sent, callbacks.count(EventType.OnAfterMessageSentEvent)


@pytest.mark.parametrize("timing", ["during", "after", "queued"])
@pytest.mark.parametrize("final", [FIRST, REWORD], ids=["identical", "reworded"])
def test_native_runner_and_delivery_order(monkeypatch, timing, final):
    sent, confirmations = asyncio.run(
        asyncio.wait_for(run_turn(monkeypatch, timing, final), timeout=5)
    )
    assert sent == [HEAD, TAIL]
    assert confirmations == 1


UPDATE = "上传失败了，请先保留本地文件"


@pytest.mark.parametrize("timing", ["during", "after", "queued"])
@pytest.mark.parametrize(
    "final",
    [FIRST + "\n" + UPDATE, HEAD + "。\n" + UPDATE, UPDATE + "。\n" + TAIL],
    ids=["appended", "new-tail", "new-head"],
)
def test_only_new_segment_is_sent(monkeypatch, timing, final):
    log = Mock()
    monkeypatch.setattr("main.logger", log)
    sent, confirmations = asyncio.run(
        asyncio.wait_for(run_turn(monkeypatch, timing, final), timeout=5)
    )
    # Our test splitter only consumes stops between packets. A stop on the
    # updated first sentence belongs to that sentence, not the discarded tail.
    assert sent == [HEAD, TAIL, UPDATE + ("。" if final.startswith(UPDATE) else "")]
    assert confirmations == 2
    records = "\n".join(call.args[0] for call in log.info.call_args_list)
    assert "移除已确认的重复分段" in records
    for secret in [HEAD, TAIL, UPDATE, "tool-private-payload"]:
        assert secret not in records


@pytest.mark.parametrize(
    "options",
    [{"trim": False}, {"strict": True}, {"error": True}],
    ids=["trim-disabled", "strict", "tool-failed"],
)
def test_keep_full_update_when_trimming_is_disabled(monkeypatch, options):
    sent, confirmations = asyncio.run(
        asyncio.wait_for(
            run_turn(monkeypatch, "after", HEAD + "。\n" + UPDATE, **options),
            timeout=5,
        )
    )
    assert sent == [HEAD, TAIL, HEAD, UPDATE]
    assert confirmations == 2


@pytest.mark.parametrize("timing", ["after", "queued"])
def test_multiple_tool_narrations_do_not_consume_the_final_decision(
    monkeypatch, timing
):
    earlier = "第一步先查一下原始设置。"
    sent, confirmations = asyncio.run(
        asyncio.wait_for(
            run_turn(monkeypatch, timing, REWORD, introductions=(earlier, FIRST)),
            timeout=5,
        )
    )
    assert sent == [earlier, HEAD, TAIL]
    assert confirmations == 2


@pytest.mark.parametrize("timing", ["after", "queued"])
def test_failed_tool_retains_a_reworded_final(monkeypatch, timing):
    sent, confirmations = asyncio.run(
        asyncio.wait_for(run_turn(monkeypatch, timing, REWORD, error=True), timeout=5)
    )
    assert sent == [HEAD, TAIL, HEAD.replace("云雾", "轻烟"), TAIL]
    assert confirmations == 2


@pytest.mark.parametrize("timing", ["after", "queued"])
def test_user_can_request_a_repeat_during_the_same_run(monkeypatch, timing):
    sent, confirmations = asyncio.run(
        asyncio.wait_for(run_turn(monkeypatch, timing, FIRST, steer=True), timeout=5)
    )
    assert sent == [HEAD, TAIL, HEAD, TAIL]
    assert confirmations == 2
