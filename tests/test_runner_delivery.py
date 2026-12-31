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

from tts_receipt import GENIE

HEAD = "远处的山看起来更清晰了，中间那片云雾环绕着山峰，山脚还有条小河"
TAIL = "光从云层里面透出来照在河面上，你准备把这张照片挂到客厅的哪一面墙上？"
FIRST = HEAD + "。\n" + TAIL
REWORD = FIRST.replace("云雾", "轻烟")
INTRO = "需要的资料已经整理好了"
PROMISE = "请稍等，我现在就发给你"
PROMISED = INTRO + "。\n" + PROMISE
IMMEDIATE = PROMISED.replace("现在", "马上")
TTS_TAGS = " [emotion=平静] $" + "空" * 34 + "$"


class ScriptedProvider(Provider):
    def __init__(self, final, introductions, gate=None):
        super().__init__({}, {})
        self.gate = gate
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
        response = next(self.answers)
        if self.gate and not response.tools_call_name:
            started, release = self.gate
            started.set()
            await release.wait()
        return response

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
    tts=False,
):
    event, plugin, _, hooks, respond, callbacks = await harness(monkeypatch)
    event.trace = Mock()
    plugin.debug_logging = True
    plugin.trim_repeated_segments = trim
    if strict:
        plugin.similarity_threshold = 1.0
    ready, done = asyncio.Event(), asyncio.Event()
    model_started, resume_model = asyncio.Event(), asyncio.Event()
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
        provider=ScriptedProvider(
            final,
            introductions,
            (model_started, resume_model) if timing == "late" else None,
        ),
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
        if timing in {"during", "late"} and len(ev.sent) == 1:
            ready.set()
            # Clear the pending result while splitting. The final answer may
            # already exist or may arrive after the decorator has returned.
            await (model_started if timing == "late" else done).wait()
            assert ev.get_result() is None
        result.chain[:] = [Plain(tail)]

    turn = SimpleNamespace(input=SimpleNamespace(event=event), events=events)

    async def sanitize(ev):
        # Genie edits the pending Plain in place at priority 0, after the
        # splitter. Its on_llm_response has already cleaned the final reply.
        if result := ev.get_result():
            for part in result.chain:
                if isinstance(part, Plain):
                    part.text = part.text.removesuffix(TTS_TAGS)

    decorate = await decorate_pipeline(
        monkeypatch, plugin, split, sanitize=sanitize if tts else None
    )
    if tts:
        lookup = plugin.context.get_registered_star
        genie = SimpleNamespace(
            activated=True,
            star_cls=SimpleNamespace(_should_inject_llm_translation_tags=lambda: True),
        )
        plugin.context.get_registered_star = lambda name: (
            genie if name == GENIE else lookup(name)
        )
    async with asyncio.TaskGroup() as tasks:
        tasks.create_task(produce())
        async for packet in present_turn(turn, streaming=False, show_tool_use=False):
            result = llm_result(packet.get_plain_text())
            event.set_result(result)
            async for _ in decorate.process(event):
                pass
            await respond.process(event)
            event.clear_result()
            resume_model.set()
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


@pytest.mark.parametrize("timing", ["during", "after", "queued", "late"])
@pytest.mark.parametrize("error", [False, True])
@pytest.mark.parametrize("options", [{}, {"strict": True}, {"trim": False}])
def test_genie_cleans_the_tool_tail_after_splitting(
    monkeypatch, timing, error, options
):
    log = Mock()
    monkeypatch.setattr("main.logger", log)
    before = FIRST + TTS_TAGS
    sent, confirmations = asyncio.run(
        asyncio.wait_for(
            run_turn(
                monkeypatch,
                timing,
                FIRST,
                introductions=(before,),
                error=error,
                tts=True,
                **options,
            ),
            timeout=5,
        )
    )
    assert sent == [HEAD, TAIL]
    assert confirmations == 1
    records = "\n".join(call.args[0] for call in log.info.call_args_list)
    if error and timing in {"during", "late"}:
        assert "最终回复仅补末段" in records and "已跳过" not in records
    else:
        assert f"原始正文 {len(before)} 字符" in records
        assert f"可见正文 {len(FIRST)} 字符" in records
        assert "已核对 Genie TTS 标签清理" in records and "已跳过" in records
    for secret in [HEAD, TAIL, "平静", "空空", "tool-private-payload"]:
        assert secret not in records


@pytest.mark.parametrize(
    "final, options, extra",
    [
        (FIRST + "\n" + UPDATE, {}, [UPDATE]),
        (HEAD + "。\n" + UPDATE, {}, [UPDATE]),
        (UPDATE + "。\n" + TAIL, {}, [UPDATE + "。"]),
        (HEAD + "。\n" + UPDATE, {"trim": False}, [HEAD, UPDATE]),
        (HEAD + "。\n" + UPDATE, {"error": True}, [HEAD, UPDATE]),
        (FIRST, {"steer": True}, [HEAD, TAIL]),
    ],
)
def test_genie_cleaned_receipt_preserves_changes(monkeypatch, final, options, extra):
    sent, confirmations = asyncio.run(
        asyncio.wait_for(
            run_turn(
                monkeypatch,
                "queued",
                final,
                introductions=(FIRST + TTS_TAGS,),
                tts=True,
                **options,
            ),
            timeout=5,
        )
    )
    assert sent == [HEAD, TAIL, *extra]
    assert confirmations == 2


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


@pytest.mark.parametrize("timing", ["after", "queued", "during", "late"])
@pytest.mark.parametrize("error", [True, False])
@pytest.mark.parametrize("trim", [True, False])
@pytest.mark.parametrize("final", [PROMISED, IMMEDIATE], ids=["exact", "same-promise"])
def test_proven_repeat_even_when_the_tool_reports_an_error(
    monkeypatch, timing, error, trim, final
):
    log = Mock()
    monkeypatch.setattr("main.logger", log)
    sent, confirmations = asyncio.run(
        asyncio.wait_for(
            run_turn(
                monkeypatch,
                timing,
                final,
                introductions=(PROMISED,),
                error=error,
                trim=trim,
            ),
            timeout=5,
        )
    )
    assert sent == [INTRO, PROMISE]
    assert confirmations == 1
    records = "\n".join(call.args[0] for call in log.info.call_args_list)
    assert "已跳过重复" in records or "仅补末段" in records
    if error:
        assert "工具 update_label 报错" in records and "已完成 1 次" not in records
    assert all(s not in records for s in (INTRO, PROMISE, "tool-private-payload"))


@pytest.mark.parametrize("timing", ["after", "queued", "during", "late"])
@pytest.mark.parametrize(
    "update",
    ["上传失败，等网络恢复后再试", "请稍等，我明天就发给你", "请稍等，我马上就发给他"],
)
def test_real_updates_are_preserved_even_during_failed_split(
    monkeypatch, timing, update
):
    sent, _ = asyncio.run(
        asyncio.wait_for(
            run_turn(
                monkeypatch,
                timing,
                INTRO + "。\n" + update,
                introductions=(PROMISED,),
                error=True,
            ),
            timeout=5,
        )
    )
    assert sent[-1] == update
    assert sent.count(update) == 1


@pytest.mark.parametrize("options", [{"strict": True}, {"steer": True}])
def test_strict_mode_or_follow_up_keeps_the_new_promise(monkeypatch, options):
    sent, _ = asyncio.run(
        asyncio.wait_for(
            run_turn(
                monkeypatch,
                "after",
                IMMEDIATE,
                introductions=(PROMISED,),
                error=True,
                **options,
            ),
            timeout=5,
        )
    )
    assert sent == [INTRO, PROMISE, INTRO, PROMISE.replace("现在", "马上")]
