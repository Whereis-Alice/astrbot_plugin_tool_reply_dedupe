"""A sanitized receipt must account for the entire change to the packet."""

import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from astrbot.api.message_components import At, Plain, Record
from astrbot.api.provider import LLMResponse
from mcp.types import CallToolResult
from test_pipeline_race import TOOL, harness, llm_result

from main import STATE_KEY
from tts_receipt import GENIE, genie_packet

BODY = "我已经拿到这次的查询结果了"
RAW = BODY + " [emotion=平静] $確認しました$"


def registry(plugin, *, activated=True, translate=True):
    instance = SimpleNamespace(_should_inject_llm_translation_tags=lambda: translate)
    meta = SimpleNamespace(activated=activated, star_cls=instance)
    plugin.context.get_registered_star = lambda name: (
        meta if name == GENIE else SimpleNamespace(activated=True)
    )
    return instance


@pytest.mark.parametrize(
    "packet, expected",
    [
        (RAW, BODY),
        (BODY + " [emotion=高兴]", BODY),
        ("[emotion=开心]\n" + BODY, BODY),
        (BODY + " ＄届きました＄", BODY),
        (BODY + "$Done$", BODY),
        (BODY + "[Pause = 200 ms] 好了", BODY + " 好了"),
        (BODY + "[pause=50] [emotion=高兴] $いいね$", BODY),
        (BODY + "[emotion=高兴] 好了", BODY + " 好了"),
        (BODY + " [other=重要]", None),
        (BODY + " [emotion=未闭合", None),
        (BODY + " [pause=很久]", None),
        (BODY + " $12.50$", None),
        (BODY + " $x$", None),
        (BODY + " $sin(x)+cos(x)$", None),
        (BODY + " $20 和 $30，合计 $50$", None),
        (BODY + " $不同货币＄", None),
        (BODY + " $尚未结束", None),
        (BODY + " $訳文$ 后面还有更新", None),
        (BODY + " \x60[emotion=示例]\x60", None),
        ("[emotion=高兴] $いいね$", None),
        ("长" * 4096 + RAW, None),
        ("只有  空格变化", None),
    ],
)
def test_directive_syntax(packet, expected):
    plugin = SimpleNamespace(context=SimpleNamespace())
    registry(plugin)
    assert genie_packet(plugin.context, SimpleNamespace(), packet) == expected


@pytest.mark.parametrize(
    "case",
    [
        "confirmed",
        "no-tool",
        "no-genie",
        "disabled",
        "filtered",
        "no-translation",
        "config-error",
        "missing-predicate",
        "empty",
        "rewritten",
        "audio-only",
        "other-at",
        "no-receipt",
        "other-task",
        "different-result",
        "different-call",
        "new-notice",
        "media-final",
        "directive-not-removed",
    ],
)
def test_single_packet_requires_verified_text_and_receipt(monkeypatch, case):
    async def scenario():
        event, plugin, run, hooks, _, _ = await harness(monkeypatch)
        log = Mock()
        monkeypatch.setattr("main.logger", log)
        plugin.debug_logging = True
        instance = registry(
            plugin, activated=case != "disabled", translate=case != "no-translation"
        )
        if case == "no-genie":
            plugin.context.get_registered_star = lambda name: None
        if case == "filtered":
            event.plugins_name = ["astrbot_plugin_tool_reply_dedupe"]
        if case == "config-error":
            instance._should_inject_llm_translation_tags = Mock(side_effect=ValueError)
        if case == "missing-predicate":
            del instance._should_inject_llm_translation_tags
        first = llm_result(RAW)
        event.set_result(first)
        await plugin.before_send(event)
        await plugin.before_split(event)
        await plugin.after_split(event)
        if case != "directive-not-removed":
            first.chain[0].text = BODY
        if case == "empty":
            first.chain.clear()
        if case == "rewritten":
            first.chain[0].text = BODY.replace("拿到", "取消")
        if case == "audio-only":
            first.chain[:] = [Record(file="offline.wav")]
        if case == "other-at":
            first.chain.insert(0, At(qq=99))
        if case == "different-result":
            event.set_result(llm_result(BODY))
        if case == "other-task":
            await asyncio.create_task(plugin.after_send(event))
        elif case != "no-receipt":
            await plugin.after_send(event)
        event.clear_result()
        if case != "no-tool":
            run.messages = [
                SimpleNamespace(
                    role="assistant",
                    content=BODY if case == "different-call" else RAW,
                    tool_calls=[SimpleNamespace(id="call", function=TOOL)],
                ),
                SimpleNamespace(role="tool", tool_call_id="call"),
            ]
            await hooks.on_tool_end(
                run,
                TOOL,
                {},
                CallToolResult(content=[], isError=case == "different-call"),
            )
        text = BODY + ("（TTS合成失败）" if case == "new-notice" else "")
        await hooks.on_agent_done(
            run, LLMResponse(role="assistant", completion_text=text)
        )
        final = llm_result(text)
        if case == "media-final":
            final.chain.append(Record(file="offline.wav"))
        original = list(final.chain)
        event.set_result(final)
        await plugin.before_send(event)
        assert final.chain == ([] if case == "confirmed" else original)
        if case == "no-tool":
            log.info.assert_not_called()

    asyncio.run(scenario())


@pytest.mark.parametrize("case", ["head-marker", "unaligned", "multiple-plain"])
def test_only_the_verified_last_packet_can_change(monkeypatch, case):
    async def scenario():
        event, plugin, _, _, _, _ = await harness(monkeypatch)
        registry(plugin)
        head = "前面一段[emotion=平静]还在原处。\n"
        if case == "unaligned":
            head = head.rstrip("。\n")
        first = llm_result(head + RAW)
        event.set_result(first)
        await plugin.before_send(event)
        await plugin.before_split(event)
        first.chain[:] = [Plain(RAW)]
        if case == "multiple-plain":
            first.chain[:] = [Plain(BODY[:3]), Plain(RAW[3:])]
        await plugin.after_split(event)
        first.chain[-1].text = BODY[3:] if case == "multiple-plain" else BODY
        await plugin.after_send(event)
        sent = event.get_extra(STATE_KEY).sent
        if case == "unaligned":
            assert sent is None
        else:
            assert sent.text == head + RAW and sent.visible_text == head + BODY
            assert sent.split.head == head and sent.split.tail == BODY

    asyncio.run(scenario())


@pytest.mark.parametrize("error", [True, False])
@pytest.mark.parametrize(
    "ending, repeat",
    [
        ("[pause=250]", True),
        ("[pause=250] 还有一张新图", False),
        ("[pause=250] $其他内容$", False),
        ("[pause=250]（TTS合成失败）", False),
    ],
)
def test_remaining_pause_is_compared_only_against_the_same_narration(
    monkeypatch, ending, repeat, error
):
    async def scenario():
        event, plugin, run, hooks, respond, _ = await harness(monkeypatch)
        registry(plugin)
        plugin.similarity_threshold = 1.0
        head = "已经完成了第一步。\n"
        tail = BODY + "[pause=250] [emotion=平静] $確認しました$"
        run.messages = [
            SimpleNamespace(
                role="assistant",
                content=head + tail,
                tool_calls=[SimpleNamespace(id="call", function=TOOL)],
            ),
            SimpleNamespace(role="tool", tool_call_id="call"),
        ]
        first = llm_result(head + tail)
        event.set_result(first)
        await plugin.before_send(event)
        await plugin.before_split(event)
        await asyncio.create_task(
            hooks.on_tool_end(run, TOOL, {}, CallToolResult(content=[], isError=error))
        )
        first.chain[:] = [Plain(tail)]
        await plugin.after_split(event)
        if not error:
            first.chain[0].text = BODY
            await respond.process(event)
        text = head + BODY + ending
        await hooks.on_agent_done(
            run, LLMResponse(role="assistant", completion_text=text)
        )
        final = llm_result(text)
        event.set_result(final)
        await plugin.before_send(event)
        if repeat:
            assert final.chain == ([Plain(BODY)] if error else [])
        else:
            assert final.chain == [Plain(text)]

    asyncio.run(scenario())
