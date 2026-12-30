import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from astrbot.api.event import MessageEventResult, ResultContentType
from astrbot.api.message_components import At, Image, Plain, Reply, Video
from astrbot.api.provider import LLMResponse
from mcp.types import CallToolResult

from main import DIRECT_RECEIPTS, ToolReplyDedupe

TEXT = "视频渲染完成，请查收"
TOOL = SimpleNamespace(name="send_message_to_user")


class Event:
    unified_msg_origin = "default:GroupMessage:12345"

    def __init__(self):
        self.message_obj = SimpleNamespace(message_id="42")
        self.extras = {}
        self.result = None

    def set_extra(self, key, value):
        self.extras[key] = value

    def get_extra(self, key=None, default=None):
        return self.extras.get(key, default)

    def get_result(self):
        return self.result

    def set_result(self, result):
        self.result = result

    def clear_result(self):
        self.result = None

    def is_stopped(self):
        return False

    def get_sender_id(self):
        return "21"

    def get_platform_id(self):
        return "default"

    def get_platform_name(self):
        return "aiocqhttp"


def reply(*components, content_type=ResultContentType.LLM_RESULT):
    return MessageEventResult(chain=list(components), result_content_type=content_type)


async def finish_tool(plugin, event, *, error=False):
    await plugin.on_tool_respond(
        event, TOOL, {}, CallToolResult(content=[], isError=error)
    )


async def simulate(
    second_result,
    *,
    tool_when="between",
    first_confirmed=True,
    turn_reason="completed",
    final_text=TEXT,
    replace_first_result=False,
    decorate_first_with_image=False,
    replace_first_body=False,
    clear_result_before_confirmation=False,
    separate_event=False,
    config=None,
    stop=False,
):
    plugin = ToolReplyDedupe(SimpleNamespace(), config)
    event = Event()
    run = SimpleNamespace(run_end_reason=turn_reason)
    await plugin.on_agent_begin(event, run)
    if tool_when == "before":
        await finish_tool(plugin, event)

    first_result = reply(Plain(TEXT))
    event.set_result(first_result)
    await plugin.before_send(event)
    assert first_result.chain == [Plain(TEXT)]
    if first_confirmed:
        if replace_first_result:
            event.set_result(reply(Plain(TEXT)))
        if replace_first_body:
            event.result.chain[:] = [Plain("实际发了另一条说明")]
        event.result.chain.insert(0, Reply(id="42"))
        if decorate_first_with_image:
            event.result.chain.append(Image.fromURL("https://example.com/card.png"))
        if clear_result_before_confirmation:
            event.clear_result()
            await finish_tool(plugin, event)
        await plugin.after_send(event)
    event.clear_result()
    if tool_when in {"between", "error"}:
        await finish_tool(plugin, event, error=tool_when == "error")

    if separate_event:
        event = Event()
        run = SimpleNamespace(run_end_reason=turn_reason)
        await plugin.on_agent_begin(event, run)
        await finish_tool(plugin, event)

    await plugin.on_agent_done(
        event, run, LLMResponse(role="assistant", completion_text=final_text)
    )
    event.set_result(second_result)
    if stop:
        event.is_stopped = lambda: True
    await plugin.before_send(event)
    return event.get_result()


def test_matching_final_reply_after_video_tool_is_dropped():
    result = asyncio.run(simulate(reply(At(qq=21), Plain(f"  {TEXT}\n"))))
    assert result is None or result.chain == []


def test_sent_text_is_confirmed_when_skin_adds_an_image():
    result = asyncio.run(simulate(reply(Plain(TEXT)), decorate_first_with_image=True))
    assert result is None or result.chain == []


def test_suppression_log_identifies_tool_without_recording_body(monkeypatch):
    plugin_logger = Mock()
    monkeypatch.setattr("main.logger", plugin_logger)

    asyncio.run(simulate(reply(Plain(TEXT)), config={"debug_logging": True}))

    messages = [call.args[0] for call in plugin_logger.info.call_args_list]
    assert any(TOOL.name in msg and "42" in msg and "已跳过" in msg for msg in messages)
    assert all(TEXT not in msg for msg in messages)


def test_debug_logging_is_silent_for_normal_reply(monkeypatch):
    plugin_logger = Mock()
    monkeypatch.setattr("main.logger", plugin_logger)

    asyncio.run(
        simulate(reply(Plain(TEXT)), tool_when="never", config={"debug_logging": True})
    )

    plugin_logger.info.assert_not_called()


@pytest.mark.parametrize(
    "value, expected",
    [
        ("0.95", 0.95),
        (0.1, 0.5),
        (2, 1.0),
        (None, 0.85),
        (True, 0.85),
        ("NaN", 0.85),
        (float("inf"), 0.85),
    ],
)
def test_threshold_is_a_finite_number_in_the_supported_range(value, expected):
    plugin = ToolReplyDedupe(SimpleNamespace(), {"similarity_threshold": value})
    assert plugin.similarity_threshold == expected


@pytest.mark.parametrize("changed", [False, True])
def test_direct_receipt_uses_same_guards_and_reports_real_reason(monkeypatch, changed):
    log = Mock()
    monkeypatch.setattr("main.logger", log)
    body = "已经为你准备好详细的预览图，请查收附件。"
    text = body.replace("详细的", "") + ("原图另发。" if changed else "")

    async def scenario():
        plugin = ToolReplyDedupe(SimpleNamespace(), {"debug_logging": True})
        event = Event()
        run = SimpleNamespace(run_end_reason="completed")
        await plugin.on_agent_begin(event, run)
        event.set_extra(DIRECT_RECEIPTS, ["另一个工具结果", body])
        await finish_tool(plugin, event)
        await plugin.on_agent_done(
            event, run, LLMResponse(role="assistant", completion_text=text)
        )
        event.set_result(reply(Plain(text)))
        await plugin.before_send(event)
        assert event.get_result().chain == ([Plain(text)] if changed else [])

    asyncio.run(scenario())
    records = "\n".join(call.args[0] for call in log.info.call_args_list)
    assert body not in records and text not in records
    if changed:
        assert "直发回执" in records and "新增" in records and "保留" in records
        assert "无先前候选" not in records
    else:
        assert "工具已直发当前会话" in records and "已跳过" in records


@pytest.mark.parametrize(
    "options",
    [
        pytest.param({"tool_when": "never"}, id="normal-reply"),
        pytest.param({"tool_when": "before"}, id="tool-completed-before-both-replies"),
        pytest.param({"tool_when": "error"}, id="tool-reported-failure"),
        pytest.param({"first_confirmed": False}, id="first-send-unconfirmed"),
        pytest.param({"replace_first_result": True}, id="different-result-confirmed"),
        pytest.param({"replace_first_body": True}, id="body-changed-in-place"),
        pytest.param({"stop": True}, id="stopped-event"),
        pytest.param({"separate_event": True}, id="separate-turn-same-session"),
        pytest.param(
            {"final_text": "模型最终回复不同"}, id="not-the-model-final-reply"
        ),
        pytest.param({"turn_reason": "cancelled"}, id="cancelled-turn"),
        pytest.param({"config": {"enabled": False}}, id="disabled"),
    ],
)
def test_matching_reply_is_kept_without_complete_deduplication_evidence(options):
    second_result = reply(Plain(TEXT))
    result = asyncio.run(simulate(second_result, **options))
    assert result is second_result
    assert result.chain == [Plain(TEXT)]


def test_tool_clears_shared_result_before_first_send_is_confirmed():
    result = asyncio.run(
        simulate(reply(Plain(TEXT)), clear_result_before_confirmation=True)
    )
    assert result is None or result.chain == []


def test_other_task_cannot_confirm_the_pending_reply():
    async def scenario():
        plugin = ToolReplyDedupe(SimpleNamespace())
        event = Event()
        run = SimpleNamespace(run_end_reason="completed")
        await plugin.on_agent_begin(event, run)
        event.set_result(reply(Plain(TEXT)))
        await plugin.before_send(event)
        event.clear_result()

        await finish_tool(plugin, event)
        await asyncio.create_task(plugin.after_send(event))
        await plugin.on_agent_done(
            event, run, LLMResponse(role="assistant", completion_text=TEXT)
        )
        final = reply(Plain(TEXT))
        event.set_result(final)
        await plugin.before_send(event)
        assert final.chain == [Plain(TEXT)]

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("components", "content_type"),
    [
        pytest.param(
            [Plain(TEXT + "。视频已经上传。")],
            ResultContentType.LLM_RESULT,
            id="new-text",
        ),
        pytest.param(
            [Plain(TEXT), Video("test.mp4")], ResultContentType.LLM_RESULT, id="media"
        ),
        pytest.param(
            [At(qq=22), Plain(TEXT)],
            ResultContentType.LLM_RESULT,
            id="different-mention",
        ),
        pytest.param(
            [Plain(TEXT)], ResultContentType.GENERAL_RESULT, id="ordinary-plugin-reply"
        ),
        pytest.param([Plain(TEXT)], ResultContentType.STREAMING_RESULT, id="streaming"),
        pytest.param(
            [Plain(TEXT)], ResultContentType.STREAMING_FINISH, id="streaming-finish"
        ),
    ],
)
def test_non_duplicate_result_is_left_untouched(components, content_type):
    second_result = reply(*components, content_type=content_type)
    result = asyncio.run(simulate(second_result))
    assert result is second_result
    assert result.chain == components


@pytest.mark.parametrize("error", [True, False])
def test_last_tool_failure_disarms_prior_success(error):
    async def scenario():
        event = Event()
        run = SimpleNamespace(run_end_reason="completed")
        plugin = ToolReplyDedupe(SimpleNamespace())
        await plugin.on_agent_begin(event, run)
        event.set_result(reply(Plain(TEXT)))
        await plugin.before_send(event)
        await plugin.after_send(event)
        await finish_tool(plugin, event)
        await plugin.on_tool_respond(
            event, TOOL, {}, CallToolResult(content=[], isError=True) if error else None
        )
        await plugin.on_agent_done(
            event, run, LLMResponse(role="assistant", completion_text=TEXT)
        )
        event.set_result(reply(Plain(TEXT)))
        await plugin.before_send(event)
        assert event.get_result().chain == [Plain(TEXT)]

    asyncio.run(scenario())


@pytest.mark.parametrize("first_outcome", [True, None])
def test_failed_direct_send_cannot_contribute_a_receipt_to_a_later_call(first_outcome):
    async def scenario():
        event = Event()
        run = SimpleNamespace(run_end_reason="completed")
        plugin = ToolReplyDedupe(SimpleNamespace())
        await plugin.on_agent_begin(event, run)
        event.set_extra(DIRECT_RECEIPTS, [TEXT])
        await plugin.on_tool_respond(
            event,
            TOOL,
            {},
            CallToolResult(content=[], isError=True) if first_outcome else None,
        )
        await finish_tool(plugin, event)
        await plugin.on_agent_done(
            event, run, LLMResponse(role="assistant", completion_text=TEXT)
        )
        event.set_result(reply(Plain(TEXT)))
        await plugin.before_send(event)
        assert event.get_result().chain == [Plain(TEXT)]

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "case",
    [
        "missing-result",
        "unconfirmed",
        "wrong-call",
        "different-body",
        "other-at",
        "media",
    ],
)
def test_failure_does_not_suppress_text_with_incomplete_evidence(case):
    async def scenario():
        text = "我现在就发给你。"
        final = text.replace("现在", "马上")
        event = Event()
        run = SimpleNamespace(run_end_reason="completed", messages=[])
        plugin = ToolReplyDedupe(SimpleNamespace())
        await plugin.on_agent_begin(event, run)
        event.set_result(reply(Plain(text)))
        await plugin.before_send(event)
        if case != "unconfirmed":
            await plugin.after_send(event)
        event.clear_result()
        run.messages.extend(
            [
                SimpleNamespace(
                    role="assistant",
                    content=text if case != "different-body" else "其他工具的消息",
                    tool_calls=[SimpleNamespace(id="call", function=TOOL)],
                ),
                SimpleNamespace(
                    role="tool",
                    tool_call_id="other" if case == "wrong-call" else "call",
                ),
            ]
        )
        await plugin.on_tool_respond(
            event,
            TOOL,
            {},
            None
            if case == "missing-result"
            else CallToolResult(content=[], isError=True),
        )
        await plugin.on_agent_done(
            event, run, LLMResponse(role="assistant", completion_text=final)
        )
        output = reply(Plain(final))
        if case == "media":
            output.chain.append(Image.fromURL("https://example.org/a.png"))
        if case == "other-at":
            output.chain.insert(0, At(qq=22))
        event.set_result(output)
        original = list(output.chain)
        await plugin.before_send(event)
        assert output.chain == original

    asyncio.run(scenario())


@pytest.mark.parametrize("threshold", [0.85, 1.0])
def test_short_interior_insertion_and_strict_mode(threshold):
    first = "这次画的插图看起来很漂亮，尤其是远处的小桥和河面上泛起的波纹。\n你是准备把这幅画挂到客厅吗？"
    second = first.replace("插图", "风景类插图")

    async def scenario():
        plugin = ToolReplyDedupe(SimpleNamespace(), {"similarity_threshold": threshold})
        event = Event()
        run = SimpleNamespace(run_end_reason="completed")
        await plugin.on_agent_begin(event, run)
        event.set_result(reply(Plain(first)))
        await plugin.before_send(event)
        await plugin.after_send(event)
        event.clear_result()
        await finish_tool(plugin, event)
        await plugin.on_agent_done(
            event, run, LLMResponse(role="assistant", completion_text=second)
        )
        final = reply(Plain(second))
        event.set_result(final)
        await plugin.before_send(event)
        assert final.chain == ([] if threshold < 1.0 else [Plain(second)])

    asyncio.run(scenario())


def test_short_text_with_different_wording_is_not_fuzzy_dropped():
    async def scenario():
        plugin = ToolReplyDedupe(SimpleNamespace())
        event = Event()
        run = SimpleNamespace(run_end_reason="completed")
        await plugin.on_agent_begin(event, run)

        event.set_result(reply(Plain("好耶收到啦")))
        await plugin.before_send(event)
        await plugin.after_send(event)
        event.clear_result()
        await finish_tool(plugin, event)

        await plugin.on_agent_done(
            event, run, LLMResponse(role="assistant", completion_text="好耶发完啦")
        )
        final_result = reply(Plain("好耶发完啦"))
        event.set_result(final_result)
        await plugin.before_send(event)
        return final_result

    result = asyncio.run(scenario())
    assert result.chain == [Plain("好耶发完啦")]
