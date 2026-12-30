"""Check the source of queued text without accessing the tool payload."""

from types import SimpleNamespace as NS

import pytest

from turn_evidence import TurnEvidence, message_count, tool_evidence


def call(text, name="label", call_id="a"):
    return NS(
        role="assistant",
        content=text,
        tool_calls=[NS(function=NS(name=name), id=call_id)],
    )


class Result:
    role = "tool"

    def __init__(self, call_id):
        self.tool_call_id = call_id

    @property
    def content(self):
        pytest.fail("Tool output must never be inspected")


def test_queued_narrations_are_ordered_and_limited_to_this_run():
    ctx = NS(messages=[call("earlier run"), Result("a"), NS(role="user")])
    start = message_count(ctx)
    ctx.messages.extend(
        [
            call("first", "query"),
            Result("a"),
            call([NS(type="think"), NS(type="text", text=" second ")], call_id="b"),
            Result("b"),
            NS(role="user", _turn_continuation=True, content=[NS(type="image_url")]),
            NS(role="assistant", content="final"),
        ]
    )
    assert tool_evidence(ctx, start, "label") == TurnEvidence(("first", "second"))
    assert tool_evidence(ctx, len(ctx.messages), "label") == TurnEvidence()
    assert tool_evidence(ctx, len(ctx.messages) + 1, "label") == TurnEvidence()


@pytest.mark.parametrize(
    "records",
    [
        [call("text")],
        [call("text"), Result("b")],
        [call("text", name="other"), Result("a")],
        [Result("a"), call("text")],
        [call("text"), call("other"), Result("a")],
        [call([NS(type="image_url")]), Result("a")],
        [call([NS(type="think")]), Result("a")],
        [call([NS(type="text", text="x")] * 2), Result("a")],
        [call("text", call_id=None), Result(None)],
        [call("text", call_id=""), Result("")],
    ],
)
def test_unverified_calls_do_not_supply_a_queued_candidate(records):
    assert tool_evidence(NS(messages=records), 0, "label") == TurnEvidence()


@pytest.mark.parametrize("continued", [False, True])
def test_user_steering_is_a_boundary_even_if_the_core_marks_it_as_continued(continued):
    ctx = NS(
        messages=[
            call("earlier reply"),
            Result("a"),
            NS(
                role="user",
                _turn_continuation=continued,
                content=[NS(type="text", text="more")],
            ),
        ]
    )
    assert tool_evidence(ctx, 0, "label") == TurnEvidence(followed_up=True)


@pytest.mark.parametrize("last_text", ["", None, [NS(type="image_url")]])
def test_failed_tool_cannot_borrow_an_earlier_promise(last_text):
    ctx = NS(
        messages=[
            call("earlier text"),
            Result("a"),
            call(last_text, call_id="b"),
            Result("b"),
        ]
    )
    assert tool_evidence(ctx, 0, "label", require_latest=True) == TurnEvidence()
