"""Safety boundaries for comparing two bodies within one confirmed tool turn."""

from difflib import SequenceMatcher

import pytest

from reply_match import MAX_FUZZY_LENGTH, compare, normalize_for_compare

# Synthetic messages with the same edit positions as the reported split reply.
HEAD = "这张图已经排好了，下一步再看细节。"
MIDDLE = "来，先给你看看预览图，"
TAIL = "看完记得收好原图，先放进收藏夹里吧。"
SENT = HEAD + "\n" + MIDDLE + TAIL
FINAL = HEAD + "\n" + TAIL.replace("先", "就")


def test_shortened_reply_compares_in_delivery_order_without_rounding():
    match = compare(SENT, FINAL, 0.85)
    assert match.ratio == pytest.approx(60 / 71)
    assert match.ratio < 0.85
    assert match.coverage == pytest.approx(30 / 31)
    assert match.duplicate
    assert not compare(FINAL, SENT, 0.85).duplicate
    assert not compare(SENT, FINAL, 0.97).duplicate
    assert not compare(SENT, FINAL, 1.0).duplicate
    assert compare(SENT, SENT, 1.0).duplicate


@pytest.mark.parametrize(
    "sent, final",
    [
        (SENT, FINAL.replace("好", "下")),  # Coverage only 29/31.
        (SENT.replace("图，", "图"), FINAL),  # Deletion ends inside a clause.
        (SENT, FINAL.replace("。\n", "")),  # No boundary at the join.
        (SENT, TAIL),  # Only a suffix.
        (SENT, HEAD),  # Only a prefix.
        (SENT, FINAL + "已上传。"),
        (SENT, FINAL.replace("就", "不")),
        (SENT, FINAL.replace("就", "就请")),
        (SENT, FINAL.replace("原图", "文档")),
    ],
)
def test_shared_fragments_alone_do_not_prove_a_shortened_repeat(sent, final):
    assert not compare(sent, final, 0.85).duplicate


@pytest.mark.parametrize(
    "old, new",
    [
        ("12.5 元", "125 元"),
        ("明早七点", "明早九点"),
        ("定于今天发出", "定于明天发出"),
        ("10:30", "10:35"),
        ("第 2 张", "第 3 张"),
        ("https://example.org/A", "https://example.org/a"),
        ("上传成功", "上传失败"),
        ("可以发送", "不可以发送"),
        ("已经寄出", "还未寄出"),
        ("上海", "北京"),
        ("文件列表", "文件列表，补传"),
        ("发送附件", "暂缓发送附件"),
        ("请按原计划处理", "请按原计划处理后再发"),
    ],
)
def test_protect_changed_results_even_in_otherwise_identical_long_text(old, new):
    sent = HEAD + old + "，" + TAIL
    final = HEAD + new + "，" + TAIL
    ratio = SequenceMatcher(
        None, normalize_for_compare(sent), normalize_for_compare(final)
    ).ratio()
    assert ratio >= 0.85
    assert not compare(sent, final, 0.85).duplicate


@pytest.mark.parametrize("added", ["好", "提醒", "还有新的说明"])
def test_short_appendix_or_preface_is_preserved(added):
    assert not compare(SENT, SENT + added, 0.85).duplicate
    assert not compare(SENT, added + SENT, 0.85).duplicate


def test_normalization_short_text_and_strict_mode():
    assert compare("收到！", " 收 到。", 0.85).duplicate
    assert not compare("收到！", "收到。", 1.0).duplicate
    assert not compare("好的收到了", "好的发到了", 0.5).duplicate
    assert not compare("？", "！", 0.85).duplicate
    assert compare("？", "？", 1.0).duplicate


def test_long_text_keeps_linear_checks_without_sequence_matching(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("an oversized body must not enter SequenceMatcher")

    monkeypatch.setattr("reply_match.SequenceMatcher", unexpected)
    long_text = "文" * (MAX_FUZZY_LENGTH + 1)
    assert compare(long_text, long_text, 1.0).duplicate
    assert compare(long_text, long_text + "。", 0.85).duplicate
    assert not compare(long_text, long_text + "补充", 0.85).duplicate
