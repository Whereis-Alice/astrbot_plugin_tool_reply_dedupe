"""Safety boundaries for comparing two bodies within one confirmed tool turn."""

from difflib import SequenceMatcher

import pytest

from reply_match import MAX_FUZZY_LENGTH, SplitProof, compare, normalize_for_compare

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


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("你明天去上海取回原件", "你明天去北京取回原件"),
        ("你明天去南京取回原件", "你明天去北京取回原件"),
        ("我约在南门见面再进去", "我约在北门见面再进去"),
        ("你可以打开这个开关了", "你可以关掉这个开关了"),
        ("你已经获得临时访问权限了", "你已经失去临时访问权限了"),
        ("现在温度超过设定的限制了", "现在温度低于设定的限制了"),
        ("打印安排在下周正常执行", "打印安排在本周正常执行"),
        ("这道题的答案是甲请记住", "这道题的答案是乙请记住"),
        ("现在文件是公开可查看的", "现在文件是私密可查看的"),
        ("请把附件发给小周再确认", "请把附件发给小吴再确认"),
        ("这边已经允许上传文件了", "这边已经禁止上传文件了"),
        ("你可以现在提交这份申请", "你可以暂缓提交这份申请"),
        ("设置为自动保存文档就好", "设置为手动保存文档就好"),
        ("文件保存到了东区的目录", "文件保存到了西区的目录"),
        ("今天真的可以提交了吗", "今天真的可以提交了吗？"),
        ("请按原计划继续执行", "请按原计划停止执行"),
        ("文件名是 Alice.txt", "文件名是 alice.txt"),
        ("命令参数 mode=1", "命令参数 mode=2"),
        ("今天的总价是三百元整", "今天的总价是四百元整"),
        ("排队序号是第三位请留意", "排队序号是第五位请留意"),
        ("这份数据需要留存七天", "这份数据需要留存九天"),
        ("你确认后直接交给她就行", "你确认后直接交给他就行"),
        ("选甲吧", "选乙吧"),
        ("走东门", "走西门"),
        ("向左", "向右"),
    ],
)
def test_small_fact_changes_cannot_hide_in_a_long_message(old, new):
    head = "我已经检查过你刚才给我的材料，下面是你还需要注意的部分。"
    tail = "。后面的内容和之前完全相同，有什么问题随时联系我。"
    left, right = head + old + tail, head + new + tail
    assert SequenceMatcher(None, left, right).ratio() > 0.94
    assert not compare(left, right, 0.85).duplicate


@pytest.mark.parametrize(
    "prefix",
    ["山脚下还有条小河。", "我查到的位置是山脚的小河。", "The view is nice. "],
)
def test_localized_rewording_can_repeat_even_with_unchanged_details(prefix):
    left = prefix + "中间那片云雾环绕着山峰，旁边有几只小鸟轻轻地从湖面飞过。"
    right = left.replace("云雾", "轻烟")
    match = compare(left, right, 0.85)
    assert match.duplicate
    assert match.local_coverage == pytest.approx(9 / 11)
    assert "多字改写相似度要求 0.9" in match.describe(0.85)
    assert not compare(left, right, 0.99).duplicate
    assert not compare(left, right, 1.0).duplicate


@pytest.mark.parametrize(
    "changed",
    ["云雾笼罩着山峰", "整片都是云雾", "这片云雾", "云雾"],
)
def test_large_or_boundary_changes_in_a_clause_are_preserved(changed):
    left = SENT + changed + "。" + TAIL
    assert not compare(left, left.replace("云雾", "轻烟"), 0.85).duplicate


def test_plain_english_capitalization_is_cosmetic_but_links_and_code_are_not():
    assert compare("Thanks for your help.", "thanks for your help!", 0.85).duplicate
    assert not compare("https://example.org/A", "https://example.org/a", 0.85).duplicate
    assert not compare("run \x60Foo\x60 now", "run \x60foo\x60 now", 0.85).duplicate


@pytest.mark.parametrize(
    ("new", "expected"),
    [
        (HEAD + "今天上传失败了。", "今天上传失败了。"),
        ("今天上传失败了。" + TAIL, "今天上传失败了。"),
        (HEAD + TAIL + "文件位置有更新。", "文件位置有更新。"),
        ("文件位置有更新。" + HEAD + TAIL, "文件位置有更新。"),
        (HEAD + "今天上传失败了。" + TAIL, "今天上传失败了。"),
        (HEAD + TAIL, None),
        (HEAD, None),
        (TAIL, None),
        (HEAD + "。", None),
        (HEAD + "https://example.org/", None),
        ("这是新内容" + TAIL, None),
        (HEAD + "打开 \x60code\x60", None),
    ],
)
def test_segment_update_needs_exact_sentence_boundaries(new, expected):
    partition = SplitProof.capture(HEAD + TAIL, TAIL.rstrip("。"))
    assert partition is not None
    assert partition.remainder(new) == expected


def test_unpunctuated_last_packet_can_gain_a_sentence_stop_before_an_update():
    source = HEAD + TAIL.rstrip("。")
    partition = SplitProof.capture(source, TAIL.rstrip("。"))
    assert partition is not None
    assert (
        partition.remainder(source + "。这里还有一条新进展。") == "这里还有一条新进展。"
    )
    assert partition.remainder(source + "继续确认") == TAIL.rstrip("。") + "继续确认"


def test_split_capture_does_not_guess_offsets_or_trim_short_clips():
    assert SplitProof.capture(HEAD + TAIL, "不存在的尾巴") is None
    assert SplitProof.capture(HEAD + TAIL, TAIL[2:]) is None
    assert SplitProof.capture(HEAD + TAIL, HEAD + TAIL) is None
    assert SplitProof.capture("前段，后段", "后段") is None
    split = SplitProof.capture("是的。\n好的。", "好的")
    assert split is not None
    assert split.remainder("是的。\n这是正文更新。") is None


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("我现在就发给你", "我马上就发给你"),
        ("稍等，我立即给你传文件。", "稍等，我这就给你传文件。"),
        ("我现在帮你查天气。", "我立刻就帮你查天气。"),
        ("我马上就去找。", "我立马去找。"),
        ("我这就查一下。", "我现在就查一下。"),
        ("我马上把原图发送给你。", "我现在就把原图发送给你。"),
        ("我现在就帮您发一下。", "我马上帮您发一下。"),
    ],
)
def test_equivalent_promises_need_no_sequence_alignment(monkeypatch, first, second):
    def slow_path(*args, **kwargs):
        pytest.fail("known immediate promises must use only the linear check")

    monkeypatch.setattr("reply_match.SequenceMatcher", slow_path)
    for left, right in [(first, second), (second, first)]:
        for fuzzy in (False, True):
            decision = compare(left, right, 0.85, allow_fuzzy=fuzzy)
            assert decision.duplicate and "即时表达" in decision.reason
            assert not compare(left, right, 1.0, allow_fuzzy=fuzzy).duplicate


@pytest.mark.parametrize(
    "changed",
    [
        "我明天就发给你。",
        "我十分钟后就发给你。",
        "我马上就发给别人。",
        "我现在已经发给你。",
        "我现在不能发给你。",
        "我现在就发给你了。",
        "我马上就发给你两张。",
        "我马上就发给你，上传失败了。",
        "我马上就发给你？",
        "我马上就发给你。\n请重新选择收件人。",
    ],
)
def test_nearby_facts_cannot_change_in_a_promise(changed):
    before = HEAD + "我现在就发给你。" + TAIL
    after = HEAD + changed + TAIL
    assert not compare(before, after, 0.85, allow_fuzzy=False).duplicate
    assert not compare(before, after, 0.85).duplicate


@pytest.mark.parametrize(
    "body",
    [
        "我现在就发给你？",
        "你现在就发给我。",
        "我现在就发给你，还是晚点发？",
        "引文“我现在就发给你”。",
        "我现在就发给你。\nhttps://example.org",
        "我现在就发给你。\n\x60print(1)\x60",
        "我现在就发给你。\n我现在就去查。",
    ],
)
def test_reported_failure_does_not_enable_general_fuzzy_matching(monkeypatch, body):
    def slow_path(*args, **kwargs):
        pytest.fail("no generic fuzzy comparison after a reported error")

    monkeypatch.setattr("reply_match.SequenceMatcher", slow_path)
    assert not compare(
        body, body.replace("现在", "马上"), 0.85, allow_fuzzy=False
    ).duplicate
    assert compare(body, body, 0.85, allow_fuzzy=False).duplicate
    assert not compare(SENT, FINAL, 0.85, allow_fuzzy=False).duplicate
