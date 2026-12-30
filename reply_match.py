"""Compare a confirmed send with a later final reply, in that order."""

import re
from bisect import bisect_right
from dataclasses import dataclass
from difflib import SequenceMatcher

MIN_FUZZY_LENGTH = 8
MIN_COVERAGE = 0.95
MIN_REWORD_SIMILARITY = 0.90
MIN_CLAUSE_RETAINED = 0.75
MAX_REWORD_EDIT = 4
# Bound SequenceMatcher's work on the event loop, even for repetitive input.
MAX_FUZZY_LENGTH = 1024
_PUNCTUATION = str.maketrans("", "", ".,，。!！?？;；:：、~～…·\"'“”‘’()（）[]【】")
_BREAK = re.compile(r"[\r\n.,，。!！?？;；:：、…]+")
_FIELD_BREAK = re.compile(r"[\r\n.,，。!！?？;；…]+")
_VERBATIM = ("\x60", "~~~", "://", "|", "=", "\\")
# A time adverb is interchangeable only in the bot's own immediate promise.
# Allow a single change and require identical text on both sides of it.
_PROMISE = re.compile(
    r"(?:^|[，,。！!；;\r\n])[ \t]*我"
    r"(?P<when>(?:现在|马上|立刻|立马|立即)就?|这就)"
    r"(?=(?:把(?:图片|文件|原图|资料|附件))?(?:发送?|传)给"
    r"|给[你您][发传]|帮[你您][查找发传]|去[查找]|[查找]一下)"
)
_QUOTED_OR_QUESTION = ("?", "？", "“", "”", "「", "」", "『", "』", '"', "'")
# Compare these *before* stripping punctuation. A decimal point, a URL path,
# or a single negation can change a tool result without changing its ratio much.
_DETAIL = re.compile(
    r"[a-z_][a-z0-9_]*(?:[./@+-][a-z0-9_]+)*"
    r"|[+−-]?\d+(?:[.,:/-]\d+)*(?:[%％℃°]|[a-zA-Z]+|[年月日时分秒元次张个])?"
    r"|第[零一二三四五六七八九十百千万两]{1,16}"
    r"|[零一二三四五六七八九十百千万两]{1,16}[年月日天周点时分秒元次张个位件份倍折]"
    r"|[前昨今明后][天晚日]|[上下]午|凌晨|[上下本这](?:周|个月|星期)|周[一二三四五六日天]"
    r"|[不没未无否]|成功|失败|错误|超时|取消|完成|正在|已发送|已上传|拒绝|允许"
    r"|开启|关闭|打开|关掉|启用|禁用|停止|通过|驳回|删除|撤回|暂停|暂缓|恢复|禁止"
    r"|更正|改为|公开|私密|私有|授权|撤销|获得|失去|超过|低于|高于|至少|至多|等于",
    re.IGNORECASE,
)
_FIELD = re.compile(
    r"地址|地点|位置|目的地|出发地|收件人|联系人|账号|账号名|姓名|密码|订单|票价"
    r"|金额|余额|价格|状态|版本|日期|时间|收款|付款|[发送寄转交传]给"
    r"|给[你我他她它您][发传]|帮[你我他她它您][查找发传]"
    r"|前往|到达|出发|约在|位于|去往|去[\u4e00-\u9fff]{2}|(?:发|送|寄|转|保存)到"
    r"|答案|结论|序号|编号|设置为|权限|命令|参数|文件名|目录|路径"
)


@dataclass(frozen=True)
class Match:
    duplicate: bool
    reason: str
    ratio: float | None = None
    coverage: float | None = None
    local_coverage: float | None = None
    required_similarity: float | None = None

    def describe(self, threshold: float) -> str:
        detail = self.reason
        if self.ratio is not None:
            detail += f" · 相似度 {self.ratio:.6f} · 阈值 {threshold}"
        if self.coverage is not None:
            detail += (
                f" · 最终正文覆盖率 {self.coverage:.6f}"
                f" · 覆盖率要求 {max(threshold, MIN_COVERAGE)}"
            )
        if self.local_coverage is not None:
            detail += (
                f" · 改写分句保留比例 {self.local_coverage:.6f}"
                f" · 分句要求 {MIN_CLAUSE_RETAINED}"
            )
        if self.required_similarity is not None:
            detail += f" · 多字改写相似度要求 {self.required_similarity}"
        return detail


def normalize_for_compare(text: str) -> str:
    return "".join(text.translate(_PUNCTUATION).split()).lower()


def _same_promise(sent: str, final: str) -> bool:
    if "我" not in sent or abs(len(sent) - len(final)) > 1:
        return False
    first = _PROMISE.search(sent)
    if first is None or any(mark in sent for mark in _QUOTED_OR_QUESTION):
        return False
    second = _PROMISE.match(final, first.start())
    if second is None:
        return False
    return (
        first.start("when") == second.start("when")
        and sent[: first.start("when")] == final[: second.start("when")]
        and sent[first.end() :] == final[second.end() :]
    )


def _details(text: str) -> list[str]:
    # Preserve case in filenames and identifiers, not ordinary English prose.
    return [
        part.lower() if part.isascii() and part.isalpha() else part
        for part in _DETAIL.findall(text)
    ]


def _fields(text: str) -> list[str]:
    # Keep labels together with their values across colons. An unchanged field
    # elsewhere must not force a complete replay for a cosmetic edit.
    return [
        normalize_for_compare(clause)
        for clause in _FIELD_BREAK.split(text)
        if _FIELD.search(clause)
    ]


def _boundary(before: str, after: str) -> bool:
    return before.rstrip(" \t").endswith(("。", "！", "？", "!", "?", "\n")) or (
        after.lstrip(" \t").startswith(("\n", "\r\n"))
    )


@dataclass(frozen=True)
class SplitProof:
    """An exact, sentence-aligned partition observed around the splitter."""

    head: str
    tail: str

    @classmethod
    def capture(cls, source: str, tail: str) -> "SplitProof | None":
        if not tail or len(tail) >= len(source):
            return None
        # Use original offsets, never offsets from punctuation-stripped text.
        body = source if source.endswith(tail) else source.rstrip(".,，。;；:：、")
        if not body.endswith(tail):
            return None
        cut = len(body) - len(tail)
        if not cut or not _boundary(source[:cut], source[cut:]):
            return None
        return cls(source[:cut], source[cut:])

    def remainder(self, final: str) -> str | None:
        """Trim only an exact, already delivered edge. Never edit the middle."""
        whole = self.head + self.tail
        if whole == final or max(len(whole), len(final)) > MAX_FUZZY_LENGTH:
            return None
        if any(mark in whole or mark in final for mark in _VERBATIM):
            return None
        if (
            final.startswith(self.head)
            and final.endswith(self.tail)
            and min(len(normalize_for_compare(s)) for s in (self.head, self.tail))
            >= MIN_FUZZY_LENGTH
        ):
            middle = final[len(self.head) : -len(self.tail)]
            if (
                _boundary(self.head, middle)
                and _boundary(middle, self.tail)
                and normalize_for_compare(middle)
            ):
                return middle.strip()
        for prefix in (whole, self.head):
            if (
                final.startswith(prefix)
                and len(normalize_for_compare(prefix)) >= MIN_FUZZY_LENGTH
            ):
                rest = final[len(prefix) :]
                if (
                    prefix == whole
                    and rest.startswith("。")
                    and normalize_for_compare(rest)
                ):
                    return rest[1:].strip()
                if _boundary(prefix, rest) and normalize_for_compare(rest):
                    return rest.strip()
        for suffix in (whole, self.tail):
            if (
                final.endswith(suffix)
                and len(normalize_for_compare(suffix)) >= MIN_FUZZY_LENGTH
            ):
                rest = final[: -len(suffix)]
                if _boundary(rest, suffix) and normalize_for_compare(rest):
                    return rest.strip()
        return None


def _boundaries(text: str) -> set[int]:
    """Map clause boundaries to offsets in the normalized text."""
    offsets = {0}
    pos = 0
    for clause in _BREAK.split(text):
        pos += len(normalize_for_compare(clause))
        offsets.add(pos)
    return offsets


def _local_coverage(
    changes: list[tuple[int, int]], boundaries: set[int], margin: int
) -> float:
    """Require the same context around an edit on both sides of the comparison.

    Measure changes within each clause so a long unchanged paragraph cannot
    mask the replacement of a whole field, short answer, or sentence.
    """
    offsets = sorted(boundaries)
    changed: dict[int, int] = {}
    for start, end in changes:
        index = bisect_right(offsets, start) - 1
        if index < 0 or index + 1 == len(offsets):
            return 0.0
        lo, hi = offsets[index], offsets[index + 1]
        if min(start - lo, hi - end) < margin:
            return 0.0
        changed[index] = changed.get(index, 0) + end - start
    return min(
        1 - count / (offsets[index + 1] - offsets[index])
        for index, count in changed.items()
    )


def compare(
    sent: str, final: str, threshold: float, *, allow_fuzzy: bool = True
) -> Match:
    """Compare in delivery order. After a tool error only accept proven repeats."""
    if sent == final:
        return Match(True, "正文一致", 1.0)
    if threshold >= 1.0:
        return Match(False, "严格模式下正文不同")
    if any(mark in sent or mark in final for mark in _VERBATIM):
        return Match(False, "链接、代码或表格仅核对原文")
    if max(len(sent), len(final)) <= MAX_FUZZY_LENGTH and _same_promise(sent, final):
        return Match(True, "同一动作仅即时表达不同")
    if not allow_fuzzy:
        return Match(False, "工具报错后正文有其他变化")
    left, right = normalize_for_compare(sent), normalize_for_compare(final)
    if not left or not right:
        return Match(False, "规范化后正文为空")
    if _details(sent) != _details(final):
        return Match(False, "数值、链接或关键状态变化")
    if ("?" in sent or "？" in sent) != ("?" in final or "？" in final):
        return Match(False, "疑问语气变化")
    if left == right:
        return Match(True, "规范化后正文一致", 1.0)
    if min(len(left), len(right)) < MIN_FUZZY_LENGTH:
        return Match(False, "短文本内容不同")
    if max(len(left), len(right)) > MAX_FUZZY_LENGTH:
        return Match(False, "长文本仅核对规范化正文")

    matcher = SequenceMatcher(None, left, right)
    ratio = matcher.ratio()
    right_breaks = _boundaries(final)
    omissions = []
    replacements = []
    inserted = False
    for operation, i, end_i, j, end_j in matcher.get_opcodes():
        if operation == "equal":
            continue
        if operation == "delete":
            omissions.append((i, end_i, j))
            continue
        # Never let a high overall score hide a new clause or a short addendum.
        if operation == "insert":
            inserted = True
            if end_j - j <= 3 and right_breaks.isdisjoint(range(j, end_j + 1)):
                continue
        elif (
            j
            and end_j < len(right)
            and not (j in right_breaks and end_j in right_breaks)
        ):
            replacements.append((i, end_i, j, end_j))
            continue
        return Match(False, "最终正文有新增或改写内容", ratio)

    if _fields(sent) != _fields(final):
        return Match(False, "可能含工具结果字段变化", ratio)

    if replacements:
        widths = [max(b - a, d - c) for a, b, c, d in replacements]
        multiple = max(widths) > 1
        if multiple and (inserted or omissions):
            return Match(False, "同时增删和改写正文", ratio)
        if sum(widths) > MAX_REWORD_EDIT:
            return Match(False, "改写字数较多", ratio)
        # A single connective may change at a clause boundary. Replacing a
        # whole word also needs support on both sides in the same clause.
        margin = 2 if multiple else 0
        local = min(
            _local_coverage(
                [(a, b) for a, b, _, _ in replacements], _boundaries(sent), margin
            ),
            _local_coverage(
                [(c, d) for _, _, c, d in replacements], right_breaks, margin
            ),
        )
        if local < MIN_CLAUSE_RETAINED:
            return Match(False, "分句改动较大", ratio, local_coverage=local)
        if multiple:
            required = max(threshold, MIN_REWORD_SIMILARITY)
            matches = ratio >= required
            return Match(
                matches,
                "分句内局部改写" if matches else "多字改写相似度不足",
                ratio,
                local_coverage=local,
                required_similarity=required,
            )

    if ratio >= threshold:
        return Match(True, "近似重复", ratio)

    # A single omitted interior clause penalizes the symmetric ratio even if
    # nearly every character of the final reply has already been delivered.
    if (
        not inserted
        and len(omissions) == 1
        and len(left) > len(right) >= len(left) * 2 / 3
    ):
        start, end, join = omissions[0]
        left_breaks = _boundaries(sent)
        if (
            start in left_breaks
            and end in left_breaks
            and join in right_breaks
            and min(join, len(right) - join) >= MIN_FUZZY_LENGTH
        ):
            coverage = sum(b.size for b in matcher.get_matching_blocks()) / len(right)
            if coverage >= max(threshold, MIN_COVERAGE):
                return Match(True, "省略中间分句的重复回复", ratio, coverage)
            return Match(False, "最终正文覆盖不足", ratio, coverage)
    return Match(False, "最终正文相似度不足", ratio)
