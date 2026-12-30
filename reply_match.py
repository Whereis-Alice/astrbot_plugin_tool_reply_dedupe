"""Compare a confirmed send with a later final reply, in that order."""

import re
from dataclasses import dataclass
from difflib import SequenceMatcher

MIN_FUZZY_LENGTH = 8
MIN_COVERAGE = 0.95
# Bound SequenceMatcher's work on the event loop, even for repetitive input.
MAX_FUZZY_LENGTH = 1024
_PUNCTUATION = str.maketrans("", "", ".,，。!！?？;；:：、~～…·\"'“”‘’()（）[]【】")
_BREAK = re.compile(r"[\r\n.,，。!！?？;；:：、…]+")
# Compare these *before* stripping punctuation. A decimal point, a URL path,
# or a single negation can change a tool result without changing its ratio much.
_DETAIL = re.compile(
    r"https?://[^\s，。！？；、]+"
    r"|[+−-]?\d+(?:[.,:/-]\d+)*(?:[%％℃°]|[a-zA-Z]+|[年月日时分秒元次张个])?"
    r"|[零一二三四五六七八九十百千万两]{1,16}[年月日点时分秒元次张个]"
    r"|[前昨今明后][天晚日]|[上下]午|凌晨|周[一二三四五六日天]"
    r"|[不没未无否]|成功|失败|错误|超时|取消|完成|正在|已发送|已上传|拒绝|允许"
    r"|\b(?:not|no|failed|success|error|cancelled)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Match:
    duplicate: bool
    reason: str
    ratio: float | None = None
    coverage: float | None = None

    def describe(self, threshold: float) -> str:
        detail = self.reason
        if self.ratio is not None:
            detail += f" · 相似度 {self.ratio:.6f} · 阈值 {threshold}"
        if self.coverage is not None:
            detail += (
                f" · 最终正文覆盖率 {self.coverage:.6f}"
                f" · 覆盖率要求 {max(threshold, MIN_COVERAGE)}"
            )
        return detail


def normalize_for_compare(text: str) -> str:
    return "".join(text.translate(_PUNCTUATION).split()).lower()


def _boundaries(text: str) -> set[int]:
    """Map clause boundaries to offsets in the normalized text."""
    offsets = {0}
    pos = 0
    for clause in _BREAK.split(text):
        pos += len(normalize_for_compare(clause))
        offsets.add(pos)
    return offsets


def compare(sent: str, final: str, threshold: float) -> Match:
    """Only a shorter final reply can benefit from directional coverage."""
    if sent == final:
        return Match(True, "正文一致", 1.0)
    if threshold >= 1.0:
        return Match(False, "严格模式下正文不同")
    left, right = normalize_for_compare(sent), normalize_for_compare(final)
    if not left or not right:
        return Match(False, "规范化后正文为空")
    if _DETAIL.findall(sent) != _DETAIL.findall(final):
        return Match(False, "数值、链接或关键状态变化")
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
    inserted = False
    for operation, i, end_i, j, end_j in matcher.get_opcodes():
        if operation == "equal":
            continue
        if operation == "delete":
            omissions.append((i, end_i, j))
            continue
        # A new result attached to a long repeat can still score > 0.99.
        # Only small insertions inside a clause or single-character wording
        # changes are eligible. Never drop a newly inserted clause or suffix.
        if operation == "insert":
            inserted = True
            if end_j - j <= 3 and right_breaks.isdisjoint(range(j, end_j + 1)):
                continue
        elif (
            end_i - i == end_j - j == 1
            and j > 0
            and end_j < len(right)
            and not (j in right_breaks and end_j in right_breaks)
        ):
            continue
        return Match(False, "最终正文有新增或改写内容", ratio)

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
