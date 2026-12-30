"""Evidence about presentation order, never a substitute for a send receipt."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TurnEvidence:
    narrations: tuple[str, ...] = ()
    followed_up: bool = False


def message_count(run_context: object) -> int:
    messages = getattr(run_context, "messages", None)
    return len(messages) if isinstance(messages, list) else 0


def _narration(message: object) -> str:
    body = getattr(message, "content", None)
    if isinstance(body, list):
        parts = [p for p in body if getattr(p, "type", "") != "think"]
        if len(parts) != 1 or getattr(parts[0], "type", "") != "text":
            return ""
        body = getattr(parts[0], "text", None)
    return body.strip() if isinstance(body, str) else ""


def _new_user_input(message: object) -> bool:
    if getattr(message, "role", None) != "user":
        return False
    # In AstrBot 4.30 both accepted steering and tool-produced images carry
    # _turn_continuation. Only an image-only tool continuation is unambiguous.
    body = getattr(message, "content", None)
    return not (
        getattr(message, "_turn_continuation", False)
        and isinstance(body, list)
        and body
        and all(getattr(part, "type", None) == "image_url" for part in body)
    )


def tool_evidence(
    run_context: object, start: int, last_tool: str, *, require_latest: bool = False
) -> TurnEvidence:
    """Find ordered tool-call narrations appended by this Agent run.

    A fast tool can finish while its preceding message is still in the Core
    presentation queue. Only accept an assistant tool call with a matching tool
    result ID in this run. Never inspect arguments, tool output or prior turns.
    """
    messages = getattr(run_context, "messages", None)
    if not isinstance(messages, list) or not 0 <= start < len(messages):
        return TurnEvidence()
    current = messages[start:]
    if any(_new_user_input(m) for m in current):
        # A new user request can be steered into a running Agent without a
        # second on_agent_begin. Do not deduplicate across that boundary.
        return TurnEvidence(followed_up=True)

    results: set[str] = set()
    narrations: list[str] = []
    # Each result must belong to the preceding batch, even if a provider
    # reuses a call ID. Only the latest batch can attest to the last callback.
    latest = True
    for message in reversed(current):
        role = getattr(message, "role", "")
        if role == "tool":
            call_id = getattr(message, "tool_call_id", None)
            if isinstance(call_id, str) and call_id:
                results.add(call_id)
            continue
        calls = getattr(message, "tool_calls", None)
        if role != "assistant" or not calls:
            continue
        if not any(
            isinstance(getattr(call, "id", None), str)
            and call.id in results
            and (
                not latest
                or getattr(getattr(call, "function", None), "name", None) == last_tool
            )
            for call in calls
        ):
            return TurnEvidence()
        results.clear()
        text = _narration(message)
        if latest and require_latest and not text:
            # A silent failed call must not borrow an earlier tool's text.
            return TurnEvidence()
        latest = False
        if text:
            narrations.append(text)
    return TurnEvidence(tuple(reversed(narrations)))
