from __future__ import annotations

import re
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path

from vi_text import normalize_text, split_sentences

PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

_FACT_PATTERNS = {
    "name": r"\b(?:mình|tôi|em|tớ) tên (?:là )?(.+)|\btên (?:của )?(?:mình|tôi|em|tớ) là (.+)",
    "location": r"\b(?:mình|tôi|em|tớ) (?:(?:vẫn|đang|hiện|đang sống|hiện sống|sống) )?ở (.+)|\b(?:chuyển (?:sang|đến|về) (?:sống )?ở|hiện (?:đang )?ở) (.+)|\bnơi ở (?:hiện tại )?(?:của (?:mình|tôi) )?là (.+)",
    "profession": r"\b(?:mình|tôi|em|tớ|và) (?:hiện |đang )?làm (?:nghề )?(.+)|\b(?:nghề nghiệp(?: hiện tại)?|nghề của (?:mình|tôi)) (?:thì )?(?:vẫn |hiện )?là (.+)|\b(?:giờ|nay) (?:mình )?chuyển sang (?!sống\b|ở\b)(.+)",
    "response_style": r"\b(?:muốn (?:bạn )?(?:trả lời|câu trả lời)|muốn style trả lời|hãy trả lời|style trả lời (?:cũng )?(?:vẫn )?giữ nguyên:) (.+)",
    "interests": r"\b(?:quan tâm (?:nhiều )?đến|(?:mình|tôi|em|tớ) (?:vẫn )?thích) (.+)",
    "favorite_drink": r"\bđồ uống yêu thích (?:của (?:mình|tôi) )?là (.+)",
    "favorite_food": r"\bmón ăn yêu thích (?:của (?:mình|tôi) )?là (.+)",
    "pet": r"\b(?:mình|tôi|em|tớ) (?:đang )?nuôi (.+)",
}
_VALUE_END = re.compile(
    r"[,;]|\s+(?:chứ không|dù trước|nhưng|để|vì|cho (?:một|startup|công ty)|"
    r"và (?:đang |hiện )?(?:làm|ở|sống)|trong giai đoạn|nữa nhé)\b",
    re.IGNORECASE,
)
_RECALL_FIELDS = {
    "name": r"\btên\b",
    "location": r"\b(?:nơi ở|ở đâu|đang sống|sống (?:ở|tại)|đang ở|còn ở)\b",
    "profession": r"\b(?:nghề|nghề nghiệp|công việc)\b",
    "response_style": r"\b(?:style|kiểu trả lời|cách trả lời)\b",
    "interests": r"\b(?:mối quan tâm|sở thích|quan tâm)\b",
    "favorite_drink": r"\bđồ uống\b",
    "favorite_food": r"\bmón ăn\b",
    "pet": r"\b(?:nuôi|thú cưng)\b",
}


def estimate_tokens(text: str) -> int:
    return (len(text.strip()) + 3) // 4


@dataclass
class UserProfileStore:
    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        # Lowercase hex encodes identity even on case-insensitive filesystems.
        if not user_id:
            raise ValueError("User ID cannot be empty")
        directory = sha256(user_id.encode("utf-8")).hexdigest()
        path = self.root_dir / directory / "User.md"
        if not path.resolve().is_relative_to(self.root_dir.resolve()):
            raise ValueError("Profile path escapes its root")
        return path

    def read_text(self, user_id: str) -> str:
        try:
            return self.path_for(user_id).read_bytes().decode("utf-8")
        except FileNotFoundError:
            return ""

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content.encode("utf-8"))
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        content = self.read_text(user_id)
        if not search_text or search_text not in content:
            return False
        self.write_text(user_id, content.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        try:
            return self.path_for(user_id).stat().st_size
        except FileNotFoundError:
            return 0


def extract_profile_updates(message: str) -> dict[str, str]:
    updates = {}
    for sentence in split_sentences(message):
        lower = sentence.casefold()
        if sentence.endswith("?") or re.search(
            r"\b(?:là gì|ở đâu|tên gì|phải không|như thế nào|nuôi con gì)\b", lower
        ):
            continue
        if lower.startswith(("nếu ", "tạm thời", "nhắc lại", "đặc biệt nhớ")) or re.search(
            r"\b(?:không|à|hả)\s*[.!]?$", lower
        ):
            continue
        # A correction can contain a rejected clause before the new assertion.
        for clause in re.split(r"[,;]\s*(?=(?:giờ|nay|hiện|nghề)\b)", sentence, flags=re.I):
            if re.search(r"\b(?:câu đùa|nơi đi họp|hay là|chỉ là nơi|không sống ở)\b", clause, re.I):
                continue
            for key, pattern in _FACT_PATTERNS.items():
                match = re.search(pattern, clause, re.I)
                if not match:
                    continue
                value = next(group for group in match.groups() if group is not None)
                if key != "interests":
                    value = _VALUE_END.split(value, maxsplit=1)[0]
                value = value.strip(" .!,:;")
                if key == "profession" and re.match(r"việc\b", value, re.I):
                    continue
                if key == "interests" and re.match(r"(?:cách|kiểu|style)\b", value, re.I):
                    continue
                if key == "response_style":
                    if re.match(r"(?:(?:mình|tôi) thích\b|còn\b)", value, re.I):
                        continue
                    value = re.sub(r"\bbullet ngắn\b(?! gọn)", "bullet ngắn gọn", value, flags=re.I)
                if value:
                    updates[key] = value
    return updates


def confident_profile_updates(message: str, minimum: float) -> dict[str, str]:
    """Apply a deterministic confidence threshold to each assertion."""
    updates = {}
    for sentence in split_sentences(message):
        uncertain = re.search(
            r"\b(?:có lẽ|hình như|chắc là|chưa chắc|có thể|không chắc)\b",
            sentence,
            re.IGNORECASE,
        )
        confidence = 0.35 if uncertain else 1.0
        if confidence >= minimum:
            updates.update(extract_profile_updates(sentence))
    return updates


def read_facts(text: str) -> dict[str, str]:
    facts = {}
    for line in text.splitlines():
        label, _, value = line.removeprefix("- ").partition(": ")
        for key, field_label in PROFILE_FIELDS.items():
            if label == field_label and value:
                facts[key] = value
                break
    return facts


def format_facts(facts: dict[str, str]) -> str:
    return "\n".join(f"- {PROFILE_FIELDS[key]}: {facts[key]}" for key in PROFILE_FIELDS if key in facts)


def history_facts(messages: list[dict[str, str]], min_confidence: float = 0.0) -> dict[str, str]:
    facts = {}
    for message in messages:
        if message["role"] == "user":
            facts.update(confident_profile_updates(message["content"], min_confidence))
    return facts


def answer_from_facts(message: str, facts: dict[str, str]) -> str:
    query = normalize_text(message).casefold()
    if "?" not in query and not re.search(r"\b(?:nhắc lại|nhớ lại|tóm tắt|là gì|ở đâu)\b", query):
        return "Mình đã đọc tin nhắn."
    keys = [key for key, pattern in _RECALL_FIELDS.items() if re.search(pattern, query)]
    if not keys and re.search(r"\b(?:về mình|về tôi|nhớ gì|mình là ai)\b", query):
        keys = list(PROFILE_FIELDS)
    answer = format_facts({key: facts[key] for key in keys if key in facts})
    return answer or "Mình chưa có thông tin để trả lời."


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    facts = {}
    excerpts = []
    for message in messages:
        content = message["content"]
        if message["role"] == "summary":
            facts.update(read_facts(content))
            excerpts.extend(line[2:] for line in content.splitlines() if line.startswith("> "))
        elif message["role"] == "user":
            updates = confident_profile_updates(content, 1.0)
            facts.update(updates)
            if not updates and content.strip():
                excerpt = normalize_text(content)[:80]
                if excerpt not in excerpts:
                    excerpts.append(excerpt)
    notes = excerpts[-max_items:] if max_items > 0 else []
    return "\n".join(filter(None, [format_facts(facts), *(f"> {note}" for note in notes)]))


@dataclass
class CompactMemoryManager:
    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def append(self, thread_id: str, role: str, content: str) -> None:
        context = self.state.setdefault(thread_id, self.context(thread_id))
        messages = context["messages"]
        messages.append({"role": role, "content": content})
        keep = max(0, self.keep_messages)
        if len(messages) <= keep:
            return
        tokens = estimate_tokens(context["summary"]) + sum(estimate_tokens(item["content"]) for item in messages)
        if tokens <= self.threshold_tokens:
            return
        cutoff = len(messages) - keep
        previous = {"role": "summary", "content": context["summary"]}
        context["summary"] = summarize_messages([previous, *messages[:cutoff]])
        context["messages"] = messages[cutoff:]
        context["compactions"] += 1

    def context(self, thread_id: str) -> dict[str, object]:
        return self.state.get(thread_id, {"messages": [], "summary": "", "compactions": 0})

    def compaction_count(self, thread_id: str) -> int:
        return self.context(thread_id)["compactions"]
