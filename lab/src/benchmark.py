from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def _match_count(answer: str, expected: list[str]) -> int:
    normalized = unicodedata.normalize("NFC", answer).casefold()
    return sum(unicodedata.normalize("NFC", item).casefold() in normalized for item in expected)


def recall_points(answer: str, expected: list[str]) -> float:
    matches = _match_count(answer, expected)
    if not matches:
        return 0.0
    return 1.0 if matches == len(expected) else 0.5


def heuristic_quality(answer: str, expected: list[str]) -> float:
    return 5 * _match_count(answer, expected) / len(expected) if expected else 0.0


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    users = {conversation["user_id"] for conversation in conversations}
    initial_bytes = sum(agent.memory_file_size(user) for user in users)
    threads = []
    recalls = []
    qualities = []

    for index, conversation in enumerate(conversations):
        user = conversation["user_id"]
        training = f"{index}:train"
        threads.append(training)
        for message in conversation["turns"]:
            agent.reply(user, training, message)
        for question_index, question in enumerate(conversation["recall_questions"]):
            thread = f"{index}:recall:{question_index}"
            threads.append(thread)
            answer = agent.reply(user, thread, question["question"])["response"]
            expected = question["expected_contains"]
            recalls.append(recall_points(answer, expected))
            qualities.append(heuristic_quality(answer, expected))

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(thread) for thread in threads),
        prompt_tokens_processed=sum(agent.prompt_token_usage(thread) for thread in threads),
        recall_score=mean(recalls) if recalls else 0.0,
        response_quality=mean(qualities) if qualities else 0.0,
        memory_growth_bytes=sum(agent.memory_file_size(user) for user in users) - initial_bytes,
        compactions=sum(agent.compaction_count(thread) for thread in threads),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    headers = [
        "Agent", "Agent tokens only", "Prompt tokens processed", "Cross-session recall",
        "Response quality", "Memory growth (bytes)", "Compactions",
    ]
    values = [
        (
            row.agent_name, row.agent_tokens_only, row.prompt_tokens_processed,
            f"{row.recall_score:.3f}", f"{row.response_quality:.3f}",
            row.memory_growth_bytes, row.compactions,
        )
        for row in rows
    ]
    table = [headers, ["---"] * len(headers), *values]
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in table)


def main() -> None:
    config = load_config(Path(__file__).resolve().parents[2])
    suites = (
        ("Standard", "conversations.json"),
        ("Long-Context Stress", "advanced_long_context.json"),
    )
    for title, filename in suites:
        conversations = load_conversations(config.data_dir / filename)
        rows = []
        for name, agent_class in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
            with TemporaryDirectory() as state_dir:
                suite_config = replace(config, state_dir=Path(state_dir))
                agent = agent_class(suite_config, force_offline=True)
                rows.append(run_agent_benchmark(name, agent, conversations, suite_config))
        print(title)
        print(format_rows(rows))
        print()


if __name__ == "__main__":
    main()
