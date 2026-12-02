from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore


def make_config(tmp_path: Path):
    return replace(
        load_config(tmp_path),
        state_dir=tmp_path / "state",
        compact_threshold_tokens=120,
        compact_keep_messages=4,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("Reader") == ""
    path = store.write_text("Reader", "Quảng Ngãi, Quảng Ngãi")
    other_path = store.write_text("reader", "Pleiku")
    assert path.name == other_path.name == "User.md"
    assert path != other_path
    assert store.edit_text("Reader", "Quảng Ngãi", "Sa Đéc")
    assert not store.edit_text("Reader", "Cao Bằng", "Vinh")
    reopened = UserProfileStore(store.root_dir)
    assert reopened.read_text("Reader") == "Sa Đéc, Quảng Ngãi"
    assert reopened.read_text("reader") == "Pleiku"


def test_compact_trigger(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    manager = CompactMemoryManager(config.compact_threshold_tokens, config.compact_keep_messages)
    manager.append("long", "user", "Tôi tên là Nhật Vy.")
    notes = [f"Ghi chú {i}. " + "Trao đổi về cấu trúc dữ liệu. " * 45 for i in range(8)]
    for note in notes:
        manager.append("long", "user", note)
    context = manager.context("long")
    assert context["compactions"] >= 2
    assert "Nhật Vy" in context["summary"]
    assert context["messages"] == [{"role": "user", "content": note} for note in notes[-4:]]
    assert manager.context("fresh") == {"messages": [], "summary": "", "compactions": 0}


def test_cross_session_recall(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    question = "Tôi tên gì và đang ở đâu?"
    for agent in (baseline, advanced):
        agent.reply("reader", "learn", "Tôi tên là Nhật Vy. Tôi đang sống ở Pleiku.")
        agent.reply("reader", "learn", "Tôi không còn ở Pleiku, giờ tôi chuyển sang sống ở Sa Đéc.")
        answer = agent.reply("reader", "learn", question)["response"]
        assert "Nhật Vy" in answer and "Sa Đéc" in answer and "Pleiku" not in answer

    assert "Nhật Vy" not in baseline.reply("reader", "fresh", question)["response"]
    restarted = AdvancedAgent(config, force_offline=True)
    answer = restarted.reply("reader", "fresh", question)["response"]
    assert "Nhật Vy" in answer and "Sa Đéc" in answer and "Pleiku" not in answer
    other_answer = restarted.reply("other", "fresh", question)["response"]
    assert "Nhật Vy" not in other_answer and "Sa Đéc" not in other_answer


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    for index in range(15):
        message = f"Lượt {index}. " + "Tài liệu mô tả cách sắp xếp các mục trong báo cáo. " * 21
        baseline.reply("reader", "long", message)
        advanced.reply("reader", "long", message)

    assert advanced.compaction_count("long") > 0
    assert baseline.compaction_count("long") == 0
    assert 0 < advanced.prompt_token_usage("long") < baseline.prompt_token_usage("long")
    assert advanced.token_usage("long") == baseline.token_usage("long")
