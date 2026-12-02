from dataclasses import replace
from types import SimpleNamespace

import pytest

import agent_advanced
import agent_baseline
from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import estimate_tokens


def test_confidence_threshold_changes_persistence(tmp_path, monkeypatch):
    monkeypatch.delenv("LAB_MEMORY_DECAY_TURNS", raising=False)
    config = load_config(tmp_path)
    question = "Tôi đang ở đâu?"
    for name, threshold, uncertain_is_saved in (("strict", 0.7, False), ("lenient", 0.3, True)):
        setting = replace(config, state_dir=tmp_path / name, confidence_threshold=threshold)
        agent = AdvancedAgent(setting, force_offline=True)
        agent.reply("reader", "learn", "Tôi sống ở Pleiku. Có lẽ tôi đang sống ở Cao Bằng.")
        profile = agent.profile_store.read_text("reader")
        assert ("Cao Bằng" in profile) == uncertain_is_saved
        assert ("Pleiku" in profile) != uncertain_is_saved
        answer = AdvancedAgent(setting, force_offline=True).reply("reader", "recall", question)["response"]
        assert ("Cao Bằng" in answer) == uncertain_is_saved
        assert ("Pleiku" in answer) != uncertain_is_saved
        agent.reply("reader", "learn", "Tôi đang sống ở Sa Đéc.")
        assert "Sa Đéc" in agent.profile_store.read_text("reader")


def test_decay_counts_user_turns_and_persists_after_restart(tmp_path, monkeypatch):
    config = load_config(tmp_path)
    question = "Tôi tên gì và đang ở đâu?"
    for idle_limit in (0, 2):
        monkeypatch.setenv("LAB_MEMORY_DECAY_TURNS", str(idle_limit))
        setting = replace(config, state_dir=tmp_path / str(idle_limit))
        agent = AdvancedAgent(setting, force_offline=True)
        agent.reply("reader", "learn", "Tôi tên là Như Quỳnh. Tôi đang sống ở Sa Đéc.")
        for _ in range(4):
            agent.reply("other", "learn", "Xin chào.")
        answer = agent.reply("reader", "learn", question)["response"]  # Turn 2
        assert "Như Quỳnh" in answer and "Sa Đéc" in answer
        agent.reply("reader", "learn", "Tôi đang sống ở Sa Đéc.")  # Refresh location at turn 3
        restarted = AdvancedAgent(setting, force_offline=True)
        answer = restarted.reply("reader", "fresh", question)["response"]  # Turn 4
        assert "Sa Đéc" in answer
        assert ("Như Quỳnh" in answer) == (idle_limit == 0)
        assert ("Như Quỳnh" in restarted.profile_store.read_text("reader")) == (idle_limit == 0)
        same_thread = agent.reply("reader", "learn", question)["response"]  # Turn 5
        assert "Sa Đéc" in same_thread
        assert ("Như Quỳnh" in same_thread) == (idle_limit == 0)


def test_live_routes_both_agents_and_compares_offline(tmp_path, monkeypatch):
    monkeypatch.delenv("LAB_MEMORY_DECAY_TURNS", raising=False)
    config = replace(load_config(tmp_path), live_mode=True, compact_threshold_tokens=35, compact_keep_messages=2)
    prompts = []
    selected_models = []

    class StubProvider:
        def invoke(self, messages):
            prompts.append(messages)
            return SimpleNamespace(content=[{"type": "text", "text": "Phản hồi từ provider giả lập."}])

    def build(selected_model):
        selected_models.append(selected_model)
        return StubProvider()

    monkeypatch.setattr(agent_advanced, "build_chat_model", build)
    monkeypatch.setattr(agent_baseline, "build_chat_model", build)
    baseline = BaselineAgent(config)
    advanced = AdvancedAgent(config)
    offline = AdvancedAgent(replace(config, state_dir=tmp_path / "offline"), force_offline=True)
    assert selected_models == [config.model, config.model]

    fact = "Tôi tên là Như Quỳnh."
    question = "Tôi tên gì?"
    baseline.reply("reader", "learn", fact)
    advanced.reply("reader", "learn", fact)
    offline.reply("reader", "learn", fact)
    note = "Ghi chú dài về cấu trúc báo cáo. " * 40
    advanced.reply("reader", "learn", note)
    assert advanced.compaction_count("learn") > 0
    assert "Tóm tắt lịch sử:" in prompts[-1][0][1]
    same_thread = advanced.reply("reader", "learn", question)
    assert same_thread["response"] == "Phản hồi từ provider giả lập."
    assert "Như Quỳnh" in prompts[-1][0][1].split("Tóm tắt lịch sử:\n", 1)[1]

    baseline.reply("reader", "fresh", question)
    assert prompts[-1] == [("user", question)]
    result = advanced.reply("reader", "fresh", question)
    prompt = prompts[-1]
    assert prompt[-1] == ("user", question)
    assert prompt[0][0] == "system"
    assert "Như Quỳnh" in prompt[0][1]
    assert advanced.prompt_token_usage("fresh") == sum(estimate_tokens(text) for _, text in prompt)
    assert result["response"] == "Phản hồi từ provider giả lập."
    assert "Như Quỳnh" in offline.reply("reader", "fresh", question)["response"]


def test_provider_failure_does_not_commit_advanced_turn(tmp_path, monkeypatch):
    monkeypatch.delenv("LAB_MEMORY_DECAY_TURNS", raising=False)
    config = replace(load_config(tmp_path), live_mode=True)
    calls = []

    class StubProvider:
        def invoke(self, messages):
            calls.append(messages)
            if len(calls) == 1:
                raise RuntimeError("provider unavailable")
            return SimpleNamespace(content="OK")

    monkeypatch.setattr(agent_advanced, "build_chat_model", lambda _: StubProvider())
    agent = AdvancedAgent(config)
    message = "Tôi tên là Như Quỳnh."
    with pytest.raises(RuntimeError, match="provider unavailable"):
        agent.reply("reader", "learn", message)
    assert agent.memory_file_size("reader") == 0
    assert agent.token_usage("learn") == agent.prompt_token_usage("learn") == 0

    assert agent.reply("reader", "learn", message)["response"] == "OK"
    assert calls[0] == calls[1]
    assert agent.token_usage("learn") == estimate_tokens(message) + estimate_tokens("OK")
    assert "Như Quỳnh" in agent.profile_store.read_text("reader")
