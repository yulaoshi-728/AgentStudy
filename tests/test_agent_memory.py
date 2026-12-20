from types import SimpleNamespace

from agent_learning import agent as agent_module


def _response(content: str) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content, tool_calls=None)
            )
        ]
    )


def test_session_keeps_history(monkeypatch) -> None:
    calls: list[list[dict]] = []

    def fake_complete(messages, **kwargs):
        calls.append([dict(item) for item in messages])
        return _response(f"answer-{len(calls)}")

    monkeypatch.setattr(agent_module, "complete", fake_complete)

    session = agent_module.AgentSession()
    assert session.ask("我叫小明") == "answer-1"
    assert session.ask("我叫什么名字") == "answer-2"

    assert {"role": "user", "content": "我叫小明"} in session.messages
    assert {"role": "assistant", "content": "answer-1"} in session.messages

    second_call_contents = [item.get("content") for item in calls[1]]
    assert "我叫小明" in second_call_contents
    assert "answer-1" in second_call_contents


def test_reset_clears_history(monkeypatch) -> None:
    monkeypatch.setattr(
        agent_module,
        "complete",
        lambda messages, **kwargs: _response("ok"),
    )

    session = agent_module.AgentSession()
    session.ask("first question")
    session.reset()

    assert session.messages == [
        {"role": "system", "content": agent_module.SYSTEM_PROMPT}
    ]
