"""Event-loop handling of RailDocAgent.chat (runs without LlamaIndex or an LLM)."""


def test_chat_reuses_one_event_loop():
    """Regression: asyncio.run() per call closed the loop the LLM client was bound to,
    so every second question failed with 'Event loop is closed'."""
    import asyncio
    import threading

    from raildoc.agent import AgentAnswer, RailDocAgent

    agent = object.__new__(RailDocAgent)  # skip __init__: no LLM or LlamaIndex needed
    agent._loop, agent._lock = None, threading.Lock()
    seen = []

    async def fake_achat(message, history=None):
        seen.append(asyncio.get_running_loop())
        return AgentAnswer(text=message)

    agent.achat = fake_achat
    assert agent.chat("one").text == "one"
    assert agent.chat("two").text == "two"
    assert seen[0] is seen[1] and not seen[0].is_closed()
