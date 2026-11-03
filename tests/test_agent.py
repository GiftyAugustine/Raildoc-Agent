"""Agent wiring test with a scripted fake LLM (no real model needed).

The fake LLM plays the ReAct protocol: first it asks for a tool, then, after
seeing the tool result, gives a final answer. This proves the tools are
registered correctly and that their output reaches the LLM.
Skipped automatically when llama-index is not installed.
"""

import pytest

llama = pytest.importorskip("llama_index.core")

from llama_index.core.llms import CompletionResponse, CustomLLM, LLMMetadata  # noqa: E402
from llama_index.core.llms.callbacks import llm_completion_callback  # noqa: E402

from raildoc.agent import RailDocAgent  # noqa: E402


class ScriptedLLM(CustomLLM):
    calls: int = 0

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(is_chat_model=False, is_function_calling_model=False)

    def _reply(self, prompt: str) -> str:
        # Decide by call count, not by prompt text: the ReAct system prompt itself
        # contains the word "Observation", so a text check would skip the tool call.
        self.calls += 1
        if self.calls == 1:
            return (
                "Thought: I need the cant deficiency limits.\n"
                "Action: lookup_parameter\n"
                'Action Input: {"keyword": "cant deficiency"}'
            )
        return "Thought: I can answer.\nAnswer: Freight trains: 100 mm [RTDG-01_Track_Alignment.pdf, p. 1]."

    @llm_completion_callback()
    def complete(self, prompt: str, formatted: bool = False, **kw) -> CompletionResponse:
        return CompletionResponse(text=self._reply(prompt))

    @llm_completion_callback()
    def stream_complete(self, prompt: str, formatted: bool = False, **kw):
        text = self._reply(prompt)
        yield CompletionResponse(text=text, delta=text)


def test_react_agent_calls_tool_and_answers(services):
    agent = RailDocAgent(services.toolbox, ScriptedLLM(), mode="react")
    ans = agent.chat("How much cant deficiency is allowed for freight trains?")
    assert "100 mm" in ans.text
    assert [tc.name for tc in ans.tool_calls] == ["lookup_parameter"]
    assert "freight trains" in ans.tool_calls[0].output