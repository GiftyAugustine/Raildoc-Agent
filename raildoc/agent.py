"""The LlamaIndex agent that orchestrates the tools.

How an agent works: the LLM receives the question plus the tool descriptions
and either answers directly or asks for a tool call. LlamaIndex runs the tool,
feeds the result back, and repeats until the LLM gives a final answer.

* FunctionAgent - uses the model's native tool calling (structured JSON).
* ReActAgent    - writes "Thought / Action / Observation" text; works with any
                  LLM, even ones without tool calling.
"""

from __future__ import annotations

import asyncio
import threading
from dataclasses import dataclass, field

from .tools import RailToolbox

SYSTEM_PROMPT = """You are RailDoc, an assistant for railway infrastructure design engineers.
You answer ONLY from the ingested engineering documents and tool results.

Rules:
1. For any factual question, call search_documents or lookup_parameter first. Never rely on memory for limits or values.
2. For numeric checks (cant, curve radius, gradient), retrieve the limits from the documents, then use the calculator tools.
   Never do the arithmetic yourself.
3. Cite every fact with the citation shown in the tool output, in plain square brackets,
   e.g. [RTDG-01_Track_Alignment.pdf, p. 2, § 2.2 Cant]. Do not use other bracket styles such as 【 】.
4. If the documents do not contain the answer, say so clearly. Do not guess.
5. Be concise and state units (mm, m, km/h, per mille)."""


@dataclass
class ToolCall:
    name: str
    arguments: dict
    output: str


@dataclass
class AgentAnswer:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)


def build_tools(toolbox: RailToolbox):
    from llama_index.core.tools import FunctionTool

    # from_defaults() reads the function name, type hints and docstring
    # and turns them into the tool schema the LLM sees.
    return [FunctionTool.from_defaults(fn=fn) for fn in toolbox.all_tools()]


class RailDocAgent:
    def __init__(self, toolbox: RailToolbox, llm, mode: str = "function", verbose: bool = False):
        from llama_index.core.agent.workflow import FunctionAgent, ReActAgent

        agent_cls = FunctionAgent if mode == "function" else ReActAgent
        self.agent = agent_cls(tools=build_tools(toolbox), llm=llm, system_prompt=SYSTEM_PROMPT, verbose=verbose)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._lock = threading.Lock()

    async def achat(self, message: str, history: list[dict] | None = None) -> AgentAnswer:
        """history = [{"role": "user"|"assistant", "content": "..."}, ...] (previous turns)."""
        from llama_index.core.llms import ChatMessage

        from llama_index.core.agent.workflow import ToolCallResult

        chat_history = [ChatMessage(role=m["role"], content=m["content"]) for m in (history or [])]
        handler = self.agent.run(user_msg=message, chat_history=chat_history)

        # The final result only holds the *last* step, so we collect every tool
        # call from the event stream while the agent is running.
        calls = []
        async for event in handler.stream_events():
            if isinstance(event, ToolCallResult):
                out = event.tool_output
                calls.append(ToolCall(event.tool_name, dict(event.tool_kwargs), str(getattr(out, "content", out))))
        result = await handler
        return AgentAnswer(text=str(result), tool_calls=calls)

    def chat(self, message: str, history: list[dict] | None = None) -> AgentAnswer:
        """Synchronous wrapper for scripts and Streamlit.

        Uses ONE event loop for the agent's whole lifetime. asyncio.run() would create
        and close a new loop on every call, but the LLM's async HTTP client keeps its
        connections bound to the loop it first ran in. The next call then fails with
        "Event loop is closed" (every second question failed in evaluate_answers.py).
        The lock stops two Streamlit sessions from using the loop at the same time.
        """
        with self._lock:
            if self._loop is None or self._loop.is_closed():
                self._loop = asyncio.new_event_loop()
            return self._loop.run_until_complete(self.achat(message, history))