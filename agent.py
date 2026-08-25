"""LangChain agent layer for the chat app.

The whole model/tool stack is LangChain:

* MCP tools are loaded with `MultiServerMCPClient`, which returns ready-made
  LangChain `StructuredTool`s.
* The tool-calling loop is `langchain.agents.create_agent`, so there is no
  hand-rolled loop to maintain.
* Both models are LangChain chat models (`ChatGoogleGenerativeAI`, `ChatOpenAI`),
  so switching provider only changes which object is handed to `create_agent`.

Two impedance mismatches are handled here so `app.py` can stay plain Streamlit:

1. **Async.** MCP tools are async-only (`StructuredTool.func` is `None`), so the
   graph has to be driven with `astream`. `AsyncRuntime` keeps one event loop on
   a background thread and turns an async iterator into a normal generator.
2. **Gemma has no `tools` parameter.** `PromptedToolCallMiddleware` wraps the
   model call, moves the tool schemas into the prompt, and parses the JSON block
   Gemma replies with back into real `tool_calls` — so from `create_agent`'s
   point of view Gemma looks like any tool-calling model.
"""

import asyncio
import json
import os
import queue
import re
import threading
import uuid
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import dataclass
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI

DATAGOUV_MCP_URL = "https://mcp.data.gouv.fr/mcp"

MAX_TOOL_CALLS = 5

DATAGOUV_PROMPT = """Tu as accès aux outils du serveur MCP de data.gouv.fr, \
le portail national des données ouvertes françaises. Utilise-les dès qu'une \
question porte sur des données publiques françaises. Dans ta réponse finale, \
cite les jeux de données utilisés et leurs identifiants."""


# --------------------------------------------------------------------------- #
# Async plumbing
# --------------------------------------------------------------------------- #


class AsyncRuntime:
    """A dedicated event loop on a background thread.

    Streamlit scripts are synchronous while the MCP tools and the agent graph
    are async. Rather than `asyncio.run()` per call — which cannot consume a
    stream lazily — one loop stays alive for the whole session and work is
    submitted to it from the script thread.
    """

    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._loop.run_forever, name="langchain-loop", daemon=True
        )
        self._thread.start()

    def run(self, coro: Any, timeout: float = 60.0) -> Any:
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout)

    def iterate(
        self,
        make_iterator: Callable[[], AsyncIterator],
        timeout: float = 300.0,
    ) -> Iterator:
        """Consume an async iterator on the loop, yielding items synchronously."""
        items: queue.Queue = queue.Queue()

        async def pump() -> None:
            try:
                async for item in make_iterator():
                    items.put(("item", item))
            except Exception as exc:  # noqa: BLE001 - re-raised on the caller's thread
                items.put(("error", exc))
            finally:
                items.put(("done", None))

        asyncio.run_coroutine_threadsafe(pump(), self._loop)
        while True:
            kind, payload = items.get(timeout=timeout)
            if kind == "item":
                yield payload
            elif kind == "error":
                raise payload
            else:
                return

    def close(self) -> None:
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5)


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ModelSpec:
    """How to build one chat model, and what its API is capable of."""

    model: str
    build: Callable[[str], Any]
    native_tools: bool
    """False for models the provider won't accept a `tools` parameter for."""


def build_gemma(model: str):
    return ChatGoogleGenerativeAI(
        model=model,
        google_api_key=os.environ["GEMINI_API_KEY"],
        # Gemma rejects `system_instruction`; fold it into the first human turn.
        convert_system_message_to_human=True,
    )


def build_qwen(model: str):
    base_url = os.environ.get("QWEN_BASE_URL")
    if not base_url:
        raise RuntimeError(
            "Set QWEN_BASE_URL to an OpenAI-compatible endpoint, e.g. "
            "https://dashscope-intl.aliyuncs.com/compatible-mode/v1 for DashScope "
            "or http://localhost:11434/v1 for Ollama."
        )
    return ChatOpenAI(
        model=model,
        base_url=base_url,
        # Local servers (Ollama, vLLM, LM Studio) ignore the key, but the client
        # still requires one to be set.
        api_key=os.environ.get("QWEN_API_KEY", "EMPTY"),
    )


MODELS: dict[str, ModelSpec] = {
    "Gemma 4": ModelSpec("gemma-4-26b-a4b-it", build_gemma, native_tools=False),
    "Qwen 3.5": ModelSpec(
        os.environ.get("QWEN_MODEL", "qwen3.5"), build_qwen, native_tools=True
    ),
}


# --------------------------------------------------------------------------- #
# Prompt-driven tool calling for models without a `tools` parameter
# --------------------------------------------------------------------------- #

PROMPTED_TOOL_INSTRUCTIONS = """
Outils disponibles :
{tools}

Pour appeler un outil, réponds UNIQUEMENT par un bloc JSON, sans aucun autre texte :
```json
{{"tool": "nom_de_l_outil", "arguments": {{"param": "valeur"}}}}
```

Le résultat de l'outil te sera renvoyé dans le tour suivant. Tu peux alors \
appeler un autre outil ou rédiger ta réponse finale."""


def describe_tools(tools: list[BaseTool]) -> str:
    lines = []
    for tool in tools:
        summary = (tool.description or "").strip().splitlines()
        schema = json.dumps(tool.args, ensure_ascii=False)
        lines.append(f"- {tool.name}: {summary[0] if summary else ''}\n  paramètres: {schema}")
    return "\n".join(lines)


def parse_tool_call(text: str) -> tuple[str, dict] | None:
    """Return the (name, arguments) the model asked for, or None if it answered."""
    candidates = re.findall(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    candidates.append(text)
    for candidate in candidates:
        try:
            payload = json.loads(candidate.strip())
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and isinstance(payload.get("tool"), str):
            arguments = payload.get("arguments") or {}
            if isinstance(arguments, dict):
                return payload["tool"], arguments
    return None


class PromptedToolCallMiddleware(AgentMiddleware):
    """Give a model without native function calling a `tool_calls` interface.

    The tool schemas are stripped from the request and appended to the system
    prompt instead; the reply is then scanned for the JSON block the prompt asks
    for and rewritten into a normal `AIMessage.tool_calls`. `create_agent`'s
    tool loop runs unchanged on top of that.
    """

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Any],
    ) -> ModelResponse:
        tools = list(request.tools or [])
        if not tools:
            return await handler(request)

        instructions = PROMPTED_TOOL_INSTRUCTIONS.format(tools=describe_tools(tools))
        prompt = f"{request.system_prompt or ''}\n{instructions}".strip()
        response = await handler(request.override(tools=[], system_message=SystemMessage(prompt)))

        message = response.result[-1] if response.result else None
        if not isinstance(message, AIMessage):
            return response

        call = parse_tool_call(message.text)
        if call is None:
            return response

        name, arguments = call
        response.result[-1] = AIMessage(
            # The JSON block is protocol, not prose — don't show it to the user.
            content="",
            tool_calls=[{"name": name, "args": arguments, "id": str(uuid.uuid4())}],
            id=message.id,
        )
        return response


# --------------------------------------------------------------------------- #
# Agent
# --------------------------------------------------------------------------- #


def load_mcp_tools(runtime: AsyncRuntime, url: str) -> list[BaseTool]:
    """Connect to an MCP server and return its tools as LangChain tools."""
    client = MultiServerMCPClient({"datagouv": {"url": url, "transport": "streamable_http"}})
    return runtime.run(client.get_tools(), timeout=30.0)


def build_agent(label: str, system_prompt: str, tools: list[BaseTool]):
    spec = MODELS[label]
    if tools and not spec.native_tools:
        middleware = [PromptedToolCallMiddleware()]
        prompt = f"{system_prompt}\n\n{DATAGOUV_PROMPT}".strip()
    elif tools:
        middleware = []
        prompt = f"{system_prompt}\n\n{DATAGOUV_PROMPT}".strip()
    else:
        middleware = []
        prompt = system_prompt.strip()

    return create_agent(
        model=spec.build(spec.model),
        tools=tools,
        system_prompt=prompt or None,
        middleware=middleware,
    )


def to_messages(history: list[dict]) -> list[BaseMessage]:
    """Convert the Streamlit history to LangChain messages."""
    return [
        AIMessage(m["content"]) if m["role"] == "assistant" else HumanMessage(m["content"])
        for m in history
    ]


def flatten_content(content: Any) -> str:
    """Flatten an MCP tool result to text.

    MCP returns a list of content blocks rather than a string, so the raw
    `ToolMessage.content` reads as a Python repr in the UI.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                parts.append(block.get("text") or json.dumps(block, ensure_ascii=False))
            else:
                parts.append(str(block))
        return "\n".join(parts)
    return str(content)


@dataclass
class Event:
    """One thing worth showing in the chat while the agent runs."""

    kind: str  # "token" | "tool_call" | "tool_result" | "text"
    name: str = ""
    text: str = ""
    args: dict | None = None


def stream_agent(
    runtime: AsyncRuntime,
    agent: Any,
    history: list[dict],
    stream_tokens: bool = True,
) -> Iterator[Event]:
    """Run the agent, yielding tokens and tool activity as they happen.

    `stream_tokens` is off for prompt-driven models: their tool calls arrive as
    a JSON block in the message body, which would flicker through the UI before
    the middleware could rewrite it.
    """
    state = {"messages": to_messages(history)}
    config = {"recursion_limit": 2 * MAX_TOOL_CALLS + 1}
    modes = ["updates", "messages"] if stream_tokens else ["updates"]

    def run() -> AsyncIterator:
        return agent.astream(state, config=config, stream_mode=modes)

    for mode, payload in runtime.iterate(run):
        if mode == "messages":
            chunk, _metadata = payload
            # Skip tool-call chunks: only prose belongs in the stream.
            if isinstance(chunk, AIMessage) and not chunk.tool_calls and chunk.text:
                yield Event("token", text=chunk.text)
            continue

        for update in payload.values():
            for message in (update or {}).get("messages", []) or []:
                if isinstance(message, AIMessage):
                    for call in message.tool_calls:
                        yield Event("tool_call", name=call["name"], args=call["args"])
                    if not message.tool_calls and not stream_tokens and message.text:
                        yield Event("text", text=message.text)
                elif getattr(message, "type", None) == "tool":
                    yield Event(
                        "tool_result",
                        name=message.name or "",
                        text=flatten_content(message.content),
                    )
