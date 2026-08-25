# Gemma / Qwen Chat (Streamlit + LangChain)

A minimal chat UI over a LangChain agent that talks to either **Gemma 4** (Gemini API) or
**Qwen 3.5** (any OpenAI-compatible endpoint), with optional
[data.gouv.fr](https://data.gouv.fr) MCP tools. Pick the model from the sidebar; the
conversation carries over when you switch.

## Setup

```bash
pip install -r requirements.txt

# Gemma
export GEMINI_API_KEY=...

# Qwen — point at whichever gateway serves it
export QWEN_BASE_URL=https://dashscope-intl.aliyuncs.com/compatible-mode/v1
export QWEN_API_KEY=...
export QWEN_MODEL=qwen3.5        # optional, gateways name their snapshots differently
```

`QWEN_BASE_URL` works with anything speaking the OpenAI API: DashScope, OpenRouter,
Together, vLLM, or a local server (`http://localhost:11434/v1` for Ollama,
`http://localhost:1234/v1` for LM Studio). `QWEN_API_KEY` may be omitted for local servers
that don't check it. Only the provider you actually select needs to be configured — the
sidebar shows an error for the other one instead of crashing.

## Run

```bash
streamlit run app.py
```

Opens at http://localhost:8501. The sidebar holds the model picker, an editable system
prompt, the tools toggle, and a button to clear the conversation. History lives in
`st.session_state`, so each browser session has its own chat.

## data.gouv.fr (MCP)

Toggle **data.gouv.fr tools** to connect to the official
[data.gouv.fr MCP server](https://guides.data.gouv.fr/intelligence-artificielle/le-serveur-mcp-de-data.gouv.fr)
at `https://mcp.data.gouv.fr/mcp` (streamable HTTP, read-only, no API key). The model can
then search the French open data catalogue, inspect datasets and resources, and query
their contents. Each call is shown in the chat as an `st.status` panel.

## Architecture

Everything model-facing is LangChain, in [agent.py](agent.py):

| Concern | Handled by |
|---|---|
| MCP tools | `MultiServerMCPClient.get_tools()` — returns ready-made LangChain `StructuredTool`s |
| Tool-calling loop | `langchain.agents.create_agent` — no hand-rolled loop |
| Models | `ChatGoogleGenerativeAI` / `ChatOpenAI`, chosen by `MODELS[label]` |
| Round limit | `recursion_limit` on the graph, from `MAX_TOOL_CALLS` |

[app.py](app.py) is plain Streamlit and knows nothing about either provider. Two
mismatches are absorbed in `agent.py` so it can stay that way:

**Async.** MCP tools are async-only (`StructuredTool.func` is `None`), so the graph must be
driven with `astream`. `AsyncRuntime` keeps one event loop on a background thread and
turns the async stream into an ordinary generator of `Event`s; exceptions are re-raised on
the caller's thread.

**Gemma has no `tools` parameter.** `PromptedToolCallMiddleware` (an `AgentMiddleware`
using the `awrap_model_call` hook) strips the tool schemas off the request, appends them
to the system prompt, and parses the JSON block Gemma replies with back into real
`AIMessage.tool_calls`. From `create_agent`'s point of view Gemma is just another
tool-calling model, so there is one agent code path rather than two. Token streaming is
held back for this model only — its tool calls arrive as body text, which would otherwise
flicker through the UI before the middleware rewrites it. Gemma also rejects
`system_instruction`, handled by `convert_system_message_to_human=True`.

Adding a model means one entry in `agent.MODELS`.
