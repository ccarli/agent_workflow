"""Streamlit chat interface for a Gemma or Qwen LangChain agent."""

import streamlit as st

from agent import (
    DATAGOUV_MCP_URL,
    MODELS,
    AsyncRuntime,
    build_agent,
    load_mcp_tools,
    stream_agent,
)

DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant. Answer clearly and concisely."

st.set_page_config(page_title="Chat", page_icon=":material/forum:")
st.title(":material/forum: Chat")


@st.cache_resource(show_spinner=False)
def get_runtime() -> AsyncRuntime:
    return AsyncRuntime()


@st.cache_resource(show_spinner="Connecting to data.gouv.fr...")
def get_tools(url: str):
    return load_mcp_tools(get_runtime(), url)


@st.cache_resource(show_spinner=False)
def get_agent(label: str, system_prompt: str, use_tools: bool):
    # The prompt is part of the graph, so the agent is rebuilt when it changes.
    tools = get_tools(DATAGOUV_MCP_URL) if use_tools else []
    return build_agent(label, system_prompt, tools)


def render(events) -> str:
    """Draw the agent's stream as it arrives; return the final answer text."""
    segments: list[str] = []
    current = ""
    placeholder = None
    for event in events:
        if event.kind in ("token", "text"):
            current = current + event.text if event.kind == "token" else event.text
            placeholder = placeholder or st.empty()
            placeholder.markdown(current)
        elif event.kind == "tool_call":
            # Close off any prose said before the call so the status panel that
            # follows lands below it rather than overwriting it.
            if current:
                segments.append(current)
            current, placeholder = "", None
            with st.status(f"data.gouv.fr · `{event.name}`", expanded=False):
                st.write("Arguments", event.args)
        elif event.kind == "tool_result":
            st.code(event.text[:2000], language="json")
    if current:
        segments.append(current)
    return "\n\n".join(segments)


with st.sidebar:
    model_label = st.selectbox("Model", list(MODELS), key="model")
    spec = MODELS[model_label]
    st.caption(f"`{spec.model}`")

    st.text_area("System prompt", value=DEFAULT_SYSTEM_PROMPT, key="system_prompt")
    use_datagouv = st.toggle(
        "data.gouv.fr tools",
        key="use_datagouv",
        help=f"Connect to the MCP server at {DATAGOUV_MCP_URL} to search French open data.",
    )

    tools = []
    if use_datagouv:
        try:
            tools = get_tools(DATAGOUV_MCP_URL)
        except Exception as exc:  # noqa: BLE001 - connection is optional
            get_tools.clear()
            st.error(f"MCP connection failed: {exc}")
        else:
            with st.expander(f"{len(tools)} tools available"):
                for tool in tools:
                    st.markdown(f"**`{tool.name}`** — {(tool.description or '').strip()}")
            if not spec.native_tools:
                st.caption(
                    f":material/info: `{spec.model}` has no function-calling API, "
                    "so tools are driven from the prompt instead."
                )

    agent = None
    try:
        agent = get_agent(model_label, st.session_state.system_prompt, bool(tools))
    except Exception as exc:  # noqa: BLE001 - missing key or misconfigured endpoint
        get_agent.clear()
        st.error(str(exc))

    if st.button("New conversation", width="stretch"):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask anything...", disabled=agent is None):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            reply = render(
                stream_agent(
                    get_runtime(),
                    agent,
                    st.session_state.messages,
                    # A prompt-driven model emits its tool calls as body text,
                    # so hold the stream back until the turn is resolved.
                    stream_tokens=spec.native_tools or not tools,
                )
            )
        except Exception as exc:  # noqa: BLE001 - surfaced instead of crashing the script
            st.error(f"Agent error: {exc}")
            st.session_state.messages.pop()
        else:
            st.session_state.messages.append({"role": "assistant", "content": reply})
