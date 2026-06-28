import uuid
import streamlit as st

# ── Page config ───────────────────────────────────────────────────────────
st.set_page_config(page_title="Multi-Specialist AI Agent", page_icon="🤖")
st.title("Multi-Specialist AI Agent")
st.caption("LangGraph · Logfire · Groq · Tavily")

# ── Sidebar — API keys ────────────────────────────────────────────────────
with st.sidebar:
    st.header("🔑 Your API Keys")

    groq_key   = st.text_input("Groq API Key *",    type="password", placeholder="gsk_...")
    tavily_key = st.text_input("Tavily API Key *",  type="password", placeholder="tvly-...")
    logfire_token = st.text_input(
        "Logfire Token (optional)",
        type="password",
        placeholder="pylf_v1_...",
        help="Enables the Logfire tracing dashboard. App works without it.",
    )
    gemini_key = st.text_input(
        "Gemini API Key (notebook only)",
        type="password",
        placeholder="AIza...",
        help="Only needed for the notebook experiments — not used by this app.",
    )

    st.caption(
        "Get your keys:  \n"
        "• [console.groq.com](https://console.groq.com)  \n"
        "• [tavily.com](https://tavily.com)  \n"
        "• [logfire.pydantic.dev](https://logfire.pydantic.dev)  \n"
        "• [aistudio.google.com](https://aistudio.google.com)"
    )

    st.divider()
    st.subheader("Routing map")
    st.markdown(
        "**explain** → 🎓 Explainer  \n"
        "**analyze** → 🔍 Analyst  \n"
        "**create**  → ✨ Creator  \n"
        "**search**  → 🌐 Web Search"
    )

    st.divider()
    st.subheader("Try these")
    st.markdown(
        "_What is the attention mechanism?_  \n"
        "_Compare RAG vs fine-tuning_  \n"
        "_Give me 5 ideas for an LLM security blog_  \n"
        "_Latest news on OpenAI GPT-5_"
    )

    if logfire_token:
        st.divider()
        st.link_button("View Logfire traces →", "https://logfire.pydantic.dev")

# ── Require both keys before doing anything ───────────────────────────────
keys_ready = bool(groq_key and tavily_key)

if not keys_ready:
    st.info("Enter your **Groq API key** and **Tavily API key** in the sidebar to start chatting.")
    st.stop()

# ── One-time initialisation per unique key pair (cached per session) ──────
@st.cache_resource
def init(groq_key: str, tavily_key: str, logfire_token: str):
    from agent.tracing import setup_tracing
    from agent.graph import build_graph
    setup_tracing(logfire_token or None)
    return build_graph(groq_key, tavily_key)

graph = init(groq_key, tavily_key, logfire_token)

# ── Session ID ────────────────────────────────────────────────────────────
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())[:8]

with st.sidebar:
    st.divider()
    st.subheader("Session")
    st.code(st.session_state.session_id)

# ── Chat history ──────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("meta"):
            with st.expander("Trace details"):
                st.json(msg["meta"])

# ── Input ─────────────────────────────────────────────────────────────────
if prompt := st.chat_input("Ask me anything..."):

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Routing and thinking..."):
            result = graph.invoke({
                "question":          prompt,
                "session_id":        st.session_state.session_id,
                "intent":            "",
                "specialist_output": "",
                "search_results":    "",
                "final_answer":      "",
                "model_used":        "",
                "node_path":         [],
            })

        st.markdown(result["final_answer"])

        meta = {
            "intent":     result["intent"],
            "path":       " → ".join(result["node_path"]),
            "model_used": result["model_used"],
            "session_id": result["session_id"],
        }

        with st.expander("Trace details"):
            st.json(meta)

    st.session_state.messages.append({
        "role":    "assistant",
        "content": result["final_answer"],
        "meta":    meta,
    })
