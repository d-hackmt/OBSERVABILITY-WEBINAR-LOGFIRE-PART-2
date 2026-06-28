import logfire
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_tavily import TavilySearch
from langchain_openai import ChatOpenAI

from .state import AgentState
from .llms import groq_llm


# ── Prompts ───────────────────────────────────────────────────────────────

_PLANNER_PROMPT = """Classify the user query into EXACTLY one word from this list:
- explain  → "what is", "how does", "why", "tell me about", "describe"
- analyze  → "compare", "pros and cons", "evaluate", "difference", "vs", "tradeoffs"
- create   → "write", "generate", "brainstorm", "create", "ideas for", "draft"
- search   → "latest", "current", "news", "today", "recent", "2024", "2025", "search for"

Reply with ONLY one word. No punctuation, no explanation."""

_EXPLAINER_PROMPT = """You are an expert teacher.
Explain the topic clearly using simple language, real-world analogies, and bullet points.
Be concise — aim for 150-250 words."""

_ANALYST_PROMPT = """You are a sharp analytical expert.
Provide structured analysis: key points, pros/cons or comparisons, and a clear recommendation.
Use markdown headers and bullet points. Aim for 200-300 words."""

_CREATOR_PROMPT = """You are a creative content specialist.
Generate fresh, specific, and actionable ideas or content.
Format as a numbered list with brief explanations. Aim for 150-250 words."""

_FORMATTER_PROMPT = """You are a formatting assistant.
Lightly polish the response below for clarity and readability.
Do NOT change the content or add new information — only improve structure.
Keep the same approximate length."""


# ── Nodes (take llm/tavily as explicit params) ────────────────────────────

def planner(state: AgentState, llm: ChatOpenAI) -> dict:
    with logfire.span("planner",
                      question=state["question"],
                      session_id=state.get("session_id", "")):
        response = llm.invoke([
            SystemMessage(content=_PLANNER_PROMPT),
            HumanMessage(content=state["question"]),
        ])
        intent = response.content.strip().lower().split()[0]
        if intent not in ("explain", "analyze", "create", "search"):
            intent = "explain"

        logfire.info("intent_classified",
                     intent=intent,
                     question=state["question"])

        return {
            "intent": intent,
            "node_path": state.get("node_path", []) + ["planner"],
        }


def explainer(state: AgentState, llm: ChatOpenAI) -> dict:
    with logfire.span("explainer",
                      question=state["question"],
                      model="llama-3.3-70b-versatile"):
        response = llm.invoke([
            SystemMessage(content=_EXPLAINER_PROMPT),
            HumanMessage(content=state["question"]),
        ])
        logfire.info("explanation_ready",
                     answer_length=len(response.content))
        return {
            "specialist_output": response.content,
            "model_used": "groq/llama-3.3-70b-versatile",
            "node_path": state.get("node_path", []) + ["explainer"],
        }


def analyst(state: AgentState, llm: ChatOpenAI) -> dict:
    with logfire.span("analyst",
                      question=state["question"],
                      model="llama-3.3-70b-versatile"):
        response = llm.invoke([
            SystemMessage(content=_ANALYST_PROMPT),
            HumanMessage(content=state["question"]),
        ])
        logfire.info("analysis_ready",
                     answer_length=len(response.content))
        return {
            "specialist_output": response.content,
            "model_used": "groq/llama-3.3-70b-versatile",
            "node_path": state.get("node_path", []) + ["analyst"],
        }


def creator(state: AgentState, llm: ChatOpenAI) -> dict:
    with logfire.span("creator",
                      question=state["question"],
                      model="llama-3.3-70b-versatile"):
        response = llm.invoke([
            SystemMessage(content=_CREATOR_PROMPT),
            HumanMessage(content=state["question"]),
        ])
        logfire.info("creation_ready",
                     answer_length=len(response.content))
        return {
            "specialist_output": response.content,
            "model_used": "groq/llama-3.3-70b-versatile",
            "node_path": state.get("node_path", []) + ["creator"],
        }


def web_searcher(state: AgentState, tavily: TavilySearch, llm: ChatOpenAI) -> dict:
    with logfire.span("web_searcher",
                      query=state["question"]):

        # Step 1 — Tavily search
        with logfire.span("tavily_search", query=state["question"]):
            _raw = tavily.invoke(state["question"])
            if isinstance(_raw, list):
                results = _raw
                raw = "\n\n".join(
                    f"[{i+1}] {r.get('url', '')}\n{r.get('content', '')}"
                    for i, r in enumerate(results)
                )
                sources = [r.get("url", "") for r in results]
            else:
                results = []
                raw = str(_raw)
                sources = []
            logfire.info("search_complete",
                         num_results=len(results),
                         sources=sources)

        # Step 2 — Groq synthesises the results
        with logfire.span("synthesize_results",
                          model="llama-3.3-70b-versatile"):
            summary = llm.invoke([
                SystemMessage(content=(
                    "Synthesize the search results into a clear, concise answer. "
                    "Include key facts and mention sources where relevant."
                )),
                HumanMessage(content=(
                    f"Question: {state['question']}\n\n"
                    f"Search Results:\n{raw}"
                )),
            ])
            logfire.info("synthesis_ready",
                         answer_length=len(summary.content))

        return {
            "specialist_output": summary.content,
            "search_results": raw,
            "model_used": "tavily + groq/llama-3.3-70b-versatile",
            "node_path": state.get("node_path", []) + ["web_searcher"],
        }


def formatter(state: AgentState, llm: ChatOpenAI) -> dict:
    with logfire.span("formatter",
                      intent=state["intent"],
                      model="llama-3.3-70b-versatile"):
        response = llm.invoke([
            SystemMessage(content=_FORMATTER_PROMPT),
            HumanMessage(content=state["specialist_output"]),
        ])
        final     = response.content
        model_tag = state.get("model_used", "") + " → groq/llama-3.3-70b-versatile (formatter)"

        logfire.info("formatter_done",
                     input_length=len(state["specialist_output"]),
                     output_length=len(final))

        return {
            "final_answer": final,
            "model_used": model_tag,
            "node_path": state.get("node_path", []) + ["formatter"],
        }


# ── Factory ───────────────────────────────────────────────────────────────

def make_nodes(groq_key: str, tavily_key: str) -> dict:
    """Return LangGraph-compatible node callables with keys baked in via closure."""
    llm    = groq_llm(api_key=groq_key)
    tavily = TavilySearch(max_results=4, tavily_api_key=tavily_key)
    return {
        "planner":      lambda state: planner(state, llm),
        "explainer":    lambda state: explainer(state, llm),
        "analyst":      lambda state: analyst(state, llm),
        "creator":      lambda state: creator(state, llm),
        "web_searcher": lambda state: web_searcher(state, tavily, llm),
        "formatter":    lambda state: formatter(state, llm),
    }
