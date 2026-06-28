from langchain_openai import ChatOpenAI

# GROQ

def groq_llm(api_key: str, temperature: float = 0.3) -> ChatOpenAI:
    return ChatOpenAI(
        base_url="https://api.groq.com/openai/v1",
        api_key=api_key,
        model="llama-3.3-70b-versatile",
        temperature=temperature,
    )


# GEMINI

def gemini_llm(api_key: str, temperature: float = 0.3) -> ChatOpenAI:
    return ChatOpenAI(
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        api_key=api_key,
        model="gemini-2.5-flash-lite",
        temperature=temperature,
    )
