import logfire

def setup_tracing(token: str | None = None) -> None:
    """
    Configure Logfire once for the entire app.
    If token is empty/None, tracing is skipped and the app runs without it.
    Call this exactly once — use st.cache_resource in Streamlit.
    """
    if not token:
        return
    logfire.configure(token=token, service_name="multi-agent-sys")
    logfire.instrument_openai()
