
"""
ResearchMate-AI
Modern conversational RAG interface
Streamlit + ChromaDB + Gemini + Sentence Transformers
"""

import streamlit as st
import sys
import html
import time
import traceback
from pathlib import Path


# =========================================================
# PROJECT CONFIGURATION
# =========================================================

sys.path.append(str(Path(__file__).resolve().parent))

from src.agent.agentic_rag import AgenticRAG


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="ResearchMate AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

* {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #f8f9fc;
}

header, footer, #MainMenu {
    visibility: hidden;
}

.block-container {
    max-width: 1100px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Sidebar */

[data-testid="stSidebar"] {
    background: #ffffff;
    border-right: 1px solid #e9eaf1;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: #4b5563;
}

/* Branding */

.brand {
    font-size: 25px;
    font-weight: 800;
    color: #6558d3;
    letter-spacing: -1px;
}

.brand-subtitle {
    color: #9ca3af;
    font-size: 12px;
    margin-top: -5px;
}

/* Main header */

.welcome-title {
    font-size: 32px;
    font-weight: 800;
    color: #20243a;
    letter-spacing: -1px;
    margin-bottom: 5px;
}

.welcome-subtitle {
    font-size: 14px;
    color: #85899b;
    margin-bottom: 25px;
}

/* Chat messages */

[data-testid="stChatMessage"] {
    background: white;
    border: 1px solid #ececf3;
    border-radius: 16px;
    padding: 18px;
    margin-bottom: 15px;
    box-shadow: 0 3px 12px rgba(30, 35, 70, 0.025);
}

[data-testid="stChatMessage"]:has(
    [data-testid="chatAvatarIcon-user"]
) {
    background: #f0efff;
    border-color: #e3e0ff;
}

/* Chat input */

[data-testid="stChatInput"] {
    border: 1px solid #dedcf3;
    border-radius: 16px;
    background: white;
    box-shadow: 0 5px 20px rgba(40, 35, 100, 0.05);
}

/* Buttons */

.stButton > button {
    border-radius: 10px;
    border: 1px solid #e5e4f1;
    font-weight: 600;
    transition: 0.2s;
}

.stButton > button[kind="primary"] {
    background: #6558d3;
    border-color: #6558d3;
    color: white;
}

.stButton > button:hover {
    border-color: #6558d3;
    color: #6558d3;
}

/* Source cards */

.source-card {
    background: white;
    border: 1px solid #e8e8f0;
    border-radius: 12px;
    padding: 15px;
    margin: 10px 0;
}

.source-title {
    color: #5146bd;
    font-weight: 700;
    font-size: 14px;
    margin-bottom: 7px;
}

.source-meta {
    color: #9295a5;
    font-size: 12px;
    margin-bottom: 10px;
}

.source-content {
    background: #f8f8fc;
    color: #55596b;
    padding: 12px;
    border-radius: 8px;
    font-size: 13px;
    line-height: 1.6;
}

/* Metrics */

[data-testid="stMetric"] {
    background: white;
    border: 1px solid #ececf3;
    border-radius: 12px;
    padding: 14px;
}

/* Dividers */

hr {
    border-color: #eeeeF4;
}

/* Footer */

.footer {
    text-align: center;
    color: #a0a2b0;
    font-size: 12px;
    padding: 25px 0;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# LOAD RAG SYSTEM
# =========================================================

@st.cache_resource
def load_rag_system():
    return AgenticRAG()


# =========================================================
# SESSION STATE
# =========================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "rag_ready" not in st.session_state:
    st.session_state.rag_ready = False


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def safe_text(value):
    """Escape text before inserting it into HTML."""
    return html.escape(str(value or ""))


def exception_details(error):
    """Return nested exception-group causes without hiding the root error."""
    if isinstance(error, BaseExceptionGroup):
        return [
            detail
            for nested_error in error.exceptions
            for detail in exception_details(nested_error)
        ]
    return [f"{type(error).__name__}: {error}"]


def get_source_similarity(source):
    """Convert distance into a similarity score."""
    try:
        distance = float(source.get("distance", 0))
        return max(0, min(1, 1 - distance))
    except (TypeError, ValueError):
        return None


def display_internal_sources(sources, show_distances=True):

    if not sources:
        return

    st.caption(
        f"{len(sources)} scientific document chunks retrieved."
    )

    for i, source in enumerate(sources, start=1):

        title = safe_text(
            source.get("source", "Unknown document")
        )

        section = safe_text(
            source.get("section", "Not specified")
        )

        content = safe_text(
            source.get("content", "")
        )

        similarity = get_source_similarity(source)

        with st.expander(
            f"📄 {i}. {source.get('source', 'Unknown document')}"
        ):

            st.markdown(f"**Document:** {title}")
            st.markdown(f"**Section:** {section}")

            if show_distances and similarity is not None:

                st.progress(similarity)

                st.caption(
                    f"Similarity score: {similarity:.2%}"
                )

            st.markdown(
                f'<div class="source-content">{content}</div>',
                unsafe_allow_html=True
            )


def display_external_sources(sources):

    if not sources:
        return

    for i, source in enumerate(sources, start=1):

        title = source.get(
            "title",
            source.get("source", f"External source {i}")
        )

        url = source.get(
            "url",
            source.get("link", "")
        )

        snippet = source.get(
            "snippet",
            source.get("content", "")
        )

        st.markdown(
            f"""
            <div class="source-card">
                <div class="source-title">
                    🌐 {safe_text(title)}
                </div>
                <div class="source-content">
                    {safe_text(snippet)}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        if isinstance(url, str) and url.startswith(
            ("https://", "http://")
        ):
            st.markdown(
                f"[Open external source ↗]({url})"
            )


# =========================================================
# DISPLAY ANSWER
# =========================================================

def display_answer(message):

    result = message["result"]

    # Display answer
    st.markdown(
        result.get("answer", "No answer generated.")
    )

    # Metrics
    token_usage = result.get("token_usage")
    if isinstance(token_usage, dict):
        token_total = token_usage.get("total_tokens", 0)
        if result.get("token_usage_complete") is False:
            token_total = f"{token_total} (partial)"
    else:
        token_total = "N/A"

    llm_calls = result.get("llm_calls", "N/A")
    response_time = result.get(
        "duration_seconds",
        message["response_time"]
    )
    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric(
            "Response time",
            f"{response_time:.2f}s"
        )

    with col2:
        st.metric(
            "Retrieved sources",
            result.get(
                "num_sources",
                len(result.get("sources", []))
            )
        )

    with col3:
        st.metric(
            "AI model",
            result.get("model", "RAG")
        )

    with col4:
        st.metric("LLM calls", llm_calls)

    with col5:
        st.metric("Tokens", token_total)

    verification = result.get("verification")
    if isinstance(verification, dict):
        st.caption(
            "Evidence review: "
            f"{verification.get('status', 'unknown').replace('_', ' ')}"
        )

    # Only show internal sources when
    # the backend explicitly confirms relevance.
    has_relevant_context = (
        result.get("has_relevant_context") is True
    )

    internal_sources = (
        result.get("sources", [])
        if has_relevant_context
        else []
    )

    # Future external sources support
    external_sources = (
        result.get("external_sources")
        or result.get("web_sources")
        or []
    )

    if internal_sources or external_sources:
        st.markdown("---")
        st.markdown("#### 📚 Sources and References")

        # Both internal and external sources
        if internal_sources and external_sources:

            internal_tab, external_tab = st.tabs([
                f"📄 Scientific Documents ({len(internal_sources)})",
                f"🌐 External Sources ({len(external_sources)})"
            ])

            with internal_tab:
                display_internal_sources(
                    internal_sources,
                    message.get("show_distances", True)
                )

            with external_tab:
                display_external_sources(external_sources)

        # Internal sources only
        elif internal_sources:

            st.markdown(
                f"**📄 Scientific Documents ({len(internal_sources)})**"
            )

            display_internal_sources(
                internal_sources,
                message.get("show_distances", True)
            )

        # External sources only
        elif external_sources:

            st.markdown(
                f"**🌐 External Sources ({len(external_sources)})**"
            )

            display_external_sources(external_sources)

    tool_trace = result.get("tool_trace", [])
    if tool_trace or result.get("web_errors"):
        with st.expander("🧭 Agent tool trace"):
            for index, call in enumerate(tool_trace, start=1):
                status_icon = "⚠️" if call.get("status") == "error" else "✅"
                with st.expander(
                    f"{status_icon} {index}. {call.get('tool', 'Tool')}"
                ):
                    st.markdown("**Arguments**")
                    st.json(call.get("arguments", {}))

                    if call.get("error"):
                        st.markdown("**Error**")
                        st.code(str(call["error"]))

                    st.markdown("**Result**")
                    st.json(call.get("result"))

            if result.get("web_errors"):
                st.markdown("**Web errors**")
                st.json(result["web_errors"])

            unsupported_claims = (
                verification.get("unsupported_claims", [])
                if isinstance(verification, dict)
                else []
            )
            if unsupported_claims:
                st.markdown("**Claims removed or corrected during review**")
                st.json(unsupported_claims)


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown(
        """
        <div class="brand">🎓 ResearchMate AI</div>
        <div class="brand-subtitle">
            Your Academic Research Assistant
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")

    if st.button(
        "＋ New conversation",
        use_container_width=True,
        type="primary"
    ):

        st.session_state.messages = []
        st.rerun()

    st.markdown("### ⚙️ RAG Settings")

    top_k = st.slider(
        "Number of retrieved chunks",
        min_value=1,
        max_value=10,
        value=5
    )

    show_distances = st.checkbox(
        "Show similarity scores",
        value=True
    )

    st.markdown("---")

    st.markdown("### 💬 Recent conversations")

    if not st.session_state.messages:

        st.caption(
            "Your conversations will appear here."
        )

    else:

        for message in st.session_state.messages:

            if message["role"] == "user":

                question = message["content"]

                if len(question) > 35:
                    question = question[:35] + "..."

                st.caption(f"💬 {question}")

    st.markdown("---")

    st.markdown("### 📊 Knowledge Base")

    st.markdown("""
    - Attention Is All You Need
    - Dense Passage Retrieval
    - Retrieval-Augmented Generation
    """)

    st.markdown("---")

    if st.button(
        "🗑️ Clear conversation",
        use_container_width=True
    ):

        st.session_state.messages = []
        st.rerun()

    st.caption(
        "Powered by ChromaDB · Gemini · Sentence Transformers"
    )


# =========================================================
# MAIN INTERFACE
# =========================================================

st.markdown(
    """
    <div class="welcome-title">
        ResearchMate AI
    </div>
    <div class="welcome-subtitle">
        Explore scientific knowledge. Ask questions. Discover research.
    </div>
    """,
    unsafe_allow_html=True
)


# =========================================================
# WELCOME SCREEN
# =========================================================

if not st.session_state.messages:

    st.markdown(
        "### 👋 Welcome to your research workspace"
    )

    st.write(
        "I'm your agentic research assistant. "
        "I can combine project papers, paper metadata and Web sources."
    )

    st.markdown("#### 💡 Try asking")

    suggestions = [
        "What is self-attention in Transformers?",
        "How does Dense Passage Retrieval work?",
        "What are the main components of RAG?",
        "RAG-Sequence vs RAG-Token?"
    ]

    cols = st.columns(2)

    for i, suggestion in enumerate(suggestions):

        with cols[i % 2]:

            if st.button(
                suggestion,
                key=f"suggestion_{i}",
                use_container_width=True
            ):

                st.session_state.pending_question = suggestion
                st.rerun()


# =========================================================
# DISPLAY CONVERSATION HISTORY
# =========================================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        if message["role"] == "user":

            st.markdown(message["content"])

        else:

            display_answer(message)


# =========================================================
# CHAT INPUT
# =========================================================

prompt = st.chat_input(
    "Ask a research question..."
)


# Handle suggested questions

if "pending_question" in st.session_state:

    prompt = st.session_state.pending_question

    del st.session_state.pending_question


# =========================================================
# GENERATE RESPONSE
# =========================================================

if prompt:

    # Display and save current user question
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    # Build conversation history BEFORE generating the answer.
    # messages[:-1] excludes the current question.
    conversation_history = [
        {
            "role": message["role"],
            "content": (
                message["content"]
                if message["role"] == "user"
                else message["result"].get("answer", "")
            )
        }
        for message in st.session_state.messages[:-1]
        if message["role"] in ("user", "assistant")
    ]

    # Generate answer
    with st.chat_message("assistant"):

        try:
            print("[ResearchMate] Agentic request started.", flush=True)

            with st.spinner(
                "ResearchMate is analyzing your question..."
            ):

                rag = load_rag_system()

                start_time = time.perf_counter()

                result = rag.generate(
                    question=prompt,
                    top_k=top_k,
                    return_sources=True,
                    history=conversation_history
                )

                response_time = (
                    time.perf_counter() - start_time
                )

            print(
                "[ResearchMate] Request completed in "
                f"{response_time:.2f}s; tools="
                f"{', '.join(result.get('tools_used', [])) or 'none'}; "
                f"LLM calls={result.get('llm_calls', 'unknown')}; "
                f"tokens={result.get('token_usage', {}).get('total_tokens', 'unknown')}",
                flush=True,
            )

            assistant_message = {
                "role": "assistant",
                "result": result,
                "response_time": response_time,
                "show_distances": show_distances,
            }

            st.session_state.messages.append(
                assistant_message
            )

            display_answer(assistant_message)

        except Exception as e:

            print(
                f"[ResearchMate] Request failed: {type(e).__name__}: {e}",
                flush=True,
            )
            traceback.print_exception(type(e), e, e.__traceback__)
            details = exception_details(e)
            st.error(
                "Request failed:\n"
                + "\n".join(f"- {detail}" for detail in details)
            )

            error_text = " ".join(details).casefold()
            if (
                "503" in error_text
                or "unavailable" in error_text
                or "high demand" in error_text
            ):
                st.info(
                    "Gemini is temporarily unavailable or overloaded. "
                    "Wait briefly and retry; this does not by itself mean "
                    "the database or API key is misconfigured."
                )
            elif (
                "504" in error_text
                or "deadline_exceeded" in error_text
                or "deadline expired" in error_text
            ):
                st.info(
                    "Gemini did not finish this request before its deadline "
                    "(504). The combined question may need multiple model "
                    "calls; retry once, or split it into smaller questions."
                )
            elif "answer reviewer" in error_text:
                st.info(
                    "The answer could not pass its evidence and citation "
                    "check. Retry the question; this does not by itself mean "
                    "the database or API key is misconfigured."
                )
            else:
                st.info(
                    "Please verify that your RAG system, "
                    "vector database and API configuration are working."
                )


# =========================================================
# FOOTER
# =========================================================

st.markdown("---")

st.markdown(
    """
    <div class="footer">
        <strong>ResearchMate AI</strong><br>
        Intelligent Academic Search & Retrieval-Augmented Generation<br>
        ChromaDB · Gemini · Sentence Transformers
    </div>
    """,
    unsafe_allow_html=True
)
