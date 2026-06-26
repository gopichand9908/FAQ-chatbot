import html
import os
from typing import Dict, List

import requests
import streamlit as st


API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
CHAT_URL = f"{API_BASE_URL}/chat"
ANALYTICS_URL = f"{API_BASE_URL}/analytics"


def inject_styles() -> None:
    """Apply the dark professional chatbot styling."""
    st.markdown(
        """
        <style>
        .stApp {
            background: #0e1117;
            color: #f8fafc;
        }
        [data-testid="stSidebar"] {
            background: #111827;
            border-right: 1px solid #263244;
        }
        .chat-shell {
            max-width: 880px;
            margin: 0 auto;
            padding: 0.5rem 0 2rem;
        }
        .app-title {
            font-size: 2rem;
            font-weight: 700;
            margin-bottom: 0.25rem;
        }
        .app-subtitle {
            color: #94a3b8;
            margin-bottom: 1.5rem;
        }
        .bubble-row {
            display: flex;
            margin: 0.75rem 0;
        }
        .bubble-row.user {
            justify-content: flex-end;
        }
        .bubble-row.assistant {
            justify-content: flex-start;
        }
        .bubble {
            max-width: 78%;
            padding: 0.85rem 1rem;
            border-radius: 14px;
            line-height: 1.55;
            border: 1px solid transparent;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.18);
        }
        .bubble.user {
            background: #2563eb;
            color: white;
            border-bottom-right-radius: 5px;
        }
        .bubble.assistant {
            background: #1f2937;
            color: #e5e7eb;
            border-color: #334155;
            border-bottom-left-radius: 5px;
        }
        .message-meta {
            color: #9ca3af;
            font-size: 0.78rem;
            margin-top: 0.45rem;
        }
        .sources {
            color: #cbd5e1;
            font-size: 0.82rem;
            margin-top: 0.55rem;
            border-top: 1px solid #334155;
            padding-top: 0.55rem;
        }
        .typing {
            color: #93c5fd;
            font-size: 0.9rem;
            padding: 0.75rem 0;
        }
        .metric-card {
            background: #172033;
            border: 1px solid #263244;
            border-radius: 8px;
            padding: 0.9rem;
            margin-bottom: 0.65rem;
        }
        .metric-label {
            color: #94a3b8;
            font-size: 0.78rem;
        }
        .metric-value {
            color: #f8fafc;
            font-size: 1.35rem;
            font-weight: 700;
        }
        div[data-testid="stForm"] {
            border: 1px solid #263244;
            background: #111827;
            border-radius: 8px;
            padding: 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def initialize_state() -> None:
    """Initialize Streamlit session state for chat history."""
    if "messages" not in st.session_state:
        st.session_state.messages = []


def recent_history(limit: int = 5) -> List[Dict[str, str]]:
    """Return the last messages sent to the backend as conversation memory."""
    return st.session_state.messages[-limit:]


def ask_backend(question: str) -> Dict:
    """Send a question and recent history to FastAPI."""
    payload = {"question": question, "history": recent_history()}
    try:
        response = requests.post(CHAT_URL, json=payload, timeout=180)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.ConnectionError:
        return {
            "answer": "Backend is not reachable. Start FastAPI on port 8000.",
            "confidence_score": 0.0,
            "sources": [],
        }
    except requests.exceptions.HTTPError:
        try:
            detail = response.json().get("detail", response.text)
        except Exception:
            detail = response.text
        return {"answer": f"Backend error: {detail}", "confidence_score": 0.0, "sources": []}
    except requests.exceptions.Timeout:
        return {
            "answer": "The request timed out. Try again in a moment.",
            "confidence_score": 0.0,
            "sources": [],
        }
    except Exception as exc:
        return {"answer": f"Unexpected error: {exc}", "confidence_score": 0.0, "sources": []}


def get_analytics() -> Dict:
    """Fetch analytics data from the backend dashboard endpoint."""
    try:
        response = requests.get(ANALYTICS_URL, timeout=15)
        response.raise_for_status()
        return response.json()
    except Exception:
        return {
            "total_chats": 0,
            "successful_answers": 0,
            "failed_queries": 0,
            "average_confidence_score": 0.0,
            "most_asked_questions": [],
        }


def source_label(source: Dict) -> str:
    """Format one source citation label."""
    faq_id = source.get("faq_id", "?")
    score = source.get("similarity_score", 0.0)
    return f"FAQ #{faq_id} ({score:.2f})"


def render_message(message: Dict[str, str]) -> None:
    """Render one message as a styled chat bubble."""
    role = message["role"]
    content = html.escape(message["content"])
    confidence = message.get("confidence_score")
    sources = message.get("sources", [])

    meta = ""
    if role == "assistant" and confidence is not None:
        meta = f"<div class='message-meta'>Confidence: {confidence:.2f}</div>"

    citations = ""
    if role == "assistant" and sources:
        labels = ", ".join(source_label(source) for source in sources)
        citations = f"<div class='sources'>Sources: {html.escape(labels)}</div>"

    st.markdown(
        f"""
        <div class="bubble-row {role}">
            <div class="bubble {role}">
                {content}
                {meta}
                {citations}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_history() -> None:
    """Render all current session messages."""
    for message in st.session_state.messages:
        render_message(message)


def render_metric(label: str, value) -> None:
    """Render one compact dashboard metric."""
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{html.escape(label)}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> None:
    """Render sidebar controls and analytics dashboard."""
    analytics = get_analytics()
    st.sidebar.title("FAQ Assistant")
    st.sidebar.caption("RAG chatbot with memory, citations, and confidence gating.")

    if st.sidebar.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.sidebar.divider()
    st.sidebar.subheader("Analytics")
    render_metric("Total chats", analytics["total_chats"])
    render_metric("Successful answers", analytics["successful_answers"])
    render_metric("Failed queries", analytics["failed_queries"])
    render_metric("Average confidence", analytics["average_confidence_score"])

    st.sidebar.subheader("Most asked")
    most_asked = analytics.get("most_asked_questions", [])
    if most_asked:
        for item in most_asked:
            st.sidebar.write(f"{item['count']} - {item['question']}")
    else:
        st.sidebar.caption("No questions recorded yet.")


st.set_page_config(page_title="FAQ Chatbot", page_icon=":speech_balloon:", layout="wide")
inject_styles()
initialize_state()
render_sidebar()

st.markdown("<div class='chat-shell'>", unsafe_allow_html=True)
st.markdown("<div class='app-title'>FAQ Chatbot</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='app-subtitle'>Ask a question, then ask follow-ups. The bot answers only from retrieved FAQs.</div>",
    unsafe_allow_html=True,
)

render_history()

with st.form("chat_form", clear_on_submit=True):
    question = st.text_input(
        "Message",
        placeholder="What is refund policy?",
        label_visibility="collapsed",
    )
    submitted = st.form_submit_button("Send", use_container_width=True)

if submitted and question.strip():
    user_question = question.strip()
    st.session_state.messages.append({"role": "user", "content": user_question})

    render_message({"role": "user", "content": user_question})
    typing_placeholder = st.empty()
    typing_placeholder.markdown(
        "<div class='typing'>Assistant is typing...</div>",
        unsafe_allow_html=True,
    )

    with st.spinner("Searching FAQs and generating answer..."):
        result = ask_backend(user_question)

    typing_placeholder.empty()
    assistant_message = {
        "role": "assistant",
        "content": result.get("answer", "No answer returned."),
        "confidence_score": result.get("confidence_score", 0.0),
        "sources": result.get("sources", []),
    }
    st.session_state.messages.append(assistant_message)
    render_message(assistant_message)
elif submitted:
    st.warning("Please enter a question.")

st.markdown("</div>", unsafe_allow_html=True)
