"""Streamlit version of the Deep Learning Study Buddy.

Run locally:

    streamlit run streamlit_app.py

Deploy on Streamlit Community Cloud with `streamlit_app.py` as the main file.
The app reuses the same LangChain prompt, memory, trimming, streaming and error
handling from `app.py`, so both interfaces stay in sync.
"""

import os

import streamlit as st

st.set_page_config(
    page_title="مساعد مذاكرة Deep Learning",
    page_icon="🧠",
    layout="centered",
)

# Streamlit Cloud stores secrets in st.secrets. Make them visible to app.py
# before importing it, because app.py reads GROQ_API_KEY at import time.
try:
    _secrets = dict(st.secrets)
except Exception:
    _secrets = {}

for _key in (
    "GROQ_API_KEY",
    "GROQ_MODEL",
    "LANGSMITH_API_KEY",
    "LANGSMITH_TRACING",
    "LANGSMITH_PROJECT",
):
    if _key not in os.environ and _key in _secrets:
        os.environ[_key] = str(_secrets[_key])

import app  # noqa: E402  (must be imported after the environment is ready)


st.markdown(
    """
    <style>
    [data-testid="stChatMessage"] {
        direction: rtl;
        text-align: right;
    }
    [data-testid="stChatInput"] textarea {
        direction: rtl;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🧠 مساعد مذاكرة Deep Learning")
st.caption(
    "دليف — اسأل في Neural Networks، Backpropagation، Optimizers، "
    "CNNs، LLMs، LangChain. الذاكرة داخل الجلسة فقط."
)

with st.sidebar:
    st.header("إزاي تستخدمه")
    st.markdown(
        """
        1. اكتب اسمك ومستواك في أول رسالة.
        2. اسأل عن أي مفهوم في المادة.
        3. جرّب «فاكر اسمي؟» عشان تتأكد إن الذاكرة شغالة.
        4. لو طلبت شرح بالتفصيل، البوت هيطول معاك.
        """
    )
    st.divider()
    st.caption(f"الموديل: `{app.MODEL}`")
    if st.button("🧹 مسح المحادثة", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


def stream_deltas(message, history):
    """Convert app.respond's cumulative text into deltas for st.write_stream."""
    previous = ""
    for chunk in app.respond(message, history):
        if chunk.startswith(previous):
            delta = chunk[len(previous):]
        else:
            delta = chunk
        previous = chunk
        if delta:
            yield delta


if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input("اكتب سؤالك في Deep Learning...")

if prompt:
    # The history passed to app.respond must not include the new user message,
    # because app.respond appends it itself.
    history = [dict(message) for message in st.session_state.messages]

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        answer = st.write_stream(stream_deltas(prompt, history))

    if not isinstance(answer, str):
        answer = "".join(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
