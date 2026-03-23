import streamlit as st
import requests
import re

API_URL = "http://127.0.0.1:8000"

# ── Page Config ─────────────────────────
st.set_page_config(page_title="Clinical AI Assistant", layout="wide")

st.title("🏥 Clinical AI Assistant")

# ── Session State ───────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

if "history" not in st.session_state:
    st.session_state.history = []

# ── Sidebar ─────────────────────────────
st.sidebar.header("📄 Upload Document")

# Clear chat
if st.sidebar.button("🧹 Clear Chat"):
    st.session_state.messages = []

# System info
st.sidebar.markdown("### ⚙️ System Info")
st.sidebar.write("Embedding: BGE (bge-base-en-v1.5)")
st.sidebar.write("LLM: Groq (LLaMA 3.1)")
st.sidebar.write("Vector DB: Qdrant")

# Upload
uploaded_file = st.sidebar.file_uploader("Upload PDF", type=["pdf"])

if uploaded_file:
    with st.spinner("📄 Processing document..."):
        try:
            files = {"file": (uploaded_file.name, uploaded_file, "application/pdf")}
            res = requests.post(f"{API_URL}/ingest", files=files)

            if res.status_code == 200:
                data = res.json()
                st.sidebar.success("✅ Document ingested")
                st.sidebar.metric("Chunks Stored", data["chunks_created"])
                st.sidebar.write(f"Doc ID: {data['doc_id']}")
            else:
                st.sidebar.error("❌ Upload failed")
        except:
            st.sidebar.error("⚠️ Backend not reachable")

# ── Query History ───────────────────────
st.sidebar.markdown("### 🕘 Query History")
for q in st.session_state.history[-5:]:
    st.sidebar.write(f"• {q}")

# ── Highlight Function ──────────────────
def highlight(text):
    keywords = [
        "fever", "cough", "fatigue", "bronchitis",
        "diabetes", "hypertension", "infection"
    ]
    for word in keywords:
        text = re.sub(f"(?i)({word})", r"**\1**", text)
    return text

# ── Chat Input ──────────────────────────
user_input = st.chat_input("Ask clinical question...")

if user_input:
    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    st.session_state.history.append(user_input)

    with st.spinner("🧠 Analyzing clinical data..."):
        try:
            res = requests.post(
                f"{API_URL}/query",
                json={"question": user_input, "top_k": 3}
            )

            if res.status_code == 200:
                data = res.json()

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": data["answer"],
                    "sources": data.get("sources", [])
                })
            else:
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": "❌ Query failed",
                    "sources": []
                })

        except:
            st.session_state.messages.append({
                "role": "assistant",
                "content": "⚠️ Backend connection error",
                "sources": []
            })

# ── Display Chat ─────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):

        # Styled messages
        if msg["role"] == "assistant":
            st.markdown(f"💡 {highlight(msg['content'])}")
        else:
            st.markdown(f"🧑 {msg['content']}")

        # Sources + confidence
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander("📚 Sources"):
                for s in msg["sources"]:
                    st.progress(min(s["score"], 1.0))
                    st.write(
                        f"📄 {s['filename']} | "
                        f"ID: {s['doc_id']} | "
                        f"Score: {s['score']}"
                    )

# ── Divider ─────────────────────────────
st.markdown("---")

# ── Summary Button ──────────────────────
if st.button("🧾 Generate Patient Summary"):

    summary_prompt = """
Provide structured clinical summary:

🩺 Diagnosis:
- 

🤒 Symptoms:
- 

💊 Medications:
- 

📌 Advice:
- 

Only use document context.
Do not assume anything.
"""

    with st.spinner("📋 Generating summary..."):
        try:
            res = requests.post(
                f"{API_URL}/query",
                json={"question": summary_prompt, "top_k": 5}
            )

            if res.status_code == 200:
                summary = res.json()["answer"]

                st.subheader("📋 Patient Summary")

                # Styled summary box
                st.markdown("""
                <style>
                .summary-box {
                    padding: 20px;
                    border-radius: 12px;
                    background-color: #1f3d2b;
                    border: 1px solid #2ecc71;
                    margin-bottom: 20px;
                }
                </style>
                """, unsafe_allow_html=True)

                st.markdown(
                    f'<div class="summary-box">{summary}</div>',
                    unsafe_allow_html=True
                )

            else:
                st.error("❌ Failed to generate summary")

        except:
            st.error("⚠️ Backend not reachable")