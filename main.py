import streamlit as st
import tempfile

from langchain_community.chat_message_histories import ChatMessageHistory
from rag_engine import process_pdf, get_rag_chain

def main():
    st.set_page_config(
        page_title="PDF Chatbot",
        page_icon="📄"
    )

    st.title("📄 PDF Chatbot")

# -----------------------------
# Session State Initialization
# -----------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "chat_history" not in st.session_state:
    st.session_state.chat_history = ChatMessageHistory()

if "retriever" not in st.session_state:
    st.session_state.retriever = None


# -----------------------------
# Sidebar: PDF Upload
# -----------------------------
with st.sidebar:
    st.header("Upload PDF")

    uploaded_file = st.file_uploader("Choose a PDF", type="pdf")

    if uploaded_file and st.button("Process PDF"):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.getvalue())
            pdf_path = tmp.name

        with st.spinner("Indexing PDF..."):
            st.session_state.retriever = process_pdf(pdf_path)
            st.success("PDF indexed. Start chatting!")


# -----------------------------
# Display Chat History
# -----------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


# -----------------------------
# Chat Input
# -----------------------------
if user_input := st.chat_input("Ask something about your PDF"):
    if not st.session_state.retriever:
        st.error("Please upload and process a PDF first.")
    else:
        # Show user message
        st.session_state.messages.append(
            {"role": "user", "content": user_input}
        )
        with st.chat_message("user"):
            st.markdown(user_input)

        # Create RAG chain
        rag_chain = get_rag_chain(st.session_state.retriever)

        # Invoke chain WITH memory
        response = rag_chain.invoke({
            "input": user_input,
            "chat_history": st.session_state.chat_history.messages
        })

        answer = response.content

        # Show assistant message
        with st.chat_message("assistant"):
            st.markdown(answer)

        st.session_state.messages.append(
            {"role": "assistant", "content": answer}
        )

        # Update memory (IMPORTANT)
        st.session_state.chat_history.add_user_message(user_input)
        st.session_state.chat_history.add_ai_message(answer)

if __name__ == "__main__":
    main()