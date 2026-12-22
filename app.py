import os
import time
import streamlit as st
from dotenv import load_dotenv

from src.rag_pipeline import build_index, ask_question

load_dotenv()

st.set_page_config(
    page_title="DocuMind AI | RAG Assistant",
    page_icon="📚",
    layout="wide",
)

st.title("📚 DocuMind AI")
st.caption("Chat with your PDF documents using Retrieval-Augmented Generation (RAG).")

with st.sidebar:
    st.header("Configuration")
    model_name = st.text_input(
        "Gemini model",
        value=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        help="Use a model currently enabled for your Google AI Studio API key.",
    )
    top_k = st.slider("Number of retrieved chunks", 2, 8, 4)
    st.markdown("---")
    st.markdown("**Pipeline**")
    st.caption("PDF → extraction → chunking → embeddings → ChromaDB → retrieval → Gemini")

if "retriever" not in st.session_state:
    st.session_state.retriever = None
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []
if "messages" not in st.session_state:
    st.session_state.messages = []

uploads = st.file_uploader(
    "Upload PDF documents",
    type=["pdf"],
    accept_multiple_files=True,
    help="Text-based PDFs are supported. Scanned PDFs require OCR.",
)

left, right = st.columns([1, 2])
with left:
    process = st.button("Process documents", type="primary", use_container_width=True)
with right:
    if st.session_state.indexed_files:
        st.success("Indexed: " + ", ".join(st.session_state.indexed_files))
    else:
        st.info("Upload PDFs, then click Process documents.")

if process:
    if not uploads:
        st.warning("Please upload at least one PDF.")
    else:
        try:
            with st.spinner("Extracting text, creating embeddings and saving to ChromaDB..."):
                collection_name = "documind_" + str(int(time.time()))
                retriever, chunk_count = build_index(
                    uploads,
                    collection_name=collection_name,
                )
                st.session_state.retriever = retriever
                st.session_state.indexed_files = [f.name for f in uploads]
                st.session_state.messages = []
            st.success(f"Indexed {len(uploads)} PDF(s) into {chunk_count} chunks.")
        except Exception as exc:
            st.error(f"Document processing failed: {exc}")

st.divider()
st.subheader("Ask your documents")

if st.session_state.retriever is None:
    st.info("Process one or more PDFs to start asking questions.")
else:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                with st.expander("Sources used"):
                    for source in message["sources"]:
                        st.markdown(f"**{source['source']} — page {source['page']}**")
                        st.caption(source["preview"])

    question = st.chat_input("Ask a question about your uploaded documents...")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Retrieving relevant passages and generating answer..."):
                    answer, sources = ask_question(
                        question=question,
                        retriever=st.session_state.retriever,
                        api_key=os.getenv("GEMINI_API_KEY", ""),
                        model_name=model_name,
                        top_k=top_k,
                    )
                st.markdown(answer)
                if sources:
                    with st.expander("Sources used"):
                        for source in sources:
                            st.markdown(f"**{source['source']} — page {source['page']}**")
                            st.caption(source["preview"])
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                })
            except Exception as exc:
                st.error(f"Answer generation failed: {exc}")
                st.caption("Check your API key, selected model, internet connection and API quota.")
