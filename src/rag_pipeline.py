import os
import re
import time
import hashlib
from typing import List, Dict, Tuple

import chromadb
import fitz
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from google import genai
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")
COLLECTION_PREFIX = "documind"
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)

_embedding_function = None
_chroma_client = None


def get_embedding_function():
    """Load one local Sentence Transformers embedding function and reuse it."""
    global _embedding_function
    if _embedding_function is None:
        _embedding_function = SentenceTransformerEmbeddingFunction(
            model_name=EMBEDDING_MODEL
        )
    return _embedding_function


def get_chroma_client():
    """Persistent local ChromaDB client."""
    global _chroma_client
    if _chroma_client is None:
        os.makedirs(CHROMA_PATH, exist_ok=True)
        _chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
    return _chroma_client


def extract_pdf_pages(uploaded_file) -> List[Dict]:
    """Extract text page-by-page, preserving source filename and 1-based page."""
    content = uploaded_file.getvalue()
    pages = []
    with fitz.open(stream=content, filetype="pdf") as pdf:
        for page_no, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()
            if text:
                pages.append({
                    "text": text,
                    "source": uploaded_file.name,
                    "page": page_no,
                })
    return pages


def split_pages(pages: List[Dict]) -> List[Dict]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = []
    for page in pages:
        pieces = splitter.split_text(page["text"])
        for index, piece in enumerate(pieces):
            if piece.strip():
                chunks.append({
                    "text": piece.strip(),
                    "source": page["source"],
                    "page": int(page["page"]),
                    "chunk": index,
                })
    return chunks


def build_index(uploaded_files, collection_name=None) -> Tuple[Dict, int]:
    """Create a Chroma collection and add document chunks with local embeddings."""
    all_pages = []
    for uploaded_file in uploaded_files:
        all_pages.extend(extract_pdf_pages(uploaded_file))

    if not all_pages:
        raise ValueError(
            "No selectable text was found. This version supports text-based PDFs; "
            "scanned PDFs need an OCR module."
        )

    chunks = split_pages(all_pages)
    if not chunks:
        raise ValueError("No text chunks were created from the uploaded PDFs.")

    if collection_name is None:
        collection_name = COLLECTION_PREFIX + "_" + str(int(time.time()))

    client = get_chroma_client()
    embedding_function = get_embedding_function()
    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=embedding_function,
        metadata={"hnsw:space": "cosine"},
    )

    ids, documents, metadatas = [], [], []
    for i, chunk in enumerate(chunks):
        stable = f"{chunk['source']}|{chunk['page']}|{chunk['chunk']}|{i}"
        digest = hashlib.sha1(stable.encode("utf-8")).hexdigest()
        ids.append(digest)
        documents.append(chunk["text"])
        metadatas.append({
            "source": chunk["source"],
            "page": int(chunk["page"]),
            "chunk": int(chunk["chunk"]),
        })

    batch_size = 100
    for start in range(0, len(ids), batch_size):
        end = start + batch_size
        collection.add(
            ids=ids[start:end],
            documents=documents[start:end],
            metadatas=metadatas[start:end],
        )

    return {
        "client": client,
        "collection": collection,
        "collection_name": collection_name,
    }, len(chunks)


def retrieve(question: str, retriever: Dict, top_k: int = 4) -> List[Dict]:
    result = retriever["collection"].query(
        query_texts=[question],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    documents = result.get("documents", [[]])[0]
    metadatas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]

    hits = []
    for text, metadata, distance in zip(documents, metadatas, distances):
        hits.append({
            "text": text,
            "source": metadata.get("source", "Unknown"),
            "page": metadata.get("page", "?"),
            "distance": float(distance),
        })
    return hits


def ask_question(
    question: str,
    retriever: Dict,
    api_key: str,
    model_name: str,
    top_k: int = 4,
):
    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing. Add it to your .env file.")

    hits = retrieve(question, retriever, top_k=top_k)
    if not hits:
        return "I could not find relevant information in the indexed documents.", []

    context = "\n\n".join(
        f"[Source {i}: {hit['source']}, page {hit['page']}]\n{hit['text']}"
        for i, hit in enumerate(hits, start=1)
    )

    prompt = f"""
You are DocuMind AI, a careful document question-answering assistant.
Use ONLY the context below to answer the user's question.
If the context does not contain the answer, clearly say:
"I could not find this information in the uploaded documents."
Do not invent facts or use outside knowledge.
Be clear and concise. When appropriate, cite source labels like [Source 1].

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
    )
    answer = getattr(response, "text", None)
    if not answer:
        raise RuntimeError("Gemini returned an empty response.")

    sources = []
    seen = set()
    for hit in hits:
        key = (hit["source"], hit["page"])
        if key not in seen:
            seen.add(key)
            sources.append({
                "source": hit["source"],
                "page": hit["page"],
                "preview": hit["text"][:400] + ("..." if len(hit["text"]) > 400 else ""),
                "distance": hit["distance"],
            })
    return answer.strip(), sources
