# rag.py (updated process_document + small improvements)
from .extractor import extract_text
from .chunker import chunk_text_with_meta
from .embedder import embed_texts, embed_query
from .vector_store import build_index, search_index
from .llm import generate_answer
from . import db as _db  # expects db.py in same package / root
import os

DOCUMENT_STORE = {}   # { filename: { "chunks": [...], "metas": [...] } }


def process_document(file_path):
    """
    Extract → Chunk → Embed → Build FAISS index
    Also persists document metadata to MongoDB using db.save_document.
    Returns number of chunks created for the uploaded file.
    """
    global DOCUMENT_STORE

    filename = os.path.basename(file_path)

    # 1. Extract text
    text, _imgs = extract_text(file_path) if isinstance(extract_text, type(lambda: None)) else extract_text(file_path)
    # note: your extractor returns (text, images) in the version we saw; if your extractor just returns text, this still works.

    # 2. Chunk with metadata
    chunks = chunk_text_with_meta(
        text,
        source=filename,
        max_words=250,
        overlap=50
    )

    # Store for public usage
    DOCUMENT_STORE[filename] = {
        "chunks": chunks,
        "metas": [c["meta"] for c in chunks]
    }

    # 3. Flatten all chunks for indexing
    all_texts = []
    all_metas = []
    for doc in DOCUMENT_STORE.values():
        for c in doc["chunks"]:
            all_texts.append(c["text"])
        for m in doc["metas"]:
            all_metas.append(m)

    # 4. Embed all chunks
    embeddings = embed_texts(all_texts)

    # 5. Build FAISS index (vector_store)
    build_index(embeddings, all_metas)

    # 6. Persist document metadata to MongoDB
    try:
        _db.save_document(filename, {"pages": len(all_texts) and len(chunks)}, chunks_count=len(chunks))
    except Exception as e:
        print(f"[DB SAVE ERROR] {e}")

    print(f"Indexed {len(all_texts)} chunks total across {len(DOCUMENT_STORE)} files. (new file {filename} -> {len(chunks)} chunks)")
    return len(chunks)


def answer_question(question, top_k=3, model="llama3:8b"):
    """
    RAG flow used by endpoints:
    - returns dict { answer, citations }
    """
    if len(DOCUMENT_STORE) == 0:
        return {"answer": "No documents uploaded yet.", "citations": []}

    q_embed = embed_query(question)
    retrieved = search_index(q_embed, top_k=top_k)

    contexts = []
    citations = []
    # Flatten all chunks once (cache it lightly)
    all_chunks_flat = []
    for doc in DOCUMENT_STORE.values():
        all_chunks_flat.extend(doc["chunks"])

    for r in retrieved:
        idx = r["idx"]
        if idx < 0 or idx >= len(all_chunks_flat):
            continue
        chunk = all_chunks_flat[idx]
        contexts.append(chunk["text"])
        meta = chunk["meta"]
        citation_info = {
            "chunk_id": meta.get("chunk_id"),
            "source": meta.get("source"),
            "start_word": meta.get("start_word"),
            "end_word": meta.get("end_word"),
            "preview": chunk["text"][:200] + "...",
            "page": meta.get("page", None),
            "images": meta.get("images", [])
        }
        citations.append(citation_info)

    combined_context = "\n\n".join(contexts)
    answer = generate_answer(combined_context, question, model=model)

    return {"answer": answer, "citations": citations}