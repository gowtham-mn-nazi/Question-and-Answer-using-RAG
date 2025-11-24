import faiss
import numpy as np
import threading
import os

# Thread safety for concurrent FastAPI calls
_index_lock = threading.Lock()

# Global store
index = None
metadata = []             # list of chunk metadata
stored_embeddings = None  # full embeddings (optional use)
EMBED_DIM = None

# Folder for FAISS persistence
FAISS_DIR = "faiss_store"
os.makedirs(FAISS_DIR, exist_ok=True)
INDEX_FILE = os.path.join(FAISS_DIR, "index.faiss")
META_FILE = os.path.join(FAISS_DIR, "metadata.npy")


def _save_faiss(index, metadata):
    """Persist FAISS index + metadata to disk."""
    try:
        faiss.write_index(index, INDEX_FILE)
        np.save(META_FILE, np.array(metadata, dtype=object))
        print("💾 FAISS index saved to disk.")
    except Exception as e:
        print(f"[FAISS SAVE ERROR] {e}")


def _load_faiss():
    """Load persisted FAISS index + metadata if present."""
    global index, metadata, EMBED_DIM

    if os.path.exists(INDEX_FILE) and os.path.exists(META_FILE):
        try:
            print("📥 Loading FAISS index from disk...")
            index = faiss.read_index(INDEX_FILE)
            metadata = np.load(META_FILE, allow_pickle=True).tolist()
            EMBED_DIM = index.d
            print(f"✅ Loaded FAISS with {len(metadata)} vectors.")
            return True
        except Exception as e:
            print(f"[FAISS LOAD ERROR] {e}")

    return False


# Load FAISS on startup (if exists)
_load_faiss()


# ----------------------------------------------------
# BUILD INDEX
# ----------------------------------------------------
def build_index(embeddings, metas):
    """
    Build a FAISS cosine similarity index.
    - embeddings: numpy array (N, D)
    - metas: list of metadata dictionaries
    """

    global index, metadata, stored_embeddings, EMBED_DIM

    if embeddings is None or len(embeddings) == 0:
        raise ValueError("❌ No embeddings provided to build index.")

    embeddings = embeddings.astype("float32")
    stored_embeddings = embeddings
    metadata = metas
    EMBED_DIM = embeddings.shape[1]

    # Normalize for cosine similarity
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1e-10
    emb_norm = embeddings / norms

    with _index_lock:
        print("⚙️ Building FAISS index...")

        # Try GPU acceleration if available
        try:
            res = faiss.StandardGpuResources()
            cpu_index = faiss.IndexFlatIP(EMBED_DIM)
            index = faiss.index_cpu_to_gpu(res, 0, cpu_index)
            index.add(emb_norm)
            print("⚡ Using GPU FAISS.")
        except Exception:
            index = faiss.IndexFlatIP(EMBED_DIM)
            index.add(emb_norm)
            print("🖥️ Using CPU FAISS.")

        # Save new index
        _save_faiss(index, metadata)

    print(f"✅ FAISS index built with {len(embeddings)} vectors.")


# ----------------------------------------------------
# SEARCH INDEX
# ----------------------------------------------------
def search_index(query_emb, top_k=5):
    """
    Search FAISS index using cosine similarity.
    Returns list of:
        { idx, score, meta }
    """

    global index, metadata, EMBED_DIM

    if index is None:
        print("⚠️ FAISS index is empty — no documents uploaded.")
        return []

    if query_emb is None or query_emb.size == 0:
        print("⚠️ Query embedding empty.")
        return []

    # Ensure float32
    q = np.array(query_emb, dtype="float32")

    # Normalize query embedding
    q_norms = np.linalg.norm(q, axis=1, keepdims=True)
    q_norms[q_norms == 0] = 1e-10
    q_norm = q / q_norms

    # Search
    with _index_lock:
        scores, idxs = index.search(q_norm, top_k)

    results = []

    for score, idx in zip(scores[0], idxs[0]):
        if idx < 0 or idx >= len(metadata):
            continue

        # Remove low-quality scores (e.g. < 0.1 cosine sim)
        if score < 0.05:
            continue

        results.append({
            "idx": int(idx),
            "score": float(score),
            "meta": metadata[idx],
        })

    return results