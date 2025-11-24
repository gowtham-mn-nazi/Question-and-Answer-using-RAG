from sentence_transformers import SentenceTransformer
import numpy as np
import threading

# Cache embedding models (thread-safe)
_model_cache = {}
_model_lock = threading.Lock()

DEFAULT_EMBED_MODEL = "all-mpnet-base-v2"
DEFAULT_EMBED_DIM = 768  # mpnet output size


def get_embedder(model_name=DEFAULT_EMBED_MODEL):
    """
    Load an embedding model only once.
    Thread-safe + supports GPU if available.
    """
    with _model_lock:
        if model_name not in _model_cache:
            print(f"[Embedding] Loading model: {model_name} ...")
            model = SentenceTransformer(model_name)

            # Use GPU if available
            try:
                model.to("cuda")
                print("[Embedding] Using GPU (CUDA)")
            except:
                print("[Embedding] Using CPU")

            _model_cache[model_name] = model
            print("[Embedding] Model loaded.")

    return _model_cache[model_name]


def embed_texts(
    text_list,
    model_name=DEFAULT_EMBED_MODEL,
    batch_size=16,
    normalize=True
):
    """
    Embed multiple text chunks efficiently.
    Includes optional L2-normalization for FAISS cosine similarity.
    """
    if not text_list:
        return np.zeros((0, DEFAULT_EMBED_DIM), dtype="float32")

    model = get_embedder(model_name)

    embeddings = model.encode(
        text_list,
        convert_to_numpy=True,
        batch_size=batch_size,
        normalize_embeddings=normalize,   # ⭐ Fast cosine similarity support
        show_progress_bar=False
    ).astype("float32")

    return embeddings


def embed_query(
    question,
    model_name=DEFAULT_EMBED_MODEL,
    normalize=True
):
    """
    Embed a single user question.
    Always returns (1, D) shaped float32 vector.
    """
    if not question or not question.strip():
        return np.zeros((1, DEFAULT_EMBED_DIM), dtype="float32")

    model = get_embedder(model_name)

    embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=normalize,
        show_progress_bar=False
    ).astype("float32")

    return embedding