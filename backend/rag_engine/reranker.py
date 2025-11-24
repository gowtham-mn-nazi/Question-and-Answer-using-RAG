from sentence_transformers import CrossEncoder
import numpy as np
import threading

# Thread-safe model cache
_reranker = None
_reranker_lock = threading.Lock()

DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def get_reranker(model_name=DEFAULT_RERANKER_MODEL):
    """
    Loads the reranker only once (thread-safe).
    CrossEncoder is heavy → avoid reloading.
    """
    global _reranker

    with _reranker_lock:
        if _reranker is None:
            try:
                print(f"[RERANK] Loading model: {model_name} ...")
                _reranker = CrossEncoder(model_name)
                print("[RERANK] Model loaded.")
            except Exception as e:
                print(f"[RERANK ERROR] Could not load model: {e}")
                _reranker = None

    return _reranker


def normalize_scores(scores, method="minmax"):
    """
    Normalizes reranker scores.
    Available methods:
    - minmax (0–1)
    - softmax (probability distribution)
    - zscore (standardized)
    """
    scores = np.array(scores, dtype=float)

    if method == "softmax":
        exp_s = np.exp(scores - scores.max())
        return exp_s / exp_s.sum()

    if method == "zscore":
        mean = scores.mean()
        std = scores.std() or 1e-9
        return (scores - mean) / std

    # default: minmax scaling
    mn, mx = scores.min(), scores.max()
    if mx == mn:
        return np.ones_like(scores)
    return (scores - mn) / (mx - mn)


def rerank(question, candidates, top_k=None):
    """
    Rerank candidates using a cross-encoder.
    Returns sorted candidates with highest relevance first.

    Input:
    - question: str
    - candidates: list[ {"text": "...", "meta": {...}} ]
    - top_k: Optional → return only the top_k best chunks
    """

    # -- No candidates --
    if not candidates:
        return []

    reranker = get_reranker()
    if reranker is None:
        print("[RERANK WARNING] Falling back to FAISS ordering.")
        return candidates

    # -- Prepare pairs --
    try:
        pairs = [[question, c.get("text", "")] for c in candidates]
    except Exception as e:
        print(f"[RERANK ERROR] Invalid candidate format: {e}")
        return candidates

    # -- Score using reranker --
    try:
        scores = reranker.predict(pairs)
    except Exception as e:
        print(f"[RERANK ERROR] Prediction failed: {e}")
        return candidates

    # -- Normalize --
    scores = normalize_scores(scores, method="minmax")

    # -- Sort by relevance --
    ranked = sorted(
        zip(candidates, scores),
        key=lambda x: x[1],
        reverse=True
    )

    ranked_candidates = [c for c, s in ranked]

    # -- If top_k requested --
    if top_k is not None:
        return ranked_candidates[:top_k]

    return ranked_candidates