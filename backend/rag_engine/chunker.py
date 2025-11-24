import re
import nltk

# Ensure sentence tokenizer is available
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt")


def clean_text(text):
    """Basic cleanup."""
    if not text:
        return ""
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def split_into_sentences(text):
    """Sentence-aware splitting."""
    try:
        return nltk.sent_tokenize(text)
    except:
        # Fallback if tokenizer fails
        return text.split(". ")


def chunk_text_with_meta(
    text,
    source="",
    max_words=250,
    overlap=50
):
    """
    🚀 Upgraded Chunker:
    - Sentence-aware chunking
    - Corrected overlap logic
    - Prevents negative or excessive overlap
    - Ensures clean metadata for RAG citations
    """

    if not text or not text.strip():
        return []

    text = clean_text(text)
    sentences = split_into_sentences(text)

    chunks = []
    current_chunk = []
    current_word_count = 0
    chunk_id = 0

    word_index = 0  # global position for citations

    for sent in sentences:
        words = sent.split()
        num_words = len(words)

        # Not enough space → finalize current chunk
        if current_word_count + num_words > max_words and current_chunk:
            final_text = " ".join(current_chunk)

            chunks.append({
                "text": final_text,
                "meta": {
                    "chunk_id": chunk_id,
                    "source": source,
                    "start_word": word_index,
                    "end_word": word_index + current_word_count,
                    "total_words": current_word_count
                }
            })

            # Move global index forward
            word_index += current_word_count

            # Apply overlap safely
            if overlap > 0:
                overlap_words = final_text.split()[-overlap:]
            else:
                overlap_words = []

            # Reset chunk
            chunk_id += 1
            current_chunk = list(overlap_words)
            current_word_count = len(current_chunk)

        # Add current sentence
        current_chunk.append(sent)
        current_word_count += num_words

    # Add last chunk
    if current_chunk:
        final_text = " ".join(current_chunk)

        chunks.append({
            "text": final_text,
            "meta": {
                "chunk_id": chunk_id,
                "source": source,
                "start_word": word_index,
                "end_word": word_index + current_word_count,
                "total_words": current_word_count
            }
        })

    return chunks