import requests
import json
import traceback

# Base URL for all Ollama models
OLLAMA_URL = "http://localhost:11434/api/generate"

# Fallback model if big model fails
FALLBACK_MODEL = "llama3:3b"


def build_prompt(context: str, question: str) -> str:
    """Produces a stable, high-quality instruction RAG prompt."""
    return f"""
You are an intelligent and accurate RAG assistant. 
You must answer ONLY using the information in the context below.
Do NOT rely on prior knowledge. 
If the context does not contain enough information, reply exactly:
"The information is not available in the document."

Context:
{context}

User Question:
{question}

Answer clearly and concisely:
""".strip()


def call_ollama(model: str, prompt: str, timeout: int = 120):
    """Low-level Ollama request handler with safe errors."""

    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False
    }

    try:
        res = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=timeout
        )

        if res.status_code != 200:
            return None, f"HTTP {res.status_code}: {res.text}"

        try:
            data = res.json()
        except json.JSONDecodeError:
            return None, "Invalid JSON returned by Ollama."

        if "error" in data:
            return None, data["error"]

        if "response" not in data:
            return None, "Unexpected response format."

        return data["response"], None

    except requests.exceptions.ConnectionError:
        return None, "Cannot connect to Ollama. Is it running?"

    except requests.exceptions.Timeout:
        return None, "Request timed out — model may be too large."

    except Exception as e:
        return None, f"Unhandled exception: {str(e)}"


def generate_answer(context, question, model="llama3:8b", timeout=120):
    """
    Final RAG LLM generator.
    ✔ Clean prompt
    ✔ Handles JSON errors, timeout errors
    ✔ Automatic fallback (8b → 3b)
    ✔ Prevents fallback loops
    ✔ Works with ANY Ollama model
    """

    # --- Safety: ensure context ---
    if not context or not context.strip():
        context = "No relevant information found in the document."

    prompt = build_prompt(context, question)

    print(f"\n🧠 [LLM] Query → Model={model}")

    # ----- First attempt -----
    answer, error = call_ollama(model, prompt, timeout)

    if answer is not None:
        return answer.strip()

    print(f"⚠️ [LLM ERROR] {error}")

    # ----- Trigger fallback model -----
    if model != FALLBACK_MODEL:
        print(f"🔁 Switching to fallback model: {FALLBACK_MODEL}")
        answer, error = call_ollama(FALLBACK_MODEL, prompt, timeout)

        if answer is not None:
            return answer.strip()

        # if fallback also fails:
        return f"LLM Error (fallback failed): {error}"

    # If original request was already on fallback model:
    return f"LLM Error: {error}"