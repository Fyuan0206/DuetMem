"""Model backends for the callables DuetMem accepts.

The chat client needs only the standard library. The embedder and reranker
need the optional sentence-transformers dependency.
"""

import json
from collections.abc import Callable, Sequence
from urllib.request import Request, urlopen


def chat(
    base_url: str,
    model: str,
    api_key: str = "",
    *,
    temperature: float = 0.0,
    max_tokens: int = 4096,
    timeout: float = 300.0,
) -> Callable[[str], str]:
    """Complete a prompt through an OpenAI-compatible endpoint such as vLLM.

    Raise ValueError for malformed, empty, or explicitly truncated/filtered
    responses so ingestion can retry. The string-returning interface does
    not audit model aliases or usage; evaluation clients do that separately.
    """
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    def complete(prompt: str) -> str:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        request = Request(url, json.dumps(payload).encode("utf-8"), headers)
        with urlopen(request, timeout=timeout) as response:
            reply = json.load(response)
        try:
            choice = reply["choices"][0]
            reason = choice.get("finish_reason")
            content = choice["message"]["content"]
        except (KeyError, IndexError, TypeError, AttributeError) as problem:
            raise ValueError("Chat response has no usable text choice") from problem
        if reason is not None and reason != "stop":
            raise ValueError(f"Chat response did not complete normally: {reason}")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Chat response content must be non-empty text")
        return content

    return complete


def embedder(
    model: str = "BAAI/bge-small-en-v1.5", device: str | None = None
) -> Callable[[str], Sequence[float]]:
    """Embed text with a local sentence-transformers model. The default has 384 dimensions."""
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(model, device=device)
    return lambda text: encoder.encode(text, normalize_embeddings=True).tolist()


def reranker(
    model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", device: str | None = None
) -> Callable[[str, Sequence[str]], Sequence[float]]:
    """Score passages against a query with a local cross-encoder."""
    from sentence_transformers import CrossEncoder

    scorer = CrossEncoder(model, device=device)
    return lambda query, texts: scorer.predict([(query, text) for text in texts]).tolist()
