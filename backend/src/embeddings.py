"""Gemini text embeddings (text-embedding-004) — used for semantic pre-ranking.

Why use Gemini embeddings here:
- Same SDK + API key as the chat model (no extra dependency).
- Separate quota from chat completions (1500 RPM on free tier).
- Batch endpoint (100 texts per request) — fast.

Hybrid scoring fuses these semantic similarities with the existing lexical ranker
in `src/ranker.py`.
"""
import os
import math
import time
from typing import List
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()
_API_KEY = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
if _API_KEY:
    genai.configure(api_key=_API_KEY)

EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "models/gemini-embedding-001")
# gemini-embedding-001 free tier: 100 RPM, 30K TPM, 1K RPD.
# We cap batch size + text length to stay under TPM (each trial criteria can be ~1K tokens).
BATCH = 20
MAX_CHARS_PER_TEXT = 1500       # ~375 tokens per text → 20 × 375 = 7500 tokens per batch (safe under 30K TPM)
INTER_BATCH_SLEEP = 0.8         # small spacing between batches to stay below 100 RPM
EMBED_DIM = 3072                # gemini-embedding-001 default; used for zero-vector fallback


def _truncate(text: str, max_chars: int = MAX_CHARS_PER_TEXT) -> str:
    if not text:
        return ""
    return text[:max_chars]


def _embed_batch(texts: List[str], task_type: str, attempt: int = 0) -> List[List[float]]:
    """Single batched call. Returns one embedding per input text. Exponential backoff
    on rate-limit; longer waits because TPM windows are 60s long."""
    if not texts:
        return []
    cleaned = [_truncate(t or " ") for t in texts]
    try:
        result = genai.embed_content(
            model=EMBED_MODEL,
            content=cleaned,
            task_type=task_type,
        )
        emb = result["embedding"]
        # When the SDK gets a single string, it returns one flat list; when it gets a list,
        # it returns a list of lists. Normalize both cases.
        if emb and isinstance(emb[0], (int, float)):
            emb = [emb]
        return emb
    except Exception as e:
        msg = str(e).lower()
        rate = any(s in msg for s in ("429", "quota", "exhaust", "rate"))
        if rate and attempt < 4:
            # TPM windows reset every 60s; back off long enough to clear it
            delay = 20 + attempt * 20  # 20s, 40s, 60s, 80s
            print(f"      ! Embedding rate-limit (attempt {attempt+1}); sleeping {delay}s...")
            time.sleep(delay)
            return _embed_batch(texts, task_type, attempt + 1)
        print(f"      ! Embedding error ({type(e).__name__}); using zero vectors. {str(e)[:200]}")
        return [[0.0] * EMBED_DIM for _ in cleaned]


def embed_texts(texts: List[str], task_type: str = "RETRIEVAL_DOCUMENT") -> List[List[float]]:
    """Batch-embed a list of texts. task_type: 'RETRIEVAL_QUERY' for the query/patient,
    'RETRIEVAL_DOCUMENT' for trials (asymmetric retrieval, recommended by Google)."""
    out: List[List[float]] = []
    n_batches = (len(texts) + BATCH - 1) // BATCH
    for bi, i in enumerate(range(0, len(texts), BATCH)):
        out.extend(_embed_batch(texts[i:i + BATCH], task_type))
        if bi < n_batches - 1:
            time.sleep(INTER_BATCH_SLEEP)
    return out


def embed_one(text: str, task_type: str = "RETRIEVAL_QUERY") -> List[float]:
    res = embed_texts([text], task_type=task_type)
    return res[0] if res else [0.0] * 768


def cosine(a: List[float], b: List[float]) -> float:
    """Cosine similarity for two equal-length vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)
