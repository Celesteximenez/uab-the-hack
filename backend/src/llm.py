"""Shared Gemini client with backoff for the free-tier."""
import os
import time
from typing import Any, Callable
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

# Default: Gemini 3.1 Flash Lite (15 RPM, 500 RPD, 250K TPM on free tier)
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
TEMPERATURE = float(os.getenv("GEMINI_TEMPERATURE", "0.1"))
# langchain-google-genai reads GOOGLE_API_KEY by default; user's .env uses GEMINI_API_KEY
API_KEY = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")

llm = ChatGoogleGenerativeAI(
    model=MODEL_NAME,
    temperature=TEMPERATURE,
    max_tokens=4096,
    google_api_key=API_KEY,
)


def call_with_retry(fn: Callable[[], Any], max_attempts: int = 4, base_delay: float = 4.0) -> Any:
    """Run an LLM call with exponential backoff on rate-limit / transient errors."""
    last_err = None
    for attempt in range(max_attempts):
        try:
            return fn()
        except Exception as e:
            msg = str(e).lower()
            last_err = e
            rate_limited = "429" in msg or "quota" in msg or "rate" in msg or "exhaust" in msg
            if attempt == max_attempts - 1 or not (rate_limited or "503" in msg or "500" in msg):
                raise
            delay = base_delay * (2 ** attempt)
            print(f"   ! LLM error ({type(e).__name__}); retrying in {delay:.0f}s")
            time.sleep(delay)
    raise last_err  # unreachable
