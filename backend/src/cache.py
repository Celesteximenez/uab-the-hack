"""Content-addressed disk cache for per-trial LLM evaluations.

Lets you iterate on the scoring formula without re-running the LLM:
- A cache key combines patient_summary + trial_id + criteria_text + prompt_version.
- Outputs are stored as JSON in backend/cache/evals/<key>.json.
- Bumping the prompt version constant invalidates ALL cached responses for that agent.

To clear the cache:  rm -rf backend/cache/evals/
"""
import hashlib
import json
from pathlib import Path
from typing import Optional, List, Dict, Any

CACHE_ROOT = Path(__file__).parent.parent / "cache" / "evals"
CACHE_ROOT.mkdir(parents=True, exist_ok=True)


def _key(*parts: str) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update((p or "").encode("utf-8"))
        h.update(b"||")
    return h.hexdigest()[:24]


def get(patient_summary: str, trial_id: str, criteria_text: str, version: str) -> Optional[List[Dict[str, Any]]]:
    key = _key(patient_summary, trial_id, criteria_text, version)
    p = CACHE_ROOT / f"{key}.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def put(patient_summary: str, trial_id: str, criteria_text: str, version: str, data: List[Dict[str, Any]]) -> None:
    key = _key(patient_summary, trial_id, criteria_text, version)
    p = CACHE_ROOT / f"{key}.json"
    p.write_text(json.dumps(data, indent=2, ensure_ascii=False))


def size() -> int:
    return sum(1 for _ in CACHE_ROOT.glob("*.json"))
