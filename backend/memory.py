import os
from typing import Any, Dict, List, Optional

try:
    from mem0 import MemoryClient
except Exception:  # pragma: no cover - optional dependency guard
    MemoryClient = None  # type: ignore

_MEM0_API_KEY = (os.getenv("MEM0_API_KEY") or "").strip()
_client: Optional["MemoryClient"] = None


def _truncate(text: str, max_chars: int = 1800) -> str:
    """Trim text to avoid Mem0 payload limits."""
    if not text:
        return ""
    return text if len(text) <= max_chars else text[: max_chars - 3] + "..."


def _get_client() -> Optional["MemoryClient"]:
    """Return a singleton Mem0 client or None if not configured."""
    global _client
    if not _MEM0_API_KEY or MemoryClient is None:
        return None
    if _client is None:
        try:
            _client = MemoryClient(api_key=_MEM0_API_KEY)
        except Exception as exc:
            print(f"[WARN] Mem0 client init failed: {exc}")
            return None
    return _client


def add_interaction(question: str, answer: str, context: str, user_id: str = "default") -> Optional[Dict[str, Any]]:
    """Persist a question/answer pair to Mem0 (best-effort)."""
    client = _get_client()
    if client is None:
        return None
    try:
        messages = [
            {"role": "user", "content": _truncate(question, 400)},
            {"role": "assistant", "content": _truncate(answer, 800)},
        ]
        metadata = {"context": _truncate(context, 1200)}
        return client.add(messages=messages, user_id=user_id, metadata=metadata)
    except Exception as exc:  # pragma: no cover - log and continue
        print(f"[WARN] Failed to add memory: {exc}")
        return None


def search_memories(query: str, user_id: str = "default", k: int = 5) -> List[Dict[str, Any]]:
    """Retrieve Mem0 memories relevant to the query (best-effort)."""
    client = _get_client()
    if client is None:
        return []
    try:
        raw = client.search(query, user_id=user_id, limit=k) or []
        # Normalize possible response shapes.
        if isinstance(raw, list):
            return raw
        if isinstance(raw, dict):
            for key in ("memories", "results", "data"):
                val = raw.get(key)
                if isinstance(val, list):
                    return val
        return []
    except Exception as exc:  # pragma: no cover - log and continue
        print(f"[WARN] Failed to search memories: {exc}")
        return []
