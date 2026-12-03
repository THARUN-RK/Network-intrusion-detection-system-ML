"""
Phase 4 Security & Reliability Guards:
- Optional X-API-Key enforcement (active only when NIDS_API_KEY env var is set)
- Lightweight in-memory sliding-window rate limiter (zero extra dependencies)
"""

import os
import time
from collections import defaultdict, deque
from threading import Lock
from typing import Deque, Dict

from fastapi import Header, HTTPException, Request, status

_RATE_LOCK = Lock()
_REQUEST_LOG: Dict[str, Deque[float]] = defaultdict(deque)
RATE_LIMIT_RPM = int(os.getenv("RATE_LIMIT_RPM", "120"))


def verify_optional_api_key(x_api_key: str = Header(default="", alias="X-API-Key")) -> None:
    """Enforces X-API-Key on protected endpoints only when NIDS_API_KEY is configured."""
    expected = os.getenv("NIDS_API_KEY", "").strip()
    if not expected:
        return
    if x_api_key.strip() != expected:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key header.",
        )


def enforce_rate_limit(request: Request) -> None:
    """Sliding-window per-client-IP rate limiter (requests per minute)."""
    if RATE_LIMIT_RPM <= 0:
        return
    client_ip = request.client.host if request.client else "unknown"
    key = f"{client_ip}:{request.url.path}"
    now = time.time()
    cutoff = now - 60.0

    with _RATE_LOCK:
        q = _REQUEST_LOG[key]
        while q and q[0] < cutoff:
            q.popleft()
        if len(q) >= RATE_LIMIT_RPM:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded. Please retry shortly.",
            )
        q.append(now)
