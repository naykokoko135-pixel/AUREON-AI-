"""Authentication (HMAC signed tokens) and sliding-window rate limiter."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import threading
import time
from collections import deque
from typing import Deque, Dict, Optional

from fastapi import HTTPException, Request, status


class TokenManager:
    """Stateless HMAC-SHA256 bearer/cookie token manager."""

    def __init__(self, secret_key: str, ttl_seconds: int = 86400) -> None:
        self._secret = secret_key.encode("utf-8")
        self.ttl_seconds = ttl_seconds

    def create_token(self, username: str) -> str:
        payload = {
            "sub": username,
            "exp": int(time.time()) + self.ttl_seconds,
        }
        raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        b64 = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
        sig = hmac.new(self._secret, b64.encode("ascii"), hashlib.sha256).hexdigest()
        return f"{b64}.{sig}"

    def verify_token(self, token: str) -> Optional[str]:
        if not token or "." not in token:
            return None
        b64, sig = token.split(".", 1)
        expected = hmac.new(self._secret, b64.encode("ascii"), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected):
            return None
        pad = "=" * (-len(b64) % 4)
        try:
            payload = json.loads(base64.urlsafe_b64decode(b64 + pad).decode("utf-8"))
        except Exception:
            return None
        if int(payload.get("exp", 0)) < int(time.time()):
            return None
        return str(payload.get("sub", ""))


class SlidingWindowRateLimiter:
    """Thread-safe per-client sliding-window rate limiter."""

    def __init__(self, max_requests: int = 120, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._buckets: Dict[str, Deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            q = self._buckets.setdefault(key, deque())
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= self.max_requests:
                return False
            q.append(now)
            return True

    def remaining(self, key: str) -> int:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            q = self._buckets.get(key)
            if not q:
                return self.max_requests
            while q and q[0] < cutoff:
                q.popleft()
            return max(0, self.max_requests - len(q))


def extract_token(request: Request) -> Optional[str]:
    auth_header = request.headers.get("Authorization", "")
    if auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    cookie_token = request.cookies.get("mrs_token")
    if cookie_token:
        return cookie_token.strip()
    return None


def verify_credentials(username: str, password: str, expected_user: str, expected_pass: str) -> bool:
    u_ok = hmac.compare_digest(username.encode("utf-8"), expected_user.encode("utf-8"))
    p_ok = hmac.compare_digest(password.encode("utf-8"), expected_pass.encode("utf-8"))
    return u_ok and p_ok


def require_auth(request: Request, token_manager: TokenManager, auth_enabled: bool) -> str:
    if not auth_enabled:
        return "anonymous"
    token = extract_token(request)
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
        )
    sub = token_manager.verify_token(token)
    if not sub:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
        )
    return sub
