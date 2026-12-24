"""Resilient async GitHub client for Port-domain ingestion."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from typing import Any, Optional

import httpx
from tenacity import AsyncRetrying, retry_if_exception_type, stop_after_attempt, wait_exponential

from app.config.settings import settings
from app.crawlers.port.contracts import (
    FetchResult,
    FetchState,
    ReleaseContract,
    RepoContract,
    TagContract,
)

logger = logging.getLogger(__name__)

_REDACTED_VALUE = "***REDACTED***"
_SENSITIVE_KEYS = (
    "authorization",
    "token",
    "api_key",
    "apikey",
    "secret",
    "password",
    "cookie",
    "session",
)
_PAYLOAD_KEYS = ("body", "raw", "content", "payload", "response", "notes", "markdown", "blob")
_TOKEN_PATTERNS = (
    re.compile(r"(?i)(bearer\s+)[^\s,;]+"),
    re.compile(r"(?i)(token\s*[=:]\s*)[^\s,;]+"),
    re.compile(r"(?i)(access_token=)[^&\s]+"),
    re.compile(r"(?i)(api[_-]?key\s*[=:]\s*)[^\s,;]+"),
    re.compile(r"(?i)(secret\s*[=:]\s*)[^\s,;]+"),
    re.compile(r"(?i)(cookie\s*[=:]\s*)[^\s,;]+"),
    re.compile(r"(?i)(session\s*[=:]\s*)[^\s,;]+"),
)


def sanitize_for_log(value: Any, *, key: Optional[str] = None) -> Any:
    """Return a recursively sanitized copy of log payloads."""

    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for raw_key, raw_value in value.items():
            field = str(raw_key)
            if _contains_keyword(field, _SENSITIVE_KEYS):
                sanitized[field] = _REDACTED_VALUE
                continue
            if _contains_keyword(field, _PAYLOAD_KEYS) and isinstance(raw_value, str):
                sanitized[field] = _redact_payload(raw_value)
                continue
            sanitized[field] = sanitize_for_log(raw_value, key=field)
        return sanitized

    if isinstance(value, (list, tuple, set)):
        return [sanitize_for_log(item, key=key) for item in value]

    if isinstance(value, str):
        redacted = _redact_text(value)
        if key and _contains_keyword(key, _PAYLOAD_KEYS):
            return _redact_payload(redacted)
        return redacted

    return value


def sanitize_log_extra(**kwargs: Any) -> dict[str, Any]:
    """Helper for `extra=` payloads in structured logging."""

    return {key: sanitize_for_log(value, key=key) for key, value in kwargs.items()}


def _contains_keyword(field_name: str, keywords: tuple[str, ...]) -> bool:
    lowered = field_name.lower()
    return any(keyword in lowered for keyword in keywords)


def _redact_payload(raw: str) -> str:
    trimmed = raw.strip()
    if not trimmed:
        return ""
    return f"<redacted payload ({len(raw)} chars)>"


def _redact_text(raw: str) -> str:
    redacted = raw
    for pattern in _TOKEN_PATTERNS:
        redacted = pattern.sub(rf"\1{_REDACTED_VALUE}", redacted)
    return redacted


# Waiting longer than this for a rate-limit reset would outlive the Lambda.
_MAX_RATE_LIMIT_WAIT_SECONDS = 60.0
_TRANSIENT_STATUS_CODES = frozenset({500, 502, 503, 504})


class _RetryableError(Exception):
    """Transient failure signal for tenacity (rate limit or server error)."""

    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


class GitHubPortClient:
    """Typed GitHub API client with ETag and rate-limit resilience."""

    BASE_URL = "https://api.github.com"
    API_VERSION = "2022-11-28"
    ACCEPT_JSON = "application/vnd.github+json"

    def __init__(
        self,
        *,
        token: Optional[str] = None,
        timeout_seconds: Optional[float] = None,
        max_retries: Optional[int] = None,
        backoff_base_seconds: Optional[float] = None,
        backoff_max_seconds: Optional[float] = None,
        rate_limit_buffer_seconds: Optional[int] = None,
        base_url: Optional[str] = None,
        transport: Optional[Any] = None,
    ) -> None:
        self._token = token or settings.GITHUB_TOKEN
        self._timeout_seconds = timeout_seconds or getattr(settings, "PORT_GITHUB_TIMEOUT_SECONDS", 30.0)
        self._max_retries = max_retries or getattr(settings, "PORT_GITHUB_MAX_RETRIES", 3)
        self._backoff_base_seconds = backoff_base_seconds or getattr(settings, "PORT_GITHUB_BACKOFF_BASE_SECONDS", 1.0)
        self._backoff_max_seconds = backoff_max_seconds or getattr(settings, "PORT_GITHUB_BACKOFF_MAX_SECONDS", 16.0)
        self._rate_limit_buffer_seconds = rate_limit_buffer_seconds or getattr(settings, "PORT_GITHUB_RATE_LIMIT_BUFFER_SECONDS", 2)
        self._base_url = base_url or self.BASE_URL
        self._transport = transport
        self._client: Optional[httpx.AsyncClient] = None

    async def __aenter__(self) -> "GitHubPortClient":
        await self._ensure_client()
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None

    async def get_repo(self, owner: str, repo: str, etag: Optional[str] = None) -> RepoContract:
        path = f"/repos/{owner}/{repo}"
        return await self._fetch_json_contract(path, etag=etag)

    async def list_releases(
        self,
        owner: str,
        repo: str,
        *,
        per_page: int = 100,
        etag: Optional[str] = None,
    ) -> ReleaseContract:
        path = f"/repos/{owner}/{repo}/releases"
        return await self._fetch_json_contract(path, params={"per_page": per_page}, etag=etag)

    async def list_tags(
        self,
        owner: str,
        repo: str,
        *,
        per_page: int = 100,
        etag: Optional[str] = None,
    ) -> TagContract:
        path = f"/repos/{owner}/{repo}/tags"
        return await self._fetch_json_contract(path, params={"per_page": per_page}, etag=etag)

    async def get_commit(self, owner: str, repo: str, sha: str) -> FetchResult[dict[str, Any]]:
        return await self._fetch_json_contract(f"/repos/{owner}/{repo}/commits/{sha}")

    async def _fetch_json_contract(
        self,
        path: str,
        *,
        params: Optional[dict[str, Any]] = None,
        etag: Optional[str] = None,
        accept: Optional[str] = None,
    ) -> FetchResult[Any]:
        response = await self._request(path, params=params, etag=etag, accept=accept)
        if response.state != FetchState.OK:
            return response

        payload = response.data
        if payload is None:
            return FetchResult(
                state=FetchState.EMPTY,
                data=payload,
                etag=response.etag,
                status_code=response.status_code,
            )

        if isinstance(payload, (list, dict, str)) and len(payload) == 0:
            return FetchResult(
                state=FetchState.EMPTY,
                data=payload,
                etag=response.etag,
                status_code=response.status_code,
            )

        return response

    async def _request(
        self,
        path: str,
        *,
        params: Optional[dict[str, Any]] = None,
        etag: Optional[str] = None,
        accept: Optional[str] = None,
    ) -> FetchResult[Any]:
        client = await self._ensure_client()
        headers = self._build_headers(etag=etag, accept=accept)

        try:
            async for attempt in AsyncRetrying(
                stop=stop_after_attempt(self._max_retries),
                wait=wait_exponential(multiplier=self._backoff_base_seconds, max=self._backoff_max_seconds),
                retry=retry_if_exception_type((_RetryableError, httpx.TransportError)),
                reraise=True,
            ):
                with attempt:
                    response = await client.get(path, params=params, headers=headers)

                    if response.status_code == 304:
                        return FetchResult(
                            state=FetchState.UNCHANGED,
                            data=None,
                            etag=response.headers.get("etag", etag),
                            status_code=response.status_code,
                        )

                    if self._is_rate_limited(response):
                        wait_seconds = self._compute_rate_limit_wait(response.headers)
                        logger.warning(
                            "GitHub API rate limit on %s (HTTP %s), reset in %.0fs",
                            path, response.status_code, wait_seconds,
                        )
                        if wait_seconds > _MAX_RATE_LIMIT_WAIT_SECONDS:
                            return FetchResult(
                                state=FetchState.FAILED,
                                error=f"GitHub rate limit exhausted, resets in {wait_seconds:.0f}s",
                                etag=etag,
                                status_code=response.status_code,
                            )
                        if attempt.retry_state.attempt_number < self._max_retries:
                            await asyncio.sleep(wait_seconds)
                        raise _RetryableError(
                            f"GitHub rate limit encountered ({response.status_code})", response.status_code
                        )

                    if response.status_code in _TRANSIENT_STATUS_CODES:
                        raise _RetryableError(f"GitHub returned HTTP {response.status_code}", response.status_code)

                    response.raise_for_status()
                    return FetchResult(
                        state=FetchState.OK,
                        data=response.json(),
                        etag=response.headers.get("etag", etag),
                        status_code=response.status_code,
                    )
        except (_RetryableError, httpx.HTTPError) as exc:
            status_code = getattr(exc, "status_code", None) or getattr(
                getattr(exc, "response", None), "status_code", None
            )
            error = sanitize_for_log(str(exc) or type(exc).__name__)
            logger.warning("GitHub request failed: %s: %s", path, error)
            return FetchResult(state=FetchState.FAILED, error=error, etag=etag, status_code=status_code)

        return FetchResult(state=FetchState.FAILED, error="Unknown GitHub request failure", etag=etag)

    async def _ensure_client(self) -> httpx.AsyncClient:
        if self._client:
            return self._client

        headers = {
            "Accept": self.ACCEPT_JSON,
            "User-Agent": settings.USER_AGENT,
            "X-GitHub-Api-Version": self.API_VERSION,
        }
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"

        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            headers=headers,
            timeout=self._timeout_seconds,
            transport=self._transport,
            follow_redirects=True,  # renamed/transferred repos answer 301
        )
        return self._client

    def _build_headers(self, *, etag: Optional[str], accept: Optional[str]) -> dict[str, str]:
        headers: dict[str, str] = {}
        if etag:
            headers["If-None-Match"] = etag
        if accept:
            headers["Accept"] = accept
        return headers

    @staticmethod
    def _is_rate_limited(response: httpx.Response) -> bool:
        """429, or a 403 that says so; a plain 403 (blocked repo, no access) is permanent."""
        if response.status_code == 429:
            return True
        return response.status_code == 403 and (
            "retry-after" in response.headers
            or response.headers.get("x-ratelimit-remaining") == "0"
            or "rate limit" in response.text.lower()
        )

    def _compute_rate_limit_wait(self, headers: httpx.Headers) -> float:
        retry_after = headers.get("retry-after")
        if retry_after is not None:
            try:
                return max(float(retry_after), 0.0)
            except ValueError:
                pass

        reset_raw = headers.get("x-ratelimit-reset")
        if reset_raw is not None:
            try:
                reset_epoch = int(reset_raw)
                wait_seconds = reset_epoch - int(time.time()) + self._rate_limit_buffer_seconds
                return float(max(wait_seconds, 0))
            except ValueError:
                pass

        return self._backoff_base_seconds
