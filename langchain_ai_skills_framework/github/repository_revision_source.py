"""GitHub REST adapter for ``RepositoryRevisionSource``.

Two calls per revision, independent of the number of skills: resolve the ref to a commit SHA, then read the commit's
whole git tree recursively. Every call has a timeout, retries are bounded with exponential backoff and full jitter,
and nothing from a response body or the token is ever logged.
"""

from __future__ import annotations

import logging
import random
import re
import time
from collections.abc import Callable
from urllib.parse import quote

import httpx

from langchain_ai_skills_framework.loaders.repository_revision import RepositoryRevision

logger = logging.getLogger(__name__)

_API_BASE = "https://api.github.com"
_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
_COMMIT_SHA_PATTERN = re.compile(r"[0-9a-f]{40}")


class GithubRepositoryRevisionSource:
    """Reads commit and git tree ids through the GitHub REST API.

    Worst case is bounded by ``total_timeout_seconds`` across both calls and every retry, because the lookup runs
    synchronously while a snapshot is built. ``timeout_seconds`` caps each single request within that budget.
    """

    def __init__(
        self,
        *,
        timeout_seconds: float = 30.0,
        total_timeout_seconds: float = 60.0,
        max_attempts: int = 3,
        backoff_base_seconds: float = 1.0,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        jitter: Callable[[float, float], float] | None = None,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self._timeout_seconds = timeout_seconds
        self._total_timeout_seconds = total_timeout_seconds
        self._max_attempts = max_attempts
        self._backoff_base = backoff_base_seconds
        self._transport = transport
        self._sleep = sleep
        # Resolved here, not in the signature, so the default is not evaluated at import time (ruff B008).
        self._jitter = jitter if jitter is not None else random.SystemRandom().uniform
        self._monotonic = monotonic

    def fetch(
        self,
        *,
        owner: str,
        repository: str,
        ref: str | None,
        token: str | None,
    ) -> RepositoryRevision | None:
        repo_label = f"{owner}/{repository}"
        base = f"{_API_BASE}/repos/{quote(owner, safe='')}/{quote(repository, safe='')}"
        headers = {"X-GitHub-Api-Version": "2022-11-28"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        deadline = self._monotonic() + self._total_timeout_seconds
        try:
            with httpx.Client(transport=self._transport, headers=headers) as client:
                commit_response = self._get(
                    client=client,
                    url=f"{base}/commits/{quote(ref or 'HEAD', safe='/')}",
                    accept="application/vnd.github.sha",
                    repo_label=repo_label,
                    deadline=deadline,
                )
                if commit_response is None:
                    return None
                commit_sha = commit_response.text.strip()
                if not _COMMIT_SHA_PATTERN.fullmatch(commit_sha):
                    logger.warning(
                        "GitHub returned an unexpected commit id for %s; tree SHAs will be unknown", repo_label
                    )
                    return None
                tree_response = self._get(
                    client=client,
                    url=f"{base}/git/trees/{commit_sha}?recursive=1",
                    accept="application/vnd.github+json",
                    repo_label=repo_label,
                    deadline=deadline,
                )
                if tree_response is None:
                    return None
                payload = tree_response.json()
        except (httpx.HTTPError, ValueError):
            logger.warning("Could not read git tree for %s: request or response was invalid", repo_label)
            return None

        entries = payload.get("tree") if isinstance(payload, dict) else None
        if not isinstance(payload, dict) or not isinstance(entries, list):
            logger.warning("Git tree response for %s has an unexpected shape; tree SHAs will be unknown", repo_label)
            return None
        if payload.get("truncated"):
            logger.warning("Git tree for %s is truncated by GitHub; tree SHAs will be unknown", repo_label)
            return None
        trees: dict[str, str] = {}
        blobs: dict[str, str] = {}
        submodules: list[str] = []
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            kind, path, sha = entry.get("type"), entry.get("path"), entry.get("sha")
            if not isinstance(path, str) or not isinstance(sha, str):
                continue
            if kind == "tree":
                trees[path] = sha
            elif kind == "blob":
                blobs[path] = sha
            elif kind == "commit":
                submodules.append(path)
        return RepositoryRevision.of(
            commit_sha=commit_sha, directory_tree_shas=trees, file_blob_shas=blobs, submodule_paths=submodules
        )

    def _get(
        self, *, client: httpx.Client, url: str, accept: str, repo_label: str, deadline: float
    ) -> httpx.Response | None:
        for attempt in range(1, self._max_attempts + 1):
            remaining = deadline - self._monotonic()
            if remaining <= 0:
                logger.warning("GitHub lookup for %s ran out of time; tree SHAs will be unknown", repo_label)
                return None
            request_timeout = min(self._timeout_seconds, remaining)
            retry_after: float | None = None
            try:
                response = client.get(
                    url,
                    headers={"Accept": accept},
                    timeout=httpx.Timeout(request_timeout, connect=min(10.0, request_timeout)),
                )
            except httpx.TransportError as exc:
                failure = type(exc).__name__
            else:
                if response.status_code == 200:
                    return response
                retry_after = _retry_after_seconds(response)
                if response.status_code not in _RETRYABLE_STATUS_CODES and not (
                    response.status_code == 403 and retry_after is not None
                ):
                    logger.warning(
                        "GitHub returned HTTP %d for %s; tree SHAs will be unknown", response.status_code, repo_label
                    )
                    return None
                failure = f"HTTP {response.status_code}"
            if attempt == self._max_attempts:
                logger.warning(
                    "GitHub lookup for %s failed after %d attempts (%s); tree SHAs will be unknown",
                    repo_label,
                    attempt,
                    failure,
                )
                return None
            delay = (
                retry_after if retry_after is not None else self._jitter(0.0, self._backoff_base * (2 ** (attempt - 1)))
            )
            if delay >= deadline - self._monotonic():
                logger.warning(
                    "GitHub lookup for %s (%s): waiting %.0fs before retrying would exceed the time budget; tree SHAs will be unknown",
                    repo_label,
                    failure,
                    delay,
                )
                return None
            self._sleep(delay)
        return None


def _retry_after_seconds(response: httpx.Response) -> float | None:
    """Seconds GitHub asked the client to wait (``Retry-After``), or ``None`` when absent or not a number."""
    value = response.headers.get("Retry-After")
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        return None
