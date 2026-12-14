"""Tests for the git tree SHA stamped on marketplace skills.

A real ``git`` repository is built in each test, so "equals git's value" is checked against git itself.
Skills are synthetic.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import subprocess
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from key_value.aio.stores.base import BaseStore
from key_value.aio.stores.memory import MemoryStore
from simple_container.container.interfaces import IContainer
from simple_container.container.simple_container import ContainerError, SimpleContainer

from langchain_ai_skills_framework.container.container_factory import (
    LangchainAISkillsFrameworkContainerFactory,
    _build_shared_loader,
    _resolve_repository_revision_source,
)
from langchain_ai_skills_framework.environment.environment_variables import (
    LangchainAISkillsFrameworkEnvironmentVariables,
)
from langchain_ai_skills_framework.github.repository_revision_source import GithubRepositoryRevisionSource
from langchain_ai_skills_framework.github.token_provider import GitHubTokenProvider, StaticTokenProvider
from langchain_ai_skills_framework.loaders.github_directory_downloader import GithubDirectoryDownloader
from langchain_ai_skills_framework.loaders.marketplace_directory_loader import MarketplaceDirectoryLoader
from langchain_ai_skills_framework.loaders.mongo_plugin_skill_loader import MongoPluginSkillLoader
from langchain_ai_skills_framework.loaders.plugin_skill_store import PluginSkillStore
from langchain_ai_skills_framework.loaders.repository_revision import (
    RepositoryRevision,
    RepositoryRevisionSource,
    git_blob_sha_of_file,
)
from langchain_ai_skills_framework.loaders.skill_sync import SYSTEM_USER_ID, SkillSync
from langchain_ai_skills_framework.models.mongo_plugin_skill_document import MongoPluginSkillDocument
from langchain_ai_skills_framework.models.skills_model import SkillDetails, SkillSummary
from langchain_ai_skills_framework.utilities.snapshot_serializer import deserialize_snapshot
from tests.skills.test_marketplace_directory_loader import FakeEnvVars

SKILL_A = "plugins/demo/skills/alpha"
SKILL_B = "plugins/demo/skills/beta"
_GIT_ENV = {
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@example.com",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@example.com",
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_SYSTEM": os.devnull,
}


def git_blob_sha(*, content: bytes) -> str:
    """Git blob SHA-1 of ``content`` (what ``git hash-object`` prints); independent of the production hasher."""
    return hashlib.sha1(b"blob %d\0" % len(content) + content, usedforsecurity=False).hexdigest()


def _git(repo: Path, *args: str, env: dict[str, str] | None = None) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=repo,
        env={**os.environ, **_GIT_ENV, **(env or {})},
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _skill_md(name: str, body: str = "Body.") -> str:
    return f"---\nname: {name}\ndescription: Synthetic skill {name}\n---\n{body}\n"


def _write(repo: Path, relative: str, text: str, *, executable: bool = False) -> None:
    path = repo / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    if executable:
        path.chmod(0o755)


def _commit(repo: Path, message: str = "c", *, date: str = "2026-01-01T00:00:00") -> str:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message, env={"GIT_AUTHOR_DATE": date, "GIT_COMMITTER_DATE": date})
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """Repo with a nested dir, a references file, an executable script and a symlink inside skill alpha."""
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    root = tmp_path / "origin"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    _write(root, f"{SKILL_A}/SKILL.md", _skill_md("alpha"))
    _write(root, f"{SKILL_A}/references/guide.md", "reference text\n")
    _write(root, f"{SKILL_A}/references/deep/nested.md", "nested\n")
    _write(root, f"{SKILL_A}/scripts/run.sh", "#!/bin/sh\necho hi\n", executable=True)
    os.symlink("SKILL.md", root / SKILL_A / "alias.md")
    _write(root, f"{SKILL_B}/SKILL.md", _skill_md("beta"))
    _commit(root)
    return root


def _revision(repo: Path, rev: str = "HEAD") -> RepositoryRevision:
    """What the GitHub recursive tree API returns, read from git itself."""
    commit = _git(repo, "rev-parse", rev)
    trees: dict[str, str] = {}
    blobs: dict[str, str] = {}
    for line in _git(repo, "ls-tree", "-r", "-t", rev).splitlines():
        meta, path = line.split("\t", 1)
        _mode, kind, sha = meta.split()
        (trees if kind == "tree" else blobs)[path] = sha
    return RepositoryRevision.of(commit_sha=commit, directory_tree_shas=trees, file_blob_shas=blobs)


def _download(repo: Path, dest: Path, rev: str = "HEAD") -> Path:
    """Files as the downloader leaves them: contents only, no modes, a symlink becomes a plain file."""
    for line in _git(repo, "ls-tree", "-r", rev).splitlines():
        meta, path = line.split("\t", 1)
        sha = meta.split()[2]
        target = dest / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(
            subprocess.run(["git", "cat-file", "blob", sha], cwd=repo, check=True, capture_output=True).stdout
        )
    return dest


class TestTreeShaMatchesGit:
    @pytest.mark.parametrize("skill_dir", [SKILL_A, SKILL_B])
    def test_equals_git_rev_parse(self, repo: Path, tmp_path: Path, skill_dir: str) -> None:
        revision = _revision(repo)
        downloaded = _download(repo, tmp_path / "dl")

        value = revision.verified_tree_sha(repo_directory=skill_dir, local_directory=downloaded / skill_dir)

        assert value == _git(repo, "rev-parse", f"HEAD:{skill_dir}")

    @pytest.mark.parametrize(
        ("edit", "changes_alpha", "changes_beta"),
        [
            (lambda repo_root: _write(repo_root, f"{SKILL_A}/references/guide.md", "edited reference\n"), True, False),
            (
                lambda repo_root: _write(repo_root, f"{SKILL_A}/SKILL.md", _skill_md("alpha", "Edited body.")),
                True,
                False,
            ),
            (
                lambda repo_root: _write(repo_root, f"{SKILL_B}/SKILL.md", _skill_md("beta", "Edited body.")),
                False,
                True,
            ),
            (lambda repo_root: (repo_root / SKILL_A / "scripts/run.sh").chmod(0o644), True, False),
        ],
        ids=["reference-edit", "skill-md-edit", "sibling-edit", "mode-only-change"],
    )
    def test_which_skills_change(
        self,
        repo: Path,
        tmp_path: Path,
        edit: Callable[[Path], object],
        changes_alpha: bool,
        changes_beta: bool,
    ) -> None:
        before = _revision(repo).directory_tree_shas
        edit(repo)
        _commit(repo, "edit")
        revision = _revision(repo)
        downloaded = _download(repo, tmp_path / "dl")

        after_alpha = revision.verified_tree_sha(repo_directory=SKILL_A, local_directory=downloaded / SKILL_A)
        after_beta = revision.verified_tree_sha(repo_directory=SKILL_B, local_directory=downloaded / SKILL_B)

        assert (after_alpha != before[SKILL_A]) is changes_alpha
        assert (after_beta != before[SKILL_B]) is changes_beta


class TestVerification:
    @pytest.mark.parametrize(
        "tamper",
        [
            lambda skill_dir: (skill_dir / "references/guide.md").write_text("tampered\n"),
            lambda skill_dir: (skill_dir / "extra.md").write_text("extra\n"),
            lambda skill_dir: (skill_dir / "references/guide.md").unlink(),
        ],
        ids=["changed-file", "extra-file", "missing-file"],
    )
    def test_directory_that_differs_from_revision_is_unknown(
        self, repo: Path, tmp_path: Path, tamper: Callable[[Path], object]
    ) -> None:
        revision = _revision(repo)
        local = _download(repo, tmp_path / "dl") / SKILL_A
        tamper(local)

        assert revision.verified_tree_sha(repo_directory=SKILL_A, local_directory=local) is None

    def test_unreadable_directory_is_unknown(self, repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        revision = _revision(repo)
        local = _download(repo, tmp_path / "dl") / SKILL_A

        def unreadable(*, path: Path) -> str:
            raise OSError("permission denied")

        monkeypatch.setattr(
            "langchain_ai_skills_framework.loaders.repository_revision.git_blob_sha_of_file", unreadable
        )

        assert revision.verified_tree_sha(repo_directory=SKILL_A, local_directory=local) is None

    def test_file_that_grows_while_being_hashed_is_rejected(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        target = tmp_path / "f.md"
        target.write_bytes(b"abc")
        real_stat = Path.stat
        monkeypatch.setattr(Path, "stat", lambda self, **kw: SimpleNamespace(st_size=real_stat(self, **kw).st_size + 1))

        with pytest.raises(OSError, match="changed while hashing"):
            git_blob_sha_of_file(path=target)

    def test_pycache_left_by_running_a_script_is_ignored(self, repo: Path, tmp_path: Path) -> None:
        revision = _revision(repo)
        local = _download(repo, tmp_path / "dl") / SKILL_A
        (local / "scripts/__pycache__").mkdir()
        (local / "scripts/__pycache__/run.cpython-312.pyc").write_bytes(b"\x00")

        assert revision.verified_tree_sha(repo_directory=SKILL_A, local_directory=local) is not None

    def test_directory_not_in_revision_is_unknown(self, repo: Path, tmp_path: Path) -> None:
        local = _download(repo, tmp_path / "dl") / SKILL_A

        assert (
            _revision(repo).verified_tree_sha(repo_directory="plugins/demo/skills/gone", local_directory=local) is None
        )

    def test_blob_sha_matches_git_hash_object(self, tmp_path: Path) -> None:
        sample = tmp_path / "f.txt"
        sample.write_bytes(b"hello\n")

        assert git_blob_sha(content=b"hello\n") == _git(tmp_path, "hash-object", str(sample))

    @pytest.mark.parametrize(
        "size", [0, 1, 1024 * 1024, 2 * 1024 * 1024 + 7], ids=["empty", "tiny", "one-chunk", "multi-chunk"]
    )
    def test_file_hash_streams_and_matches_git_hash_object(self, tmp_path: Path, size: int) -> None:
        sample = tmp_path / "big.bin"
        sample.write_bytes(bytes(range(256)) * (size // 256) + b"x" * (size % 256))

        assert git_blob_sha_of_file(path=sample) == _git(tmp_path, "hash-object", str(sample))

    def test_symlink_in_the_download_makes_the_directory_unknown(self, repo: Path, tmp_path: Path) -> None:
        revision = _revision(repo)
        local = _download(repo, tmp_path / "dl") / SKILL_A
        outside = tmp_path / "outside.md"
        outside.write_text("outside\n")
        (local / "alias.md").unlink()
        (local / "alias.md").symlink_to(outside)

        assert revision.verified_tree_sha(repo_directory=SKILL_A, local_directory=local) is None

    def test_directory_containing_a_submodule_is_unknown(self, repo: Path, tmp_path: Path) -> None:
        plain = _revision(repo)
        revision = RepositoryRevision.of(
            commit_sha=plain.commit_sha,
            directory_tree_shas=plain.directory_tree_shas,
            file_blob_shas=plain.file_blob_shas,
            submodule_paths=[f"{SKILL_A}/vendored"],
        )
        downloaded = _download(repo, tmp_path / "dl")

        assert revision.verified_tree_sha(repo_directory=SKILL_A, local_directory=downloaded / SKILL_A) is None
        assert revision.verified_tree_sha(repo_directory=SKILL_B, local_directory=downloaded / SKILL_B) is not None

    def test_sibling_directory_with_a_shared_name_prefix_is_not_mixed_in(self, tmp_path: Path) -> None:
        revision = RepositoryRevision(
            commit_sha="f" * 40,
            directory_tree_shas={"skills/a": "1" * 40, "skills/ab": "2" * 40},
            file_blob_shas={
                "skills/a/SKILL.md": git_blob_sha(content=b"a"),
                "skills/ab/SKILL.md": git_blob_sha(content=b"b"),
            },
        )
        (tmp_path / "SKILL.md").write_bytes(b"a")

        assert revision.verified_tree_sha(repo_directory="skills/a", local_directory=tmp_path) == "1" * 40

    def test_revision_built_from_plain_dicts_stays_immutable(self) -> None:
        trees = {"d": "1" * 40}
        revision = RepositoryRevision(commit_sha="f" * 40, directory_tree_shas=trees, file_blob_shas={})

        trees["e"] = "2" * 40

        assert dict(revision.directory_tree_shas) == {"d": "1" * 40}
        with pytest.raises(TypeError):
            cast("dict[str, str]", revision.directory_tree_shas)["x"] = "3" * 40


def _tree_payload(*, truncated: bool = False) -> dict[str, Any]:
    return {
        "truncated": truncated,
        "tree": [
            {"path": "plugins", "type": "tree", "sha": "a" * 40},
            {"path": "plugins/x/skills/s", "type": "tree", "sha": "b" * 40},
            {"path": "plugins/x/skills/s/SKILL.md", "type": "blob", "sha": "c" * 40},
            {"path": "link", "type": "commit", "sha": "d" * 40},
        ],
    }


def _source(handler: Callable[[httpx.Request], httpx.Response], sleeps: list[float]) -> GithubRepositoryRevisionSource:
    return GithubRepositoryRevisionSource(
        transport=httpx.MockTransport(handler),
        sleep=sleeps.append,
        jitter=lambda low, high: high,
        max_attempts=3,
    )


def _fetch(source: GithubRepositoryRevisionSource) -> RepositoryRevision | None:
    return source.fetch(owner="o", repository="r", ref="release/x", token="secret-token")


def _raise_connect_timeout(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectTimeout("boom", request=request)


def _serve(commit_response: httpx.Response, tree_response: httpx.Response) -> Callable[[httpx.Request], httpx.Response]:
    def handler(request: httpx.Request) -> httpx.Response:
        return commit_response if "/commits/" in request.url.path else tree_response

    return handler


class _Clock:
    """Fake monotonic clock that only moves when the fake sleep is called."""

    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def _clocked_source(
    handler: Callable[[httpx.Request], httpx.Response], clock: _Clock, **overrides: Any
) -> GithubRepositoryRevisionSource:
    """A source whose sleeping and time both run on ``clock``, so retry budgets are tested without waiting."""
    options: dict[str, Any] = {"jitter": lambda low, high: high, **overrides}
    return GithubRepositoryRevisionSource(
        transport=httpx.MockTransport(handler), sleep=clock.sleep, monotonic=clock.monotonic, **options
    )


class TestGithubRepositoryRevisionSource:
    def test_reads_commit_then_recursive_tree_and_sends_token(self) -> None:
        seen: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            if "/commits/" in request.url.path:
                return httpx.Response(200, text="f" * 40 + "\n")
            return httpx.Response(200, json=_tree_payload())

        revision = _fetch(_source(handler, []))

        assert revision is not None
        assert revision.commit_sha == "f" * 40
        assert revision.directory_tree_shas == {"plugins": "a" * 40, "plugins/x/skills/s": "b" * 40}
        assert revision.file_blob_shas == {"plugins/x/skills/s/SKILL.md": "c" * 40}
        assert seen[0].url.path == "/repos/o/r/commits/release/x"
        assert seen[1].url.path == f"/repos/o/r/git/trees/{'f' * 40}"
        assert seen[1].url.query == b"recursive=1"
        assert all(r.headers["Authorization"] == "Bearer secret-token" for r in seen)

    def test_retries_server_errors_with_bounded_jittered_backoff(self) -> None:
        calls = {"commits": 0}
        sleeps: list[float] = []

        def handler(request: httpx.Request) -> httpx.Response:
            if "/commits/" in request.url.path:
                calls["commits"] += 1
                return httpx.Response(200, text="f" * 40) if calls["commits"] == 3 else httpx.Response(503)
            return httpx.Response(200, json=_tree_payload())

        assert _fetch(_source(handler, sleeps)) is not None
        assert calls["commits"] == 3
        assert sleeps == [1.0, 2.0]

    @pytest.mark.parametrize(
        ("handler", "expected_calls"),
        [
            (lambda _request: httpx.Response(404), 1),
            (lambda _request: httpx.Response(403), 1),
            (lambda _request: httpx.Response(500), 3),
            (_raise_connect_timeout, 3),
        ],
        ids=["not-found", "forbidden", "server-error", "timeout"],
    )
    def test_failure_returns_none_and_logs_no_token(
        self,
        caplog: pytest.LogCaptureFixture,
        handler: Callable[[httpx.Request], httpx.Response],
        expected_calls: int,
    ) -> None:
        count = {"n": 0}

        def counting(request: httpx.Request) -> httpx.Response:
            count["n"] += 1
            return handler(request)

        with caplog.at_level(logging.DEBUG):
            assert _fetch(_source(counting, [])) is None

        assert count["n"] == expected_calls
        assert "secret-token" not in caplog.text

    def test_truncated_tree_is_unknown(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if "/commits/" in request.url.path:
                return httpx.Response(200, text="f" * 40)
            return httpx.Response(200, json=_tree_payload(truncated=True))

        assert _fetch(_source(handler, [])) is None

    @pytest.mark.parametrize(
        ("commit_response", "tree_response"),
        [
            (httpx.Response(200, text="f" * 40), httpx.Response(200, json=[{"path": "x"}])),
            (httpx.Response(200, text="f" * 40), httpx.Response(200, json={"tree": "not-a-list"})),
            (httpx.Response(200, text="f" * 40), httpx.Response(200, json={})),
            (httpx.Response(200, text="not-a-sha/../../x"), httpx.Response(200, json=_tree_payload())),
            (httpx.Response(200, text="F" * 40), httpx.Response(200, json=_tree_payload())),
        ],
        ids=["list-body", "tree-not-a-list", "tree-missing", "non-hex-commit", "uppercase-commit"],
    )
    def test_unexpected_response_shape_is_unknown_not_an_exception(
        self, commit_response: httpx.Response, tree_response: httpx.Response
    ) -> None:
        assert _fetch(_source(_serve(commit_response, tree_response), [])) is None

    def test_entries_that_are_not_objects_are_skipped(self) -> None:
        payload = _tree_payload()
        payload["tree"].insert(0, "stray")
        payload["tree"].insert(0, 7)

        revision = _fetch(_source(_serve(httpx.Response(200, text="f" * 40), httpx.Response(200, json=payload)), []))

        assert revision is not None
        assert set(revision.file_blob_shas) == {"plugins/x/skills/s/SKILL.md"}

    def test_submodule_entries_are_recorded_as_unverifiable(self) -> None:
        revision = _fetch(
            _source(_serve(httpx.Response(200, text="f" * 40), httpx.Response(200, json=_tree_payload())), [])
        )

        assert revision is not None
        assert revision.submodule_paths == frozenset({"link"})

    def test_empty_tree_gives_a_revision_that_stamps_nothing(self, tmp_path: Path) -> None:
        revision = _fetch(
            _source(_serve(httpx.Response(200, text="f" * 40), httpx.Response(200, json={"tree": []})), [])
        )

        assert revision is not None
        assert revision.verified_tree_sha(repo_directory="plugins/x/skills/s", local_directory=tmp_path) is None

    def test_default_branch_is_requested_as_head(self) -> None:
        seen: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request.url.path)
            return httpx.Response(404)

        _source(handler, []).fetch(owner="o", repository="r", ref=None, token=None)

        assert seen == ["/repos/o/r/commits/HEAD"]

    @pytest.mark.parametrize("ref", ["../x", "a/../b", "."])
    def test_ref_with_a_dot_segment_is_rejected_without_a_request(self, ref: str) -> None:
        seen: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request.url.path)
            return httpx.Response(200, text="f" * 40)

        revision = _source(handler, []).fetch(owner="o", repository="r", ref=ref, token="synthetic-token")

        assert revision is None
        assert seen == []

    def test_api_base_can_point_at_another_github_host(self) -> None:
        seen: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(str(request.url))
            return httpx.Response(404)

        source = GithubRepositoryRevisionSource(
            api_base="https://ghe.example/api/v3/", transport=httpx.MockTransport(handler)
        )
        source.fetch(owner="o", repository="r", ref="main", token=None)

        assert seen == ["https://ghe.example/api/v3/repos/o/r/commits/main"]

    def test_unreadable_tree_body_logs_the_exception_class_and_never_the_body(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        handler = _serve(httpx.Response(200, text="f" * 40), httpx.Response(200, text="not json, secret-looking text"))

        with caplog.at_level(logging.WARNING):
            revision = _fetch(_source(handler, []))

        assert revision is None
        assert "JSONDecodeError" in caplog.text
        assert "secret-looking" not in caplog.text

    def test_no_authorization_header_without_a_token(self) -> None:
        headers: list[httpx.Headers] = []

        def handler(request: httpx.Request) -> httpx.Response:
            headers.append(request.headers)
            return httpx.Response(404)

        _source(handler, []).fetch(owner="o", repository="r", ref="main", token=None)

        assert "Authorization" not in headers[0]

    def test_retry_after_is_honoured_instead_of_the_computed_backoff(self) -> None:
        clock = _Clock()
        attempts = {"commits": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            if "/commits/" in request.url.path:
                attempts["commits"] += 1
                if attempts["commits"] == 1:
                    return httpx.Response(429, headers={"Retry-After": "7"})
                return httpx.Response(200, text="f" * 40)
            return httpx.Response(200, json=_tree_payload())

        source = GithubRepositoryRevisionSource(
            transport=httpx.MockTransport(handler), sleep=clock.sleep, monotonic=clock.monotonic
        )

        assert _fetch(source) is not None
        assert clock.now == 7.0

    def test_secondary_rate_limit_403_with_retry_after_is_retried(self) -> None:
        attempts = {"commits": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            if "/commits/" in request.url.path:
                attempts["commits"] += 1
                if attempts["commits"] == 1:
                    return httpx.Response(403, headers={"Retry-After": "1"})
                return httpx.Response(200, text="f" * 40)
            return httpx.Response(200, json=_tree_payload())

        clock = _Clock()
        source = GithubRepositoryRevisionSource(
            transport=httpx.MockTransport(handler), sleep=clock.sleep, monotonic=clock.monotonic
        )

        assert _fetch(source) is not None
        assert attempts["commits"] == 2

    def test_retry_after_longer_than_the_total_budget_gives_up_without_sleeping(self) -> None:
        clock = _Clock()
        calls = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            return httpx.Response(429, headers={"Retry-After": "120"})

        source = _clocked_source(handler, clock, total_timeout_seconds=30.0)

        assert _fetch(source) is None
        assert (calls["n"], clock.now) == (1, 0.0)

    def test_unparseable_retry_after_falls_back_to_backoff_and_retries(self) -> None:
        clock = _Clock()
        calls = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            return httpx.Response(429, headers={"Retry-After": "not-a-number"})

        source = _clocked_source(handler, clock)

        assert _fetch(source) is None
        assert (calls["n"], clock.now) == (3, 3.0)

    def test_no_request_is_made_once_the_budget_is_spent(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise AssertionError("no request may be sent with an exhausted budget")

        source = _clocked_source(handler, _Clock(), total_timeout_seconds=0.0)

        assert _fetch(source) is None

    def test_total_budget_bounds_the_whole_lookup_across_retries(self) -> None:
        clock = _Clock()
        calls = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            clock.now += 10.0  # each request itself takes 10 s
            return httpx.Response(503)

        source = _clocked_source(handler, clock, total_timeout_seconds=15.0, max_attempts=5)

        assert _fetch(source) is None
        assert calls["n"] == 2

    def test_malformed_tree_body_is_unknown(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if "/commits/" in request.url.path:
                return httpx.Response(200, text="f" * 40)
            return httpx.Response(200, text="<html>not json</html>")

        assert _fetch(_source(handler, [])) is None


@dataclass
class _FakeSource:
    revision: RepositoryRevision | None = None
    error: Exception | None = None
    calls: int = 0
    last_ref: str | None = None
    last_token: str | None = None
    fetched: threading.Event = field(default_factory=threading.Event)

    def fetch(self, *, owner: str, repository: str, ref: str | None, token: str | None) -> RepositoryRevision | None:
        self.calls += 1
        self.last_ref = ref
        self.last_token = token
        self.fetched.set()
        if self.error is not None:
            raise self.error
        return self.revision


def _downloader(cache_dir: Path) -> MagicMock:
    """Downloader double that hands back an already-populated cache directory."""
    downloader = MagicMock(spec=GithubDirectoryDownloader)
    downloader.download.return_value = cache_dir
    return downloader


def _loader(
    cache_dir: Path,
    source: _FakeSource | None,
    *,
    uri: str = "github://o/r?ref=main",
    snapshot_cache_store: BaseStore | None = None,
    token_provider: GitHubTokenProvider | None = None,
    downloader: MagicMock | None = None,
) -> MarketplaceDirectoryLoader:
    return MarketplaceDirectoryLoader(
        environment_variables=FakeEnvVars(plugins_marketplace=uri),
        github_directory_downloader=downloader or _downloader(cache_dir),
        repository_revision_source=source,
        snapshot_cache_store=snapshot_cache_store,
        token_provider=token_provider,
    )


class TestMarketplaceLoaderStamping:
    def test_marketplace_summaries_carry_git_tree_sha_and_keep_digest_and_manifest_unset(
        self, repo: Path, tmp_path: Path
    ) -> None:
        cache = _download(repo, tmp_path / "dl")
        source = _FakeSource(revision=_revision(repo))

        summaries = {s.name: s for s in _loader(cache, source).list_skill_summaries(allowed_skills=set())}

        assert summaries["alpha"].tree_sha == _git(repo, "rev-parse", f"HEAD:{SKILL_A}")
        assert summaries["beta"].tree_sha == _git(repo, "rev-parse", f"HEAD:{SKILL_B}")
        assert source.last_ref == "main"
        assert summaries["alpha"].digest is None
        assert summaries["alpha"].manifest is None

    def test_token_from_the_provider_reaches_the_lookup_and_the_download(self, repo: Path, tmp_path: Path) -> None:
        cache = _download(repo, tmp_path / "dl")
        source = _FakeSource(revision=_revision(repo))
        downloader = _downloader(cache)

        _loader(
            cache, source, token_provider=StaticTokenProvider(token="synthetic-token"), downloader=downloader
        ).list_skill_summaries(allowed_skills=set())

        assert source.last_token == "synthetic-token"
        assert downloader.download.call_args.kwargs["github_token"] == "synthetic-token"

    def test_token_is_resolved_once_on_the_calling_thread(self, repo: Path, tmp_path: Path) -> None:
        cache = _download(repo, tmp_path / "dl")
        source = _FakeSource(revision=_revision(repo))
        minted_on: list[str] = []

        class _Provider:
            async def get_token(self) -> str:
                return "synthetic-token"

            def get_token_sync(self) -> str:
                minted_on.append(threading.current_thread().name)
                return "synthetic-token"

        loader = _loader(cache, source, token_provider=_Provider())
        loader.list_skill_summaries(allowed_skills=set())

        assert source.last_token == "synthetic-token"
        assert minted_on == [threading.current_thread().name]

    def test_lookup_runs_beside_the_download_not_after_it(self, repo: Path, tmp_path: Path) -> None:
        cache = _download(repo, tmp_path / "dl")
        source = _FakeSource(revision=_revision(repo))
        downloader = _downloader(cache)
        overlapped: list[bool] = []

        def download(**_: object) -> Path:
            # Returns True only if the lookup ran while this download was still in progress.
            overlapped.append(source.fetched.wait(timeout=5))
            return cache

        downloader.download.side_effect = download

        _loader(cache, source, downloader=downloader).list_skill_summaries(allowed_skills=set())

        assert overlapped == [True]

    @pytest.mark.parametrize(
        "source",
        [
            _FakeSource(revision=None),
            _FakeSource(error=RuntimeError("github is down")),
            None,
        ],
        ids=["lookup-returned-none", "lookup-raised", "no-source-configured"],
    )
    def test_lookup_failure_leaves_none_without_failing_snapshot(
        self, repo: Path, tmp_path: Path, source: _FakeSource | None
    ) -> None:
        cache = _download(repo, tmp_path / "dl")

        summaries = _loader(cache, source).list_skill_summaries(allowed_skills=set())

        assert sorted(s.name for s in summaries) == ["alpha", "beta"]
        assert all(s.tree_sha is None for s in summaries)

    def test_stale_cache_that_differs_from_resolved_revision_is_unknown(self, repo: Path, tmp_path: Path) -> None:
        cache = _download(repo, tmp_path / "dl")
        _write(repo, f"{SKILL_A}/references/guide.md", "newer reference\n")
        _commit(repo, "newer")
        source = _FakeSource(revision=_revision(repo))

        summaries = {s.name: s for s in _loader(cache, source).list_skill_summaries(allowed_skills=set())}

        assert summaries["alpha"].tree_sha is None
        assert summaries["beta"].tree_sha == _git(repo, "rev-parse", f"HEAD:{SKILL_B}")

    def test_source_path_prefix_in_uri_is_mapped_back_to_repository_paths(self, repo: Path, tmp_path: Path) -> None:
        downloaded = _download(repo, tmp_path / "dl")
        cache = downloaded / "plugins"
        source = _FakeSource(revision=_revision(repo))

        summaries = {
            s.name: s
            for s in _loader(cache, source, uri="github://o/r/plugins?ref=main").list_skill_summaries(
                allowed_skills=set()
            )
        }

        assert summaries["alpha"].tree_sha == _git(repo, "rev-parse", f"HEAD:{SKILL_A}")

    def test_local_directory_marketplace_never_calls_source(self, repo: Path, tmp_path: Path) -> None:
        source = _FakeSource(revision=_revision(repo))
        loader = _loader(_download(repo, tmp_path / "dl"), source, uri=str(tmp_path / "dl"))

        assert all(s.tree_sha is None for s in loader.list_skill_summaries(allowed_skills=set()))
        assert source.calls == 0

    async def test_tree_sha_survives_the_snapshot_cache_round_trip(self, repo: Path, tmp_path: Path) -> None:
        cache = _download(repo, tmp_path / "dl")
        shared_cache = MemoryStore()
        writer = _loader(cache, _FakeSource(revision=_revision(repo)), snapshot_cache_store=shared_cache)
        written = await writer.list_all_summaries(user_id="u", allowed_skills=set())
        # A second process: no revision source at all, so any value it reports can only have come from the cache.
        reader = _loader(cache, None, snapshot_cache_store=shared_cache)

        restored = await reader.list_all_summaries(user_id="u", allowed_skills=set())

        assert {s.name: s.tree_sha for s in restored} == {s.name: s.tree_sha for s in written}
        assert all(s.tree_sha is not None for s in restored)

    @pytest.mark.parametrize(
        ("tamper_cache", "stamped"),
        [(False, 2), (True, 1)],
        ids=["all-verified", "one-skill-unverified"],
    )
    def test_each_build_logs_how_many_skills_have_a_tree_sha(
        self, repo: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture, tamper_cache: bool, stamped: int
    ) -> None:
        cache = _download(repo, tmp_path / "dl")
        if tamper_cache:
            (cache / SKILL_A / "references/guide.md").write_text("stale\n")
        revision = _revision(repo)

        with caplog.at_level(logging.INFO):
            _loader(cache, _FakeSource(revision=revision)).list_skill_summaries(allowed_skills=set())

        assert f"tree SHA known for {stamped} of 2 skills (revision {revision.commit_sha})" in caplog.text

    def test_coverage_is_not_logged_for_a_local_marketplace(
        self, repo: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        cache = _download(repo, tmp_path / "dl")

        with caplog.at_level(logging.INFO):
            _loader(cache, _FakeSource(revision=_revision(repo)), uri=str(cache)).list_skill_summaries(
                allowed_skills=set()
            )

        assert "tree SHA known" not in caplog.text

    def test_unverified_skill_is_explained_at_debug_without_skill_text(
        self, repo: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        cache = _download(repo, tmp_path / "dl")
        (cache / SKILL_A / "references/guide.md").write_text("secret skill text that must not be logged\n")

        with caplog.at_level(logging.DEBUG):
            _loader(cache, _FakeSource(revision=_revision(repo))).list_skill_summaries(allowed_skills=set())

        assert f"Tree SHA unknown for {SKILL_A}: downloaded files differ" in caplog.text
        assert "secret skill text" not in caplog.text

    def test_snapshot_cached_before_this_field_existed_still_loads_as_unknown(self) -> None:
        legacy = {
            "ordered_summaries": [{"name": "old", "description": "d", "digest": "sha256:x"}],
            "details_by_name": {},
            "mcp_servers": [],
        }

        restored = deserialize_snapshot(data=legacy)

        assert restored.ordered_summaries[0].tree_sha is None
        assert restored.ordered_summaries[0].digest == "sha256:x"


def _summary(name: str, tree_sha: str | None) -> SkillSummary:
    return SkillSummary(
        name=name,
        description="d",
        plugin_name="demo",
        source_path=Path(f"/skills/{name}/SKILL.md"),
        tree_sha=tree_sha,
    )


def _stored(tree_sha: str | None = None) -> MongoPluginSkillDocument:
    return MongoPluginSkillDocument(
        plugin_name="demo", author=SYSTEM_USER_ID, skill_name="alpha", content="c", tree_sha=tree_sha
    )


def _saved_skill() -> Any:
    """What ``save_skill`` returns to SkillSync: the stored document, whose digest the stamp is bound to."""
    return SimpleNamespace(digest="sha256:abc")


class _PlainStore:
    """In-memory store without the optional tree-SHA write. Implements only what SkillSync calls."""

    def __init__(self) -> None:
        self.events: list[str] = []

    async def save_skill(self, *, skill_name: str, **_: object) -> Any:
        self.events.append(f"save_skill:{skill_name}")
        return _saved_skill()

    async def set_skill_state(self, **_: object) -> Any:
        self.events.append("set_skill_state")
        return _stored()

    async def save_plugin(self, **_: object) -> None:
        return None

    async def save_resource(self, *, resource_name: str, **_: object) -> Any:
        self.events.append(f"save_resource:{resource_name}")

    async def save_script(self, *, script_name: str, **_: object) -> Any:
        self.events.append(f"save_script:{script_name}")


class _WriterStore(_PlainStore):
    """The same store, with the optional tree-SHA write and the name listings SkillSync checks before stamping."""

    def __init__(
        self,
        *,
        extra_resources: tuple[str, ...] = (),
        extra_scripts: tuple[str, ...] = (),
        failing_resource: str | None = None,
        list_fails: bool = False,
    ) -> None:
        super().__init__()
        self.stamps: list[tuple[str, str]] = []
        self._resources: set[str] = set(extra_resources)
        self._scripts: set[str] = set(extra_scripts)
        self._failing_resource = failing_resource
        self._list_fails = list_fails

    async def save_resource(self, *, resource_name: str, **kwargs: object) -> Any:
        if resource_name == self._failing_resource:
            raise RuntimeError("write failed")
        await super().save_resource(resource_name=resource_name, **kwargs)
        self._resources.add(resource_name)

    async def save_script(self, *, script_name: str, **kwargs: object) -> Any:
        await super().save_script(script_name=script_name, **kwargs)
        self._scripts.add(script_name)

    async def list_resource_names(self, **_: object) -> list[str]:
        if self._list_fails:
            raise RuntimeError("list failed")
        return sorted(self._resources)

    async def list_script_names(self, **_: object) -> list[str]:
        return sorted(self._scripts)

    async def set_skill_tree_sha(self, *, skill_name: str, tree_sha: str, digest: str, **_: object) -> bool:
        self.events.append("set_skill_tree_sha")
        assert digest == "sha256:abc"  # the digest save_skill returned, not one re-read later
        self.stamps.append((skill_name, tree_sha))
        return True


class TestSkillSyncCarriesTreeSha:
    @staticmethod
    def _shared(summary: SkillSummary, *, resources: tuple[str, ...] = ()) -> MagicMock:
        shared = MagicMock()
        shared.list_skill_summaries.return_value = [summary]
        shared.get_skill_details.return_value = SkillDetails(
            summary=summary, content="# Content", source_path=summary.source_path
        )
        shared.list_skill_resource_names.return_value = list(resources)
        shared.read_skill_resource.return_value = "resource text"
        shared.list_skill_script_names.return_value = []
        shared.list_plugin_definitions = AsyncMock(return_value=[])
        return shared

    @staticmethod
    async def _sync(store: _PlainStore, shared: MagicMock) -> Any:
        return await SkillSync(shared_loader=shared, user_store=cast(PluginSkillStore, store)).sync()

    async def test_stamp_is_written_after_the_skill_and_every_resource(self) -> None:
        store = _WriterStore()

        result = await self._sync(store, self._shared(_summary("alpha", "e" * 40), resources=("r1.md", "r2.md")))

        assert store.stamps == [("alpha", "e" * 40)]
        assert store.events[-1] == "set_skill_tree_sha"
        assert store.events.index("save_skill:alpha") < store.events.index("save_resource:r2.md")
        assert result.errors == 0

    @pytest.mark.parametrize(
        ("store", "tree_sha"),
        [
            pytest.param(_WriterStore(), None, id="tree-sha-unknown"),
            pytest.param(_WriterStore(failing_resource="r1.md"), "e" * 40, id="a-resource-failed-to-sync"),
            pytest.param(
                _WriterStore(extra_resources=("r1.md",), failing_resource="r1.md"),
                "e" * 40,
                id="a-stored-resource-kept-old-content-after-failed-save",
            ),
            pytest.param(_WriterStore(extra_resources=("gone.md",)), "e" * 40, id="file-deleted-upstream-still-stored"),
            pytest.param(_WriterStore(list_fails=True), "e" * 40, id="stored-names-unreadable"),
        ],
    )
    async def test_no_stamp_unless_stored_copy_matches_the_marketplace(
        self, store: _WriterStore, tree_sha: str | None
    ) -> None:
        await self._sync(store, self._shared(_summary("alpha", tree_sha), resources=("r1.md",)))

        assert store.stamps == []

    async def test_real_marketplace_loader_value_is_what_gets_stamped(self, repo: Path, tmp_path: Path) -> None:
        cache = _download(repo, tmp_path / "dl")
        loader = _loader(cache, _FakeSource(revision=_revision(repo)))
        store = _WriterStore()

        await SkillSync(shared_loader=loader, user_store=cast(PluginSkillStore, store)).sync()

        stamped = dict(store.stamps)
        assert stamped["alpha"] == _git(repo, "rev-parse", f"HEAD:{SKILL_A}")

    async def test_store_without_the_optional_capability_still_syncs(self) -> None:
        store = _PlainStore()

        result = await self._sync(store, self._shared(_summary("alpha", "e" * 40)))

        assert store.events == ["save_skill:alpha", "set_skill_state"]
        assert result.skills_added == 1
        assert result.errors == 0


def _fake_update(document: dict[str, Any]) -> Callable[..., Any]:
    async def find_one_and_update(
        filter_: dict[str, Any], update: dict[str, dict[str, Any]], **_: object
    ) -> dict[str, Any]:
        document.update({"author": "system", "plugin_name": "demo", "skill_name": "alpha"})
        document.update(update["$set"])
        document.update(update["$setOnInsert"])
        return document

    return find_one_and_update


_STAMPED_DIGEST = "sha256:abc"


def _skills_collection(mock_mongo_database: MagicMock, *, stored: dict[str, Any] | None, matched: int = 1) -> AsyncMock:
    collection = cast(AsyncMock, mock_mongo_database["plugin_skills"])
    collection.find_one = AsyncMock(return_value=stored)
    collection.update_one = AsyncMock(return_value=SimpleNamespace(matched_count=matched))
    return collection


class TestMongoStorage:
    async def test_skill_write_clears_the_stamp_because_content_changed(self, mock_mongo_database: MagicMock) -> None:
        loader = MongoPluginSkillLoader(database=mock_mongo_database)
        stored: dict[str, Any] = {"tree_sha": "e" * 40, "tree_sha_digest": _STAMPED_DIGEST}
        mock_mongo_database["plugin_skills"].find_one_and_update = _fake_update(stored)

        doc = await loader.save_skill(author="user-1", plugin_name="demo", skill_name="alpha", content="# edited")

        assert stored["tree_sha"] is None
        assert stored["tree_sha_digest"] is None
        assert doc.current_tree_sha is None

    async def test_stamp_is_bound_to_the_digest_the_caller_saved(self, mock_mongo_database: MagicMock) -> None:
        loader = MongoPluginSkillLoader(database=mock_mongo_database)
        collection = _skills_collection(mock_mongo_database, stored=None)

        stamped = await loader.set_skill_tree_sha(
            author="system", plugin_name="demo", skill_name="alpha", tree_sha="e" * 40, digest=_STAMPED_DIGEST
        )

        assert stamped is True
        filter_, update = collection.update_one.await_args.args
        assert filter_["digest"] == _STAMPED_DIGEST
        assert update == {"$set": {"tree_sha": "e" * 40, "tree_sha_digest": _STAMPED_DIGEST}}

    async def test_no_stamp_when_the_skill_is_missing_or_was_rewritten(self, mock_mongo_database: MagicMock) -> None:
        loader = MongoPluginSkillLoader(database=mock_mongo_database)
        _skills_collection(mock_mongo_database, stored=None, matched=0)

        stamped = await loader.set_skill_tree_sha(
            author="system", plugin_name="demo", skill_name="alpha", tree_sha="e" * 40, digest=_STAMPED_DIGEST
        )

        assert stamped is False

    @pytest.mark.parametrize("operation", ["save_resource", "delete_resource", "save_script", "delete_script"])
    async def test_resource_and_script_writes_clear_the_stamp_first(
        self, mock_mongo_database: MagicMock, operation: str
    ) -> None:
        loader = MongoPluginSkillLoader(database=mock_mongo_database)
        skills = _skills_collection(mock_mongo_database, stored=None)
        order: list[str] = []
        skills.update_one.side_effect = lambda *_a, **_k: _logged(order, "clear", SimpleNamespace(matched_count=1))
        for name in ("plugin_references", "plugin_scripts"):
            collection = mock_mongo_database[name]
            collection.find_one_and_update = AsyncMock(side_effect=lambda *_a, **_k: _raw_logging_write(order))
            collection.delete_one = AsyncMock(
                side_effect=lambda *_a, **_k: _logged(order, "write", SimpleNamespace(deleted_count=1))
            )
        names = {"resource_name": "r.md"} if operation.endswith("resource") else {"script_name": "s.py"}
        arguments: dict[str, Any] = {"author": "user-1", "plugin_name": "demo", "skill_name": "alpha", **names}
        if operation.startswith("save"):
            arguments.update(content="text", path="demo/alpha/x")

        await getattr(loader, operation)(**arguments)

        assert order == ["clear", "write"]
        filter_, update = skills.update_one.await_args.args
        assert filter_["tree_sha"] == {"$ne": None}
        assert update == {"$set": {"tree_sha": None, "tree_sha_digest": None}}

    @pytest.mark.parametrize(
        ("tree_sha", "tree_sha_digest", "expected"),
        [
            pytest.param("e" * 40, "sha256:a", "e" * 40, id="skill-md-unchanged"),
            pytest.param("e" * 40, "sha256:old", None, id="skill-md-changed-by-an-older-writer"),
            pytest.param("e" * 40, None, None, id="stamp-without-its-digest"),
            pytest.param(None, "sha256:a", None, id="no-stamp"),
        ],
    )
    def test_stamp_is_only_current_while_skill_md_is_unchanged(
        self, tree_sha: str | None, tree_sha_digest: str | None, expected: str | None
    ) -> None:
        doc = MongoPluginSkillDocument(
            plugin_name="demo",
            author="system",
            skill_name="alpha",
            content="c",
            digest="sha256:a",
            tree_sha=tree_sha,
            tree_sha_digest=tree_sha_digest,
        )

        assert doc.current_tree_sha == expected
        assert MongoPluginSkillLoader._summary_without_manifest(doc=doc).tree_sha == expected

    def test_document_stored_before_the_field_existed_loads_as_unknown(self) -> None:
        old = {"plugin_name": "demo", "skill_name": "alpha", "author": "system", "content": "c", "digest": "sha256:x"}

        doc = MongoPluginSkillDocument.from_mongo_dict(old)

        assert doc.current_tree_sha is None
        assert doc.digest == "sha256:x"


def _logged(order: list[str], event: str, result: SimpleNamespace) -> SimpleNamespace:
    order.append(event)
    return result


def _raw_logging_write(order: list[str]) -> dict[str, Any]:
    order.append("write")
    return {
        "author": "user-1",
        "plugin_name": "demo",
        "skill_name": "alpha",
        "resource_name": "r.md",
        "script_name": "s.py",
        "content": "text",
    }


class _WiringContainer:
    """Container double that hands out the services the shared loader asks for; anything else is not registered."""

    def __init__(self, **services: object) -> None:
        self._env = LangchainAISkillsFrameworkEnvironmentVariables()
        self._services = services

    def resolve(self, service_type: type) -> Any:
        name = getattr(service_type, "__name__", "")
        if name == "EnvironmentVariables":
            return self._env
        if name in self._services:
            return self._services[name]
        raise ContainerError(f"{name} is not registered")


class TestContainerWiring:
    def test_default_registration_provides_the_github_adapter(self) -> None:
        container = SimpleContainer()
        LangchainAISkillsFrameworkContainerFactory.register_services_in_container(container=container)

        assert isinstance(container.resolve(RepositoryRevisionSource), GithubRepositoryRevisionSource)

    def test_shared_loader_built_by_the_container_stamps_tree_shas(
        self, repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("PLUGINS_MARKETPLACE", "github://o/r?ref=main")
        token_provider = MagicMock()
        token_provider.get_token_sync.return_value = None
        container = _WiringContainer(
            GithubDirectoryDownloader=_downloader(_download(repo, tmp_path / "dl")),
            GitHubTokenProvider=token_provider,
            RepositoryRevisionSource=_FakeSource(revision=_revision(repo)),
        )

        loader = _build_shared_loader(c=cast(IContainer, container))

        summaries = {s.name: s for s in loader.list_skill_summaries(allowed_skills=set())}
        assert summaries["alpha"].tree_sha == _git(repo, "rev-parse", f"HEAD:{SKILL_A}")

    def test_host_container_without_a_registered_source_still_gets_the_github_adapter(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.INFO):
            source = _resolve_repository_revision_source(c=cast(IContainer, _WiringContainer()))

        assert isinstance(source, GithubRepositoryRevisionSource)
        assert "No RepositoryRevisionSource registered" in caplog.text
