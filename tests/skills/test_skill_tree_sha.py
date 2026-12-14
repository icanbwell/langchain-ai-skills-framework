"""Tests for the git tree SHA stamped on marketplace skills.

A real ``git`` repository is built in each test, so "equals git's value" is checked against git itself.
Skills are synthetic.
"""

from __future__ import annotations

import logging
import os
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from langchain_ai_skills_framework.github.repository_revision_source import GithubRepositoryRevisionSource
from langchain_ai_skills_framework.loaders.marketplace_directory_loader import MarketplaceDirectoryLoader
from langchain_ai_skills_framework.loaders.mongo_plugin_skill_loader import MongoPluginSkillLoader
from langchain_ai_skills_framework.loaders.plugin_skill_store import PluginSkillStore
from langchain_ai_skills_framework.loaders.repository_revision import RepositoryRevision, git_blob_sha
from langchain_ai_skills_framework.loaders.skill_sync import SYSTEM_USER_ID, SkillSync
from langchain_ai_skills_framework.models.mongo_plugin_skill_document import MongoPluginSkillDocument
from langchain_ai_skills_framework.models.skills_model import SkillDetails, SkillSummary
from langchain_ai_skills_framework.utilities.snapshot_serializer import deserialize_snapshot, serialize_snapshot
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


def _git(repo: Path, *args: str, env: dict[str, str] | None = None) -> str:
    result = subprocess.run(  # noqa: S603 - fixed git argv in a temp repo
        ["git", *args],  # noqa: S607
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
            subprocess.run(["git", "cat-file", "blob", sha], cwd=repo, check=True, capture_output=True).stdout  # noqa: S603,S607
        )
    return dest


class TestTreeShaMatchesGit:
    @pytest.mark.parametrize("skill_dir", [SKILL_A, SKILL_B])
    def test_equals_git_rev_parse(self, repo: Path, tmp_path: Path, skill_dir: str) -> None:
        revision = _revision(repo)
        downloaded = _download(repo, tmp_path / "dl")

        value = revision.verified_tree_sha(repo_directory=skill_dir, local_directory=downloaded / skill_dir)

        assert value == _git(repo, "rev-parse", f"HEAD:{skill_dir}")

    def test_alpha_includes_executable_and_symlink_entries(self, repo: Path) -> None:
        listing = _git(repo, "ls-tree", "-r", f"HEAD:{SKILL_A}")
        assert "100755" in listing
        assert "120000" in listing

    @pytest.mark.parametrize(
        ("edit", "changes_alpha", "changes_beta"),
        [
            (lambda r: _write(r, f"{SKILL_A}/references/guide.md", "edited reference\n"), True, False),
            (lambda r: _write(r, f"{SKILL_A}/SKILL.md", _skill_md("alpha", "Edited body.")), True, False),
            (lambda r: _write(r, f"{SKILL_B}/SKILL.md", _skill_md("beta", "Edited body.")), False, True),
            (lambda r: (r / SKILL_A / "scripts/run.sh").chmod(0o644), True, False),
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

    def test_same_content_same_value_across_branch_and_time(self, repo: Path) -> None:
        original = _revision(repo).directory_tree_shas[SKILL_A]
        _git(repo, "checkout", "-q", "-b", "release/other")
        _git(repo, "commit", "-q", "--allow-empty", "-m", "later", env={"GIT_COMMITTER_DATE": "2030-05-05T00:00:00"})

        assert _revision(repo).directory_tree_shas[SKILL_A] == original


class TestVerification:
    @pytest.mark.parametrize(
        "tamper",
        [
            lambda d: (d / "references/guide.md").write_text("tampered\n"),
            lambda d: (d / "extra.md").write_text("extra\n"),
            lambda d: (d / "references/guide.md").unlink(),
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
    return source.fetch(owner="o", repository="r", ref="release/x", token="secret-token")  # noqa: S106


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
            (lambda request: httpx.Response(404), 1),
            (lambda request: httpx.Response(403), 1),
            (lambda request: httpx.Response(500), 3),
            (lambda request: (_ for _ in ()).throw(httpx.ConnectTimeout("boom")), 3),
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

    def fetch(self, *, owner: str, repository: str, ref: str | None, token: str | None) -> RepositoryRevision | None:
        self.calls += 1
        self.last_ref = ref
        if self.error is not None:
            raise self.error
        return self.revision


class _FakeDownloader:
    def __init__(self, cache_dir: Path) -> None:
        self._cache_dir = cache_dir

    def download(self, **_: object) -> Path:
        return self._cache_dir


def _loader(
    cache_dir: Path, source: _FakeSource | None, *, uri: str = "github://o/r?ref=main"
) -> MarketplaceDirectoryLoader:
    return MarketplaceDirectoryLoader(
        environment_variables=FakeEnvVars(plugins_marketplace=uri),
        github_directory_downloader=_FakeDownloader(cache_dir),  # type: ignore[arg-type]
        repository_revision_source=source,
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

    def test_tree_sha_survives_the_snapshot_cache_round_trip(self, repo: Path, tmp_path: Path) -> None:
        loader = _loader(_download(repo, tmp_path / "dl"), _FakeSource(revision=_revision(repo)))
        loader.list_skill_summaries(allowed_skills=set())
        assert loader._snapshot is not None

        restored = deserialize_snapshot(data=serialize_snapshot(snapshot=loader._snapshot))

        assert {s.name: s.tree_sha for s in restored.ordered_summaries} == {
            s.name: s.tree_sha for s in loader._snapshot.ordered_summaries
        }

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


class _WriterStore(AsyncMock):
    """A store that offers the optional tree-SHA write; records what it was asked to write."""

    def __init__(self) -> None:
        super().__init__()
        self.writes: list[tuple[str, str, str | None]] = []
        self.plain_saves = 0
        self.set_skill_state.return_value = _stored()
        self.save_plugin.return_value = None

    async def save_skill_with_tree_sha(
        self, *, skill_name: str, content: str, tree_sha: str | None, **_: object
    ) -> Any:
        self.writes.append((skill_name, content, tree_sha))
        return _stored(tree_sha)

    async def save_skill(self, **_: object) -> Any:
        self.plain_saves += 1
        return _stored()


class TestSkillSyncCarriesTreeSha:
    @staticmethod
    def _shared(summary: SkillSummary) -> MagicMock:
        shared = MagicMock()
        shared.list_skill_summaries.return_value = [summary]
        shared.get_skill_details.return_value = SkillDetails(
            summary=summary, content="# Content", source_path=summary.source_path
        )
        shared.list_skill_resource_names.return_value = []
        shared.list_skill_script_names.return_value = []
        shared.list_plugin_definitions = AsyncMock(return_value=[])
        return shared

    @pytest.mark.parametrize("tree_sha", ["e" * 40, None], ids=["known", "unknown-clears-stale-value"])
    async def test_writer_store_gets_the_tree_sha_in_the_same_write(self, tree_sha: str | None) -> None:
        store = _WriterStore()

        result = await SkillSync(shared_loader=self._shared(_summary("alpha", tree_sha)), user_store=store).sync()  # type: ignore[arg-type]

        assert store.writes == [("alpha", "# Content", tree_sha)]
        assert store.plain_saves == 0
        assert result.errors == 0

    async def test_store_without_the_optional_capability_uses_plain_save(self) -> None:
        store = AsyncMock(spec=PluginSkillStore)
        store.save_skill.return_value = _stored()

        result = await SkillSync(shared_loader=self._shared(_summary("alpha", "e" * 40)), user_store=store).sync()

        store.save_skill.assert_awaited_once()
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


class TestMongoStorage:
    async def test_synced_skill_stores_tree_sha_and_leaves_digest_alone(self, mock_mongo_database: MagicMock) -> None:
        loader = MongoPluginSkillLoader(database=mock_mongo_database)
        stored: dict[str, Any] = {}
        mock_mongo_database["plugin_skills"].find_one_and_update = _fake_update(stored)

        doc = await loader.save_skill_with_tree_sha(
            author="system", plugin_name="demo", skill_name="alpha", content="# body", tree_sha="e" * 40
        )

        assert stored["tree_sha"] == "e" * 40
        assert doc.tree_sha == "e" * 40
        assert doc.digest is not None
        assert doc.digest.startswith("sha256:")

    async def test_plain_save_clears_the_stamp_because_content_changed(self, mock_mongo_database: MagicMock) -> None:
        loader = MongoPluginSkillLoader(database=mock_mongo_database)
        stored: dict[str, Any] = {"tree_sha": "e" * 40}
        mock_mongo_database["plugin_skills"].find_one_and_update = _fake_update(stored)

        doc = await loader.save_skill(author="user-1", plugin_name="demo", skill_name="alpha", content="# edited")

        assert stored["tree_sha"] is None
        assert doc.tree_sha is None

    def test_document_stored_before_the_field_existed_loads_as_unknown(self) -> None:
        old = {"plugin_name": "demo", "skill_name": "alpha", "author": "system", "content": "c", "digest": "sha256:x"}

        doc = MongoPluginSkillDocument.from_mongo_dict(old)

        assert doc.tree_sha is None
        assert doc.digest == "sha256:x"
