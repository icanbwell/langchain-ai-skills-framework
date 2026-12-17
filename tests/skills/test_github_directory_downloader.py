from __future__ import annotations

import io
import json
import tarfile
from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path

import httpx
import pytest

from langchain_ai_skills_framework.loaders.github_directory_downloader import (
    GithubDirectoryDownloader,
    GitLocation,
)
from langchain_ai_skills_framework.loaders.github_tarball_client import GithubTarballClient

_ROOT = "my-org-private-repo-0123abc"

_REPOSITORY_FILES: dict[str, str] = {
    ".claude-plugin/marketplace.json": json.dumps({"metadata": {"pluginRoot": "./plugins"}}),
    ".github/workflows/ci.yml": "ci",
    "README.md": "readme",
    "plugins/alpha/skills/a/SKILL.md": "alpha skill",
    "plugins/alpha/.mcp.json": "{}",
    "plugins/beta/skills/b/SKILL.md": "beta skill",
    "plugins/notes.txt": "loose file in plugin root",
    "configs/one.json": "1",
    "configs/nested/two.json": "2",
}


def _tarball(
    *,
    files: Mapping[str, str],
    symlinks: Mapping[str, str] | None = None,
    raw_names: Mapping[str, str] | None = None,
) -> bytes:
    """A GitHub-shaped tarball: every entry sits under one ``<owner>-<repo>-<sha>`` directory."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        root = tarfile.TarInfo(_ROOT)
        root.type = tarfile.DIRTYPE
        archive.addfile(root)
        for name, content in files.items():
            data = content.encode("utf-8")
            info = tarfile.TarInfo(f"{_ROOT}/{name}")
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
        for name, target in (symlinks or {}).items():
            link = tarfile.TarInfo(f"{_ROOT}/{name}")
            link.type = tarfile.SYMTYPE
            link.linkname = target
            archive.addfile(link)
        for name, content in (raw_names or {}).items():
            data = content.encode("utf-8")
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


class _FakeGithub:
    """Serves one tarball for the tarball endpoint and records every request."""

    def __init__(self, *, body: bytes, status: int = 200, headers: Mapping[str, str] | None = None) -> None:
        self.requests: list[httpx.Request] = []
        self._responses: list[tuple[int, bytes, Mapping[str, str]]] = [(status, body, headers or {})]

    def queue(self, *, body: bytes, status: int = 200, headers: Mapping[str, str] | None = None) -> None:
        self._responses.append((status, body, headers or {}))

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        index = min(len(self.requests) - 1, len(self._responses) - 1)
        status, body, headers = self._responses[index]
        return httpx.Response(status, content=body, headers=dict(headers), request=request)

    def downloader(self, **client_kwargs: object) -> GithubDirectoryDownloader:
        downloader = GithubDirectoryDownloader(
            tarball_client=GithubTarballClient(transport=httpx.MockTransport(self), **client_kwargs)  # type: ignore[arg-type]
        )
        downloader._RETRY_BASE_DELAY = 0.0  # no wait in tests
        return downloader


def _files_under(root: Path) -> dict[str, str]:
    return {str(path.relative_to(root)): path.read_text() for path in sorted(root.rglob("*")) if path.is_file()}


def test_download_makes_one_tarball_request_with_bearer_token(tmp_path: Path) -> None:
    fake = _FakeGithub(body=_tarball(files=_REPOSITORY_FILES))

    downloaded_path = fake.downloader().download(
        cache_path=tmp_path / "cache",
        source_uri="github://my-org/private-repo/configs?ref=main",
        github_token="token-value",
    )

    assert [request.url.path for request in fake.requests] == ["/repos/my-org/private-repo/tarball/main"]
    assert fake.requests[0].headers["Authorization"] == "Bearer token-value"
    assert downloaded_path.name.startswith("my-org-private-repo-")
    assert downloaded_path.parent == (tmp_path / "cache").resolve()


@pytest.mark.parametrize(
    ("source_uri", "token", "expected_path", "expects_auth"),
    [
        ("github://my-org/private-repo/configs?ref=main", None, "/repos/my-org/private-repo/tarball/main", False),
        ("github://my-org/private-repo/configs", None, "/repos/my-org/private-repo/tarball", False),
        (
            "github://my-org/private-repo/configs?ref=release/1.2",
            "t",
            "/repos/my-org/private-repo/tarball/release/1.2",
            True,
        ),
    ],
)
def test_download_request_shape(
    tmp_path: Path, source_uri: str, token: str | None, expected_path: str, expects_auth: bool
) -> None:
    fake = _FakeGithub(body=_tarball(files=_REPOSITORY_FILES))

    fake.downloader().download(cache_path=tmp_path / "cache", source_uri=source_uri, github_token=token)

    assert fake.requests[0].url.path == expected_path
    assert ("Authorization" in fake.requests[0].headers) is expects_auth


@pytest.mark.parametrize(
    ("source_uri", "kwargs", "expected_files"),
    [
        # Repository root: everything except top-level .git and .github.
        (
            "github://my-org/private-repo?ref=main",
            {},
            sorted(set(_REPOSITORY_FILES) - {".github/workflows/ci.yml"}),
        ),
        # source_path without filters keeps the last path component.
        (
            "github://my-org/private-repo/configs?ref=main",
            {},
            ["configs/nested/two.json", "configs/one.json"],
        ),
        # source_path with filters lands the matching items directly at the top level.
        (
            "github://my-org/private-repo/plugins?ref=main",
            {"include_directories": {"ALPHA"}},
            ["alpha/skills/a/SKILL.md", "alpha/.mcp.json"],
        ),
        (
            "github://my-org/private-repo/plugins?ref=main",
            {"exclude_directories": {"alpha", "notes.txt"}},
            ["beta/skills/b/SKILL.md"],
        ),
        # A source_path that names one file keeps the file name.
        ("github://my-org/private-repo/README.md?ref=main", {}, ["README.md"]),
    ],
)
def test_download_layout_matches_per_file_download(
    tmp_path: Path, source_uri: str, kwargs: dict[str, object], expected_files: list[str]
) -> None:
    fake = _FakeGithub(body=_tarball(files=_REPOSITORY_FILES))

    result = fake.downloader().download(
        cache_path=tmp_path / "cache",
        source_uri=source_uri,
        github_token=None,
        **kwargs,  # type: ignore[arg-type]
    )

    assert set(_files_under(result)) == set(expected_files)


@pytest.mark.parametrize(
    ("kwargs", "expected_plugins"),
    [
        ({"include_directories": {"alpha"}}, {"alpha"}),
        ({"exclude_directories": {"alpha"}}, {"beta"}),
        ({"include_directories": {"alpha", "beta"}, "exclude_directories": {"beta"}}, {"alpha"}),
    ],
)
def test_download_filters_plugin_directories_below_plugin_root(
    tmp_path: Path, kwargs: dict[str, object], expected_plugins: set[str]
) -> None:
    fake = _FakeGithub(body=_tarball(files=_REPOSITORY_FILES))

    result = fake.downloader().download(
        cache_path=tmp_path / "cache",
        source_uri="github://my-org/private-repo?ref=main",
        github_token=None,
        **kwargs,  # type: ignore[arg-type]
    )

    files = _files_under(result)
    plugins = {Path(name).parts[1] for name in files if name.startswith("plugins/") and len(Path(name).parts) > 2}
    assert plugins == expected_plugins
    # Outside the plugin root nothing is filtered, and the manifest is kept.
    assert "README.md" in files
    assert "configs/one.json" in files
    assert ".claude-plugin/marketplace.json" in files
    assert ".github/workflows/ci.yml" not in files


def test_download_fetches_full_repository_when_manifest_is_missing_and_filters_are_set(tmp_path: Path) -> None:
    files = {name: content for name, content in _REPOSITORY_FILES.items() if "marketplace.json" not in name}
    fake = _FakeGithub(body=_tarball(files=files))

    result = fake.downloader().download(
        cache_path=tmp_path / "cache",
        source_uri="github://my-org/private-repo?ref=main",
        github_token=None,
        exclude_directories={"alpha"},
    )

    assert "plugins/alpha/skills/a/SKILL.md" in _files_under(result)


def test_download_writes_a_symlink_as_the_content_of_its_target(tmp_path: Path) -> None:
    fake = _FakeGithub(
        body=_tarball(
            files={"AGENTS.md": "agent rules", "docs/guide.md": "guide"},
            symlinks={"CLAUDE.md": "AGENTS.md", "docs/link.md": "guide.md", "escape.md": "../outside"},
        )
    )

    result = fake.downloader().download(
        cache_path=tmp_path / "cache", source_uri="github://my-org/private-repo?ref=main", github_token=None
    )

    files = _files_under(result)
    assert files["CLAUDE.md"] == "agent rules"
    assert files["docs/link.md"] == "guide"
    assert "escape.md" not in files
    assert not any(path.is_symlink() for path in result.rglob("*"))


def test_download_skips_entries_that_leave_the_repository(tmp_path: Path) -> None:
    fake = _FakeGithub(
        body=_tarball(files={"ok.txt": "ok"}, raw_names={f"{_ROOT}/../evil.txt": "evil", "/abs/evil.txt": "evil"})
    )

    result = fake.downloader().download(
        cache_path=tmp_path / "cache", source_uri="github://my-org/private-repo?ref=main", github_token=None
    )

    assert _files_under(result) == {"ok.txt": "ok"}
    assert not (tmp_path / "evil.txt").exists()
    assert not (tmp_path / "cache" / "evil.txt").exists()


def test_download_raises_when_source_path_is_not_in_the_repository(tmp_path: Path) -> None:
    fake = _FakeGithub(body=_tarball(files=_REPOSITORY_FILES))

    with pytest.raises(ValueError, match="was not found in the repository"):
        fake.downloader().download(
            cache_path=tmp_path / "cache",
            source_uri="github://my-org/private-repo/missing?ref=main",
            github_token=None,
        )

    assert len(fake.requests) == 1  # a missing path does not appear on retry


def test_download_raises_value_error_when_request_fails(tmp_path: Path) -> None:
    fake = _FakeGithub(body=b"", status=500)

    with pytest.raises(ValueError, match="Download failed after"):
        fake.downloader().download(
            cache_path=tmp_path / "cache", source_uri="github://my-org/private-repo/configs", github_token=None
        )

    assert len(fake.requests) == GithubDirectoryDownloader._MAX_RETRIES


def test_rate_limit_refusal_keeps_the_response_with_its_headers_on_the_exception_chain(tmp_path: Path) -> None:
    """baileyai-skills-service reads the status and rate-limit headers from the end of the chain (BAI-2378)."""
    fake = _FakeGithub(
        body=json.dumps({"message": "API rate limit exceeded"}).encode(),
        status=403,
        headers={"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "1790000000"},
    )

    with pytest.raises(ValueError) as raised:
        fake.downloader().download(
            cache_path=tmp_path / "cache", source_uri="github://my-org/private-repo?ref=main", github_token="t"
        )

    chain: list[BaseException] = []
    current: BaseException | None = raised.value
    while current is not None:
        chain.append(current)
        current = current.__cause__
    response = next(exc.response for exc in chain if isinstance(exc, httpx.HTTPStatusError))
    assert response.status_code == 403
    assert response.headers["X-RateLimit-Remaining"] == "0"
    assert response.json()["message"] == "API rate limit exceeded"
    assert "[HTTP 403]" in str(chain[-2]) or "[HTTP 403]" in str(chain[0])


def test_download_never_logs_or_raises_the_token(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    fake = _FakeGithub(body=b"", status=403)

    with caplog.at_level("DEBUG"), pytest.raises(ValueError) as raised:
        fake.downloader().download(
            cache_path=tmp_path / "cache", source_uri="github://my-org/private-repo?ref=main", github_token="s3cret"
        )

    assert "s3cret" not in str(raised.value)
    assert "s3cret" not in caplog.text


def test_download_preserves_existing_cache_on_failure(tmp_path: Path) -> None:
    """When a download fails, the previous cached directory must survive."""
    cache_dir = tmp_path / "cache"
    target_dir = _cache_dir_for(cache_dir=cache_dir, source_uri="github://my-org/private-repo/configs?ref=main")
    target_dir.mkdir(parents=True)
    (target_dir / "old_file.txt").write_text("precious data")
    fake = _FakeGithub(body=b"", status=503)

    result = fake.downloader().download(
        cache_path=cache_dir, source_uri="github://my-org/private-repo/configs?ref=main", github_token=None
    )

    assert result == target_dir.resolve()
    assert (target_dir / "old_file.txt").read_text() == "precious data"


def test_download_retries_on_transient_failure(tmp_path: Path) -> None:
    fake = _FakeGithub(body=b"", status=502)
    fake.queue(body=b"", status=502)
    fake.queue(body=_tarball(files={"configs/data.json": "{}"}))

    result = fake.downloader().download(
        cache_path=tmp_path / "cache", source_uri="github://my-org/private-repo/configs?ref=main", github_token=None
    )

    assert (result / "configs" / "data.json").read_text() == "{}"
    assert len(fake.requests) == 3


def test_download_skips_when_disk_cache_is_fresh(tmp_path: Path) -> None:
    """When another worker already refreshed the cache, no request is made."""
    cache_dir = tmp_path / "cache"
    target_dir = _cache_dir_for(cache_dir=cache_dir, source_uri="github://my-org/private-repo/configs?ref=main")
    target_dir.mkdir(parents=True)
    (target_dir / "cached_file.txt").write_text("already here")
    downloader = _FakeGithub(body=b"").downloader()
    downloader._mark_cache_fresh(target_dir)

    result = downloader.download(
        cache_path=cache_dir,
        source_uri="github://my-org/private-repo/configs?ref=main",
        github_token=None,
        cache_ttl_seconds=300,
    )

    assert (result / "cached_file.txt").read_text() == "already here"


def test_download_refuses_an_archive_larger_than_the_cap(tmp_path: Path) -> None:
    fake = _FakeGithub(body=_tarball(files={"big.bin": "x" * 5000}))

    with pytest.raises(ValueError, match="larger than 100 bytes"):
        fake.downloader(max_archive_bytes=100).download(
            cache_path=tmp_path / "cache", source_uri="github://my-org/private-repo?ref=main", github_token=None
        )

    assert len(fake.requests) == 1  # a retry cannot make the archive smaller
    assert list((tmp_path / "cache").iterdir()) == []  # no staging or archive scratch left behind


def test_download_refuses_content_larger_than_the_extraction_cap(tmp_path: Path) -> None:
    fake = _FakeGithub(body=_tarball(files={"big.bin": "x" * 5000}))
    downloader = fake.downloader()
    downloader._MAX_EXTRACTED_BYTES = 1000

    with pytest.raises(ValueError, match="larger than the allowed size"):
        downloader.download(
            cache_path=tmp_path / "cache", source_uri="github://my-org/private-repo?ref=main", github_token=None
        )

    assert list((tmp_path / "cache").iterdir()) == []  # no staging or archive scratch left behind


def test_download_refuses_a_git_lfs_pointer_instead_of_caching_it(tmp_path: Path) -> None:
    pointer = "version https://git-lfs.github.com/spec/v1\noid sha256:" + "a" * 64 + "\nsize 12345\n"
    fake = _FakeGithub(body=_tarball(files={"plugins/alpha/asset.bin": pointer}))

    with pytest.raises(ValueError, match="Git LFS pointer"):
        fake.downloader().download(
            cache_path=tmp_path / "cache", source_uri="github://my-org/private-repo?ref=main", github_token=None
        )

    assert len(fake.requests) == 1  # a permanent error is not retried
    assert list((tmp_path / "cache").iterdir()) == []


def test_download_ignores_a_manifest_larger_than_the_manifest_cap(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    oversized = '{"metadata": {"pluginRoot": "./plugins"}, "pad": "' + "x" * (1024 * 1024) + '"}'
    files = {**_REPOSITORY_FILES, ".claude-plugin/marketplace.json": oversized}
    fake = _FakeGithub(body=_tarball(files=files))

    with caplog.at_level("WARNING"):
        result = fake.downloader().download(
            cache_path=tmp_path / "cache",
            source_uri="github://my-org/private-repo?ref=main",
            github_token=None,
            exclude_directories={"alpha"},
        )

    assert "plugins/alpha/skills/a/SKILL.md" in _files_under(result)  # filters not applied, full repo fetched
    assert "larger than" in caplog.text


@pytest.mark.parametrize("ref", ["../other", "a/../b", "a//b", "."])
def test_tarball_client_rejects_refs_with_dot_or_empty_segments(tmp_path: Path, ref: str) -> None:
    client = GithubTarballClient(transport=httpx.MockTransport(_FakeGithub(body=b"")))

    with pytest.raises(ValueError, match="Invalid ref"):
        client.download(owner="o", repository="r", ref=ref, github_token="t", destination=tmp_path / "a.tgz")


@pytest.mark.parametrize(
    ("source_uri", "message"),
    [
        (
            "https://github.com/my-org/private-repo",
            "must use the github:// scheme",
        ),
        (
            "github://my-org/private-repo/path#fragment",
            "must not include a fragment",
        ),
        (
            "github://my-org/private-repo/path?x=1",
            "supports only '\\?ref=' query parameter; got: x",
        ),
    ],
)
def test_parse_github_uri_validates(
    source_uri: str,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        GithubDirectoryDownloader.parse_github_uri(source_uri)


def test_parse_github_uri_returns_git_location() -> None:
    result = GithubDirectoryDownloader.parse_github_uri("github://my-org/my-repo/path/to/dir?ref=develop")
    assert result == GitLocation(
        repo_url="https://github.com/my-org/my-repo.git",
        owner="my-org",
        repository="my-repo",
        path="path/to/dir",
        branch="develop",
    )


def _cache_dir_for(*, cache_dir: Path, source_uri: str) -> Path:
    """The directory ``download`` caches *source_uri* in (the same naming it uses)."""
    location = GithubDirectoryDownloader.parse_github_uri(source_uri)
    key = f"{location.owner}/{location.repository}:{location.branch or 'HEAD'}:{location.path.strip('/')}:inc=:exc="
    name = f"{location.owner}-{location.repository}-{sha256(key.encode('utf-8')).hexdigest()[:12]}"
    return cache_dir.resolve() / name


def test_error_after_redirect_does_not_expose_the_codeload_token(tmp_path: Path) -> None:
    """The redirect target carries a short-lived ``token`` query parameter; it must not reach messages or logs."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.github.com":
            return httpx.Response(
                302, headers={"Location": "https://codeload.github.com/x/y/legacy.tar.gz/main?token=ABC123"}
            )
        return httpx.Response(404, content=b"", request=request)

    downloader = GithubDirectoryDownloader(tarball_client=GithubTarballClient(transport=httpx.MockTransport(handler)))
    downloader._RETRY_BASE_DELAY = 0.0

    with pytest.raises(ValueError) as raised:
        downloader.download(
            cache_path=tmp_path / "cache", source_uri="github://my-org/private-repo?ref=main", github_token="t"
        )

    chain: list[BaseException] = []
    current: BaseException | None = raised.value
    while current is not None:
        chain.append(current)
        current = current.__cause__
    assert all("ABC123" not in str(exc) for exc in chain)
    assert isinstance(chain[-1], httpx.HTTPStatusError)
    assert chain[-1].response.status_code == 404


def test_concurrent_downloads_of_the_same_cache_entry_leave_one_clean_directory(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    fake = _FakeGithub(body=_tarball(files=_REPOSITORY_FILES))
    cache_dir = tmp_path / "cache"
    kwargs = {
        "cache_path": cache_dir,
        "source_uri": "github://my-org/private-repo/configs?ref=main",
        "github_token": None,
    }

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = [f.result() for f in [pool.submit(fake.downloader().download, **kwargs) for _ in range(6)]]  # type: ignore[arg-type]

    target = results[0]
    assert set(results) == {target}
    assert _files_under(target) == {"configs/one.json": "1", "configs/nested/two.json": "2"}
    assert sorted(path.name for path in cache_dir.iterdir() if path.name.endswith(".ts")) == [target.name + ".ts"]
    assert [path.name for path in cache_dir.iterdir() if path.is_dir()] == [target.name]


def test_download_replaces_an_existing_cache_directory(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    kwargs = {
        "cache_path": cache_dir,
        "source_uri": "github://my-org/private-repo/configs?ref=main",
        "github_token": None,
    }
    target_dir = _cache_dir_for(cache_dir=cache_dir, source_uri=str(kwargs["source_uri"]))
    target_dir.mkdir(parents=True)
    (target_dir / "stale.txt").write_text("old")

    result = _FakeGithub(body=_tarball(files=_REPOSITORY_FILES)).downloader().download(**kwargs)  # type: ignore[arg-type]

    assert "stale.txt" not in _files_under(result)
    assert (result / "configs" / "one.json").read_text() == "1"
    assert [path.name for path in cache_dir.iterdir() if path.is_dir()] == [target_dir.name]


def test_authorization_header_is_not_sent_to_the_redirect_target(tmp_path: Path) -> None:
    seen: list[tuple[str, bool]] = []
    body = _tarball(files={"configs/one.json": "1"})

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.host, "authorization" in request.headers))
        if request.url.host == "api.github.com":
            return httpx.Response(302, headers={"Location": "https://codeload.github.com/x/y/legacy.tar.gz/main"})
        return httpx.Response(200, content=body, request=request)

    downloader = GithubDirectoryDownloader(tarball_client=GithubTarballClient(transport=httpx.MockTransport(handler)))
    downloader.download(
        cache_path=tmp_path / "cache", source_uri="github://my-org/private-repo/configs?ref=main", github_token="t"
    )

    assert seen == [("api.github.com", True), ("codeload.github.com", False)]


@pytest.mark.parametrize(
    ("files", "symlinks", "source_uri"),
    [
        ({"configs/other.json": "1"}, {"configs/link.json": "missing.json"}, "configs/link.json"),
        ({"a.json": "1"}, {"configs/escape.json": "../../../etc/passwd"}, "configs/escape.json"),
        ({"a.json": "1"}, {f"l{i}.json": f"l{i + 1}.json" for i in range(8)}, "l0.json"),
    ],
)
def test_source_path_that_cannot_be_read_raises_instead_of_returning_an_empty_directory(
    tmp_path: Path, files: dict[str, str], symlinks: dict[str, str], source_uri: str
) -> None:
    fake = _FakeGithub(body=_tarball(files=files, symlinks=symlinks))

    with pytest.raises(ValueError, match="was not found in the repository"):
        fake.downloader().download(
            cache_path=tmp_path / "cache",
            source_uri=f"github://my-org/private-repo/{source_uri}?ref=main",
            github_token=None,
        )


@pytest.mark.parametrize(
    "manifest",
    [
        json.dumps({"metadata": {"pluginRoot": "../plugins"}}),
        json.dumps({"metadata": {"pluginRoot": "./a/./b"}}),
        json.dumps(["not", "an", "object"]),
        "{not json",
    ],
)
def test_unusable_plugin_root_falls_back_to_the_unfiltered_repository_with_a_warning(
    tmp_path: Path, manifest: str, caplog: pytest.LogCaptureFixture
) -> None:
    files = {**_REPOSITORY_FILES, ".claude-plugin/marketplace.json": manifest}
    fake = _FakeGithub(body=_tarball(files=files))

    with caplog.at_level("WARNING"):
        result = fake.downloader().download(
            cache_path=tmp_path / "cache",
            source_uri="github://my-org/private-repo?ref=main",
            github_token=None,
            include_directories={"alpha"},
        )

    assert "plugins/beta/skills/b/SKILL.md" in _files_under(result)
    assert "filters" in caplog.text


def test_tarball_client_rejects_a_non_positive_archive_cap() -> None:
    with pytest.raises(ValueError, match="max_archive_bytes"):
        GithubTarballClient(max_archive_bytes=0)
