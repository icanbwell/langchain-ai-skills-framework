import json
import logging
import os
import posixpath
import shutil
import tarfile
import tempfile
import time
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path, PurePosixPath
from typing import IO, Literal, Protocol
from urllib.parse import parse_qs, urlsplit

from langchain_ai_skills_framework.loaders.github_tarball_client import GithubTarballClient, PermanentDownloadError

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class GitLocation:
    repo_url: str
    owner: str
    repository: str
    path: str
    branch: str | None


# Top-level repository entries the per-file download never fetched at the repository root.
_ROOT_SKIPPED_NAMES = frozenset({".git", ".github"})
_MANIFEST_PARTS = (".claude-plugin", "marketplace.json")
_MAX_MANIFEST_BYTES = 1024 * 1024
_LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/"
_LFS_POINTER_MAX_BYTES = 1024
_TAR_GZ_MODE: Literal["r:gz"] = "r:gz"
_COPY_CHUNK_SIZE_BYTES = 1024 * 256


class TarballSource(Protocol):
    """Capability the downloader needs: a repository snapshot at one ref written to a local gzip tarball."""

    def download(
        self,
        *,
        owner: str,
        repository: str,
        ref: str | None,
        github_token: str | None,
        destination: Path,
    ) -> int: ...


class GithubDirectoryDownloader:
    """Downloads github:// directories into a local cache path from one GitHub tarball request (BAI-2473)."""

    _github_uri_example = "github://my-org/my-repo/path?ref=main"

    _MAX_RETRIES = 3
    _RETRY_BASE_DELAY = 2.0
    # Bound on the bytes written from one archive, so a hostile or runaway archive cannot fill the disk.
    _MAX_EXTRACTED_BYTES = 512 * 1024 * 1024
    _MAX_SYMLINK_DEPTH = 5
    _SWAP_ATTEMPTS = 3

    def __init__(self, *, tarball_client: TarballSource | None = None) -> None:
        self._tarball_client = tarball_client if tarball_client is not None else GithubTarballClient()

    def download(
        self,
        *,
        source_uri: str,
        github_token: str | None,
        cache_path: Path,
        cache_ttl_seconds: int = 0,
        include_directories: AbstractSet[str] | None = None,
        exclude_directories: AbstractSet[str] | None = None,
    ) -> Path:
        """Download a github:// URI to a local directory.

        Args:
            source_uri: github://owner/repo/path?ref=branch
            github_token: Optional GitHub token for private repos.
            cache_path: Local directory for cached downloads.
            cache_ttl_seconds: If > 0, skip download when existing cache
                is younger than this many seconds.
            include_directories: When set, only download these top-level
                directory names under source_path to include.
            exclude_directories: Top-level directory names under source_path
                to skip during download.

        When source_path is empty (repo root) and include/exclude filters are
        set, the downloader first fetches ``.claude-plugin/marketplace.json``
        to discover the ``pluginRoot`` directory, then applies filters to items
        inside that directory while downloading everything else unfiltered.

        Returns:
            Resolved path to the downloaded directory.

        Raises:
            ValueError: If the URI is malformed or download fails.
        """
        git_location = self.parse_github_uri(source_uri)
        source_path = git_location.path.strip("/")
        ref = git_location.branch or "HEAD"

        cache_root = cache_path.expanduser().resolve()
        cache_root.mkdir(parents=True, exist_ok=True)
        inc_part = ",".join(sorted(include_directories)) if include_directories else ""
        exc_part = ",".join(sorted(exclude_directories)) if exclude_directories else ""
        key = f"{git_location.owner}/{git_location.repository}:{ref}:{source_path}:inc={inc_part}:exc={exc_part}"
        cache_dir_name = (
            f"{git_location.owner}-{git_location.repository}-{sha256(key.encode('utf-8')).hexdigest()[:12]}"
        )
        target_dir = (cache_root / cache_dir_name).resolve()
        if not str(target_dir).startswith(str(cache_root)):
            raise ValueError(f"Path traversal detected in github:// URI: {source_uri}")

        # If the on-disk cache is fresh, skip the download.  Multiple
        # workers may check this concurrently — that is fine; the worst
        # case is a few redundant downloads whose atomic swaps are harmless.
        if cache_ttl_seconds > 0 and self._is_cache_fresh(target_dir, cache_ttl_seconds):
            logger.debug(
                "Cache for %s is fresh — skipping download",
                source_uri,
            )
            return target_dir.resolve()

        try:
            self._download_with_retry(
                git_location=git_location,
                source_path=source_path,
                github_token=github_token,
                target_dir=target_dir,
                include_directories=include_directories,
                exclude_directories=exclude_directories,
            )
            self._mark_cache_fresh(target_dir)
        except ValueError:
            # Download failed — fall back to stale cache if it exists.
            if target_dir.is_dir():
                logger.warning(
                    "Download failed for %s — serving stale cache from %s",
                    source_uri,
                    target_dir,
                )
            else:
                raise
        return target_dir.resolve()

    @staticmethod
    def _is_cache_fresh(target_dir: Path, ttl_seconds: int) -> bool:
        """Return True if the cache directory exists and was refreshed recently."""
        ts_file = target_dir.with_name(target_dir.name + ".ts")
        if not ts_file.exists() or not target_dir.is_dir():
            return False
        age = time.time() - ts_file.stat().st_mtime
        return age < ttl_seconds

    @staticmethod
    def _mark_cache_fresh(target_dir: Path) -> None:
        """Write a timestamp marker so other workers know the cache is fresh."""
        ts_file = target_dir.with_name(target_dir.name + ".ts")
        ts_file.write_text(str(time.time()))

    def _download_with_retry(
        self,
        *,
        git_location: GitLocation,
        source_path: str,
        github_token: str | None,
        target_dir: Path,
        include_directories: AbstractSet[str] | None = None,
        exclude_directories: AbstractSet[str] | None = None,
    ) -> None:
        """Try the download up to ``_MAX_RETRIES`` times with exponential backoff."""
        last_exc: Exception | None = None
        for attempt in range(self._MAX_RETRIES):
            try:
                self._fetch_to_directory(
                    git_location=git_location,
                    source_path=source_path,
                    github_token=github_token,
                    target_dir=target_dir,
                    include_directories=include_directories,
                    exclude_directories=exclude_directories,
                )
                return
            except PermanentDownloadError:
                raise
            except Exception as exc:  # noqa: BLE001 - retry loop must catch any failure to back off and retry
                last_exc = exc
                if attempt < self._MAX_RETRIES - 1:
                    delay = self._RETRY_BASE_DELAY * (2**attempt)
                    exc_type = type(exc).__name__
                    logger.warning(
                        "Download attempt %d/%d failed for %s/%s (retrying in %.1fs): [%s] %s",
                        attempt + 1,
                        self._MAX_RETRIES,
                        git_location.owner,
                        git_location.repository,
                        delay,
                        exc_type,
                        exc,
                    )
                    time.sleep(delay)
        source_uri = f"github://{git_location.owner}/{git_location.repository}/{source_path}"
        if git_location.branch:
            source_uri += f"?ref={git_location.branch}"
        token_status = "GITHUB_TOKEN is set" if github_token else "GITHUB_TOKEN is NOT set"
        exc_type = type(last_exc).__name__ if last_exc else "unknown"
        raise ValueError(
            f"Download failed after {self._MAX_RETRIES} attempts for {source_uri} "
            f"({token_status}): [{exc_type}] {last_exc}"
        ) from last_exc

    def _fetch_to_directory(
        self,
        *,
        git_location: GitLocation,
        source_path: str,
        github_token: str | None,
        target_dir: Path,
        include_directories: AbstractSet[str] | None = None,
        exclude_directories: AbstractSet[str] | None = None,
    ) -> None:
        """Download remote content into *target_dir* using atomic swap.

        Fetches the repository as one tarball request (BAI-2473) into a temporary file, extracts the selected
        files into a staging directory, then swaps it into place. If the download fails, the existing *target_dir*
        is left untouched so callers can fall back to stale-but-valid cached data.
        """
        # Unique per call, so concurrent downloads (threads or pods sharing a volume) never delete each other's work.
        staging_dir = Path(tempfile.mkdtemp(dir=target_dir.parent, prefix=target_dir.name + ".staging."))

        try:
            with tempfile.TemporaryDirectory(dir=staging_dir.parent, prefix=target_dir.name + ".archive.") as scratch:
                archive_path = Path(scratch) / "repository.tar.gz"
                self._tarball_client.download(
                    owner=git_location.owner,
                    repository=git_location.repository,
                    ref=git_location.branch,
                    github_token=github_token,
                    destination=archive_path,
                )
                self._extract_selected_files(
                    archive_path=archive_path,
                    source_path=source_path,
                    staging_dir=staging_dir,
                    include_directories=include_directories,
                    exclude_directories=exclude_directories,
                )
        except ValueError:
            shutil.rmtree(staging_dir, ignore_errors=True)
            raise
        except Exception as exc:
            shutil.rmtree(staging_dir, ignore_errors=True)
            source_uri = f"github://{git_location.owner}/{git_location.repository}/{source_path}"
            if git_location.branch:
                source_uri += f"?ref={git_location.branch}"
            exc_type = type(exc).__name__
            exc_detail = str(exc) or "(no message)"
            status_code = ""
            if hasattr(exc, "response") and hasattr(exc.response, "status_code"):
                status_code = f" [HTTP {exc.response.status_code}]"
            raise ValueError(
                f"Unable to download github:// directory into cache: {source_uri} — "
                f"{exc_type}{status_code}: {exc_detail}"
            ) from exc

        # Atomic swap: target → unique old name, staging → target. ``os.rename`` onto an existing directory fails, so a
        # concurrent swap that won the race never receives this staging directory nested inside it.
        old_dir = Path(tempfile.mkdtemp(dir=target_dir.parent, prefix=target_dir.name + ".old."))
        try:
            for attempt in range(self._SWAP_ATTEMPTS):
                try:
                    os.rename(target_dir, old_dir / f"previous-{attempt}")
                except FileNotFoundError:
                    pass  # no previous cache, or a concurrent swap already moved it
                try:
                    os.rename(staging_dir, target_dir)
                    return
                except OSError:
                    if target_dir.is_dir() and attempt == self._SWAP_ATTEMPTS - 1:
                        logger.debug("Another download swapped %s first; keeping its result", target_dir.name)
                        return
                    if attempt == self._SWAP_ATTEMPTS - 1:
                        raise
        finally:
            # Whatever happened, this call leaves neither its staging nor its old directory behind.
            shutil.rmtree(staging_dir, ignore_errors=True)
            shutil.rmtree(old_dir, ignore_errors=True)

    def _extract_selected_files(
        self,
        *,
        archive_path: Path,
        source_path: str,
        staging_dir: Path,
        include_directories: AbstractSet[str] | None,
        exclude_directories: AbstractSet[str] | None,
    ) -> None:
        """Extract the files the per-file download used to fetch, laid out the same way (see ``_destination_parts``).

        Only regular files (and symlinks, written as the content of their target) are written. Directories are created as needed, and
        devices, hard links and any entry whose path leaves the repository root are skipped, so a hostile archive cannot write outside *staging_dir*.
        """
        source_parts = tuple(part for part in source_path.split("/") if part)
        has_filters = bool(include_directories or exclude_directories)
        staging_root = staging_dir.resolve()
        total_bytes = 0
        source_path_found = not source_parts
        plugin_root_parts: tuple[str, ...] = ()
        if has_filters and not source_parts:
            with tarfile.open(archive_path, mode=_TAR_GZ_MODE) as manifest_archive:
                plugin_root_parts = self._read_plugin_root_from_archive(archive=manifest_archive)
        with tarfile.open(archive_path, mode=_TAR_GZ_MODE) as archive:
            for member in archive:
                repository_parts = self._repository_relative_parts(name=member.name)
                if repository_parts is None or not (member.isfile() or member.issym()):
                    continue
                under_source = bool(source_parts) and repository_parts[: len(source_parts)] == source_parts
                destination_parts = self._destination_parts(
                    repository_parts=repository_parts,
                    source_parts=source_parts,
                    plugin_root_parts=plugin_root_parts,
                    include_directories=include_directories,
                    exclude_directories=exclude_directories,
                )
                if destination_parts is None:
                    # Filtered out, but it proves *source_path* exists.
                    source_path_found = source_path_found or under_source
                    continue
                destination = staging_root.joinpath(*destination_parts).resolve()
                if staging_root not in destination.parents:
                    logger.warning("Skipping archive entry outside the target directory")
                    continue
                source_file = self._open_member(archive=archive, member=member)
                if source_file is None:
                    logger.warning("Skipping an archive symlink that does not resolve to a file in the repository")
                    continue
                source_path_found = source_path_found or under_source
                destination.parent.mkdir(parents=True, exist_ok=True)
                with source_file, destination.open("wb") as out:
                    total_bytes += self._copy_bounded(
                        source=source_file, target=out, remaining=self._MAX_EXTRACTED_BYTES - total_bytes
                    )
        if not source_path_found:
            raise PermanentDownloadError(f"Path '{source_path}' was not found in the repository")

    @staticmethod
    def _open_member(*, archive: tarfile.TarFile, member: tarfile.TarInfo) -> IO[bytes] | None:
        """Content of a file entry. A symlink yields the content of the file it points at, as the per-file download did.

        The per-file download followed a symlink and wrote the target's content as a regular file. Resolving the
        target inside the archive gives the same output and never creates a link on disk. A link that leaves the
        repository, points at nothing, or chains more than ``_MAX_SYMLINK_DEPTH`` links is skipped.
        """
        current = member
        for _ in range(GithubDirectoryDownloader._MAX_SYMLINK_DEPTH + 1):
            if not current.issym():
                return archive.extractfile(current) if current.isfile() else None
            root, _, relative = current.name.partition("/")
            target = posixpath.normpath(posixpath.join(posixpath.dirname(relative), current.linkname))
            if target.startswith(("..", "/")):
                return None
            try:
                current = archive.getmember(f"{root}/{target}")
            except KeyError:
                return None
        return None

    @staticmethod
    def _repository_relative_parts(*, name: str) -> tuple[str, ...] | None:
        """Path parts below the archive's single top-level directory, or ``None`` for an unsafe or root-level entry."""
        pure = PurePosixPath(name)
        if pure.is_absolute() or any(part in {"", ".", ".."} for part in pure.parts):
            return None
        parts = pure.parts[1:]
        return parts or None

    @staticmethod
    def _copy_bounded(*, source: IO[bytes], target: IO[bytes], remaining: int) -> int:
        """Copy *source* to *target*, failing once more than *remaining* bytes would be written."""
        copied = 0
        while chunk := source.read(_COPY_CHUNK_SIZE_BYTES):
            if copied == 0 and len(chunk) < _LFS_POINTER_MAX_BYTES and chunk.startswith(_LFS_POINTER_PREFIX):
                # git archive keeps LFS pointers unless the repo enables "Include Git LFS objects in archives".
                raise PermanentDownloadError(
                    "The repository archive contains a Git LFS pointer instead of file content; "
                    "enable 'Include Git LFS objects in archives' for the repository"
                )
            copied += len(chunk)
            if copied > remaining:
                raise PermanentDownloadError("Extracted repository content is larger than the allowed size")
            target.write(chunk)
        return copied

    @staticmethod
    def _read_plugin_root_from_archive(*, archive: tarfile.TarFile) -> tuple[str, ...]:
        """Read ``pluginRoot`` from ``.claude-plugin/marketplace.json``; empty when it is absent or unreadable."""
        for member in archive:
            repository_parts = GithubDirectoryDownloader._repository_relative_parts(name=member.name)
            if repository_parts != _MANIFEST_PARTS or not member.isfile():
                continue
            try:
                manifest_file = archive.extractfile(member)
                manifest_bytes = manifest_file.read(_MAX_MANIFEST_BYTES + 1) if manifest_file is not None else b""
                if len(manifest_bytes) > _MAX_MANIFEST_BYTES:
                    logger.warning("marketplace.json is larger than %d bytes; ignoring it", _MAX_MANIFEST_BYTES)
                    break
                manifest = json.loads(manifest_bytes) if manifest_bytes else None
                if not isinstance(manifest, dict):
                    logger.warning("marketplace.json is not a JSON object; include/exclude filters are not applied")
                    return ()
                metadata = manifest.get("metadata") or {}
                raw_root = metadata.get("pluginRoot", "")
                if raw_root and isinstance(raw_root, str):
                    root = raw_root.removeprefix("./").strip("/")
                    plugin_root_parts = tuple(part for part in root.split("/") if part)
                    if any(part in {".", ".."} for part in plugin_root_parts):
                        logger.warning(
                            "marketplace.json pluginRoot has a dot segment; include/exclude filters are not applied"
                        )
                        return ()
                    if plugin_root_parts:
                        logger.info(
                            "Discovered pluginRoot='%s' from marketplace.json — applying filters to that directory",
                            root,
                        )
                    return plugin_root_parts
            except (ValueError, AttributeError, tarfile.TarError):
                break
            return ()
        logger.warning(
            "Could not read .claude-plugin/marketplace.json from remote — include/exclude filters "
            "will not be applied at download time (full repo will be fetched)"
        )
        return ()

    @staticmethod
    def _destination_parts(
        *,
        repository_parts: tuple[str, ...],
        source_parts: tuple[str, ...],
        plugin_root_parts: tuple[str, ...],
        include_directories: AbstractSet[str] | None,
        exclude_directories: AbstractSet[str] | None,
    ) -> tuple[str, ...] | None:
        """Where a repository file lands under the staging directory, or ``None`` when it is not downloaded.

        Reproduces the layout the per-file download produced:

        * a ``source_path`` without filters keeps the last component of ``source_path`` (``a/b/c.md`` with
          ``source_path='a/b'`` lands at ``b/c.md``);
        * a ``source_path`` with filters lands the items directly under it at the top level of the staging directory,
          and the include/exclude names are matched (case-insensitive) against those items;
        * the repository root skips top-level ``.git`` and ``.github``;
        * with filters and a ``pluginRoot``, only the plugin directories below it are filtered, and everything under
          the ``pluginRoot`` top-level directory outside it is dropped, as the per-file download did.
        """
        normalized_include = {name.lower() for name in include_directories} if include_directories else None
        normalized_exclude = {name.lower() for name in exclude_directories} if exclude_directories else set()
        has_filters = normalized_include is not None or bool(normalized_exclude)

        def _selected(item_name: str) -> bool:
            item_lower = item_name.lower()
            if normalized_include is not None and item_lower not in normalized_include:
                return False
            return item_lower not in normalized_exclude

        if source_parts:
            if repository_parts[: len(source_parts)] != source_parts:
                return None
            remainder = repository_parts[len(source_parts) :]
            if not remainder:
                # ``source_path`` names a single file.
                return (source_parts[-1],)
            if has_filters:
                return remainder if _selected(remainder[0]) else None
            return (source_parts[-1], *remainder)

        if repository_parts[0] in _ROOT_SKIPPED_NAMES:
            return None
        if not (has_filters and plugin_root_parts):
            return repository_parts
        if repository_parts[0] != plugin_root_parts[0]:
            return repository_parts
        if repository_parts[: len(plugin_root_parts)] != plugin_root_parts:
            return None
        below_root = repository_parts[len(plugin_root_parts) :]
        # Items directly in the plugin root (a plugin directory, or a file) are matched by name.
        return repository_parts if below_root and _selected(below_root[0]) else None

    @classmethod
    def parse_github_uri(cls, source_uri: str) -> GitLocation:
        """Parse a github:// URI into components.

        Raises:
            ValueError: If the URI is not a valid github:// URI.
        """
        parsed = urlsplit(source_uri)
        if parsed.scheme != "github":
            raise ValueError(f"URI must use the github:// scheme, e.g. {cls._github_uri_example}")
        if parsed.fragment:
            raise ValueError("github:// URI must not include a fragment")

        query_values = parse_qs(parsed.query, keep_blank_values=True)
        unsupported_query_params = set(query_values.keys()) - {"ref"}
        if unsupported_query_params:
            unsupported = ", ".join(sorted(unsupported_query_params))
            raise ValueError(f"github:// URI supports only '?ref=' query parameter; got: {unsupported}")

        ref_values = query_values.get("ref")
        if ref_values and len(ref_values) > 1:
            raise ValueError("github:// URI must include a single '?ref=' value")
        if ref_values is not None and not ref_values[0].strip():
            raise ValueError("github:// URI '?ref=' value must not be empty")
        branch_from_query = ref_values[0].strip() if ref_values else None

        owner = parsed.netloc.strip()
        path_parts = [part for part in parsed.path.split("/") if part]

        if ":" in owner:
            repository_without_ref, separator, branch = owner.partition("@")
            if ":" not in repository_without_ref:
                raise ValueError(f"github:// URI must include owner and repo, e.g. {cls._github_uri_example}")
            legacy_owner, repo = repository_without_ref.split(":", 1)
            if not legacy_owner or not repo:
                raise ValueError(f"github:// URI must include owner and repo, e.g. {cls._github_uri_example}")
            if branch_from_query is not None and separator and branch and branch_from_query != branch:
                raise ValueError("github:// URI ref mismatch between legacy '@branch' and '?ref='")
            owner = legacy_owner
            path_value = "/".join(path_parts)
            normalized_branch = (
                branch_from_query if branch_from_query is not None else (branch if separator and branch else None)
            )
        else:
            if not owner or not path_parts:
                raise ValueError(f"github:// URI must include owner and repo, e.g. {cls._github_uri_example}")
            repo = path_parts[0]
            path_value = "/".join(path_parts[1:])
            normalized_branch = branch_from_query

        if not owner or not repo:
            raise ValueError(f"github:// URI must include owner and repo, e.g. {cls._github_uri_example}")

        return GitLocation(
            repo_url=f"https://github.com/{owner}/{repo}.git",
            owner=owner,
            repository=repo,
            path=path_value,
            branch=normalized_branch,
        )
