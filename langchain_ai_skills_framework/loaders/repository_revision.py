"""Git object ids of one repository revision, and the check that a downloaded skill directory matches them.

``RepositoryRevisionSource`` is the port: given a repository and a ref, report the resolved commit and the git ids of
every directory (tree) and file (blob) in it. ``RepositoryRevision.verified_tree_sha`` then answers "what is the git
tree SHA of this skill directory?" but only when the files on disk are byte-identical to that revision, so the value
always describes the content that is actually served.
"""

from __future__ import annotations

import hashlib
import logging
import os
from bisect import bisect_left
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Protocol

logger = logging.getLogger(__name__)

# Directories that tools create next to skill files after download (for example when a skill script runs).
# They are not part of the repository, so they must not make a directory look modified.
_IGNORED_DIRECTORY_NAMES = frozenset({"__pycache__"})


_HASH_CHUNK_BYTES = 1024 * 1024


@dataclass(frozen=True, slots=True)
class RepositoryRevision:
    """Immutable git object ids for one resolved commit.

    ``directory_tree_shas`` maps a repository-relative directory path (``plugins/p/skills/s``) to its git tree SHA.
    ``file_blob_shas`` maps a repository-relative file path to its git blob SHA. ``submodule_paths`` lists gitlink
    entries, whose content is not in the repository and so can never be checked against a download. The constructor
    copies and freezes the mappings, so a revision stays immutable even when callers pass plain dicts.
    """

    commit_sha: str
    directory_tree_shas: Mapping[str, str]
    file_blob_shas: Mapping[str, str]
    submodule_paths: Collection[str] = ()
    # Sorted file paths, so one directory's files are found by binary search instead of scanning the whole tree.
    _sorted_file_paths: tuple[str, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "directory_tree_shas", MappingProxyType(dict(self.directory_tree_shas)))
        object.__setattr__(self, "file_blob_shas", MappingProxyType(dict(self.file_blob_shas)))
        object.__setattr__(self, "submodule_paths", frozenset(self.submodule_paths))
        object.__setattr__(self, "_sorted_file_paths", tuple(sorted(self.file_blob_shas)))

    @classmethod
    def of(
        cls,
        *,
        commit_sha: str,
        directory_tree_shas: Mapping[str, str],
        file_blob_shas: Mapping[str, str],
        submodule_paths: Collection[str] = (),
    ) -> RepositoryRevision:
        """Keyword-only convenience constructor."""
        return cls(
            commit_sha=commit_sha,
            directory_tree_shas=directory_tree_shas,
            file_blob_shas=file_blob_shas,
            submodule_paths=submodule_paths,
        )

    def verified_tree_sha(self, *, repo_directory: str, local_directory: Path) -> str | None:
        """Return the tree SHA of ``repo_directory`` if ``local_directory`` holds exactly that revision's files.

        The check compares the set of file paths and each file's git blob SHA. File modes cannot be checked because
        the download does not keep them; the tree SHA itself comes from git, so it still includes them. Returns
        ``None`` (unknown) when the directory is not a tree in this revision, holds a submodule, or any file differs,
        is missing, or is extra. Never raises for filesystem problems. The reason for an unknown result is logged at
        DEBUG, naming the repository directory only.
        """
        repo_directory = repo_directory.strip("/")
        tree_sha = self.directory_tree_shas.get(repo_directory)
        if tree_sha is None:
            logger.debug("Tree SHA unknown for %s: directory is not in the repository revision", repo_directory)
            return None
        prefix = f"{repo_directory}/"
        if any(path.startswith(prefix) for path in self.submodule_paths):
            logger.debug("Tree SHA unknown for %s: directory contains a submodule", repo_directory)
            return None
        expected = self._blob_shas_under(prefix=prefix)
        try:
            actual = _local_blob_shas(root=local_directory)
        except OSError:
            logger.warning("Could not read skill directory to verify its git tree SHA: %s", local_directory.name)
            return None
        if actual != expected:
            logger.debug(
                "Tree SHA unknown for %s: downloaded files differ from the repository revision", repo_directory
            )
            return None
        return tree_sha

    def _blob_shas_under(self, *, prefix: str) -> dict[str, str]:
        result: dict[str, str] = {}
        index = bisect_left(self._sorted_file_paths, prefix)
        while index < len(self._sorted_file_paths) and self._sorted_file_paths[index].startswith(prefix):
            path = self._sorted_file_paths[index]
            result[path[len(prefix) :]] = self.file_blob_shas[path]
            index += 1
        return result


class RepositoryRevisionSource(Protocol):
    """Resolves a repository ref to a ``RepositoryRevision``. Implementations must not raise for lookup failures."""

    def fetch(
        self,
        *,
        owner: str,
        repository: str,
        ref: str | None,
        token: str | None,
    ) -> RepositoryRevision | None:
        """Return the revision ``ref`` points to now, or ``None`` when it cannot be determined.

        ``ref`` is a branch, tag or commit; ``None`` means the repository's default branch.
        """
        ...


def git_blob_sha(*, content: bytes) -> str:
    """Return the git blob SHA-1 of ``content`` (what ``git hash-object`` prints)."""
    header = b"blob %d\0" % len(content)
    return hashlib.sha1(header + content, usedforsecurity=False).hexdigest()


def git_blob_sha_of_file(*, path: Path) -> str:
    """Return the git blob SHA-1 of a file, reading it in chunks so large files are never held in memory.

    Raises ``OSError`` when the file changes size while it is being read, since the digest would then describe
    neither version.
    """
    size = path.stat().st_size
    digest = hashlib.sha1(b"blob %d\0" % size, usedforsecurity=False)
    read = 0
    with path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK_BYTES):
            read += len(chunk)
            digest.update(chunk)
    if read != size:
        raise OSError(f"file changed while hashing: {path.name}")
    return digest.hexdigest()


def _local_blob_shas(*, root: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for current, directory_names, file_names in os.walk(root):
        directory_names[:] = [name for name in directory_names if name not in _IGNORED_DIRECTORY_NAMES]
        for file_name in file_names:
            path = Path(current) / file_name
            if path.is_symlink():
                # A download never creates links. Leaving it out makes the directory differ from the revision, so a
                # link (which could point outside the skill directory) can never be hashed into a stamp.
                continue
            relative = PurePosixPath(*path.relative_to(root).parts).as_posix()
            result[relative] = git_blob_sha_of_file(path=path)
    return result
