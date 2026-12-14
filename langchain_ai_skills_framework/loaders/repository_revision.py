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
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Protocol

logger = logging.getLogger(__name__)

# Directories that tools create next to skill files after download (for example when a skill script runs).
# They are not part of the repository, so they must not make a directory look modified.
_IGNORED_DIRECTORY_NAMES = frozenset({"__pycache__"})


@dataclass(frozen=True, slots=True)
class RepositoryRevision:
    """Immutable git object ids for one resolved commit.

    ``directory_tree_shas`` maps a repository-relative directory path (``plugins/p/skills/s``) to its git tree SHA.
    ``file_blob_shas`` maps a repository-relative file path to its git blob SHA.
    """

    commit_sha: str
    directory_tree_shas: Mapping[str, str]
    file_blob_shas: Mapping[str, str]

    @classmethod
    def of(
        cls,
        *,
        commit_sha: str,
        directory_tree_shas: Mapping[str, str],
        file_blob_shas: Mapping[str, str],
    ) -> RepositoryRevision:
        """Build a revision whose mappings are read-only copies."""
        return cls(
            commit_sha=commit_sha,
            directory_tree_shas=MappingProxyType(dict(directory_tree_shas)),
            file_blob_shas=MappingProxyType(dict(file_blob_shas)),
        )

    def verified_tree_sha(self, *, repo_directory: str, local_directory: Path) -> str | None:
        """Return the tree SHA of ``repo_directory`` if ``local_directory`` holds exactly that revision's files.

        The check compares the set of file paths and each file's git blob SHA. File modes cannot be checked because
        the download does not keep them; the tree SHA itself comes from git, so it still includes them. Returns
        ``None`` (unknown) when the directory is not a tree in this revision or any file differs, is missing, or is
        extra. Never raises for filesystem problems.
        """
        repo_directory = repo_directory.strip("/")
        tree_sha = self.directory_tree_shas.get(repo_directory)
        if tree_sha is None:
            return None
        prefix = f"{repo_directory}/"
        expected = {path[len(prefix) :]: sha for path, sha in self.file_blob_shas.items() if path.startswith(prefix)}
        try:
            actual = _local_blob_shas(root=local_directory)
        except OSError:
            logger.warning("Could not read skill directory to verify its git tree SHA: %s", local_directory.name)
            return None
        return tree_sha if actual == expected else None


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
    return hashlib.sha1(header + content, usedforsecurity=False).hexdigest()  # noqa: S324 - git object id, not security


def _local_blob_shas(*, root: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for current, directory_names, file_names in os.walk(root):
        directory_names[:] = [name for name in directory_names if name not in _IGNORED_DIRECTORY_NAMES]
        for file_name in file_names:
            path = Path(current) / file_name
            relative = PurePosixPath(*path.relative_to(root).parts).as_posix()
            result[relative] = git_blob_sha(content=path.read_bytes())
    return result
