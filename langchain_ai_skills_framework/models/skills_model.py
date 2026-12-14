from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal

from langchain_ai_skills_framework.models.plugin_mcp_config import PluginMcpServerEntry


@dataclass(frozen=True, slots=True)
class ManifestFileEntry:
    """One file's content-integrity record within a skill's manifest (SEP-2640)."""

    path: str
    digest: str
    size: int


@dataclass(frozen=True, slots=True)
class SkillSummary:
    """Lightweight metadata describing an Agent Skill."""

    name: str
    description: str
    plugin_name: str | None = None
    folder: str | None = None
    path: str = ""
    state: str = "published"
    source_path: Path | None = None
    license: str | None = None
    compatibility: str | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)
    allowed_tools: tuple[str, ...] = ()
    date_modified: datetime | None = None
    required_external_servers: tuple[str, ...] = ()
    """``.mcp.json`` server keys (``PluginMcpServerEntry.server_key``) this skill
    needs even though they're marked ``visibility="external"``. Empty (the
    default) means the skill needs no external server — every existing skill's
    current, unchanged behavior."""
    manifest: tuple[ManifestFileEntry, ...] | Literal["dynamic"] | None = None
    """Per-file SHA-256 digest + size manifest, computed at write time by
    ``MongoPluginSkillLoader``. ``None`` means not yet computed (e.g. content
    written before this field existed and not yet resaved/resynced).
    ``"dynamic"`` means the skill opted out of manifest computation.
    Script entries' ``path`` uses the script's stored stem name with no file
    extension (e.g. ``scripts/run`` for a script saved from ``run.py``) — do
    not assume ``scripts/<name>`` maps 1:1 to an on-disk filename."""
    digest: str | None = None
    """``sha256:<hex>`` digest of the SKILL.md content only, computed at write time. It does not cover references or
    scripts (see ``manifest`` for those), and it is the same for any author or tenant with identical content, so it is
    not a tenant-scoped identifier. A pure function of the content, so it is identical across pods and changes
    whenever SKILL.md is edited. ``None`` for skills with no stored digest
    (marketplace directory skills, or content written before the digest existed)."""
    frontmatter: Mapping[str, object] | None = None
    """The YAML mapping at the top of the stored SKILL.md content: original keys (``allowed-tools``, unknown extra
    keys) with JSON-native values (dates become ISO strings, sets become lists), and ``None`` when the document is
    too large or deeply nested (alias expansion guard), unlike ``metadata`` (a filtered, loader-augmented view) and
    ``allowed_tools`` (parsed). ``None`` means the content has no frontmatter, it is not valid YAML, or it is not a
    mapping, or the summary was built without the content (``MongoPluginSkillLoader.list_all_summaries_page`` reads
    no content, and marketplace directory skills do not populate it). Read it from ``SkillSnapshot`` /
    ``get_skill_details`` summaries."""
    tree_sha: str | None = None
    """Git tree SHA (40 hex characters) of this skill's whole directory, the value
    ``git rev-parse <commit>:plugins/<plugin>/skills/<skill>`` prints. It covers every file under the directory
    (SKILL.md, ``references/``, ``scripts/``) including file modes, so it changes when any of them changes, unlike
    ``digest`` (SKILL.md only). It identifies content only: it says nothing about which commit or branch it came from,
    and two skills with identical directory content share a value. File paths and contents are checked against the
    commit locally; file modes come from git and are not checked (the download does not keep them). ``None`` means
    unknown: the skill did not come from a GitHub marketplace, the value could not be computed or verified, or the
    document was stored before this field existed. ``None`` never means the skill is unversioned.

    On skills read from MongoDB the value is written by ``SkillSync`` only after the skill's SKILL.md, resources and
    scripts were all synced, and is cleared by any later write to them through this library version. It is also
    dropped on read when SKILL.md changed since it was written (``MongoPluginSkillDocument.tree_sha_digest``), which
    covers writers on an older version. An older writer's resource or script edit is not detected, so treat the value
    as current for resources and scripts only once every writer of the collection runs a version that clears it
    (``baileyai`` and ``baileyai-skills-service`` write the same collections).

    One narrow race remains: the stamp's compare-and-set covers SKILL.md only. If two pods sync different commits of
    the same skill at once, one pod can write a resource between the other's SKILL.md save and its stamp, so the stamp
    can describe a mixed directory. Do not rely on it while two pods may sync different revisions of one skill."""


@dataclass(frozen=True, slots=True)
class SkillDetails:
    """Full Agent Skill definition including resolved content."""

    summary: SkillSummary
    content: str
    source_path: Path | None = None

    @property
    def name(self) -> str:
        return self.summary.name

    @property
    def description(self) -> str:
        return self.summary.description


@dataclass(frozen=True, slots=True)
class SkillSnapshot:
    """Immutable, already-filtered view of skills used by public loader calls."""

    details_by_name: Mapping[str, SkillDetails]
    ordered_summaries: tuple[SkillSummary, ...]
    mcp_servers: tuple[PluginMcpServerEntry, ...] = ()


@dataclass(frozen=True, slots=True)
class AllAuthorsSkillSnapshot:
    """Immutable view of every author's skills, keyed by ``(author, plugin_name, skill_name)``.

    ``SkillSnapshot.details_by_name`` is keyed by name alone, so same-named skills from
    different authors would collapse. This view keeps them apart.
    """

    details_by_key: Mapping[tuple[str, str, str], SkillDetails]
    ordered_summaries: tuple[SkillSummary, ...]


@dataclass(frozen=True, slots=True)
class AllAuthorsSummaryPage:
    """One page of every author's skill summaries, in stable ``(plugin_name, skill_name, author)`` order.

    Summaries carry no ``manifest`` (``None``): resource and script documents are not read to build a listing page.
    ``next_cursor`` is opaque; pass it back unchanged to fetch the following page. ``None`` means this is the last page.
    """

    summaries: tuple[SkillSummary, ...]
    next_cursor: str | None = None
