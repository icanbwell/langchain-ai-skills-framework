"""MongoDB document models for plugin-scoped skills, resources, and scripts.

Each document carries a ``path`` field following the **Materialized Paths**
tree-structure pattern (see
https://www.mongodb.com/docs/manual/applications/data-models-tree-structures/).
The path mirrors the on-disk plugin layout from the Claude Code plugins
specification, enabling tree-style queries such as "all files in a plugin"
or "all resources for a skill".
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field

# ---------------------------------------------------------------------------
# Path builders — Materialized Paths pattern
# ---------------------------------------------------------------------------


def _normalize_folder(folder: str | None) -> str | None:
    """Coerce empty-string folder to None for consistent truthiness checks."""
    if folder is None:
        return None
    stripped = folder.strip()
    return stripped if stripped else None


def _skill_base_path(*, plugin_name: str, skill_name: str, folder: str | None = None) -> str:
    """Return the base path prefix for a skill: ``plugin/skills/[folder/]name``."""
    folder = _normalize_folder(folder)
    if folder is not None:
        return f"{plugin_name}/skills/{folder}/{skill_name}"
    return f"{plugin_name}/skills/{skill_name}"


def normalize_folder(folder: str | None) -> str | None:
    """Public alias for folder normalization (coerces '' to None)."""
    return _normalize_folder(folder)


def build_skill_path(*, plugin_name: str, skill_name: str, folder: str | None = None) -> str:
    """Return the canonical path for a skill's ``SKILL.md``."""
    return f"{_skill_base_path(plugin_name=plugin_name, skill_name=skill_name, folder=folder)}/SKILL.md"


def build_resource_path(*, plugin_name: str, skill_name: str, resource_name: str, folder: str | None = None) -> str:
    """Return the canonical path for a skill resource file.

    Resources live under a ``references/`` subdirectory of the skill, mirroring
    the on-disk marketplace layout so this stored path can be used verbatim
    (after prefixing ``plugins/``) when publishing.
    """
    return (
        f"{_skill_base_path(plugin_name=plugin_name, skill_name=skill_name, folder=folder)}/references/{resource_name}"
    )


def build_script_path(*, plugin_name: str, skill_name: str, script_name: str, folder: str | None = None) -> str:
    """Return the canonical path for a skill script file."""
    return f"{_skill_base_path(plugin_name=plugin_name, skill_name=skill_name, folder=folder)}/scripts/{script_name}"


# ---------------------------------------------------------------------------
# Skill document
# ---------------------------------------------------------------------------


class MongoPluginSkillDocument(BaseModel):
    """A skill stored in the ``plugin_skills`` collection."""

    model_config = ConfigDict(extra="ignore")

    SCHEMA_VERSION: ClassVar[int] = 4

    plugin_name: str = Field(description="Plugin that owns this skill")
    skill_name: str = Field(description="Normalized name of the skill")
    folder: str | None = Field(default=None, description="Optional subfolder path within the plugin")
    path: str = Field(default="", description="Materialized path: plugin/skills/name/SKILL.md")
    description: str = Field(default="", description="Short description of what the skill does")
    content: str = Field(default="", description="Full skill content (SKILL.md body)")
    allowed_tools: tuple[str, ...] = Field(
        default=(),
        description="Tool names this skill is allowed to use",
    )
    required_external_servers: tuple[str, ...] = Field(
        default=(),
        description="mcpServers keys from .mcp.json that this skill needs even though they're external",
    )
    digest: str | None = Field(default=None, description="sha256:<hex> digest of `content`, computed at write time")
    size: int | None = Field(default=None, description="Byte size of `content` (UTF-8 encoded), computed at write time")
    tree_sha: str | None = Field(
        default=None,
        description="Git tree SHA of the skill directory the stored files were synced from. Read it through "
        "``current_tree_sha``, which also checks ``tree_sha_digest``. See ``SkillSummary.tree_sha`` for what it covers",
    )
    tree_sha_digest: str | None = Field(
        default=None,
        description="The ``digest`` that was stored when ``tree_sha`` was written; a different current digest means "
        "SKILL.md changed since, for example through a writer on an older library version",
    )
    is_dynamic: bool = Field(
        default=False,
        description="When True, this skill opts out of manifest computation (SEP-2640 dynamic-content escape hatch)",
    )
    metadata: dict[str, Any] | None = Field(
        default=None,
        description="Arbitrary metadata from the skill frontmatter",
    )
    author: str = Field(description="'system' for marketplace-synced, actual user id for user-saved")
    state: str = Field(default="draft", description="Skill lifecycle state: draft, staging, in_review, or published")
    published_date: datetime | None = Field(
        default=None,
        description="When the skill was last published (or unpublished)",
    )
    published_branch: str | None = Field(
        default=None,
        description="Git branch used for the marketplace publish PR",
    )
    modified_by: str = Field(default="", description="ID of the user who last modified this skill")
    date_created: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
        description="When the skill was first saved",
    )
    date_modified: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
        description="When the skill was last updated",
    )

    @property
    def current_tree_sha(self) -> str | None:
        """``tree_sha`` if SKILL.md is unchanged since it was written, else ``None`` (unknown)."""
        if self.tree_sha is not None and self.tree_sha_digest is not None and self.tree_sha_digest == self.digest:
            return self.tree_sha
        return None

    def to_mongo_dict(self) -> dict[str, Any]:
        data = self.model_dump()
        data["allowed_tools"] = list(self.allowed_tools)
        data["required_external_servers"] = list(self.required_external_servers)
        return data

    @classmethod
    def from_mongo_dict(cls, data: Mapping[str, Any]) -> MongoPluginSkillDocument:
        normalized = dict(data)
        if "author" not in normalized and "user_id" in normalized:
            normalized["author"] = normalized.pop("user_id")
        if "state" not in normalized:
            if normalized.get("published") or normalized.get("shared"):
                normalized["state"] = "published"
            else:
                normalized["state"] = "draft"
        return cls.model_validate(normalized)


# ---------------------------------------------------------------------------
# Resource document
# ---------------------------------------------------------------------------


class MongoPluginResourceDocument(BaseModel):
    """A resource file stored in the ``plugin_references`` collection."""

    model_config = ConfigDict(extra="ignore")

    plugin_name: str = Field(description="Plugin that owns this resource")
    skill_name: str = Field(description="Normalized name of the parent skill")
    resource_name: str = Field(description="Name of the resource file")
    path: str = Field(default="", description="Materialized path: plugin/skills/[folder/]name/references/resource")
    content: str = Field(default="", description="Content of the resource file")
    digest: str | None = Field(default=None, description="sha256:<hex> digest of `content`, computed at write time")
    size: int | None = Field(default=None, description="Byte size of `content` (UTF-8 encoded), computed at write time")
    author: str = Field(description="'system' for marketplace-synced, actual user id for user-saved")
    modified_by: str = Field(default="", description="ID of the user who last modified this resource")
    date_created: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
        description="When the resource was first saved",
    )
    date_modified: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
        description="When the resource was last updated",
    )

    def to_mongo_dict(self) -> dict[str, Any]:
        return self.model_dump()

    @classmethod
    def from_mongo_dict(cls, data: Mapping[str, Any]) -> MongoPluginResourceDocument:
        normalized = dict(data)
        if "author" not in normalized and "user_id" in normalized:
            normalized["author"] = normalized.pop("user_id")
        return cls.model_validate(normalized)


# ---------------------------------------------------------------------------
# Script document
# ---------------------------------------------------------------------------


class MongoPluginScriptDocument(BaseModel):
    """An executable script stored in the ``plugin_scripts`` collection."""

    model_config = ConfigDict(extra="ignore")

    plugin_name: str = Field(description="Plugin that owns this script")
    skill_name: str = Field(description="Normalized name of the parent skill")
    script_name: str = Field(description="Name of the script file")
    path: str = Field(default="", description="Materialized path: plugin/skills/name/scripts/script")
    content: str = Field(default="", description="Content of the script file")
    digest: str | None = Field(default=None, description="sha256:<hex> digest of `content`, computed at write time")
    size: int | None = Field(default=None, description="Byte size of `content` (UTF-8 encoded), computed at write time")
    author: str = Field(description="'system' for marketplace-synced, actual user id for user-saved")
    modified_by: str = Field(default="", description="ID of the user who last modified this script")
    date_created: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
        description="When the script was first saved",
    )
    date_modified: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
        description="When the script was last updated",
    )

    def to_mongo_dict(self) -> dict[str, Any]:
        return self.model_dump()

    @classmethod
    def from_mongo_dict(cls, data: Mapping[str, Any]) -> MongoPluginScriptDocument:
        normalized = dict(data)
        if "author" not in normalized and "user_id" in normalized:
            normalized["author"] = normalized.pop("user_id")
        return cls.model_validate(normalized)


# ---------------------------------------------------------------------------
# Usage document (unchanged structure, kept for continuity)
# ---------------------------------------------------------------------------


class MongoPluginDefinitionDocument(BaseModel):
    """A plugin definition stored in the ``plugins`` collection.

    Captures the plugin manifest metadata, skill list, and MCP server
    configuration so the gateway has a queryable catalog of available plugins.
    """

    model_config = ConfigDict(extra="ignore")

    plugin_name: str = Field(description="Canonical plugin name (directory name)")
    description: str = Field(default="", description="Human-readable description")
    skills: list[str] = Field(default_factory=list, description="Skill names provided by this plugin")
    mcp_servers: list[dict[str, Any]] = Field(
        default_factory=list,
        description="MCP server configurations from the plugin's .mcp.json",
    )
    mcp_servers_skipped: list[dict[str, Any]] = Field(
        default_factory=list,
        description=(
            "MCP servers declared in .mcp.json but dropped for referencing an "
            "unset ${ENV_VAR} in url/headers (BAI-859) -- see each entry's "
            "server_key/missing_env_vars. Persisted so a misconfiguration "
            "that silently shrinks the tool catalog is queryable here, not "
            "only visible via logs."
        ),
    )
    date_created: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
        description="When the plugin was first registered",
    )
    date_modified: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
        description="When the plugin was last updated",
    )

    def to_mongo_dict(self) -> dict[str, Any]:
        return self.model_dump()

    @classmethod
    def from_mongo_dict(cls, data: Mapping[str, Any]) -> MongoPluginDefinitionDocument:
        plugin_name = data.get("plugin_name") or data.get("name", "")
        if not plugin_name:
            raise KeyError("plugin_name")
        normalized = dict(data)
        normalized["plugin_name"] = plugin_name
        return cls.model_validate(normalized)


class MongoPluginSkillUsageDocument(BaseModel):
    """A single usage event for a skill within a plugin."""

    model_config = ConfigDict(extra="ignore")

    plugin_name: str = Field(description="Plugin containing the skill")
    skill_name: str = Field(description="Name of the skill that was used")
    author: str = Field(description="ID of the user who used the skill")
    date_used: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
        description="When the skill was used",
    )

    def to_mongo_dict(self) -> dict[str, Any]:
        return self.model_dump()

    @classmethod
    def from_mongo_dict(cls, data: Mapping[str, Any]) -> MongoPluginSkillUsageDocument:
        normalized = dict(data)
        if "author" not in normalized and "user_id" in normalized:
            normalized["author"] = normalized.pop("user_id")
        return cls.model_validate(normalized)
