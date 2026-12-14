"""Serialization helpers for SkillSnapshot to/from dict.

Handles non-JSON-native types:
- ``Path`` ↔ ``str``
- ``tuple`` ↔ ``list``
- ``MappingProxyType`` ↔ ``dict``
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

from langchain_ai_skills_framework.models.plugin_definition import PluginDefinition
from langchain_ai_skills_framework.models.plugin_mcp_config import (
    PluginMcpServerEntry,
    SkippedMcpServer,
    coerce_mcp_visibility,
)
from langchain_ai_skills_framework.models.skills_model import (
    ManifestFileEntry,
    SkillDetails,
    SkillSnapshot,
    SkillSummary,
)


def serialize_snapshot(*, snapshot: SkillSnapshot) -> dict[str, Any]:
    """Convert a SkillSnapshot to a JSON-serializable dict."""
    return {
        "details_by_name": {
            name: _serialize_details(details=details) for name, details in snapshot.details_by_name.items()
        },
        "ordered_summaries": [_serialize_summary(summary=s) for s in snapshot.ordered_summaries],
        "mcp_servers": [_serialize_mcp_entry(entry=e) for e in snapshot.mcp_servers],
    }


def deserialize_snapshot(*, data: dict[str, Any]) -> SkillSnapshot:
    """Reconstruct a SkillSnapshot from a serialized dict."""
    details_by_name: dict[str, SkillDetails] = {
        name: _deserialize_details(data=d) for name, d in data.get("details_by_name", {}).items()
    }
    ordered_summaries = tuple(_deserialize_summary(data=s) for s in data.get("ordered_summaries", []))
    mcp_servers = tuple(_deserialize_mcp_entry(data=e) for e in data.get("mcp_servers", []))
    return SkillSnapshot(
        details_by_name=MappingProxyType(details_by_name),
        ordered_summaries=ordered_summaries,
        mcp_servers=mcp_servers,
    )


# --- Private helpers --------------------------------------------------------


def _serialize_summary(*, summary: SkillSummary) -> dict[str, Any]:
    return {
        "name": summary.name,
        "description": summary.description,
        "plugin_name": summary.plugin_name,
        "source_path": str(summary.source_path) if summary.source_path else None,
        "license": summary.license,
        "compatibility": summary.compatibility,
        "metadata": dict(summary.metadata),
        "allowed_tools": list(summary.allowed_tools),
        "required_external_servers": list(summary.required_external_servers),
        "manifest": _serialize_manifest(manifest=summary.manifest),
        "digest": summary.digest,
        "tree_sha": summary.tree_sha,
        "frontmatter": _serialize_frontmatter(frontmatter=summary.frontmatter),
    }


_FRONTMATTER_MAX_NODES = 10_000
_FRONTMATTER_MAX_DEPTH = 32


def json_safe_frontmatter(*, frontmatter: Mapping[object, object]) -> dict[str, Any] | None:
    """Copy parsed YAML into JSON-native values, or ``None`` if it is too large or too deeply nested.

    YAML yields dates, sets and bytes, and aliases (``&a`` / ``*a``) share objects, so a small document can expand
    exponentially once walked; the node and depth caps drop such a document instead of expanding it.
    """
    budget = [_FRONTMATTER_MAX_NODES]

    def convert(value: object, depth: int) -> Any:
        budget[0] -= 1
        if budget[0] < 0 or depth > _FRONTMATTER_MAX_DEPTH:
            raise OverflowError("frontmatter too large or too deeply nested")
        if isinstance(value, Mapping):
            return {str(k): convert(v, depth + 1) for k, v in value.items()}
        if isinstance(value, list | tuple):
            return [convert(v, depth + 1) for v in value]
        if isinstance(value, set | frozenset):
            return sorted((convert(v, depth + 1) for v in value), key=str)
        if isinstance(value, float) and not math.isfinite(value):
            return str(value)
        if value is None or isinstance(value, str | int | float | bool):
            return value
        return value.isoformat() if hasattr(value, "isoformat") else str(value)

    try:
        return {str(k): convert(v, 1) for k, v in frontmatter.items()}
    except OverflowError:
        return None


def _serialize_frontmatter(*, frontmatter: Mapping[str, object] | None) -> dict[str, Any] | None:
    """YAML can yield non-JSON values (dates); ``default=str`` keeps the cached snapshot serializable."""
    if frontmatter is None:
        return None
    return json.loads(json.dumps(dict(frontmatter), default=str))  # type: ignore[no-any-return]


def _serialize_manifest(
    *, manifest: tuple[ManifestFileEntry, ...] | Literal["dynamic"] | None
) -> list[dict[str, Any]] | Literal["dynamic"] | None:
    if manifest is None or isinstance(manifest, str):
        return manifest
    return [{"path": entry.path, "digest": entry.digest, "size": entry.size} for entry in manifest]


def _deserialize_manifest(
    *, data: list[dict[str, Any]] | Literal["dynamic"] | None
) -> tuple[ManifestFileEntry, ...] | Literal["dynamic"] | None:
    if data is None or isinstance(data, str):
        return data
    return tuple(ManifestFileEntry(path=entry["path"], digest=entry["digest"], size=entry["size"]) for entry in data)


def _deserialize_summary(*, data: dict[str, Any]) -> SkillSummary:
    metadata_raw = data.get("metadata", {})
    metadata: Mapping[str, object] = metadata_raw if isinstance(metadata_raw, dict) else {}
    source_path_raw = data.get("source_path")
    frontmatter = data.get("frontmatter")
    return SkillSummary(
        name=data["name"],
        description=data["description"],
        plugin_name=data.get("plugin_name"),
        source_path=Path(source_path_raw) if source_path_raw else None,
        license=data.get("license"),
        compatibility=data.get("compatibility"),
        metadata=metadata,
        allowed_tools=tuple(data.get("allowed_tools", [])),
        required_external_servers=tuple(data.get("required_external_servers", [])),
        manifest=_deserialize_manifest(data=data.get("manifest")),
        digest=data.get("digest"),
        tree_sha=data.get("tree_sha"),
        frontmatter=frontmatter if isinstance(frontmatter, dict) else None,
    )


def _serialize_details(*, details: SkillDetails) -> dict[str, Any]:
    return {
        "summary": _serialize_summary(summary=details.summary),
        "content": details.content,
        "source_path": str(details.source_path) if details.source_path else None,
    }


def _deserialize_details(*, data: dict[str, Any]) -> SkillDetails:
    source_path_raw = data.get("source_path")
    return SkillDetails(
        summary=_deserialize_summary(data=data["summary"]),
        content=data["content"],
        source_path=Path(source_path_raw) if source_path_raw else None,
    )


def _serialize_mcp_entry(*, entry: PluginMcpServerEntry) -> dict[str, Any]:
    return {
        "server_key": entry.server_key,
        "plugin_name": entry.plugin_name,
        "plugin_root": str(entry.plugin_root),
        "url": entry.url,
        "command": entry.command,
        "args": list(entry.args),
        "env": dict(entry.env),
        "headers": dict(entry.headers),
        "description": entry.description,
        "display_name": entry.display_name,
        "auth": entry.auth,
        "oauth": entry.oauth,
        "visibility": entry.visibility,
    }


def _deserialize_mcp_entry(*, data: dict[str, Any]) -> PluginMcpServerEntry:
    return PluginMcpServerEntry(
        server_key=data["server_key"],
        plugin_name=data["plugin_name"],
        plugin_root=Path(data["plugin_root"]),
        url=data.get("url"),
        command=data.get("command"),
        args=tuple(data.get("args", [])),
        env=data.get("env", {}),
        headers=data.get("headers", {}),
        description=data.get("description"),
        display_name=data.get("display_name"),
        auth=data.get("auth"),
        oauth=data.get("oauth"),
        visibility=coerce_mcp_visibility(data.get("visibility")),
    )


# --- Plugin definition serialization ----------------------------------------


def serialize_skipped_mcp_server(*, skipped: SkippedMcpServer) -> dict[str, Any]:
    """Convert a SkippedMcpServer to a JSON-serializable dict.

    Public (no leading underscore) since SkillSync._sync_plugins also builds
    this exact shape for PluginSkillStore.save_plugin's mcp_servers_skipped
    param -- kept here as the single source of truth rather than duplicated.
    """
    return {
        "server_key": skipped.server_key,
        "plugin_name": skipped.plugin_name,
        "missing_env_vars": list(skipped.missing_env_vars),
    }


def _deserialize_skipped_mcp_server(*, data: dict[str, Any]) -> SkippedMcpServer:
    return SkippedMcpServer(
        server_key=data["server_key"],
        plugin_name=data["plugin_name"],
        missing_env_vars=tuple(data.get("missing_env_vars", [])),
    )


def serialize_plugin_definition(*, plugin: PluginDefinition) -> dict[str, Any]:
    """Convert a PluginDefinition to a JSON-serializable dict."""
    return {
        "name": plugin.name,
        "description": plugin.description,
        "skills": [_serialize_summary(summary=s) for s in plugin.skills],
        "mcp_servers": [_serialize_mcp_entry(entry=e) for e in plugin.mcp_servers],
        "skipped_mcp_servers": [serialize_skipped_mcp_server(skipped=s) for s in plugin.skipped_mcp_servers],
    }


def deserialize_plugin_definition(*, data: dict[str, Any]) -> PluginDefinition:
    """Reconstruct a PluginDefinition from a serialized dict."""
    return PluginDefinition(
        name=data["name"],
        description=data.get("description"),
        skills=tuple(_deserialize_summary(data=s) for s in data.get("skills", [])),
        mcp_servers=tuple(_deserialize_mcp_entry(data=e) for e in data.get("mcp_servers", [])),
        skipped_mcp_servers=tuple(_deserialize_skipped_mcp_server(data=s) for s in data.get("skipped_mcp_servers", [])),
    )
