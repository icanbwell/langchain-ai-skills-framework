from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

from langchain_ai_skills_framework.loaders.plugin_skill_store import PluginSkillStore, TreeShaSkillWriter
from langchain_ai_skills_framework.loaders.script_path_resolver import resolve_script_file_path
from langchain_ai_skills_framework.loaders.skill_loader_protocol import (
    SkillLoaderProtocol,
)
from langchain_ai_skills_framework.models.plugin_definition import PluginDefinition
from langchain_ai_skills_framework.models.skills_model import SkillSummary
from langchain_ai_skills_framework.utilities.logger.log_levels import SRC_LOG_LEVELS
from langchain_ai_skills_framework.utilities.snapshot_serializer import (
    serialize_skipped_mcp_server,
)

logger = logging.getLogger(__name__)
logger.setLevel(SRC_LOG_LEVELS["SKILLS"])

SYSTEM_USER_ID = "system"


def derive_folder_from_source_path(*, source_path: Path | None) -> str | None:
    """Extract the folder path between 'skills/' and the skill directory.

    Given: .../plugins/bailey/skills/preventative-task-force/uspstf-xxx/SKILL.md
    Returns: "preventative-task-force"

    Given: .../plugins/bailey/skills/sub1/sub2/skill-name/SKILL.md
    Returns: "sub1/sub2"

    Given: .../plugins/bailey/skills/skill-name/SKILL.md  (no subfolder)
    Returns: None
    """
    if source_path is None:
        return None
    parts = source_path.parts
    try:
        skills_idx = len(parts) - 1 - list(reversed(parts)).index("skills")
    except ValueError:
        return None
    folder_parts = parts[skills_idx + 1 : -2]
    if not folder_parts:
        return None
    return "/".join(folder_parts)


class SkillSync:
    """Syncs skills from a shared loader (GitHub/filesystem) into MongoDB.

    On each sync, skills, resources, and scripts from the shared loader
    are upserted into MongoDB under the system user — existing items are
    replaced with the latest marketplace content.
    """

    def __init__(
        self,
        *,
        shared_loader: SkillLoaderProtocol,
        user_store: PluginSkillStore,
    ) -> None:
        self._shared = shared_loader
        self._store = user_store

    async def sync(self) -> SyncResult:
        """Compare shared skills against MongoDB and insert any missing items.

        Returns a ``SyncResult`` summarizing what was added.
        """
        result = SyncResult()

        summaries: Sequence[SkillSummary] = self._shared.list_skill_summaries(allowed_skills=set())
        if not summaries:
            logger.info("SkillSync: no shared skills found; skipping skill sync.")
        else:
            logger.info("SkillSync: checking %d shared skills against MongoDB.", len(summaries))

            for summary in summaries:
                skill_name = summary.name
                plugin_name = summary.plugin_name
                if not plugin_name:
                    logger.warning("SkillSync: skill '%s' has no plugin_name; skipping.", skill_name)
                    continue
                try:
                    await self._sync_skill(skill_name=skill_name, plugin_name=plugin_name, result=result)
                except Exception:
                    logger.exception("SkillSync: failed to sync skill '%s'; skipping.", skill_name)
                    result.errors += 1

        # Sync plugin definitions regardless of whether skills were found —
        # plugins carry MCP server configs, descriptions, and other metadata.
        await self._sync_plugins(result=result)

        logger.info(
            "SkillSync: complete. plugins_synced=%d skills_synced=%d resources_synced=%d scripts_synced=%d errors=%d",
            result.plugins_synced,
            result.skills_added,
            result.resources_added,
            result.scripts_added,
            result.errors,
        )
        return result

    async def _sync_skill(self, *, skill_name: str, plugin_name: str, result: SyncResult) -> None:
        """Sync a single skill and its resources/scripts.

        Always upserts — replaces existing content with the latest from
        the marketplace so that updates to shared skills propagate on restart.
        """
        details = self._shared.get_skill_details(skill_name=skill_name, plugin_name=plugin_name)
        folder = derive_folder_from_source_path(source_path=details.source_path)
        saved = await self._store.save_skill(
            author=SYSTEM_USER_ID,
            plugin_name=plugin_name,
            skill_name=skill_name,
            content=details.content,
            modified_by=SYSTEM_USER_ID,
            folder=folder,
        )
        resources_before, scripts_before = result.resources_added, result.scripts_added
        await self._store.set_skill_state(
            author=SYSTEM_USER_ID, plugin_name=plugin_name, skill_name=skill_name, state="published"
        )
        result.skills_added += 1
        logger.debug("SkillSync: upserted skill '%s' from plugin '%s'.", skill_name, plugin_name)

        listings_complete = True

        # Sync resources
        try:
            resource_names = self._shared.list_skill_resource_names(skill_name=skill_name, plugin_name=plugin_name)
        except Exception:  # noqa: BLE001 - failing to list resources must not block the rest of sync
            logger.debug("SkillSync: could not list resources for skill '%s'.", skill_name)
            resource_names = []
            listings_complete = False

        for resource_name in resource_names:
            try:
                content = self._shared.read_skill_resource(
                    skill_name=skill_name, resource_name=resource_name, plugin_name=plugin_name
                )
                await self._store.save_resource(
                    author=SYSTEM_USER_ID,
                    plugin_name=plugin_name,
                    skill_name=skill_name,
                    resource_name=resource_name,
                    content=content,
                    modified_by=SYSTEM_USER_ID,
                )
                result.resources_added += 1
                logger.debug(
                    "SkillSync: upserted resource '%s' for skill '%s'.",
                    resource_name,
                    skill_name,
                )
            except Exception:
                logger.exception(
                    "SkillSync: failed to sync resource '%s' for skill '%s'.",
                    resource_name,
                    skill_name,
                )
                result.errors += 1

        # Sync scripts
        try:
            script_names = self._shared.list_skill_script_names(skill_name=skill_name, plugin_name=plugin_name)
        except Exception:  # noqa: BLE001 - failing to list scripts must not block the rest of sync
            logger.debug("SkillSync: could not list scripts for skill '%s'.", skill_name)
            script_names = []
            listings_complete = False

        for script_name in script_names:
            try:
                details = self._shared.get_skill_details(skill_name=skill_name, plugin_name=plugin_name)
                if details.source_path:
                    skill_dir = details.source_path.parent
                    script_path = resolve_script_file_path(skill_dir=skill_dir, script_name=script_name)
                    if script_path is not None:
                        content = script_path.read_text(encoding="utf-8")
                        await self._store.save_script(
                            author=SYSTEM_USER_ID,
                            plugin_name=plugin_name,
                            skill_name=skill_name,
                            script_name=script_name,
                            content=content,
                            modified_by=SYSTEM_USER_ID,
                        )
                        result.scripts_added += 1
                        logger.debug(
                            "SkillSync: upserted script '%s' for skill '%s'.",
                            script_name,
                            skill_name,
                        )
                    else:
                        logger.debug(
                            "SkillSync: script file for '%s' in skill '%s' not found on disk.",
                            script_name,
                            skill_name,
                        )
                else:
                    logger.debug(
                        "SkillSync: no source path for skill '%s'; cannot sync script '%s'.",
                        skill_name,
                        script_name,
                    )
            except Exception:
                logger.exception(
                    "SkillSync: failed to sync script '%s' for skill '%s'.",
                    script_name,
                    skill_name,
                )
                result.errors += 1

        # Every listed file must have been written by this sync: a failed save of an already stored file keeps its
        # name but leaves old content, which the name comparison in _stamp_tree_sha cannot see.
        all_files_written = result.resources_added - resources_before == len(
            resource_names
        ) and result.scripts_added - scripts_before == len(script_names)
        if listings_complete and all_files_written and saved.digest is not None:
            await self._stamp_tree_sha(
                plugin_name=plugin_name,
                skill_name=skill_name,
                tree_sha=details.summary.tree_sha,
                digest=saved.digest,
                resource_names=resource_names,
                script_names=script_names,
            )

    async def _stamp_tree_sha(
        self,
        *,
        plugin_name: str,
        skill_name: str,
        tree_sha: str | None,
        digest: str,
        resource_names: Sequence[str],
        script_names: Sequence[str],
    ) -> None:
        """Record the directory's tree SHA, but only when the stored copy has exactly the marketplace's files.

        Runs last because every SKILL.md, resource and script write clears the stamp. A resource or script that
        failed to sync, or one deleted upstream and still stored (sync only upserts), would make the stored copy
        differ from the directory the SHA describes, so the stamp stays unset (unknown) in that case.
        """
        store = self._store
        if tree_sha is None or not isinstance(store, TreeShaSkillWriter):
            return
        try:
            stored_resources = set(
                await store.list_resource_names(author=SYSTEM_USER_ID, plugin_name=plugin_name, skill_name=skill_name)
            )
            stored_scripts = set(
                await store.list_script_names(author=SYSTEM_USER_ID, plugin_name=plugin_name, skill_name=skill_name)
            )
            if stored_resources != set(resource_names) or stored_scripts != set(script_names):
                logger.info(
                    "SkillSync: stored files of skill '%s' differ from the marketplace; leaving its tree SHA unset.",
                    skill_name,
                )
                return
            stamped = await store.set_skill_tree_sha(
                author=SYSTEM_USER_ID, plugin_name=plugin_name, skill_name=skill_name, tree_sha=tree_sha, digest=digest
            )
            if not stamped:
                logger.info(
                    "SkillSync: skill '%s' changed before its tree SHA was recorded; leaving it unset.", skill_name
                )
        except Exception:
            logger.warning("SkillSync: could not record the tree SHA of skill '%s'.", skill_name, exc_info=True)

    async def _sync_plugins(self, *, result: SyncResult) -> None:
        """Write plugin definitions (name, description, skills, MCP config) to MongoDB."""
        try:
            plugin_defs: Sequence[PluginDefinition] = await self._shared.list_plugin_definitions()
        except Exception:
            logger.exception("SkillSync: could not list plugin definitions; skipping plugin sync.")
            return

        logger.info("SkillSync: found %d plugin definitions to sync.", len(plugin_defs))
        if not plugin_defs:
            return

        for plugin in plugin_defs:
            try:
                mcp_server_dicts: list[dict[str, object]] = []
                for mcp in plugin.mcp_servers:
                    mcp_dict: dict[str, object] = {
                        "server_key": mcp.server_key,
                        "plugin_name": mcp.plugin_name,
                    }
                    if mcp.url:
                        mcp_dict["url"] = mcp.url
                    if mcp.command:
                        mcp_dict["command"] = mcp.command
                    if mcp.args:
                        mcp_dict["args"] = list(mcp.args)
                    if mcp.env:
                        mcp_dict["env"] = dict(mcp.env)
                    if mcp.headers:
                        mcp_dict["headers"] = dict(mcp.headers)
                    if mcp.description:
                        mcp_dict["description"] = mcp.description
                    if mcp.display_name:
                        mcp_dict["display_name"] = mcp.display_name
                    if mcp.auth:
                        mcp_dict["auth"] = mcp.auth
                    if mcp.oauth:
                        mcp_dict["oauth"] = mcp.oauth
                    if mcp.visibility != "internal":
                        mcp_dict["visibility"] = mcp.visibility
                    mcp_server_dicts.append(mcp_dict)

                skipped_mcp_server_dicts: list[dict[str, object]] = [
                    serialize_skipped_mcp_server(skipped=skipped) for skipped in plugin.skipped_mcp_servers
                ]

                await self._store.save_plugin(
                    plugin_name=plugin.name,
                    description=plugin.description or "",
                    skills=[s.name for s in plugin.skills],
                    mcp_servers=mcp_server_dicts,
                    mcp_servers_skipped=skipped_mcp_server_dicts,
                )
                result.plugins_synced += 1
                result.mcp_servers_skipped += len(skipped_mcp_server_dicts)
                if skipped_mcp_server_dicts:
                    logger.error(
                        "SkillSync: synced plugin '%s' (skills=%d, mcp_servers=%d) -- "
                        "%d MCP server(s) skipped for unresolved ${ENV_VAR} references: %s",
                        plugin.name,
                        len(plugin.skills),
                        len(mcp_server_dicts),
                        len(skipped_mcp_server_dicts),
                        [s["server_key"] for s in skipped_mcp_server_dicts],
                    )
                else:
                    logger.info(
                        "SkillSync: synced plugin '%s' (skills=%d, mcp_servers=%d).",
                        plugin.name,
                        len(plugin.skills),
                        len(mcp_server_dicts),
                    )
            except Exception:
                logger.exception("SkillSync: failed to sync plugin '%s'.", plugin.name)
                result.errors += 1


class SyncResult:
    """Tracks what was added during a sync operation."""

    def __init__(self) -> None:
        self.plugins_synced: int = 0
        self.mcp_servers_skipped: int = 0
        self.skills_added: int = 0
        self.resources_added: int = 0
        self.scripts_added: int = 0
        self.errors: int = 0
