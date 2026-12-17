from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property
from pathlib import Path
from threading import RLock
from types import MappingProxyType
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4

from skillkit import Skill, SkillManager, SkillMetadata

from langchain_ai_skills_framework.executors.my_script_execution_result import (
    MyScriptExecutionResult,
)
from langchain_ai_skills_framework.executors.my_script_executor import MyScriptExecutor
from langchain_ai_skills_framework.executors.my_shell_executor import MyShellExecutor
from langchain_ai_skills_framework.github.token_provider import (
    GitHubTokenProvider,
)
from langchain_ai_skills_framework.loaders.exceptions.skill_not_found_error import (
    SkillNotFoundError,
)
from langchain_ai_skills_framework.loaders.exceptions.skill_validation_error import (
    SkillValidationError,
)
from langchain_ai_skills_framework.loaders.github_directory_downloader import (
    GithubDirectoryDownloader,
    GitLocation,
)
from langchain_ai_skills_framework.loaders.marketplace_plugin_manager import (
    MarketplacePluginManager,
)
from langchain_ai_skills_framework.loaders.repository_revision import (
    RepositoryRevision,
    RepositoryRevisionSource,
)
from langchain_ai_skills_framework.loaders.skill_loader_environment_variables import (
    SkillLoaderEnvironmentVariables,
)
from langchain_ai_skills_framework.loaders.skill_loader_protocol import (
    SkillLoaderProtocol,
)
from langchain_ai_skills_framework.loaders.snapshot_cache_mixin import (
    SnapshotCacheMixin,
)
from langchain_ai_skills_framework.models.mongo_plugin_skill_document import MongoPluginSkillDocument
from langchain_ai_skills_framework.models.plugin_definition import PluginDefinition
from langchain_ai_skills_framework.models.plugin_mcp_config import PluginMcpServerEntry
from langchain_ai_skills_framework.models.skills_model import (
    SkillDetails,
    SkillSnapshot,
    SkillSummary,
)
from langchain_ai_skills_framework.utilities.skill_name_normalizer import (
    normalize_skill_name,
)
from langchain_ai_skills_framework.utilities.snapshot_serializer import (
    serialize_plugin_definition,
)

if TYPE_CHECKING:
    from key_value.aio.stores.base import BaseStore

logger = logging.getLogger(__name__)

_GITHUB_SCHEME = "github://"

_EMPTY_SNAPSHOT = SkillSnapshot(
    details_by_name=MappingProxyType({}),
    ordered_summaries=(),
)


class MarketplaceDirectoryLoader(SnapshotCacheMixin, SkillLoaderProtocol):
    """Loads Agent Skills from a Claude plugin marketplace GitHub repository.

    The marketplace structure is:
        plugins/<plugin-name>/skills/<skill-name>/SKILL.md
        plugins/<plugin-name>/scripts/<script-name>.py

    Each plugin's ``skills/`` subdirectory is scanned independently using
    skillkit's SkillManager and results are merged into a single snapshot.
    """

    def __init__(
        self,
        *,
        environment_variables: SkillLoaderEnvironmentVariables,
        github_directory_downloader: GithubDirectoryDownloader,
        plugin_manager: MarketplacePluginManager | None = None,
        snapshot_cache_store: BaseStore | None = None,
        token_provider: GitHubTokenProvider | None = None,
        repository_revision_source: RepositoryRevisionSource | None = None,
    ) -> None:
        self._identifier: UUID = uuid4()
        if environment_variables is None:
            raise ValueError("environment_variables must not be None")
        self._environment_variables = environment_variables

        marketplace_uri = environment_variables.plugins_marketplace
        self._marketplace_uri = marketplace_uri.strip() if marketplace_uri else ""
        self._configured = bool(self._marketplace_uri)

        if not self._configured:
            logger.warning(
                "MarketplaceDirectoryLoader %s: PLUGINS_MARKETPLACE is not set; "
                "shared plugin skills will not be loaded.",
                self._identifier,
            )

        self._plugin_manager = plugin_manager or MarketplacePluginManager()

        if github_directory_downloader is None:
            raise SkillValidationError("github_directory_downloader is not configured")
        self._github_directory_downloader = github_directory_downloader

        self._token_provider = token_provider
        self._repository_revision_source = repository_revision_source
        self._snapshot_cache_store = snapshot_cache_store
        self._snapshot_cache_collection = environment_variables.snapshot_cache_plugins_collection
        self._plugins_collection = environment_variables.plugin_definitions_snapshot_collection
        self._SNAPSHOT_CACHE_KEY = f"marketplace_snapshot_v{MongoPluginSkillDocument.SCHEMA_VERSION}"

        self._lock = RLock()
        self._snapshot: SkillSnapshot | None = None
        self._snapshot_loaded_at: float | None = None
        self._plugin_definitions: tuple[PluginDefinition, ...] = ()
        self._reload_ttl_seconds = self._resolve_reload_ttl_seconds(environment_variables=environment_variables)

        if self._configured:
            logger.info(
                "MarketplaceDirectoryLoader %s initialized for %s",
                self._identifier,
                self._marketplace_uri,
            )

    @property
    def _loader_display_name(self) -> str:
        return f"MarketplaceDirectoryLoader {self._identifier}"

    def list_skill_summaries(self, *, allowed_skills: set[str]) -> Sequence[SkillSummary]:
        snapshot = self._get_snapshot()
        return snapshot.ordered_summaries

    async def list_all_summaries(
        self, *, user_id: str, allowed_skills: set[str], include_staging: bool = False, all_authors: bool = False
    ) -> Sequence[SkillSummary]:
        snapshot = await self._get_snapshot_async()
        return snapshot.ordered_summaries

    def get_skill_details(self, *, skill_name: str, plugin_name: str | None = None) -> SkillDetails:
        normalized = normalize_skill_name(value=skill_name)
        snapshot = self._get_snapshot()
        try:
            return snapshot.details_by_name[normalized]
        except KeyError as exc:
            raise SkillNotFoundError(f"Skill '{skill_name}' not found in marketplace") from exc

    async def get_skill_details_for_user(
        self, *, user_id: str, plugin_name: str | None = None, skill_name: str
    ) -> SkillDetails:
        normalized = normalize_skill_name(value=skill_name)
        snapshot = await self._get_snapshot_async()
        try:
            return snapshot.details_by_name[normalized]
        except KeyError as exc:
            raise SkillNotFoundError(f"Skill '{skill_name}' not found in marketplace") from exc

    def refresh(self) -> None:
        if not self._configured:
            return
        with self._lock:
            logger.info("MarketplaceDirectoryLoader refreshing cache")
            self._snapshot = self._build_snapshot(force_download=True)
            self._snapshot_loaded_at = time.monotonic()

    async def refresh_async(self) -> None:
        """Force reload and persist the new snapshot to MongoDB cache."""
        if not self._configured:
            return
        with self._lock:
            logger.info("MarketplaceDirectoryLoader refreshing cache (async)")
            self._snapshot = self._build_snapshot(force_download=True)
            self._snapshot_loaded_at = time.monotonic()
            snapshot = self._snapshot
            plugin_defs = self._plugin_definitions
        await self._write_to_snapshot_cache(snapshot)
        await self._write_plugins_to_collection(plugin_defs)

    async def get_instructions(self) -> str:
        # Marketplace plugins don't contribute system-prompt instructions,
        # but we trigger the async snapshot path here so the snapshot is
        # written to L2 (MongoDB) for cross-worker sharing.
        await self._get_snapshot_async()
        return ""

    def read_skill_resource(self, *, skill_name: str, resource_name: str, plugin_name: str | None = None) -> str:
        details = self.get_skill_details(skill_name=skill_name)
        if details.source_path is None:
            raise SkillNotFoundError(f"Skill '{skill_name}' has no source path")
        references_dir = details.source_path.parent / "references"
        candidate_path = references_dir / resource_name
        try:
            resolved_references = references_dir.resolve()
            resolved_resource = candidate_path.resolve()
        except OSError as exc:
            raise SkillValidationError(
                f"Error resolving resource '{resource_name}' for skill '{skill_name}': {exc}"
            ) from exc

        try:
            resolved_resource.relative_to(resolved_references)
        except ValueError as exc:
            raise SkillValidationError(f"Invalid resource path '{resource_name}' for skill '{skill_name}'") from exc

        if not resolved_resource.is_file():
            raise SkillNotFoundError(f"Resource '{resource_name}' not found for skill '{skill_name}'")
        try:
            return resolved_resource.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            import base64

            raw = resolved_resource.read_bytes()
            encoded = base64.b64encode(raw).decode("ascii")
            return f"[base64-encoded binary file: {resource_name}]\n{encoded}"
        except Exception as exc:
            raise SkillValidationError(
                f"Error reading resource '{resource_name}' for skill '{skill_name}': {exc}"
            ) from exc

    async def read_skill_resource_for_user(
        self, *, user_id: str, plugin_name: str | None = None, skill_name: str, resource_name: str
    ) -> str:
        return self.read_skill_resource(skill_name=skill_name, resource_name=resource_name, plugin_name=plugin_name)

    def read_skill_script(self, *, skill_name: str, script_name: str, plugin_name: str | None = None) -> str:
        details = self.get_skill_details(skill_name=skill_name)
        if details.source_path is None:
            raise SkillNotFoundError(f"Skill '{skill_name}' has no source path")
        script_path = self._resolve_script_path(details, script_name)
        if script_path is None:
            raise SkillNotFoundError(f"Script '{script_name}' not found for skill '{skill_name}'")

        # A resolved script may legitimately live under either the skill's own
        # scripts/ dir or a plugin-level scripts/ dir (see _resolve_script_path).
        # Build both candidate roots and accept containment under either.
        skill_scripts_dir = details.source_path.parent / "scripts"
        plugin_dir = self._find_plugin_dir_for_skill(details)
        plugin_scripts_dir = plugin_dir / "scripts" if plugin_dir else None

        try:
            resolved_script = script_path.resolve()
            resolved_roots = [skill_scripts_dir.resolve()]
            if plugin_scripts_dir is not None:
                resolved_roots.append(plugin_scripts_dir.resolve())
        except OSError as exc:
            raise SkillValidationError(
                f"Error resolving script '{script_name}' for skill '{skill_name}': {exc}"
            ) from exc

        is_contained = False
        for root in resolved_roots:
            try:
                resolved_script.relative_to(root)
                is_contained = True
                break
            except ValueError:
                continue
        if not is_contained:
            raise SkillValidationError(f"Invalid script path '{script_name}' for skill '{skill_name}'")

        try:
            return resolved_script.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError) as exc:
            raise SkillValidationError(f"Error reading script '{script_name}' for skill '{skill_name}': {exc}") from exc

    async def read_skill_script_for_user(
        self, *, user_id: str, plugin_name: str | None = None, skill_name: str, script_name: str
    ) -> str:
        return self.read_skill_script(skill_name=skill_name, script_name=script_name, plugin_name=plugin_name)

    def list_skill_resource_names(self, *, skill_name: str, plugin_name: str | None = None) -> Sequence[str]:
        try:
            details = self.get_skill_details(skill_name=skill_name)
        except SkillNotFoundError:
            return []
        if details.source_path is None:
            return []
        references_dir = details.source_path.parent / "references"
        if not references_dir.is_dir():
            return []
        return sorted(f.name for f in references_dir.iterdir() if f.is_file())

    async def list_skill_resource_names_for_user(
        self, *, user_id: str, plugin_name: str | None = None, skill_name: str
    ) -> Sequence[str]:
        return self.list_skill_resource_names(skill_name=skill_name, plugin_name=plugin_name)

    def list_skill_script_names(self, *, skill_name: str, plugin_name: str | None = None) -> Sequence[str]:
        try:
            details = self.get_skill_details(skill_name=skill_name)
        except SkillNotFoundError:
            return []
        # Check for scripts in the skill's own directory
        if details.source_path is None:
            return []
        scripts_dir = details.source_path.parent / "scripts"
        if not scripts_dir.is_dir():
            # Also check the plugin-level scripts directory
            plugin_dir = self._find_plugin_dir_for_skill(details)
            if plugin_dir:
                scripts_dir = plugin_dir / "scripts"
        if not scripts_dir.is_dir():
            return []
        return sorted(f.stem for f in scripts_dir.iterdir() if f.is_file() and f.suffix in (".py", ".sh"))

    async def list_skill_script_names_for_user(
        self, *, user_id: str, plugin_name: str | None = None, skill_name: str
    ) -> Sequence[str]:
        return self.list_skill_script_names(skill_name=skill_name, plugin_name=plugin_name)

    async def run_skill_script(
        self, *, skill_name: str, script_name: str, arguments: dict[str, Any] | None, plugin_name: str | None = None
    ) -> MyScriptExecutionResult:
        return await self._run_script(skill_name=skill_name, script_name=script_name, arguments=arguments)

    async def _run_script(
        self, *, skill_name: str, script_name: str, arguments: dict[str, Any] | None, timeout: int = 30
    ) -> MyScriptExecutionResult:
        details = self.get_skill_details(skill_name=skill_name)
        script_path = self._resolve_script_path(details, script_name)
        if script_path is None:
            raise SkillNotFoundError(f"Script '{script_name}' not found for skill '{skill_name}'")

        if script_path.suffix == ".py":
            executor = MyScriptExecutor()
            normalized_arguments = {k.lower(): v for k, v in (arguments or {}).items()}
            script_content = script_path.read_text(encoding="utf-8")
            return await executor.execute_inline_script(
                script_name=script_name,
                script=script_content,
                arguments=normalized_arguments,
                timeout=timeout,
            )
        else:
            shell_executor = MyShellExecutor()
            return await shell_executor.execute(
                script_path=script_path,
                skill_base_dir=script_path.parent,
                arguments=arguments,
                timeout=timeout,
            )

    async def run_skill_script_for_user(
        self,
        *,
        user_id: str,
        plugin_name: str | None = None,
        skill_name: str,
        script_name: str,
        arguments: dict[str, Any] | None,
        timeout: int = 30,
    ) -> MyScriptExecutionResult:
        return await self._run_script(
            skill_name=skill_name, script_name=script_name, arguments=arguments, timeout=timeout
        )

    _SNAPSHOT_CACHE_KEY: str = "marketplace_snapshot"

    # --- Private implementation ------------------------------------------------

    def _get_snapshot(self) -> SkillSnapshot:
        if not self._configured:
            return _EMPTY_SNAPSHOT

        with self._lock:
            if self._is_snapshot_valid_unlocked():
                snapshot = self._snapshot
                if snapshot is not None:
                    return snapshot

        with self._lock:
            if self._is_snapshot_valid_unlocked():
                snapshot = self._snapshot
                if snapshot is not None:
                    return snapshot

            logger.info(
                "MarketplaceDirectoryLoader cache expired; loading from %s",
                self._marketplace_uri,
            )
            self._snapshot = self._build_snapshot(force_download=False)
            self._snapshot_loaded_at = time.monotonic()
            return self._snapshot

    async def _get_snapshot_async(self) -> SkillSnapshot:
        """Async variant that checks MongoDB snapshot cache before building."""
        if not self._configured:
            return _EMPTY_SNAPSHOT

        with self._lock:
            if self._is_snapshot_valid_unlocked():
                snapshot = self._snapshot
                if snapshot is not None:
                    return snapshot

        # Check MongoDB snapshot cache
        snapshot = await self._read_from_snapshot_cache()
        if snapshot is not None:
            with self._lock:
                self._snapshot = snapshot
                self._snapshot_loaded_at = time.monotonic()
            return snapshot

        with self._lock:
            if self._is_snapshot_valid_unlocked():
                snapshot = self._snapshot
                if snapshot is not None:
                    return snapshot

            logger.info(
                "MarketplaceDirectoryLoader cache expired; loading from %s",
                self._marketplace_uri,
            )
            self._snapshot = self._build_snapshot(force_download=False)
            self._snapshot_loaded_at = time.monotonic()
            await self._write_to_snapshot_cache(self._snapshot)
            await self._write_plugins_to_collection(self._plugin_definitions)
            return self._snapshot

    async def get_plugin_mcp_configs(self) -> Sequence[PluginMcpServerEntry]:
        snapshot = self._get_snapshot()
        return snapshot.mcp_servers

    async def list_plugin_definitions(self) -> Sequence[PluginDefinition]:
        self._get_snapshot()  # ensure _plugin_definitions is populated
        logger.info(
            "list_plugin_definitions: returning %d plugin definitions",
            len(self._plugin_definitions),
        )
        return list(self._plugin_definitions)

    def _build_snapshot(self, *, force_download: bool) -> SkillSnapshot:
        excluded_skills = self._normalize_set(values=self._environment_variables.excluded_skills)
        excluded_groups = self._normalize_set(values=self._environment_variables.excluded_skill_groups)
        marketplace_include = (
            self._normalize_set(values=self._environment_variables.plugins_marketplace_include) or None
        )
        marketplace_exclude = self._normalize_set(values=self._environment_variables.plugins_marketplace_exclude)

        # The revision lookup runs beside the download, so in the normal case it adds no wall time to the build.
        # Both are synchronous, as the build already is; the lookup's own time budget bounds the worst case.
        # The token is resolved once, here, and shared by both so a refreshing provider is not hit from two threads.
        token = self._lookup_token()
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="marketplace-revision") as lookup:
            pending_revision = lookup.submit(self._fetch_repository_revision, token)
            cache_path = self._resolve_marketplace_path(
                github_token=token,
                force=force_download,
                include_directories=marketplace_include,
                exclude_directories=marketplace_exclude or None,
            )
            revision = pending_revision.result()

        details_map: dict[str, SkillDetails] = {}
        summaries: list[SkillSummary] = []
        all_mcp_servers: list[PluginMcpServerEntry] = []
        plugin_defs: list[PluginDefinition] = []

        # Build combined exclude filter (marketplace-specific + global skill groups)
        combined_exclude = (marketplace_exclude | excluded_groups) if excluded_groups else marketplace_exclude

        # Discover plugins via MarketplacePluginManager
        plugin_entries = self._plugin_manager.discover_plugins(
            cache_path,
            include_filter=marketplace_include,
            exclude_filter=combined_exclude or None,
        )

        for entry in plugin_entries:
            # Collect MCP configs per plugin (avoids a second pass)
            mcp_result = self._plugin_manager.read_mcp_configs(entry)
            plugin_mcp = mcp_result.entries
            all_mcp_servers.extend(plugin_mcp)

            plugin_skills: list[SkillSummary] = []

            skills_dir = entry.path / "skills"
            if not skills_dir.is_dir():
                plugin_defs.append(
                    PluginDefinition(
                        name=entry.name,
                        description=entry.description,
                        mcp_servers=tuple(plugin_mcp),
                        skipped_mcp_servers=mcp_result.skipped,
                    )
                )
                continue

            try:
                manager = SkillManager(
                    project_skill_dir=skills_dir,
                    anthropic_config_dir="",
                    plugin_dirs=[],
                    additional_search_paths=[],
                )
                manager.discover()
            except Exception:
                logger.exception(
                    "Marketplace: failed to discover skills in plugin '%s'",
                    entry.name,
                )
                plugin_defs.append(
                    PluginDefinition(
                        name=entry.name,
                        description=entry.description,
                        mcp_servers=tuple(plugin_mcp),
                        skipped_mcp_servers=mcp_result.skipped,
                    )
                )
                continue

            metadata: SkillMetadata | str
            for metadata in manager.list_skills():
                if not isinstance(metadata, SkillMetadata):
                    continue
                try:
                    skill: Skill = manager.load_skill(name=metadata.name)
                    definition = self._map_skill(
                        metadata=metadata,
                        content=skill.content,
                        plugin_name=entry.name,
                        tree_sha=self._verified_tree_sha(
                            revision=revision, skill_md_path=metadata.skill_path, cache_path=cache_path
                        ),
                    )
                except Exception:
                    logger.exception(
                        "Marketplace: failed to load skill '%s' from plugin '%s'",
                        metadata.name if isinstance(metadata, SkillMetadata) else metadata,
                        entry.name,
                    )
                    continue

                if definition.name in excluded_skills:
                    logger.info("Marketplace: skipping excluded skill '%s'", definition.name)
                    continue
                if definition.name in details_map:
                    logger.warning(
                        "Marketplace: duplicate skill '%s' from plugin '%s'; keeping first occurrence",
                        definition.name,
                        entry.name,
                    )
                    continue

                details_map[definition.name] = definition
                summaries.append(definition.summary)
                plugin_skills.append(definition.summary)

            plugin_defs.append(
                PluginDefinition(
                    name=entry.name,
                    description=entry.description,
                    skills=tuple(sorted(plugin_skills, key=lambda s: s.name)),
                    mcp_servers=tuple(plugin_mcp),
                    skipped_mcp_servers=mcp_result.skipped,
                )
            )

        self._plugin_definitions = tuple(plugin_defs)
        logger.info(
            "_build_snapshot: built %d plugin definitions: %s",
            len(plugin_defs),
            [p.name for p in plugin_defs],
        )

        ordered = tuple(sorted(summaries, key=lambda s: s.name))
        snapshot = SkillSnapshot(
            details_by_name=MappingProxyType(details_map),
            ordered_summaries=ordered,
            mcp_servers=tuple(all_mcp_servers),
        )
        logger.info(
            "Marketplace: loaded %d skills and %d MCP servers from %d plugins",
            len(ordered),
            len(all_mcp_servers),
            len(plugin_entries),
        )
        self._log_tree_sha_coverage(revision=revision, summaries=ordered)
        return snapshot

    async def _write_plugins_to_collection(
        self,
        plugin_definitions: tuple[PluginDefinition, ...],
    ) -> None:
        """Write each plugin as an individual document to the plugins collection."""
        if not self._snapshot_cache_store or not self._plugins_collection:
            return
        for plugin in plugin_definitions:
            try:
                data = serialize_plugin_definition(plugin=plugin)
                await self._snapshot_cache_store.put(
                    plugin.name,
                    data,
                    ttl=self._reload_ttl_seconds,
                    collection=self._plugins_collection,
                )
            except Exception:
                logger.debug(
                    "MarketplaceDirectoryLoader: failed to write plugin '%s' to collection",
                    plugin.name,
                    exc_info=True,
                )

    def _resolve_marketplace_path(
        self,
        *,
        github_token: str | None,
        force: bool,
        include_directories: AbstractSet[str] | None = None,
        exclude_directories: AbstractSet[str] | None = None,
    ) -> Path:
        """Resolve the marketplace to a local path.

        Supports both local filesystem paths and github:// URIs.
        Local paths are used directly; github:// URIs are downloaded as one GitHub tarball request.
        """
        if not self._is_github_marketplace:
            # Local filesystem path
            local_path = Path(self._marketplace_uri).expanduser().resolve()
            if not local_path.is_dir():
                raise SkillValidationError(f"Marketplace directory does not exist: '{self._marketplace_uri}'")
            return local_path

        # GitHub URI — download via the directory downloader with TTL-awareness.
        # When force=False, delegate freshness checks to the downloader's
        # cache_ttl_seconds parameter so expired caches trigger re-downloads.
        cache_folder = self._environment_variables.plugins_marketplace_cache_folder
        cache_path = Path(cache_folder) if cache_folder else Path(".marketplace-git-cache")
        cache_ttl = 0 if force else int(self._reload_ttl_seconds or 0)

        try:
            return self._github_directory_downloader.download(
                source_uri=self._marketplace_uri,
                github_token=github_token,
                cache_path=cache_path,
                cache_ttl_seconds=cache_ttl,
                include_directories=include_directories,
                exclude_directories=exclude_directories,
            )
        except ValueError as exc:
            raise SkillValidationError(f"Failed to download marketplace from '{self._marketplace_uri}': {exc}") from exc

    @property
    def _is_github_marketplace(self) -> bool:
        return self._marketplace_uri.startswith(_GITHUB_SCHEME)

    @cached_property
    def _github_location(self) -> GitLocation:
        """The marketplace URI parsed once; raises ``ValueError`` for a malformed ``github://`` URI."""
        return GithubDirectoryDownloader.parse_github_uri(self._marketplace_uri)

    def _github_token(self) -> str | None:
        if self._token_provider is not None:
            return self._token_provider.get_token_sync()
        return self._environment_variables.skills_github_token

    def _lookup_token(self) -> str | None:
        """Resolve the GitHub token once, on the calling thread, so the worker thread never mints one concurrently."""
        try:
            return self._github_token()
        except Exception as exc:  # noqa: BLE001 - best-effort lookup must never fail a snapshot build
            logger.warning("Marketplace: could not resolve GitHub token for revision lookup (%s)", type(exc).__name__)
            return None

    def _fetch_repository_revision(self, token: str | None) -> RepositoryRevision | None:
        """Resolve the configured GitHub ref to git object ids; ``None`` (tree SHAs unknown) on any problem."""
        if self._repository_revision_source is None or not self._is_github_marketplace:
            return None
        try:
            location = self._github_location
            return self._repository_revision_source.fetch(
                owner=location.owner,
                repository=location.repository,
                ref=location.branch,
                token=token,
            )
        except Exception as exc:  # noqa: BLE001 - best-effort lookup must never fail a snapshot build
            logger.warning(
                "Marketplace: could not resolve repository revision; tree SHAs will be unknown (%s)",
                type(exc).__name__,
            )
            return None

    def _log_tree_sha_coverage(self, *, revision: RepositoryRevision | None, summaries: Sequence[SkillSummary]) -> None:
        """One line per snapshot build saying how many skills got a tree SHA, so a silent loss is visible.

        Per-skill reasons are at DEBUG in ``RepositoryRevision.verified_tree_sha``. Nothing here names skill text.
        """
        if self._repository_revision_source is None or not self._is_github_marketplace:
            return
        stamped = sum(1 for summary in summaries if summary.tree_sha is not None)
        logger.info(
            "Marketplace: tree SHA known for %d of %d skills (revision %s)",
            stamped,
            len(summaries),
            revision.commit_sha if revision is not None else "unresolved",
        )

    def _verified_tree_sha(
        self,
        *,
        revision: RepositoryRevision | None,
        skill_md_path: Path,
        cache_path: Path,
    ) -> str | None:
        """Tree SHA of the skill directory, only if the downloaded files are exactly that revision's files."""
        if revision is None:
            return None
        try:
            skill_dir = skill_md_path.resolve().parent
            relative = skill_dir.relative_to(cache_path.resolve()).as_posix()
            source_prefix = self._github_location.path.strip("/")
            repo_directory = f"{source_prefix}/{relative}" if source_prefix else relative
            return revision.verified_tree_sha(repo_directory=repo_directory, local_directory=skill_dir)
        except Exception as exc:  # noqa: BLE001 - best-effort lookup must never fail a snapshot build
            logger.warning(
                "Marketplace: could not verify tree SHA for a skill; it will be unknown (%s)", type(exc).__name__
            )
            return None

    def _find_plugin_dir_for_skill(self, details: SkillDetails) -> Path | None:
        """Walk up from the skill's source_path to find the plugin root."""
        if details.source_path is None:
            return None
        current = details.source_path.parent
        for _ in range(5):
            if (current / ".claude-plugin").is_dir() or (current / "scripts").is_dir():
                return current
            parent = current.parent
            if parent == current:
                break
            current = parent
        return None

    def _resolve_script_path(self, details: SkillDetails, script_name: str) -> Path | None:
        """Find a script file for the given skill."""
        if details.source_path is None:
            return None
        cleaned = script_name.removesuffix(".py").removesuffix(".sh")

        # Check skill-level scripts directory
        skill_scripts = details.source_path.parent / "scripts"
        for ext in (".py", ".sh"):
            candidate = skill_scripts / (cleaned + ext)
            if candidate.is_file():
                return candidate

        # Check plugin-level scripts directory
        plugin_dir = self._find_plugin_dir_for_skill(details)
        if plugin_dir:
            plugin_scripts = plugin_dir / "scripts"
            for ext in (".py", ".sh"):
                candidate = plugin_scripts / (cleaned + ext)
                if candidate.is_file():
                    return candidate

        return None

    @staticmethod
    def _map_skill(
        *,
        metadata: SkillMetadata,
        content: str,
        plugin_name: str | None = None,
        tree_sha: str | None = None,
    ) -> SkillDetails:
        normalized_name = normalize_skill_name(value=metadata.name)
        if not normalized_name:
            raise SkillValidationError("Skill name must not be empty")

        description = metadata.description.strip() if isinstance(metadata.description, str) else ""
        if not description:
            raise SkillValidationError(f"Skill {normalized_name} must include a non-empty description")

        summary = SkillSummary(
            name=normalized_name,
            description=description,
            plugin_name=plugin_name,
            source_path=metadata.skill_path,
            license=None,
            compatibility=None,
            metadata={"source": "marketplace", "plugin_name": plugin_name},
            allowed_tools=metadata.allowed_tools,
            tree_sha=tree_sha,
        )
        return SkillDetails(
            summary=summary,
            content=content,
            source_path=metadata.skill_path,
        )

    @staticmethod
    def _normalize_set(*, values: set[str] | None) -> frozenset[str]:
        if not values:
            return frozenset()
        return frozenset(normalize_skill_name(value=v) for v in values if isinstance(v, str) and v.strip())
