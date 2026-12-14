"""MongoDB-backed implementation of :class:`PluginSkillStore`.

Uses three collections (``plugin_skills``, ``plugin_references``,
``plugin_scripts``) with the **Materialized Paths** tree-structure pattern.
Every document carries a ``path`` field that mirrors the on-disk plugin
directory layout, enabling tree-style queries.

Replaces the legacy ``MongoUserSkillLoader``.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import re
import time
from collections import defaultdict
from collections.abc import Awaitable, Callable, Collection, Coroutine, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any, Concatenate, Literal

import yaml
from motor.motor_asyncio import AsyncIOMotorCollection, AsyncIOMotorDatabase
from pymongo import ReturnDocument
from pymongo.errors import DuplicateKeyError, OperationFailure
from skills_ref.errors import ParseError
from skills_ref.parser import parse_frontmatter

from langchain_ai_skills_framework.loaders.exceptions.skill_loader_error import (
    SkillLoaderError,
)
from langchain_ai_skills_framework.loaders.exceptions.skill_not_found_error import (
    SkillNotFoundError,
)
from langchain_ai_skills_framework.loaders.schema_migrations import (
    IDENTITY_FIELDS,
    MIN_MIGRATABLE_VERSION,
    CollectionKind,
    MissingMigrationError,
    content_digest_and_size,
    migrate_fields,
)
from langchain_ai_skills_framework.loaders.summary_page_cursor import (
    DEFAULT_PAGE_LIMIT,
    SummaryPageKey,
    decode_cursor,
    encode_cursor,
    filters_fingerprint,
    validate_page_limit,
)
from langchain_ai_skills_framework.models.mongo_plugin_skill_document import (
    MongoPluginDefinitionDocument,
    MongoPluginResourceDocument,
    MongoPluginScriptDocument,
    MongoPluginSkillDocument,
    MongoPluginSkillUsageDocument,
    build_resource_path,
    build_script_path,
    build_skill_path,
    normalize_folder,
)
from langchain_ai_skills_framework.models.skills_model import (
    AllAuthorsSkillSnapshot,
    AllAuthorsSummaryPage,
    ManifestFileEntry,
    SkillDetails,
    SkillSnapshot,
    SkillSummary,
)
from langchain_ai_skills_framework.persistence.script_content_store import (
    ScriptContentStore,
    build_script_content_key,
    build_script_content_ref,
)
from langchain_ai_skills_framework.utilities.logger.log_levels import SRC_LOG_LEVELS
from langchain_ai_skills_framework.utilities.skill_name_normalizer import (
    normalize_skill_name,
)
from langchain_ai_skills_framework.utilities.snapshot_serializer import json_safe_frontmatter

SCRIPT_CONTENT_FETCH_CONCURRENCY = 8

logger = logging.getLogger(__name__)
logger.setLevel(SRC_LOG_LEVELS["SKILLS"])

_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)

# Summary metadata keys set by the loader. ``user_id`` is used for authorization, so frontmatter never supplies them.
SYSTEM_METADATA_KEYS = frozenset({"source", "user_id", "plugin_name"})
MAX_METADATA_ENTRIES = 32
MAX_METADATA_KEY_LENGTH = 64
MAX_METADATA_VALUE_LENGTH = 1024

# Default collection names — overridable via environment variables.
DEFAULT_SKILLS_COLLECTION = "plugin_skills"
DEFAULT_REFERENCES_COLLECTION = "plugin_references"
DEFAULT_SCRIPTS_COLLECTION = "plugin_scripts"
DEFAULT_USAGE_COLLECTION = "plugin_skill_usage"
DEFAULT_PLUGINS_COLLECTION = "plugins"

# How often a loader re-probes for documents left at an older schema_version (for example, written by a
# not-yet-upgraded pod during a rolling deploy). The probe is a single indexed ``count_documents`` per collection.
DEFAULT_REPAIR_INTERVAL_SECONDS = 300.0
DEFAULT_REPAIR_BATCH_SIZE = 500
UNAUTHORIZED_ERROR_CODE = 13  # MongoDB "Unauthorized"
# Documents that can never be migrated are excluded from each pass by id; past this many something is wrong with
# the data or the migration registry, so stop rather than grow an unbounded ``$nin``.
MAX_SKIPPED_IDS = 1000


def _repairs_first[**P, R](
    method: Callable[Concatenate[MongoPluginSkillLoader, P], Awaitable[R]],
) -> Callable[Concatenate[MongoPluginSkillLoader, P], Coroutine[Any, Any, R]]:
    """Run the throttled stale-document repair before a public data-access coroutine.

    Applied explicitly to every public coroutine except ``ensure_indexes`` and ``repair_stale_documents``, so any
    caller (including consumers that never call ``ensure_indexes``) sees user-authored documents saved under an
    older ``schema_version``. ``test_every_public_coroutine_repairs_first`` fails if a new one is left undecorated.
    """

    async def wrapper(self: MongoPluginSkillLoader, /, *args: P.args, **kwargs: P.kwargs) -> R:
        await self._ensure_current()
        return await method(self, *args, **kwargs)

    functools.update_wrapper(wrapper, method)
    wrapper.__repairs_first__ = True  # type: ignore[attr-defined]
    return wrapper


class MongoPluginSkillLoader:
    """Reads and writes plugin-scoped skills in MongoDB.

    This is a **singleton** service — ``author`` and ``plugin_name`` are
    provided on each call, matching the gateway pattern where tools
    receive identity as a tool-input parameter.
    """

    INDEX_NAME = "ux_plugin_skill"
    RESOURCE_INDEX_NAME = "ux_plugin_skill_resource"
    SCRIPT_INDEX_NAME = "ux_plugin_skill_script"
    PATH_INDEX_NAME = "ix_plugin_path"
    USAGE_INDEX_NAME = "ix_plugin_skill_usage_lookup"
    USAGE_SCHEMA_VERSION_INDEX_NAME = "ix_plugin_skill_usage_schema_version"
    PLUGIN_INDEX_NAME = "ux_plugin_name"
    LISTING_INDEX_NAME = "ix_plugin_skill_listing"
    LISTING_STATE_INDEX_NAME = "ix_plugin_skill_listing_state"
    # Sort key of ``list_all_summaries_page``; also the tail of ``LISTING_INDEX_NAME`` so the sort is index-ordered.
    LISTING_SORT_KEYS: tuple[tuple[str, int], ...] = (("plugin_name", 1), ("skill_name", 1), ("author", 1))

    SCHEMA_VERSION_FIELD = "schema_version"

    def __init__(
        self,
        *,
        database: AsyncIOMotorDatabase[dict[str, object]],
        schema_version: int = MongoPluginSkillDocument.SCHEMA_VERSION,
        skills_collection_name: str = DEFAULT_SKILLS_COLLECTION,
        references_collection_name: str = DEFAULT_REFERENCES_COLLECTION,
        scripts_collection_name: str = DEFAULT_SCRIPTS_COLLECTION,
        usage_collection_name: str = DEFAULT_USAGE_COLLECTION,
        plugins_collection_name: str = DEFAULT_PLUGINS_COLLECTION,
        auto_repair: bool = True,
        repair_interval_seconds: float = DEFAULT_REPAIR_INTERVAL_SECONDS,
        repair_batch_size: int = DEFAULT_REPAIR_BATCH_SIZE,
        script_content_store: ScriptContentStore | None = None,
        write_scripts_to_content_store: bool = True,
    ) -> None:
        # With a content store, script content is read from it (falling back to inline ``content`` for documents not
        # yet migrated). New writes go to it too unless ``write_scripts_to_content_store`` is False, which keeps the
        # inline layout so a rolling deploy never leaves a document an older pod cannot read. Without a store the
        # loader behaves exactly as before.
        self._script_content_store = script_content_store
        self._write_scripts_to_content_store = write_scripts_to_content_store
        self._database = database
        self._schema_version = schema_version
        self._auto_repair = auto_repair
        self._repair_interval_seconds = repair_interval_seconds
        self._repair_lock = asyncio.Lock()
        self._repair_batch_size = repair_batch_size
        self._last_repair_check: float | None = None
        self._repair_incomplete = False
        self._repair_passes = 0
        self._skipped_ids: set[object] = set()
        self._skills_collection: AsyncIOMotorCollection[dict[str, object]] = database[skills_collection_name]
        self._resources_collection: AsyncIOMotorCollection[dict[str, object]] = database[references_collection_name]
        self._scripts_collection: AsyncIOMotorCollection[dict[str, object]] = database[scripts_collection_name]
        self._usage_collection: AsyncIOMotorCollection[dict[str, object]] = database[usage_collection_name]
        self._plugins_collection: AsyncIOMotorCollection[dict[str, object]] = database[plugins_collection_name]

    # --- Index management ---------------------------------------------------

    async def ensure_indexes(self) -> None:
        """Create compound unique indexes and Materialized Paths index.

        Handles migration from older index schemas by dropping indexes whose
        key spec no longer matches the expected definition.
        """
        sv = self.SCHEMA_VERSION_FIELD
        await self._ensure_index(
            self._skills_collection,
            keys=[(sv, 1), ("author", 1), ("plugin_name", 1), ("skill_name", 1)],
            unique=True,
            name=self.INDEX_NAME,
        )
        await self._ensure_index(
            self._resources_collection,
            keys=[(sv, 1), ("author", 1), ("plugin_name", 1), ("skill_name", 1), ("resource_name", 1)],
            unique=True,
            name=self.RESOURCE_INDEX_NAME,
        )
        await self._ensure_index(
            self._scripts_collection,
            keys=[(sv, 1), ("author", 1), ("plugin_name", 1), ("skill_name", 1), ("script_name", 1)],
            unique=True,
            name=self.SCRIPT_INDEX_NAME,
        )
        await self._ensure_index(
            self._skills_collection,
            keys=[(sv, 1), ("plugin_name", 1), ("path", 1)],
            unique=False,
            name=self.PATH_INDEX_NAME,
        )
        await self._ensure_index(
            self._usage_collection,
            keys=[("skill_name", 1), ("author", 1), ("date_used", -1)],
            unique=False,
            name=self.USAGE_INDEX_NAME,
        )
        # Lets the periodic stale-document probe use an index instead of scanning the growing usage collection.
        await self._ensure_index(
            self._usage_collection,
            keys=[(sv, 1)],
            unique=False,
            name=self.USAGE_SCHEMA_VERSION_INDEX_NAME,
        )
        # Serve ``list_all_summaries_page`` (BAI-1509); both are non-unique and new, so they conflict with no existing
        # index. Every query has equality on schema_version and sorts by (plugin_name, skill_name, author).
        # 1. Unfiltered and plugin_name walks: schema_version, then the sort key, so Mongo walks the index in order and
        #    stops after ``limit + 1`` documents. A plugin_name equality filter stays a valid prefix of the sort key.
        #    The default ``state`` filter is a ``$ne`` (a range) and is checked on the fetched document, so it is
        #    deliberately not a key here.
        await self._ensure_index(
            self._skills_collection,
            keys=[(sv, 1), *self.LISTING_SORT_KEYS],
            unique=False,
            name=self.LISTING_INDEX_NAME,
        )
        # 2. Explicit ``allow_states`` (an ``$in``), alone or with plugin_name: state, then plugin_name, then the rest of
        #    the sort key; Mongo merge-sorts the per-state index ranges so rare states (drafts) are not found by
        #    walking every skill. Without a plugin_name filter plugin_name is a range, and the merge still orders it.
        await self._ensure_index(
            self._skills_collection,
            keys=[(sv, 1), ("state", 1), *self.LISTING_SORT_KEYS],
            unique=False,
            name=self.LISTING_STATE_INDEX_NAME,
        )
        # Not indexed on purpose: the ``folder`` filter is checked on fetched documents within whichever walk above is
        # chosen, because folder is low-cardinality and an index per filter shape would sprawl on a shared collection.
        await self._ensure_index(
            self._plugins_collection,
            keys=[(sv, 1), ("plugin_name", 1)],
            unique=True,
            name=self.PLUGIN_INDEX_NAME,
        )

    @staticmethod
    async def _ensure_index(
        collection: AsyncIOMotorCollection[dict[str, object]],
        *,
        keys: list[tuple[str, int]],
        unique: bool,
        name: str,
    ) -> None:
        """Create an index, dropping the old one first if its key spec conflicts."""
        try:
            await collection.create_index(keys, unique=unique, name=name)
        except OperationFailure as exc:
            if exc.code == 86:
                logger.warning(
                    "Index '%s' on %s has conflicting key spec — dropping and recreating.",
                    name,
                    collection.name,
                )
                await collection.drop_index(name)
                await collection.create_index(keys, unique=unique, name=name)
            else:
                raise

    # --- Schema-version repair ------------------------------------------------

    async def _ensure_current(self) -> None:
        """Re-tag documents stored under an older ``schema_version`` so reads can see them.

        Runs on first use and again at most every ``repair_interval_seconds``. Each pass handles at most
        ``repair_batch_size`` documents per collection, so a large backlog is drained across successive calls
        instead of blocking one caller. Failures are logged and never propagate: a repair problem must not take
        reads down.

        Rolling deploys: a document migrated to the new ``schema_version`` is invisible to pods still running the
        old version until they are upgraded; the periodic re-check exists to pick up documents those old pods
        write meanwhile. Repair writes to the collections, so a loader using read-only credentials disables itself
        after the first authorization failure (see ``auto_repair``).
        """
        if not self._auto_repair:
            return
        if self._last_repair_check is not None and (
            time.monotonic() - self._last_repair_check < self._repair_interval_seconds
        ):
            return
        passes_seen = self._repair_passes
        async with self._repair_lock:
            if self._repair_passes != passes_seen:
                # Another caller's pass finished while this one waited; it has already drained a batch for everyone.
                return
            if self._last_repair_check is not None and (
                time.monotonic() - self._last_repair_check < self._repair_interval_seconds
            ):
                return
            try:
                await self._repair_all(batch_size=self._repair_batch_size)
            except OperationFailure as exc:
                self._repair_incomplete = False
                if exc.code == UNAUTHORIZED_ERROR_CODE:
                    self._auto_repair = False
                    logger.warning(
                        "Schema-version repair disabled: the database user cannot write. Documents saved under an "
                        "older schema_version stay invisible to this loader until repaired by a writer (or "
                        "repair_stale_documents is run with write access): %s",
                        exc,
                    )
                else:
                    logger.exception(
                        "Schema-version repair failed; stale documents may remain invisible until it succeeds"
                    )
            except Exception:
                self._repair_incomplete = False
                logger.exception("Schema-version repair failed; stale documents may remain invisible until it succeeds")
            finally:
                self._repair_passes += 1
                # A truncated pass leaves the timestamp unset so the next call continues draining the backlog.
                self._last_repair_check = None if self._repair_incomplete else time.monotonic()

    async def repair_stale_documents(self, *, batch_size: int | None = None) -> Mapping[str, int]:
        """Migrate every document with ``MIN_MIGRATABLE_VERSION <= schema_version < current`` in place.

        Covers every document in the loader's collections, marketplace-synced ones included. Safe to run
        concurrently from several pods: each update is conditional on the document still being at the old version,
        so a race is a no-op for the loser, and calls on one loader are serialized with the automatic repair.

        When a document with the same identity already exists at the current version, the two are reconciled
        rather than left side by side (a leftover old-version document would reappear after a restart if the
        current one were deleted): the one with the later ``date_modified`` is kept, the other is deleted, and the
        current-version document wins when timestamps are missing or equal.

        ``batch_size`` caps the documents examined per collection in this call (``None`` = unbounded); when the cap
        is hit, the remainder is picked up by the next automatic pass.

        Returns counts keyed ``"<collection>.migrated"`` / ``"<collection>.conflicts"`` (conflicts reconciled).
        """
        async with self._repair_lock:
            return await self._repair_all(batch_size=batch_size)

    async def _repair_all(self, *, batch_size: int | None) -> Mapping[str, int]:
        """Repair every collection; the caller must hold ``_repair_lock``."""
        self._repair_incomplete = False
        # Skills go last, and only once their references and scripts are fully migrated, so a skill never reads back
        # as current while its children are still hidden at the old version.
        targets: tuple[tuple[CollectionKind, AsyncIOMotorCollection[dict[str, object]]], ...] = (
            ("resources", self._resources_collection),
            ("scripts", self._scripts_collection),
            ("plugins", self._plugins_collection),
            ("usage", self._usage_collection),
            ("skills", self._skills_collection),
        )
        counts: dict[str, int] = {}
        for kind, collection in targets:
            if kind == "skills" and self._repair_incomplete:
                counts[f"{collection.name}.migrated"] = 0
                counts[f"{collection.name}.conflicts"] = 0
                continue
            migrated, conflicts = await self._repair_collection(kind=kind, collection=collection, batch_size=batch_size)
            counts[f"{collection.name}.migrated"] = migrated
            counts[f"{collection.name}.conflicts"] = conflicts
        return counts

    async def _repair_collection(
        self,
        *,
        kind: CollectionKind,
        collection: AsyncIOMotorCollection[dict[str, object]],
        batch_size: int | None,
    ) -> tuple[int, int]:
        sv = self.SCHEMA_VERSION_FIELD
        stale_filter: dict[str, object] = {sv: {"$gte": MIN_MIGRATABLE_VERSION, "$lt": self._schema_version}}
        if self._skipped_ids:
            # Known unresolvable documents must not occupy batch slots forever.
            stale_filter["_id"] = {"$nin": list(self._skipped_ids)}
        if await collection.count_documents(stale_filter, limit=1) == 0:
            return 0, 0

        identity_fields = IDENTITY_FIELDS[kind]
        migrated = 0
        conflicts = 0
        examined = 0
        cursor = collection.find(stale_filter)
        if batch_size is not None:
            cursor = cursor.limit(batch_size)
        async for doc in cursor:
            examined += 1
            # Digest computation is CPU-bound; yield so a large batch cannot starve other tasks on the event loop.
            await asyncio.sleep(0)
            old_version = doc.get(sv)
            if not isinstance(old_version, int):
                self._skip(collection, doc, f"schema_version {old_version!r} is not an integer")
                continue
            if identity_fields:
                sibling = await self._find_current_sibling(collection, doc, identity_fields)
            else:
                sibling = None
            try:
                fields = migrate_fields(kind=kind, doc=doc, from_version=old_version, to_version=self._schema_version)
            except MissingMigrationError as exc:
                self._skip(collection, doc, str(exc))
                continue
            if sibling is not None:
                conflicts += 1
                await self._reconcile_conflict(collection, doc, sibling, fields, old_version)
                continue
            try:
                result = await collection.update_one(
                    {"_id": doc["_id"], sv: old_version},
                    {"$set": {**fields, sv: self._schema_version}},
                )
            except DuplicateKeyError:
                # A same-identity document was created at the current version after the sibling check.
                sibling = await self._find_current_sibling(collection, doc, identity_fields)
                if sibling is None:
                    self._skip(collection, doc, "a concurrent same-identity write blocked the update")
                    continue
                conflicts += 1
                await self._reconcile_conflict(collection, doc, sibling, fields, old_version)
                continue
            migrated += result.modified_count
        if batch_size is not None and examined >= batch_size:
            self._repair_incomplete = True
        if migrated or conflicts:
            logger.info(
                "Schema-version repair on %s: migrated=%d conflicts=%d (target schema_version=%s)",
                collection.name,
                migrated,
                conflicts,
                self._schema_version,
            )
        return migrated, conflicts

    async def _find_current_sibling(
        self,
        collection: AsyncIOMotorCollection[dict[str, object]],
        doc: Mapping[str, object],
        identity_fields: tuple[str, ...],
    ) -> dict[str, object] | None:
        return await collection.find_one(
            {self.SCHEMA_VERSION_FIELD: self._schema_version, **{f: doc.get(f) for f in identity_fields}},
            {"_id": 1, "date_modified": 1},
        )

    async def _reconcile_conflict(
        self,
        collection: AsyncIOMotorCollection[dict[str, object]],
        stale: Mapping[str, object],
        sibling: Mapping[str, object],
        fields: Mapping[str, object],
        old_version: int,
    ) -> None:
        """Keep whichever of a stale document and its current-version twin was modified last; delete the other.

        Leaving the stale one in place would let it reappear after a restart if the current one is later deleted.
        When the stale document is newer (an old pod saved after the migration), its content replaces the
        sibling's so the latest edit is not lost. A missing or equal timestamp keeps the current-version document.
        """
        sv = self.SCHEMA_VERSION_FIELD
        stale_modified = stale.get("date_modified")
        sibling_modified = sibling.get("date_modified")
        stale_wins = (
            isinstance(stale_modified, datetime)
            and isinstance(sibling_modified, datetime)
            and stale_modified > sibling_modified
        )
        if stale_wins:
            if collection.name in (self._resources_collection.name, self._scripts_collection.name):
                # The replacement changes a resource or script, so the skill's stamp no longer describes it.
                await self._clear_tree_sha(
                    author=str(stale.get("author")),
                    plugin_name=str(stale.get("plugin_name")),
                    normalized_skill=str(stale.get("skill_name")),
                )
            replacement = {k: v for k, v in stale.items() if k != "_id"}
            replacement.update(fields)
            replacement[sv] = self._schema_version
            await collection.replace_one({"_id": sibling["_id"], sv: self._schema_version}, replacement)
        await collection.delete_one({"_id": stale["_id"], sv: old_version})
        logger.warning(
            "Reconciled %s _id=%s (schema_version %s) with same-identity _id=%s (schema_version %s): kept the %s.",
            collection.name,
            stale.get("_id"),
            old_version,
            sibling.get("_id"),
            self._schema_version,
            "older-version document, which was modified later" if stale_wins else "current-version document",
        )

    def _skip(
        self, collection: AsyncIOMotorCollection[dict[str, object]], doc: Mapping[str, object], reason: str
    ) -> None:
        """Log a document that cannot be migrated, once per process, and exclude it from later passes.

        Excluding it keeps a permanently unmigratable document from repeating its log line every interval and from
        occupying a batch slot forever.
        """
        self._skipped_ids.add(doc["_id"])
        logger.error("Not migrating %s _id=%s: %s.", collection.name, doc.get("_id"), reason)
        if len(self._skipped_ids) > MAX_SKIPPED_IDS:
            self._auto_repair = False
            logger.error(
                "Schema-version repair disabled: more than %d documents cannot be migrated. Check the migration "
                "registry and the stored data.",
                MAX_SKIPPED_IDS,
            )

    def _version_filter(self, query: dict[str, object]) -> dict[str, object]:
        """Add schema_version to a query filter."""
        return {**query, self.SCHEMA_VERSION_FIELD: self._schema_version}

    # --- Skill write operations ----------------------------------------------

    @_repairs_first
    async def save_skill(
        self,
        *,
        author: str,
        plugin_name: str,
        skill_name: str,
        content: str,
        modified_by: str = "",
        folder: str | None = None,
        path: str | None = None,
        state: str | None = None,
        is_dynamic: bool = False,
    ) -> MongoPluginSkillDocument:
        self._validate_author(author)
        normalized_name = self._normalize(skill_name)
        self._validate_not_empty(plugin_name, "plugin_name")

        folder = normalize_folder(folder)

        if folder is None:
            existing = await self._skills_collection.find_one(
                self._version_filter({"author": author, "plugin_name": plugin_name, "skill_name": normalized_name}),
                {"folder": 1},
            )
            if existing:
                raw_folder = existing.get("folder")
                folder = normalize_folder(raw_folder if isinstance(raw_folder, str) else None)

        description = self._extract_description(content)
        path = (
            path.strip()
            if isinstance(path, str) and path.strip()
            else build_skill_path(plugin_name=plugin_name, skill_name=normalized_name, folder=folder)
        )
        now = datetime.now(UTC)
        effective_modified_by = modified_by or author
        sv = self.SCHEMA_VERSION_FIELD

        digest, size = self._digest_and_size(content)
        set_fields: dict[str, object] = {
            "content": content,
            "description": description,
            "path": path,
            "folder": folder,
            "modified_by": effective_modified_by,
            "date_modified": now,
            "digest": digest,
            "size": size,
            # A SKILL.md write always clears the stamp; ``set_skill_tree_sha`` writes it again once the whole skill
            # directory has been synced.
            "tree_sha": None,
            "tree_sha_digest": None,
            "is_dynamic": is_dynamic,
            "metadata": self._extract_metadata(content=content),
        }

        if state is not None:
            set_fields["state"] = state

        set_on_insert: dict[str, object] = {
            "author": author,
            "plugin_name": plugin_name,
            "skill_name": normalized_name,
            sv: self._schema_version,
            "date_created": now,
        }
        if state is None:
            set_on_insert["state"] = "draft"

        raw = await self._skills_collection.find_one_and_update(
            self._version_filter({"author": author, "plugin_name": plugin_name, "skill_name": normalized_name}),
            {
                "$set": set_fields,
                "$setOnInsert": set_on_insert,
            },
            upsert=True,
            return_document=ReturnDocument.AFTER,
        )

        return MongoPluginSkillDocument.from_mongo_dict(raw)

    @_repairs_first
    async def set_skill_tree_sha(
        self, *, author: str, plugin_name: str, skill_name: str, tree_sha: str, digest: str
    ) -> bool:
        """Record ``tree_sha`` for the stored SKILL.md with ``digest``; ``False`` if it is missing or has changed."""
        self._validate_author(author)
        normalized_name = self._normalize(skill_name)
        # Compare-and-set on the caller's digest: a SKILL.md written since (by another pod or on another revision)
        # is not stamped with this caller's SHA.
        result = await self._skills_collection.update_one(
            self._version_filter(
                {"author": author, "plugin_name": plugin_name, "skill_name": normalized_name, "digest": digest}
            ),
            {"$set": {"tree_sha": tree_sha, "tree_sha_digest": digest}},
        )
        return result.matched_count > 0

    async def _clear_tree_sha(self, *, author: str, plugin_name: str, normalized_skill: str) -> None:
        """Drop the stamp before a resource or script write changes the skill directory it described.

        Runs before the write so a failure in between leaves the stamp cleared (unknown), never stale.
        """
        await self._skills_collection.update_one(
            self._version_filter(
                {
                    "author": author,
                    "plugin_name": plugin_name,
                    "skill_name": normalized_skill,
                    "tree_sha": {"$ne": None},
                }
            ),
            {"$set": {"tree_sha": None, "tree_sha_digest": None}},
        )

    @_repairs_first
    async def set_skill_state(
        self,
        *,
        author: str,
        plugin_name: str,
        skill_name: str,
        state: str,
        published_branch: str | None = None,
        modified_by: str = "",
    ) -> MongoPluginSkillDocument:
        self._validate_author(author)
        normalized_name = self._normalize(skill_name)
        self._validate_not_empty(plugin_name, "plugin_name")

        now = datetime.now(UTC)
        update_fields: dict[str, object] = {
            "state": state,
            "date_modified": now,
        }
        if state == "published":
            update_fields["published_date"] = now
        if published_branch is not None:
            update_fields["published_branch"] = published_branch
        if modified_by:
            update_fields["modified_by"] = modified_by
        raw = await self._skills_collection.find_one_and_update(
            self._version_filter({"author": author, "plugin_name": plugin_name, "skill_name": normalized_name}),
            {"$set": update_fields},
            return_document=ReturnDocument.AFTER,
        )
        if raw is None:
            raise SkillNotFoundError(f"Skill '{skill_name}' not found in plugin '{plugin_name}' for author '{author}'")
        return MongoPluginSkillDocument.from_mongo_dict(raw)

    @_repairs_first
    async def delete_skill(self, *, author: str, plugin_name: str, skill_name: str, modified_by: str = "") -> bool:
        """Delete the skill with its resources and scripts. ``modified_by`` is ignored by design: this store keeps no
        record of deletions; ``HistoryTrackingPluginSkillStore`` records the actor."""
        self._validate_author(author)
        normalized_name = self._normalize(skill_name)
        self._validate_not_empty(plugin_name, "plugin_name")

        filter_base = self._version_filter(
            {"author": author, "plugin_name": plugin_name, "skill_name": normalized_name}
        )
        await self._resources_collection.delete_many(filter_base)
        if self._script_content_store is None:
            await self._scripts_collection.delete_many(filter_base)
        else:
            # Delete one document at a time so each ref is collected exactly as its document goes: a save that
            # lands mid-delete either replaces the ref before we take the document (and retires the old one itself)
            # or after (and recreates the script), never in between.
            while (removed := await self._scripts_collection.find_one_and_delete(filter_base)) is not None:
                await self._delete_content_best_effort(ref=removed.get("content_ref"))

        result = await self._skills_collection.delete_one(filter_base)
        return result.deleted_count > 0

    @_repairs_first
    async def skill_exists(self, *, author: str, plugin_name: str | None = None, skill_name: str) -> bool:
        self._validate_author(author)
        normalized_name = self._normalize(skill_name)
        query: dict[str, object] = {"author": author, "skill_name": normalized_name}
        if plugin_name:
            query["plugin_name"] = plugin_name
        count = await self._skills_collection.count_documents(self._version_filter(query), limit=1)
        return count > 0

    # --- Resource write operations -------------------------------------------

    @_repairs_first
    async def save_resource(
        self,
        *,
        author: str,
        plugin_name: str,
        skill_name: str,
        resource_name: str,
        content: str,
        modified_by: str = "",
        folder: str | None = None,
        path: str | None = None,
    ) -> MongoPluginResourceDocument:
        self._validate_author(author)
        normalized_skill = self._normalize(skill_name)
        self._validate_not_empty(plugin_name, "plugin_name")
        self._validate_not_empty(resource_name.strip(), "resource_name")

        await self._clear_tree_sha(author=author, plugin_name=plugin_name, normalized_skill=normalized_skill)
        path = path.strip() if isinstance(path, str) and path.strip() else ""
        if not path:
            folder = await self._ensure_skill_folder(
                author=author, plugin_name=plugin_name, skill_name=normalized_skill, folder=folder
            )
            path = build_resource_path(
                plugin_name=plugin_name,
                skill_name=normalized_skill,
                resource_name=resource_name.strip(),
                folder=folder,
            )
        now = datetime.now(UTC)
        effective_modified_by = modified_by or author
        sv = self.SCHEMA_VERSION_FIELD

        raw = await self._resources_collection.find_one_and_update(
            self._version_filter(
                {
                    "author": author,
                    "plugin_name": plugin_name,
                    "skill_name": normalized_skill,
                    "resource_name": resource_name.strip(),
                }
            ),
            {
                "$set": {
                    "content": content,
                    "path": path,
                    "modified_by": effective_modified_by,
                    "date_modified": now,
                    **dict(zip(("digest", "size"), self._digest_and_size(content), strict=True)),
                },
                "$setOnInsert": {
                    "author": author,
                    "plugin_name": plugin_name,
                    "skill_name": normalized_skill,
                    "resource_name": resource_name.strip(),
                    sv: self._schema_version,
                    "date_created": now,
                },
            },
            upsert=True,
            return_document=ReturnDocument.AFTER,
        )
        return MongoPluginResourceDocument.from_mongo_dict(raw)

    @_repairs_first
    async def delete_resource(
        self,
        *,
        author: str,
        plugin_name: str,
        skill_name: str,
        resource_name: str,
        modified_by: str = "",
    ) -> bool:
        """Delete one resource. ``modified_by`` is ignored by design (see :meth:`delete_skill`)."""
        self._validate_author(author)
        normalized_skill = self._normalize(skill_name)
        await self._clear_tree_sha(author=author, plugin_name=plugin_name, normalized_skill=normalized_skill)
        result = await self._resources_collection.delete_one(
            self._version_filter(
                {
                    "author": author,
                    "plugin_name": plugin_name,
                    "skill_name": normalized_skill,
                    "resource_name": resource_name.strip(),
                }
            )
        )
        return result.deleted_count > 0

    @_repairs_first
    async def read_resource(
        self,
        *,
        author: str,
        plugin_name: str | None = None,
        skill_name: str,
        resource_name: str,
    ) -> str:
        self._validate_author(author)
        normalized_skill = self._normalize(skill_name)
        query: dict[str, object] = {
            "author": author,
            "skill_name": normalized_skill,
            "resource_name": resource_name.strip(),
        }
        if plugin_name:
            query["plugin_name"] = plugin_name
        raw = await self._resources_collection.find_one(self._version_filter(query))
        if raw is None:
            raise SkillNotFoundError(
                f"Resource '{resource_name}' not found in skill '{skill_name}' "
                f"of plugin '{plugin_name}' for author '{author}'"
            )
        return str(raw["content"])

    @_repairs_first
    async def list_resource_names(
        self,
        *,
        author: str,
        plugin_name: str | None = None,
        skill_name: str,
    ) -> Sequence[str]:
        self._validate_author(author)
        normalized_skill = self._normalize(skill_name)
        query: dict[str, object] = {"author": author, "skill_name": normalized_skill}
        if plugin_name:
            query["plugin_name"] = plugin_name
        names: list[str] = []
        async for raw in self._resources_collection.find(self._version_filter(query), {"resource_name": 1}):
            names.append(raw["resource_name"])
        return sorted(names)

    @_repairs_first
    async def list_resource_documents(
        self,
        *,
        author: str,
        plugin_name: str | None = None,
        skill_name: str,
    ) -> Sequence[MongoPluginResourceDocument]:
        self._validate_author(author)
        normalized_skill = self._normalize(skill_name)
        query: dict[str, object] = {"author": author, "skill_name": normalized_skill}
        if plugin_name:
            query["plugin_name"] = plugin_name
        docs: list[MongoPluginResourceDocument] = []
        async for raw in self._resources_collection.find(self._version_filter(query)):
            docs.append(MongoPluginResourceDocument.from_mongo_dict(raw))
        return sorted(docs, key=lambda d: d.resource_name)

    @_repairs_first
    async def resource_exists(
        self,
        *,
        author: str,
        plugin_name: str | None = None,
        skill_name: str,
        resource_name: str,
    ) -> bool:
        self._validate_author(author)
        normalized_skill = self._normalize(skill_name)
        query: dict[str, object] = {
            "author": author,
            "skill_name": normalized_skill,
            "resource_name": resource_name.strip(),
        }
        if plugin_name:
            query["plugin_name"] = plugin_name
        count = await self._resources_collection.count_documents(self._version_filter(query), limit=1)
        return count > 0

    # --- Script write operations ---------------------------------------------

    @_repairs_first
    async def save_script(
        self,
        *,
        author: str,
        plugin_name: str,
        skill_name: str,
        script_name: str,
        content: str,
        modified_by: str = "",
        folder: str | None = None,
        path: str | None = None,
    ) -> MongoPluginScriptDocument:
        self._validate_author(author)
        normalized_skill = self._normalize(skill_name)
        self._validate_not_empty(plugin_name, "plugin_name")
        self._validate_not_empty(script_name.strip(), "script_name")

        await self._clear_tree_sha(author=author, plugin_name=plugin_name, normalized_skill=normalized_skill)
        path = path.strip() if isinstance(path, str) and path.strip() else ""
        if not path:
            folder = await self._ensure_skill_folder(
                author=author, plugin_name=plugin_name, skill_name=normalized_skill, folder=folder
            )
            path = build_script_path(
                plugin_name=plugin_name,
                skill_name=normalized_skill,
                script_name=script_name.strip(),
                folder=folder,
            )
        now = datetime.now(UTC)
        effective_modified_by = modified_by or author
        sv = self.SCHEMA_VERSION_FIELD
        digest, size = self._digest_and_size(content)

        set_fields: dict[str, object] = {
            "path": path,
            "modified_by": effective_modified_by,
            "date_modified": now,
            "digest": digest,
            "size": size,
        }
        update_ops: dict[str, dict[str, object]] = {"$set": set_fields}
        store = self._script_content_store
        new_ref: str | None = None
        if store is not None and self._write_scripts_to_content_store:
            script_key = build_script_content_key(
                author=author, plugin_name=plugin_name, skill_name=normalized_skill, script_name=script_name.strip()
            )
            # A fresh ref per save: nothing else can point at it, so it cannot disturb the content the current
            # metadata references, and the pointer flips atomically with digest/size in the upsert below.
            new_ref = build_script_content_ref(script_key=script_key, digest=digest)
            await store.put(ref=new_ref, content=content)
            set_fields["content_ref"] = new_ref
            update_ops["$unset"] = {"content": ""}
        else:
            set_fields["content"] = content
            if store is not None:
                update_ops["$unset"] = {"content_ref": ""}

        insert_fields: dict[str, object] = {
            "author": author,
            "plugin_name": plugin_name,
            "skill_name": normalized_skill,
            "script_name": script_name.strip(),
            sv: self._schema_version,
            "date_created": now,
        }
        try:
            raw = await self._scripts_collection.find_one_and_update(
                self._version_filter(
                    {
                        "author": author,
                        "plugin_name": plugin_name,
                        "skill_name": normalized_skill,
                        "script_name": script_name.strip(),
                    }
                ),
                {**update_ops, "$setOnInsert": insert_fields},
                upsert=True,
                # With a store the *previous* document is needed: the ref it held is the one this save retires.
                return_document=ReturnDocument.AFTER if store is None else ReturnDocument.BEFORE,
            )
        except Exception:
            if new_ref is not None:  # the metadata never pointed at it, so it is unreferenced
                await self._delete_content_best_effort(ref=new_ref)
            raise
        if store is None:
            return MongoPluginScriptDocument.from_mongo_dict(raw)

        previous = raw  # None when this save created the document
        stored: dict[str, Any] = {**(previous if previous is not None else insert_fields), **set_fields}
        for field in update_ops.get("$unset", {}):
            stored.pop(field, None)
        if previous is not None:
            # This save atomically replaced the pointer, so it alone may delete the content it pointed at.
            await self._delete_content_best_effort(ref=previous.get("content_ref"))
        # With external content the stored document carries no ``content``; the caller already has it.
        return MongoPluginScriptDocument.from_mongo_dict({**stored, "content": content})

    @_repairs_first
    async def delete_script(
        self,
        *,
        author: str,
        plugin_name: str,
        skill_name: str,
        script_name: str,
        modified_by: str = "",
    ) -> bool:
        """Delete one script. ``modified_by`` is ignored by design (see :meth:`delete_skill`)."""
        self._validate_author(author)
        normalized_skill = self._normalize(skill_name)
        await self._clear_tree_sha(author=author, plugin_name=plugin_name, normalized_skill=normalized_skill)
        filter_ = self._version_filter(
            {
                "author": author,
                "plugin_name": plugin_name,
                "skill_name": normalized_skill,
                "script_name": script_name.strip(),
            }
        )
        if self._script_content_store is None:
            return (await self._scripts_collection.delete_one(filter_)).deleted_count > 0
        removed = await self._scripts_collection.find_one_and_delete(filter_)
        if removed is None:
            return False
        await self._delete_content_best_effort(ref=removed.get("content_ref"))
        return True

    @_repairs_first
    async def read_script(
        self,
        *,
        author: str,
        plugin_name: str | None = None,
        skill_name: str,
        script_name: str,
    ) -> str:
        self._validate_author(author)
        normalized_skill = self._normalize(skill_name)
        query: dict[str, object] = {
            "author": author,
            "skill_name": normalized_skill,
            "script_name": script_name.strip(),
        }
        if plugin_name:
            query["plugin_name"] = plugin_name
        raw = await self._scripts_collection.find_one(self._version_filter(query))
        if raw is None:
            raise SkillNotFoundError(
                f"Script '{script_name}' not found in skill '{skill_name}' "
                f"of plugin '{plugin_name}' for author '{author}'"
            )
        return str((await self._hydrate_script_content(raw))["content"])

    @_repairs_first
    async def list_script_names(
        self,
        *,
        author: str,
        plugin_name: str | None = None,
        skill_name: str,
    ) -> Sequence[str]:
        self._validate_author(author)
        normalized_skill = self._normalize(skill_name)
        query: dict[str, object] = {"author": author, "skill_name": normalized_skill}
        if plugin_name:
            query["plugin_name"] = plugin_name
        names: list[str] = []
        async for raw in self._scripts_collection.find(self._version_filter(query), {"script_name": 1}):
            names.append(raw["script_name"])
        return sorted(names)

    @_repairs_first
    async def list_script_documents(
        self,
        *,
        author: str,
        plugin_name: str | None = None,
        skill_name: str,
    ) -> Sequence[MongoPluginScriptDocument]:
        self._validate_author(author)
        normalized_skill = self._normalize(skill_name)
        query: dict[str, object] = {"author": author, "skill_name": normalized_skill}
        if plugin_name:
            query["plugin_name"] = plugin_name
        raws = [raw async for raw in self._scripts_collection.find(self._version_filter(query))]
        docs = [MongoPluginScriptDocument.from_mongo_dict(h) for h in await self._hydrate_script_contents(raws)]
        return sorted(docs, key=lambda d: d.script_name)

    async def _list_script_documents_without_content(
        self, *, author: str, plugin_name: str, skill_name: str
    ) -> list[MongoPluginScriptDocument]:
        """Script metadata only (``content`` stays empty); for manifests, which use just digest and size."""
        query: dict[str, object] = {"author": author, "plugin_name": plugin_name, "skill_name": skill_name}
        docs = [
            MongoPluginScriptDocument.from_mongo_dict(raw)
            async for raw in self._scripts_collection.find(self._version_filter(query))
        ]
        return sorted(docs, key=lambda d: d.script_name)

    @_repairs_first
    async def script_exists(
        self,
        *,
        author: str,
        plugin_name: str | None = None,
        skill_name: str,
        script_name: str,
    ) -> bool:
        self._validate_author(author)
        normalized_skill = self._normalize(skill_name)
        query: dict[str, object] = {
            "author": author,
            "skill_name": normalized_skill,
            "script_name": script_name.strip(),
        }
        if plugin_name:
            query["plugin_name"] = plugin_name
        count = await self._scripts_collection.count_documents(self._version_filter(query), limit=1)
        return count > 0

    # --- Script content (external store) -------------------------------------------------

    @staticmethod
    def _script_key(raw: Mapping[str, Any]) -> str:
        return build_script_content_key(
            author=str(raw["author"]),
            plugin_name=str(raw["plugin_name"]),
            skill_name=str(raw["skill_name"]),
            script_name=str(raw["script_name"]),
        )

    async def _delete_content_best_effort(self, *, ref: object) -> None:
        """Delete the stored content a ``content_ref`` names; failures are logged only.

        Callers have already made ``ref`` unreachable (replaced or removed the pointer to it), so a failure here
        leaves an unreferenced leftover and must never fail an operation that already succeeded.
        """
        if self._script_content_store is None or not isinstance(ref, str):
            return
        try:
            await self._script_content_store.delete(ref=ref)
        except Exception:  # best-effort cleanup must never fail a save or delete that already succeeded
            logger.warning("Could not delete script content %s", ref, exc_info=True)

    async def _hydrate_script_content(self, raw: dict[str, Any]) -> dict[str, Any]:
        """Return ``raw`` with ``content`` filled in, or raise when it cannot be.

        Inline ``content`` wins when present: it is either a document not yet migrated or a write from a pod that
        still stores inline, and in both cases it is at least as new as any stored content. Otherwise the content
        comes from the store entry named by ``content_ref``. Neither (or a ref whose entry is gone) is an error
        rather than an empty string: callers execute or publish this content, and an empty script must never stand
        in for a lost one.
        """
        if raw.get("content") is not None:
            return raw
        ref = raw.get("content_ref")
        if not isinstance(ref, str):
            raise SkillLoaderError(
                f"Script content missing for {self._script_key(raw)}: no inline content and no usable content_ref"
            )
        store = self._script_content_store
        if store is None:
            raise SkillLoaderError(
                f"Script {self._script_key(raw)} keeps its content in an external store (content_ref {ref}) but no "
                "ScriptContentStore is configured"
            )
        content = await store.get(ref=ref)
        if content is not None:
            return {**raw, "content": content}
        # A concurrent save may have replaced the pointer and deleted the old content between our read of the
        # document and this fetch. Re-read the document once and follow it before declaring the content lost.
        current = await self._scripts_collection.find_one({"_id": raw["_id"]}) if "_id" in raw else None
        if current is not None:
            if current.get("content") is not None:
                return dict(current)
            current_ref = current.get("content_ref")
            if isinstance(current_ref, str) and current_ref != ref:
                content = await store.get(ref=current_ref)
                if content is not None:
                    return {**current, "content": content}
        raise SkillLoaderError(f"Script content missing from the content store for {ref}")

    async def _hydrate_script_contents(self, raws: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        """Hydrate many script documents. Fetches are one key at a time, so they run concurrently (bounded)."""
        semaphore = asyncio.Semaphore(SCRIPT_CONTENT_FETCH_CONCURRENCY)

        async def one(raw: dict[str, Any]) -> dict[str, Any]:
            async with semaphore:
                return await self._hydrate_script_content(raw)

        return list(await asyncio.gather(*(one(raw) for raw in raws)))

    @_repairs_first
    async def migrate_inline_script_content(self, *, batch_size: int = DEFAULT_REPAIR_BATCH_SIZE) -> int:
        """Move up to ``batch_size`` scripts' inline ``content`` into the content store; return how many moved.

        Idempotent and safe to run from several pods: the content is stored first, then ``content`` is unset only if
        the document is still the save that was copied (same ``date_modified`` and ``digest``), so a concurrent edit is
        never discarded. Call repeatedly until it
        returns 0. Not invoked automatically.
        """
        store = self._script_content_store
        if store is None:
            return 0
        migrated = 0
        cursor = self._scripts_collection.find(self._version_filter({"content": {"$exists": True}})).limit(batch_size)
        async for raw in cursor:
            content = raw.get("content")
            if not isinstance(content, str):
                continue
            digest, _ = self._digest_and_size(content)
            ref = build_script_content_ref(script_key=self._script_key(raw), digest=digest)
            await store.put(ref=ref, content=content)
            # Match on the save's own markers rather than on ``content``: a near-16 MB script would make a filter
            # that repeats the content too large to send. Every save rewrites date_modified (and digest), so a
            # concurrent edit still makes this a no-op. Missing fields match missing fields (pre-digest documents).
            result = await self._scripts_collection.update_one(
                {"_id": raw["_id"], "date_modified": raw.get("date_modified"), "digest": raw.get("digest")},
                {"$set": {"content_ref": ref}, "$unset": {"content": ""}},
            )
            if result.modified_count:
                migrated += 1
                # A pod that stores inline can leave an older ref beside ``content``; this update replaced it.
                await self._delete_content_best_effort(ref=raw.get("content_ref"))
            else:  # the script changed or vanished meanwhile: our copy was never referenced
                await self._delete_content_best_effort(ref=ref)
        return migrated

    # --- Skill read operations -----------------------------------------------

    @_repairs_first
    async def load_snapshot(
        self, *, author: str, plugin_name: str | None = None, include_staging: bool = False
    ) -> SkillSnapshot:
        self._validate_author(author)
        query: dict[str, object] = {"author": author}
        if plugin_name:
            query["plugin_name"] = plugin_name
        if not include_staging:
            query["state"] = {"$ne": "staging"}
        return await self._build_snapshot(query=self._version_filter(query), owner_label=author)

    @_repairs_first
    async def load_shared_snapshot(
        self, *, plugin_name: str | None = None, include_staging: bool = False
    ) -> SkillSnapshot:
        states = ["published", "staging", "in_review"] if include_staging else ["published"]
        query: dict[str, object] = {"state": {"$in": states}}
        if plugin_name:
            query["plugin_name"] = plugin_name
        return await self._build_snapshot(query=self._version_filter(query), owner_label="shared")

    @_repairs_first
    async def load_all_snapshot(self, *, include_staging: bool = False) -> AllAuthorsSkillSnapshot:
        """Return every author's skills in every state (drafts included), keyed by (author, plugin, name).

        Callers must authorize this themselves; it deliberately has no author filter.

        Unbounded: loads every skill document plus all resources and scripts of those skills. For listing, prefer
        ``list_all_summaries_page``.
        """
        query: dict[str, object] = {}
        if not include_staging:
            query["state"] = {"$ne": "staging"}
        docs: list[MongoPluginSkillDocument] = []
        async for raw in self._skills_collection.find(self._version_filter(query)):
            docs.append(MongoPluginSkillDocument.from_mongo_dict(raw))
        details_list = await self._details_for_docs(docs=docs, owner_label="all")
        by_key = {(doc.author, doc.plugin_name, doc.skill_name): detail for doc, detail in details_list}
        ordered = tuple(
            detail.summary for _key, detail in sorted(by_key.items(), key=lambda kv: (kv[0][1], kv[0][2], kv[0][0]))
        )
        return AllAuthorsSkillSnapshot(details_by_key=MappingProxyType(by_key), ordered_summaries=ordered)

    @_repairs_first
    async def list_all_summaries_page(
        self,
        *,
        include_staging: bool = False,
        limit: int = DEFAULT_PAGE_LIMIT,
        cursor: str | None = None,
        plugin_name: str | None = None,
        folder: str | None = None,
        allow_states: Collection[str] | None = None,
    ) -> AllAuthorsSummaryPage:
        """Return one bounded page of every author's skill summaries, without resources or scripts.

        Keyset-paged in ``(plugin_name, skill_name, author)`` order, the same order as ``load_all_snapshot``. Reads at
        most ``limit + 1`` skill documents with ``content`` excluded and never touches the resource or script
        collections, so summaries have ``manifest=None``. Callers must authorize this themselves.

        Raises:
            ValueError: If ``limit`` is below 1.
            InvalidPageCursorError: If ``cursor`` is malformed, from an incompatible version, or was issued under
                different ``include_staging`` or filters.
        """
        page_limit = validate_page_limit(limit=limit)
        fingerprint = filters_fingerprint(
            include_staging=include_staging, plugin_name=plugin_name, folder=folder, allow_states=allow_states
        )
        after = decode_cursor(cursor=cursor, fingerprint=fingerprint) if cursor is not None else None
        query: dict[str, object] = {}
        if plugin_name is not None:
            query["plugin_name"] = plugin_name
        if folder is not None:
            query["folder"] = folder
        if allow_states is not None:
            permitted = set(allow_states) if include_staging else set(allow_states) - {"staging"}
            if not permitted:
                return AllAuthorsSummaryPage(summaries=(), next_cursor=None)
            query["state"] = {"$in": sorted(permitted)}
        elif not include_staging:
            query["state"] = {"$ne": "staging"}
        if after is not None:
            query["$or"] = [
                {"plugin_name": {"$gt": after.plugin_name}},
                {"plugin_name": after.plugin_name, "skill_name": {"$gt": after.skill_name}},
                {"plugin_name": after.plugin_name, "skill_name": after.skill_name, "author": {"$gt": after.author}},
            ]
        docs: list[MongoPluginSkillDocument] = []
        skill_cursor = (
            self._skills_collection.find(self._version_filter(query), {"content": 0})
            .sort(list(self.LISTING_SORT_KEYS))
            .limit(page_limit + 1)
        )
        async for raw in skill_cursor:
            docs.append(MongoPluginSkillDocument.from_mongo_dict(raw))
        has_more = len(docs) > page_limit
        docs = docs[:page_limit]
        summaries = tuple(self._summary_without_manifest(doc=doc) for doc in docs)
        next_cursor = (
            encode_cursor(
                key=SummaryPageKey(docs[-1].plugin_name, docs[-1].skill_name, docs[-1].author),
                fingerprint=fingerprint,
            )
            if has_more
            else None
        )
        return AllAuthorsSummaryPage(summaries=summaries, next_cursor=next_cursor)

    @staticmethod
    def _summary_without_manifest(*, doc: MongoPluginSkillDocument) -> SkillSummary:
        return SkillSummary(
            name=doc.skill_name,
            description=doc.description,
            plugin_name=doc.plugin_name,
            folder=doc.folder,
            path=doc.path,
            state=doc.state,
            source_path=Path(f"mongodb://all/{doc.plugin_name}/{doc.skill_name}"),
            license=None,
            compatibility=None,
            metadata=MongoPluginSkillLoader._summary_metadata(doc=doc),
            allowed_tools=doc.allowed_tools,
            date_modified=doc.date_modified,
            required_external_servers=doc.required_external_servers,
            manifest=None,
            digest=doc.digest,
            tree_sha=doc.current_tree_sha,
        )

    @_repairs_first
    async def get_skill_details(
        self,
        *,
        author: str,
        plugin_name: str | None = None,
        skill_name: str,
    ) -> SkillDetails:
        self._validate_author(author)
        normalized_name = self._normalize(skill_name)
        query: dict[str, object] = {"author": author, "skill_name": normalized_name}
        if plugin_name:
            query["plugin_name"] = plugin_name
        raw = await self._skills_collection.find_one(self._version_filter(query))
        if raw is None:
            raise SkillNotFoundError(f"Skill '{skill_name}' not found in plugin '{plugin_name}' for author '{author}'")
        doc = MongoPluginSkillDocument.from_mongo_dict(raw)
        resources = await self.list_resource_documents(
            author=author, plugin_name=doc.plugin_name, skill_name=normalized_name
        )
        scripts = await self._list_script_documents_without_content(
            author=author, plugin_name=doc.plugin_name, skill_name=normalized_name
        )
        manifest = self._build_manifest(doc=doc, resources=resources, scripts=scripts)
        summary = SkillSummary(
            name=doc.skill_name,
            description=doc.description,
            plugin_name=doc.plugin_name,
            folder=doc.folder,
            path=doc.path,
            state=doc.state,
            source_path=Path(f"mongodb://{author}/{doc.plugin_name}/{doc.skill_name}"),
            license=None,
            compatibility=None,
            metadata=self._summary_metadata(doc=doc),
            allowed_tools=doc.allowed_tools,
            date_modified=doc.date_modified,
            required_external_servers=doc.required_external_servers,
            manifest=manifest,
            digest=doc.digest,
            tree_sha=doc.current_tree_sha,
            frontmatter=self._summary_frontmatter(content=doc.content),
        )
        return SkillDetails(
            summary=summary,
            content=doc.content,
            source_path=summary.source_path,
        )

    # --- Usage tracking -------------------------------------------------------

    @_repairs_first
    async def record_skill_usage(
        self,
        *,
        plugin_name: str,
        skill_name: str,
        user_id: str,
    ) -> MongoPluginSkillUsageDocument:
        doc = MongoPluginSkillUsageDocument(
            plugin_name=plugin_name,
            skill_name=skill_name,
            author=user_id,
        )
        data = doc.to_mongo_dict()
        data[self.SCHEMA_VERSION_FIELD] = self._schema_version
        await self._usage_collection.insert_one(data)
        return doc

    @_repairs_first
    async def get_skill_usage_count(self, *, skill_name: str) -> int:
        return int(await self._usage_collection.count_documents(self._version_filter({"skill_name": skill_name})))

    @_repairs_first
    async def get_skill_usage_counts(self, *, skill_names: Sequence[str]) -> Mapping[str, int]:
        if not skill_names:
            return {}
        pipeline: list[dict[str, Any]] = [
            {"$match": {self.SCHEMA_VERSION_FIELD: self._schema_version, "skill_name": {"$in": list(skill_names)}}},
            {"$group": {"_id": "$skill_name", "count": {"$sum": 1}}},
        ]
        counts: dict[str, int] = {name: 0 for name in skill_names}
        async for doc in self._usage_collection.aggregate(pipeline):
            counts[doc["_id"]] = int(doc["count"])
        return counts

    # --- Snapshot builder ----------------------------------------------------

    async def _build_snapshot(self, *, query: dict[str, object], owner_label: str) -> SkillSnapshot:
        docs: list[MongoPluginSkillDocument] = []
        async for raw in self._skills_collection.find(query):
            docs.append(MongoPluginSkillDocument.from_mongo_dict(raw))

        details_list = await self._details_for_docs(docs=docs, owner_label=owner_label)
        details_map: dict[str, SkillDetails] = {}
        for _doc, detail in details_list:
            details_map[detail.name] = detail
        ordered = tuple(sorted((d.summary for _doc, d in details_list), key=lambda s: s.name))
        return SkillSnapshot(
            details_by_name=MappingProxyType(details_map),
            ordered_summaries=ordered,
        )

    async def _details_for_docs(
        self, *, docs: Sequence[MongoPluginSkillDocument], owner_label: str
    ) -> list[tuple[MongoPluginSkillDocument, SkillDetails]]:
        """Attach manifests (resources + scripts digests) and build ``SkillDetails`` for each skill document."""
        authors = sorted({doc.author for doc in docs})
        skill_names = sorted({doc.skill_name for doc in docs})

        resources_by_key: dict[tuple[str, str, str], list[MongoPluginResourceDocument]] = defaultdict(list)
        async for raw in self._resources_collection.find(
            self._version_filter({"author": {"$in": authors}, "skill_name": {"$in": skill_names}})
        ):
            rdoc = MongoPluginResourceDocument.from_mongo_dict(raw)
            resources_by_key[(rdoc.author, rdoc.plugin_name, rdoc.skill_name)].append(rdoc)

        scripts_by_key: dict[tuple[str, str, str], list[MongoPluginScriptDocument]] = defaultdict(list)
        # Manifests need only digest and size, so script content is deliberately not fetched here.
        async for raw in self._scripts_collection.find(
            self._version_filter({"author": {"$in": authors}, "skill_name": {"$in": skill_names}})
        ):
            sdoc = MongoPluginScriptDocument.from_mongo_dict(raw)
            scripts_by_key[(sdoc.author, sdoc.plugin_name, sdoc.skill_name)].append(sdoc)

        results: list[tuple[MongoPluginSkillDocument, SkillDetails]] = []

        for doc in docs:
            manifest = self._build_manifest(
                doc=doc,
                resources=resources_by_key.get((doc.author, doc.plugin_name, doc.skill_name), []),
                scripts=scripts_by_key.get((doc.author, doc.plugin_name, doc.skill_name), []),
            )
            summary = SkillSummary(
                name=doc.skill_name,
                description=doc.description,
                plugin_name=doc.plugin_name,
                folder=doc.folder,
                path=doc.path,
                state=doc.state,
                source_path=Path(f"mongodb://{owner_label}/{doc.plugin_name}/{doc.skill_name}"),
                license=None,
                compatibility=None,
                metadata=self._summary_metadata(doc=doc),
                allowed_tools=doc.allowed_tools,
                date_modified=doc.date_modified,
                required_external_servers=doc.required_external_servers,
                manifest=manifest,
                digest=doc.digest,
                tree_sha=doc.current_tree_sha,
                frontmatter=self._summary_frontmatter(content=doc.content),
            )
            detail = SkillDetails(
                summary=summary,
                content=doc.content,
                source_path=summary.source_path,
            )
            results.append((doc, detail))
        return results

    # --- Helpers -------------------------------------------------------------

    async def _resolve_skill_folder(
        self,
        *,
        author: str,
        plugin_name: str,
        skill_name: str,
    ) -> str | None:
        """Look up the parent skill's stored folder value."""
        doc = await self._skills_collection.find_one(
            self._version_filter({"author": author, "plugin_name": plugin_name, "skill_name": skill_name}),
            {"folder": 1},
        )
        if doc:
            raw_folder = doc.get("folder")
            return normalize_folder(raw_folder if isinstance(raw_folder, str) else None)
        return None

    async def _ensure_skill_folder(
        self,
        *,
        author: str,
        plugin_name: str,
        skill_name: str,
        folder: str | None,
    ) -> str | None:
        """Normalize ``folder``; fall back to the parent skill's stored folder when empty."""
        resolved = normalize_folder(folder)
        if resolved is not None:
            return resolved
        return await self._resolve_skill_folder(author=author, plugin_name=plugin_name, skill_name=skill_name)

    @staticmethod
    def _normalize(value: str) -> str:
        return normalize_skill_name(value=value)

    @staticmethod
    def _validate_author(author: str) -> None:
        if not author or not author.strip():
            raise ValueError("author must be a non-empty string")

    @staticmethod
    def _validate_not_empty(value: str, field_name: str) -> None:
        if not value or not value.strip():
            raise ValueError(f"{field_name} must be a non-empty string")

    @staticmethod
    def _digest_and_size(content: str) -> tuple[str, int]:
        return content_digest_and_size(content)

    @staticmethod
    def _build_manifest(
        *,
        doc: MongoPluginSkillDocument,
        resources: Sequence[MongoPluginResourceDocument],
        scripts: Sequence[MongoPluginScriptDocument],
    ) -> tuple[ManifestFileEntry, ...] | Literal["dynamic"] | None:
        if doc.is_dynamic:
            return "dynamic"
        if doc.digest is None or doc.size is None:
            return None

        entries: list[ManifestFileEntry] = [ManifestFileEntry(path="SKILL.md", digest=doc.digest, size=doc.size)]
        for resource in resources:
            if resource.digest is None or resource.size is None:
                return None
            entries.append(
                ManifestFileEntry(
                    path=f"references/{resource.resource_name}", digest=resource.digest, size=resource.size
                )
            )
        for script in scripts:
            if script.digest is None or script.size is None:
                return None
            entries.append(
                ManifestFileEntry(path=f"scripts/{script.script_name}", digest=script.digest, size=script.size)
            )
        return tuple(sorted(entries, key=lambda entry: entry.path))

    @staticmethod
    def _extract_metadata(*, content: str) -> dict[str, str]:
        """The frontmatter ``metadata`` mapping (string keys to string values, parsed by ``skills_ref``), limited to
        what is safe to store and republish.

        Keys the system owns, keys Mongo cannot store as field names (empty, containing ``.`` or starting with ``$``),
        and oversized keys or values are dropped, and at most ``MAX_METADATA_ENTRIES`` entries are kept.
        """
        try:
            frontmatter, _ = parse_frontmatter(content)
        except ParseError as e:
            logger.debug("Failed to parse YAML frontmatter in skill content: %s", e)
            return {}
        raw = frontmatter.get("metadata")
        if not isinstance(raw, dict):
            return {}
        cleaned: dict[str, str] = {}
        for raw_key, raw_value in raw.items():
            key, value = str(raw_key), str(raw_value)
            # Log the key name only, never the value; the key is truncated since it is caller-supplied.
            shown_key = key[:MAX_METADATA_KEY_LENGTH]
            if (
                not key
                or "." in key
                or key.startswith("$")
                or key in SYSTEM_METADATA_KEYS
                or len(key) > MAX_METADATA_KEY_LENGTH
                or len(value) > MAX_METADATA_VALUE_LENGTH
            ):
                logger.debug("Dropping skill metadata key %r (reserved, unsafe, or over size bounds)", shown_key)
                continue
            if len(cleaned) >= MAX_METADATA_ENTRIES:
                logger.debug(
                    "Dropping skill metadata key %r (over the %d entry limit)",
                    shown_key,
                    MAX_METADATA_ENTRIES,
                )
                continue
            cleaned[key] = value
        return cleaned

    @staticmethod
    def _summary_metadata(*, doc: MongoPluginSkillDocument) -> dict[str, object]:
        """Frontmatter metadata plus the system keys. System keys win: ``user_id`` is used for authorization."""
        return {
            **{key: value for key, value in (doc.metadata or {}).items() if key not in SYSTEM_METADATA_KEYS},
            "source": "mongodb",
            "user_id": doc.author,
            "plugin_name": doc.plugin_name,
        }

    @staticmethod
    def _summary_frontmatter(*, content: str) -> dict[str, object] | None:
        """The leading ``---`` YAML mapping of SKILL.md content as JSON-native values.

        ``None`` if absent, unparseable, not a mapping or too large. Never raises: one bad stored document
        must not fail a snapshot. PyYAML raises ``ValueError`` for ``2024-02-30`` and
        ``RecursionError`` for deep nesting, so every failure maps to ``None``; only the exception type is
        logged, as YAML error messages quote the content.
        """
        match = _FRONTMATTER_RE.match(content)
        if match is None:
            return None
        try:
            loaded = yaml.safe_load(match.group(1))
            return json_safe_frontmatter(frontmatter=loaded) if isinstance(loaded, dict) else None
        except Exception as e:  # noqa: BLE001  # any failure means no frontmatter, never a failed snapshot
            logger.debug("Failed to parse YAML frontmatter in skill content: %s", type(e).__name__)
            return None

    @staticmethod
    def _extract_description(content: str) -> str:
        match = _FRONTMATTER_RE.match(content)
        if match:
            try:
                frontmatter = yaml.safe_load(match.group(1))
                if isinstance(frontmatter, dict):
                    desc = frontmatter.get("description", "")
                    if isinstance(desc, str) and desc.strip():
                        return desc.strip()
            except yaml.YAMLError as e:
                logger.debug("Failed to parse YAML frontmatter in skill content: %s", e)

        for line in content.splitlines():
            stripped = line.strip().lstrip("#").strip()
            if stripped:
                return stripped[:200]

        return "Plugin skill"

    # --- Plugin catalog -------------------------------------------------------

    @_repairs_first
    async def save_plugin(
        self,
        *,
        plugin_name: str,
        description: str,
        skills: Sequence[str],
        mcp_servers: Sequence[dict[str, object]],
        mcp_servers_skipped: Sequence[dict[str, object]] = (),
    ) -> MongoPluginDefinitionDocument:
        """Upsert a plugin definition document."""
        now = datetime.now(UTC)
        sv = self.SCHEMA_VERSION_FIELD
        if mcp_servers_skipped:
            logger.error(
                "save_plugin: upserting plugin '%s' to collection '%s' -- "
                "%d MCP server(s) skipped for unresolved ${ENV_VAR} references: %s",
                plugin_name,
                self._plugins_collection.name,
                len(mcp_servers_skipped),
                [s.get("server_key") for s in mcp_servers_skipped],
            )
        else:
            logger.info(
                "save_plugin: upserting plugin '%s' to collection '%s'",
                plugin_name,
                self._plugins_collection.name,
            )
        raw = await self._plugins_collection.find_one_and_update(
            self._version_filter({"plugin_name": plugin_name}),
            {
                "$set": {
                    "description": description,
                    "skills": list(skills),
                    "mcp_servers": [dict(s) for s in mcp_servers],
                    "mcp_servers_skipped": [dict(s) for s in mcp_servers_skipped],
                    "date_modified": now,
                },
                "$setOnInsert": {
                    "plugin_name": plugin_name,
                    sv: self._schema_version,
                    "date_created": now,
                },
            },
            upsert=True,
            return_document=ReturnDocument.AFTER,
        )
        if raw is None:
            raise SkillLoaderError(f"save_plugin: upsert returned no document for plugin '{plugin_name}'")
        return MongoPluginDefinitionDocument.from_mongo_dict(raw)

    @_repairs_first
    async def plugin_exists(self, *, plugin_name: str) -> bool:
        """Return True if a plugin definition exists for the given name."""
        count = await self._plugins_collection.count_documents(
            self._version_filter({"plugin_name": plugin_name}), limit=1
        )
        return count > 0

    @_repairs_first
    async def list_plugins(self) -> Sequence[MongoPluginDefinitionDocument]:
        """Return all plugin definitions for the current schema version, skipping malformed documents."""
        cursor = self._plugins_collection.find(self._version_filter({})).sort("plugin_name", 1)
        results: list[MongoPluginDefinitionDocument] = []
        async for doc in cursor:
            try:
                results.append(MongoPluginDefinitionDocument.from_mongo_dict(doc))
            except (KeyError, ValueError) as exc:
                logger.warning(
                    "list_plugins: skipping malformed plugin document _id=%s: %s",
                    doc.get("_id"),
                    exc,
                )
        return results

    @_repairs_first
    async def has_plugins(self) -> bool:
        """Return True if the plugins collection has at least one document for the current schema version."""
        count = await self._plugins_collection.count_documents(self._version_filter({}), limit=1)
        return count > 0
