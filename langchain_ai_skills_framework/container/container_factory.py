import logging
from collections.abc import Mapping
from typing import cast

from key_value.aio.stores.base import BaseStore
from key_value.aio.stores.mongodb import MongoDBStore
from simple_container.container.interfaces import IContainer
from simple_container.container.simple_container import ContainerError, SimpleContainer
from simple_container.environment.environment_variables import EnvironmentVariables

from langchain_ai_skills_framework.executors.script_executor_protocol import (
    ScriptExecutorProtocol,
)
from langchain_ai_skills_framework.github.repository_revision_source import GithubRepositoryRevisionSource
from langchain_ai_skills_framework.github.token_provider import (
    GitHubAppTokenProvider,
    GitHubTokenProvider,
    StaticTokenProvider,
)
from langchain_ai_skills_framework.loaders.composite_skill_loader import (
    CompositeSkillLoader,
)
from langchain_ai_skills_framework.loaders.github_directory_downloader import (
    GithubDirectoryDownloader,
)
from langchain_ai_skills_framework.loaders.marketplace_directory_loader import (
    MarketplaceDirectoryLoader,
)
from langchain_ai_skills_framework.loaders.marketplace_plugin_manager import MarketplacePluginManager
from langchain_ai_skills_framework.loaders.plugin_skill_store import PluginSkillStore
from langchain_ai_skills_framework.loaders.plugin_skill_store_factory import (
    PluginSkillStoreFactory,
)
from langchain_ai_skills_framework.loaders.repository_revision import RepositoryRevisionSource
from langchain_ai_skills_framework.loaders.skill_loader_environment_variables import (
    SkillLoaderEnvironmentVariables,
)
from langchain_ai_skills_framework.loaders.skill_loader_protocol import (
    SkillLoaderProtocol,
)
from langchain_ai_skills_framework.loaders.skill_sync import SkillSync
from langchain_ai_skills_framework.persistence.mongo_database_factory import (
    MongoDatabaseFactory,
)
from langchain_ai_skills_framework.persistence.mongo_database_factory_impl import (
    MongoDatabaseFactoryImpl,
)
from langchain_ai_skills_framework.persistence.mongo_url_helpers import (
    MongoUrlHelpers,
)
from langchain_ai_skills_framework.persistence.script_content_store import (
    ScriptContentStore,
)
from langchain_ai_skills_framework.publishing.github_marketplace_publisher import (
    GitHubMarketplacePublisher,
)

logger = logging.getLogger(__name__)


def _build_key_value_store(*, c: IContainer) -> BaseStore:
    from langchain_ai_skills_framework.environment.environment_variables import (
        LangchainAISkillsFrameworkEnvironmentVariables,
    )

    env = cast(
        LangchainAISkillsFrameworkEnvironmentVariables,
        c.resolve(EnvironmentVariables),
    )

    store_type = env.key_value_store_type

    if store_type == "redis":
        from key_value.aio.stores.redis import RedisStore

        return RedisStore(url=env.redis_url)

    url = MongoUrlHelpers.add_credentials_to_mongo_url(
        mongo_url=env.mongo_skills_uri,
        username=env.mongo_skills_db_username,
        password=env.mongo_skills_db_password,
    )
    return MongoDBStore(url=url, db_name=env.mongo_skills_db_name)


def _resolve_repository_revision_source(*, c: IContainer) -> RepositoryRevisionSource:
    """Resolve the registered revision source; a host container that never registered one gets the GitHub adapter."""
    try:
        return c.resolve(RepositoryRevisionSource)
    except ContainerError:
        logger.info("No RepositoryRevisionSource registered; using the GitHub REST adapter for skill tree SHAs")
        return GithubRepositoryRevisionSource()


def _build_shared_loader(
    *,
    c: IContainer,
    env_expansion_variables: Mapping[str, frozenset[str]] | None = None,
) -> SkillLoaderProtocol:
    """Build the shared skill loader from the plugin marketplace.

    ``env_expansion_variables`` is the optional per-plugin variable allowlist handed to
    :class:`MarketplacePluginManager` (plugin name to the exact variable names it may expand).
    """
    env_vars = cast(SkillLoaderEnvironmentVariables, c.resolve(EnvironmentVariables))

    snapshot_cache_store: BaseStore | None = None
    try:
        snapshot_cache_store = c.resolve(BaseStore)
    except ContainerError:
        logger.debug("SnapshotCacheStore not available; proceeding without cache.")

    # Read with getattr so a consumer's own EnvironmentVariables without this setting keeps the
    # old behavior (every plugin may expand ${ENV_VAR}).
    env_expansion_include = getattr(env_vars, "plugins_marketplace_env_expansion_include", None)
    plugin_manager = MarketplacePluginManager(
        env_expansion_plugins=None if env_expansion_include is None else frozenset(env_expansion_include),
        env_expansion_variables=env_expansion_variables,
    )

    return MarketplaceDirectoryLoader(
        environment_variables=env_vars,
        plugin_manager=plugin_manager,
        github_directory_downloader=c.resolve(GithubDirectoryDownloader),
        snapshot_cache_store=snapshot_cache_store,
        token_provider=c.resolve(GitHubTokenProvider),
        repository_revision_source=_resolve_repository_revision_source(c=c),
    )


def _resolve_script_executor(*, c: IContainer) -> ScriptExecutorProtocol | None:
    """Resolve a consumer-provided script executor, if one is registered.

    Consuming services opt in by registering ``ScriptExecutorProtocol``
    themselves (e.g. to swap in ``AgentCoreScriptExecutor``) before calling
    ``register_services_in_container``. Absent that, ``CompositeSkillLoader``
    falls back to its own default (``MyScriptExecutor``), so this stays
    backward compatible for consumers that never opt in.
    """
    try:
        executor: ScriptExecutorProtocol = c.resolve(ScriptExecutorProtocol)
        logger.info(
            "Using consumer-registered ScriptExecutorProtocol: %s",
            type(executor).__name__,
        )
        return executor
    except ContainerError:
        logger.debug(
            "No ScriptExecutorProtocol registered by consumer — "
            "CompositeSkillLoader will use its default MyScriptExecutor."
        )
        return None


def _resolve_script_content_store(*, c: IContainer) -> ScriptContentStore | None:
    """Resolve a consumer-provided script content store, if one is registered.

    Consuming services opt in by registering ``ScriptContentStore`` themselves (typically a
    ``KeyValueScriptContentStore`` over their own key-value store) before calling
    ``register_services_in_container``. This is deliberately a different key from ``BaseStore``, which keeps
    resolving to the framework's own key-value store. Absent a registration, script content stays inline in
    ``plugin_scripts`` exactly as before.
    """
    try:
        store: ScriptContentStore = c.resolve(ScriptContentStore)
        logger.info("Using consumer-registered ScriptContentStore: %s", type(store).__name__)
        return store
    except ContainerError:
        logger.debug("No ScriptContentStore registered by consumer — script content stays inline.")
        return None


def _build_token_provider(*, c: IContainer) -> GitHubTokenProvider | None:
    """Build GitHub token provider: App credentials > static PAT > None."""
    env = cast(SkillLoaderEnvironmentVariables, c.resolve(EnvironmentVariables))

    app_id = env.github_app_id
    private_key = env.github_app_private_key
    installation_id = env.github_app_installation_id

    if app_id and private_key and installation_id:
        logger.info("GitHub authentication: using GitHub App (app_id=%s)", app_id)
        return GitHubAppTokenProvider(
            app_id=app_id,
            private_key=private_key,
            installation_id=installation_id,
        )

    token = env.skills_github_token
    if token:
        logger.info("GitHub authentication: using static token (PAT)")
        return StaticTokenProvider(token=token)

    logger.info("GitHub authentication: not configured (marketplace features disabled)")
    return None


def _build_marketplace_publisher(*, c: IContainer) -> GitHubMarketplacePublisher | None:
    env = cast(SkillLoaderEnvironmentVariables, c.resolve(EnvironmentVariables))
    if not env.plugins_marketplace_publish_enabled:
        return None
    marketplace_uri = env.plugins_marketplace
    if not marketplace_uri or not marketplace_uri.startswith("github://"):
        return None

    token_provider: GitHubTokenProvider | None = c.resolve(GitHubTokenProvider)
    if token_provider is None:
        return None

    git_location = GithubDirectoryDownloader.parse_github_uri(marketplace_uri)
    repo = f"{git_location.owner}/{git_location.repository}"

    return GitHubMarketplacePublisher(
        token_provider=token_provider,
        repo=repo,
        base_branch=env.plugins_marketplace_publish_branch,
        use_branch=env.plugins_marketplace_publish_use_branch,
    )


class LangchainAISkillsFrameworkContainerFactory:
    @staticmethod
    def register_services_in_container(
        *,
        container: SimpleContainer,
        env_expansion_variables: Mapping[str, frozenset[str]] | None = None,
    ) -> SimpleContainer:

        container.singleton(
            GitHubTokenProvider,
            lambda c: _build_token_provider(c=c),
        )

        container.singleton(GithubDirectoryDownloader, lambda c: GithubDirectoryDownloader())

        container.singleton(RepositoryRevisionSource, lambda c: GithubRepositoryRevisionSource())

        container.singleton(
            MongoDatabaseFactory,
            lambda c: MongoDatabaseFactoryImpl(
                environment_variables=c.resolve(EnvironmentVariables),  # type: ignore[arg-type]
            ),
        )

        container.singleton(
            BaseStore,
            lambda c: _build_key_value_store(c=c),
        )

        container.singleton(
            PluginSkillStoreFactory,
            lambda c: PluginSkillStoreFactory(
                mongo_database_factory=c.resolve(MongoDatabaseFactory),
                environment_variables=c.resolve(EnvironmentVariables),  # type: ignore[arg-type]
                script_content_store=_resolve_script_content_store(c=c),
            ),
        )

        container.singleton(
            PluginSkillStore,
            lambda c: c.resolve(PluginSkillStoreFactory).create(),
        )

        # Register the shared loader (MarketplaceDirectoryLoader) as a
        # singleton so CompositeSkillLoader and SkillSync share the same
        # instance (avoiding redundant downloads and inconsistent cache state).
        container.singleton(
            MarketplaceDirectoryLoader,
            lambda c: _build_shared_loader(c=c, env_expansion_variables=env_expansion_variables),
        )

        container.singleton(
            CompositeSkillLoader,
            lambda c: CompositeSkillLoader(
                shared_loader=c.resolve(MarketplaceDirectoryLoader),
                user_loader=c.resolve(PluginSkillStore),
                marketplace_publisher=_build_marketplace_publisher(c=c),
                script_executor=_resolve_script_executor(c=c),
            ),
        )

        container.singleton(
            SkillLoaderProtocol,
            lambda c: c.resolve(CompositeSkillLoader),
        )

        container.singleton(
            SkillSync,
            lambda c: SkillSync(
                shared_loader=c.resolve(MarketplaceDirectoryLoader),
                user_store=c.resolve(PluginSkillStore),
            ),
        )

        return container
