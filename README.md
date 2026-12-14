# langchain-ai-skills-framework

## Overview
- langchain-ai-skills-framework loads Agent Skills from `SKILL.md` files and serves them via LangChain tools.
- Skills come from two sources:
  - **Plugin marketplace** (`MarketplaceDirectoryLoader`) — shared skills loaded from filesystem or GitHub, organized as `plugins/<plugin>/skills/<skill>/SKILL.md`.
  - **User-persisted skills** (`MongoPluginSkillLoader`) — stored in MongoDB across three collections (`plugin_skills`, `plugin_references`, `plugin_scripts`).
- `CompositeSkillLoader` merges both sources with precedence: user → shared DB → marketplace.
- All skill tools are scoped by `plugin_name`.

## Skill authoring
- See `docs/skill-authoring.md` for required frontmatter, naming rules, and examples.

## GitHub authentication for remote plugins
- When `PLUGINS_MARKETPLACE` uses `github://...`, provide a token via `SKILLS_GITHUB_TOKEN` (preferred) or `GITHUB_TOKEN` (fallback).
- `SkillSummary.tree_sha` is the git tree SHA of the skill's whole directory (what `git rev-parse <commit>:plugins/<plugin>/skills/<skill>` prints; it covers `references/` and `scripts/`, unlike `digest`). For `github://` marketplaces each snapshot build makes two GitHub REST calls (resolve the ref to a commit, then read that commit's git tree) with a 30 second timeout and up to 3 attempts, using the same token. The calls share a 60 second total budget (30 seconds per request, up to 3 attempts, `Retry-After` honoured), because the lookup runs while the snapshot is built. A skill's value is set only when its downloaded file paths and contents match that commit; file modes come from git and are not checked. Otherwise, and on any lookup failure or for a local-directory marketplace, it is `None` (unknown) and nothing else changes; each build logs how many skills have a value. `SkillSync` stores it on the `plugin_skills` document of the skills it syncs (`tree_sha`, no schema version change; older documents read as `None`). A writer still on an older library version can change a document without updating the stamp, so treat it as current only once every writer of the collection has upgraded.
- `${ENV_VAR}` in a plugin's `.mcp.json` `url`, `headers`, `command`, `args` and `env` is expanded from the process environment at sync. Set `PLUGINS_MARKETPLACE_ENV_EXPANSION_INCLUDE` (comma-separated plugin names) to limit that to the listed plugins: any other plugin keeps the placeholder verbatim, so it cannot read a service secret by naming it. Unset means every plugin may expand (the default, unchanged); set to an empty string means none may. Plugins are matched by the name in the marketplace's `marketplace.json` (or the plugin directory name), so the allowlist is only as strong as write access to the marketplace: keep it operator-controlled. Names are matched the way `PLUGINS_MARKETPLACE_INCLUDE` matches them (case-insensitive; `_` and spaces equal `-`). Turning the allowlist on does not clear values already expanded and stored by earlier syncs (the `plugins` collection and the marketplace snapshot cache): call `reload_plugins` after changing it, and rotate any secret an unlisted plugin could have read.
- Per-variable allowlist (additive): a host service can pass `env_expansion_variables` (a mapping of plugin name to the `frozenset` of exact variable names that plugin may expand) to `MarketplacePluginManager`, or to `LangchainAISkillsFrameworkContainerFactory.register_services_in_container(container=..., env_expansion_variables=...)`. The framework does not read any file for it; the host builds the map and may fill it in after the loader is built, because the mapping is held by reference and read on every snapshot build (never copied); a snapshot built before the fill is not rebuilt automatically, so call `reload_plugins` after filling it (names are matched like `PLUGINS_MARKETPLACE_INCLUDE`). A plugin listed in `PLUGINS_MARKETPLACE_ENV_EXPANSION_INCLUDE` is fully trusted and expands any variable, exactly as before. A plugin not in that list but present in the map expands only its listed variables; every other `${VAR}` in its `url`, `headers`, `command`, `args` and `env` stays verbatim and a warning logs the plugin and the variable name (never a value). A plugin in neither expands nothing when `PLUGINS_MARKETPLACE_ENV_EXPANSION_INCLUDE` is set; when it is unset, such a plugin still expands everything unless the map has an entry for it, in which case the map restricts it. Only the braced `${VAR}` form is ever expanded; a bare `$VAR` is left as written. Default `None` changes nothing.
- Expected GitHub directory format: `github://<owner>/<repo>/<path>?ref=<branch>` (for example: `github://my-org/ai-plugin-marketplace/plugins?ref=main`).
- Supported token types: fine-grained Personal Access Token (PAT) and GitHub App installation token.
- Recommended usage:
  - Local development: fine-grained PAT scoped to the required repositories.
  - CI (GitHub Actions): workflow `GITHUB_TOKEN` when permissions are sufficient.
  - Long-running services: short-lived GitHub App installation tokens.

## Quick start
- `make init` – initialize the local dev environment.
- `make up` – start the dev container.
- `make run-pre-commit` – run lint/type/security suite.
- `make tests` – run dockerized pytest.
- `make build` – build sdist/wheel packages.
