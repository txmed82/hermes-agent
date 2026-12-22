"""New-release discovery for the subscription pickers (Anthropic, ChatGPT/Codex, Google AI Ultra).

Their static lists are written by hand, so a model launched after the last edit was missing until someone
added it. The models.dev registry Hermes already keeps on disk (refreshed in the background, 4 h TTL)
fills that gap without a code change and without a network call here.

Only models released on or after the newest one the provider is known to serve are added. An older registry
model that the provider's own list leaves out was left out on purpose: the Ultra endpoint answers 400 for
``gemini-3.8-flash`` and ``gemini-4-argon`` and serves ``gemini-helium``, which shipped after its list was
written (probed 2026-12-22).

Codex takes no registry rows: its live catalog is account-scoped and complete, and every id outside it
answers 400 ``model_not_in_accessible_catalog``. A new GPT release reaches that catalog by itself.
"""

from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)

# Picker provider -> (models.dev provider, id prefix its endpoint serves).
_REGISTRY_SOURCES: dict[str, tuple[str, str]] = {
    "anthropic": ("anthropic", "claude-"),
    "google-ai-ultra": ("google", "gemini-"),
}
_SUBSCRIPTION_PICKERS = frozenset({*_REGISTRY_SOURCES, "openai-codex"})
_UNRELEASED_STATUSES = frozenset({"alpha", "beta", "deprecated"})
_NON_CHAT_RE = re.compile(r"(?:^|-)(?:embeddings?|tts|image)(?:-|$)", re.IGNORECASE)
_DATE_SUFFIX_RE = re.compile(r"-(?:\d{8}|\d{4}-\d{2}-\d{2})$")


def _registry_releases(provider: str, rows: list[str]) -> list[str]:
    """Agentic registry models at least as new as the newest of *rows*, newest first."""
    source = _REGISTRY_SOURCES.get(provider)
    if source is None:
        return []
    from agent.models_dev import fetch_models_dev, list_agentic_models

    registry, prefix = source
    entry = fetch_models_dev(allow_network=False).get(registry)
    models = entry.get("models") if isinstance(entry, dict) else None
    if not isinstance(models, dict):
        return []

    def released(model: str) -> str:
        row = models.get(model)
        return str(row.get("release_date") or "") if isinstance(row, dict) else ""

    newest = max((released(m) for m in rows), default="")
    if not newest:  # nothing to compare against: never dump the whole registry into the picker
        return []
    fresh = [
        m for m in list_agentic_models(registry, allow_network=False)
        if m.startswith(prefix) and released(m) >= newest and models[m].get("status") not in _UNRELEASED_STATUSES
    ]
    return sorted(fresh, key=released, reverse=True)


def with_new_releases(provider: str, rows: list[str]) -> list[str]:
    """*rows* plus newly released models, minus non-chat ids and dated snapshots of a listed alias.

    Unchanged for every other provider and for an empty list. Keeps the list subclass, so a curated
    fallback stays marked as one.
    """
    if provider not in _SUBSCRIPTION_PICKERS or not rows:
        return rows
    try:
        fresh = _registry_releases(provider, rows)
    except Exception:
        logger.debug("new-release lookup failed for %s", provider, exc_info=True)
        fresh = []
    merged = list(dict.fromkeys([*rows, *fresh]))
    listed = set(merged)

    def is_shadowed_snapshot(model: str) -> bool:
        alias = _DATE_SUFFIX_RE.sub("", model)
        return alias != model and alias in listed

    return type(rows)(m for m in merged if not _NON_CHAT_RE.search(m) and not is_shadowed_snapshot(m))
