"""Per-job model pins: refused by default, and the main model that an allowed ``pinned=True`` locks.

A cron job runs on the profile's current main model and walks its fallback chain at fire time.
A per-job ``model`` / ``provider`` / ``base_url`` (or ``pinned=True``) takes the job off that chain:
when the pinned provider is out of credits or quota the run has nowhere to go. So every write
path refuses a pin unless the caller passes ``allow_model_pin=True`` (the CLI's
``--allow-model-pin``, an operator-only lane; the agent tool never sets it). Clearing a pin is
always allowed."""

from __future__ import annotations

import contextlib
from typing import Any, Mapping, Optional

from hermes_constants import get_hermes_home

PIN_FIELDS = ("model", "provider", "base_url")

MODEL_PIN_REFUSED = (
    "Cron jobs do not take a per-job model, provider or endpoint: every job runs on the "
    "profile's main model and falls back through its configured chain when a provider is out "
    "of credits or quota. Leave model/provider/base_url unset (an empty value clears an "
    "existing pin). An operator who really needs a pin can pass --allow-model-pin to "
    "`hermes cron create`/`hermes cron edit`."
)


def _has_value(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def requests_model_pin(fields: Mapping[str, Any]) -> bool:
    """True when *fields* would set (not clear) a per-job route: a non-empty model, provider or
    base_url, or ``pinned=True``. ``pinned=False`` and empty values clear a pin and never count."""
    return any(_has_value(fields.get(key)) for key in PIN_FIELDS) or bool(fields.get("pinned"))


def pin_changes(stored: Mapping[str, Any], updates: Mapping[str, Any]) -> dict[str, Any]:
    """The pin fields *updates* would actually change on the *stored* job. Re-sending a stored
    value (a dashboard form PUTs every field) changes nothing and is not a new pin, so an
    unrelated edit of a legacy pinned job still saves."""
    def norm(value: Any) -> str:
        return str(value).strip().rstrip("/") if isinstance(value, str) else ""

    changed: dict[str, Any] = {
        key: updates[key] for key in PIN_FIELDS
        if key in updates and norm(updates[key]) != norm(stored.get(key))
    }
    # ``pinned=True`` on a job that already carries a model is a no-op (cron.jobs._apply_pin_update).
    if "pinned" in updates and not (updates["pinned"] and norm(stored.get("model"))):
        changed["pinned"] = updates["pinned"]
    return changed


def refuse_model_pin(fields: Mapping[str, Any], *, allow_model_pin: bool) -> None:
    """Raise ``ValueError(MODEL_PIN_REFUSED)`` when *fields* set a pin the caller may not set."""
    if not allow_model_pin and requests_model_pin(fields):
        raise ValueError(MODEL_PIN_REFUSED)


def _main_model_pin() -> tuple[Optional[str], Optional[str]]:
    """``(provider, model)`` the main agent runs on right now (``model.default`` + the provider it
    resolves to), for ``pinned=True`` jobs: the lock is a plain per-job pin, so the scheduler needs
    no second precedence axis. ``(None, None)`` when nothing is configured (the job stays unpinned).

    ``ValueError`` when the config backend cannot serve the profile (``ConfigBackendUnavailable``):
    answering "nothing configured" would silently drop the lock the caller asked for, so the
    create/update is refused like any other invalid input, and the caller's process lives on."""
    from cron.jobs import _normalize_job_optional_text  # late: the facade imports this module
    from hermes_cli.config_backend import ConfigBackendUnavailable, config_exists
    from hermes_cli.config_effective import load_user_config_effective
    cfg_path = get_hermes_home() / "config.yaml"
    try:
        cfg = load_user_config_effective(cfg_path) if config_exists(cfg_path) else {}
    except ConfigBackendUnavailable as exc:
        raise ValueError(f"cannot pin the job to the main model: {exc.code}") from exc
    model_cfg = cfg.get("model") or {}
    model = model_cfg.get("default") or model_cfg.get("model") if isinstance(model_cfg, dict) else model_cfg
    model = _normalize_job_optional_text(model)
    if not model:
        return None, None
    provider = None
    with contextlib.suppress(Exception):
        from hermes_cli.runtime_provider import resolve_runtime_provider
        runtime = resolve_runtime_provider(requested=None)
        provider = _normalize_job_optional_text(runtime.get("provider"))
        if provider and provider.lower() == "custom":
            requested = _normalize_job_optional_text(runtime.get("requested_provider"))
            from hermes_cli.runtime_provider import canonical_custom_identity
            from hermes_cli.runtime_provider_custom import _get_named_custom_provider

            if requested and requested.lower() not in {"custom", "auto"} and _get_named_custom_provider(requested) is None:
                # The resolver was asked for a route no configured entry names (a detected llama-server,
                # an ``ollama``/``vllm`` alias): that name replays the same route; bare ``custom`` would
                # not (#158383), and an entry that merely shares the URL holds another key.
                provider = requested
            else:
                # Bare "custom" is the billing class shared by every named entry — pinning it loses the
                # identity, and replaying it falls through the ladder to OpenRouter (#109765). Pin the
                # durable identity, the same lookup session persistence heals with.
                with contextlib.suppress(Exception):
                    provider = canonical_custom_identity(
                        base_url=str(runtime.get("base_url") or ""),
                        config_provider=str(requested or ""),
                        requested=str(requested or ""),
                    ) or provider
    return (provider.lower() if provider else None), model
