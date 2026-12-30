"""Keep the model picker working between a code update on disk and the restart that loads it.

A long-lived process (``hermes serve``, the gateway) whose checkout moved underneath it must not run a
first-time import: the new file meets old cached modules and raises (#86207, #99859). Refusing the whole
picker for that left every client with an empty model list until somebody restarted the process.

So the list this process last built stays in memory. Once the code is skewed the picker gets that list,
marked ``restart_pending``, and a pick from it is resolved on the code this process booted from
(``gateway.code_skew.booted_code_only``). Only what really needs the new code is refused: a model that is
not in the list, a pick that needs a module the update changed and nobody loaded, or a process with no
list yet. ``start_warm_up`` loads those modules and builds the first lists at boot, before the checkout
can move.
"""

from __future__ import annotations

import contextlib
import copy
import importlib
import logging
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from typing import Any, ContextManager, Optional, TypeVar

from gateway import code_skew

logger = logging.getLogger(__name__)

T = TypeVar("T")

# {hermes home: {(explicit_only, include_unconfigured): payload}}, the last good build of each.
_payloads: dict[str, dict[tuple[bool, bool], dict]] = {}
_lock = threading.Lock()

# What the clients ask for: chat pickers (Desktop) list explicit providers only, the others every one.
_WARM_FLAGS = ((True, False), (False, False))
# A first open answers before Nous entitlement and prices are in; the kept list must not stay locked.
_PRICING_WAIT_S = 60.0

# What a pick imports lazily between "resolve this model" and the first request on its provider. A module
# missing here only matters when an update changes it: the pick is then refused, never run half-new.
_SWITCH_MODULES = (
    "agent.agent_runtime_helpers", "agent.agent_runtime_helpers_dead_connections", "agent.anthropic_adapter",
    "agent.anthropic_thinking_replay", "agent.auxiliary_client", "agent.auxiliary_local_runtime",
    "agent.chat_completion_headers", "agent.chat_completion_helpers", "agent.chat_completion_helpers_relay",
    "agent.chat_completion_helpers_tool_calls", "agent.chat_completion_nonstream", "agent.credential_pool",
    "agent.i18n", "agent.model_metadata", "agent.models_dev", "agent.compaction.native_compaction",
    "agent.nous_rate_guard", "agent.opencode_affinity", "agent.output_budget_timeout",
    "agent.prompt_cache_routes", "agent.provider_route_hooks", "agent.reasoning_carriers",
    "agent.route_verdicts",
    "hermes_cli.config", "hermes_cli.config_secret_refs", "hermes_cli.config_worker_save",
    "hermes_cli.context_switch_guard", "hermes_cli.free_tier_bootstrap", "hermes_cli.inventory", "hermes_cli.model_assignment",
    "hermes_cli.model_normalize", "hermes_cli.model_selection_guards", "hermes_cli.model_switch",
    "hermes_cli.model_switch_providers", "hermes_cli.models", "hermes_cli.models_detect",
    "hermes_cli.models_validate", "hermes_cli.observability.shared_metrics_disabled",
    "hermes_cli.observability.shared_metrics_events",
    "hermes_cli.profile_provision", "hermes_cli.providers", "hermes_cli.runtime_provider",
    "hermes_cli.runtime_provider_custom", "hermes_cli.runtime_readiness",
)


class RestartPending(RuntimeError):
    """The request needs the updated code, so this process cannot serve it before its restart."""

    def __init__(self, skew: tuple[str, str], reason: str) -> None:
        self.boot_rev, self.disk_rev = skew
        super().__init__(f"code {self.boot_rev} is running, {self.disk_rev} is on disk: {reason}")


# ── the list ──────────────────────────────────────────────────────────────────────────────────────


def model_options(load_context: Callable[[], Any], *, explicit_only: bool = False, picker_usage: bool = False,
                  include_unconfigured: bool = False, refresh: bool = False) -> dict:
    """``inventory.build_model_options_payload``, or this process's last list while its code is stale.

    Call it inside the profile's scope. Raises ``RestartPending`` when the code is stale and no list was
    built for this profile yet."""
    flags = (bool(explicit_only), bool(include_unconfigured))
    skew = code_skew.detect_code_skew()
    if skew is None:
        from hermes_cli.inventory import build_model_options_payload
        try:
            payload = build_model_options_payload(
                load_context(), explicit_only=flags[0], picker_usage=bool(picker_usage),
                include_unconfigured=flags[1], refresh=bool(refresh))
        except Exception:
            skew = code_skew.detect_code_skew()  # the checkout moved while this list was being built
            if skew is None:
                raise
            logger.warning("model list build failed on updated code; serving the last list", exc_info=True)
        else:
            _remember(flags, payload)
            return payload
    return _last_payload(flags, load_context, skew)


def _home_key() -> str:
    from hermes_constants import hermes_home_key
    return hermes_home_key()


def _remember(flags: tuple[bool, bool], payload: dict) -> None:
    if any(row.get("models") for row in payload.get("providers") or []):
        kept = copy.deepcopy(payload)
        with _lock:
            _payloads.setdefault(_home_key(), {})[flags] = kept


def _last_payload(flags: tuple[bool, bool], load_context: Callable[[], Any], skew: tuple[str, str]) -> dict:
    with _lock:
        built = dict(_payloads.get(_home_key()) or {})
    if not built:
        raise RestartPending(skew, "no model list was built before the update")
    # Another variant of the same profile's list beats no list; keep ``explicit_only`` when possible.
    kept = built.get(flags) or next((p for f, p in built.items() if f[0] == flags[0]), None) or next(iter(built.values()))
    payload = copy.deepcopy(kept)
    try:
        with code_skew.booted_code_only():
            context = load_context()
    except Exception:
        logger.debug("current model unreadable on stale code; keeping the list's own", exc_info=True)
    else:
        _mark_current(payload, str(context.current_provider or ""), str(context.current_model or ""))
    payload["restart_pending"] = True
    return payload


def _names(row: dict) -> set[str]:
    return {str(name).strip().lower() for name in (row.get("slug"), *(row.get("aliases") or ())) if name}


def _mark_current(payload: dict, provider: str, model: str) -> None:
    """Move the checkmark to the route the caller runs now: it can change after the list was built."""
    if model:
        payload["model"] = model
    wanted = provider.strip().lower()
    if not wanted or wanted == str(payload.get("provider") or "").strip().lower():
        return
    payload["provider"] = provider
    rows = payload["providers"]
    if any(wanted in _names(row) for row in rows):
        for row in rows:
            row["is_current"] = wanted in _names(row)


# ── the pick ──────────────────────────────────────────────────────────────────────────────────────


def _is_listed(provider: str, models: Iterable[str]) -> bool:
    wanted, ids = str(provider or "").strip().lower(), {str(m).strip().lower() for m in models if m}
    with _lock:
        payloads = list((_payloads.get(_home_key()) or {}).values())
    return any(wanted in _names(row) and ids & {str(m).strip().lower() for m in row.get("models") or []}
               for payload in payloads for row in payload["providers"])


def require_listed(provider: str, *models: str) -> None:
    """While the code is stale, refuse a model this process never listed (it may only exist in the
    updated catalog, #99859). No-op otherwise."""
    skew = code_skew.detect_code_skew()
    if skew is None:
        return
    if not _is_listed(provider, models):
        raise RestartPending(skew, f"{next(filter(None, models), 'the model')} is not in the current model list")
    _require_switch_modules(skew)


def _require_switch_modules(skew: tuple[str, str]) -> None:
    """Refuse a pick BEFORE anything is resolved or saved when a module its commit needs is not the
    booted one: a commit that already swapped the agent or wrote the config has no clean way back."""
    if missing := load_switch_modules():
        raise RestartPending(skew, f"the switch needs {missing[0]}")


def resolve_pick(resolve: Callable[[], T], requested: str = "", *, listed_only: bool = True) -> T:
    """Run ``resolve`` (a ``switch_model`` call answering a ``ModelSwitchResult``). While the code is
    stale it runs on the booted code only and must land on a listed model, else ``RestartPending``.
    ``listed_only=False``: a swap Hermes makes itself, back to a route it ran or the profile's configured
    one; that is no pick from the list, but it must not import the updated code either.

    Nothing is committed here, so a refusal leaves the session and the config as they were."""
    skew = code_skew.detect_code_skew()
    if skew is None:
        return resolve()
    with _lock:
        has_list = bool(_payloads.get(_home_key()))
    if listed_only and not has_list:
        raise RestartPending(skew, "no model list was built before the update")
    _require_switch_modules(skew)
    with code_skew.booted_code_only() as refused:
        try:
            result: Any = resolve()
        except Exception as exc:
            if not refused:
                raise
            raise RestartPending(skew, f"the switch needs {refused[0]}") from exc
    if refused:  # swallowed inside: the answer was computed without that module
        raise RestartPending(skew, f"the switch needs {refused[0]}")
    if listed_only and result.success:
        require_listed(result.target_provider, requested, result.new_model)
    return result


@contextlib.contextmanager
def stale_code_guard() -> Iterator[None]:
    """``booted_code_only`` while the code is stale, else nothing: for the commit of a pick that was
    already accepted, i.e. every module the commit is known to need is loaded. What can still be
    refused inside is a step its own author made optional (a swallowed ``ImportError``); it is skipped and
    logged, because raising after the swap or the write would report a switch that did happen as failed."""
    if code_skew.detect_code_skew() is None:
        yield
        return
    with code_skew.booted_code_only() as refused:
        yield
    if refused:
        logger.warning("model switch skipped optional steps until the restart: %s", ", ".join(refused))


# ── warm-up ───────────────────────────────────────────────────────────────────────────────────────


def load_switch_modules() -> list[str]:
    """Import what a model pick needs, so a later pick has nothing left to read from disk. Returns the
    modules an update changed before they were loaded: a pick is not safe without them."""
    with code_skew.booted_code_only() as refused:
        for name in _SWITCH_MODULES:
            try:
                importlib.import_module(name)
            except Exception:  # health: allow BLE001 -- best-effort warm-up; the real use reports
                logger.debug("model switch warm-up import of %s failed", name, exc_info=True)
    return refused


def warm_up(scopes: Iterable[Callable[[], ContextManager[Any]]]) -> None:
    """Load the switch modules and build each profile's list. ``scopes`` open one profile's scope each."""
    load_switch_modules()
    from hermes_cli.inventory import load_picker_context
    for scope in scopes:
        for explicit_only, include_unconfigured in _WARM_FLAGS:
            if code_skew.detect_code_skew() is not None:
                return
            try:
                with scope(), code_skew.booted_code_only():  # the checkout can move during the build
                    payload = model_options(load_picker_context, explicit_only=explicit_only,
                                            include_unconfigured=include_unconfigured)
                    if _wait_for_pricing(payload):
                        model_options(load_picker_context, explicit_only=explicit_only,
                                      include_unconfigured=include_unconfigured)
            except Exception:  # health: allow BLE001 -- one unreadable profile must not cost the others
                logger.warning("model list warm-up failed for one profile", exc_info=True)


def _wait_for_pricing(payload: dict) -> bool:
    """True when the list was built before its prices or plan entitlement and those have now settled."""
    if not any(row.get("pricing_pending") or row.get("free_tier_pending") for row in payload["providers"]):
        return False
    from hermes_cli import inventory
    with inventory._pricing_prewarm_lock:
        threads = list(inventory._pricing_prewarm_threads.values())
    deadline = time.monotonic() + _PRICING_WAIT_S
    for thread in threads:
        thread.join(max(0.0, deadline - time.monotonic()))
    return True


def start_warm_up(scopes: Callable[[], Iterable[Callable[[], ContextManager[Any]]]]) -> threading.Thread:
    """``warm_up`` on a daemon thread, so boot and the first requests never wait for a provider."""
    def run() -> None:
        try:
            warm_up(scopes())
        except Exception:  # health: allow BLE001 -- the picker still builds its list on first open
            logger.warning("model list warm-up failed", exc_info=True)

    thread = threading.Thread(target=run, name="model-list-warm-up", daemon=True)
    thread.start()
    return thread
