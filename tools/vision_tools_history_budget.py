"""History-reuse budgets for native vision embeds (config section ``vision``).

A native ``vision_analyze`` result bakes the image into conversation history, where it is
re-sent on every later API call. Two knobs bound that cost: ``vision.embed_target_bytes``
(how large one embed may be) and ``vision.max_calls_per_image`` (how often the same image
may be embedded per session). See #112095: a delegated subagent re-loaded five screenshots
158 times in 15 minutes because nothing refused the repeat.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import threading
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Iterator, Optional

from tools.registry import tool_error

# 256 KB keeps a 1568px screenshot cheap enough to ride the session (#92699); the clamp keeps one
# setting from turning every later request into a multi-megabyte resend or a useless thumbnail.
_DEFAULT_EMBED_TARGET_BYTES = 256 * 1024
_MIN_EMBED_TARGET_BYTES = 64 * 1024
_MAX_EMBED_TARGET_BYTES = 4 * 1024 * 1024

# Delegated subagents run unattended and cannot be steered mid-loop from the CLI, so they get a
# cap by default; the main agent stays unlimited unless the user sets ``vision.max_calls_per_image``.
_SUBAGENT_REPEAT_CAP = 3
_REPEAT_COUNTS_MAX_KEYS = 4096

_repeat_counts: dict[tuple[str, str], int] = {}
_repeat_lock = threading.Lock()


def _cfg_vision(key: str, default=None):
    """``vision.<key>`` from config.yaml; ``default`` when config is unavailable."""
    try:
        from hermes_cli.config import cfg_get, load_config
        return cfg_get(load_config(), "vision", key, default=default)
    except Exception:
        return default


def resolve_embed_target_bytes() -> int:
    """``vision.embed_target_bytes`` clamped to 64 KiB..4 MiB; the 256 KB default on a bad value."""
    raw = _cfg_vision("embed_target_bytes", default=_DEFAULT_EMBED_TARGET_BYTES)
    try:
        if isinstance(raw, bool):
            raise ValueError("boolean is not a byte budget")
        target = int(raw)
    except (TypeError, ValueError, OverflowError):
        return _DEFAULT_EMBED_TARGET_BYTES
    return min(max(target, _MIN_EMBED_TARGET_BYTES), _MAX_EMBED_TARGET_BYTES)


def resolve_repeat_cap() -> int:
    """Per-image embed cap for this session; 0 = unlimited.

    ``vision.max_calls_per_image`` unset (or unparseable) → ``_SUBAGENT_REPEAT_CAP`` inside a
    delegated subagent, unlimited for the main agent. An explicit value applies everywhere.
    """
    raw = _cfg_vision("max_calls_per_image")
    try:
        if raw is not None and raw != "" and not isinstance(raw, bool):
            return max(int(raw), 0)
    except (TypeError, ValueError):
        pass
    from agent.delegation_context import is_delegated_child_process_context
    return _SUBAGENT_REPEAT_CAP if is_delegated_child_process_context() else 0


def _image_key(image_url: str) -> str:
    """Stable identity for an image source: local paths resolve (symlinks, ``~``, ``file://``),
    URLs drop their fragment, data URLs hash. Region crops are NOT part of the key — the incident
    loop alternated full loads and crops of the same files, and both re-embed the image."""
    if image_url.startswith("data:"):
        return "data:" + hashlib.sha256(image_url.encode("utf-8", "ignore")).hexdigest()[:32]
    stripped = image_url.split("#", 1)[0].removeprefix("file://")
    if "://" in stripped:
        return "url:" + stripped
    return "file:" + str(Path(os.path.expanduser(stripped)).resolve())


def _count_key(image_url: str) -> tuple[str, str]:
    from gateway.session_context import get_session_env
    return get_session_env("HERMES_SESSION_ID", ""), _image_key(image_url)


def repeat_refusal(image_url: str) -> Optional[str]:
    """Reserve one native embed of ``image_url`` for the current session; tool-error JSON when the
    per-session cap is already spent, else ``None``. Check and count are ONE lock section: a
    parallel tool batch on the same image (the incident's 4 concurrent calls) must not all pass a
    check taken before any of them recorded. Callers ``release_embed`` when the embed then fails."""
    cap = resolve_repeat_cap()
    if cap <= 0:
        return None
    key = _count_key(image_url)
    with _repeat_lock:
        count = _repeat_counts.get(key, 0)
        if count < cap:
            _record_embed_locked(key)
            return None
    return tool_error(
        f"vision_analyze refused: this image has already been loaded into context {count} time(s) "
        "in this session (region crops of the same file count too), and every native load re-sends "
        "the full image on each later API call. Answer from what you can already see, or ask the "
        f"user. (vision.max_calls_per_image = {cap}; 0 = unlimited)",
        success=False,
    )


def _record_embed_locked(key: tuple[str, str]) -> None:
    _repeat_counts[key] = _repeat_counts.get(key, 0) + 1
    # Bound long-lived gateway memory: evict the oldest (session, image) entries.
    while len(_repeat_counts) > _REPEAT_COUNTS_MAX_KEYS:
        _repeat_counts.pop(next(iter(_repeat_counts)))


def record_embed(image_url: str) -> None:
    """Count one successful native embed of ``image_url`` for the current session (uncapped
    sessions only — capped ones are counted by the reservation in :func:`repeat_refusal`)."""
    with _repeat_lock:
        _record_embed_locked(_count_key(image_url))


def release_embed(image_url: str) -> None:
    """Give back a slot reserved by :func:`repeat_refusal` when the embed did not happen."""
    key = _count_key(image_url)
    with _repeat_lock:
        count = _repeat_counts.get(key, 0)
        if count > 1:
            _repeat_counts[key] = count - 1
        else:
            _repeat_counts.pop(key, None)


# Images already riding the ACTIVE user turn as native content parts (#76411). Every surface that
# attaches natively (gateway, CLI, TUI, delegated children) goes through
# ``image_routing.build_native_content_parts``, which writes one ``[Image attached at: <path>]`` /
# ``[Image attached: <url>]`` handle per image into the text part; ``conversation_loop.run_conversation``
# scopes those handles here for the turn and the tool inherits them through contextvars.
_NATIVE_HANDLE_RE = re.compile(r"^\[Image attached(?: at)?: (.+?)\]\s*$", re.MULTILINE)
_native_turn_images: ContextVar[frozenset[str]] = ContextVar("vision_native_turn_images", default=frozenset())


def _native_turn_keys(user_message: Any) -> frozenset[str]:
    if not isinstance(user_message, list) or not any(
        isinstance(p, dict) and p.get("type") == "image_url" for p in user_message
    ):
        return frozenset()
    text = "\n".join(p.get("text", "") for p in user_message if isinstance(p, dict) and p.get("type") == "text")
    return frozenset(_image_key(m.strip()) for m in _NATIVE_HANDLE_RE.findall(text) if m.strip())


@contextlib.contextmanager
def native_turn_images(user_message: Any) -> Iterator[None]:
    """Scope the images natively attached to ``user_message`` to the running turn."""
    token = _native_turn_images.set(_native_turn_keys(user_message))
    try:
        yield
    finally:
        _native_turn_images.reset(token)


# A local image path in a result's own text (``computer_use``: "screenshot saved to <path>", MCP
# ``MEDIA:/path``). A match starting ``//`` is the path half of a URL ("https://host/a.png") and is
# skipped; the lookbehind keeps a match from starting mid-path.
_IMAGE_EXT = r"\.(?:png|jpe?g|webp|gif)"
_LOCAL_IMAGE_PATH = r"(?<![\w/.~])(?:~|/)[^\s'\"<>()\[\]{},]*" + _IMAGE_EXT + r"\b"
_SAVED_IMAGE_PATH_RE = re.compile(r"saved (?:to|at):? (" + _LOCAL_IMAGE_PATH + ")", re.IGNORECASE)
_LOCAL_IMAGE_PATH_RE = re.compile(_LOCAL_IMAGE_PATH, re.IGNORECASE)
_IMAGE_SOURCE_RE = re.compile(_IMAGE_EXT + r"$", re.IGNORECASE)
_TEXT_PART_TYPES = ("text", "input_text")


def resolve_history_inline_images() -> int:
    """Newest earlier-turn tool images kept inline: ``vision.replay_recent_images`` (the same window
    ``agent.image_replay`` uses for user images; 0 = none, an unusable value disables like there)."""
    from agent.image_replay import DEFAULT_REPLAY_RECENT_IMAGES, resolve_replay_recent_images
    raw = _cfg_vision("replay_recent_images", default=DEFAULT_REPLAY_RECENT_IMAGES)
    return resolve_replay_recent_images({"vision": {"replay_recent_images": raw}})


def _tool_image_parts(content: Any) -> Optional[list]:
    """The part list of a tool result that still carries an inline image, else ``None``."""
    from session_rules.turns import _IMAGE_PART_TYPES, _is_multimodal_tool_result
    parts = content.get("content") if _is_multimodal_tool_result(content) else content
    if isinstance(parts, list) and any(isinstance(p, dict) and p.get("type") in _IMAGE_PART_TYPES for p in parts):
        return parts
    return None


def _call_image_sources(messages: list) -> dict[str, str]:
    """``tool_call_id`` -> image source named in the call's arguments (``vision_analyze(image_url=...)``
    keeps its path there, not in the result text). Any other argument counts only when it names an
    image file; data URLs are no source anyone can reopen."""
    sources: dict[str, str] = {}
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        for call in msg.get("tool_calls") or ():
            fn = call.get("function") if isinstance(call, dict) else None
            raw = fn.get("arguments") if isinstance(fn, dict) else None
            try:
                args = json.loads(raw) if isinstance(raw, str) else raw
            except ValueError:
                continue
            if not isinstance(args, dict) or not isinstance(call.get("id"), str):
                continue
            for key, value in args.items():
                value = value.strip() if isinstance(value, str) else ""
                if value and not value.startswith("data:") and (key == "image_url" or _IMAGE_SOURCE_RE.search(value)):
                    sources[call["id"]] = value
                    break
    return sources


def _result_image_path(content: Any, text: str) -> str:
    """The saved file a tool result names for its image: the envelope's ``meta.screenshot_path``, a
    "saved to <path>" line, else the LAST local image path in its text (the newest capture)."""
    meta = content.get("meta") if isinstance(content, dict) else None
    if isinstance(meta, dict) and isinstance(meta.get("screenshot_path"), str) and meta["screenshot_path"].strip():
        return meta["screenshot_path"].strip()
    if saved := _SAVED_IMAGE_PATH_RE.search(text):
        return saved.group(1)
    paths = [m.group(0) for m in _LOCAL_IMAGE_PATH_RE.finditer(text) if not m.group(0).startswith("//")]
    return paths[-1] if paths else ""


def _image_stub(source: str) -> str:
    if source:
        return (f"[image removed from chat history to keep context small; it is saved at {source} "
                "(open it again with vision_analyze if you still need to see it)]")
    return "[image removed from chat history to keep context small]"


def _held_by_content(msg: dict) -> bool:
    """A durable dict with no stored-row CAS digest: the store compares it to its row by CONTENT
    (``prune_rewrite.held_row_mismatches``, the prune fallback), so rewriting it here would read as a
    foreign edit and fence the next prune or compaction. Only rows loaded with explicit row ids look
    like this, and since the turn-start stub keeps the window small their stored rows rarely hold base64."""
    from agent.context_compressor import _DB_PERSISTED_MARKER
    return bool(msg.get(_DB_PERSISTED_MARKER)) and not isinstance(msg.get("_db_row_snapshot"), str)


def stub_aged_history_images(messages: list, keep: Optional[int] = None) -> int:
    """Replace the image parts of earlier tool results (``computer_use`` captures, native
    ``vision_analyze`` loads, browser screenshots) with a text stub naming the saved file, keeping
    the newest ``keep`` image-bearing results inline (``vision.replay_recent_images`` when omitted).

    Call it on history from EARLIER turns only. Each inline image is a few hundred KB of base64 that
    every later API call re-sends, every compaction re-persists from the live list and every LCM
    ingest re-reads; a long-lived chat collected 62 of them (~20 MB) and its compaction could no
    longer finish (Bot Chat, 2026-12-17). The window drops images in whole batches of ``keep``
    (``agent.image_replay.replay_frontier``: the newest ``keep`` to ``2 * keep - 1`` stay inline),
    so the cached prompt prefix is rewritten once per batch rather than on every new screenshot.

    Edits the message dicts in place, keeping identity and persistence markers: a flushed result's
    stored row already holds the text-only form (``session_rules.turns._durable_content``) and is
    fenced by its CAS digest, not its content. A durable dict without that digest is left as it is
    (see ``_held_by_content``). Returns the number of images stubbed.
    """
    from agent.image_replay import replay_frontier
    if keep is None:
        keep = resolve_history_inline_images()
    slots = [m for m in messages
             if isinstance(m, dict) and m.get("role") == "tool" and _tool_image_parts(m.get("content")) is not None]
    frontier = len(slots) if keep <= 0 else replay_frontier(len(slots), keep)
    if frontier <= 0:
        return 0
    from session_rules.turns import _IMAGE_PART_TYPES
    sources = _call_image_sources(messages)
    stubbed = 0
    for msg in slots[:frontier]:
        if _held_by_content(msg):
            continue
        content = msg.get("content")
        parts = _tool_image_parts(content) or []
        text = "\n".join(str(p.get("text") or "") for p in parts
                         if isinstance(p, dict) and p.get("type") in _TEXT_PART_TYPES)
        stub = _image_stub(_result_image_path(content, text) or sources.get(str(msg.get("tool_call_id") or ""), ""))
        lines: list[str] = []
        for part in parts:
            if isinstance(part, str):
                lines.append(part)
            elif not isinstance(part, dict):
                continue
            elif part.get("type") in _IMAGE_PART_TYPES:
                lines.append(stub)
                stubbed += 1
            elif part.get("type") in _TEXT_PART_TYPES:
                lines.append(str(part.get("text") or ""))
        # A plain string: every provider takes it as tool content, and it is the shape the row was
        # flushed in, so a later compaction writes no image.
        msg["content"] = "\n".join(lines)
    return stubbed


def native_turn_duplicate(image_url: str, region: Optional[list]) -> Optional[str]:
    """Text tool result when ``image_url`` already rides the active user turn natively, else
    ``None``. A native re-embed would put the identical pixels into the same request twice
    (the Telegram case in #76411); a ``region`` crop still embeds because it returns new detail."""
    if region is not None or _image_key(image_url) not in _native_turn_images.get():
        return None
    return json.dumps({
        "success": True,
        "already_in_context": True,
        "message": (
            "This image is already attached natively to the current user message — you can see it "
            "now. Answer with your built-in vision; pass a `region` to zoom into part of it."),
    })
