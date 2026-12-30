"""Detect when the gateway is running stale code after a hot ``git pull``.

The gateway's ``sys.modules`` is frozen at boot.  If the checkout is updated
underneath it, a first-time lazy import can resolve a freshly-pulled module
against a stale cached dependency -> ImportError.  We snapshot the revision at
startup so risky callers (e.g. ``/model`` switching) can refuse with a clear
"restart the gateway" message.  If the revision can't be read (non-git install,
IO error) the boot snapshot stays ``None`` and detection no-ops — never a false positive.

One move is not skew: a commit that changes ``gateway/listener/accept.py`` alone, once this gateway
has replaced its listener (``accept_listener_only_move``).
"""

from __future__ import annotations

import contextlib
import contextvars
import subprocess
import sys
from pathlib import Path
import re
from typing import Iterator

from hermes_cli._early_recovery import is_object_id
from hermes_cli._startup_fast import project_root_str
from hermes_cli._subprocess_compat import NO_LAZY_FETCH_ENV, noninteractive_git_env

_PROJECT_ROOT = Path(project_root_str())
# The whole ``git diff-tree -r -z`` answer when one regular file, the acceptor script, was edited;
# ``%d`` is the length of this checkout's object ids.
_ACCEPTOR_EDIT = rb":100(?:644|755) 100(?:644|755) [0-9a-f]{%d} [0-9a-f]{%d} M\0gateway/listener/accept\.py\0"
_GIT_TIMEOUT_S = 5.0
_boot_fingerprint: str | None = None
_listener_only_fingerprint: str | None = None


def _fingerprint() -> str | None:
    """Current checkout fingerprint via the CLI's worktree-aware git-rev reader
    (``hermes_cli.main`` is always already imported in a gateway process)."""
    try:
        from hermes_cli.main import _read_git_revision_fingerprint

        return _read_git_revision_fingerprint(_PROJECT_ROOT)
    except Exception:
        return None


def record_boot_fingerprint() -> None:
    """Snapshot the checkout revision at gateway startup (idempotent)."""
    global _boot_fingerprint
    if _boot_fingerprint is None:
        _boot_fingerprint = _fingerprint()


def _only_acceptor_changed(boot: str, disk: str) -> bool:
    """Whether git shows an edit of the acceptor script as the whole difference between two fingerprints."""
    boot_ref, _, boot_sha = boot.rpartition(":")
    disk_ref, _, disk_sha = disk.rpartition(":")
    if boot_ref != disk_ref or not is_object_id(boot_sha) or not is_object_id(disk_sha):
        return False
    try:
        diff = subprocess.run(
            ["git", "diff-tree", "-r", "-z", "--no-renames", boot_sha, disk_sha], cwd=_PROJECT_ROOT,
            env={**noninteractive_git_env(), **NO_LAZY_FETCH_ENV}, stdin=subprocess.DEVNULL,
            capture_output=True, timeout=_GIT_TIMEOUT_S, check=False)
    except (OSError, subprocess.SubprocessError):
        return False
    width = len(disk_sha)
    return diff.returncode == 0 and re.fullmatch(_ACCEPTOR_EDIT % (width, width), diff.stdout) is not None


def moved_fingerprint() -> str | None:
    """The checkout's fingerprint once it differs from the one recorded at boot, else ``None``."""
    current = _fingerprint() if _boot_fingerprint is not None else None
    return None if current == _boot_fingerprint else current


def accept_listener_only_move(moved: str | None) -> None:
    """After this gateway replaced its listener on the checkout at *moved*: stop reporting that move when
    the acceptor script is all it changed. The acceptor child runs that file by path and this process never
    imports it, so every module still to be imported here is the one it booted with. Holds for *moved* only,
    never for a later commit; anything git cannot confirm stays skew."""
    global _listener_only_fingerprint
    if moved is not None and _boot_fingerprint is not None and _only_acceptor_changed(_boot_fingerprint, moved):
        _listener_only_fingerprint = moved


def _short(fingerprint: str) -> str:
    """Render a ``git:<ref>:<sha>`` fingerprint as a compact label."""
    sha = fingerprint.rsplit(":", 1)[-1]
    return sha[:10] if sha and sha != "unresolved" and len(sha) > 10 else (sha or fingerprint)


def current_code_sha() -> str | None:
    """Full SHA for the checkout currently on disk, or None when unresolved."""
    fingerprint = _fingerprint()
    if fingerprint is None:
        return None
    sha = fingerprint.rsplit(":", 1)[-1]
    return sha if sha and sha != "unresolved" else None


def detect_code_skew() -> tuple[str, str] | None:
    """``(boot_rev, disk_rev)`` short labels if the checkout drifted since boot, else ``None``."""
    moved = moved_fingerprint()
    if moved is None or _boot_fingerprint is None or moved == _listener_only_fingerprint:
        return None
    return _short(_boot_fingerprint), _short(moved)


# ── booted code only ──────────────────────────────────────────────────────────────────────────────


class StaleImportRefused(ImportError):
    """A module the update changed, and this process never loaded, was asked for inside ``booted_code_only``."""


# The refused module names of the active ``booted_code_only`` block, None outside one. A contextvar, so
# it follows ``asyncio.to_thread`` and leaves every other request's imports alone.
_refusals: contextvars.ContextVar[list[str] | None] = contextvars.ContextVar("code_skew_refusals", default=None)


def _changed_since_boot(origin: str | None) -> bool:
    """Is ``origin`` a file of this checkout whose content is not (provably) what this process booted from?

    No proof (no git on PATH, a pruned commit) counts as changed: refusing one import costs a retry after
    the restart, running a new file inside the old process is the crash this exists for."""
    if not origin:
        return False
    try:
        # Resolved on both sides: a checkout reached through a symlink (or macOS /var) is still this one.
        relative = Path(origin).resolve().relative_to(_PROJECT_ROOT.resolve())
    except ValueError:
        return False
    if "site-packages" in relative.parts:  # the checkout's own venv: not Hermes code
        return False
    boot_sha = (_boot_fingerprint or "").rsplit(":", 1)[-1]
    if not boot_sha or boot_sha == "unresolved":
        return True
    try:
        return subprocess.run(
            ["git", "-C", str(_PROJECT_ROOT), "diff", "--quiet", "--no-ext-diff", boot_sha, "--", relative.as_posix()],
            check=False, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10,
        ).returncode != 0
    except (OSError, subprocess.SubprocessError):
        return True


class _BootedCodeOnlyFinder:
    """First on ``sys.meta_path``; it only ever sees modules that are not in ``sys.modules``."""

    @staticmethod
    def find_spec(fullname, path=None, target=None):
        refusals = _refusals.get()
        if refusals is None or detect_code_skew() is None:
            return None
        for finder in list(sys.meta_path):
            find = None if finder is _BootedCodeOnlyFinder else getattr(finder, "find_spec", None)
            spec = find(fullname, path, target) if find is not None else None
            if spec is None:
                continue
            if _changed_since_boot(spec.origin):
                refusals.append(fullname)
                raise StaleImportRefused(
                    f"{fullname} changed on disk before this process loaded it; a restart is pending",
                    name=fullname)
            return spec
        return None


@contextlib.contextmanager
def booted_code_only() -> Iterator[list[str]]:
    """Run a block on the Hermes code this process booted from.

    The crash behind the skew guards (#86207, #99859) is a first-time import that reads an updated
    file against cached old modules. Inside this block such an import raises ``StaleImportRefused``
    instead of running, so old code only ever meets old code; a file the update left alone still
    loads. Yields the list of refused module names: most lazy imports sit in a ``try`` that swallows
    ``ImportError``, so a caller that must not act on a degraded answer checks the list too.
    """
    if _BootedCodeOnlyFinder not in sys.meta_path:
        sys.meta_path.insert(0, _BootedCodeOnlyFinder)
    refused: list[str] = []
    token = _refusals.set(refused)
    try:
        yield refused
    finally:
        _refusals.reset(token)
