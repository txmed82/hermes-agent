"""Managed-files policy for the dashboard file browser: root resolution, path containment, entry metadata.
"""

import asyncio
import concurrent.futures
import contextlib
import contextvars
import logging
import mimetypes
import os
import re
import stat
import threading
import time
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass, field
from fastapi import HTTPException, Request
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, Optional, TypeVar

logger = logging.getLogger(__name__)

_MANAGED_FILES_ROOT_ENV = "HERMES_DASHBOARD_FILES_ROOT"
_HOSTED_MANAGED_FILES_ROOT = Path("/opt/data")


@dataclass(frozen=True)
class ManagedFilesPolicy:
    default_path: Path
    locked_root: Path | None
    can_change_path: bool


def _resolve_fs_candidate(raw: str, *, cwd: str | None = None) -> Path:
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        base = Path(cwd).expanduser() if cwd is not None else Path.cwd()
        if not base.is_absolute():
            raise HTTPException(status_code=400, detail="Session working directory is unavailable")
        candidate = base / candidate
    return candidate.resolve(strict=False)


def _decoded_candidate(raw: str, *, cwd: str | None = None) -> Path | None:
    """``raw`` percent-decoded once and resolved, or None when decoding adds a dot-segment.

    The decode rescues a name that arrived encoded twice (issue #103425). A ``.`` or ``..`` it
    produces (``..%2f``, ``%2e%2e/``) would move the lookup out of the folder the caller named."""
    decoded = urllib.parse.unquote(raw)
    separators = r"[\\/]" if os.name == "nt" else "/"

    def dot_segments(path: str) -> int:
        return sum(segment in (".", "..") for segment in re.split(separators, path))

    if dot_segments(decoded) > dot_segments(raw):
        return None
    return _resolve_fs_candidate(decoded, cwd=cwd)


def _file_url_path(url: str) -> str:
    """The native path a ``file:`` URL names, percent-decoded once.

    A URL that encodes a separator is refused (ValueError) as ``apps/shared/src/file-url.ts``
    refuses it in the renderer and Electron: ``%2f``, and ``%5c`` on a Windows gateway or in a
    Windows URL (a UNC host or a drive letter). Decoding it would add a segment, so ``..%2f`` would
    name a file outside the folder the URL spells.
    """
    parsed = urllib.parse.urlparse(url)
    uri_path = parsed.path
    host = "" if parsed.netloc.lower() == "localhost" else parsed.netloc
    drive = re.match(r"/[a-z]:", urllib.parse.unquote(uri_path), re.IGNORECASE)
    windows = os.name == "nt" or bool(host) or drive is not None
    if re.search(r"%2f", uri_path, re.IGNORECASE) or (windows and re.search(r"%5c", uri_path, re.IGNORECASE)):
        raise ValueError("file: URL encodes a path separator")
    if host:
        if os.name != "nt":
            raise ValueError("file: URL names another host")
        uri_path = f"//{host}{uri_path}"
    return urllib.request.url2pathname(uri_path)


def _fs_path(raw_path: str, *, cwd: str | None = None, decode_fallback: bool = True) -> Path:
    raw = str(raw_path or "").strip()
    if not raw:
        raise HTTPException(status_code=400, detail="Path is required")
    if "\0" in raw:
        raise HTTPException(status_code=400, detail="Invalid path")
    try:
        from_url = raw.lower().startswith("file:")
        if from_url:
            raw = _file_url_path(raw)
        elif os.name == "nt":
            # MEDIA links can reuse Git Bash paths; native Path would read /c/ as C:\c\.
            from terminal_backends.local import _msys_to_windows_path

            raw = _msys_to_windows_path(raw)
        candidate = _resolve_fs_candidate(raw, cwd=cwd)
        # A remote client hop may percent-encode a path on top of HTTP's own
        # decoding, so a non-ASCII name can arrive as a literal "%E5%8D%8A..."
        # string that stats as missing (issue #103425). The verbatim path wins
        # whenever it exists, so filenames that genuinely contain "%XX" keep
        # resolving as-is; the unquoted form only rescues the lookup. A file: URL
        # was decoded once above, and a second decode would read ..%252f as ../.
        if decode_fallback and not from_url and "%" in raw and not candidate.exists():
            decoded = _decoded_candidate(raw, cwd=cwd)
            if decoded is not None and decoded.exists():
                candidate = decoded
        return candidate
    except (OSError, RuntimeError, ValueError):
        raise HTTPException(status_code=400, detail="Invalid path")


_WORKSPACE_KEY_RE = re.compile(r"^[0-9a-f]{16}$")


def _session_workspace(session_id: str, cwd: str | None) -> tuple[str, str]:
    """``(digest, host cwd)`` of this session's per-workspace Docker sandbox, or ``("", "")``.

    The live override is the key the container was created under, and its cwd is the
    workspace the turn mounted. After that binding is gone, the session row's host cwd
    hashes to the same digest. ``/workspace`` and ``/root`` are container paths, not host
    workspaces. Call it in the session's profile scope, where the turn registered the key.
    """
    from tools.terminal_tool import resolve_task_overrides, workspace_key_for

    overrides = resolve_task_overrides(session_id)
    key = overrides.get("workspace_key")
    if isinstance(key, str) and _WORKSPACE_KEY_RE.fullmatch(key):
        bound = overrides.get("cwd")
        return key, bound if isinstance(bound, str) else ""
    host = (cwd or "").strip()
    if not host or "\0" in host or _is_container_cwd(host):
        return "", ""
    expanded = os.path.expanduser(host)
    if not os.path.isdir(expanded):
        return "", ""
    return workspace_key_for(expanded), expanded


def _is_container_cwd(host: str) -> bool:
    return any(host == root or host.startswith(root + "/") for root in ("/workspace", "/root"))


def _translate_agent_path(
    candidate: Path, workspace_key: str = "", own_sandbox_only: bool = False, workspace_cwd: str = "",
) -> Path | None:
    """One translation attempt under whatever scope is bound; None off the docker backend.

    The gate keeps a local-backend gateway with leftover ``docker_volumes`` from serving
    mount sources in place of real host files. Quiet: fs callers also see ordinary host
    paths, which are not MEDIA misses worth a warning. ``own_sandbox_only`` (a session's
    Save) refuses with 409 a file the translator found only in a fallback sandbox."""
    from gateway.platforms.base import _docker_env_active, _translate_docker_container_media_path
    from tools.terminal_tool import _ensure_terminal_env_bridged

    _ensure_terminal_env_bridged()
    if not _docker_env_active():
        return None
    translated = _translate_docker_container_media_path(
        candidate, quiet=True, workspace_key=workspace_key, workspace_cwd=workspace_cwd,
    )
    if own_sandbox_only and translated is not None and (
        _in_fallback_sandbox(translated, workspace_key) or _in_shared_cwd_mount_guess(translated, workspace_key)
    ):
        raise HTTPException(status_code=409, detail=SANDBOX_COPY_MISSING)
    return translated


SANDBOX_COPY_MISSING = "File is no longer in this session's workspace"


def _in_fallback_sandbox(target: Path, workspace_key: str) -> bool:
    """Whether *target* is in a Docker sandbox other than the session's own, the first in the
    translator's order (then the profile's shared ones). The session's own is that first name
    whether or not its directory exists: reads fall through to the shared copies when the session's
    file or its whole sandbox is gone, and a Save that did would change another sandbox's file."""
    from gateway.platforms.docker_media_paths import _docker_sandbox_dir_candidates
    from terminal_backends.environment import get_sandbox_dir

    base = get_sandbox_dir() / "docker"
    names = _docker_sandbox_dir_candidates("", workspace_key)
    fallbacks = [(base / name).resolve(strict=False) for name in names[1:]]
    return any(_path_is_under(sandbox, target) for sandbox in fallbacks)


def _in_shared_cwd_mount_guess(target: Path, workspace_key: str) -> bool:
    """Whether *target* is in the cwd a shared container's ``/workspace`` is only assumed to mount:
    that container mounts its first session's cwd, which nothing records, so a Save there could
    change a file the agent never sees."""
    from gateway.platforms.docker_media_paths import _shared_cwd_mount_guess

    return any(_path_is_under(root, target) for root in _shared_cwd_mount_guess(workspace_key))


@contextmanager
def _agent_path_scope(profile_home: Path | None = None) -> Iterator[None]:
    """Bind the profile whose sandbox a container path names: its home and its terminal policy.

    A requested ``profile_home`` other than the current home binds that home and its complete
    terminal policy, as MEDIA delivery does (#109024). A home already bound by the caller (a
    native profile ticket's override) gets its own terminal policy when no scope is bound, so
    translation never reads the launch profile's ambient ``TERMINAL_DOCKER_VOLUMES``. An
    override naming the launch home keeps the ambient env, which may carry env-only policy.
    Translation and the unmapped-path classification both run inside this scope, so they
    agree about the backend.
    """
    from hermes_cli.config import get_hermes_home
    from hermes_constants import (
        get_hermes_home_override, get_process_hermes_home, reset_hermes_home_override,
        set_hermes_home_override,
    )
    from terminal_backends.terminal_scope import get_terminal_scope, install_profile_terminal_scope, reset_terminal_scope

    home_token = scope_token = None
    if profile_home is not None and Path(profile_home).resolve() != get_hermes_home().resolve():
        home_token = set_hermes_home_override(str(profile_home))
    try:
        foreign_override = (get_hermes_home_override() is not None
                            and get_hermes_home().resolve() != get_process_hermes_home().resolve())
        if home_token is not None or (foreign_override and get_terminal_scope() is None):
            scope_token = install_profile_terminal_scope(get_hermes_home())
        yield
    finally:
        if scope_token is not None:
            reset_terminal_scope(scope_token)
        if home_token is not None:
            reset_hermes_home_override(home_token)


def _agent_container_path(
    raw: str, *, profile_home: Path | None = None, workspace_key: str = "", own_sandbox_only: bool = False,
    workspace_cwd: str = "",
) -> Path | None:
    """Map an agent-visible container path to its host bind mount, or None.

    Docker agents emit container paths (``/workspace/...``, ``/root/...``) in
    transcripts and MEDIA tags, while the dashboard fs routes stat the gateway
    HOST filesystem (#85238). Reuse the gateway's MEDIA volume translator inside
    ``_agent_path_scope(profile_home)``. When no terminal scope is bound even
    then (``serve --isolated`` after a failed early bridge), retry once under the
    current profile's complete terminal policy, never replacing an already-bound
    scope or refusal (retry from #104992).

    Runs on the raw string, before host normalization: on a Windows gateway
    ``Path("/workspace/x").resolve()`` anchors to the current drive and the
    container path is gone before translation sees it. ``..`` segments are never
    translated, so the managed routes keep refusing them.
    """
    if not raw.startswith("/") or raw.startswith("//") or ".." in raw.split("/"):
        return None
    try:
        from hermes_cli.config import get_hermes_home
        from terminal_backends.terminal_scope import (
            build_profile_terminal_scope, get_terminal_scope, reset_terminal_scope,
        )
        from agent.runtime_scope import bind_terminal_policy

        candidate = Path(raw)
        with _agent_path_scope(profile_home):
            translated = _translate_agent_path(candidate, workspace_key, own_sandbox_only, workspace_cwd)
            if translated is not None or get_terminal_scope() is not None:
                return translated
            home = get_hermes_home()
            token = bind_terminal_policy(build_profile_terminal_scope(home), profile_home=home)
            try:
                return _translate_agent_path(candidate, workspace_key, own_sandbox_only, workspace_cwd)
            finally:
                reset_terminal_scope(token)
    except HTTPException:
        raise  # a Save refused in a fallback sandbox
    except Exception:  # fail open: translation is additive, the host path still serves
        logger.debug("agent container path translation failed for %s", raw, exc_info=True)
        return None


SANDBOX_NOT_FOUND = "File not found on the gateway host: the path may live inside the agent sandbox"


def _agent_fs_path(
    raw_path: str, *, cwd: str | None = None, profile_home: Path | None = None,
    workspace_key: str = "", decode_fallback: bool = True, own_sandbox_only: bool = False,
    workspace_cwd: str = "",
) -> Path:
    """``_fs_path`` for agent-facing reads; container paths resolve to their host
    mount, so callers' boundary guards see the real host target. A session's Save passes
    ``own_sandbox_only``: a container path stays in the session's own sandbox (else 409).
    ``workspace_cwd`` is the host cwd ``workspace_key`` hashes, the session's cwd mount.

    POSIX: a readable host path wins, and translation only runs when the host
    lookup misses, so a root-run gateway can still browse its own ``/root``.
    Windows: a container-shaped path never names a host file (it would anchor to
    the current drive), so a translation miss is a 404 rather than a drive lookup.
    """
    raw = str(raw_path or "").strip()
    if os.name != "nt":
        host = _fs_path(raw_path, cwd=cwd, decode_fallback=decode_fallback)
        if os.access(host, os.R_OK):
            return host
        translated = _agent_container_path(
            _file_url_container_text(raw), profile_home=profile_home, workspace_key=workspace_key,
            own_sandbox_only=own_sandbox_only, workspace_cwd=workspace_cwd,
        )
        return translated if translated is not None else host
    translated = _agent_container_path(
        raw, profile_home=profile_home, workspace_key=workspace_key, own_sandbox_only=own_sandbox_only,
        workspace_cwd=workspace_cwd,
    )
    if translated is not None:
        return translated
    if _is_unmapped_container_path(raw, profile_home=profile_home):
        raise HTTPException(status_code=404, detail=SANDBOX_NOT_FOUND)
    return _fs_path(raw_path, cwd=cwd, decode_fallback=decode_fallback)


def _file_url_container_text(raw: str) -> str:
    """The path a POSIX gateway's ``file:`` URL names (``file:///workspace/x`` -> ``/workspace/x``),
    so a container path spelled as a URL translates like the bare path. Any other text, and every
    URL on a Windows gateway, is returned unchanged; ``_fs_path`` already refused a bad URL."""
    if os.name == "nt" or not raw.lower().startswith("file:"):
        return raw
    try:
        return _file_url_path(raw)
    except ValueError:
        return raw


def _is_unmapped_container_path(raw: str, *, profile_home: Path | None = None) -> bool:
    """A docker-backend container path (``/workspace``, ``/root`` or a configured
    volume target) rather than a host path or a typo elsewhere on the host. Reads
    the backend and volumes in the same profile scope translation used."""
    if not raw.startswith("/") or raw.startswith("//"):
        return False
    try:
        from gateway.platforms.base import _docker_env_active, _parse_docker_volume_mounts
        from terminal_backends.local import _msys_to_windows_path

        with _agent_path_scope(profile_home):
            if not _docker_env_active() or _msys_to_windows_path(raw) != raw:
                return False
            roots = {"/workspace", "/root", *(c.as_posix() for _, c in _parse_docker_volume_mounts())}
    except Exception:  # a refusal scope or import failure: just skip the hint
        logger.debug("container path classification failed for %s", raw, exc_info=True)
        return False
    return any(raw == r or raw.startswith(r.rstrip("/") + "/") for r in roots)


def _canonical_path(path: Path, *, require_exists: bool = False) -> Path:
    try:
        return path.expanduser().resolve(strict=require_exists)
    except FileNotFoundError:
        if require_exists:
            raise HTTPException(status_code=404, detail="Path not found")
        raise
    except (OSError, RuntimeError):
        raise HTTPException(status_code=400, detail="Invalid path")


def _ensure_managed_root(raw_path: str | Path) -> Path:
    root = Path(raw_path).expanduser()
    try:
        root.mkdir(parents=True, exist_ok=True)
        resolved = root.resolve()
    except (OSError, RuntimeError) as exc:
        raise HTTPException(status_code=500, detail=f"Managed files root is unavailable: {exc}")
    if not resolved.is_dir():
        raise HTTPException(status_code=500, detail="Managed files root is not a directory")
    return resolved


def _path_is_under(root: Path, target: Path) -> bool:
    return target == root or root in target.parents


def _refuse_symlink_publish_outside(candidate: Path, root: Path) -> None:
    """403 when a write would publish through a symlink to a path outside *root*.

    A dangling link does not exist, so the missing-file branch would otherwise
    judge the link's own name. ``atomic_replace`` then renames onto ``realpath``,
    which is the missing target.
    """
    try:
        is_link = candidate.is_symlink()
    except OSError:
        raise HTTPException(status_code=400, detail="Invalid path")
    if not is_link:
        return
    publish = Path(os.path.realpath(candidate))
    if not _path_is_under(root, publish):
        raise HTTPException(status_code=403, detail="Path outside managed files root")


def _path_text(raw_path: str | None) -> str:
    text = str(raw_path or "").strip()
    if "\x00" in text:
        raise HTTPException(status_code=400, detail="Invalid path")
    return text


def _default_hermes_root_is_opt_data() -> bool:
    raw = os.environ.get("HERMES_HOME", "").strip()
    if not raw:
        return False
    try:
        from hermes_constants import get_default_hermes_root

        root = get_default_hermes_root().expanduser().resolve(strict=False)
    except (OSError, RuntimeError):
        root = Path(raw).expanduser().resolve(strict=False)
    return root == _HOSTED_MANAGED_FILES_ROOT


def _dashboard_local_update_managed_externally() -> bool:
    """True when the dashboard should not offer ``hermes update``.

    Containerized dashboards are updated by the outer launcher/image — except a
    ``git`` install (bind-mounted checkout, e.g. the hermes-webui image), where
    the update button is the correct path. pip stays blocked in containers: its
    apply path mutates the running container filesystem.
    """
    from hermes_cli.web_server import PROJECT_ROOT
    from hermes_cli.config import detect_install_method
    if _default_hermes_root_is_opt_data():
        return True
    try:
        from hermes_constants import is_container

        if not is_container():
            return False
    except Exception:
        return False
    try:
        if detect_install_method(PROJECT_ROOT) == "git":
            return False
    except Exception:
        pass
    return True


def _managed_files_policy(request: Optional[Request], *, create_root: bool = True) -> ManagedFilesPolicy:
    raw_forced_root = os.environ.get(_MANAGED_FILES_ROOT_ENV, "").strip()
    if raw_forced_root:
        root = _ensure_managed_root(raw_forced_root) if create_root else _canonical_path(Path(raw_forced_root))
        return ManagedFilesPolicy(default_path=root, locked_root=root, can_change_path=False)

    # Remote/OAuth access does not imply a hosted container (a gated macOS launchd
    # install still browses its home). Lock to /opt/data only when the Hermes
    # root actually IS /opt/data or HERMES_DASHBOARD_FILES_ROOT is set.
    if _default_hermes_root_is_opt_data():
        root = _ensure_managed_root(_HOSTED_MANAGED_FILES_ROOT) if create_root else _HOSTED_MANAGED_FILES_ROOT
        return ManagedFilesPolicy(default_path=root, locked_root=root, can_change_path=False)

    home = _canonical_path(Path.home())
    return ManagedFilesPolicy(default_path=home, locked_root=None, can_change_path=True)


def _resolve_managed_path(
    raw_path: str | None, request: Request, *, for_write: bool = False, create_root: bool = True,
    for_agent_read: bool = False,
) -> tuple[ManagedFilesPolicy, Path, str]:
    policy = _managed_files_policy(request, create_root=create_root)
    text = _path_text(raw_path)
    root = policy.locked_root

    if for_agent_read and text and not text.startswith("file:") and (
            os.name == "nt" or not os.access(text, os.R_OK)):
        # Agent-emitted container paths (/workspace/...) resolve to their host
        # bind mount before the root checks, so the locked-root refusal below
        # still governs the translated target (#85238). A readable host path wins.
        translated = _agent_container_path(text)
        if translated is not None:
            text = str(translated)

    if root is not None and (not text or text in {".", "/"}):
        candidate = root
    elif not text:
        candidate = policy.default_path
    else:
        candidate = Path(text).expanduser()
        if root is not None and not candidate.is_absolute():
            if any(part == ".." for part in candidate.parts):
                raise HTTPException(status_code=400, detail="Path cannot contain '..'")
            candidate = root / candidate
        elif not candidate.is_absolute():
            raise HTTPException(status_code=400, detail="Path must be absolute")

    if ".." in candidate.parts:
        raise HTTPException(status_code=400, detail="Path cannot contain '..'")

    if for_write and root is not None:
        _refuse_symlink_publish_outside(candidate, root)

    if for_write and not candidate.exists():
        parent = _canonical_path(candidate.parent)
        resolved = parent / candidate.name
    else:
        resolved = _canonical_path(candidate, require_exists=not for_write)

    if root is not None and not _path_is_under(root, resolved):
        raise HTTPException(status_code=403, detail="Path outside managed files root")

    return policy, resolved, str(resolved)


def _managed_response_meta(policy: ManagedFilesPolicy) -> dict[str, Any]:
    locked_root = str(policy.locked_root) if policy.locked_root is not None else None
    return {"root": locked_root, "locked_root": locked_root, "can_change_path": policy.can_change_path}


def _hosted_fs_path_allowed(root: Path, target: Path) -> bool:
    from hermes_cli.web_routers.files import _is_local_sensitive_path, _is_sensitive_path

    resolved = _canonical_path(target)
    return (_path_is_under(root, resolved)
            and not _is_sensitive_path(target) and not _is_local_sensitive_path(resolved))


def _hosted_fs_read_guard(target: Path, request: Optional[Request] = None) -> Path | None:
    """Preview and Git reads share managed-file restrictions on locked deployments.

    ``request`` is unused (the policy is env/home driven) and optional so the
    route functions stay callable directly, e.g. from agent-side tests.
    """
    root = _managed_files_policy(request, create_root=False).locked_root
    if root is not None and not _hosted_fs_path_allowed(root, target):
        raise HTTPException(status_code=403, detail="Path is outside the managed read boundary")
    return root


def _managed_file_entry(
    policy: ManagedFilesPolicy, target: Path, *, skip_missing: bool = False
) -> dict[str, Any] | None:
    """Describe an entry; listings may skip vanished files, while writes stay strict."""
    try:
        resolved = target.resolve()
    except (OSError, RuntimeError):
        raise HTTPException(status_code=400, detail="Invalid path")

    # A dangling symlink is still a directory entry even when its missing
    # target resolves outside the managed root. Classify only a definite
    # missing target before checking the resolved-target boundary so one safe
    # placeholder does not abort the whole listing. Permission and other I/O
    # errors still pass through the existing boundary/error handling below.
    st = None
    if target.is_symlink():
        try:
            st = resolved.stat()
        except FileNotFoundError:
            # A placeholder may describe only an entry inside the managed root,
            # even when the missing destination is outside it.
            if policy.locked_root is not None and not _path_is_under(
                policy.locked_root, target.parent.resolve() / target.name
            ):
                raise HTTPException(status_code=403, detail="Path outside managed files root")
            return {
                "name": target.name or resolved.name or str(resolved),
                "path": str(target),
                "is_directory": False,
                "broken_link": True,
                "size": None,
                "mtime": None,
                "mime_type": None,
            }
        except OSError:
            pass

    if policy.locked_root is not None and not _path_is_under(policy.locked_root, resolved):
        raise HTTPException(status_code=403, detail="Path outside managed files root")

    if st is None:
        try:
            st = resolved.stat()
        except FileNotFoundError as exc:
            if skip_missing:
                return None
            raise HTTPException(status_code=500, detail=f"Could not stat path: {exc}")
        except OSError as exc:
            raise HTTPException(status_code=500, detail=f"Could not stat path: {exc}")

    is_dir = stat.S_ISDIR(st.st_mode)
    mime_type = None if is_dir else (mimetypes.guess_type(resolved.name)[0] or "application/octet-stream")
    return {
        "name": target.name or resolved.name or str(resolved),
        "path": str(resolved),
        "is_directory": is_dir,
        "size": None if is_dir else st.st_size,
        "mtime": st.st_mtime,
        "mime_type": mime_type,
    }


_T = TypeVar("_T")


class HostFsTimeoutError(TimeoutError):
    """Raised when a host filesystem call stalls past its deadline."""


_HOST_FS_PROBE_TIMEOUT_S = 5.0
_HOST_FS_IO_TIMEOUT_S = 15.0
_MAX_STALLED_FS_PROBES = 16


@dataclass
class _FsProbe:
    done_fut: concurrent.futures.Future
    finished: bool = False
    stalled: bool = False
    deferred_cleanups: list[Callable[[], Any]] = field(default_factory=list)


_FS_PROBE_LOCK = threading.Lock()
_INFLIGHT_FS_PROBES: dict[str, _FsProbe] = {}
_ACTIVE_FS_PROBE_COUNT = 0
_STALLED_FS_PROBE_COUNT = 0
_ACTIVE_FS_THREADS = threading.local()


def _fs_probe_key(path: str | Path | None, *, cwd: str | None = None) -> str:
    """Pure lexical key for stall deduplication (never performs filesystem syscalls)."""
    raw = str(path or "").strip()
    if not raw:
        return ""
    if raw.lower().startswith("file:"):
        with contextlib.suppress(ValueError):
            raw = _file_url_path(raw)
    try:
        expanded = os.path.expanduser(raw)
        if cwd and not os.path.isabs(expanded):
            expanded = os.path.join(os.path.expanduser(cwd), expanded)
        return os.path.normpath(expanded)
    except (OSError, ValueError):
        return raw


def _find_stalled_probe_locked(key: str) -> _FsProbe | None:
    if not key:
        return None
    for stalled_key, probe in _INFLIGHT_FS_PROBES.items():
        if not probe.stalled or not stalled_key:
            continue
        if key == stalled_key:
            return probe
        # Never treat a filesystem root ("/" or "C:\\") as a stalled prefix for unrelated paths.
        if os.path.dirname(stalled_key) == stalled_key:
            continue
        prefix = stalled_key.rstrip(os.sep) + os.sep
        if key.startswith(prefix):
            return probe
    return None


def _acquire_or_spawn_probe(
    key: str, fn: Callable[[], _T],
) -> tuple[str, _FsProbe, Optional[concurrent.futures.Future]]:
    """Either fail fast on a stalled path/cap, return an in-flight probe to wait on,
    or spawn a dedicated daemon thread for *fn* so stalled kernel syscalls (e.g. a wedged
    macOS sandboxd or hung mount) neither block the event loop nor exhaust shared pools."""
    global _ACTIVE_FS_PROBE_COUNT
    with _FS_PROBE_LOCK:
        if _find_stalled_probe_locked(key) is not None:
            raise HostFsTimeoutError(f"Host filesystem path is unresponsive: {key}")
        existing = _INFLIGHT_FS_PROBES.get(key) if key else None
        if existing is not None:
            return ("wait", existing, None)
        if _ACTIVE_FS_PROBE_COUNT >= _MAX_STALLED_FS_PROBES:
            raise HostFsTimeoutError("Host filesystem probe workers are exhausted by active/stalled paths")
        probe = _FsProbe(done_fut=concurrent.futures.Future())
        result_fut: concurrent.futures.Future = concurrent.futures.Future()
        _ACTIVE_FS_PROBE_COUNT += 1
        if key:
            _INFLIGHT_FS_PROBES[key] = probe

    ctx = contextvars.copy_context()

    def _worker() -> None:
        global _ACTIVE_FS_PROBE_COUNT, _STALLED_FS_PROBE_COUNT
        prev_depth = getattr(_ACTIVE_FS_THREADS, "depth", 0)
        _ACTIVE_FS_THREADS.depth = prev_depth + 1
        try:
            value = ctx.run(fn)
        except BaseException as exc:
            if not result_fut.done():
                with contextlib.suppress(concurrent.futures.InvalidStateError):
                    result_fut.set_exception(exc)
        else:
            if not result_fut.done():
                with contextlib.suppress(concurrent.futures.InvalidStateError):
                    result_fut.set_result(value)
        finally:
            try:
                while True:
                    with _FS_PROBE_LOCK:
                        if not probe.deferred_cleanups:
                            probe.finished = True
                            if probe.stalled:
                                _STALLED_FS_PROBE_COUNT = max(0, _STALLED_FS_PROBE_COUNT - 1)
                            _ACTIVE_FS_PROBE_COUNT = max(0, _ACTIVE_FS_PROBE_COUNT - 1)
                            if key and _INFLIGHT_FS_PROBES.get(key) is probe:
                                _INFLIGHT_FS_PROBES.pop(key, None)
                            break
                        pending_cleanups = list(probe.deferred_cleanups)
                        probe.deferred_cleanups.clear()
                    for cleanup_fn in pending_cleanups:
                        with contextlib.suppress(Exception):
                            cleanup_fn()
            finally:
                _ACTIVE_FS_THREADS.depth = prev_depth
            if not probe.done_fut.done():
                with contextlib.suppress(concurrent.futures.InvalidStateError):
                    probe.done_fut.set_result(None)

    threading.Thread(target=_worker, name="hermes-host-fs", daemon=True).start()
    return ("run", probe, result_fut)


def defer_host_fs_cleanup(path: str | Path | None, fn: Callable[[], Any]) -> bool:
    """Attach *fn* to an active/stalled probe covering *path* so it runs on that worker
    thread as soon as the blocked syscall returns. Prefers an exact in-flight probe for
    *path* over a stalled ancestor so cleanup runs on the exact worker without waiting on
    an unrelated ancestor. Returns False when no probe is active."""
    key = _fs_probe_key(path)
    with _FS_PROBE_LOCK:
        probe = _INFLIGHT_FS_PROBES.get(key) if key else None
        if probe is None or probe.finished:
            probe = _find_stalled_probe_locked(key)
        if probe is None or probe.finished:
            return False
        probe.deferred_cleanups.append(fn)
        return True


def _mark_probe_stalled(probe: _FsProbe, key: str, timeout: float, *, reason: str) -> None:
    global _STALLED_FS_PROBE_COUNT
    marked = False
    stalled_total = 0
    with _FS_PROBE_LOCK:
        if not probe.finished and not probe.stalled:
            probe.stalled = True
            _STALLED_FS_PROBE_COUNT += 1
            stalled_total = _STALLED_FS_PROBE_COUNT
            marked = True
    if marked:
        if not probe.done_fut.done():
            with contextlib.suppress(concurrent.futures.InvalidStateError):
                probe.done_fut.set_result(None)
        logger.warning(
            "Host filesystem call %s after %.1fs for %s (stalled=%d)",
            reason, timeout, key or "<unknown>", stalled_total,
        )


async def _await_concurrent_future(cfut: concurrent.futures.Future, timeout: float) -> Any:
    """Await a concurrent.futures.Future without cancelling *cfut* on caller timeout/cancel."""
    loop = asyncio.get_running_loop()
    afut = loop.create_future()

    def _on_done(done: concurrent.futures.Future) -> None:
        if afut.done():
            return
        if done.cancelled():
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(lambda: None if afut.done() else afut.cancel())
            return
        exc = done.exception()
        if exc is not None:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(lambda e=exc: None if afut.done() else afut.set_exception(e))
            return
        val = done.result()
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(lambda v=val: None if afut.done() else afut.set_result(v))

    cfut.add_done_callback(_on_done)
    return await asyncio.wait_for(afut, timeout=timeout)


def run_host_fs(
    path: str | Path | None,
    fn: Callable[[], _T],
    *,
    timeout: float | None = None,
    cwd: str | None = None,
) -> _T:
    """Run *fn* on a bounded daemon thread with per-path stall deduplication (sync callers)."""
    if getattr(_ACTIVE_FS_THREADS, "depth", 0) > 0:
        return fn()
    effective_timeout = _HOST_FS_IO_TIMEOUT_S if timeout is None else timeout
    key = _fs_probe_key(path, cwd=cwd)
    deadline = time.monotonic() + effective_timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise HostFsTimeoutError(f"Host filesystem timed out for {key or '<unknown>'}")
        action, probe, result_fut = _acquire_or_spawn_probe(key, fn)
        if action == "wait":
            try:
                probe.done_fut.result(timeout=remaining)
            except concurrent.futures.TimeoutError as exc:
                raise HostFsTimeoutError(f"Host filesystem timed out for {key or '<unknown>'}") from exc
            continue
        assert result_fut is not None
        try:
            return result_fut.result(timeout=remaining)
        except concurrent.futures.TimeoutError as exc:
            _mark_probe_stalled(probe, key, effective_timeout, reason="timed out")
            raise HostFsTimeoutError(f"Host filesystem timed out for {key or '<unknown>'}") from exc


async def run_host_fs_async(
    path: str | Path | None,
    fn: Callable[[], _T],
    *,
    timeout: float | None = None,
    cwd: str | None = None,
) -> _T:
    """Run *fn* off the asyncio event loop on a bounded daemon thread with per-path stall deduplication."""
    effective_timeout = _HOST_FS_IO_TIMEOUT_S if timeout is None else timeout
    key = _fs_probe_key(path, cwd=cwd)
    deadline = time.monotonic() + effective_timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise HostFsTimeoutError(f"Host filesystem timed out for {key or '<unknown>'}")
        action, probe, result_fut = _acquire_or_spawn_probe(key, fn)
        if action == "wait":
            try:
                await _await_concurrent_future(probe.done_fut, remaining)
            except asyncio.TimeoutError as exc:
                raise HostFsTimeoutError(f"Host filesystem timed out for {key or '<unknown>'}") from exc
            continue
        assert result_fut is not None
        try:
            return await _await_concurrent_future(result_fut, remaining)
        except asyncio.TimeoutError as exc:
            _mark_probe_stalled(probe, key, effective_timeout, reason="timed out")
            raise HostFsTimeoutError(f"Host filesystem timed out for {key or '<unknown>'}") from exc
