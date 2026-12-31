"""Image-managed install refusal contract.

A refusal prints the real update command for the deployment kind, records a
``refused`` receipt (so fleet tooling sees "this install cannot self-update,
use <command>" instead of a silent non-update), and exits 2 on CLI surfaces.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from hermes_cli.steward import STEWARD_APT_TERMUX, STEWARD_DESKTOP, STEWARD_DOCKER, STEWARD_NIX

logger = logging.getLogger(__name__)

COMMIT_BUILD_UPDATE_MESSAGE = (
    "This build doesn't get updates. Ask the developer who gave it to you for a new build."
)

LAUNCHER_ENVIRONMENT_UPDATE_MESSAGE = (
    "✗ This Hermes runs on the Python environment its launcher chose (HERMES_INSTALL_STATE_DIR is set),\n"
    "  and an update would move the code without its dependencies. Update from Hermes started outside that launcher."
)


# A checkout on one of these branches runs reviewed local commits on top of an upstream release (Colin's
# fork keeps them on ``colin/live-base-<version>``). ``hermes update`` would switch it to the upstream
# release commit (the stable channel detaches onto it) and leave every local commit behind, so it refuses:
# such a checkout moves only by merging upstream into the live-base branch through a reviewed PR and
# deploying that merge. ``updates.managed_branch_prefixes`` in config.yaml replaces the list ([] turns
# the guard off); docs: getting-started/updating.md "Checkouts that carry local commits".
DEFAULT_MANAGED_BRANCH_PREFIXES = ("colin/live-base-",)
def _managed_branch_update_command() -> str:
    from hermes_constants import display_hermes_home

    return (f"python3 {display_hermes_home()}/shared-skills/devops/shared-runtime-maintenance/scripts/deploy_live.py "
            "--exclude-session <session id>")


def _managed_branch_prefixes() -> tuple[str, ...]:
    try:
        from hermes_cli.config import load_config_readonly

        updates = (load_config_readonly() or {}).get("updates")
        configured = updates.get("managed_branch_prefixes") if isinstance(updates, dict) else None
    except Exception as exc:  # a config that cannot be read keeps the built-in guard
        logger.debug("managed_branch_prefixes unreadable: %s", exc)
        configured = None
    if configured is None:
        return DEFAULT_MANAGED_BRANCH_PREFIXES
    if isinstance(configured, str):
        configured = [configured]
    if not isinstance(configured, (list, tuple)):
        return DEFAULT_MANAGED_BRANCH_PREFIXES
    return tuple(p.strip() for p in configured if isinstance(p, str) and p.strip())


def _git_dir(project_root: Path) -> Optional[Path]:
    """The checkout's own git dir (a worktree's ``.git`` file names it), read without running git."""
    dot_git = Path(project_root) / ".git"
    if dot_git.is_dir():
        return dot_git
    if dot_git.is_file():
        text = dot_git.read_text(encoding="utf-8-sig").strip()
        if text.startswith("gitdir:"):
            target = Path(text.partition(":")[2].strip())
            return target if target.is_absolute() else (Path(project_root) / target)
    return None


def _local_branches(git_dir: Path) -> set[str]:
    """Every local branch name (loose refs plus packed-refs) of the repository behind *git_dir*."""
    common = git_dir
    commondir = git_dir / "commondir"
    if commondir.is_file():
        rel = Path(commondir.read_text(encoding="utf-8").strip())
        common = rel if rel.is_absolute() else (git_dir / rel)
    heads = common / "refs" / "heads"
    names = {p.relative_to(heads).as_posix() for p in heads.rglob("*") if p.is_file()} if heads.is_dir() else set()
    packed = common / "packed-refs"
    if packed.is_file():
        for line in packed.read_text(encoding="utf-8").splitlines():
            ref = line.partition(" ")[2]
            if ref.startswith("refs/heads/"):
                names.add(ref[len("refs/heads/"):])
    return names


def managed_branch_refusal(project_root: Path) -> Optional[UpdateRefusal]:
    """Refuse ``hermes update`` on a reviewed live-base checkout (see ``DEFAULT_MANAGED_BRANCH_PREFIXES``).

    On such a branch, or detached while the repository has such a branch (an update already moved it
    off), the update would leave the local commits behind."""
    if os.environ.get("HERMES_ALLOW_MANAGED_BRANCH_UPDATE", "").strip().lower() in ("1", "true", "yes", "on"):
        return None  # one-run escape hatch for an operator who accepts the branch switch
    prefixes = _managed_branch_prefixes()
    git_dir = _git_dir(project_root) if prefixes else None
    if git_dir is None:
        return None
    head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
    if head.startswith("ref: refs/heads/"):
        branch = head[len("ref: refs/heads/"):]
        if not branch.startswith(prefixes):
            return None
        where = f"on the reviewed live-base branch {branch}"
    else:
        managed = sorted(b for b in _local_branches(git_dir) if b.startswith(prefixes))
        if not managed:
            return None
        where = f"detached while its live-base branch {managed[-1]} holds the local commits"
    command = _managed_branch_update_command()
    message = (
        f"✗ This checkout is {where}.\n"
        "  `hermes update` would switch it to the upstream release and leave the local commits behind.\n"
        "  Merge the upstream release into the live-base branch through a reviewed PR, then deploy it with:\n"
        f"    {command}"
    )
    return UpdateRefusal("managed-branch", message, command)


def is_commit_build(project_root: Path) -> bool:
    from hermes_cli.steward import read_install_stamp

    return read_install_stamp(project_root).get("source") == "commit-build"


@dataclass(frozen=True)
class UpdateRefusal:
    """Why an in-place update is refused, and what to run instead."""

    code: str              # image-marker | image-marker-invalid | docker | nix | apt | desktop-app | launcher-environment | managed-branch | <steward>
    message: str           # full user-facing text (multi-line ok)
    update_command: str    # the one-line remediation command


def _refusal(code: str, method: str, message: Optional[Callable[[str], str]] = None) -> UpdateRefusal:
    """Refusal for ``method``: ``message(command)`` if given, else docker's full message / the bare command."""
    from hermes_cli.config import format_docker_update_message, recommended_update_command_for_method

    command = recommended_update_command_for_method(method)
    if message is not None:
        text = message(command)
    else:
        text = format_docker_update_message() if method == "docker" else command
    return UpdateRefusal(code=code, message=text, update_command=command)


# Sealed-tree steward -> install method whose CLI command remediates it. The
# refusal code is the steward name itself. APT owns the Termux code tree:
# ``pkg upgrade`` replaces it wholesale, so it must never update in place.
_STEWARD_UPDATE_METHODS: dict[str, str] = {
    STEWARD_DOCKER: "docker",
    STEWARD_NIX: "nix",
    STEWARD_APT_TERMUX: "apt",
}


def _steward_refusal(steward: str) -> UpdateRefusal:
    """Refusal for a tree sealed by ``steward``."""
    from hermes_cli.steward import steward_update_message

    method = _STEWARD_UPDATE_METHODS.get(steward)
    if method == "docker":
        return _refusal(steward, method)
    if method is not None:
        return _refusal(steward, method, lambda _command: steward_update_message(steward))
    # desktop-app and future package managers have no CLI remediation: the
    # steward's own instructions are the remediation, and
    # recommended_update_command_for_method would falsely answer "hermes
    # update" for methods it doesn't know.
    command = (
        "Manage updates from within the desktop app"
        if steward == STEWARD_DESKTOP
        else f"update via {steward}"
    )
    return UpdateRefusal(code=steward, message=steward_update_message(steward), update_command=command)


def evaluate_update_admission(project_root: Path) -> Optional[UpdateRefusal]:
    """Return an :class:`UpdateRefusal` when in-place update must not run.

    ``None`` means the install is eligible for in-place update (git checkout or unknown-but-
    mutable). Never raises; on any internal error it falls back to the heuristic layer only.
    """
    if is_commit_build(project_root):
        return UpdateRefusal("commit-build", COMMIT_BUILD_UPDATE_MESSAGE, "")

    # Layer 1: baked provenance marker — authoritative when present.
    try:
        from hermes_cli.image_provenance import read_image_provenance

        provenance = read_image_provenance()
        if provenance is not None:
            if not provenance.valid:
                # Present but malformed: still image-managed — an integrity defect is never
                # permission to mutate the image in place.
                return _refusal("image-marker-invalid", "docker", lambda command: (
                    "✗ This install is image-managed, but its provenance "
                    f"marker is invalid ({provenance.error}).\n"
                    "  In-place update is disabled. Update by pulling a "
                    f"new image:\n    {command}"
                ))
            return _refusal("image-marker", provenance.manager)
    except Exception as exc:
        logger.debug("Image provenance check failed (using heuristics): %s", exc)

    # Layer 2: install stamp / steward classification. A sealed tree (no
    # ``.git``) belongs to a steward — the desktop app bundle, a Docker
    # image, the Nix store — and only the steward updates it. This is the
    # rung that covers ``desktop-app``, which the heuristics below never
    # detect (the payload has no .install_method stamp and no .git).
    try:
        from hermes_cli.steward import sealed_steward

        steward = sealed_steward(project_root)
        if steward is None:
            from hermes_constants import is_termux

            if is_termux():
                from hermes_cli.steward import SOURCE_ON_TERMUX_UPDATE_COMMAND, SOURCE_ON_TERMUX_UPDATE_MESSAGE

                return UpdateRefusal(
                    code=STEWARD_APT_TERMUX,
                    message=SOURCE_ON_TERMUX_UPDATE_MESSAGE,
                    update_command=SOURCE_ON_TERMUX_UPDATE_COMMAND,
                )
        elif steward != "unknown":
            return _steward_refusal(steward)
    except Exception as exc:
        logger.debug("Steward admission check failed: %s", exc)

    # Layer 3: pre-existing filesystem heuristics, verbatim semantics.
    try:
        from hermes_cli.config import detect_install_method, is_nix_install_method

        method = detect_install_method(project_root)
        if method == "docker":
            return _refusal("docker", method)
        if is_nix_install_method(method) or method == "apt":
            return _refusal(method if method == "apt" else "nix", method)
    except Exception as exc:
        logger.debug("Install-method admission check failed: %s", exc)

    # After the image/package heuristics: a reviewed live-base git checkout. A container or package
    # install with a bind-mounted .git keeps its own update guidance; only a plain source checkout is
    # refused here with the reviewed deploy route.
    try:
        refusal = managed_branch_refusal(project_root)
        if refusal is not None:
            return refusal
    except Exception as exc:
        logger.debug("Managed-branch admission check failed: %s", exc)

    # Last: a sealed install keeps its own guidance. Otherwise its dependency sync is refused
    # (pm.environments.refuse_dependency_change), and only after the pull.
    try:
        from pm.environments import named_install_state_dir

        if named_install_state_dir() is not None:
            return UpdateRefusal("launcher-environment", LAUNCHER_ENVIRONMENT_UPDATE_MESSAGE, "")
    except ImportError as exc:  # a process booted before the name existed imports this module after a pull
        logger.debug("Launcher-environment check failed: %s", exc)
    return None


def record_refusal_receipt(refusal: UpdateRefusal) -> None:
    """Write a minimal ``refused`` receipt for a blocked update attempt.

    Gives fleet tooling a durable record that an update was ATTEMPTED and refused ("not updatable in
    place, use <command>") instead of a silent nothing. Best-effort; never raises.
    """
    try:
        from hermes_cli.update_receipt import begin_update_receipt, finalize_update_receipt, record_step

        begin_update_receipt()
        detail = f"not updatable in place ({refusal.code})"
        detail += f"; use: {refusal.update_command}" if refusal.update_command else f"; {refusal.message}"
        record_step("admission", False, detail)
        finalize_update_receipt("refused", stop_reason=refusal.code)
    except Exception as exc:
        logger.debug("Could not record refusal receipt: %s", exc)
