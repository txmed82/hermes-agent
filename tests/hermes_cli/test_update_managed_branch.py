"""``hermes update`` refuses on a reviewed live-base checkout (update_contract.managed_branch_refusal).

A live checkout on ``colin/live-base-*`` carries local commits on top of an upstream release; an
in-place update would switch it to the upstream release commit and leave them behind.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from hermes_cli import update_contract
from hermes_cli.update_contract import evaluate_update_admission, managed_branch_refusal


def _git(repo: Path, *args: str) -> str:
    cmd = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", *args]
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setattr(update_contract, "_managed_branch_prefixes",
                        lambda: update_contract.DEFAULT_MANAGED_BRANCH_PREFIXES)
    root = tmp_path / "checkout"
    subprocess.run(["git", "init", "-q", "-b", "main", str(root)], check=True)
    (root / "a.txt").write_text("1\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "one")
    return root


def test_live_base_branch_is_refused_with_the_deploy_route(repo):
    _git(repo, "checkout", "-q", "-b", "colin/live-base-v1.1.2")
    refusal = managed_branch_refusal(repo)
    assert refusal is not None and refusal.code == "managed-branch"
    assert "colin/live-base-v1.1.2" in refusal.message
    assert "deploy_live.py" in refusal.update_command
    # The shared admission gate (CLI --check and apply, Desktop's Update button) returns the same refusal.
    assert evaluate_update_admission(repo) == refusal


def test_a_detached_head_beside_a_live_base_branch_is_refused(repo):
    _git(repo, "branch", "colin/live-base-v0.23.6")
    _git(repo, "pack-refs", "--all")  # packed refs count as much as loose ones
    _git(repo, "checkout", "-q", "--detach", "HEAD")
    refusal = managed_branch_refusal(repo)
    assert refusal is not None and "detached" in refusal.message
    assert "colin/live-base-v0.23.6" in refusal.message


def test_a_worktree_on_a_live_base_branch_is_refused(repo, tmp_path):
    worktree = tmp_path / "wt"
    _git(repo, "worktree", "add", "-q", "-b", "colin/live-base-x", str(worktree))
    assert managed_branch_refusal(worktree) is not None


@pytest.mark.parametrize("branch", ["main", "feature/colin-live-base", "colin/live-basement"])
def test_other_branches_update_as_before(repo, branch):
    if branch != "main":
        _git(repo, "checkout", "-q", "-b", branch)
    assert managed_branch_refusal(repo) is None


def test_detached_without_a_live_base_branch_updates_as_before(repo):
    _git(repo, "checkout", "-q", "--detach", "HEAD")
    assert managed_branch_refusal(repo) is None


def test_an_empty_prefix_list_lets_an_update_through(repo, monkeypatch):
    _git(repo, "checkout", "-q", "-b", "colin/live-base-v1.1.2")
    monkeypatch.setattr(update_contract, "_managed_branch_prefixes", lambda: ())
    assert managed_branch_refusal(repo) is None


@pytest.mark.parametrize(("configured", "expected"), [
    (None, ("colin/live-base-",)),
    ([], ()),
    ("ops/live-", ("ops/live-",)),
    (["ops/live-", " ", 3], ("ops/live-",)),
    (42, ("colin/live-base-",)),
])
def test_prefixes_come_from_updates_config(monkeypatch, configured, expected):
    import hermes_cli.config as config

    updates = {} if configured is None else {"managed_branch_prefixes": configured}
    monkeypatch.setattr(config, "load_config_readonly", lambda: {"updates": updates})
    assert update_contract._managed_branch_prefixes() == expected


def test_no_git_checkout_is_not_refused(tmp_path):
    assert managed_branch_refusal(tmp_path) is None


def test_one_run_environment_override(repo, monkeypatch):
    _git(repo, "checkout", "-q", "-b", "colin/live-base-v1.1.2")
    assert managed_branch_refusal(repo) is not None
    monkeypatch.setenv("HERMES_ALLOW_MANAGED_BRANCH_UPDATE", "1")
    assert managed_branch_refusal(repo) is None
    assert evaluate_update_admission(repo) is None
    monkeypatch.setenv("HERMES_ALLOW_MANAGED_BRANCH_UPDATE", "0")
    assert managed_branch_refusal(repo) is not None


def test_docker_heuristic_keeps_its_update_guidance_over_a_managed_branch(repo, monkeypatch):
    """A container install with a bind-mounted .git is still updated by pulling its image."""
    import hermes_cli.config as config
    import hermes_cli.steward as steward

    _git(repo, "checkout", "-q", "-b", "colin/live-base-v1.1.2")
    monkeypatch.setattr("hermes_cli.image_provenance.IMAGE_PROVENANCE_PATH", repo.parent / "absent.json")
    monkeypatch.setattr(steward, "sealed_steward", lambda *a, **k: None)
    monkeypatch.setattr(config, "detect_install_method", lambda *a, **k: "docker")
    refusal = evaluate_update_admission(repo)
    assert refusal is not None and refusal.code == "docker"


def test_update_check_payload_is_not_applyable_on_a_managed_branch(repo, monkeypatch):
    import asyncio

    from hermes_cli import version_info
    from hermes_cli.web_routers import actions

    _git(repo, "checkout", "-q", "-b", "colin/live-base-v1.1.2")
    monkeypatch.setattr("hermes_cli.image_provenance.IMAGE_PROVENANCE_PATH", repo.parent / "absent.json")
    monkeypatch.setattr(actions, "_server_path", lambda name: repo)
    monkeypatch.setattr(actions, "_dashboard_local_update_managed_externally", lambda: False)
    monkeypatch.setattr(actions, "is_commit_build", lambda root: False)
    version_info._reset_version_info_cache()
    payload = asyncio.run(actions._build_update_check_payload(force=True, profile=None))
    assert payload["can_apply"] is False
    assert payload["update_available"] is False
    assert payload["channel_selectable"] is False
    assert "colin/live-base-v1.1.2" in payload["message"]
    assert "deploy_live.py" in payload["update_command"]
    assert actions._UPDATE_REFUSAL_ERROR_CODES["managed-branch"] == "managed_branch_update_required"
