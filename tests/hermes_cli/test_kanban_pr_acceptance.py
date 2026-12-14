"""Two lifecycle invariants, using real SQLite and a local GitHub HTTP contract."""
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_pr_acceptance as acceptance
from hermes_cli.kanban_db_connect import connect


@pytest.fixture
def github(tmp_path, monkeypatch):
    state = {"conclusion": "success", "head": "a" * 40, "reads": 0, "requests": []}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            state["requests"].append(self.path)
            sha = state["head"]
            if self.path == "/graphql":
                value = {"data": {"repository": {"pullRequest": {
                    "headRefOid": sha, "baseRefName": "main", "state": "OPEN",
                    "baseRef": {"branchProtectionRule": {"requiredStatusChecks": [
                        {"context": "required", "app": {"databaseId": 1}}]}}}}}}
            elif "/rules/branches/" in self.path:
                value = [[]]
            elif "/check-runs" in self.path:
                run = {"id": 42, "name": "required", "head_sha": sha,
                       "app": {"id": 1}, "status": "in_progress" if state["conclusion"] == "pending" else "completed", "conclusion": state["conclusion"],
                       "html_url": "https://github.com/acme/repo/actions/runs/42"}
                if state.get("stale"):
                    run["head_sha"] = "b" * 40
                runs = [] if state.get("missing") else [run]
                value = [{"total_count": 100 + len(runs), "check_runs": [
                    {**run, "id": 1000 + i, "name": "optional", "conclusion": "skipped"}
                    for i in range(100)]}, {"total_count": 100 + len(runs), "check_runs": runs}]
                if state.get("race"):
                    state["race"]()
                if state.get("head_change"):
                    state["head"] = "b" * 40
            elif "/statuses" in self.path:
                value = [[]]
            elif "/pulls/" in self.path:
                value = {"head": {"sha": sha}, "base": {"ref": "main"}, "state": "open"}
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(value).encode())

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    shim = tmp_path / "bin"
    shim.mkdir()
    gh = shim / "gh"
    gh.write_text(f"#!{sys.executable}\nimport sys,urllib.request\n"
                  f"u='http://127.0.0.1:{server.server_port}/'+sys.argv[2]\n"
                  "print(urllib.request.urlopen(u).read().decode())\n")
    gh.chmod(0o755)
    monkeypatch.setenv("PATH", str(shim) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    kb.init_db()
    try:
        yield state
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.platforms("linux")
def test_pr_completion_requires_current_required_evidence(github):
    with connect() as conn:
        for conclusion in ("failure", "pending", "cancelled", "timed_out", "action_required", "neutral", "skipped", None, "success"):
            github.update(conclusion=conclusion, head="a" * 40)
            tid = kb.create_task(conn, title="Publish", completion_contract="acme/repo")
            ok = kb.complete_task(conn, tid, result="done", metadata={"published_pr": "https://github.com/acme/repo/pull/7"})
            assert ok is (conclusion == "success")
            task = kb.get_task(conn, tid)
            assert (task.status == "done") is ok
            receipts = [json.loads(r[0]) for r in conn.execute(
                "SELECT payload FROM task_events WHERE task_id=? AND kind='pr_acceptance'", (tid,))]
            assert receipts and receipts[-1]["head_sha"] == "a" * 40
            if not ok:
                assert task.status in {"running", "ready", "blocked", "review"}
                assert "retry" in receipts[-1]["recovery"]
                assert receipts[-1]["checks"][0]["id"] == 42
        for fault in ("missing", "stale", "head_change"):
            github.update(conclusion="success", head="a" * 40)
            github[fault] = True
            tid = kb.create_task(conn, title=fault, completion_contract="acme/repo")
            assert not kb.complete_task(conn, tid, result="done", metadata={"published_pr": "https://github.com/acme/repo/pull/7"})
            assert kb.get_task(conn, tid).status != "done"
            github.pop(fault)
        # Omission and a sibling repository cannot downgrade the stored declaration.
        tid = kb.create_task(conn, title="publish", completion_contract="acme/repo")
        assert not kb.complete_task(conn, tid, summary="local green")
        assert not kb.complete_task(conn, tid, result="done", metadata={"published_pr": "https://github.com/other/repo/pull/7"})
        before = len(github["requests"])
        local = kb.create_task(conn, title="local", completion_contract="local-only")
        assert kb.complete_task(conn, local, summary="https://github.com/acme/repo/pull/7 is background context")
        assert len(github["requests"]) == before


@pytest.mark.platforms("linux")
def test_acceptance_receipts_and_terminal_write_share_run_ownership(github):
    with connect() as conn:
        for conclusion in ("success", "failure"):
            tid = kb.create_task(conn, title="race", completion_contract="acme/repo")
            owner = kb.claim_task(conn, tid)
            run_id = owner.current_run_id
            def reclaim():
                with connect() as rival:
                    assert kb.block_task(rival, tid, reason="Reassigned during acceptance")
                    assert kb.unblock_task(rival, tid)
                    github["replacement"] = kb.claim_task(rival, tid).current_run_id
            github.update(conclusion=conclusion, race=reclaim)
            assert not kb.complete_task(conn, tid, result="done", expected_run_id=run_id,
                metadata={"published_pr": "https://github.com/acme/repo/pull/7"})
            assert kb.get_task(conn, tid).current_run_id == github["replacement"]
            assert github["replacement"] != run_id
            assert kb.get_task(conn, tid).status != "done"
            assert conn.execute("SELECT count(*) FROM task_events WHERE task_id=? AND kind='pr_acceptance'", (tid,)).fetchone()[0] == 0
            github.pop("race")


# --- #122689: acceptance must read the repo as the ASSIGNEE profile's gh login ---

@pytest.mark.platforms("posix")
def test_acceptance_runs_gh_as_the_assignee_profile(tmp_path, monkeypatch):
    """The gh child env carries the assignee's own GH credentials (its .env),
    never the ambient/launch residue, and an invisible repo is classified
    `auth` naming the repository — not a retryable `infra` failure."""
    from pathlib import Path

    launch_home = tmp_path / "home"
    launch_home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(launch_home))
    assignee_home = launch_home / "profiles" / "b"
    assignee_home.mkdir(parents=True)
    (assignee_home / ".env").write_text("GH_TOKEN=b-token\nBWS_ACCESS_TOKEN=b-vault\n"
                                        "OP_SERVICE_ACCOUNT_TOKEN=b-op\n", encoding="utf-8")
    # Ambient residue that must NOT decide the login.
    monkeypatch.setenv("GH_TOKEN", "launch-token")
    monkeypatch.setenv("GH_CONFIG_DIR", "/nonexistent/launch/gh")

    env_dump = tmp_path / "gh_env.json"
    shim = tmp_path / "bin"
    shim.mkdir()
    gh = shim / "gh"
    gh.write_text(f"#!{sys.executable}\nimport json, os\n"
                  f"json.dump(dict(os.environ), open({str(env_dump)!r}, 'w'))\n"
                  "print(json.dumps({'data': {'repository': None}}))\n")
    gh.chmod(0o755)
    monkeypatch.setenv("PATH", str(shim) + os.pathsep + os.environ["PATH"])
    kb.init_db()
    with connect() as conn:
        tid = kb.create_task(conn, title="as-b", completion_contract="acme/repo", assignee="b")
        assert not kb.complete_task(conn, tid, result="done",
                                    metadata={"published_pr": "https://github.com/acme/repo/pull/7"})
        assert kb.get_task(conn, tid).status != "done"
        receipts = [json.loads(r[0]) for r in conn.execute(
            "SELECT payload FROM task_events WHERE task_id=? AND kind='pr_acceptance'", (tid,))]
        assert receipts[-1]["classification"] == "auth"
        assert "acme/repo" in receipts[-1]["detail"]
    captured = json.loads(env_dump.read_text())
    assert captured["GH_TOKEN"] == "b-token"
    # gh never needs the profile's vault bootstrap token, even though its .env holds one.
    assert "BWS_ACCESS_TOKEN" not in captured and "OP_SERVICE_ACCOUNT_TOKEN" not in captured
    assert captured.get("GH_CONFIG_DIR") != "/nonexistent/launch/gh"
    assert "credentials" in (kb.get_task(conn, tid).last_failure_error or "")


@pytest.mark.platforms("posix")
def test_assignee_without_own_gh_login_never_falls_through_to_ambient_login(tmp_path, monkeypatch):
    """An assignee profile with no GH_TOKEN/GH_CONFIG_DIR of its own must not inherit the
    launch user's ~/.config/gh (HOME/XDG_CONFIG_HOME stay the launch process's): gh is pinned
    to a profile-owned config dir, its 'not logged in' exit is classified `auth` naming the profile."""
    launch_home = tmp_path / "home"
    launch_home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(launch_home))
    assignee_home = launch_home / "profiles" / "b"
    assignee_home.mkdir(parents=True)
    (assignee_home / ".env").write_text("", encoding="utf-8")
    monkeypatch.setenv("GH_TOKEN", "launch-token")
    monkeypatch.setenv("GH_CONFIG_DIR", "/nonexistent/launch/gh")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "launch-xdg"))

    env_dump = tmp_path / "gh_env.json"
    shim = tmp_path / "bin"
    shim.mkdir()
    gh = shim / "gh"
    # Real gh: GH_CONFIG_DIR wins; a config dir without hosts.yml means "not logged in" (exit 4).
    gh.write_text(f"#!{sys.executable}\nimport json, os, pathlib, sys\n"
                  f"pathlib.Path({str(env_dump)!r}).write_text(json.dumps(dict(os.environ)), encoding='utf-8')\n"
                  "if 'GH_CONFIG_DIR' in os.environ and not os.path.exists(os.environ['GH_CONFIG_DIR']):\n"
                  "    sys.exit(4)\n"
                  "print(json.dumps({'data': {'repository': None}}))\n")
    gh.chmod(0o755)
    monkeypatch.setenv("PATH", str(shim) + os.pathsep + os.environ["PATH"])
    kb.init_db()
    with connect() as conn:
        tid = kb.create_task(conn, title="as-b", completion_contract="acme/repo", assignee="b")
        assert not kb.complete_task(conn, tid, result="done",
                                    metadata={"published_pr": "https://github.com/acme/repo/pull/7"})
        receipt = json.loads(conn.execute(
            "SELECT payload FROM task_events WHERE task_id=? AND kind='pr_acceptance'", (tid,)).fetchone()[0])
    assert receipt["classification"] == "auth"
    assert "'b'" in receipt["detail"] and "no login" in receipt["detail"]
    captured = json.loads(env_dump.read_text(encoding="utf-8-sig"))
    assert captured["GH_CONFIG_DIR"] == str(assignee_home / "gh")
    assert "GH_TOKEN" not in captured and "GITHUB_TOKEN" not in captured


@pytest.mark.platforms("posix")
def test_gh_env_carries_only_gh_credentials_not_the_whole_profile_scope(tmp_path, monkeypatch):
    """#134669: gh needs only its own login, so the child env must not overlay the assignee
    profile's entire secret scope — provider keys and adapter secrets stay out — while the
    #122689 identity guarantees still hold (the assignee's own GH_TOKEN wins over ambient)."""
    from hermes_cli.kanban_pr_acceptance import _gh_env

    launch_home = tmp_path / "home"
    launch_home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(launch_home))
    assignee_home = launch_home / "profiles" / "b"
    assignee_home.mkdir(parents=True)
    (assignee_home / ".env").write_text(
        "GH_TOKEN=b-token\nWEIXIN_ADAPTER_SECRET=wx-secret-xyz\nPROVIDER_API_KEY=sk-zzz-999\n",
        encoding="utf-8")
    # Ambient residue that must not decide the login.
    monkeypatch.setenv("GH_TOKEN", "launch-token")

    env = _gh_env(str(assignee_home)) or {}
    assert env["GH_TOKEN"] == "b-token"  # assignee identity preserved over ambient
    assert "WEIXIN_ADAPTER_SECRET" not in env  # non-gh profile secret stays out
    assert "PROVIDER_API_KEY" not in env  # the assignee's provider key stays out too
    # Ambient GH_CONFIG_DIR is dropped and no fail-closed pin fires (a GH_TOKEN exists),
    # so gh's config dir is simply absent from the child env.
    assert "GH_CONFIG_DIR" not in env


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("token_key", ["GH_ENTERPRISE_TOKEN", "GITHUB_ENTERPRISE_TOKEN"])
def test_enterprise_only_profile_still_gets_the_fail_closed_pin(tmp_path, monkeypatch, token_key):
    """Every acceptance call targets github.com, where gh ignores the enterprise token vars and
    GH_HOST. A profile holding only an enterprise login therefore has no github.com login: it
    must get the pin, not fall through to the launcher's ~/.config/gh/hosts.yml (#134669)."""
    from hermes_cli.kanban_pr_acceptance import _gh_env

    launch_home = tmp_path / "home"
    launch_home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(launch_home))
    assignee_home = launch_home / "profiles" / "b"
    assignee_home.mkdir(parents=True)
    (assignee_home / ".env").write_text(f"GH_HOST=ghe.corp\n{token_key}=ghe-token\n", encoding="utf-8")
    monkeypatch.setenv("GH_TOKEN", "launch-token")

    env = _gh_env(str(assignee_home)) or {}
    assert env.get("GH_TOKEN") != "launch-token"
    assert token_key not in env and "GH_HOST" not in env
    assert env["GH_CONFIG_DIR"] == str(assignee_home / "gh")


@pytest.mark.platforms("posix")
def test_gh_env_drops_ambient_enterprise_login_on_loginless_profile(tmp_path, monkeypatch):
    """#134669 follow-up: the enterprise login keys are on no strip list, so an ambient
    GHE token (the launcher's) surviving into a routed profile with no gh login of its
    own would satisfy the fail-closed check and run gh as the launcher — the #122689
    identity leak for GitHub Enterprise. The trio must be dropped, and the pin must fire."""
    from hermes_cli.kanban_pr_acceptance import _gh_env

    launch_home = tmp_path / "home"
    launch_home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(launch_home))
    assignee_home = launch_home / "profiles" / "b"
    assignee_home.mkdir(parents=True)
    (assignee_home / ".env").write_text("OPENAI_API_KEY=sk-aaa\n", encoding="utf-8")
    # Ambient enterprise login the launcher happens to carry.
    monkeypatch.setenv("GH_HOST", "ghe.corp")
    monkeypatch.setenv("GH_ENTERPRISE_TOKEN", "launch-ghe")
    monkeypatch.setenv("GITHUB_ENTERPRISE_TOKEN", "launch-ghe-2")

    env = _gh_env(str(assignee_home)) or {}
    assert "GH_HOST" not in env and "GH_ENTERPRISE_TOKEN" not in env
    assert "GITHUB_ENTERPRISE_TOKEN" not in env
    # No login of its own survived, so the fail-closed pin fires instead of a fall-through.
    assert env["GH_CONFIG_DIR"] == str(assignee_home / "gh")


@pytest.mark.platforms("posix")
def test_gh_env_keeps_the_assignee_profiles_own_proxy(tmp_path, monkeypatch):
    """A routed child loses the launcher's .env, so a proxy in the assignee's own .env must still
    reach gh or it cannot reach github.com; a proxy is not a login, so the pin still fires."""
    from hermes_cli.kanban_pr_acceptance import _gh_env

    launch_home = tmp_path / "home"
    launch_home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(launch_home))
    assignee_home = launch_home / "profiles" / "b"
    assignee_home.mkdir(parents=True)
    (assignee_home / ".env").write_text("HTTPS_PROXY=http://corp-proxy:3128\nNO_PROXY=localhost\n",
                                        encoding="utf-8")

    env = _gh_env(str(assignee_home)) or {}
    assert env["HTTPS_PROXY"] == "http://corp-proxy:3128" and env["NO_PROXY"] == "localhost"
    assert env["GH_CONFIG_DIR"] == str(assignee_home / "gh")


@pytest.mark.platforms("posix")
def test_gh_env_empty_transport_var_in_assignee_env_clears_the_inherited_one(tmp_path, monkeypatch):
    """``NO_PROXY=`` in the assignee's .env clears a shell-wide ``NO_PROXY=*`` (else gh would bypass
    the assignee's proxy); an empty login key still is no login, so the pin fires."""
    from hermes_cli.kanban_pr_acceptance import _gh_env

    launch_home = tmp_path / "home"
    launch_home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(launch_home))
    monkeypatch.setenv("NO_PROXY", "*")
    assignee_home = launch_home / "profiles" / "b"
    assignee_home.mkdir(parents=True)
    (assignee_home / ".env").write_text("GH_TOKEN=\nHTTPS_PROXY=http://corp-proxy:3128\nNO_PROXY=\n",
                                        encoding="utf-8")

    env = _gh_env(str(assignee_home)) or {}
    assert env["HTTPS_PROXY"] == "http://corp-proxy:3128" and env["NO_PROXY"] == ""
    assert "GH_TOKEN" not in env and env["GH_CONFIG_DIR"] == str(assignee_home / "gh")


def test_assigned_card_with_unresolvable_profile_is_auth_not_ambient(tmp_path, monkeypatch):
    """A card assigned to a profile that no longer exists must not run gh as the completing
    process's ambient login: classification `auth` naming the profile, gh never invoked."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PATH", str(tmp_path / "empty-bin"))  # any gh spawn would fail as infra
    kb.init_db()
    with connect() as conn:
        tid = kb.create_task(conn, title="as-ghost", completion_contract="acme/repo", assignee="ghost")
        assert not kb.complete_task(conn, tid, result="done",
                                    metadata={"published_pr": "https://github.com/acme/repo/pull/7"})
        receipt = json.loads(conn.execute(
            "SELECT payload FROM task_events WHERE task_id=? AND kind='pr_acceptance'", (tid,)).fetchone()[0])
    assert receipt["classification"] == "auth"
    assert "'ghost'" in receipt["detail"] and "cannot be resolved" in receipt["detail"]


_PLAN_MESSAGE = "Upgrade to GitHub Pro or make this repository public to enable this feature."
_PLAN_ERROR = {"status": "403", "message": _PLAN_MESSAGE,
               "documentation_url": "https://docs.github.com/rest/repos/rules#get-rules-for-a-branch"}
_URL = "https://github.com/acme/repo/pull/7"


@pytest.fixture
def private_pr(monkeypatch):
    head, base, tip = "a" * 40, "b" * 40, "c" * 40
    pr = {"headRefOid": head, "baseRefName": "fix/live", "baseRefOid": base, "state": "MERGED",
          "isCrossRepository": False, "baseRef": {"name": "fix/live", "target": {"oid": tip},
                                                   "branchProtectionRule": None},
          "reviewThreads": {"totalCount": 1, "pageInfo": {"hasNextPage": False},
                            "nodes": [{"isResolved": True}]}}
    repo = {"nameWithOwner": "acme/repo", "visibility": "PRIVATE", "viewerPermission": "ADMIN",
            "owner": {"__typename": "User", "databaseId": 169416900}, "pullRequest": pr}
    data = {"graphql": {"data": {"repository": repo}}, "rules": [_PLAN_ERROR.copy()],
            "error": f"gh: {_PLAN_MESSAGE} (HTTP 403)"}

    data.update({
        "branches/fix%2Flive": {"name": "fix/live", "protected": False, "commit": {"sha": tip},
            "protection": {"enabled": False, "required_status_checks": {
                "enforcement_level": "off", "checks": [], "contexts": []}}},
        "trees": {"data": {"repository": {"head": None, "base": None}}},
        "actions/workflows": {"total_count": 0, "workflows": []},
        "actions/runs": {"total_count": 0, "workflow_runs": []},
        f"commits/{head}/check-runs": [{"total_count": 1, "check_runs": [{
            "id": 42, "name": "Hermes Review", "app": {"id": 5660439}, "head_sha": head,
            "status": "completed", "conclusion": "success",
            "output": {"title": "No blocking issues (0 open findings)"}}]}],
        f"commits/{head}/status": {"sha": head, "total_count": 0, "statuses": [], "state": "pending"},
        "issues/7/comments": [[{"id": 5, "performed_via_github_app": {"id": 5660439},
            "body": ("<!-- hermes-review:summary -->\n## 🪽 Hermes Review\n\n"
                     f"✅ **No blocking issues** · reviewed [`{head[:7]}`](https://github.com/acme/repo/commits/{head})"
                     " with `model`\n### Open findings (0)\n")}]],
        "pulls/7": {"number": 7, "head": {"sha": head}, "state": "closed", "merged": True, "comments": 1,
                    "base": {"ref": "fix/live", "sha": base, "repo": {"full_name": "acme/repo",
                             "private": True, "visibility": "private", "owner": {"type": "User", "id": 169416900}}}},
    })

    def gh(command, **kwargs):
        endpoint = command[2].removeprefix("repos/acme/repo/").split("?")[0]
        if endpoint == "rules/branches/fix%2Flive" and data["error"]:
            raise subprocess.CalledProcessError(1, command, output=json.dumps(data["rules"]), stderr=data["error"])
        if endpoint == "graphql" and "reviewThreads" in command[-1]:
            repo.update(data["trees"]["data"]["repository"])
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps(data[endpoint]))

    monkeypatch.setattr(acceptance.subprocess, "run", gh)
    return data


@pytest.mark.parametrize(("body", "error", "kind"), [
    ([_PLAN_ERROR], f"gh: {_PLAN_MESSAGE} (HTTP 403)", "policy"),
    ([], f"gh: {_PLAN_MESSAGE} (HTTP 403)", "auth"),
    ([_PLAN_ERROR], "gh: private diagnostic (HTTP 403)", "auth"),
    ([_PLAN_ERROR], "gh: private diagnostic (HTTP 401)", "auth"),
    ([], "gh: API rate limit exceeded (HTTP 403)", "infra"),
    ([], "gh: private diagnostic (HTTP 429)", "infra"),
])
def test_rules_refusal_requires_exact_plan_evidence(private_pr, body, error, kind):
    private_pr.update(rules=body, error=error)
    private_pr["graphql"]["data"]["repository"]["visibility"] = "PUBLIC"
    result = acceptance.collect_acceptance(_URL, _URL)
    assert not result["ok"] and result["classification"] == kind
    assert "private diagnostic" not in json.dumps(result)


def test_merged_personal_policy_receipt(private_pr):
    result = acceptance.collect_acceptance(_URL, _URL)
    assert result["ok"], result
    assert result["policy"] == "personal-plan-review"
    assert result["required"] == [{"context": "Hermes Review", "app_id": 5660439}]
    assert result["checks"][0]["id"] == 42
    assert result["head_sha"] == "a" * 40 and result["base_ref"] == "fix/live"
    assert result["resolved_threads"] == 1


@pytest.mark.parametrize(("key", "value"), [
    ("owner", {"databaseId": 169416900, "__typename": "Organization"}),
    ("owner", {"databaseId": 89, "__typename": "User"}), ("viewerPermission", "READ"),
    ("nameWithOwner", "other/repo"), ("visibility", "PUBLIC"),
    ("pullRequest.state", "OPEN"), ("pullRequest.isCrossRepository", True),
    ("pullRequest.baseRef.branchProtectionRule", {"requiredStatusChecks": [{"context": "ci"}]}),
    ("pullRequest.baseRef.target.oid", "d" * 40), ("pullRequest.baseRef.name", "main"),
    ("pullRequest.reviewThreads.nodes", [{"isResolved": False}]),
    ("pullRequest.reviewThreads.totalCount", 2), ("pullRequest.reviewThreads.pageInfo.hasNextPage", True),
])
def test_plan_does_not_waive_identity_protection_or_review(private_pr, key, value):
    node = private_pr["graphql"]["data"]["repository"]
    *path, field = key.split(".")
    for part in path:
        node = node[part]
    node[field] = value
    assert not acceptance.collect_acceptance(_URL, _URL)["ok"]


@pytest.mark.parametrize("mutation", [
    "protected", "required", "no_policy", "workflow", "head_workflow", "run", "missing", "partial",
    "wrong_app", "open_finding", "stale", "summary", "summary_app", "head_change", "base_change",
    "status_partial", "status_pending", "status_failure", "status_stale", "missing_head",
])
def test_plan_rejects_incomplete_or_conflicting_evidence(private_pr, mutation):
    head = "a" * 40
    ref = private_pr["branches/fix%2Flive"]
    page = private_pr[f"commits/{head}/check-runs"][0]
    review = page["check_runs"][0]
    summary = private_pr["issues/7/comments"][0][0]
    status = private_pr[f"commits/{head}/status"]
    pr = private_pr["pulls/7"]
    changes = {
        "protected": lambda: ref.update(protected=True),
        "required": lambda: ref["protection"]["required_status_checks"].update(contexts=["extra"]),
        "no_policy": lambda: private_pr.update(error=None, **{"rules/branches/fix%2Flive": [[]]}),
        "workflow": lambda: private_pr["actions/workflows"].update(total_count=1, workflows=[{"id": 1}]),
        "head_workflow": lambda: private_pr["trees"]["data"]["repository"].update(head={"oid": head}),
        "run": lambda: private_pr["actions/runs"].update(total_count=1),
        "missing": lambda: page.update(total_count=0, check_runs=[]),
        "partial": lambda: page.update(total_count=2),
        "wrong_app": lambda: review.update(app={"id": 7}),
        "open_finding": lambda: review["output"].update(title="No blocking issues (1 open finding)"),
        "stale": lambda: review.update(head_sha="b" * 40),
        "summary": lambda: summary.update(body=summary["body"].replace("(0)", "(1)")),
        "summary_app": lambda: summary.update(performed_via_github_app=None),
        "head_change": lambda: pr["head"].update(sha="b" * 40),
        "base_change": lambda: pr["base"].update(ref="main"),
        "status_partial": lambda: status.update(total_count=1),
        "status_pending": lambda: status.update(total_count=1, statuses=[{"id": 19, "context": "ci", "state": "pending"}]),
        "status_failure": lambda: status.update(total_count=1, state="failure", statuses=[{"id": 19, "context": "ci", "state": "failure"}]),
        "status_stale": lambda: status.update(sha="b" * 40),
        "missing_head": lambda: (review.pop("head_sha"), review.update(sha=head)),
    }
    changes[mutation]()
    result = acceptance.collect_acceptance(_URL, _URL)
    assert not result["ok"]
    if mutation in {"wrong_app", "summary", "partial"}:
        assert result["policy"] == "personal-plan-review"
        assert "evidence" in result["detail"] and "no verified alternative" not in result["detail"]


@pytest.mark.parametrize("conclusion", ["success", "neutral", "skipped", "failure", None])
@pytest.mark.parametrize("extra", [True, False])
def test_plan_requires_every_check_to_succeed(private_pr, conclusion, extra):
    page = private_pr[f"commits/{'a' * 40}/check-runs"][0]
    if extra:
        page["check_runs"].append({**page["check_runs"][0], "id": 43, "name": "ci"})
        page["total_count"] += 1
    page["check_runs"][-1].update(conclusion=conclusion, status="completed" if conclusion else "in_progress")
    result = acceptance.collect_acceptance(_URL, _URL)
    assert result["ok"] is (conclusion == "success")
