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
from tests.hermes_cli import test_objective_lanes, test_objective_returns


boards = test_objective_returns.boards
enabled = test_objective_lanes.enabled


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


_HEAD, _BASE = "a" * 40, "b" * 40
_CI = ".github/workflows/ci.yml"
_CI_TEXT = "on:\n  pull_request:\n    branches: ['fix/**']\njobs: {}\n"


@pytest.fixture
def own_pr(monkeypatch):
    return _github_data(monkeypatch)


def _github_data(monkeypatch):
    """A merged PR in a private repo of the pinned owner: plan refuses rules, CI and review green."""
    pr = {"headRefOid": _HEAD, "baseRefName": "fix/live", "baseRefOid": _BASE, "state": "MERGED",
          "isCrossRepository": False, "baseRef": {"branchProtectionRule": None}}
    data = {
        "repo": {"nameWithOwner": "acme/repo", "visibility": "PRIVATE", "viewerPermission": "ADMIN",
                 "owner": {"__typename": "User", "databaseId": 169416900}, "pullRequest": pr},
        "threads": [[{"isResolved": True}]],
        "workflows": {"ci.yml": _CI_TEXT}, "commit": {"oid": _HEAD},
        "rules": [_PLAN_ERROR.copy()], "error": f"gh: {_PLAN_MESSAGE} (HTTP 403)",
        "branches/fix%2Flive": {"name": "fix/live", "protected": False,
            "protection": {"enabled": False, "required_status_checks": {"checks": [], "contexts": []}}},
        f"commits/{_HEAD}/check-runs": [
            {"id": 42, "name": "Hermes Review", "app": {"id": 5660439}, "head_sha": _HEAD,
             "check_suite": {"id": 1}, "status": "completed", "conclusion": "success"},
            {"id": 43, "name": "tests", "app": {"id": 15368}, "head_sha": _HEAD,
             "check_suite": {"id": 2}, "status": "completed", "conclusion": "success"}],
        f"commits/{_HEAD}/status": {"sha": _HEAD, "total_count": 0, "statuses": [], "state": "pending"},
        "actions/runs": [{"id": 7, "path": _CI, "event": "pull_request", "head_sha": _HEAD,
                          "check_suite_id": 2, "status": "completed", "conclusion": "success"}],
        "actions/workflows": [{"id": 8, "path": _CI, "state": "active"}],
        "pulls/7/files": [{"filename": "src/app.py"}],
        # A minor finding that was answered and resolved still shows as open in the summary's count.
        "issues/7/comments": [{"id": 5, "performed_via_github_app": {"id": 5660439},
            "body": ("<!-- hermes-review:summary -->\n## 🪽 Hermes Review\n\n"
                     f"✅ **No blocking issues** · reviewed [`{_HEAD[:7]}`](https://github.com/acme/repo/commits/{_HEAD})"
                     " with `model`\n### Open findings (1)\n")}],
        "pulls/7": {"number": 7, "head": {"sha": _HEAD}, "state": "closed", "merged": True, "merge_commit_sha": "c" * 40,
                    "comments": 1, "changed_files": 1,
                    "base": {"ref": "fix/live", "sha": _BASE,
                             "repo": {"full_name": "acme/repo", "owner": {"id": 169416900}}}},
    }
    listings = {f"commits/{_HEAD}/check-runs": "check_runs", "actions/runs": "workflow_runs",
                "actions/workflows": "workflows", "actions/runs/7/attempts/1/jobs": "jobs"}

    def graphql(query):
        assert query.count("{") == query.count("}"), query  # GitHub refuses an unbalanced document
        if "reviewThreads" in query:
            pages = data["threads"]
            index = int(query.split('after:"')[1].split('"')[0]) if "after:" in query else 0
            node = {"pullRequest": {"reviewThreads": {
                "totalCount": data.get("thread_count", sum(map(len, pages))), "nodes": pages[index],
                "pageInfo": {"hasNextPage": index + 1 < len(pages), "endCursor": str(index + 1)}}}}
        elif ".github/workflows" in query:
            node = {"head": data["commit"], "object": data["workflows"] and {"entries": [
                {"name": n, "type": "blob", "object": {"text": t, "isTruncated": False}}
                for n, t in data["workflows"].items()]}}
        else:
            node = data["repo"]
        return {"data": {"repository": node}}

    def gh(command, **kwargs):
        endpoint = command[2].removeprefix("repos/acme/repo/").split("?")[0]
        if endpoint == "rules/branches/fix%2Flive" and data["error"]:
            raise subprocess.CalledProcessError(1, command, output=json.dumps(data["rules"]), stderr=data["error"])
        if endpoint == "graphql":
            value = graphql(command[-1])
        elif endpoint == "rules/branches/fix%2Flive":
            value = data["rules"]
        elif endpoint in listings:
            rows = data[endpoint]
            value = [{"total_count": data.get("total", {}).get(endpoint, len(rows)), listings[endpoint]: rows}]
        else:
            value = [data[endpoint]] if "--paginate" in command else data[endpoint]
        result = subprocess.CompletedProcess(command, 0, stdout=json.dumps(value))
        data.get("after", {}).get(endpoint, lambda: None)()
        return result

    monkeypatch.setattr(acceptance.subprocess, "run", gh)
    return data


@pytest.mark.parametrize("legacy", ["reader", "catch_all", "verifier", "evidence"])
def test_incompatible_worker_cannot_drop_named_ci(boards, enabled, monkeypatch, legacy):
    from hermes_cli import kanban_pr_acceptance_store as store, objectives
    from tools import kanban_tools

    conn, _ = boards
    spec = dict(test_objective_returns.SPEC, criteria={"suite": {"check": "suite", "ci": "tests"}})
    tid = kb.create_task(conn, title="check", assignee="default", created_by="default", goal_mode=True,
                         goal_max_turns=4, max_runtime_seconds=300, objective=spec, completion_contract=_URL)
    kb.claim_task(conn, tid)
    before = objectives.status(conn, tid)

    def legacy_reader(contract, published_pr, assignee=None):
        pytest.fail("must not retry without objective checks")

    if legacy == "reader":
        monkeypatch.setattr(store, "collect_acceptance", legacy_reader)
    elif legacy == "catch_all":
        monkeypatch.setattr(store, "collect_acceptance", lambda *a, **kw: pytest.fail("unnamed checks"))
    elif legacy == "evidence":
        monkeypatch.setattr(acceptance, "read_head", lambda *a: pytest.fail("old evidence reader"))
    else:
        monkeypatch.delattr(objectives, "_ci_binding")
    monkeypatch.setattr(acceptance, "_api", lambda *a, **kw: pytest.fail("unexpected read"))
    monkeypatch.setattr(objectives, "_ask", lambda *a, **kw: pytest.fail("unexpected judge"))
    with test_objective_returns.worker(conn, tid, "source"):
        result = json.loads(kanban_tools._handle_complete(dict(summary="verified", metadata=dict(
            published_pr=_URL, objective=dict(endpoint="positive", evidence={})))))
    assert "incompatible PR acceptance" in result["error"]
    after = objectives.status(conn, tid)
    assert before and after and before["event_id"] == after["event_id"]
    assert not kb._latest_event(conn, tid, "pr_acceptance")
    task = kb.get_task(conn, tid)
    assert task and task.status == "running" and task.current_run_id == before["run_id"]


def _worker_completion(branch, changed):
    from hermes_cli import objectives
    from tools import kanban_tools

    with pytest.MonkeyPatch.context() as mp:
        data = _named_pr(_github_data(mp), branch)
        trace = []
        runs = data[f"commits/{_HEAD}/check-runs"]
        data["after"] = {f"commits/{_HEAD}/check-runs": lambda: trace.append(runs[1]["id"])}

        def judge(*args, **kw):
            trace.append(kw["verified"]["tests"]["check_id"])
            if changed:
                runs[1]["id"] = data["actions/runs/7/attempts/1/jobs"][0]["id"] = 99
            return dict(verdict="done", criteria=["tests"], endpoint="positive")

        mp.setattr(objectives, "_ask", judge)
        result = json.loads(kanban_tools._handle_complete(dict(summary="verified", metadata=dict(
            published_pr=_URL, objective=dict(endpoint="positive", evidence={})))))
        assert trace == [43, 43, 99 if changed else 43], (trace, result)
        assert bool(result.get("ok")) == (not changed), result


@pytest.mark.parametrize("changed", [False, True])
def test_worker_bound_before_update_uses_one_acceptance_stack(boards, enabled, tmp_path, changed):
    from hermes_cli import objectives

    conn, _ = boards
    spec = dict(test_objective_returns.SPEC, lane="build", base="fix/live",
                criteria={"tests": {"check": "suite", "ci": "tests"}})
    tid = kb.create_task(conn, title="build", assignee="default", created_by="default", goal_mode=True,
                         goal_max_turns=4, max_runtime_seconds=300, objective=spec, completion_contract="acme/repo")
    task = kb.claim_task(conn, tid)
    state = objectives.status(conn, tid)
    assert task and state
    branch = "objective/" + state["attempt_sha256"]
    context = dict(task_id=tid, board="source", db=conn.execute("PRAGMA database_list").fetchone()[2],
                   run_id=task.current_run_id, claim_lock=task.claim_lock, workspace=str(tmp_path),
                   workspaces_root=str(tmp_path), profile="default", branch=branch, tenant=None,
                   goal_mode=True, max_runtime_seconds=300, objective_version=task.objective_version)
    # Model a fast-forward by changing what a *new* import resolves to, not by
    # manipulating the worker's module cache. Start cold, without pytest imports.
    update = tmp_path / "update"
    update.mkdir()
    for name in ("kanban_pr_acceptance_store", "kanban_pr_acceptance", "pr_evidence", "objectives",
                 "objective_returns", "kanban_db_dispatch", "kanban_db_respawn_guard", "handoff", "kanban_owner_recovery"):
        (update / f"{name}.py").write_text(f"raise AssertionError('late import: {name}')\n")
    code = """
import json, sys, hermes_cli
from gateway import session_kanban
sys.path.insert(0, sys.argv[1])
session_kanban._watch_submitter = lambda *args: None
session_kanban.bind_worker_context({'policy': {'source': 'kanban', 'kanban_json': sys.argv[2]}})
hermes_cli.__path__.insert(0, sys.argv[3])
from tests.hermes_cli.test_kanban_pr_acceptance import _worker_completion
_worker_completion(json.loads(sys.argv[2])['branch'], json.loads(sys.argv[4]))
"""
    subprocess.run([sys.executable, "-B", "-c", code, os.getcwd(), json.dumps(context), str(update),
                    json.dumps(changed)], check=True, timeout=45)
    current = kb.get_task(conn, tid)
    assert current
    assert current.status == ("running" if changed else "done")
    assert current.completion_contract == ("acme/repo" if changed else _URL)
    assert bool(kb._latest_event(conn, tid, "objective_publication")) == (not changed)


def _named_pr(own_pr, branch):
    data = own_pr
    data.update(error=None, rules=[[{"type": "required_status_checks", "parameters": {
        "required_status_checks": [{"context": "Hermes Review", "integration_id": 5660439}]}}]])
    data["repo"]["pullRequest"].update(number=7, headRefName=branch, headRepository={"nameWithOwner": "acme/repo"},
                                      baseRepository={"nameWithOwner": "acme/repo"}, mergeCommit={"oid": "c" * 40})
    data["pulls/7"]["head"].update(ref=branch, repo={"full_name": "acme/repo"})
    data[f"commits/{_HEAD}/statuses"] = []
    runs = data[f"commits/{_HEAD}/check-runs"]
    runs.append(dict(runs[1], id=44, name="lint"))
    data["actions/runs"][0].update(head_branch=branch, run_attempt=1, repository={"full_name": "acme/repo"},
                                  head_repository={"full_name": "acme/repo"}, pull_requests=[])
    data["pulls"] = [data["pulls/7"]]
    data["actions/runs/7/attempts/1/jobs"] = [dict(row, run_attempt=1, run_id=7) for row in runs[1:]]
    return data


@pytest.mark.parametrize("mode", ["build", "fixed", "ordinary", "rerun", "base_race", "rule_race", "failed"])
@pytest.mark.usefixtures("enabled")
def test_named_checks_survive_judgment(request, own_pr, monkeypatch, mode):
    from hermes_cli import objectives

    conn, _ = request.getfixturevalue("boards")
    criteria = {key: {"check": key, "ci": key} for key in ("tests", "lint")}
    spec = dict(test_objective_returns.SPEC, criteria=criteria)
    build = mode not in {"ordinary", "fixed"}
    if build:
        spec.update(lane="build", base="fix/live")
    tid = kb.create_task(conn, title="verify checks", assignee="default", created_by="default",
                         goal_mode=True, goal_max_turns=4, max_runtime_seconds=300,
                         objective=None if mode == "ordinary" else spec,
                         completion_contract="acme/repo" if build else _URL)
    kb.claim_task(conn, tid)
    branch = "topic"
    if build:
        state = objectives.status(conn, tid)
        assert state
        branch = "objective/" + state["attempt_sha256"]
    data = _named_pr(own_pr, branch)
    reads = []
    data["after"] = {f"commits/{_HEAD}/check-runs": lambda: reads.append(conn.in_transaction)}

    def judge(*args, **kw):
        assert reads == [False]
        runs = data[f"commits/{_HEAD}/check-runs"]
        if mode == "rerun":
            runs[1]["id"] = data["actions/runs/7/attempts/1/jobs"][0]["id"] = 99
        if mode == "failed":
            runs[1]["conclusion"] = "failure"
        if mode == "base_race":
            data["repo"]["pullRequest"]["baseRefOid"] = data["pulls/7"]["base"]["sha"] = "d" * 40
        if mode == "rule_race":
            data["rules"][0][0]["parameters"]["required_status_checks"][0]["integration_id"] = -1
        return dict(verdict="done", criteria=list(kw["verified"]), endpoint="positive")

    monkeypatch.setattr(objectives, "_ask", judge)
    metadata = dict(published_pr=_URL, objective=dict(endpoint="positive", evidence={}),
                    checks=[{"name": "ignored"}], objective_ci=["ignored"])
    with test_objective_returns.worker(conn, tid, "source") as run:
        done = kb.complete_task(conn, tid, expected_run_id=run, metadata=metadata, summary="verified build")
    task = kb.get_task(conn, tid)
    assert task
    if mode not in {"build", "fixed", "ordinary"}:
        assert not done and task.status == "running" and task.completion_contract == "acme/repo"
        assert reads == [False, False] and not kb._latest_event(conn, tid, "objective_publication")
        return
    assert done
    event = kb._latest_event(conn, tid, "pr_acceptance")
    assert event
    receipt = json.loads(event[0])
    assert [r["context"] for r in receipt["required"]] == ["Hermes Review"]
    assert sorted(c["name"] for c in receipt["checks"]) == (
        ["Hermes Review"] if mode == "ordinary" else ["Hermes Review", "lint", "tests"])
    assert reads == ([False] if mode == "ordinary" else [False, False])
    assert task.completion_contract == _URL
    if mode != "ordinary":
        state = objectives.status(conn, tid)
        assert state and state["wait"] == "completed"


@pytest.mark.parametrize("case", [
    "overlap", "plan", "review", "linked", "missing", "wrong_pin", "untrusted", "status", "duplicate",
    "failure", "pending", "neutral", "skipped", "wrong_head", "required_failed", "wrong_event", "wrong_pr",
    "branch_reused", "wrong_branch", "stale_job", "wrong_attempt", "wrong_suite", "other_repo", "wrong_merge",
    "extra_rule", "review_spoof", "job_pending", "workflow_failed", "review_missing", "no_required", "pinned_alias",
])
def test_objective_check_provenance(own_pr, case):
    data = _named_pr(own_pr, "topic")
    if case == "plan":
        data.update(error=f"gh: {_PLAN_MESSAGE} (HTTP 403)", rules=[_PLAN_ERROR.copy()])
    checks = data[f"commits/{_HEAD}/check-runs"]
    job = data["actions/runs/7/attempts/1/jobs"][0]
    workflow = data["actions/runs"][0]
    required = data["rules"][0][0]["parameters"]["required_status_checks"] if case != "plan" else []
    names = frozenset({"Hermes Review" if case.startswith("review") else "tests"})

    def collect():
        return acceptance.collect_acceptance(_URL, _URL, objective_ci=names)

    assert collect()["ok"]
    if case == "pinned_alias":
        required.append({"context": "tests", "integration_id": 5660439})
        checks[1].update(app={"id": 5660439})
        assert acceptance.collect_acceptance(_URL, _URL)["ok"]
    if case in ("overlap", "wrong_pin"):
        required.append({"context": "tests", "integration_id": 15368 if case == "overlap" else 123})
        data["repo"]["pullRequest"]["baseRef"]["branchProtectionRule"] = {"requiredStatusChecks": [{"context": "tests"}]}
    if case in ("wrong_pr", "linked"):
        workflow["pull_requests"] = [{"number": 7 if case == "linked" else 8, "head": {"sha": _HEAD},
                                      "base": {"ref": "fix/live"}}]
    if case in ("overlap", "linked", "plan", "review"):
        receipt = collect()
        assert receipt["ok"] and sum(c["name"] in names for c in receipt["checks"]) == 1
        return
    mutations = {
        "missing": lambda: checks.pop(1),
        "untrusted": lambda: checks[1].update(app={"id": 42}),
        "status": lambda: data[f"commits/{_HEAD}/statuses"].append(dict(context="tests", id=99, state="success")),
        "duplicate": lambda: checks.append(dict(checks[1], id=99)),
        "pending": lambda: checks[1].update(status="queued"),
        "wrong_head": lambda: checks[1].update(head_sha="f" * 40),
        "required_failed": lambda: checks[0].update(conclusion="failure"),
        "wrong_event": lambda: workflow.update(event="push"),
        "branch_reused": lambda: data["pulls"].append({"number": 8}),
        "wrong_branch": lambda: workflow.update(head_branch="other"),
        "stale_job": lambda: job.update(id=99),
        "wrong_attempt": lambda: job.update(run_attempt=2),
        "wrong_suite": lambda: workflow.update(check_suite_id=10),
        "other_repo": lambda: workflow.update(head_repository={"full_name": "other/fork"}),
        "wrong_merge": lambda: data["pulls/7"].update(merge_commit_sha="a" * 40),
        "extra_rule": lambda: data["rules"][0].append({"type": "workflows"}),
        "review_spoof": lambda: checks[0].update(app={"id": 15368}),
        "review_missing": lambda: data["issues/7/comments"][0].update(body="no summary"),
        "job_pending": lambda: job.update(status="in_progress"),
        "workflow_failed": lambda: workflow.update(conclusion="failure"),
        "no_required": lambda: data.update(rules=[[]], repo=dict(data["repo"], viewerPermission="READ")),
    }
    if case in mutations:
        mutations[case]()
    if case in ("failure", "neutral", "skipped"):
        checks[1]["conclusion"] = case
    assert not collect()["ok"]


def test_non_build_cannot_publish_repository_contract():
    from hermes_cli import objectives

    spec = dict(test_objective_returns.SPEC, criteria={"job": {"check": "CI", "ci": "tests"}})
    with pytest.raises(ValueError, match="pin the exact PR"):
        objectives.validate(spec, True, 4, 300, "default", False, "acme/repo")


def _no_required_list(data):
    """The other way GitHub gives nothing usable: a public branch whose rules require no checks."""
    data.update(error=None, rules=[[{"type": "deletion"}]])
    data["repo"]["visibility"] = "PUBLIC"
    data["branches/fix%2Flive"]["protected"] = True


def _accept():
    return acceptance.collect_acceptance(_URL, _URL)


@pytest.mark.parametrize(("body", "error", "kind"), [
    ([_PLAN_ERROR], f"gh: {_PLAN_MESSAGE} (HTTP 403)", "policy"),
    ([], f"gh: {_PLAN_MESSAGE} (HTTP 403)", "auth"),
    ([_PLAN_ERROR], "gh: private diagnostic (HTTP 403)", "auth"),
    ([_PLAN_ERROR], "gh: private diagnostic (HTTP 401)", "auth"),
    ([], "gh: API rate limit exceeded (HTTP 403)", "infra"),
    ([], "gh: private diagnostic (HTTP 429)", "infra"),
])
def test_rules_refusal_requires_exact_plan_evidence(own_pr, body, error, kind):
    own_pr.update(rules=body, error=error)
    own_pr["repo"]["visibility"] = "PUBLIC"
    result = _accept()
    assert not result["ok"] and result["classification"] == kind
    assert "private diagnostic" not in json.dumps(result)


@pytest.mark.parametrize("public", [False, True])
def test_own_repo_without_required_checks_accepts_on_hermes_evidence(own_pr, public):
    if public:
        _no_required_list(own_pr)
    result = _accept()
    assert result["ok"], result
    assert result["policy"] == "hermes-evidence"
    assert ("no checks" if public else "plan") in result["policy_reason"]
    assert result["required"] == [{"context": "Hermes Review", "app_id": 5660439}]
    assert [(c["name"], c["conclusion"]) for c in result["checks"]] == [("Hermes Review", "success"), ("tests", "success")]
    assert result["review"] == {"id": 42, "app_id": 5660439, "head_sha": _HEAD, "conclusion": "success"}
    assert result["ci"] == {"expected": [_CI], "ran": [_CI], "disabled": []}
    assert (result["head_sha"], result["base_ref"], result["merge_sha"]) == (_HEAD, "fix/live", "c" * 40)
    assert result["resolved_threads"] == 1


@pytest.mark.parametrize(("key", "value"), [
    ("owner", {"databaseId": 169416900, "__typename": "Organization"}),
    ("owner", {"databaseId": 89, "__typename": "User"}), ("viewerPermission", "READ"),
    ("nameWithOwner", "other/repo"), ("pullRequest.state", "OPEN"), ("pullRequest.isCrossRepository", True),
    ("pullRequest.baseRef", None),
])
@pytest.mark.parametrize("public", [False, True])
def test_policy_is_only_for_merged_same_repo_prs_of_the_pinned_owner(own_pr, key, value, public):
    if public:
        _no_required_list(own_pr)
    node = own_pr["repo"]
    *path, field = key.split(".")
    for part in path:
        node = node[part]
    node[field] = value
    result = _accept()
    assert not result["ok"] and "policy" not in result
    assert result["classification"] == ("missing" if public else "policy")


def test_required_checks_from_github_still_decide(own_pr):
    """A supplied list keeps its own rule: only the required check counts, nothing else vetoes."""
    _no_required_list(own_pr)
    own_pr["rules"] = [[{"type": "required_status_checks", "parameters": {
        "required_status_checks": [{"context": "tests", "integration_id": 15368}]}}]]
    own_pr[f"commits/{_HEAD}/statuses"] = []
    own_pr[f"commits/{_HEAD}/check-runs"][0]["conclusion"] = "failure"
    result = _accept()
    assert result["ok"] and "policy" not in result
    own_pr[f"commits/{_HEAD}/check-runs"][1]["conclusion"] = "failure"
    assert _accept()["classification"] == "failure"


@pytest.mark.parametrize(("rule", "selected"), [
    ("workflows", False), ("code_scanning", False), ("required_deployments", False), ("not_known_yet", False),
    ("pull_request", True), ("non_fast_forward", True),
])
def test_a_rule_that_demands_evidence_counts_as_a_supplied_requirement(own_pr, rule, selected):
    _no_required_list(own_pr)
    own_pr["rules"][0].append({"type": rule})
    result = _accept()
    assert result["ok"] is selected and ("policy" in result) is selected
    assert selected or (result["classification"] == "missing" and rule in result["detail"])


@pytest.mark.parametrize("change", ["protected", "contexts", "graphql_rule"])
def test_plan_refusal_with_a_protected_branch_is_not_waived(own_pr, change):
    ref = own_pr["branches/fix%2Flive"]
    if change == "protected":
        ref["protected"] = True
    elif change == "contexts":
        ref["protection"]["required_status_checks"]["contexts"] = ["extra"]
    else:
        own_pr["repo"]["pullRequest"]["baseRef"]["branchProtectionRule"] = {
            "requiredStatusChecks": [{"context": "ci"}]}
    result = _accept()
    assert result["classification"] == "policy" and "policy" not in result


@pytest.mark.parametrize(("mutation", "kind", "reason"), [
    ("check_failed", "failure", "tests: failure"),
    ("check_cancelled", "infra", "tests: cancelled"),
    ("check_pending", "pending", "tests: in_progress"),
    ("status_failed", "failure", "deploy: failure"),
    ("status_pending", "pending", "deploy: pending"),
    ("review_missing", "missing", "no Hermes Review on this head"),
    ("review_other_app", "review", "another app"),
    ("review_unfinished", "review", "did not finish (neutral)"),
    ("review_blocking", "failure", "reports blocking issues"),
    ("review_old_head", "stale", "Hermes Review"),
    ("summary_old_head", "missing", "no Hermes Review summary"),
    ("summary_other_app", "missing", "no Hermes Review summary"),
    ("thread", "review", "1 unresolved review thread"),
    ("thread_late_page", "review", "1 unresolved review thread"),
    ("ci_never_ran", "missing", f"no CI run from {_CI}"),
    ("ci_one_of_two", "missing", "no CI run from .github/workflows/lint.yml"),
    ("ci_all_skipped", "missing", f"no successful CI run from {_CI}"),
    ("ci_other_workflow", "missing", f"no CI run from {_CI}"),
    ("ci_push_only", "missing", f"no CI run from {_CI}"),
    ("run_startup_failure", "failure", "startup_failure"),
    ("run_queued", "pending", "queued"),
    ("head_change", "stale", "changed while collecting"),
    ("head_change_midway", "stale", "changed while collecting"),
    ("base_change", "stale", "changed while collecting"),
    ("owner_change", "stale", "changed while collecting"),
    ("status_other_head", "infra", "incomplete"),
    ("checks_truncated", "infra", "incomplete"),
    ("threads_truncated", "infra", "incomplete"),
    ("comments_truncated", "infra", "incomplete"),
    ("files_truncated", "infra", "incomplete"),
])
@pytest.mark.parametrize("public", [False, True])
def test_hermes_evidence_refuses(own_pr, mutation, kind, reason, public):
    if public:
        _no_required_list(own_pr)
    checks = own_pr[f"commits/{_HEAD}/check-runs"]
    review, tests = checks
    status, summary, run = own_pr[f"commits/{_HEAD}/status"], own_pr["issues/7/comments"][0], own_pr["actions/runs"][0]

    def commit_status(state):
        status.update(total_count=1, state=state, statuses=[{"id": 19, "context": "deploy", "state": state}])

    def blocking():
        review["conclusion"] = "failure"
        summary["body"] = summary["body"].replace("✅ **No blocking issues**", "❌ **1 blocking issue**, merge is blocked")

    {
        "check_failed": lambda: tests.update(conclusion="failure"),
        "check_cancelled": lambda: tests.update(conclusion="cancelled"),
        "check_pending": lambda: tests.update(status="in_progress", conclusion=None),
        "status_failed": lambda: commit_status("failure"),
        "status_pending": lambda: commit_status("pending"),
        "review_missing": lambda: checks.remove(review),
        "review_other_app": lambda: review.update(app={"id": 15368}),
        "review_unfinished": lambda: review.update(conclusion="neutral"),
        "review_blocking": blocking,
        "review_old_head": lambda: review.update(head_sha=_BASE),
        "summary_old_head": lambda: summary.update(body=summary["body"].replace("a" * 7, "b" * 7)),
        "summary_other_app": lambda: summary.update(performed_via_github_app=None),
        "thread": lambda: own_pr.update(threads=[[{"isResolved": False}]]),
        "thread_late_page": lambda: own_pr.update(threads=[[{"isResolved": True}] * 100, [{"isResolved": False}]]),
        "ci_never_ran": lambda: (checks.remove(tests), own_pr["actions/runs"].clear()),
        "ci_one_of_two": lambda: own_pr["workflows"].update({"lint.yml": "on: pull_request\n"}),
        "ci_all_skipped": lambda: tests.update(conclusion="skipped"),
        "ci_other_workflow": lambda: run.update(path=".github/workflows/labeler.yml"),
        "ci_push_only": lambda: run.update(event="push"),
        "run_startup_failure": lambda: own_pr["actions/runs"].append({**run, "id": 9, "conclusion": "startup_failure"}),
        "run_queued": lambda: own_pr["actions/runs"].append({**run, "id": 9, "status": "queued", "conclusion": None}),
        "head_change": lambda: own_pr["pulls/7"]["head"].update(sha=_BASE),
        "head_change_midway": lambda: own_pr.update(after={
            "actions/runs": lambda: own_pr["pulls/7"]["head"].update(sha=_BASE)}),
        "base_change": lambda: own_pr["pulls/7"]["base"].update(ref="main"),
        "owner_change": lambda: own_pr["pulls/7"]["base"]["repo"].update(owner={"id": 89}),
        "status_other_head": lambda: status.update(sha=_BASE),
        "checks_truncated": lambda: own_pr.update(total={f"commits/{_HEAD}/check-runs": 3}),
        "threads_truncated": lambda: own_pr.update(thread_count=2),
        "comments_truncated": lambda: own_pr["pulls/7"].update(comments=2),  # the newest verdict may be missing
        "files_truncated": lambda: (own_pr["pulls/7"].update(changed_files=2), own_pr["workflows"].update(
            {"ci.yml": "on:\n  pull_request:\n    paths: ['docs/**']\n"})),
    }[mutation]()
    result = _accept()
    assert not result["ok"] and result["policy"] == "hermes-evidence"
    assert result["classification"] == kind, result
    assert reason in result["detail"]


@pytest.mark.parametrize("conclusion", ["neutral", "skipped"])
def test_optional_checks_may_end_neutral_or_skipped(own_pr, conclusion):
    checks = own_pr[f"commits/{_HEAD}/check-runs"]
    checks.append({**checks[1], "id": 44, "name": "docs", "conclusion": conclusion})
    assert _accept()["ok"]


@pytest.mark.parametrize(("on", "owed"), [
    ("on: pull_request", True), ("on: [push, pull_request]", True), ("on:\n  pull_request:", True),
    ("on: push", False), ("on: pull_request_target", False), ("on:\n  push:\n  # pull_request later", False),
    ("on:\n  pull_request:\n    branches: [main]", False),
    ("on:\n  pull_request:\n    branches: ['*']", False),  # one star does not cross the slash in fix/live
    ("on:\n  pull_request:\n    branches: ['**', '!fix/**']", False),
    ("on:\n  pull_request:\n    branches: ['!fix/**', 'fix/l?ive']", True),
    ("on:\n  pull_request:\n    branches-ignore: ['fix/*']", False),
    ("on:\n  pull_request:\n    types: [labeled, closed]", False),
    ("on:\n  pull_request:\n    types: [labeled, synchronize]", True),
    ("on:\n  pull_request:\n    types: [opened, reopened]", False),  # does not start on a later push
    ("on:\n  pull_request:\n    paths: ['docs/**']", False),
    ("on:\n  pull_request:\n    paths: ['**/app.py']", True),
    ("on:\n  pull_request:\n    paths: ['src/**', '!src/*.py']", False),
    ("on:\n  pull_request:\n    paths-ignore: ['src/*.py']", False),
    ("on:\n  pull_request:\n    paths-ignore: ['*.py']", True),
    ("on: {pull_request: [", True), ("on:\n  pull_request:\n    branches: ['[z-a]']", True),  # unreadable
])
def test_ci_is_owed_only_where_github_would_start_it(own_pr, on, owed):
    own_pr["workflows"] = {"ci.yml": on + "\n", "README.md": "on: pull_request"}
    own_pr["actions/runs"].clear()
    del own_pr[f"commits/{_HEAD}/check-runs"][1]
    result = _accept()
    assert result["ok"] is not owed, result
    assert result["ci"]["expected"] == ([_CI] if owed else [])


def test_a_workflow_that_skips_itself_needs_another_that_did_not(own_pr):
    own_pr["workflows"]["lint.yml"] = "on: pull_request\n"
    own_pr["actions/runs"].append({**own_pr["actions/runs"][0], "id": 9, "path": ".github/workflows/lint.yml",
                                   "check_suite_id": 3, "conclusion": "skipped"})
    result = _accept()
    assert result["ok"] and result["ci"]["ran"] == [_CI], result


def test_path_filters_cannot_waive_ci_on_a_diff_github_will_not_list(own_pr):
    own_pr["workflows"]["ci.yml"] = "on:\n  pull_request:\n    paths: ['docs/**']\n"
    own_pr["pulls/7"]["changed_files"] = 3000
    own_pr["actions/runs"].clear()
    assert _accept()["classification"] == "missing"


def test_shared_reader_itself_refuses_a_head_the_pr_has_left(own_pr):
    """The merge gate calls it without this module's own re-read."""
    from hermes_cli.pr_evidence import read_head
    assert read_head(acceptance._api, "acme/repo", 7, _HEAD, "fix/live")["blockers"] == []
    own_pr["after"] = {"actions/runs": lambda: own_pr["pulls/7"]["head"].update(sha=_BASE)}
    assert [b["kind"] for b in read_head(acceptance._api, "acme/repo", 7, _HEAD, "fix/live")["blockers"]] == ["stale"]


def test_disabled_workflow_owes_no_run_but_an_unlisted_one_does(own_pr):
    own_pr["actions/runs"].clear()
    del own_pr[f"commits/{_HEAD}/check-runs"][1]
    own_pr["actions/workflows"][0]["state"] = "disabled_manually"
    result = _accept()
    assert result["ok"] and result["ci"] == {"expected": [], "ran": [], "disabled": [_CI]}
    own_pr["actions/workflows"].clear()
    assert _accept()["classification"] == "missing"


def test_repo_without_workflows_needs_only_the_review(own_pr):
    own_pr.update(workflows=None)
    own_pr["actions/runs"].clear()
    del own_pr[f"commits/{_HEAD}/check-runs"][1]
    assert _accept()["ok"]
    own_pr["commit"] = None  # GitHub cannot read the head, so nothing says it has no workflows
    assert _accept()["classification"] == "infra"
