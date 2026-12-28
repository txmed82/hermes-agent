"""Exact-head GitHub acceptance for explicitly declared PR tasks.

Network work happens outside SQLite transactions. The lifecycle owner persists
receipts only after rechecking the captured run/status/contract under its lock.

``gh`` runs as the card's assignee profile (``profile_home``), not the ambient
login: :func:`_gh_env` resolves that profile's own credentials/config for the
subprocess — a multi-profile host's default ``gh`` login cannot read another
org's private repos (#122689).
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from urllib.parse import quote

from hermes_cli.pr_evidence import ACTIONS_APP, REVIEW, REVIEW_APP, _listing, _review, classify, read_head

_REPO = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
_PR = re.compile(r"https://github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)/pull/([1-9][0-9]*)")


def validate_contract(value: str | None) -> str:
    if value is None or value == "local-only":
        return "local-only"
    if not isinstance(value, str) or not (_REPO.fullmatch(value) or _PR.fullmatch(value)):
        raise ValueError("completion_contract must be local-only, OWNER/REPO, or an exact GitHub PR URL")
    return value


class _PlanLimited(RuntimeError):
    """Only GitHub's explicit, first-page personal-plan refusal of branch rules."""


_PLAN_MESSAGE = "Upgrade to GitHub Pro or make this repository public to enable this feature."


def _plan_refusal(exc: subprocess.CalledProcessError) -> bool:
    if exc.returncode != 1 or (exc.stderr or "").strip() != f"gh: {_PLAN_MESSAGE} (HTTP 403)":
        return False
    try:
        pages = json.loads(exc.stdout or "")
    except ValueError:
        return False
    return pages == [{"message": _PLAN_MESSAGE, "status": "403",
                      "documentation_url": "https://docs.github.com/rest/repos/rules#get-rules-for-a-branch"}]


def _api(endpoint: str, *, query: str | None = None, paginate: bool = False,
         profile_home: str | None = None):
    command = ["gh", "api", endpoint, "--hostname", "github.com"]
    if query is not None:
        command += ["-f", "query=" + query]
    if paginate:
        command += ["--paginate", "--slurp"]
    try:
        result = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True,
                                text=True, encoding="utf-8", errors="replace", timeout=30,
                                check=True, env=_gh_env(profile_home))
    except subprocess.CalledProcessError as exc:
        if paginate and "/rules/branches/" in endpoint and _plan_refusal(exc):
            raise _PlanLimited from None
        if re.search(r"rate limit|HTTP 429", exc.stderr or "", re.IGNORECASE):
            raise ValueError("GitHub rate limited the acceptance read") from None
        # 401/403/404 = the login cannot see this repository (wrong profile identity
        # or missing grant), not a transient API failure. Persist only the status
        # code + endpoint, never gh's stderr (credentials/host details).
        denied = re.search(r"HTTP (40[134])", exc.stderr or "")
        if denied:
            raise _GateAuthError(f"HTTP {denied[1]} on {endpoint.split('?')[0]}") from None
        if exc.returncode == 4:  # gh's authentication-required exit: this profile has no login
            raise _GateAuthError(f"gh has no login for {endpoint.split('?')[0]}") from None
        raise
    value = json.loads(result.stdout)
    if isinstance(value, dict) and value.get("errors"):
        raise ValueError("GitHub returned incomplete GraphQL evidence")
    return value


class _GateAuthError(RuntimeError):
    """gh was refused at HTTP 401/403/404 (or GraphQL returned no repository):
    this profile's login cannot see the repo — an identity problem to fix, not
    an infrastructure blip to retry."""


# Every key gh can read a login from, github.com and GitHub Enterprise alike. All of them are
# dropped from the launcher's env for a routed child; only _GH_GITHUB_LOGIN_KEYS come back.
_GH_LOGIN_KEYS = (
    "GH_TOKEN",
    "GITHUB_TOKEN",
    "GH_ENTERPRISE_TOKEN",
    "GITHUB_ENTERPRISE_TOKEN",
    "GH_HOST",
    "GH_CONFIG_DIR",
)
# Every call here targets github.com (`--hostname github.com`, github.com PR URLs), where gh
# ignores the enterprise token vars and GH_HOST. So only these are re-added from the profile, and
# only these prove a login: an enterprise-only profile must still get the fail-closed pin below,
# or gh falls through to the launcher's ~/.config/gh/hosts.yml for github.com.
_GH_GITHUB_LOGIN_KEYS = ("GH_TOKEN", "GITHUB_TOKEN", "GH_CONFIG_DIR")
# Not a login, but gh cannot reach github.com without them where the profile's .env sets them
# (a proxy in .env is documented; a routed child loses the launcher's .env copy).
_GH_TRANSPORT_KEYS = ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "NO_PROXY", "https_proxy",
                      "http_proxy", "all_proxy", "no_proxy", "SSL_CERT_FILE", "SSL_CERT_DIR")


def _gh_env(profile_home: str | None) -> dict[str, str] | None:
    """Child env for ``gh``: the card's profile identity when one is resolvable.

    The completion boundary runs in the worker (assignee), the CLI, or a
    reviewer/dispatcher turn, so an ambient ``gh`` login is whichever process
    happened to call it (#122689). gh needs only its own login, so the env keeps
    the provider scrub — ``served_profile_child_env(inherit_credentials=False)``,
    its "caller re-adds the few keys the child needs" contract — and re-adds
    exactly gh's github.com login keys (``_GH_GITHUB_LOGIN_KEYS``) from the target profile's own secret scope
    instead of overlaying the whole scope (#134669: the gh child never needs
    the assignee's provider keys or adapter secrets).
    ``None`` keeps the ambient env — unassigned cards behave exactly as before.
    """
    if not profile_home:
        return None
    from agent.secret_scope import build_profile_secret_scope
    from terminal_backends.local import _is_routed_home, hermes_subprocess_env, served_profile_child_env
    base = hermes_subprocess_env(inherit_credentials=False)
    routed = _is_routed_home(profile_home)
    if routed:
        # The launcher's own gh login must not reach the child: GH_TOKEN/GITHUB_TOKEN are
        # already scrubbed by hermes_subprocess_env, but the enterprise trio (GH_HOST,
        # GH_/GITHUB_ENTERPRISE_TOKEN) is on no strip list, and a surviving ambient token
        # would reach the child (#122689, the GHE case). The target's own github.com login keys
        # are re-added from its secret scope below.
        for key in _GH_LOGIN_KEYS:
            base.pop(key, None)
    env = served_profile_child_env(base=base, target_home=profile_home, inherit_credentials=False)
    scope = build_profile_secret_scope(Path(profile_home))
    env.update((key, scope[key]) for key in _GH_GITHUB_LOGIN_KEYS if scope.get(key))
    env.update((key, scope[key]) for key in _GH_TRANSPORT_KEYS if key in scope)  # NO_PROXY= clears
    if routed and not (env.keys() & set(_GH_GITHUB_LOGIN_KEYS)):
        # HOME/XDG_CONFIG_HOME are still the launch process's: without a login of its own the
        # child would fall through to ~/.config/gh/hosts.yml — the ambient login. Pin gh's config
        # to a profile-owned dir so it fails "not logged in" (exit 4 -> auth) instead.
        env["GH_CONFIG_DIR"] = str(Path(profile_home) / "gh")
    return env


def _assignee_profile_home(assignee: str | None) -> str | None:
    """Home whose ``gh`` login must read the contract repo — the assignee's, resolved
    exactly as the dispatcher resolves the worker's home — or None (unassigned) so the
    ambient login is used. An assigned card whose profile cannot be resolved is an
    identity failure (``auth``), never a silent fall-through to the ambient login."""
    if not assignee:
        return None
    from hermes_cli.profiles import normalize_profile_name, resolve_profile_env
    try:
        return resolve_profile_env(normalize_profile_name(assignee))
    except (FileNotFoundError, ValueError):
        raise _GateAuthError(f"assignee profile {assignee!r} cannot be resolved") from None


def collect_acceptance(contract: str, published_pr: str | None,
                       assignee: str | None = None, *, objective_ci: frozenset[str] = frozenset()) -> dict:
    receipt = {"ok": False, "classification": "missing", "head_sha": None,
               "pr_url": published_pr, "checks": [],
               "recovery": "Fix required failures, rerun infrastructure checks or wait, then retry completion. "
                           "Use kanban_block if human input is needed; receipts remain on the task event log."}
    try:
        profile_home = _assignee_profile_home(assignee)
        declared = _PR.fullmatch(contract)
        url = contract if declared else published_pr
        match = _PR.fullmatch(url or "")
        if not match or (not declared and match[1] != contract) or (declared and published_pr and published_pr != contract):
            receipt["detail"] = "Supply metadata.published_pr matching the persisted completion contract."
            return receipt
        repo, number = match[1], int(match[2])
        receipt["pr_url"] = url
        owner, name = repo.split("/")
        refs = ("number headRefName headRepository{nameWithOwner} baseRepository{nameWithOwner} mergeCommit{oid}"
                if objective_ci else "")
        query = f'{{repository(owner:{json.dumps(owner)},name:{json.dumps(name)}){{pullRequest(number:{number:d}){{headRefOid baseRefName baseRefOid state {refs}\n            baseRef{{branchProtectionRule{{requiredStatusChecks{{context app{{databaseId}}}}}}}}}}}}}}'
        repository = _api("graphql", query=query, profile_home=profile_home)["data"]["repository"]
        if repository is None:
            # A private repo the login cannot read resolves to null, not an error.
            raise _GateAuthError(f"HTTP 404 on graphql {repo}")
        pr = repository["pullRequest"]
        sha, branch = pr["headRefOid"], pr["baseRefName"]
        receipt["head_sha"] = sha
        if not re.fullmatch(r"[0-9a-f]{40}", sha) or pr["state"] not in {"OPEN", "MERGED"}:
            raise ValueError("PR is closed or current head is unavailable")
        protection = (pr.get("baseRef") or {}).get("branchProtectionRule") or {}
        required = {(r["context"], (r.get("app") or {}).get("databaseId")) for r in protection.get("requiredStatusChecks", [])}
        try:
            rules = _api(f"repos/{repo}/rules/branches/{quote(branch, safe='')}?per_page=100",
                         paginate=True, profile_home=profile_home)
        except _PlanLimited:
            if required or not _hermes_policy(receipt, repo, number, pr, profile_home, plan_refused=True):
                raise
            return _hermes_acceptance(receipt, repo, number, pr, profile_home, objective_ci)
        demands = sorted({rule["type"] for page in rules for rule in page} - _RULES_WITHOUT_EVIDENCE)
        for page in rules:
            for rule in page:
                if rule["type"] == "required_status_checks":
                    required.update((r["context"], r.get("integration_id"))
                                    for r in rule["parameters"]["required_status_checks"])
        receipt["required"] = [{"context": c, "app_id": a} for c, a in sorted(required, key=str)]
        if demands and (objective_ci or not required):
            receipt["detail"] = f"GitHub requires evidence this reader cannot judge: {', '.join(demands)}."
            return receipt
        if not required:
            if _hermes_policy(receipt, repo, number, pr, profile_home, plan_refused=False):
                return _hermes_acceptance(receipt, repo, number, pr, profile_home, objective_ci)
            receipt["detail"] = "No repository-required checks are configured; explicitly use a local-only contract for non-CI tasks."
            return receipt
        pages = _api(f"repos/{repo}/commits/{sha}/check-runs?per_page=100&filter=latest",
                     paginate=True, profile_home=profile_home)
        runs = [run for page in pages for run in page["check_runs"]]
        if len({r["id"] for r in runs}) != pages[0]["total_count"]:
            raise ValueError("Incomplete check-run pagination")
        statuses = [{**s, "sha": sha} for page in _api(f"repos/{repo}/commits/{sha}/statuses?per_page=100",
                                                       paginate=True, profile_home=profile_home) for s in page]
        outcomes = _required_checks(receipt, required, runs, statuses, sha)
        if objective_ci:
            def api(endpoint, **kwargs):
                return _api(endpoint, profile_home=profile_home, **kwargs)

            _named_checks(api, receipt, objective_ci, repo, number, pr, runs, statuses)
        # Re-read after all pages: old-head successes are never transferable.
        current = _api(f"repos/{repo}/pulls/{number}", profile_home=profile_home)
        if objective_ci:
            _verify_refs(receipt, repo, number, pr, current)
        if current["head"]["sha"] != sha or current["base"]["ref"] != branch or (current["state"] == "closed" and not current.get("merged")):
            receipt.update(classification="stale", detail="PR head/base changed while collecting evidence; retry.")
            return receipt
        if current.get("merge_commit_sha"):
            _merged_refs(receipt, current)
        receipt["classification"] = next((x for x in outcomes if x != "success"), "missing" if not outcomes else "success")
        receipt["ok"] = receipt["classification"] == "success"
        return receipt
    except _PlanLimited:
        receipt.update(classification="policy",
                       detail="GitHub plan limits branch rules; no verified alternative policy.")
        return receipt
    except _GateAuthError as exc:
        login = f"assignee profile {assignee!r}'s gh login" if assignee else "the ambient gh login"
        receipt.update(classification="auth",
                       detail=f"GitHub refused the acceptance read ({exc}) as {login}; "
                              "fix that profile's GitHub credentials/access to the repository, then retry completion.")
        return receipt
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError, IndexError, AttributeError):
        # Never persist gh stderr (credentials/host details); the failed phase is actionable.
        receipt.update(classification="infra", detail="GitHub acceptance evidence unavailable or incomplete; check gh authentication/API access and retry.")
        return receipt


def _required_checks(receipt, required, runs, statuses, sha):
    outcomes = []
    for context, app_id in sorted(required, key=str):
        matching = [r for r in runs if r["name"] == context and
                    (app_id in (None, -1) or r["app"]["id"] == app_id)]
        # Status APIs expose an actor, not the originating integration ID.
        observed = [s for s in statuses if s["context"] == context]
        latest = max(observed, key=lambda s: s["id"]) if observed else None
        selected = matching + ([latest] if latest and app_id in (None, -1) else [])
        if not selected:
            if latest and app_id is not None and app_id != -1:
                outcomes.append(_record_unverifiable_status(receipt, latest, sha, app_id))
            else:
                outcomes.append("missing")
                receipt["checks"].append({"name": context, "classification": "missing", "head_sha": sha})
        for check in selected:
            is_run = "conclusion" in check
            outcome = check.get("conclusion") if is_run else check["state"]
            classification = classify(check, sha, outcome, is_run)
            outcomes.append(classification)
            receipt["checks"].append({"name": context, "id": check["id"],
                "url": check.get("html_url") or check.get("target_url"),
                "head_sha": check.get("head_sha", check.get("sha")),
                "classification": classification, "conclusion": outcome})
    return outcomes


def _verify_refs(receipt, repo, number, pr, current):
    merged = pr["state"] == "MERGED"
    head, base = current["head"], current["base"]
    if (current["number"] != number or pr["number"] != number or current["merged"] is not merged
            or current["state"] != ("closed" if merged else "open")
            or head["repo"]["full_name"] != pr["headRepository"]["nameWithOwner"]
            or head["ref"] != pr["headRefName"] or head["sha"] != pr["headRefOid"]
            or base["repo"]["full_name"] != repo or pr["baseRepository"]["nameWithOwner"] != repo
            or base["sha"] != pr["baseRefOid"] or base["ref"] != pr["baseRefName"]
            or not re.fullmatch("[0-9a-f]{40}", base["sha"])
            or (merged and current["merge_commit_sha"] != pr["mergeCommit"]["oid"])):
        raise ValueError("PR identity changed")
    receipt.update(base_sha=base["sha"], base_ref=base["ref"], head_ref=head["ref"],
                   head_repo=head["repo"]["full_name"])


def _named_checks(api, receipt, names, repo, number, pr, runs, statuses):
    """Add frozen criteria, never as a substitute for repository evidence or its app pins."""
    sha = pr["headRefOid"]
    actions = []
    if any(r["context"] == REVIEW for r in receipt["required"]):
        names = names | {REVIEW}
    for name in sorted(names):
        matches = [r for r in runs if r["name"] == name]
        if len(matches) != 1 or any(s["context"] == name for s in statuses):
            raise ValueError("Missing or ambiguous objective check")
        row = matches[0]
        app = row["app"]["id"]
        pins = {r["app_id"] for r in receipt["required"] if r["context"] == name and r["app_id"] not in (None, -1)}
        if (type(app) is not int or app <= 0 or type(row["id"]) is not int or row["id"] <= 0
                or (pins and pins != {app}) or row["head_sha"] != sha
                or classify(row, sha, row["conclusion"], True) != "success"):
            raise ValueError("Unsuccessful or mismatched objective check")
        if name == REVIEW:
            if app != REVIEW_APP:
                raise ValueError("Wrong review producer")
            if not receipt.get("policy"):
                def reject(kind, detail):
                    raise ValueError(kind)

                pull = api(f"repos/{repo}/pulls/{number}")
                _verify_refs(receipt, repo, number, pr, pull)
                receipt["review"] = _review(api, repo, pull, sha, runs, reject)
        elif app == ACTIONS_APP:
            actions.append(row)
        elif not pins or app == REVIEW_APP:
            # Only the canonical review context has a verifiable PR summary.
            # An app pin alone cannot turn an alias into objective evidence.
            raise ValueError("Untrusted check producer")
        # Classic protection and rulesets can require the very same check.
        checks = receipt["checks"]
        checks[:] = [c for c in checks if c["name"] != name]
        checks.append(dict(name=name, id=row["id"], app_id=app, head_sha=sha, url=row.get("html_url"),
                           classification="success", conclusion=row["conclusion"]))
    if actions:
        _verify_jobs(api, repo, number, pr, actions)


def _verify_jobs(api, repo, number, pr, checks):
    """A successful Actions check on this commit may be from a different event or attempt."""
    sha = pr["headRefOid"]
    workflows = _listing(api, f"repos/{repo}/actions/runs?head_sha={sha}&event=pull_request&per_page=100",
                         "workflow_runs")
    by_suite = {}
    for check in checks:
        by_suite.setdefault(check["check_suite"]["id"], []).append(check)
    for suite, rows in by_suite.items():
        workflow, = [w for w in workflows if w["check_suite_id"] == suite]
        _verify_workflow(api, repo, number, pr, workflow)
        run, attempt = workflow["id"], workflow["run_attempt"]
        jobs = _listing(api, f"repos/{repo}/actions/runs/{run}/attempts/{attempt}/jobs?per_page=100", "jobs")
        for check in rows:
            job, = [j for j in jobs if j["name"] == check["name"]]
            if (job["id"] != check["id"] or job["run_id"] != run or job["run_attempt"] != attempt
                    or job["head_sha"] != sha or job["status"] != "completed" or job["conclusion"] != "success"):
                raise ValueError("Not the successful job of the current attempt")


def _verify_workflow(api, repo, number, pr, workflow):
    source = pr["headRepository"]["nameWithOwner"]
    branch = pr["headRefName"]
    if (workflow["event"] != "pull_request" or workflow["head_sha"] != pr["headRefOid"]
            or workflow["head_branch"] != branch or workflow["head_repository"]["full_name"] != source
            or workflow["repository"]["full_name"] != repo or workflow["status"] != "completed"
            or workflow["conclusion"] != "success"):
        raise ValueError("Not successful PR CI on this head")
    if workflow["pull_requests"] == [] and pr["state"] == "MERGED":
        # GitHub can drop PR links after merge. Accept only an unambiguous source branch.
        ref = quote(source.split("/")[0] + ":" + branch, safe="")
        pages = api(f"repos/{repo}/pulls?state=all&head={ref}&per_page=100", paginate=True)
        pull, = [p for page in pages for p in page]
        if (pull["number"] != number or pull["head"]["sha"] != pr["headRefOid"]
                or pull["head"]["repo"]["full_name"] != source or pull["head"]["ref"] != branch):
            raise ValueError("Ambiguous merged workflow")
    else:
        link, = workflow["pull_requests"]
        if (link["number"] != number or link["head"]["sha"] != pr["headRefOid"]
                or link["base"]["ref"] != pr["baseRefName"]):
            raise ValueError("Unrelated workflow")


# Repositories of this immutable GitHub user id are judged on Hermes's own evidence when
# GitHub supplies no required checks. A task cannot select the policy or name the owner.
_OWNER = 169416900
# Branch rules that shape a push or a merge without demanding a check. Any other type, known or
# not (workflows, code_scanning, deployments), is a requirement GitHub did supply.
_RULES_WITHOUT_EVIDENCE = frozenset({
    "required_status_checks",  # read separately; an empty one requires nothing
    "creation", "update", "deletion", "non_fast_forward", "required_linear_history", "required_signatures",
    "pull_request", "merge_queue", "copilot_code_review", "commit_message_pattern", "commit_author_email_pattern",
    "committer_email_pattern", "branch_name_pattern", "tag_name_pattern", "file_path_restriction",
    "max_file_path_length", "file_extension_restriction", "max_file_size"})
POLICY = "hermes-evidence"


def _hermes_policy(receipt: dict, repo: str, number: int, pr: dict, profile_home: str | None,
                   *, plan_refused: bool) -> bool:
    """Select the policy for a merged same-repo PR of the pinned owner, or leave the receipt alone.

    Only an admin login sees branch protection, so any other login's empty list proves nothing.
    """
    base, branch = pr.get("baseRefOid"), pr["baseRefName"]
    if pr["state"] != "MERGED" or not pr.get("baseRef") or not re.fullmatch(r"[0-9a-f]{40}", base or ""):
        return False
    owner, name = repo.split("/")
    query = f'''{{repository(owner:{json.dumps(owner)},name:{json.dumps(name)}){{
        nameWithOwner visibility viewerPermission owner{{__typename ... on User{{databaseId}}}}
        pullRequest(number:{number}){{headRefOid baseRefName baseRefOid state isCrossRepository}}
    }}}}'''
    data = _api("graphql", query=query, profile_home=profile_home)["data"]["repository"]
    current = data["pullRequest"]
    if (data["nameWithOwner"] != repo or data["viewerPermission"] != "ADMIN"
            or data["owner"]["__typename"] != "User" or data["owner"]["databaseId"] != _OWNER
            or current["isCrossRepository"] is not False
            or any(current[k] != pr[k] for k in ("headRefOid", "baseRefName", "baseRefOid", "state"))):
        return False
    ref = _api(f"repos/{repo}/branches/{quote(branch, safe='')}", profile_home=profile_home)
    protection = ref["protection"]
    checks = protection["required_status_checks"]
    if ref["name"] != branch or checks["checks"] != [] or checks["contexts"] != []:
        return False
    # The plan refusal hides why a branch is protected, so then it must not be protected at all.
    if plan_refused and (data["visibility"] != "PRIVATE" or ref["protected"] is not False
                         or protection["enabled"] is not False):
        return False
    receipt.update(policy=POLICY, base_ref=branch, base_sha=base,
                   policy_reason="GitHub's plan refuses branch rules for this repository" if plan_refused
                   else "GitHub requires no checks on this branch",
                   required=[{"context": REVIEW, "app_id": REVIEW_APP}])
    return True


def _hermes_acceptance(receipt: dict, repo: str, number: int, pr: dict, profile_home: str | None,
                       objective_ci: frozenset[str]) -> dict:
    sha, branch = pr["headRefOid"], pr["baseRefName"]

    def api(endpoint, **kwargs):
        return _api(endpoint, profile_home=profile_home, **kwargs)

    def inspect_checks(checks, runs, statuses):
        receipt["checks"] = checks
        _named_checks(api, receipt, objective_ci, repo, number, pr, runs, statuses)

    evidence = read_head(api, repo, number, sha, branch,
                         inspect_checks=inspect_checks if objective_ci else None)
    receipt.update({key: evidence[key] for key in ("checks", "review", "ci", "resolved_threads")})
    current = evidence["pull"]  # read again after everything else
    if objective_ci:
        _verify_refs(receipt, repo, number, pr, current)
    base = current["base"]
    if (current["head"]["sha"] != sha or current["merged"] is not True or base["ref"] != branch
            or base["sha"] != pr["baseRefOid"] or base["repo"]["full_name"] != repo
            or base["repo"]["owner"]["id"] != _OWNER):
        receipt.update(classification="stale", detail="PR head/base changed while collecting evidence; retry.")
        return receipt
    _merged_refs(receipt, current)
    blockers = evidence["blockers"]
    if blockers:
        receipt.update(classification=blockers[0]["kind"],
                       detail="Not clean on Hermes's own evidence: " + "; ".join(b["detail"] for b in blockers) + ".")
        return receipt
    receipt.update(ok=True, classification="success")
    return receipt


def _record_unverifiable_status(receipt: dict, status: dict, sha: str, app_id: int) -> str:
    """Retain observed status evidence without treating an actor as an App."""
    classification = "unverifiable_app"
    receipt["checks"].append({
        "name": status["context"], "id": status["id"], "url": status.get("target_url"),
        "head_sha": sha, "classification": classification,
        "conclusion": status["state"], "required_app_id": app_id,
    })
    receipt["detail"] = (
        "A required context exists as a commit status, but GitHub's status API does not "
        "expose its originating GitHub App ID; the configured app pin cannot be verified."
    )
    receipt["recovery"] = (
        "Obtain authoritative GitHub App attribution before retrying completion; "
        "do not remove the source pin or force completion. Use kanban_block to retain "
        "the task and workspace while this native capability is unavailable."
    )
    return classification


def _merged_refs(receipt, current):
    if current.get("merged") is True:
        receipt.update(merge_sha=current["merge_commit_sha"], base_ref=current["base"]["ref"],
                       head_ref=current["head"].get("ref"),
                       head_repo=(current["head"].get("repo") or {}).get("full_name"))
