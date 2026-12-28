"""What "this pull request is clean" means, judged from the evidence on its exact head.

One definition with two readers: ``kanban_pr_acceptance`` closes a card with it after
the merge, and the pull request gate script merges with it. If each kept its own idea
of clean, a PR could merge under one and then strand its card under the other.

Every function takes an ``api(endpoint, *, query=None, paginate=False)`` callable and
performs reads only.
"""
from __future__ import annotations

import json
import re

REVIEW = "Hermes Review"
REVIEW_APP = 5660439  # immutable GitHub App ids, never names a PR could imitate
ACTIONS_APP = 15368
SUMMARY_MARKER = "<!-- hermes-review:summary -->"
# GitHub itself treats these three as passing; the review alone must be a real success.
PASSING = frozenset({"success", "neutral", "skipped"})
_MAX_FILES = 3000  # GitHub stops listing a PR's files here


def classify(check: dict, sha: str, outcome: str | None, is_run: bool) -> str:
    if check.get("head_sha", check.get("sha")) != sha:
        return "stale"
    if is_run and check.get("status") != "completed":
        return "pending"
    if outcome is None:
        return "infra"
    return {"success": "success", "failure": "failure", "error": "infra", "pending": "pending"}.get(outcome, "infra")


def read_head(api, repo: str, number: int, sha: str, branch: str, *, inspect_checks=None) -> dict:
    """Collect the evidence on ``sha`` and every reason it is not clean.

    ``blockers`` is empty only for a clean head that is still the PR's. ``missing``, ``pending``
    and ``stale`` blockers can clear by reading again; the others need work. ``unresolved`` quotes comments, so a caller may
    show it but must not record it.
    """
    pull = api(f"repos/{repo}/pulls/{number}")
    blockers: list[dict] = []

    def block(kind: str, detail: str) -> None:
        blockers.append({"kind": kind, "detail": detail})

    commit = f"repos/{repo}/commits/{sha}"
    runs = _listing(api, f"{commit}/check-runs?per_page=100&filter=latest", "check_runs")
    combined = api(f"{commit}/status?per_page=100")
    statuses = combined["statuses"]
    if combined["sha"] != sha or combined["total_count"] != len(statuses):
        raise ValueError("Incomplete commit statuses")
    checks = []
    for is_run, rows in ((True, runs), (False, statuses)):
        for row in rows:
            name = row["name" if is_run else "context"]
            outcome = row["conclusion" if is_run else "state"]
            verdict = classify(row if is_run else combined, sha, outcome, is_run)
            if verdict == "infra" and is_run and outcome in PASSING:
                verdict = "success"
            checks.append({"id": row["id"], "name": name, "url": row.get("html_url") or row.get("target_url"),
                           "head_sha": row.get("head_sha") if is_run else combined["sha"],
                           "classification": verdict, "conclusion": outcome})
            if verdict != "success":
                block(verdict, f"{name}: {outcome or row.get('status') or 'no result'}")

    review = _review(api, repo, pull, sha, runs, block)
    ci = _ci(api, repo, pull, sha, branch, runs, block)
    threads = _threads(api, repo, number)
    unresolved = [t for t in threads if t["isResolved"] is not True]
    if unresolved:
        block("review", f"{len(unresolved)} unresolved review thread(s)")
    if inspect_checks:
        inspect_checks(checks, runs, statuses)
    # Read the PR again last: evidence for a head it has left is never transferable.
    current = api(f"repos/{repo}/pulls/{number}")
    if any(p["head"]["sha"] != sha or p["base"]["ref"] != branch for p in (pull, current)):
        block("stale", "the PR's head or base changed while it was read")
    return {"pull": current, "checks": checks, "review": review, "ci": ci, "unresolved": unresolved,
            "resolved_threads": len(threads) - len(unresolved), "blockers": blockers}


def _listing(api, endpoint: str, key: str) -> list[dict]:
    """All rows of a paginated ``{total_count, <key>: [...]}`` listing, or an error."""
    pages = api(endpoint, paginate=True)
    rows = [row for page in pages for row in page[key]]
    if len({row["id"] for row in rows}) != pages[0]["total_count"]:
        raise ValueError(f"Incomplete {key} pagination")
    return rows


def _review(api, repo: str, pull: dict, sha: str, runs: list[dict], block) -> dict | None:
    named = [r for r in runs if r["name"] == REVIEW]
    genuine = [r for r in named if (r.get("app") or {}).get("id") == REVIEW_APP]
    if len(genuine) != len(named):
        block("review", f"a check named {REVIEW} came from another app")
    if not genuine:
        block("missing", f"no {REVIEW} on this head")
        return None
    run = max(genuine, key=lambda r: r["id"])
    # Pending and failed reviews are already blocked as checks. A review that could not
    # finish ends neutral, which passes for any other check but is no review.
    if run["status"] == "completed" and run["conclusion"] in PASSING - {"success"}:
        block("review", f"{REVIEW} did not finish ({run['conclusion']})")
    # A check belongs to a commit, not necessarily to this PR, so the app's own summary on
    # this PR must name the head as well. Its text is private and is never recorded.
    pages = api(f"repos/{repo}/issues/{pull['number']}/comments?per_page=100", paginate=True)
    comments = [c for page in pages for c in page]
    if len(comments) != pull["comments"]:
        raise ValueError("Incomplete comments")  # a newer verdict could be among the missing ones
    summaries = [c for c in comments
                 if (c.get("performed_via_github_app") or {}).get("id") == REVIEW_APP
                 and (c["body"] or "").startswith(SUMMARY_MARKER)]
    lines = max(summaries, key=lambda c: c["id"])["body"].splitlines() if summaries else []
    reviewed = f"reviewed [`{sha[:7]}`](https://github.com/{repo}/commits/{sha})"
    if len(lines) < 4 or reviewed not in lines[3]:
        block("missing", f"no {REVIEW} summary for this head on the PR")
    elif not lines[3].startswith(f"✅ **No blocking issues** · {reviewed}"):
        block("review", f"{REVIEW} reports blocking issues")
    return {"id": run["id"], "app_id": REVIEW_APP, "head_sha": run["head_sha"], "conclusion": run["conclusion"]}


def _threads(api, repo: str, number: int) -> list[dict]:
    owner, name = repo.split("/")
    threads, after = [], ""
    while True:
        query = (f'{{repository(owner:{json.dumps(owner)},name:{json.dumps(name)}){{pullRequest(number:{number:d}){{'
                 f'reviewThreads(first:100{after}){{totalCount pageInfo{{hasNextPage endCursor}} nodes{{'
                 'isResolved isOutdated path line comments(first:1){nodes{author{login} body url}}}}}}}')
        page = api("graphql", query=query)["data"]["repository"]["pullRequest"]["reviewThreads"]
        threads += page["nodes"]
        if not page["pageInfo"]["hasNextPage"]:
            break
        after = f',after:{json.dumps(page["pageInfo"]["endCursor"])}'
    if len(threads) != page["totalCount"]:
        raise ValueError("Incomplete review threads")
    return threads


def _ci(api, repo: str, pull: dict, sha: str, branch: str, runs: list[dict], block) -> dict:
    """Actions evidence: which workflows owe this PR a run, and which really ran."""
    actions = _listing(api, f"repos/{repo}/actions/runs?head_sha={sha}&per_page=100", "workflow_runs")
    for run in actions:
        # A workflow that dies before creating a job leaves no check run behind.
        if run["status"] != "completed":
            block("pending", f"workflow {run['path']}: {run['status']}")
        elif run["conclusion"] not in PASSING:
            block("failure", f"workflow {run['path']}: {run['conclusion']}")
    triggered = _triggered_workflows(api, repo, pull, sha, branch)
    disabled: list[str] = []
    if triggered:
        states = {w["path"]: w["state"] for w in
                  _listing(api, f"repos/{repo}/actions/workflows?per_page=100", "workflows")}
        # GitHub never starts a disabled workflow. One it has not listed yet is still owed.
        disabled = [p for p in triggered if states.get(p, "").startswith("disabled")]
    expected = [p for p in triggered if p not in disabled]
    on_head = [(run["path"].split("@")[0], run) for run in actions
               if run["event"] == "pull_request" and run["head_sha"] == sha]
    # A workflow may skip its own jobs, but a run whose jobs were all skipped tested nothing,
    # so each one must have started and at least one must have done work.
    worked = {(r.get("check_suite") or {}).get("id") for r in runs
              if (r.get("app") or {}).get("id") == ACTIONS_APP and r["conclusion"] == "success"}
    ran = sorted({path for path, run in on_head if path in expected
                  and run["conclusion"] == "success" and run["check_suite_id"] in worked})
    absent = [path for path in expected if path not in {started for started, _ in on_head}]
    if absent:
        block("missing", f"no CI run from {', '.join(absent)}")
    elif expected and not ran:
        block("missing", f"no successful CI run from {', '.join(expected)}")
    return {"expected": expected, "ran": ran, "disabled": disabled}


def _triggered_workflows(api, repo: str, pull: dict, sha: str, branch: str) -> list[str]:
    """Workflows in the head tree that GitHub starts whenever this PR gets a new head."""
    owner, name = repo.split("/")
    query = (f'{{repository(owner:{json.dumps(owner)},name:{json.dumps(name)}){{'
             f'head:object(oid:"{sha}"){{oid}} '
             f'object(expression:"{sha}:.github/workflows"){{... on Tree{{entries{{'
             'name type object{... on Blob{text isTruncated}}}}}}}')
    data = api("graphql", query=query)["data"]["repository"]
    if data["head"] is None:  # else an unreadable commit would look like one without workflows
        raise ValueError("Head commit is unreadable")
    tree = data["object"]
    files: list[str] = []

    def changed() -> list[str] | None:
        """Every path the PR touches, or None when it has more than GitHub lists."""
        if pull["changed_files"] >= _MAX_FILES:
            return None
        if not files:
            pages = api(f"repos/{repo}/pulls/{pull['number']}/files?per_page=100", paginate=True)
            rows = [f for page in pages for f in page]
            if len(rows) != pull["changed_files"]:
                raise ValueError("Incomplete changed files")
            files.extend(n for f in rows for n in (f["filename"], f.get("previous_filename")) if n)
        return files

    return sorted(f".github/workflows/{e['name']}" for e in (tree or {}).get("entries", [])
                  if e["type"] == "blob" and e["name"].endswith((".yml", ".yaml"))
                  and _triggers(e["object"], branch, changed))


def _triggers(blob: dict, branch: str, changed) -> bool:
    """Does GitHub start this workflow for each new head of a PR into ``branch``? Unreadable means yes.

    Without ``synchronize`` it starts only when a PR is opened, labeled or the like, so a head
    pushed later legitimately has no run from it.
    """
    text = blob.get("text")
    if text is None or blob.get("isTruncated"):
        return True
    if "pull_request" not in text:
        return False
    import hermes_yaml
    try:
        document = hermes_yaml.safe_load(text)
        on = document.get("on", document.get(True))  # YAML 1.1 reads a bare `on` as true
        if isinstance(on, (str, list)):
            return "pull_request" in _strings(on)
        if "pull_request" not in on:
            return False
        rule = on["pull_request"] or {}
        if ("types" in rule and "synchronize" not in _strings(rule["types"])
                or "branches" in rule and not _selected(rule["branches"], branch)
                or "branches-ignore" in rule and _selected(rule["branches-ignore"], branch)):
            return False
    except (hermes_yaml.YAMLError, AttributeError, TypeError, ValueError, re.error):
        return True  # a workflow we cannot interpret must not waive CI
    if "paths" not in rule and "paths-ignore" not in rule:
        return True
    files = changed()
    if files is None:
        return True
    try:
        if "paths" in rule:
            return any(_selected(rule["paths"], f) for f in files)
        return not all(_selected(rule["paths-ignore"], f) for f in files)
    except re.error:
        return True


def _strings(value) -> list[str]:
    return [str(v) for v in (value if isinstance(value, list) else [value])]


def _selected(patterns, value: str) -> bool:
    """GitHub's ordered filter list: a later ``!pattern`` takes back an earlier match."""
    chosen = False
    for pattern in _strings(patterns):
        negated = pattern.startswith("!")
        if re.fullmatch(_glob(pattern[negated:]), value):
            chosen = not negated
    return chosen


def _glob(pattern: str) -> str:
    """GitHub's filter syntax, where ``?`` and ``+`` repeat the preceding character."""
    out, i = "", 0
    while i < len(pattern):
        char = pattern[i]
        if pattern.startswith("**/", i) and (i == 0 or pattern[i - 1] == "/"):
            out, i = out + "(?:.*/)?", i + 3
        elif pattern.startswith("**", i):
            out, i = out + ".*", i + 2
        elif char == "*":
            out, i = out + "[^/]*", i + 1
        elif char in "?+" and i:
            out, i = out + char, i + 1
        elif char == "[" and "]" in pattern[i:]:
            end = pattern.index("]", i)
            out, i = out + pattern[i:end + 1], end + 1
        elif char == "\\" and i + 1 < len(pattern):
            out, i = out + re.escape(pattern[i + 1]), i + 2
        else:
            out, i = out + re.escape(char), i + 1
    return out
