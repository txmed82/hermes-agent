"""Operator-selected lanes on disposable boards. No credentials, network or model."""
import json
import os

import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

from hermes_cli import config, kanban_db as kb, objectives
from tools import kanban_tools as tools
from tests.hermes_cli.test_objective_returns import SPEC, boards, new, park, tick, worker


@pytest.fixture
def enabled(monkeypatch):
    monkeypatch.setattr(config, "load_config", lambda *a, **kw: {"kanban": {"objective_lanes": True}})


def intake(**extra):
    args = dict(title="Verify a private draft", assignee="default", board="source",
                max_runtime_seconds=300, goal_max_turns=5, objective=dict(SPEC, lane="draft"))
    return json.loads(tools._handle_create({**args, **extra}))


def test_profile_routes_only_explicit_owners(boards, enabled):
    source, _ = boards
    result = intake()
    assert "task_id" in result, result
    tid = result["task_id"]
    task = kb.get_task(source, tid)
    assert task.goal_mode and task.goal_max_turns == 5
    assert objectives.status(source, tid)["contract"]["return_on"] == {"kind": "interrupted_read_only"}
    assert not kb.get_task(source, intake(objective=None)["task_id"]).goal_mode
    for opts in (dict(goal_mode=False), dict(assignee="other"), dict(goal_max_turns=None),
                 dict(objective=dict(SPEC, lane="send")), dict(objective=dict(SPEC, lane="draft", return_on={}))):
        assert "task_id" not in intake(**opts)
    kb.claim_task(source, tid)
    with worker(source, tid, "source"):
        assert "task_id" not in intake()


def test_disabled_is_not_a_downgrade(boards):
    assert "task_id" not in intake(goal_mode=True)



def decision(key):
    public = key.public_key().public_bytes(serialization.Encoding.X962, serialization.PublicFormat.CompressedPoint)
    return dict(SPEC, lane="decision", endpoint="evaluated", criteria={"result": dict(
        check="Independent paired comparison under fixed protocol", input_sha256="a" * 64,
        evaluator_sha256="b" * 64, public_key=public.hex())})


def attest(conn, tid, key, endpoint, attempt=None, output="c" * 64):
    digest = attempt or objectives.status(conn, tid)["attempt_sha256"]
    message = f"decision-v1:{digest}:{endpoint}:{output}"
    signature = key.sign(message.encode(), ec.ECDSA(hashes.SHA256()))
    return kb.add_comment(conn, tid, "fixture", f"{message}:{signature.hex()}")


def submit(endpoint):
    return json.loads(tools._handle_complete(dict(summary="Independent decision verified",
        metadata=dict(objective=dict(endpoint=endpoint, evidence={})))))


@pytest.mark.parametrize("endpoint", ["negative", "positive", "technical_hold"])
def test_evaluator_bound_not_worker_selected(boards, enabled, monkeypatch, endpoint):
    source, target = boards
    key = ec.generate_private_key(ec.SECP256R1())
    result = intake(objective=decision(key))
    assert "task_id" in result, result
    tid = result["task_id"]
    task = kb.claim_task(source, tid)
    state = objectives.status(source, tid)
    consumer = new(target, return_on=dict(kind="verified_producer", board="source", task=tid,
        run=task.current_run_id, attempt_sha256=state["attempt_sha256"], endpoint="negative"))
    kb.claim_task(target, consumer)
    park(target, consumer)
    calls = []

    def judge(state, instruction, **payload):
        calls.append(payload["verified"]["result"]["endpoint"])
        return dict(verdict="done", criteria=["result"], endpoint=endpoint)

    monkeypatch.setattr(objectives, "_ask", judge)
    launches = []
    with worker(source, tid, "source") as run:
        attest(source, tid, key, "positive", attempt="d" * 64)
        attest(source, tid, ec.generate_private_key(ec.SECP256R1()), "positive")
        for i in range(20):
            kb.add_comment(source, tid, "unknown", f"decision-v1:{state['attempt_sha256']}:{i}")
        assert not submit("positive").get("ok") and not calls
        assert not objectives.status(source, tid)["wait"]
        attest(source, tid, key, endpoint)
        assert not submit("negative" if endpoint == "positive" else "positive").get("ok")
        if endpoint == "technical_hold":
            step = objectives.stepper(tid, run, os.environ["HERMES_KANBAN_DB"])
            assert step('{"wait":"technical_hold"}') is None
        else:
            assert submit(endpoint).get("ok")
    after = objectives.status(source, tid)
    if endpoint == "technical_hold":
        assert after["wait"] == "technical_hold" and not calls
        assert not kb.unblock_task(source, tid, objective_event=after["event_id"])
    else:
        assert after["wait"] == "completed" and calls == [endpoint]
    assert not kb.list_attachments(source, tid)
    tick(target, launches)
    tick(target, launches)
    assert launches == ([consumer] if endpoint == "negative" else [])


@pytest.mark.parametrize("case", ["clean", "sibling", "open", "fork", "changed", "base", "wrong_repo"])
def test_new_build_binds_merged_publication_to_claim(boards, enabled, monkeypatch, case):
    from hermes_cli import kanban_pr_acceptance_store as store

    source, _ = boards
    spec = dict(SPEC, lane="build", base="main", criteria={"build": {"check": "new build", "ci": "build"}})
    result = intake(objective=spec, completion_contract="example/repo")
    assert "task_id" in result, result
    tid = result["task_id"]
    kb.claim_task(source, tid)
    digest = objectives.status(source, tid)["attempt_sha256"]
    calls = []
    url = "https://github.com/example/repo/pull/1"

    def collect(contract, published_pr, assignee, *, objective_ci):
        assert objective_ci == {"build"}
        assert not source.in_transaction
        calls.append(contract)
        branch = "objective/" + digest
        if case == "sibling" or case == "changed" and len(calls) > 1:
            branch = "other"
        return dict(ok=contract == published_pr == url, classification="success", pr_url=contract,
                    head_sha="a" * 40, head_ref=branch, head_repo="other/repo" if case == "fork" else "example/repo",
                    base_ref="dev" if case == "base" else "main", merge_sha=None if case == "open" else "c" * 40,
                    checks=[dict(name="build", id=123, app_id=15368, head_sha="a" * 40,
                                 classification="success", conclusion="success")])

    monkeypatch.setattr(store, "collect_acceptance", collect)
    monkeypatch.setattr(objectives, "_ask", lambda *a, **kw: dict(verdict="done", criteria=["build"], endpoint="positive"))
    with worker(source, tid, "source") as run:
        sibling = url[:-1] + "2"
        assert not kb.complete_task(source, tid, summary="sibling", expected_run_id=run, metadata={
            "objective": dict(endpoint="positive", evidence={}), "published_pr": sibling})
        assert kb.get_task(source, tid).completion_contract == "example/repo"
        calls.clear()
        publication = url.replace("example/", "different/") if case == "wrong_repo" else url
        metadata = dict(objective=dict(endpoint="positive", evidence={}), published_pr=publication)
        ok = kb.complete_task(source, tid, summary="merged build", expected_run_id=run, metadata=metadata)
        assert ok == (case == "clean")
        if case == "changed":
            assert kb.get_task(source, tid).completion_contract == "example/repo"
            assert not kb._latest_event(source, tid, "objective_publication")
            case = "clean"
            calls.clear()
            url = url[:-1] + "3"
            metadata["published_pr"] = url
            assert kb.complete_task(source, tid, summary="merged build", expected_run_id=run, metadata=metadata)
    state = objectives.status(source, tid)
    assert state["attempt_sha256"] == digest and state["wait"] != "stale"
    if case == "clean":
        assert calls == [url, url] and state["verified"]["build"]["merge_sha"] == "c" * 40
        assert kb.get_task(source, tid).completion_contract == url


@pytest.mark.parametrize("case", ["hold_while_paused", "conflict_during_judgment", "result_only"])
def test_attested_hold_is_not_retry_authority(boards, enabled, monkeypatch, case):
    source, _ = boards
    key = ec.generate_private_key(ec.SECP256R1())
    tid = intake(objective=decision(key))["task_id"]
    task = kb.claim_task(source, tid)
    if case == "hold_while_paused":
        objectives.control(source, tid, "pause")
        assert kb.block_task(source, tid, reason="pause", expected_run_id=task.current_run_id)
        attest(source, tid, key, "technical_hold")
    else:
        attest(source, tid, key, "negative")

        def conflict(*a, **kw):
            attest(source, tid, key, "technical_hold")
            return dict(verdict="done", criteria=["result"], endpoint="negative")

        monkeypatch.setattr(objectives, "_ask", conflict)
        with worker(source, tid, "source"):
            if case == "result_only":
                attest(source, tid, key, "technical_hold")
            assert not submit("negative").get("ok")
    state = objectives.status(source, tid)
    assert state["wait"] == "technical_hold"
    assert not kb.unblock_task(source, tid, objective_event=state["event_id"])


def test_decision_cannot_stage_files(boards, enabled, monkeypatch, tmp_path):
    source, _ = boards
    key = ec.generate_private_key(ec.SECP256R1())
    tid = intake(objective=decision(key))["task_id"]
    kb.claim_task(source, tid)
    attest(source, tid, key, "negative")
    path = tmp_path / "private.txt"
    path.write_bytes(b"synthetic")
    monkeypatch.setattr(objectives, "_ask", lambda *a, **kw: dict(verdict="done", criteria=["result"], endpoint="negative"))
    with worker(source, tid, "source") as run:
        meta = dict(objective=dict(endpoint="negative", evidence={}), artifacts=[str(path)])
        assert not kb.complete_task(source, tid, summary="verified", metadata=meta, expected_run_id=run)
        assert not kb.list_attachments(source, tid)
