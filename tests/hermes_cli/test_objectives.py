"""Worker lifecycle tests on an isolated board, no live judge or external writes."""
import hashlib
import json
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli.kanban_db_connect import connect_closing
from tools import kanban_tools as tools


DATA = b"synthetic round trip"
DIGEST = hashlib.sha256(DATA).hexdigest()
SPEC = {
    "criteria": {"roundtrip": {"check": "recover exact bytes", "sha256": DIGEST}},
    "constraints": "internal readback only",
    "stop_rules": "pause if approval needed",
    "endpoint": "positive",
    "max_stalls": 4,
}


@pytest.fixture
def board(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    with connect_closing() as conn:
        yield conn


def create(**overrides):
    args = dict(title="Restore and verify the complete artifact", assignee="default",
                goal_mode=True, max_runtime_seconds=600, goal_max_turns=6, objective=SPEC)
    response = json.loads(tools._handle_create({**args, **overrides}))
    assert "task_id" in response, response
    return response["task_id"]


def test_confident_component_report_is_not_completion(board, monkeypatch):
    tid = create()
    task = kb.claim_task(board, tid)
    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(task.current_run_id))
    monkeypatch.setattr(tools, "_goal_judge_available", lambda: False)
    tools._handle_complete({"summary": "Created the directory. Everything is done."})
    assert kb.get_task(board, tid).status == "running"
    assert not kb.complete_task(board, tid, summary="success", force=True)
    assert not kb.request_review(board, tid, summary="success", expected_run_id=task.current_run_id)


def claim(board, tid, monkeypatch):
    task = kb.claim_task(board, tid)
    assert task
    for key, value in {"TASK": tid, "RUN_ID": task.current_run_id, "CLAIM_LOCK": task.claim_lock,
                       "DB": board.execute("PRAGMA database_list").fetchone()[2]}.items():
        monkeypatch.setenv("HERMES_KANBAN_" + key, str(value))
    monkeypatch.setenv("HERMES_PROFILE", "default")
    return task.current_run_id


def proof(board, tid, endpoint="positive", data=DATA):
    aid = kb.store_attachment_bytes(board, tid, "output.bin", data)
    return {"objective": {"endpoint": endpoint, "evidence": {"roundtrip": aid}}}


def verdict(endpoint="positive"):
    return json.dumps({"verdict": "done", "endpoint": endpoint, "criteria": ["roundtrip"]})


def test_complete_only_on_verified_result_and_strict_judgment(board, monkeypatch):
    from hermes_cli import goals, objectives
    tid = create()
    run = claim(board, tid, monkeypatch)
    seen = []

    def judge(call, system, prompt, timeout):
        assert not board.in_transaction
        seen.append(json.loads(prompt))
        return verdict()

    monkeypatch.setattr(goals, "_call_goal_judge_llm", judge)
    def finish(meta):
        return kb.complete_task(board, tid, summary="verified", expected_run_id=run, metadata=meta)
    assert not finish(proof(board, tid, data=b"partial"))
    assert not finish(proof(board, tid, "negative"))
    assert not seen
    meta = proof(board, tid)
    assert finish(meta)
    assert not finish(meta)
    assert len(seen) == 1
    assert seen[0]["contract"]["outcome"].startswith("Restore and verify")
    assert seen[0]["verified"]["roundtrip"]["sha256"] == DIGEST
    assert objectives.status(board, tid)["wait"] == "completed"
    duplicate = json.loads(tools._handle_complete({"summary": "verified", "metadata": meta}))
    assert "already complete" in duplicate["error"] and "stale" not in duplicate["error"]
    assert kb.claim_task(board, tid) is None


def checkpoint(**extra):
    return json.dumps({"failed_approach": "index absent", "hypothesis": "stale path",
                       "next_check": "inspect index", **extra})


def drive(tid, first, turn):
    from hermes_cli.cli_single_query import _run_kanban_goal_loop_q
    _run_kanban_goal_loop_q(None, first, run_turn=turn)


def test_build_refusal_explains_ci_receipts_not_extra_attachments(board, monkeypatch):
    from hermes_cli import config, goals, objectives, kanban_pr_acceptance_store as store

    monkeypatch.setattr(config, "load_config", lambda *a, **kw: {"kanban": {"objective_lanes": True}})
    names = ("server", "web")
    spec = dict(SPEC, lane="build", base="main", criteria={k: {"check": k, "ci": k} for k in names})
    tid = create(objective=spec, completion_contract="example/repo")
    run = claim(board, tid, monkeypatch)
    state = objectives.status(board, tid)
    assert state
    branch = "objective/" + state["attempt_sha256"]
    url = "https://github.com/example/repo/pull/1"
    prompts = []

    def collect(contract, published_pr, assignee, *, objective_ci):
        assert objective_ci == set(names)
        return dict(ok=True, classification="success", pr_url=url, head_sha="a" * 40,
                    head_ref=branch, head_repo="example/repo", base_ref="main", merge_sha="c" * 40,
                    checks=[dict(name=k, id=i, app_id=15368, head_sha="a" * 40,
                                 classification="success", conclusion="success") for i, k in enumerate(names, 1)])

    def judge(call, system, prompt, timeout):
        prompts.append(json.loads(prompt))
        return '{"verdict":"continue"}'

    monkeypatch.setattr(store, "collect_acceptance", collect)
    monkeypatch.setattr(goals, "_call_goal_judge_llm", judge)
    aid = kb.store_attachment_bytes(board, tid, "private.txt", b"unrelated offline QA")
    args = {"summary": "private report", "metadata": {"published_pr": url,
            "objective": dict(endpoint="positive", evidence={k: aid for k in names})}}
    error = json.loads(tools._handle_complete(args))["error"]
    task, state = kb.get_task(board, tid), objectives.status(board, tid)
    assert task and task.current_run_id == run
    assert state and state["judged"] == {"verdict": "continue"}
    assert len(prompts) == 1 and set(prompts[0]["verified"]) == set(names)
    assert all(v["ci"] == k and "attachment_id" not in v for k, v in prompts[0]["verified"].items())
    assert "whole outcome" in error and "continue" in error and "stale" not in error
    assert "CI" in error and "attachment" in error and "checkpoint" in error
    for message in (kb.build_worker_context(board, tid, compact=True), error):
        assert all(field in message for field in ("failed_approach", "hypothesis", "next_check"))
        assert "240 characters" in message and "before trimming" in message
        assert "2048 characters" in message and "JSON" in message
    assert all(s not in error for s in ("private", url, branch, "unrelated offline QA"))
    assert "whole outcome" in json.loads(tools._handle_complete(args))["error"]
    assert len(prompts) == 1


@pytest.mark.parametrize("case, expected", [
    ("missing", "no judgment"), ("blocked", "needs_input"), ("error", "judge_error"),
    ("challenge", "challenge"), ("invalid", "invalid checkpoint"), ("parent", "unsatisfied parent"),
])
def test_worker_feedback_distinguishes_proof_and_judge_stops(board, monkeypatch, case, expected):
    from hermes_cli import goals, objectives

    parent = kb.create_task(board, title="prerequisite")
    assert kb.complete_task(board, parent, summary="ready")
    tid = create(parents=[parent])
    run = claim(board, tid, monkeypatch)
    args = {"summary": "private report", "metadata": proof(board, tid)}
    calls = []

    def judge(*unused):
        calls.append(1)
        if case == "blocked":
            return '{"verdict":"blocked"}'
        raise TimeoutError("private transport detail")

    monkeypatch.setattr(goals, "_call_goal_judge_llm", judge)
    if case == "missing":
        args.pop("metadata")
    elif case == "parent":
        board.execute("UPDATE tasks SET status='todo' WHERE id=?", (parent,))
    replies = {"invalid": [checkpoint(hypothesis="private" * 40)], "challenge": [checkpoint()] * 2}
    for reply in replies.get(case, []):
        objectives._advance(board, objectives.status(board, tid), reply)
    error = json.loads(tools._handle_complete(args))["error"]
    assert expected in error.lower() and "private" not in error
    if case in {"invalid", "challenge"}:
        assert "240 characters" in error and "2048 characters" in error
    assert calls == ([] if case in {"missing", "invalid", "parent"} else [1])
    task = kb.get_task(board, tid)
    assert task and task.current_run_id == run


@pytest.mark.parametrize("case, expected", [
    ("changed", "revalidation"), ("reclaim", "stale run"),
    ("new_turn", "cannot confirm"), ("lock", "cannot confirm"), ("profile", "cannot confirm"),
])
def test_worker_feedback_is_scoped_to_claim_and_turn(board, monkeypatch, case, expected):
    from hermes_cli import goals, objectives

    tid = create()
    claim(board, tid, monkeypatch)
    args = {"summary": "private report", "metadata": proof(board, tid)}
    board.execute("UPDATE tasks SET last_failure_error='private historical detail' WHERE id=?", (tid,))
    calls = []

    def finish():
        return json.loads(tools._handle_complete(args))["error"]

    def judge(*unused):
        calls.append(1)
        if case == "reclaim":
            assert kb.reclaim_task(board, tid)
        elif case == "new_turn":
            objectives._advance(board, objectives.status(board, tid), checkpoint())
        elif case == "changed":
            artifact = kb.get_attachment(board, args["metadata"]["objective"]["evidence"]["roundtrip"])
            assert artifact
            Path(artifact.stored_path).write_bytes(b"changed")
            return verdict()
        return '{"verdict":"continue"}'

    monkeypatch.setattr(goals, "_call_goal_judge_llm", judge)
    if case in {"profile", "lock"}:
        assert "continue" in finish()
        monkeypatch.setenv("HERMES_PROFILE" if case == "profile" else "HERMES_KANBAN_CLAIM_LOCK", "other")
    error = finish()
    assert expected in error.lower() and "private" not in error
    assert "continue" not in error and calls == [1]


def test_worker_feedback_pending_is_not_a_second_judgment(board, monkeypatch):
    from hermes_cli import goals

    tid = create()
    claim(board, tid, monkeypatch)
    args = {"summary": "verified", "metadata": proof(board, tid)}
    nested = []

    def judge(*unused):
        nested.append(json.loads(tools._handle_complete(args))["error"])
        return '{"verdict":"continue"}'

    monkeypatch.setattr(goals, "_call_goal_judge_llm", judge)
    assert "continue" in json.loads(tools._handle_complete(args))["error"]
    assert len(nested) == 1 and "pending" in nested[0]


@pytest.mark.parametrize("case", ["checkpoint", "diagnostic", "attempt"])
def test_worker_feedback_unavailable_never_echoes_private_state(board, monkeypatch, case, caplog):
    from hermes_cli import goals, objectives, objective_returns, objective_feedback

    tid = create()
    claim(board, tid, monkeypatch)
    args = {"summary": "private report", "metadata": proof(board, tid)}

    def unreadable(*args):
        raise RuntimeError("private checkpoint")

    def judge(*unused):
        if case == "attempt":
            monkeypatch.setattr(objective_returns, "attempt_digest", lambda *_: "b" * 64)
        return '{"verdict":"continue"}'

    monkeypatch.setattr(goals, "_call_goal_judge_llm", judge)
    if case == "checkpoint":
        monkeypatch.setattr(objectives, "status", unreadable)
    elif case == "diagnostic":
        monkeypatch.setattr(objective_feedback, "_detail", unreadable)
    error = json.loads(tools._handle_complete(args))["error"]
    assert "cannot confirm" in error.lower() and "private" not in error and "continue" not in error
    if case == "checkpoint":
        assert "objective completion failed" in caplog.text and "private checkpoint" not in caplog.text
    else:
        state = objectives.status(board, tid)
        assert state and state["judged"] == {"verdict": "continue"}


def test_worker_feedback_reads_detail_only_after_refusal(board, monkeypatch):
    from hermes_cli import objective_feedback

    tid = create()
    claim(board, tid, monkeypatch)
    reads = []
    detail = objective_feedback._detail

    def observe(state):
        reads.append(state["turn"])
        return detail(state)

    monkeypatch.setattr(objective_feedback, "_detail", observe)
    error = json.loads(tools._handle_complete({"summary": "no proof"}))["error"]
    assert len(reads) == 1 and "No judgment" in error


def test_stall_gets_one_independent_alternative_no_replay(board, monkeypatch):
    from hermes_cli import goals, objectives
    tid = create()
    claim(board, tid, monkeypatch)
    prompts, calls = [], []
    def challenge(call, system, prompt, timeout):
        assert not board.in_transaction
        calls.append(system)
        return json.dumps({"hypothesis": "wrong version", "next_check": "compare header"})
    monkeypatch.setattr(goals, "_call_goal_judge_llm", challenge)
    def turn(prompt):
        prompts.append(prompt)
        return checkpoint()
    drive(tid, checkpoint(), turn)
    assert len(prompts) == 2
    assert len(calls) == 1 and "compare header" in prompts[-1]
    for instruction in [*prompts, *calls]:
        assert "240 characters" in instruction and "2048 characters" in instruction
    assert kb.get_task(board, tid).status == "blocked"
    with connect_closing() as fresh:
        state = objectives.status(fresh, tid)
        assert state["turn"] == state["stalls"] == 3
        assert state["wait"] == "strategy_required"
        assert state["challenged"] and state["failed_approach"] == "index absent"


@pytest.mark.parametrize("wait", ["ambiguous_write", "approval", "privacy", "spend", "kill"])
def test_hard_stops_never_continue(board, monkeypatch, wait):
    from hermes_cli import goals, objectives
    tid = create()
    claim(board, tid, monkeypatch)
    monkeypatch.setattr(goals, "_call_goal_judge_llm", lambda *a: pytest.fail("unexpected call"))
    drive(tid, json.dumps({"wait": wait}), lambda p: pytest.fail("unexpected retry"))
    assert kb.get_task(board, tid).status == "blocked"
    assert objectives.status(board, tid)["wait"] == wait
    assert not kb.unblock_task(board, tid)


def test_turn_limit_and_progress_rehydrate(board, monkeypatch):
    from hermes_cli import goals, objectives
    tid = create(goal_max_turns=2)
    claim(board, tid, monkeypatch)
    monkeypatch.setattr(goals, "_call_goal_judge_llm", lambda *a: pytest.fail("unexpected call"))
    evidence = proof(board, tid)["objective"]["evidence"]
    calls = []
    def turn(prompt):
        calls.append(prompt)
        return checkpoint(evidence=evidence)
    drive(tid, checkpoint(evidence=evidence), turn)
    state = objectives.status(board, tid)
    assert state["wait"] == "exhausted" and state["remaining_turns"] == 0
    assert state["stalls"] == 1 and len(calls) == 1
    assert state["verified"]["roundtrip"]["sha256"] == DIGEST
    assert not kb.unblock_task(board, tid)


def cli(*words):
    import argparse
    from hermes_cli import kanban
    parser = kanban.build_parser(argparse.ArgumentParser().add_subparsers())
    return kanban.kanban_command(parser.parse_args(words))


def test_cli_control_and_no_legacy_downgrade(board, capsys):
    assert cli("create", "Recover bytes", "--assignee", "default", "--goal", "--goal-max-turns", "3",
               "--max-runtime", "10m", "--objective", json.dumps(SPEC), "--json") == 0
    tid = json.loads(capsys.readouterr().out)["id"]
    def control(action, *extra):
        assert cli("objective", tid, action, *extra) == 0
        return json.loads(capsys.readouterr().out)
    state = control("pause")
    assert state["wait"] == "paused" and kb.claim_task(board, tid) is None
    assert not kb.unblock_task(board, tid)
    assert cli("objective", tid, "resume", "--event-id", "0") != 0
    assert control("resume", "--event-id", str(state["event_id"]))["remaining_turns"] == 3
    assert control("clear")["wait"] == "cleared"
    assert kb.claim_task(board, tid) is None
    assert not kb.complete_task(board, tid, summary="force", force=True)
    assert not cli("objective", tid, "status")
    shown = json.loads(tools._handle_show({"task_id": tid, "worker_context": "none"}))
    assert shown["objective"]["wait"] == "cleared"


def test_reclaim_requires_reconciliation_and_current_evidence(board, monkeypatch):
    from hermes_cli import goals, objectives
    tid = create(goal_max_turns=2)
    with monkeypatch.context() as worker:
        old = claim(board, tid, worker)
        meta = proof(board, tid)
        assert cli("objective", tid, "clear") != 0
    assert kb.reclaim_task(board, tid)
    assert not kb.claim_task(board, tid)
    state = objectives.status(board, tid)
    assert state["wait"] == "interrupted" and state["remaining_turns"] == 1
    assert cli("objective", tid, "resume", "--event-id", str(state["event_id"])) == 0
    new = claim(board, tid, monkeypatch)
    assert old != new
    monkeypatch.setattr(goals, "_call_goal_judge_llm", lambda *a: verdict())
    for run in (old, new):
        assert not kb.complete_task(board, tid, summary="stale", expected_run_id=run, metadata=meta)
    assert kb.complete_task(board, tid, summary="current", expected_run_id=new, metadata=proof(board, tid))


def test_deadline_shrinks_across_replacement(board, monkeypatch):
    from hermes_cli import objectives
    tid = create()
    state = objectives.status(board, tid)
    monkeypatch.setattr(objectives.time, "time", lambda: state["deadline"] - 10)
    run = claim(board, tid, monkeypatch)
    assert kb.get_task(board, tid).max_runtime_seconds == 10
    meta = proof(board, tid)
    monkeypatch.setattr(objectives.time, "time", lambda: state["deadline"])
    assert not kb.complete_task(board, tid, summary="late", expected_run_id=run, metadata=meta)
    drive(tid, checkpoint(), lambda p: pytest.fail("late turn"))
    assert objectives.status(board, tid)["wait"] == "exhausted"


def _managed_replies(board, monkeypatch, tmp_path, replies, *, fail_at=1, interrupted=False, forge=False):
    import os
    import threading

    from agent import conversation_loop
    from agent.turn_explainers import TurnExplainersMixin
    from agent.turn_finalizer import finalize_turn
    from gateway import session_kanban
    from tests.agent.test_turn_finalizer_final_response_persistence import FakeAgent
    from tools.file_tools import patch_tool

    tid = create()
    run = claim(board, tid, monkeypatch)
    task = kb.get_task(board, tid)
    assert task
    ctx = dict(task_id=tid, run_id=run, db=str(kb.kanban_db_path()), skills=[], context="",
               goal_mode=True, goal_text="component", goal_max_turns=6, objective_version=1,
               claim_lock=task.claim_lock)
    with kb.write_txn(board):
        kb._append_event(board, tid, "worker_bound", {"pid": os.getpid(), "claim_lock": task.claim_lock}, run_id=run)
    prompts = []
    monkeypatch.setattr(session_kanban, "_TURNS_DONE", threading.Event())
    monkeypatch.setenv("HERMES_FILE_MUTATION_VERIFIER", "1")

    class Worker(TurnExplainersMixin, FakeAgent):
        run_conversation = conversation_loop.run_conversation

        @property
        def _session_db(self):
            return self

        def get_messages_as_conversation(self, session_id):
            return self.persisted_messages

        def scripted_turn(self, prompt, **kwargs):
            prompts.append(prompt)
            assert len(prompts) <= len(replies), "unexpected continuation"
            self._turn_failed_file_mutations = {}
            if len(prompts) == fail_at:
                path = str(tmp_path / ("missing-ghp_" + "Aa42" * 10 + ".txt"))
                args = dict(path=path, old_string="before", new_string="after")
                error = patch_tool(path=path, old_string="before", new_string="after")
                assert json.loads(error).get("error") and not Path(path).exists()
                self._record_file_mutation_result("patch", args, error, True)
            text = replies[len(prompts) - 1]
            result = finalize_turn(
                self, final_response=text, api_call_count=2, interrupted=interrupted, failed=False,
                messages=[{"role": "user", "content": prompt}], conversation_history=[],
                effective_task_id=tid, turn_id=str(len(prompts)), user_message=prompt,
                original_user_message=prompt, _should_review_memory=False, _turn_exit_reason="text_response(stop)",
            )
            if len(prompts) == fail_at and not interrupted:
                assert "missing-" in result["final_response"]
                if forge:
                    # Identical display bytes and agent-supplied metadata are not provenance.
                    result["final_response"] = json.loads(json.dumps(result["final_response"]))
                    result["checkpoint_response"] = text
            else:
                assert result["final_response"] == text
            return result

    monkeypatch.setattr(conversation_loop, "_run_conversation_turn", Worker.scripted_turn)
    frame = {"text": "start", "policy": {"kanban_json": json.dumps(ctx)}}
    session_kanban.run_worker_turns(Worker(), frame, [])
    return tid, run, prompts, session_kanban.worker_result(Path(ctx["db"]), ctx)


@pytest.mark.parametrize("fail_at", [1, 2, None])
def test_managed_mutation_checkpoint(board, monkeypatch, tmp_path, fail_at):
    from hermes_cli import objectives

    replies = [checkpoint(evidence={"roundtrip": 999}).ljust(2048), json.dumps({"wait": "approval"})]
    tid, run, prompts, result = _managed_replies(board, monkeypatch, tmp_path, replies, fail_at=fail_at)
    state = objectives.status(board, tid)
    assert state and state["wait"] == "approval"
    assert state["turn"] == 2 and state["stalls"] == 1 and not state["verified"]
    assert state["failed_approach"] == "index absent" and not state["judged"]
    task = kb.get_task(board, tid)
    assert task and task.status == "blocked"
    assert ("File-mutation verifier" in prompts[1]) == (fail_at == 1)
    assert "missing-" not in prompts[1]
    assert ("missing-" in result["last_output"]) == (fail_at == 2)
    assert "Aa42" * 10 not in result["last_output"] and len(result["last_output"]) <= 500
    event = kb._latest_event(board, tid, "objective_mutation_warning", run)
    assert bool(event) == bool(fail_at)
    assert ("File-mutation verifier" in "\n".join(objectives.notice(board, tid))) == bool(fail_at)
    if event:
        warning = json.loads(event[0])
        assert warning["turn"] == fail_at and warning["failed_paths"] == 1
        assert "missing-" in warning["diagnostic"] and len(warning["diagnostic"]) <= 500
        assert "Aa42" * 10 not in event[0] and "index absent" not in event[0]


@pytest.mark.parametrize("reply,forge", [
    (checkpoint(), True), (checkpoint().ljust(2049), False), (checkpoint(next_check="x" * 241), False),
    (checkpoint() + " trailing", False), (checkpoint(next_check="ghp_" + "b" * 40), False),
    (checkpoint(extra="unknown"), False), (checkpoint()[:-1] + ',"next_check":"again"}', False),
    (json.dumps({"verdict": "done", "evidence": {}}), False),
])
def test_warning_cannot_repair_invalid_checkpoint(board, monkeypatch, tmp_path, reply, forge):
    from hermes_cli import objectives

    tid, run, prompts, result = _managed_replies(board, monkeypatch, tmp_path, [reply], forge=forge)
    state = objectives.status(board, tid)
    assert state and state["wait"] == "invalid_checkpoint" and state["turn"] == len(prompts) == 1
    assert not state["verified"] and "missing-" in result["last_output"]
    assert bool(kb._latest_event(board, tid, "objective_mutation_warning", run)) != forge


def test_interrupted_mutation_never_advances(board, monkeypatch, tmp_path):
    from hermes_cli import objectives

    tid, run, prompts, result = _managed_replies(board, monkeypatch, tmp_path, [checkpoint()], interrupted=True)
    state = objectives.status(board, tid)
    assert result["exit_code"] == 130 and not kb._latest_event(board, tid, "objective_mutation_warning", run)
    assert state and not state["wait"] and state["turn"] == len(prompts) == 1


def test_mutation_warning_handoff_stops_after_next_claim(board, monkeypatch, tmp_path):
    from agent.turn_explainers import FileMutationWarning
    from hermes_cli import objectives

    stop = json.dumps({"wait": "approval"})
    with monkeypatch.context() as worker:
        tid, original, _, _ = _managed_replies(board, worker, tmp_path, [stop])
        reply = FileMutationWarning.render(checkpoint(), "failed edit", 1)
    for expected in (True, False):
        state = objectives.status(board, tid)
        assert state and state["wait"] == "approval"
        objectives.control(board, tid, "resume", state["event_id"])
        with monkeypatch.context() as worker:
            run = claim(board, tid, worker)
            assert ("File-mutation verifier" in "\n".join(objectives.notice(board, tid))) == expected
            path = str(kb.kanban_db_path())
            assert objectives.stepper(tid, original, path)(reply) is None
            current = objectives.status(board, tid)
            assert current and objectives._checkpoint_reply(current, reply) == (reply, None)
            assert objectives.stepper(tid, run, path)(stop) is None
            assert not kb._latest_event(board, tid, "objective_mutation_warning", run)


def test_sanitized_footer_does_not_change_checkpoint(board, monkeypatch):
    import logging
    from agent.turn_explainers import TurnExplainersMixin
    from agent.turn_finalizer import _append_file_mutation_footer, _sanitize_reply
    from hermes_cli import objectives

    tid = create()
    run = claim(board, tid, monkeypatch)
    verifier = TurnExplainersMixin()
    monkeypatch.setattr(verifier, "_turn_failed_file_mutations", {"example": {"error_preview": "bad \udc80"}}, raising=False)
    reply = _sanitize_reply(_append_file_mutation_footer(verifier, checkpoint(), logging.getLogger()))
    assert "\ufffd" in reply
    step = objectives.stepper(tid, run, str(kb.kanban_db_path()))
    assert step(reply)
    event = kb._latest_event(board, tid, "objective_mutation_warning", run)
    assert event and "\ufffd" in json.loads(event[0])["diagnostic"]


def test_raw_sdk_surrogate_matches_clean_checkpoint(board, monkeypatch, tmp_path):
    from hermes_cli import objectives

    reply = checkpoint(next_check="inspect file").replace("file", "\udc80")
    tid, _, _, _ = _managed_replies(board, monkeypatch, tmp_path, [reply, '{"wait":"approval"}'])
    state = objectives.status(board, tid)
    assert state and state["wait"] == "approval" and state["next_check"] == "inspect \ufffd"


def test_refused_advance_leaves_no_mutation_event(board, monkeypatch):
    from agent.turn_explainers import FileMutationWarning
    from hermes_cli import objectives

    tid = create()
    assert "File-mutation verifier" not in "\n".join(objectives.notice(board, tid))
    run = claim(board, tid, monkeypatch)
    reply = FileMutationWarning.render(checkpoint(), "failed edit", 1)
    step = objectives.stepper(tid, run, str(kb.kanban_db_path()))
    progress = objectives._progress

    def lose_claim(conn, state, response):
        changes = progress(conn, state, response)
        monkeypatch.setenv("HERMES_KANBAN_CLAIM_LOCK", "stale")
        return changes

    monkeypatch.setattr(objectives, "_progress", lose_claim)
    assert step(reply) is None
    assert not kb._latest_event(board, tid, "objective_mutation_warning", run)


def test_managed_carrier_uses_same_step(board, monkeypatch):
    from gateway import session_kanban
    from hermes_cli import goals, objectives
    tid = create()
    run = claim(board, tid, monkeypatch)
    ctx = dict(task_id=tid, run_id=run, db=str(kb.kanban_db_path()), skills=[], context="",
               goal_mode=True, goal_text="component", goal_max_turns=6, objective_version=1,
               claim_lock=kb.get_task(board, tid).claim_lock)
    monkeypatch.setattr(goals, "_call_goal_judge_llm", lambda *a: pytest.fail("legacy loop"))
    monkeypatch.setattr(session_kanban, "_bound_claim_is_live", lambda ctx: True)
    class Agent:
        session_id = "synthetic"
        def run_conversation(self, *args, **kwargs):
            return {"completed": True, "final_response": json.dumps({"wait": "approval"})}
    session_kanban._run_task_turns(Agent(), {"text": "start"}, [], ctx)
    assert objectives.status(board, tid)["wait"] == "approval"


@pytest.mark.parametrize("reply", [None, "OK", '{}', '{"verdict":"neutral"}', verdict("negative"),
                                   '{"verdict":"continue","verdict":"done","endpoint":"positive","criteria":["roundtrip"]}'])
def test_neutral_wrong_endpoint_or_missing_judge_never_succeeds(board, monkeypatch, reply):
    from hermes_cli import goals
    tid = create()
    run = claim(board, tid, monkeypatch)
    calls = []
    def unavailable(*args):
        calls.append(1)
        if reply is None:
            raise TimeoutError
        return reply
    monkeypatch.setattr(goals, "_call_goal_judge_llm", unavailable)
    meta = proof(board, tid)
    for _ in range(2):
        assert not kb.complete_task(board, tid, summary="done", metadata=meta, expected_run_id=run)
    assert calls == [1]
    assert kb.get_task(board, tid).status != "done"


def test_negative_tool_completion_requires_all_receipts(board, monkeypatch):
    from hermes_cli import goals
    both = {**SPEC["criteria"], "negative": {"check": "reference absent", "sha256": hashlib.sha256(b"absent").hexdigest()}}
    tid = create(objective={**SPEC, "criteria": both, "endpoint": "negative"})
    claim(board, tid, monkeypatch)
    calls = []
    def answer(*args):
        calls.append(1)
        return json.dumps(dict(verdict="done", endpoint="negative", criteria=list(both)))
    monkeypatch.setattr(goals, "_call_goal_judge_llm", answer)
    meta = proof(board, tid, "negative")
    args = {"summary": "reference missing", "metadata": meta}
    tools._handle_complete(args)
    assert kb.get_task(board, tid).status == "running" and not calls
    meta["objective"]["evidence"]["negative"] = kb.store_attachment_bytes(board, tid, "answer.bin", b"absent")
    result = json.loads(tools._handle_complete(args))
    assert kb.get_task(board, tid).status == "done", result
    assert calls == [1]


@pytest.mark.parametrize("race", ["artifact", "owner", "profile", "board", "contract", "pause"])
def test_completion_rechecks_identity_after_judge(board, monkeypatch, race):
    from hermes_cli import goals
    tid = create()
    run = claim(board, tid, monkeypatch)
    meta = proof(board, tid)
    def judge(*args):
        if race == "artifact":
            aid = meta["objective"]["evidence"]["roundtrip"]
            Path(kb.get_attachment(board, aid).stored_path).write_bytes(b"different")
        elif race == "owner":
            assert kb.reclaim_task(board, tid)
        elif race == "pause":
            with monkeypatch.context() as operator:
                operator.delenv("HERMES_KANBAN_TASK")
                assert cli("objective", tid, "pause") == 0
        elif race == "board":
            monkeypatch.setenv("HERMES_KANBAN_DB", str(Path.home() / "other"))
        elif race == "profile":
            monkeypatch.setenv("HERMES_PROFILE", "other")
        else:
            with kb.write_txn(board):
                board.execute("UPDATE tasks SET title='different' WHERE id=?", (tid,))
        return verdict()
    monkeypatch.setattr(goals, "_call_goal_judge_llm", judge)
    assert not kb.complete_task(board, tid, summary="done", metadata=meta, expected_run_id=run)
    assert kb.get_task(board, tid).status != "done"


def test_missing_limits_and_downgrade_rejected(board):
    ordinary = kb.create_task(board, title="atomic", idempotency_key="one")
    for change in ({"goal_mode": False}, {"goal_max_turns": None}, {"max_runtime_seconds": None},
                   {"idempotency_key": "one"}, {"objective": {**SPEC, "max_stalls": 0}}):
        with pytest.raises(ValueError):
            kb.create_task(board, **dict(dict(title="goal", assignee="default", objective=SPEC,
                                              goal_mode=True, goal_max_turns=2, max_runtime_seconds=90), **change))
    assert kb.complete_task(board, ordinary, summary="atomic")


@pytest.mark.parametrize("target", ["failed_approach", "hypothesis", "next_check", "JSON"])
def test_checkpoint_limits_and_safe_stop(board, monkeypatch, target):
    from hermes_cli import objectives

    tid = create()
    run = claim(board, tid, monkeypatch)
    step = objectives.stepper(tid, run, board.execute("PRAGMA database_list").fetchone()[2])
    marker = "private sample"
    if target == "JSON":
        valid = checkpoint(evidence={}).ljust(2048)
        invalid = checkpoint(next_check=marker, evidence={}).ljust(2049)
    else:
        valid = checkpoint(**{target: "é" * 240}, evidence={})
        invalid = checkpoint(**{target: marker.ljust(241)}, evidence={})
    assert step(valid)
    assert step(invalid) is None
    state = objectives.status(board, tid)
    event = kb._latest_event(board, tid, "blocked", run)
    assert state and event
    assert state["turn"] == 2 and state["stalls"] == 1 and state["wait"] == "invalid_checkpoint"
    reason = json.loads(event[0])["reason"]
    assert marker not in json.dumps(state) and marker not in reason
    assert f"{target} too long" in reason and "240 characters" in reason and "2048 characters" in reason


def test_overlong_challenge_stops_without_echo(board, monkeypatch):
    from hermes_cli import goals, objectives

    tid = create()
    run = claim(board, tid, monkeypatch)
    reply = json.dumps({"hypothesis": "private sample".ljust(241), "next_check": "inspect header"})
    monkeypatch.setattr(goals, "_call_goal_judge_llm", lambda *args: reply)
    drive(tid, checkpoint(), lambda prompt: checkpoint())
    state = objectives.status(board, tid)
    event = kb._latest_event(board, tid, "blocked", run)
    assert state and event
    assert state["wait"] == "judge_error" and state["challenged"] and state["turn"] == 2
    reason = json.loads(event[0])["reason"]
    assert "private sample" not in json.dumps(state) and "private sample" not in reason
    assert "challenge" in reason and "240 characters" in reason and "2048 characters" in reason


def test_unstructured_text_and_sensitive_fields_are_not_checkpoints(board, monkeypatch):
    from hermes_cli import objectives
    tid = create()
    claim(board, tid, monkeypatch)
    sensitive = "ghp_" + "a" * 40
    drive(tid, checkpoint(next_check=sensitive), lambda p: pytest.fail("no retry"))
    state = objectives.status(board, tid)
    assert state["wait"] == "invalid_checkpoint" and sensitive not in json.dumps(state)


def test_ordinary_approval_does_not_downgrade_ambiguous_wait(board, monkeypatch):
    from hermes_cli import objectives
    tid = create()
    with monkeypatch.context() as worker:
        claim(board, tid, worker)
        drive(tid, '{"wait":"ambiguous_write","wait":"approval"}', lambda p: pytest.fail("unexpected retry"))
    state = objectives.status(board, tid)
    assert state["wait"] in {"ambiguous_write", "invalid_checkpoint"}
    assert not kb.claim_task(board, tid)


def test_failed_transition_cannot_leave_completed_receipt(board, monkeypatch):
    from hermes_cli import goals, objectives
    tid = create()
    run = claim(board, tid, monkeypatch)
    calls = []
    monkeypatch.setattr(goals, "_call_goal_judge_llm", lambda *a: calls.append(1) or verdict())
    with kb.write_txn(board):
        board.execute("""CREATE TEMP TRIGGER deny BEFORE UPDATE OF status ON tasks
                         WHEN NEW.status='done' BEGIN SELECT RAISE(IGNORE); END""")
    meta = proof(board, tid)
    assert not kb.complete_task(board, tid, summary="verified", metadata=meta, expected_run_id=run)
    assert objectives.status(board, tid)["wait"] is None
    with kb.write_txn(board):
        board.execute("DROP TRIGGER deny")
    assert not kb.complete_task(board, tid, summary="different", metadata=meta, expected_run_id=run)
    assert not kb.complete_task(board, tid, summary="verified", metadata=proof(board, tid), expected_run_id=run)
    with connect_closing() as fresh:
        assert kb.complete_task(fresh, tid, summary="verified", metadata=meta, expected_run_id=run)
    assert calls == [1]


@pytest.mark.parametrize("change", ["neutral", "head", "unstable", "unavailable", "success"])
def test_exact_ci_revalidated_after_judgment(board, monkeypatch, change):
    from hermes_cli import goals, kanban_pr_acceptance_store
    url = "https://github.com/example/fixture/pull/1"
    spec = {**SPEC, "criteria": {"roundtrip": {"check": "roundtrip test", "ci": "test"}}}
    tid = create(objective=spec, completion_contract=url, goal_max_turns=1)
    run = claim(board, tid, monkeypatch)
    calls = []
    def collect(*args, objective_ci, **kwargs):
        assert objective_ci == {"test"}
        assert not board.in_transaction
        calls.append(1)
        if change == "unavailable" and len(calls) == 2:
            return dict(ok=False, classification="infra")
        sha = ("b" if change in ("unstable", "head") and len(calls) > 1 else "a") * 40
        if change == "unstable" and len(calls) > 3:
            sha = "c" * 40
        return dict(ok=True, classification="success", pr_url=url, head_sha=sha,
                    checks=[dict(name="test", id=123, app_id=15368, head_sha=sha, classification="success",
                                 conclusion="neutral" if change == "neutral" else "success")])
    monkeypatch.setattr(kanban_pr_acceptance_store, "collect_acceptance", collect)
    judgments = []
    def judge(_call, _system, prompt, _timeout):
        judgments.append(json.loads(prompt)["verified"]["roundtrip"]["head_sha"])
        return verdict()
    monkeypatch.setattr(goals, "_call_goal_judge_llm", judge)
    metadata = {"objective": {"endpoint": "positive", "evidence": {}}}
    def finish():
        return kb.complete_task(board, tid, expected_run_id=run, metadata=metadata, summary="done")
    assert finish() == (change == "success")
    if change in ("unstable", "head", "unavailable"):
        assert finish() == (change != "unstable")
        if change == "unstable":
            assert not finish()
        assert judgments == (["a" * 40] if change == "unavailable" else ["a" * 40, "b" * 40])


def test_echo_of_second_plan_does_not_count_as_a_challenge(board, monkeypatch):
    from hermes_cli import goals, objectives
    tid = create()
    claim(board, tid, monkeypatch)
    latest = {"hypothesis": "format drift", "next_check": "read version"}
    calls, prompts = [], []
    def challenge(call, system, prompt, timeout):
        calls.append(json.loads(prompt))
        return json.dumps(latest)
    monkeypatch.setattr(goals, "_call_goal_judge_llm", challenge)
    drive(tid, checkpoint(), lambda prompt: prompts.append(prompt) or checkpoint(**latest))
    assert len(prompts) == len(calls) == 1
    assert all(calls[0][key] == value for key, value in latest.items())
    assert objectives.status(board, tid)["wait"] == "strategy_required"


@pytest.mark.platforms("linux", "macos")
def test_board_alias_binds_step_and_completion(board, monkeypatch):
    from hermes_cli import goals, objectives
    tid = create()
    run = claim(board, tid, monkeypatch)
    target = kb.kanban_db_path()
    link = Path.home() / "alias"
    link.symlink_to(target.parent, target_is_directory=True)
    alias = link / target.name
    monkeypatch.setenv("HERMES_KANBAN_DB", str(alias))
    step = objectives.stepper(tid, run, alias)
    assert step(checkpoint())
    monkeypatch.setattr(goals, "_call_goal_judge_llm", lambda *a: verdict())
    with connect_closing(alias) as other:
        assert kb.complete_task(other, tid, summary="verified", metadata=proof(other, tid), expected_run_id=run)
    assert objectives.status(board, tid)["wait"] == "completed"


@pytest.mark.parametrize("judgment", [False, {"verdict": "pending"}, {"verdict": "done", "binding": "unrelated"}])
def test_terminal_guard_rejects_incomplete_reservation(board, monkeypatch, judgment):
    from hermes_cli import objectives
    tid = create()
    run = claim(board, tid, monkeypatch)
    meta = proof(board, tid)
    # Exercise the transaction independently of the outer prepare filter.
    def incomplete(conn, state, metadata, summary, acceptance):
        receipts = objectives._verify(conn, state, metadata["objective"]["evidence"])
        with kb.write_txn(conn):
            objectives._save(conn, state, verified=receipts, judged=judgment)
        return objectives.status(conn, tid)
    monkeypatch.setattr(objectives, "prepare", incomplete)
    assert not kb.complete_task(board, tid, expected_run_id=run, summary="match", metadata=meta)
    assert kb.get_task(board, tid).status == "running"
