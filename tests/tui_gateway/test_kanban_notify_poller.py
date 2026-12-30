"""Tests for the TUI-side kanban notification poller (issue #59890).

``kanban_create`` auto-subscribes TUI/desktop sessions with
``platform="tui"`` / ``chat_id=HERMES_SESSION_KEY``, but no component ever
read those rows back: the gateway notifier skips them (no "tui" messaging
adapter) and the TUI notification poller only watched process completions.
``last_event_id`` stayed 0 forever and no notification was ever delivered.

These tests cover the delivery half that now lives in tui_gateway/server.py:
``_collect_kanban_notifications`` (cursor claim + formatting + archive-only
unsubscribe) and ``_format_kanban_event_text``.
"""

from contextlib import closing
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_notify as kbn
from tui_gateway import server
from tui_gateway.server import (
    _collect_kanban_notifications,
    _format_kanban_event_text,
)

SESSION_KEY = "tui-session-key-1"


def _session(key: str = SESSION_KEY) -> dict:
    return {"session_key": key}


def _create_subscribed_task(*, chat_id: str = SESSION_KEY, platform: str = "tui"):
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="notify tui", assignee="worker")
        kbn.add_notify_sub(conn, task_id=tid, platform=platform, chat_id=chat_id)
        return tid
    finally:
        conn.close()


def _complete(tid: str, summary: str = "all done") -> None:
    conn = kbc.connect()
    try:
        kb.complete_task(conn, tid, summary=summary)
    finally:
        conn.close()


def _sub_rows(tid: str) -> list:
    conn = kbc.connect()
    try:
        return kbn.list_notify_subs(conn, task_id=tid)
    finally:
        conn.close()


class TestCollectKanbanNotifications:
    def test_zero_sub_board_is_never_opened_writable(self):
        conn = kbc.connect()
        conn.close()
        kb.create_board("second-board")

        with patch.object(kbc, "connect", wraps=kbc.connect) as spy_connect:
            texts = _collect_kanban_notifications(_session())

        assert texts == []
        spy_connect.assert_not_called()

    def test_done_reopen_notifies_once_per_event_until_archive(self):
        tid = _create_subscribed_task()
        _complete(tid, summary="shipped the fix")

        first = _collect_kanban_notifications(_session())

        assert len(first) == 1
        assert tid in first[0]
        assert "done" in first[0]
        assert "shipped the fix" in first[0]
        rows = _sub_rows(tid)
        assert len(rows) == 1, "done must retain the originating session"
        first_cursor = rows[0]["last_event_id"]

        # The retained subscription must not replay the completed event.
        assert _collect_kanban_notifications(_session()) == []

        conn = kbc.connect()
        try:
            with kb.write_txn(conn):
                conn.execute(
                    "UPDATE tasks SET status = 'ready' WHERE id = ?", (tid,)
                )
                kb._append_event(conn, tid, "status", {"status": "ready"})
            assert kb.complete_task(conn, tid, summary="review corrections")
        finally:
            conn.close()

        reopened = _collect_kanban_notifications(_session())

        assert len(reopened) == 2
        assert "ready" in reopened[0]
        assert "review corrections" in reopened[1]
        rows = _sub_rows(tid)
        assert len(rows) == 1
        assert rows[0]["chat_id"] == SESSION_KEY
        assert rows[0]["last_event_id"] > first_cursor
        assert _collect_kanban_notifications(_session()) == []

        conn = kbc.connect()
        try:
            assert kb.archive_task(conn, tid)
        finally:
            conn.close()

        # Archive is notification-terminal and removes the retained route.
        assert _collect_kanban_notifications(_session()) == []
        assert _sub_rows(tid) == []

    def test_matching_tui_sub_delivers_and_advances_cursor(self):
        tid = _create_subscribed_task()
        pre_cursor = _sub_rows(tid)[0]["last_event_id"]
        conn = kbc.connect()
        try:
            kb.block_task(conn, tid, reason="waiting on review")
        finally:
            conn.close()

        with patch.object(kbc, "connect", wraps=kbc.connect) as spy_connect:
            first = _collect_kanban_notifications(_session())
            second = _collect_kanban_notifications(_session())

        assert len(first) == 1
        assert "blocked" in first[0]
        assert "waiting on review" in first[0]
        assert second == []
        assert spy_connect.called
        # Blocked is not a final status -> subscription stays alive so a
        # respawned task's next terminal event still reaches the user.
        rows = _sub_rows(tid)
        assert len(rows) == 1
        assert rows[0]["last_event_id"] > pre_cursor

    def test_block_claim_respects_stamped_profile_for_same_key(self, tmp_path):
        from gateway.warning_notifications import DiagnosticText

        with closing(kbc.connect()) as conn:
            tid = kb.create_task(conn, title="Build preview", assignee="worker")
            kbn.add_notify_sub(conn, task_id=tid, platform="tui", chat_id=SESSION_KEY, notifier_profile="owner")
            assert kb.block_task(conn, tid, kind="transient", reason="Waiting for test fixture")
            assert kb.unblock_task(conn, tid)
            assert kb.claim_task(conn, tid)
            assert _collect_kanban_notifications(dict(_session(), profile_home=tmp_path / "profiles" / "other")) == []
            origin = dict(_session(), profile_home=tmp_path / "profiles" / "owner")
            (notice,) = _collect_kanban_notifications(origin)
            assert isinstance(notice, DiagnosticText) and "was blocked" in notice
            assert "Waiting for test fixture" in notice and "needs_input" not in notice
            assert _collect_kanban_notifications(origin) == []

    def test_non_tui_subscription_does_not_open_board_writable(self):
        tid = _create_subscribed_task(platform="telegram", chat_id="chat-1")
        # New subs start caught up at creation time (issue #29905); record the
        # pre-completion cursors so we can assert they were never claimed.
        pre_cursor = _sub_rows(tid)[0]["last_event_id"]
        _complete(tid)

        with patch.object(kbc, "connect", wraps=kbc.connect) as spy_connect:
            texts = _collect_kanban_notifications(_session())

        assert texts == []
        spy_connect.assert_not_called()
        rows = _sub_rows(tid)
        assert len(rows) == 1
        assert rows[0]["last_event_id"] == pre_cursor

    def test_other_tui_session_does_not_open_board_writable(self):
        tid = _create_subscribed_task(chat_id="some-other-session")
        pre_cursor = _sub_rows(tid)[0]["last_event_id"]
        _complete(tid)

        with patch.object(kbc, "connect", wraps=kbc.connect) as spy_connect:
            texts = _collect_kanban_notifications(_session())

        assert texts == []
        spy_connect.assert_not_called()
        rows = _sub_rows(tid)
        assert len(rows) == 1
        assert rows[0]["last_event_id"] == pre_cursor

    def test_probe_error_falls_back_to_writable_delivery(self, monkeypatch):
        tid = _create_subscribed_task()
        _complete(tid, summary="fallback delivery")

        def fail_probe(*args, **kwargs):
            raise OSError("probe unavailable")

        monkeypatch.setattr(kbn, "count_notify_subs", fail_probe)
        with patch.object(kbc, "connect", wraps=kbc.connect) as spy_connect:
            texts = _collect_kanban_notifications(_session())

        assert len(texts) == 1
        assert tid in texts[0]
        spy_connect.assert_called_once()

    def test_no_session_key_is_a_noop(self):
        tid = _create_subscribed_task()
        _complete(tid)

        assert _collect_kanban_notifications({"session_key": ""}) == []
        assert _collect_kanban_notifications({"session_key": None}) == []
        assert len(_sub_rows(tid)) == 1

    def test_profile_scoped_session_reads_the_shared_board(self, tmp_path):
        """The kanban board is shared across profiles BY DESIGN (see the
        hermes_cli/kanban_db.py module docstring): ``kanban_home()`` anchors on
        ``get_default_hermes_root()``, which resolves the process env and
        ignores context-local profile overrides. A Desktop session bound to a
        non-launch profile (``session["profile_home"]``) must therefore still
        have its subscription claimed from the one shared board — the poller
        needs no per-profile home binding.
        """
        from hermes_constants import (
            reset_hermes_home_override,
            set_hermes_home_override,
        )

        tid = _create_subscribed_task()
        _complete(tid, summary="cross-profile delivery")

        other_profile_home = tmp_path / "profiles" / "reviewer"
        other_profile_home.mkdir(parents=True)
        session = {
            "session_key": SESSION_KEY,
            "profile_home": str(other_profile_home),
        }
        # Simulate the strictest case: a context-local profile override is
        # active while the poller collects (as a profile-bound RPC would set).
        token = set_hermes_home_override(str(other_profile_home))
        try:
            texts = _collect_kanban_notifications(session)
        finally:
            reset_hermes_home_override(token)

        assert len(texts) == 1
        assert tid in texts[0]
        assert "cross-profile delivery" in texts[0]
        # Completion is reversible, so the shared-board subscription remains
        # owned by this exact Desktop session until the task is archived.
        rows = _sub_rows(tid)
        assert len(rows) == 1
        assert rows[0]["chat_id"] == SESSION_KEY


class TestFormatKanbanEventText:
    SUB = {"task_id": "t_abc123"}
    TASK = SimpleNamespace(title="build the thing", assignee="worker", result=None)

    @pytest.mark.parametrize(("payload", "suffix"), [
        ({"trigger_outcome": "crashed", "failures": 1, "effective_limit": 1,
          "limit_source": "task", "retry_status": "ready", "error": "EOFError"},
         " after 1 failure; last attempt: worker crashed. Reported error (untrusted): EOFError"),
        ({"trigger_outcome": "spawn_failed", "failures": 2, "effective_limit": 2,
          "limit_source": "dispatcher", "retry_status": "ready"},
         " after 2 failures; last attempt: worker failed to spawn."),
        ({"trigger_outcome": "timed_out", "failures": 3},
         " after 3 failures; last attempt: worker timed out."),
        ({"trigger_outcome": "reclaimed", "failures": 2},
         " after 2 failures; last attempt: worker claim went stale."),
        ({"failures": 2}, " after 2 failures."),
        ({"trigger_outcome": ["unknown"], "failures": True}, "."),
    ])
    def test_gave_up_reports_only_known_failure_details(self, payload, suffix):
        ev = SimpleNamespace(kind="gave_up", payload=payload)
        text = _format_kanban_event_text(self.SUB, self.TASK, ev, "main")
        assert text == "✖ [main] @worker Kanban t_abc123 gave up" + suffix

    def test_gave_up_error_is_bounded_and_safe_to_display(self):
        def render(error):
            ev = SimpleNamespace(kind="gave_up", payload={"error": error})
            text = _format_kanban_event_text(self.SUB, self.TASK, ev, "main")
            return text.split("Reported error (untrusted): ", 1)[1]

        url = "https://sample:" + "dummy" + "@example.org/"
        detail = render(f"EOFError\x1b[31m\n\u202e {url} /tmp/private.txt")
        assert detail.startswith("EOFError") and detail.isprintable()
        assert "dummy" not in detail and "private.txt" not in detail
        assert len(render("EOFError " + "x" * 220)) <= 160
        assert "hidden" not in render("EOFError" + " " * 220 + "hidden")

    def test_block_reason_is_untrusted_single_line_or_recoverable(self):
        def render(reason, kind="needs_input"):
            ev = SimpleNamespace(kind="blocked", payload={"kind": kind, "reason": reason})
            return _format_kanban_event_text(self.SUB, self.TASK, ev, "main")

        url = "https://sample:" + "dummy" + "@example.org/"
        text = render(f"\x1b[31mRésumé?\r\n\u202e /tmp/private.txt {url}\x00\u200b")
        assert text and text.isprintable() and "Résumé?" in text
        assert "untrusted" in text and "dummy" not in text and "private.txt" not in text
        assert "界" * 160 in render("界" * 160)
        for reason in (None, "\x00\t\u202e", "界" * 161, "Decision needed: " + "x" * 160,
                       "Decision needed: A? " + "x" * 160 + " Decision needed: B?"):
            text = render(reason)
            assert "incomplete" in text and "Decision needed:" not in text
            assert "kanban_show(board='main', task_id='t_abc123')" in text
        diagnostic = render("Error " + "x" * 130 + " " + url + "tail" * 40, "transient")
        assert "kanban_show" not in diagnostic and "needs_input" not in diagnostic
        assert "dummy" not in diagnostic and "tail" * 10 not in diagnostic
        assert 0 < len(diagnostic.split("(untrusted): ")[1]) <= 160
        # Normalization must not pull previously hidden diagnostic details into the preview.
        assert "hidden" not in render("Timeout" + " " * 160 + "hidden", "transient")

    def test_triage_reason_is_bounded_plain_text(self):
        reason = "missing\x1b[31m input\nhttps://user:dummy@example.org/ " + "x" * 200 + "tail"
        ev = SimpleNamespace(kind="block_loop_detected", payload={"reason": reason})
        text = _format_kanban_event_text(self.SUB, self.TASK, ev, "main")
        assert text and "missing" in text and text.isprintable()
        assert "dummy" not in text and "tail" not in text
        _, marker, detail = text.partition("(untrusted): ")
        assert marker and 0 < len(detail) <= 160
        assert "owner input" not in text and "attention" in text

    def test_silent_kinds_return_none(self):
        for kind in ("archived", "unblocked"):
            ev = SimpleNamespace(kind=kind, payload={})
            assert _format_kanban_event_text(self.SUB, self.TASK, ev, "main") is None


    def test_timed_out_with_bad_payload_does_not_raise(self):
        ev = SimpleNamespace(kind="timed_out", payload={"limit_seconds": "not-a-number"})
        text = _format_kanban_event_text(self.SUB, self.TASK, ev, "")
        assert "timed out" in text


class TestNotificationPollerLoopKanbanWiring:
    """Drive a real TUI subscription through ``_notification_poller_loop``.

    Covers the wiring above ``_collect_kanban_notifications``: status.update
    emission, agent-turn dispatch when the session is idle, and the
    busy-session pending buffer that flushes once the session goes idle.
    """

    def _start_poller(self, session: dict, monkeypatch):
        import threading

        emits: list = []
        submits: list = []
        monkeypatch.setattr(server, "_KANBAN_POLL_SECONDS", 0.01)
        monkeypatch.setattr(
            server, "_emit", lambda event, sid, payload=None: emits.append((event, payload))
        )
        def accept(rid, sid, sess, text, **_kwargs):
            # Model execution is replaced, including its concrete admission receipt.
            server._emit("message.start", sid)
            submits.append(text)
            return True
        monkeypatch.setattr(server, "_run_prompt_submit", accept)
        stop = threading.Event()
        thread = threading.Thread(
            target=server._notification_poller_loop,
            args=(stop, "sid-poller-test", session),
            daemon=True,
        )
        thread.start()
        return stop, thread, emits, submits

    @staticmethod
    def _wait_for(predicate, timeout: float = 5.0) -> bool:
        import time as _time

        deadline = _time.monotonic() + timeout
        while _time.monotonic() < deadline:
            if predicate():
                return True
            _time.sleep(0.02)
        return False

    def _poller_session(self, *, running: bool = False) -> dict:
        import threading

        return {
            "session_key": SESSION_KEY,
            "history_lock": threading.Lock(),
            "running": running,
        }

    def _escalate(self, conn):
        tid = kb.create_task(conn, title="Build preview", assignee="worker")
        kbn.add_notify_sub(conn, task_id=tid, platform="tui", chat_id=SESSION_KEY)
        assert kb.claim_task(conn, tid)
        assert kb.block_task(conn, tid, kind="dependency", reason="missing build input")
        assert len(_collect_kanban_notifications(_session())) == 1
        assert kb.unblock_task(conn, tid)
        assert kb.claim_task(conn, tid)
        assert _collect_kanban_notifications(_session()) == []
        previous = kbn.list_notify_subs(conn, task_id=tid)[0]["last_event_id"]
        assert kb.block_task(conn, tid, kind="dependency", reason="still missing build input")
        (stop,) = [e for e in kb.list_events(conn, tid) if e.id > previous and e.kind != "claimed"]
        assert stop.kind == "block_loop_detected"
        assert stop.payload and stop.payload["kind"] == "needs_input"
        task = kb.get_task(conn, tid)
        assert task and task.status == "triage"
        return tid, previous, stop.id

    def test_long_block_receipt_recovers_exact_event_after_busy_turn(self):
        import json

        from gateway.warning_notifications import DiagnosticText
        from tools.kanban_tools import _handle_show

        kb.create_board("preview")
        reason = "Awaiting scoped input. " + "Placeholder detail. " * 10 + "Decision needed: permit the test?"
        with closing(kbc.connect(board="preview")) as conn:
            tid = kb.create_task(conn, title="Build preview", assignee="worker")
            kbn.add_notify_sub(conn, task_id=tid, platform="tui", chat_id=SESSION_KEY)
            assert kb.claim_task(conn, tid)
            assert kb.block_task(conn, tid, kind="needs_input", reason=reason)
            (stop,) = [e for e in kb.list_events(conn, tid) if e.kind == "blocked"]
            assert _collect_kanban_notifications(_session("other")) == []
            session = self._poller_session(running=True)
            with (
                patch.object(server, "_emit") as emit,
                patch.object(server, "_run_prompt_submit", return_value=True) as submit,
            ):
                server._notif_poll_kanban("origin", session)
                submit.assert_not_called()
                emit.assert_called_once()
                event, sid, payload = emit.call_args.args
                assert (event, sid) == ("status.update", "origin")
                text = payload["text"]
                assert not isinstance(text, DiagnosticText)
                assert "[preview]" in text and tid in text
                assert "incomplete" in text and "needs_input" in text and "untrusted" in text
                assert "Placeholder" not in text and "permit" not in text
                task = kb.get_task(conn, tid)
                assert task and task.status == "blocked"
                assert kb.unblock_task(conn, tid)
                assert kb.claim_task(conn, tid)
                session["running"] = False
                server._notif_poll_kanban("origin", session)
                assert submit.call_args.args[1:] == ("origin", session, text)
                assert "was blocked" in text and "current status" in text
                lookup = dict(board="preview", task_id=tid, event_before=stop.id + 1, event_limit=1)
                assert f"kanban_show(board='preview', task_id='{tid}', event_before={stop.id + 1}, event_limit=1)" in text
                state = json.loads(_handle_show(lookup))
                assert state["task"]["status"] == "running"
                (entry,) = state["events"]
                assert entry["id"] == stop.id and entry["payload"]["reason"] == reason
                session["running"] = False
                server._notif_poll_kanban("origin", session)
                submit.assert_called_once()
                emit.assert_called_once()
                assert not session["_kanban_pending"]

    def test_repeated_block_wakes_only_origin_once_when_idle(self):
        kb.create_board("preview")
        with closing(kbc.connect(board="preview")) as conn:
            tid, previous, stop_id = self._escalate(conn)
            assert _collect_kanban_notifications(_session("other")) == []
            assert kbn.list_notify_subs(conn, task_id=tid)[0]["last_event_id"] == previous
            session = self._poller_session(running=True)
            with (
                patch.object(server, "_emit") as emit,
                patch.object(server, "_run_prompt_submit", return_value=True) as submit,
            ):
                server._notif_poll_kanban("origin", session)
                emit.assert_called_once()
                event, sid, payload = emit.call_args.args
                assert (event, sid) == ("status.update", "origin")
                text = payload["text"]
                assert "[preview]" in text and tid in text
                assert "entered triage" in text and "still missing build input" in text
                assert "owner input" in text and "retry" not in text
                assert kbn.list_notify_subs(conn, task_id=tid)[0]["last_event_id"] == stop_id
                assert _collect_kanban_notifications(_session()) == []
                submit.assert_not_called()
                session["running"] = False
                server._notif_poll_kanban("origin", session)
                assert submit.call_args.args[1:] == ("origin", session, text)
                session["running"] = False
                server._notif_poll_kanban("origin", session)
                submit.assert_called_once()
                emit.assert_called_once()
            task = kb.get_task(conn, tid)
            assert task and task.status == "triage" and task.current_run_id is None
            assert kb.triage_automation_policy(conn, tid)[0] == "hold"

    def test_repeated_block_only_delivers_current_escalation(self):
        with closing(kbc.connect()) as conn:
            tid, _, _ = self._escalate(conn)
            assert kb.unblock_task(conn, tid)
            assert kb.claim_task(conn, tid)
            assert _collect_kanban_notifications(_session()) == []
            assert kb.block_task(conn, tid, kind="dependency", reason="obsolete reason")
            assert kb.unblock_task(conn, tid)
            assert kb.claim_task(conn, tid)
            assert kb.block_task(conn, tid, kind="dependency", reason="current reason")
            (text,) = _collect_kanban_notifications(_session())
            assert "current reason" in text and "obsolete" not in text
            assert kb.unblock_task(conn, tid)
            assert kb.block_task(conn, tid, kind="dependency", reason="before archive")
            assert kb.archive_task(conn, tid)
            assert _collect_kanban_notifications(_session()) == []
            assert _sub_rows(tid) == []

    def test_idle_session_gets_status_update_and_agent_turn(self, monkeypatch):
        tid = _create_subscribed_task()
        _complete(tid, summary="poller e2e done")
        session = self._poller_session(running=False)

        stop, thread, emits, submits = self._start_poller(session, monkeypatch)
        try:
            assert self._wait_for(lambda: submits), "agent turn was never dispatched"
        finally:
            stop.set()
            thread.join(timeout=5)

        status_texts = [p["text"] for e, p in emits if e == "status.update" and p]
        assert any(tid in t for t in status_texts), status_texts
        assert any(e == "message.start" for e, _ in emits)
        assert any(tid in text for text in submits), submits
        assert session["running"] is True  # poller claimed the turn
        assert not session.get("_kanban_pending")

    def test_busy_session_buffers_then_flushes_when_idle(self, monkeypatch):
        tid = _create_subscribed_task()
        _complete(tid, summary="buffered while busy")
        session = self._poller_session(running=True)

        stop, thread, emits, submits = self._start_poller(session, monkeypatch)
        try:
            # Busy: the status line appears and the event is buffered, but no
            # agent turn is dispatched while another turn is running.
            assert self._wait_for(
                lambda: any(e == "status.update" for e, _ in emits)
                and session.get("_kanban_pending")
            )
            assert not submits

            with session["history_lock"]:
                session["running"] = False

            assert self._wait_for(lambda: submits), "pending batch never flushed"
        finally:
            stop.set()
            thread.join(timeout=5)

        assert any(tid in text for text in submits), submits
        assert session["_kanban_pending"] == []
        assert session["running"] is True
